import json
import re
import sys
from subprocess import CalledProcessError

import anndata as ad
import mudata as mu
import numpy as np
import pandas as pd
import pytest

## VIASH START
meta = {
    "executable": "./target/executable/transform/cellgemma_prompt/cellgemma_prompt",
    "resources_dir": "src/utils",
    "config": "./src/transform/cellgemma_prompt/config.vsh.yaml",
}
## VIASH END

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
GENES = ["MYC", "TP53", "GAPDH", "ACTB", "IFNG", "ZERO"]
# disease pseudobulks: mean is MYC 4, TP53 3, GAPDH 2, ACTB 1, IFNG 0.5, ZERO 0
DISEASE = np.array(
    [
        [3.0, 3.0, 2.0, 1.0, 0.0, 0.0],
        [4.0, 3.0, 2.0, 1.0, 0.5, 0.0],
        [5.0, 3.0, 2.0, 1.0, 1.0, 0.0],
    ]
)
HEALTHY = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * 2)
KG = {
    "MYC": "MYC\nMYC functional MAX",
    "TP53": "TP53\nTP53 functional MDM2",
    "IFNG": "IFNG\nIFNG functional IFNGR1",
    "GAPDH": "GAPDH\nGAPDH functional PGK1",
}


@pytest.fixture
def input_path(random_h5mu_path):
    obs = pd.DataFrame(
        {"perturbation_group": ["disease"] * 3 + ["healthy"] * 2},
        index=[f"disease_{i}" for i in range(3)] + [f"healthy_{i}" for i in range(2)],
    )
    rna = ad.AnnData(
        X=np.vstack([DISEASE, HEALTHY]).astype(np.float32),
        obs=obs,
        var=pd.DataFrame(index=GENES),
    )
    path = random_h5mu_path()
    mu.MuData({"rna": rna}).write_h5mu(path)
    return path


@pytest.fixture
def kg_path(tmp_path):
    path = tmp_path / "kg_sentences.json"
    path.write_text(json.dumps(KG), encoding="utf-8")
    return path


@pytest.fixture
def perturbations_path(tmp_path):
    rows = [
        {"id": "kd_myc", "type": "knockdown", "gene": "MYC"},
        {"id": "kd_unknown", "type": "knockdown", "gene": "NOTAGENE"},
        {"id": "act_combo", "type": "activation", "gene": "MYC+tp53"},
        {"id": "ifng", "type": "cytokine", "gene": "IFNG"},
        {
            "id": "pano",
            "type": "Drug",
            "name": "Panobinostat",
            "smiles": "CC",
            "concentration": "0.5 uM",
        },
        {"id": "treat", "type": "text", "name": "anti-PD1"},
    ]
    path = tmp_path / "perturbations.tsv"
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def run(run_component, input_path, tmp_path, *extra):
    out_dir, files = tmp_path / "prompts", tmp_path / "files.csv"
    run_component(
        ["--input", input_path, "--output", out_dir, "--output_files", files, *extra]
    )
    files = pd.read_csv(files)
    records = []
    for filename in files["filename"]:
        with open(out_dir / filename, encoding="utf-8") as handle:
            records += [json.loads(line) for line in handle]
    return files, {r["prompt_id"]: r for r in records}


def test_prompt_format(
    run_component, input_path, kg_path, perturbations_path, tmp_path
):
    files, records = run(
        run_component,
        input_path,
        tmp_path,
        "--perturbations",
        perturbations_path,
        "--kg_sentences",
        kg_path,
    )
    assert list(files.columns) == ["name", "filename"]
    # kd_unknown is skipped: no knowledge graph sentence
    assert sorted(r["perturbation_id"] for r in records.values()) == [
        "act_combo",
        "ifng",
        "kd_myc",
        "pano",
        "treat",
    ]
    record = records["kd_myc|disease_mean"]
    assert record["source_id"] == "disease_mean"
    assert record["type"] == "knockdown"
    sentence = "MYC TP53 GAPDH ACTB IFNG"
    assert record["prompt"] == (
        f"{PREAMBLE}\n\nGene knockdown: MYC\nMYC functional MAX\n\n"
        f"Source: {sentence}\n\nMean Global prediction: {sentence}\nTarget: "
    )
    assert (
        "Gene activation: MYC\nMYC functional MAX\nGene activation: TP53\n"
        in (records["act_combo|disease_mean"]["prompt"])
    )
    assert (
        "\n\nIFNG\nIFNG functional IFNGR1\n\n" in records["ifng|disease_mean"]["prompt"]
    )
    assert (
        "\n\nDrug name: Panobinostat\nDrug SMILES: CC\nConcentration: 0.5 uM\n\n"
        in records["pano|disease_mean"]["prompt"]
    )
    assert "\n\nanti-PD1\n\nSource: " in records["treat|disease_mean"]["prompt"]


def test_mean_delta_sources_and_files(run_component, input_path, kg_path, tmp_path):
    delta = tmp_path / "mean_delta_global.json"
    # pushes ACTB to the top, removes MYC; genes not in the data are ignored
    delta.write_text(
        json.dumps({"ACTB": 10.0, "myc": -10.0, "OTHER": 99.0}), encoding="utf-8"
    )
    files, records = run(
        run_component,
        input_path,
        tmp_path,
        "--kg_sentences",
        kg_path,
        "--knockdown_all",
        "--mean_delta",
        delta,
        "--source_mode",
        "each",
        "--max_sources",
        "2",
        "--n_source_genes",
        "3",
        "--prompts_per_file",
        "3",
    )
    # expressed genes with a sentence: MYC, TP53, GAPDH, IFNG; 2 sources
    assert len(records) == 8
    assert files.shape[0] == 3
    assert {r["perturbation_id"] for r in records.values()} == {
        "knockdown_MYC",
        "knockdown_TP53",
        "knockdown_GAPDH",
        "knockdown_IFNG",
    }
    sources = sorted({r["source_id"] for r in records.values()})
    assert len(sources) == 2 and set(sources) < {"disease_0", "disease_1", "disease_2"}
    prompt = records[f"knockdown_TP53|{sources[0]}"]["prompt"]
    source_line = re.search(r"Source: (.*)\n", prompt).group(1)
    baseline_line = re.search(r"Mean Global prediction: (.*)\n", prompt).group(1)
    # every disease pseudobulk ranks MYC >= TP53 > GAPDH; ties keep gene order
    assert source_line.split() == ["MYC", "TP53", "GAPDH"]
    assert baseline_line.split() == ["ACTB", "TP53", "GAPDH"]


def test_errors(run_component, input_path, tmp_path):
    bad = tmp_path / "bad.tsv"
    pd.DataFrame([{"id": "x", "type": "crispr", "gene": "MYC"}]).to_csv(
        bad, sep="\t", index=False
    )
    with pytest.raises(CalledProcessError) as err:
        run(run_component, input_path, tmp_path, "--perturbations", bad)
    assert re.search(
        r"Unknown perturbation types \['crispr'\]", err.value.stdout.decode()
    )

    knockdown = tmp_path / "kd.tsv"
    pd.DataFrame([{"id": "x", "type": "knockdown", "gene": "MYC"}]).to_csv(
        knockdown, sep="\t", index=False
    )
    with pytest.raises(CalledProcessError) as err:
        run(run_component, input_path, tmp_path, "--perturbations", knockdown)
    assert re.search(r"need --kg_sentences", err.value.stdout.decode())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
