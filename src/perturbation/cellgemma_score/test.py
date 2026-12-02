import re
import sys
from subprocess import CalledProcessError

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

## VIASH START
meta = {
    "executable": "./target/executable/perturbation/cellgemma_score/cellgemma_score",
    "resources_dir": "src/utils",
    "config": "./src/perturbation/cellgemma_score/config.vsh.yaml",
}
## VIASH END

# disease minus healthy signature: D genes up in disease, H genes down
SIGNATURE = pd.DataFrame(
    {
        "gene": ["D1", "D2", "D3", "N1", "N2", "N3", "H3", "H2", "H1"],
        "score": [5.0, 4.0, 3.0, 0.2, 0.0, -0.1, -3.0, -4.0, -5.0],
        "qvalue": [0.001, 0.001, 0.01, 0.9, 1.0, 0.9, 0.01, 0.001, 0.001],
    }
)
# signed ranked lists per perturbation and repeat
LISTS = {
    "reverse": [
        ["+H1", "-D1", "+H2", "-D2"],
        ["+H2", "-D1", "+H1", "+GPNMB"],
        ["-D2", "+H1", "-D1", "+NOTINSIG"],
    ],
    "mimic": [
        ["+D1", "-H1", "+D2"],
        ["+D2", "-H2", "+D1", "-H1"],
        ["+D1", "-H2", "-GPNMB"],
    ],
    "weak": [["+N1", "-N3"], ["-N1", "+H3", "+D3"], ["+N2", "+GPNMB"]],
    "empty": [[], [], []],
}


def generated_rows(perturbation, repeat, tokens):
    base = {
        "prompt_id": f"{perturbation}|disease_mean",
        "perturbation_id": perturbation,
        "type": "knockdown",
        "name": "",
        "target_gene": perturbation.upper(),
        "source_id": "disease_mean",
        "repeat": repeat,
    }
    if not tokens:
        return [{**base, "rank": 0, "response_gene": "", "sign": 0}]
    return [
        {
            **base,
            "rank": i + 1,
            "response_gene": token[1:],
            "sign": 1 if token[0] == "+" else -1,
        }
        for i, token in enumerate(tokens)
    ]


@pytest.fixture
def generated_paths(tmp_path):
    rows = [
        row
        for perturbation, lists in LISTS.items()
        for repeat, tokens in enumerate(lists)
        for row in generated_rows(perturbation, repeat, tokens)
    ]
    table = pd.DataFrame(rows)
    paths = []
    for i, part in enumerate(
        [
            table[table["perturbation_id"].isin(["reverse", "mimic"])],
            table[~table["perturbation_id"].isin(["reverse", "mimic"])],
        ]
    ):
        path = tmp_path / f"generated_{i}.tsv"
        part.to_csv(path, sep="\t", index=False)
        paths.append(path)
    return paths


@pytest.fixture
def signature_path(tmp_path):
    path = tmp_path / "signature.tsv"
    SIGNATURE.to_csv(path, sep="\t", index=False)
    return path


def run(run_component, generated_paths, tmp_path, *extra):
    ranked, top, replicates = (
        tmp_path / "ranked.csv",
        tmp_path / "top.csv",
        tmp_path / "replicates.csv",
    )
    run_component(
        [
            "--input",
            ";".join(str(p) for p in generated_paths),
            "--output_ranked",
            ranked,
            "--output_top",
            top,
            "--output_replicates",
            replicates,
            *extra,
        ]
    )
    return pd.read_csv(ranked), pd.read_csv(top), pd.read_csv(replicates)


def dense_reversal(tokens, signature):
    """Reference: minus the Spearman correlation on the dense response vector."""
    response = pd.Series(0.0, index=signature["gene"])
    n = len(tokens)
    for i, token in enumerate(tokens):
        if token[1:] in response.index:
            response[token[1:]] = (1 if token[0] == "+" else -1) * (n - i) / n
    if (response == 0).all():
        return 0.0
    return -spearmanr(response.to_numpy(), signature["score"].to_numpy()).statistic


def test_signature_reversal(run_component, generated_paths, signature_path, tmp_path):
    ranked, top, replicates = run(
        run_component, generated_paths, tmp_path, "--signature", signature_path
    )
    assert list(ranked.columns) == [
        "rank",
        "perturbation_id",
        "type",
        "name",
        "target_gene",
        "mean",
        "sd",
        "n_replicates",
        "t",
        "z",
        "pass",
    ]
    # the closed form equals the dense Spearman correlation
    for _, row in replicates.iterrows():
        expected = dense_reversal(
            LISTS[row["perturbation_id"]][row["repeat"]], SIGNATURE
        )
        assert row["score"] == pytest.approx(expected, abs=1e-9), row.to_dict()

    assert ranked["perturbation_id"].iloc[0] == "reverse"
    assert ranked["perturbation_id"].iloc[-1] == "mimic"
    assert list(ranked["rank"]) == [1, 2, 3, 4]
    assert (ranked["n_replicates"] == 3).all()
    ranked = ranked.set_index("perturbation_id")
    assert ranked.loc["empty", "mean"] == 0 and ranked.loc["empty", "sd"] == 0

    # eq. M.15 from the replicate scores
    stats = replicates.groupby("perturbation_id")["score"].agg(["mean", "std"])
    t = stats["mean"] / np.maximum(stats["std"] / np.sqrt(3), 1e-3)
    z = (t - t.mean()) / t.std(ddof=1)
    assert np.allclose(ranked.loc[t.index, "t"], t)
    assert np.allclose(ranked.loc[z.index, "z"], z)
    assert ranked.loc["reverse", "pass"]
    assert not ranked.loc["mimic", "pass"]
    assert list(top["perturbation_id"]) == list(ranked.index[ranked["pass"]])


def test_qvalue_filter_and_top_n(
    run_component, generated_paths, signature_path, tmp_path
):
    _, top, replicates = run(
        run_component,
        generated_paths,
        tmp_path,
        "--signature",
        signature_path,
        "--signature_max_qvalue",
        "0.05",
        "--top_n",
        "2",
    )
    assert top.shape[0] == 2
    kept = SIGNATURE[SIGNATURE["qvalue"] < 0.05]
    row = replicates[
        (replicates["perturbation_id"] == "weak") & (replicates["repeat"] == 1)
    ].iloc[0]
    assert row["score"] == pytest.approx(
        dense_reversal(LISTS["weak"][1], kept), abs=1e-9
    )


def test_readout_gene(run_component, generated_paths, tmp_path):
    ranked, _, replicates = run(
        run_component, generated_paths, tmp_path, "--readout_gene", "gpnmb"
    )
    scores = replicates.set_index(["perturbation_id", "repeat"])["score"]
    # +GPNMB at rank 4 of 4, -GPNMB at rank 3 of 3, +GPNMB at rank 2 of 2
    assert scores[("reverse", 1)] == pytest.approx(0.25)
    assert scores[("mimic", 2)] == pytest.approx(-1 / 3)
    assert scores[("weak", 2)] == pytest.approx(0.5)
    assert scores[("reverse", 0)] == 0
    assert ranked["perturbation_id"].iloc[-1] == "mimic"

    _, _, down = run(
        run_component,
        generated_paths,
        tmp_path,
        "--readout_gene",
        "GPNMB",
        "--readout_direction",
        "down",
    )
    assert down.set_index(["perturbation_id", "repeat"])["score"][
        ("mimic", 2)
    ] == pytest.approx(1 / 3)


def test_needs_one_target(run_component, generated_paths, signature_path, tmp_path):
    with pytest.raises(CalledProcessError) as err:
        run(run_component, generated_paths, tmp_path)
    assert re.search(
        r"exactly one of --signature and --readout_gene", err.value.stdout.decode()
    )
    with pytest.raises(CalledProcessError) as err:
        run(
            run_component,
            generated_paths,
            tmp_path,
            "--signature",
            signature_path,
            "--readout_gene",
            "GPNMB",
        )
    assert re.search(
        r"exactly one of --signature and --readout_gene", err.value.stdout.decode()
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
