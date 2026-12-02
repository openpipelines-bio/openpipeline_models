import re
import sys
from subprocess import CalledProcessError

import numpy as np
import pandas as pd
import pytest

## VIASH START
meta = {
    "executable": "./target/executable/perturbation/combine_screens/combine_screens",
    "resources_dir": "src/utils",
    "config": "./src/perturbation/combine_screens/config.vsh.yaml",
}
## VIASH END


@pytest.fixture
def screen_paths(tmp_path):
    # CellGemma knockdowns: A best, B, C, D; Geneformer genes: B best, A, E, C
    cellgemma = pd.DataFrame(
        {
            "rank": [1, 2, 3, 4],
            "perturbation_id": [f"knockdown_{g}" for g in "ABCD"],
            "target_gene": list("ABCD"),
        }
    )
    geneformer = pd.DataFrame(
        {
            "rank": [1, 2, 3, 4],
            "gene_id": [f"ENSG{i}" for i in range(4)],
            "gene_name": list("BAEC"),
        }
    )
    paths = [tmp_path / "cellgemma.csv", tmp_path / "geneformer.csv"]
    cellgemma.to_csv(paths[0], index=False)
    geneformer.to_csv(paths[1], index=False)
    return paths


def run(run_component, screen_paths, tmp_path, *extra):
    output = tmp_path / "combined.csv"
    run_component(
        [
            "--input",
            ";".join(str(p) for p in screen_paths),
            "--names",
            "cellgemma;geneformer",
            "--id_columns",
            "target_gene;gene_name",
            "--output",
            output,
            *extra,
        ]
    )
    return pd.read_csv(output)


def test_inner_join(run_component, screen_paths, tmp_path):
    combined = run(run_component, screen_paths, tmp_path)
    assert list(combined.columns) == [
        "rank",
        "id",
        "score",
        "harmonic_mean",
        "cellgemma_rank",
        "cellgemma_normalised_rank",
        "geneformer_rank",
        "geneformer_normalised_rank",
    ]
    # A: 1/4 and 2/4, B: 2/4 and 1/4 tie, sorted by id; C: 3/4 and 4/4
    assert list(combined["id"]) == ["A", "B", "C"]
    row = combined.set_index("id").loc["C"]
    harmonic = 2 / (1 / 0.75 + 1 / 1.0)
    assert row["harmonic_mean"] == pytest.approx(harmonic)
    assert row["score"] == pytest.approx(-np.log10(harmonic))
    assert list(combined["rank"]) == [1, 2, 3]


def test_outer_join_and_top_n(run_component, screen_paths, tmp_path):
    combined = run(run_component, screen_paths, tmp_path, "--join", "outer")
    assert set(combined["id"]) == set("ABCDE")
    row = combined.set_index("id").loc["E"]
    # missing in cellgemma: normalised rank 1
    assert row["cellgemma_normalised_rank"] == 1
    assert np.isnan(row["cellgemma_rank"])
    assert row["harmonic_mean"] == pytest.approx(2 / (1 / 1.0 + 1 / 0.75))
    top = run(run_component, screen_paths, tmp_path, "--top_n", "2")
    assert list(top["id"]) == ["A", "B"]


def test_column_errors(run_component, screen_paths, tmp_path):
    with pytest.raises(CalledProcessError) as err:
        run(run_component, screen_paths, tmp_path, "--rank_columns", "rank;r;x")
    assert re.search(
        r"--rank_columns has 3 values for 2 screens", err.value.stdout.decode()
    )
    with pytest.raises(CalledProcessError) as err:
        run(run_component, screen_paths, tmp_path, "--rank_columns", "position")
    assert re.search(r"Column 'position' not found", err.value.stdout.decode())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
