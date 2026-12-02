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
    "executable": "./target/executable/perturbation/expression_signature/expression_signature",
    "resources_dir": "src/utils",
    "config": "./src/perturbation/expression_signature/config.vsh.yaml",
}
## VIASH END


def pseudobulks(n_disease=6, n_healthy=6):
    """UP is higher in every disease pseudobulk, DOWN lower, NOISE has no
    difference and ZERO is never expressed."""
    rng = np.random.default_rng(2)
    n = n_disease + n_healthy
    disease = np.arange(n) < n_disease
    values = np.column_stack(
        [
            np.where(disease, 3.0, 1.0) + rng.uniform(0, 0.1, n),
            np.where(disease, 1.0, 3.0) + rng.uniform(0, 0.1, n),
            rng.uniform(1, 2, n),
            np.zeros(n),
        ]
    )
    obs = pd.DataFrame(
        {"perturbation_group": np.where(disease, "disease", "healthy")},
        index=[f"pb_{i}" for i in range(n)],
    )
    var = pd.DataFrame(index=["UP", "DOWN", "NOISE", "ZERO"])
    return mu.MuData({"rna": ad.AnnData(X=values.astype(np.float32), obs=obs, var=var)})


@pytest.fixture
def input_path(random_h5mu_path):
    path = random_h5mu_path()
    pseudobulks().write_h5mu(path)
    return path


def run(run_component, input_path, tmp_path, *extra):
    output = tmp_path / "signature.tsv"
    run_component(["--input", input_path, "--output", output, *extra])
    return pd.read_csv(output, sep="\t")


def test_signature(run_component, input_path, tmp_path):
    signature = run(run_component, input_path, tmp_path)
    assert list(signature.columns) == [
        "gene",
        "lfc",
        "score",
        "pvalue",
        "qvalue",
        "mean_disease",
        "mean_healthy",
    ]
    assert signature["gene"].iloc[0] == "UP"
    assert signature["gene"].iloc[-1] == "DOWN"
    signature = signature.set_index("gene")
    assert signature.loc["UP", "score"] > 2
    assert signature.loc["DOWN", "score"] < -2
    assert signature.loc["UP", "lfc"] == pytest.approx(2.0, abs=0.1)
    assert signature.loc["UP", "lfc"] == pytest.approx(
        signature.loc["UP", "mean_disease"] - signature.loc["UP", "mean_healthy"]
    )
    # complete separation of 6 versus 6
    assert signature.loc["UP", "pvalue"] < 0.01
    assert signature.loc["NOISE", "pvalue"] > 0.05
    assert (signature["qvalue"] >= signature["pvalue"]).all()
    assert signature.loc["ZERO", "pvalue"] == 1
    assert signature.loc["ZERO", "score"] == 0


def test_swapped_groups_flip_sign(run_component, input_path, tmp_path):
    signature = run(
        run_component,
        input_path,
        tmp_path,
        "--group_disease",
        "healthy",
        "--group_healthy",
        "disease",
    ).set_index("gene")
    assert signature.loc["UP", "score"] < -2
    assert signature.loc["UP", "lfc"] == pytest.approx(-2.0, abs=0.1)


def test_too_few_pseudobulks(run_component, random_h5mu_path, tmp_path):
    path = random_h5mu_path()
    pseudobulks(n_disease=1).write_h5mu(path)
    with pytest.raises(CalledProcessError) as err:
        run(run_component, path, tmp_path)
    assert re.search(
        r"The disease group has 1 pseudobulks, need at least 2",
        err.value.stdout.decode("utf-8"),
    )


def test_missing_column(run_component, input_path, tmp_path):
    with pytest.raises(CalledProcessError) as err:
        run(run_component, input_path, tmp_path, "--obs_group", "condition")
    assert re.search(r"Column 'condition' not found", err.value.stdout.decode("utf-8"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
