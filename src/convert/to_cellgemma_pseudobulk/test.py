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
    "executable": "./target/executable/convert/to_cellgemma_pseudobulk/to_cellgemma_pseudobulk",
    "resources_dir": "src/utils",
    "config": "./src/convert/to_cellgemma_pseudobulk/config.vsh.yaml",
}
## VIASH END

N_GENES = 40
CELLS_PER_STATE = 30


@pytest.fixture
def input_h5mu():
    """Disease and healthy cells, each in two states: state A only expresses
    genes 0-19, state B only genes 20-39. A pseudobulk mixing both states has
    counts in both halves. 10 unused cells, and one gene with a lower case and
    an upper case copy of the same symbol."""
    rng = np.random.default_rng(1)
    blocks, groups, states = [], [], []
    for group in ["disease", "healthy"]:
        for state in [0, 1]:
            block = np.zeros((CELLS_PER_STATE, N_GENES))
            columns = slice(0, 20) if state == 0 else slice(20, 40)
            block[:, columns] = rng.poisson(5, size=(CELLS_PER_STATE, 20))
            blocks.append(block)
            groups += [group] * CELLS_PER_STATE
            states += [state] * CELLS_PER_STATE
    blocks.append(rng.poisson(5, size=(10, N_GENES)))
    groups += ["unused"] * 10
    states += [-1] * 10
    counts = np.vstack(blocks)
    symbols = [f"gene{i}" for i in range(N_GENES)]
    symbols[1] = "GENE0"
    obs = pd.DataFrame(
        {
            "perturbation_group": pd.Categorical(groups),
            "state": states,
            "donor": np.tile(["d1", "d2"], counts.shape[0] // 2),
            "keep": np.arange(counts.shape[0]) % 10 != 0,
        },
        index=[f"cell_{i}" for i in range(counts.shape[0])],
    )
    rna = ad.AnnData(
        X=np.zeros_like(counts),
        obs=obs,
        var=pd.DataFrame(
            {"symbol": symbols}, index=[f"ENSG{i:011d}" for i in range(N_GENES)]
        ),
        layers={"counts": counts},
    )
    return mu.MuData({"rna": rna})


@pytest.fixture
def input_path(input_h5mu, random_h5mu_path):
    path = random_h5mu_path()
    input_h5mu.write_h5mu(path)
    return path


def run(run_component, input_path, output_path, *extra):
    run_component(
        [
            "--input",
            input_path,
            "--input_layer",
            "counts",
            "--var_gene_names",
            "symbol",
            "--output",
            output_path,
            "--n_pcs",
            "5",
            *extra,
        ]
    )
    return mu.read_h5mu(output_path)["rna"]


def halves(counts):
    """Counts in genes 0-19 and in genes 20-39, from the upper case symbols."""
    first = [f"GENE{i}" for i in range(20)]
    first = counts.columns.isin(first)
    return counts.loc[:, first].sum(axis=1), counts.loc[:, ~first].sum(axis=1)


def test_pseudobulks_are_pure_and_complete(
    run_component, input_path, input_h5mu, random_h5mu_path
):
    output = run(run_component, input_path, random_h5mu_path())
    # 60 cells per group, 3 cells per pseudobulk
    assert output.n_obs == 40
    assert output.obs["perturbation_group"].value_counts().to_dict() == {
        "disease": 20,
        "healthy": 20,
    }
    assert (output.obs["n_cells"] == 3).all()
    # gene0 and GENE0 merged into one upper case gene
    assert output.n_vars == N_GENES - 1
    assert list(output.var_names) == sorted(output.var_names)
    assert all(name == name.upper() for name in output.var_names)

    counts = pd.DataFrame(
        output.layers["counts"], index=output.obs_names, columns=output.var_names
    )
    first, second = halves(counts)
    # every pseudobulk holds one state only: the clustering is local
    assert ((first == 0) | (second == 0)).all()
    # every cell of both groups is used once: the summed counts add up
    raw = input_h5mu["rna"].layers["counts"]
    used = input_h5mu["rna"].obs["perturbation_group"] != "unused"
    assert counts.to_numpy().sum() == pytest.approx(raw[used.to_numpy()].sum())
    assert np.allclose(output.obs["library_size"], counts.sum(axis=1))

    target = output.uns["cellgemma_pseudobulk"]["target_library_size"]
    assert target == pytest.approx(np.median(output.obs["library_size"]))
    assert np.allclose(np.expm1(output.X).sum(axis=1), target, rtol=1e-4)


def test_chunks_batches_filter_and_target(run_component, input_path, random_h5mu_path):
    output = run(
        run_component,
        input_path,
        random_h5mu_path(),
        "--obs_batch",
        "donor",
        "--obs_filter",
        "keep",
        "--max_cells_per_chunk",
        "7",
        "--target_library_size",
        "1000",
        "--n_cells",
        "2",
    )
    assert set(output.obs.columns) >= {"perturbation_group", "donor", "n_cells"}
    assert (output.obs["n_cells"] == 2).all()
    # the filter drops every tenth cell, all of donor d1: per group 24 cells
    # of d1 (12 pairs) and 30 of d2 (15 pairs)
    sizes = output.obs.groupby(["perturbation_group", "donor"], observed=True).size()
    assert sizes.to_dict() == {
        ("disease", "d1"): 12,
        ("disease", "d2"): 15,
        ("healthy", "d1"): 12,
        ("healthy", "d2"): 15,
    }
    counts = pd.DataFrame(
        output.layers["counts"], index=output.obs_names, columns=output.var_names
    )
    first, second = halves(counts)
    # chunks of 7 cells can straddle the two states, so a chunk with an odd
    # number of cells of one state forces a mixed pair; still mostly local
    mixed = int(((first > 0) & (second > 0)).sum())
    assert mixed <= 4, f"{mixed} of {output.n_obs} pairs mix both states"
    assert np.allclose(np.expm1(output.X).sum(axis=1), 1000, rtol=1e-4)


def test_vocabulary_subset(run_component, input_path, random_h5mu_path, tmp_path):
    vocabulary = tmp_path / "kg_sentences.json"
    vocabulary.write_text(
        json.dumps({f"GENE{i}": "sentence" for i in range(0, 40, 2)}),
        encoding="utf-8",
    )
    output = run(
        run_component,
        input_path,
        random_h5mu_path(),
        "--gene_vocabulary",
        str(vocabulary),
    )
    assert set(output.var_names) == {f"GENE{i}" for i in range(0, 40, 2)}
    # normalised after the subset
    target = output.uns["cellgemma_pseudobulk"]["target_library_size"]
    assert np.allclose(np.expm1(output.X).sum(axis=1), target, rtol=1e-4)


def test_small_condition_dropped(run_component, input_path, random_h5mu_path):
    # 60 cells in groups of 25 give 2 pseudobulks per group, fewer than 3
    with pytest.raises(CalledProcessError) as err:
        run(
            run_component,
            input_path,
            random_h5mu_path(),
            "--n_cells",
            "25",
        )
    assert re.search(
        r"No condition yields enough pseudobulks", err.value.stdout.decode("utf-8")
    )
    output = run(
        run_component,
        input_path,
        random_h5mu_path(),
        "--n_cells",
        "25",
        "--min_pseudobulks",
        "2",
        "--groups",
        "disease",
    )
    assert output.n_obs == 2
    assert (output.obs["perturbation_group"] == "disease").all()


def test_missing_column_errors(run_component, input_path, random_h5mu_path):
    with pytest.raises(CalledProcessError) as err:
        run(run_component, input_path, random_h5mu_path(), "--obs_batch", "sample")
    assert re.search(r"Column 'sample' not found", err.value.stdout.decode("utf-8"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
