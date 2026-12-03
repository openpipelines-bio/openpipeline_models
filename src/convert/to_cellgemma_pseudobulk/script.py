import sys
from pathlib import Path

import anndata as ad
import mudata as mu
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

## VIASH START
par = {
    "input": "input.h5mu",
    "modality": "rna",
    "input_layer": None,
    "var_gene_names": None,
    "obs_group": "perturbation_group",
    "groups": ["disease", "healthy"],
    "obs_batch": None,
    "obs_filter": None,
    "gene_vocabulary": None,
    "n_cells": 3,
    "n_pcs": 50,
    "max_cells_per_chunk": 2000,
    "target_library_size": None,
    "min_pseudobulks": 3,
    "seed": 0,
    "output": "pseudobulk.h5mu",
    "output_compression": None,
}
meta = {"resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from setup_logger import setup_logger  # noqa: E402
from cellgemma_genes import read_vocabulary  # noqa: E402
from compress_h5mu import compress_h5mu  # noqa: E402

logger = setup_logger()

MAX_ASSIGNMENT_ITERATIONS = 10


def check_column(obs, column):
    if column not in obs.columns:
        raise ValueError(
            f"Column '{column}' not found in .obs. Available: {list(obs.columns)}"
        )


def gene_counts(adata):
    """Raw counts as CSR, with the columns merged per upper case symbol and,
    with a vocabulary, subset to it."""
    counts = adata.layers[par["input_layer"]] if par["input_layer"] else adata.X
    counts = sparse.csr_matrix(counts, dtype=np.float64)
    if par["var_gene_names"]:
        symbols = adata.var[par["var_gene_names"]]
    else:
        symbols = adata.var.index.to_series()
    symbols = symbols.astype(str).str.strip().str.upper().to_numpy()

    keep = np.array([s not in ("", "NAN", "NONE") for s in symbols])
    if par["gene_vocabulary"]:
        vocabulary = read_vocabulary(par["gene_vocabulary"])
        in_vocabulary = np.isin(symbols, vocabulary)
        logger.info(
            "%i of %i genes are in the vocabulary of %i symbols",
            int((keep & in_vocabulary).sum()),
            symbols.shape[0],
            len(vocabulary),
        )
        keep &= in_vocabulary
    if not keep.any():
        raise ValueError(
            "No gene is left after mapping to symbols. Check --var_gene_names "
            "and --gene_vocabulary."
        )

    genes, columns = np.unique(symbols[keep], return_inverse=True)
    n_merged = int(keep.sum()) - genes.shape[0]
    if n_merged:
        logger.info("Summed %i duplicated symbols into existing genes", n_merged)
    merge = sparse.csr_matrix(
        (np.ones(columns.shape[0]), (np.arange(columns.shape[0]), columns)),
        shape=(columns.shape[0], genes.shape[0]),
    )
    return counts[:, np.flatnonzero(keep)] @ merge, genes


def pca_coordinates(counts, rng):
    """Per cell normalised, log1p and PCA coordinates of one condition."""
    n_pcs = min(par["n_pcs"], counts.shape[0] - 1, counts.shape[1] - 1)
    if n_pcs < 1:
        return np.zeros((counts.shape[0], 1))
    cells = ad.AnnData(X=counts.astype(np.float32))
    sc.pp.normalize_total(cells)
    sc.pp.log1p(cells)
    solver = "arpack" if n_pcs < min(cells.shape) - 1 else "full"
    if solver == "full":
        cells.X = cells.X.toarray()
    sc.pp.pca(
        cells,
        n_comps=n_pcs,
        svd_solver=solver,
        random_state=int(rng.integers(2**31 - 1)),
    )
    return cells.obsm["X_pca"].astype(np.float64)


def split_in_chunks(indices, coordinates):
    """Recursive bisection along the main axis until every chunk is small enough.
    The first half always holds a multiple of --n_cells cells, so only one
    chunk can hold a remainder that does not fill a cluster."""
    k = par["n_cells"]
    if indices.shape[0] <= par["max_cells_per_chunk"]:
        return [indices]
    points = coordinates[indices]
    centred = points - points.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    order = indices[np.argsort(centred @ axis, kind="stable")]
    n_first = max(k, k * (indices.shape[0] // (2 * k)))
    return split_in_chunks(order[:n_first], coordinates) + split_in_chunks(
        order[n_first:], coordinates
    )


def balanced_clusters(points, rng):
    """Partition points into clusters of exactly --n_cells points.

    Returns a list of index arrays into `points`. Points that do not fill a
    complete cluster are left out: the linear sum assignment drops the points
    furthest from every centre.
    """
    k = par["n_cells"]
    n_clusters = points.shape[0] // k
    if n_clusters == 0:
        return []
    if n_clusters == 1:
        distance = np.linalg.norm(points - points.mean(axis=0), axis=1)
        return [np.sort(np.argsort(distance, kind="stable")[:k])]

    centres = (
        KMeans(
            n_clusters=n_clusters,
            n_init=1,
            random_state=int(rng.integers(2**31 - 1)),
        )
        .fit(points)
        .cluster_centers_
    )
    assignment = None
    for _ in range(MAX_ASSIGNMENT_ITERATIONS):
        # every centre gets k slots; a point assigned to slot j belongs to
        # centre j // k
        cost = np.repeat(cdist(points, centres), k, axis=1)
        rows, slots = linear_sum_assignment(cost)
        new_assignment = np.full(points.shape[0], -1)
        new_assignment[rows] = slots // k
        if assignment is not None and np.array_equal(assignment, new_assignment):
            break
        assignment = new_assignment
        centres = np.stack(
            [points[assignment == c].mean(axis=0) for c in range(n_clusters)]
        )
    return [np.flatnonzero(assignment == c) for c in range(n_clusters)]


def condition_pseudobulks(counts, rng):
    """Index arrays (into the rows of `counts`) of the pseudobulks of one condition."""
    coordinates = pca_coordinates(counts, rng)
    members = []
    for chunk in split_in_chunks(np.arange(counts.shape[0]), coordinates):
        for cluster in balanced_clusters(coordinates[chunk], rng):
            members.append(chunk[cluster])
    return members


def main():
    logger.info("Reading modality '%s' from %s", par["modality"], par["input"])
    adata = mu.read_h5ad(par["input"], mod=par["modality"])
    obs = adata.obs
    check_column(obs, par["obs_group"])
    selected = np.array(obs[par["obs_group"]].astype(str).isin(par["groups"]))
    if par["obs_filter"]:
        check_column(obs, par["obs_filter"])
        selected &= np.array(obs[par["obs_filter"]].fillna(False).astype(bool))
    if par["obs_batch"]:
        check_column(obs, par["obs_batch"])
    logger.info(
        "%i of %i cells are in groups %s", selected.sum(), adata.n_obs, par["groups"]
    )

    counts, genes = gene_counts(adata)
    conditions = pd.DataFrame(
        {"group": obs[par["obs_group"]].astype(str).to_numpy()}, index=obs.index
    )
    if par["obs_batch"]:
        conditions["batch"] = obs[par["obs_batch"]].astype(str).to_numpy()
    conditions = conditions[selected]
    rows = pd.Series(np.flatnonzero(selected), index=conditions.index)

    rng = np.random.default_rng(par["seed"])
    bulks, records = [], []
    for key, cells in conditions.groupby(list(conditions.columns), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        condition = dict(zip(conditions.columns, key))
        cell_rows = rows[cells.index].to_numpy()
        members = condition_pseudobulks(counts[cell_rows], rng)
        n_used = sum(m.shape[0] for m in members)
        if len(members) < par["min_pseudobulks"]:
            logger.warning(
                "Dropping condition %s: %i cells give %i pseudobulks, need %i",
                condition,
                cell_rows.shape[0],
                len(members),
                par["min_pseudobulks"],
            )
            continue
        logger.info(
            "Condition %s: %i cells, %i pseudobulks of %i cells, %i cells left out",
            condition,
            cell_rows.shape[0],
            len(members),
            par["n_cells"],
            cell_rows.shape[0] - n_used,
        )
        for member in members:
            bulks.append(np.asarray(counts[cell_rows[member]].sum(axis=0)).ravel())
            records.append({**condition, "n_cells": member.shape[0]})

    if not bulks:
        raise ValueError(
            "No condition yields enough pseudobulks. Lower --min_pseudobulks or "
            "--n_cells, or check --groups and --obs_filter."
        )

    summed = np.vstack(bulks)
    library_size = summed.sum(axis=1)
    if (library_size == 0).any():
        raise ValueError(
            f"{int((library_size == 0).sum())} pseudobulks have no counts in the "
            "kept genes."
        )
    target = par["target_library_size"] or float(np.median(library_size))
    logger.info(
        "Scaling %i pseudobulks to a library size of %.1f (median %.1f)",
        summed.shape[0],
        target,
        float(np.median(library_size)),
    )
    normalised = np.log1p(summed / library_size[:, None] * target)

    pseudobulk_obs = pd.DataFrame(records)
    pseudobulk_obs = pseudobulk_obs.rename(
        columns={"group": par["obs_group"], "batch": par["obs_batch"]}
    )
    names = pseudobulk_obs.drop(columns="n_cells").astype(str).agg("_".join, axis=1)
    pseudobulk_obs.index = (
        names + "_" + names.groupby(names).cumcount().astype(str)
    ).to_numpy()
    for column in pseudobulk_obs.columns.drop("n_cells"):
        pseudobulk_obs[column] = pd.Categorical(pseudobulk_obs[column])
    pseudobulk_obs["library_size"] = library_size

    pseudobulk = ad.AnnData(
        X=normalised.astype(np.float32),
        obs=pseudobulk_obs,
        var=pd.DataFrame(index=pd.Index(genes, name=None)),
        layers={"counts": summed.astype(np.float32)},
    )
    pseudobulk.uns["cellgemma_pseudobulk"] = {
        "n_cells": par["n_cells"],
        "n_pcs": par["n_pcs"],
        "target_library_size": target,
        "obs_group": par["obs_group"],
        "obs_batch": par["obs_batch"] or "",
    }

    logger.info("Writing %s", par["output"])
    output = Path(par["output"])
    if par["output_compression"]:
        uncompressed = output.with_name(output.stem + "_uncompressed.h5mu")
        mu.MuData({par["modality"]: pseudobulk}).write_h5mu(uncompressed)
        compress_h5mu(uncompressed, output, compression=par["output_compression"])
        uncompressed.unlink()
    else:
        mu.MuData({par["modality"]: pseudobulk}).write_h5mu(output)


if __name__ == "__main__":
    main()
