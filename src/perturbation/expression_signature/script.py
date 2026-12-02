import sys

import mudata as mu
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import false_discovery_control, mannwhitneyu, norm

## VIASH START
par = {
    "input": "pseudobulk.h5mu",
    "modality": "rna",
    "obs_group": "perturbation_group",
    "group_disease": "disease",
    "group_healthy": "healthy",
    "min_pseudobulks": 2,
    "output": "signature.tsv",
}
meta = {"resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from setup_logger import setup_logger  # noqa: E402

logger = setup_logger()


def main():
    adata = mu.read_h5ad(par["input"], mod=par["modality"])
    if par["obs_group"] not in adata.obs.columns:
        raise ValueError(
            f"Column '{par['obs_group']}' not found in .obs. "
            f"Available: {list(adata.obs.columns)}"
        )
    values = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    values = values.astype(np.float64)
    groups = adata.obs[par["obs_group"]].astype(str).to_numpy()
    disease = values[groups == par["group_disease"]]
    healthy = values[groups == par["group_healthy"]]
    for name, block in [("disease", disease), ("healthy", healthy)]:
        if block.shape[0] < par["min_pseudobulks"]:
            raise ValueError(
                f"The {name} group has {block.shape[0]} pseudobulks, "
                f"need at least {par['min_pseudobulks']}."
            )
    logger.info(
        "Testing %i genes: %i disease versus %i healthy pseudobulks",
        values.shape[1],
        disease.shape[0],
        healthy.shape[0],
    )

    # a gene with one value everywhere has no test; give it p = 1
    constant = np.ptp(np.vstack([disease, healthy]), axis=0) == 0
    pvalue = np.ones(values.shape[1])
    statistic = np.full(values.shape[1], disease.shape[0] * healthy.shape[0] / 2)
    if (~constant).any():
        test = mannwhitneyu(
            disease[:, ~constant],
            healthy[:, ~constant],
            alternative="two-sided",
            method="asymptotic",
            axis=0,
        )
        pvalue[~constant] = test.pvalue
        statistic[~constant] = test.statistic
    direction = np.sign(statistic - disease.shape[0] * healthy.shape[0] / 2)
    score = direction * norm.isf(pvalue / 2)

    signature = pd.DataFrame(
        {
            "gene": adata.var_names.astype(str),
            "lfc": disease.mean(axis=0) - healthy.mean(axis=0),
            "score": score,
            "pvalue": pvalue,
            "qvalue": false_discovery_control(pvalue, method="bh"),
            "mean_disease": disease.mean(axis=0),
            "mean_healthy": healthy.mean(axis=0),
        }
    ).sort_values(["score", "lfc"], ascending=False, kind="stable")
    logger.info(
        "%i genes with qvalue < 0.05: %i up, %i down in disease",
        int((signature["qvalue"] < 0.05).sum()),
        int(((signature["qvalue"] < 0.05) & (signature["score"] > 0)).sum()),
        int(((signature["qvalue"] < 0.05) & (signature["score"] < 0)).sum()),
    )
    signature.to_csv(par["output"], sep="\t", index=False)


if __name__ == "__main__":
    main()
