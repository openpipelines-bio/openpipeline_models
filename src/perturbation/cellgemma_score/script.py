import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

## VIASH START
par = {
    "input": ["generated_00001.tsv"],
    "signature": "signature.tsv",
    "readout_gene": None,
    "signature_column": "score",
    "signature_max_qvalue": None,
    "readout_direction": "up",
    "top_n": None,
    "output_ranked": "screen_ranked.csv",
    "output_top": "screen_top.csv",
    "output_replicates": None,
}
meta = {"resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from setup_logger import setup_logger  # noqa: E402

logger = setup_logger()

EPSILON = 1e-3
KEY = ["prompt_id", "repeat"]
META = ["perturbation_id", "type", "name", "target_gene", "source_id"]
OUTPUT_COLUMNS = [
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


def read_generated():
    table = pd.concat(
        [
            pd.read_csv(
                path, sep="\t", dtype={"response_gene": str}, keep_default_na=False
            )
            for path in par["input"]
        ],
        ignore_index=True,
    )
    required = KEY + META + ["rank", "response_gene", "sign"]
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise ValueError(f"Columns {missing} not found in the generated gene lists.")
    table["response_gene"] = table["response_gene"].astype(str).str.upper()
    return table


def response_values(listed):
    """sign x (L - rank + 1) / L of the listed genes of one replicate."""
    n_listed = listed.shape[0]
    return listed["sign"].to_numpy() * (
        (n_listed - listed["rank"].to_numpy() + 1) / n_listed
    )


class Reversal:
    """Minus the Spearman correlation between a sparse response and a signature.

    The response is zero for every unlisted signature gene. The ranks of a
    vector with only L nonzero entries are known in closed form, so a
    replicate costs O(L) instead of O(number of signature genes)."""

    def __init__(self, signature):
        ranks = rankdata(signature.to_numpy())
        centred = ranks - ranks.mean()
        self.n_genes = centred.shape[0]
        self.norm = np.sqrt((centred**2).sum())
        self.centred = pd.Series(centred, index=signature.index)

    def __call__(self, genes, values):
        in_signature = np.isin(genes, self.centred.index)
        values, genes = values[in_signature], genes[in_signature]
        if values.shape[0] == 0 or self.norm == 0:
            return 0.0
        n = self.n_genes
        negative, positive = values < 0, values > 0
        n_negative, n_positive = int(negative.sum()), int(positive.sum())
        n_zero = n - n_negative - n_positive
        ranks = np.zeros(values.shape[0])
        ranks[negative] = rankdata(values[negative])
        ranks[positive] = n_negative + n_zero + rankdata(values[positive])
        mid = (n + 1) / 2
        centred_response = ranks - mid
        centred_zero = n_negative + (n_zero + 1) / 2 - mid
        response_norm = np.sqrt((centred_response**2).sum() + n_zero * centred_zero**2)
        if response_norm == 0:
            return 0.0
        signature = self.centred[genes].to_numpy()
        covariance = ((centred_response - centred_zero) * signature).sum()
        return -covariance / (response_norm * self.norm)


def read_signature():
    signature = pd.read_csv(par["signature"], sep="\t")
    for column in ["gene", par["signature_column"]]:
        if column not in signature.columns:
            raise ValueError(
                f"Column '{column}' not found in {par['signature']}. "
                f"Available: {list(signature.columns)}"
            )
    if par["signature_max_qvalue"] is not None:
        if "qvalue" not in signature.columns:
            raise ValueError("--signature_max_qvalue needs a 'qvalue' column.")
        signature = signature[signature["qvalue"] < par["signature_max_qvalue"]]
    signature = signature.dropna(subset=[par["signature_column"]])
    signature["gene"] = signature["gene"].astype(str).str.upper()
    signature = signature.drop_duplicates("gene").set_index("gene")
    if signature.shape[0] < 2:
        raise ValueError(f"The signature has {signature.shape[0]} genes, need 2.")
    logger.info("Signature of %i genes", signature.shape[0])
    return signature[par["signature_column"]]


def score_replicates(table):
    if bool(par["signature"]) == bool(par["readout_gene"]):
        raise ValueError("Give exactly one of --signature and --readout_gene.")
    if par["signature"]:
        scorer = Reversal(read_signature())
    else:
        readout = par["readout_gene"].upper()
        direction = 1.0 if par["readout_direction"] == "up" else -1.0

        def scorer(genes, values):
            hit = genes == readout
            return direction * float(values[hit][0]) if hit.any() else 0.0

    rows = []
    for key, replicate in table.groupby(KEY, sort=False):
        listed = replicate[replicate["response_gene"] != ""]
        listed = listed.drop_duplicates("response_gene").sort_values("rank")
        score = 0.0
        if not listed.empty:
            score = scorer(listed["response_gene"].to_numpy(), response_values(listed))
        rows.append(
            {
                **dict(zip(KEY, key)),
                **replicate.iloc[0][META].to_dict(),
                "n_genes": listed.shape[0],
                "score": score,
            }
        )
    return pd.DataFrame(rows)


def main():
    table = read_generated()
    replicates = score_replicates(table)
    logger.info(
        "Scored %i replicates of %i perturbations; %i generations listed no gene",
        replicates.shape[0],
        replicates["perturbation_id"].nunique(),
        int((replicates["n_genes"] == 0).sum()),
    )
    if par["output_replicates"]:
        replicates.to_csv(par["output_replicates"], index=False)

    grouped = replicates.groupby("perturbation_id", sort=False)
    ranked = grouped[["type", "name", "target_gene"]].first()
    ranked["mean"] = grouped["score"].mean()
    ranked["sd"] = grouped["score"].std(ddof=1).fillna(0.0)
    ranked["n_replicates"] = grouped["score"].size()
    ranked["t"] = ranked["mean"] / np.maximum(
        ranked["sd"] / np.sqrt(ranked["n_replicates"]), EPSILON
    )
    spread = ranked["t"].std(ddof=1)
    if ranked.shape[0] > 1 and spread > 0:
        ranked["z"] = (ranked["t"] - ranked["t"].mean()) / spread
    else:
        ranked["z"] = 0.0
    ranked["pass"] = (ranked["mean"] > 0) & (ranked["z"] > 0)
    ranked = (
        ranked.reset_index()
        .sort_values(["t", "perturbation_id"], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )
    ranked["rank"] = np.arange(ranked.shape[0]) + 1
    ranked = ranked[OUTPUT_COLUMNS]

    if par["top_n"] is not None:
        top = ranked.iloc[: par["top_n"]]
    else:
        top = ranked[ranked["pass"]]
    logger.info(
        "Ranked %i perturbations, %i pass, %i in the top table",
        ranked.shape[0],
        int(ranked["pass"].sum()),
        top.shape[0],
    )
    ranked.to_csv(par["output_ranked"], index=False)
    top.to_csv(par["output_top"], index=False)


if __name__ == "__main__":
    main()
