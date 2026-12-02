import sys

import numpy as np
import pandas as pd

## VIASH START
par = {
    "input": ["cellgemma_ranked.csv", "geneformer_ranked.csv"],
    "names": ["cellgemma", "geneformer"],
    "id_columns": ["target_gene", "gene_name"],
    "rank_columns": ["rank"],
    "join": "inner",
    "top_n": None,
    "output": "combined.csv",
}
meta = {"resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from setup_logger import setup_logger  # noqa: E402

logger = setup_logger()


def per_screen(values, argument, n_screens):
    if len(values) == 1:
        return values * n_screens
    if len(values) != n_screens:
        raise ValueError(
            f"--{argument} has {len(values)} values for {n_screens} screens; "
            "give one, or one per screen."
        )
    return values


def read_screen(path, name, id_column, rank_column):
    screen = pd.read_csv(path, dtype={id_column: str})
    for column in [id_column, rank_column]:
        if column not in screen.columns:
            raise ValueError(
                f"Column '{column}' not found in {path}. "
                f"Available: {list(screen.columns)}"
            )
    screen = screen[[id_column, rank_column]].dropna()
    screen.columns = ["id", f"{name}_rank"]
    screen["id"] = screen["id"].astype(str)
    # an id ranked more than once (e.g. one gene from several perturbations)
    # keeps its best rank
    screen = screen.sort_values(f"{name}_rank", kind="stable").drop_duplicates("id")
    screen[f"{name}_normalised_rank"] = screen[f"{name}_rank"] / screen.shape[0]
    logger.info("Screen %s: %i ids from %s", name, screen.shape[0], path)
    return screen.set_index("id")


def main():
    n_screens = len(par["input"])
    if n_screens < 2:
        raise ValueError("Give at least two screens to combine.")
    names = par["names"] or [f"screen_{i + 1}" for i in range(n_screens)]
    if len(names) != n_screens or len(set(names)) != n_screens:
        raise ValueError("--names needs one unique name per screen.")
    id_columns = per_screen(par["id_columns"], "id_columns", n_screens)
    rank_columns = per_screen(par["rank_columns"], "rank_columns", n_screens)

    screens = [
        read_screen(path, name, id_column, rank_column)
        for path, name, id_column, rank_column in zip(
            par["input"], names, id_columns, rank_columns
        )
    ]
    combined = pd.concat(screens, axis=1, join=par["join"])
    normalised = [f"{name}_normalised_rank" for name in names]
    combined[normalised] = combined[normalised].fillna(1.0)
    combined["harmonic_mean"] = n_screens / (1.0 / combined[normalised]).sum(axis=1)
    combined["score"] = -np.log10(combined["harmonic_mean"])
    combined = (
        combined.rename_axis("id")
        .reset_index()
        .sort_values(["score", "id"], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )
    combined.insert(0, "rank", np.arange(combined.shape[0]) + 1)
    columns = ["rank", "id", "score", "harmonic_mean"]
    for name in names:
        columns += [f"{name}_rank", f"{name}_normalised_rank"]
    combined = combined[columns]
    if par["top_n"]:
        combined = combined.iloc[: par["top_n"]]
    logger.info("Combined %i ids (%s join)", combined.shape[0], par["join"])
    combined.to_csv(par["output"], index=False)


if __name__ == "__main__":
    main()
