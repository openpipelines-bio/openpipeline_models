import json
import sys
from pathlib import Path

import mudata as mu
import numpy as np
import pandas as pd
from scipy import sparse

## VIASH START
par = {
    "input": "pseudobulk.h5mu",
    "modality": "rna",
    "obs_group": "perturbation_group",
    "source_group": "disease",
    "perturbations": "perturbations.tsv",
    "kg_sentences": "kg_sentences.json",
    "mean_delta": None,
    "knockdown_all": False,
    "source_mode": "mean",
    "max_sources": None,
    "seed": 0,
    "n_source_genes": 1000,
    "prompts_per_file": 100,
    "output": "prompts",
    "output_files": "prompt_files.csv",
}
meta = {"resources_dir": "src/utils"}
## VIASH END

sys.path.append(meta["resources_dir"])
from setup_logger import setup_logger  # noqa: E402
from cellgemma_genes import cell_sentence  # noqa: E402

logger = setup_logger()

# word for word from the CellGemma model card (Getting Started, step 2)
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
GENE_TYPES = {
    "knockdown": "Gene knockdown: ",
    "activation": "Gene activation: ",
    "cytokine": "",
}
TYPES = [*GENE_TYPES, "drug", "text"]
COLUMNS = ["id", "type", "name", "gene", "smiles", "concentration", "description"]


def build_prompt(perturbation_text, source, baseline, genes):
    n = par["n_source_genes"]
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {cell_sentence(source, genes, n)}\n\n"
        f"Mean Global prediction: {cell_sentence(baseline, genes, n)}\n"
        "Target: "
    )


def read_perturbations():
    if not par["perturbations"]:
        return pd.DataFrame(columns=COLUMNS)
    table = pd.read_csv(
        par["perturbations"], sep="\t", dtype=str, keep_default_na=False
    )
    missing = [c for c in ["id", "type"] if c not in table.columns]
    if missing:
        raise ValueError(
            f"Columns {missing} not found in {par['perturbations']}. "
            f"Available: {list(table.columns)}"
        )
    for column in COLUMNS:
        if column not in table.columns:
            table[column] = ""
    table = table[COLUMNS].apply(lambda column: column.str.strip())
    table["type"] = table["type"].str.lower()
    unknown = sorted(set(table["type"]) - set(TYPES))
    if unknown:
        raise ValueError(f"Unknown perturbation types {unknown}. Choose from {TYPES}.")
    duplicated = table.loc[table["id"].duplicated(), "id"].tolist()
    if duplicated or (table["id"] == "").any():
        raise ValueError(
            f"Perturbation ids must be unique and not empty; duplicated: {duplicated}"
        )
    return table


def perturbation_text(row, kg):
    """The perturbation block of the prompt, or None when it cannot be built."""
    if row["type"] in GENE_TYPES:
        genes = [g.strip().upper() for g in row["gene"].split("+") if g.strip()]
        missing = [g for g in genes if g not in kg]
        if not genes or missing:
            logger.warning(
                "Skipping %s: genes %s have no knowledge graph sentence",
                row["id"],
                missing or "(none given)",
            )
            return None
        return "\n".join(GENE_TYPES[row["type"]] + kg[g].strip() for g in genes)
    if row["type"] == "drug":
        if not row["name"] or not row["concentration"]:
            raise ValueError(f"Drug {row['id']} needs a name and a concentration.")
        lines = [f"Drug name: {row['name']}"]
        if row["smiles"]:
            lines.append(f"Drug SMILES: {row['smiles']}")
        else:
            logger.warning("Drug %s has no SMILES", row["id"])
        lines.append(f"Concentration: {row['concentration']}")
        if row["description"]:
            lines.append(f"Drug description: {row['description']}")
        return "\n".join(lines)
    if not row["name"]:
        raise ValueError(f"Text perturbation {row['id']} needs a name.")
    return row["name"]


def read_sources(adata):
    if par["obs_group"] not in adata.obs.columns:
        raise ValueError(
            f"Column '{par['obs_group']}' not found in .obs. "
            f"Available: {list(adata.obs.columns)}"
        )
    selected = (
        adata.obs[par["obs_group"]].astype(str) == par["source_group"]
    ).to_numpy()
    if not selected.any():
        raise ValueError(
            f"No pseudobulk has '{par['source_group']}' in '{par['obs_group']}'."
        )
    values = adata.X[selected]
    values = values.toarray() if sparse.issparse(values) else np.asarray(values)
    names = adata.obs_names[selected].astype(str)
    mean = values.mean(axis=0)
    if par["source_mode"] == "mean":
        return mean, {f"{par['source_group']}_mean": mean}
    order = np.arange(values.shape[0])
    if par["max_sources"] and par["max_sources"] < values.shape[0]:
        rng = np.random.default_rng(par["seed"])
        order = np.sort(rng.choice(values.shape[0], par["max_sources"], replace=False))
    return mean, {names[i]: values[i] for i in order}


def main():
    adata = mu.read_h5ad(par["input"], mod=par["modality"])
    genes = [str(g).upper() for g in adata.var_names]
    mean_source, sources = read_sources(adata)
    logger.info("%i source profiles over %i genes", len(sources), len(genes))

    kg = {}
    if par["kg_sentences"]:
        with open(par["kg_sentences"], encoding="utf-8") as handle:
            kg = {k.upper(): v for k, v in json.load(handle).items()}

    table = read_perturbations()
    if par["knockdown_all"]:
        if not kg:
            raise ValueError("--knockdown_all needs --kg_sentences.")
        expressed = [g for g, v in zip(genes, mean_source) if v > 0 and g in kg]
        knockdowns = pd.DataFrame(
            {"id": [f"knockdown_{g}" for g in expressed], "type": "knockdown"}
        )
        knockdowns["gene"] = expressed
        knockdowns = knockdowns.reindex(columns=COLUMNS, fill_value="")
        knockdowns = knockdowns[~knockdowns["id"].isin(table["id"])]
        logger.info("Adding %i knockdowns of expressed genes", knockdowns.shape[0])
        table = pd.concat([table, knockdowns], ignore_index=True)
    if any(t in GENE_TYPES for t in table["type"]) and not kg:
        raise ValueError(
            "Knockdown, activation and cytokine perturbations need --kg_sentences."
        )

    texts = {row["id"]: perturbation_text(row, kg) for _, row in table.iterrows()}
    table = table[[texts[i] is not None for i in table["id"]]]
    if table.empty:
        raise ValueError("No perturbation left to build a prompt for.")

    delta = np.zeros(len(genes))
    if par["mean_delta"]:
        with open(par["mean_delta"], encoding="utf-8") as handle:
            mean_delta = {k.upper(): float(v) for k, v in json.load(handle).items()}
        delta = np.array([mean_delta.get(g, 0.0) for g in genes])
        logger.info(
            "Mean delta from %s covers %i of %i genes",
            par["mean_delta"],
            sum(g in mean_delta for g in genes),
            len(genes),
        )
    else:
        logger.info("No --mean_delta: the mean shift is zero")

    out_dir = Path(par["output"])
    out_dir.mkdir(parents=True, exist_ok=True)
    files, handle, n_prompts = [], None, 0
    for source_id, source in sources.items():
        baseline = np.maximum(0.0, source + delta)
        for _, row in table.iterrows():
            if n_prompts % par["prompts_per_file"] == 0:
                if handle:
                    handle.close()
                name = f"prompts_{len(files) + 1:05d}"
                files.append((name, f"{name}.jsonl"))
                handle = open(out_dir / files[-1][1], "w", encoding="utf-8")
            record = {
                "prompt_id": f"{row['id']}|{source_id}",
                "perturbation_id": row["id"],
                "type": row["type"],
                "name": row["name"],
                "gene": row["gene"],
                "source_id": source_id,
                "prompt": build_prompt(texts[row["id"]], source, baseline, genes),
            }
            handle.write(json.dumps(record) + "\n")
            n_prompts += 1
    handle.close()
    pd.DataFrame(files, columns=["name", "filename"]).to_csv(
        par["output_files"], index=False
    )
    logger.info(
        "Wrote %i prompts (%i perturbations x %i sources) in %i files",
        n_prompts,
        table.shape[0],
        len(sources),
        len(files),
    )


if __name__ == "__main__":
    main()
