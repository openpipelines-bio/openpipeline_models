"""Gene vocabulary and cell sentence helpers shared by the CellGemma components."""

import json
from pathlib import Path

import numpy as np


def read_vocabulary(path):
    """Read gene symbols, upper case, in file order.

    Accepts a JSON object (its keys, as in `kg_sentences.json`), a JSON array,
    or a text file with one symbol per line.
    """
    text = Path(path).read_text(encoding="utf-8")
    try:
        content = json.loads(text)
    except json.JSONDecodeError:
        content = text.splitlines()
    if isinstance(content, dict):
        symbols = content.keys()
    elif isinstance(content, list):
        symbols = content
    else:
        raise ValueError(
            f"Gene vocabulary {path} must be a JSON object, a JSON array or a "
            "text file with one gene symbol per line."
        )
    symbols = [str(s).strip().upper() for s in symbols]
    return list(dict.fromkeys(s for s in symbols if s))


def cell_sentence(values, genes, n_genes):
    """The top `n_genes` genes with a value above zero, highest first.

    Ties keep the order of `genes`, so the sentence is deterministic.
    """
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(-values, kind="stable")
    order = order[values[order] > 0][:n_genes]
    return " ".join(genes[i] for i in order)
