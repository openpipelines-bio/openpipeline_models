import json
import sys
import time
import zlib
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

## VIASH START
par = {
    "input": "prompts_00001.jsonl",
    "model": "cellgemma-e4b",
    "gene_vocabulary": None,
    "n_repeats": 10,
    "temperature": 0.7,
    "max_new_tokens": 8192,
    "forward_batch_size": 10,
    "dtype": "auto",
    "seed": 0,
    "output": "generated.tsv",
    "output_text": None,
}
meta = {"resources_dir": "src/utils", "cpus": None}
## VIASH END

sys.path.append(meta["resources_dir"])
from setup_logger import setup_logger  # noqa: E402
from cellgemma_genes import read_vocabulary  # noqa: E402

logger = setup_logger()

# the Gemma 4 turn format of the CellGemma model card
TEMPLATE = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
END_OF_TURN = "<turn|>"
COLUMNS = [
    "prompt_id",
    "perturbation_id",
    "type",
    "name",
    "target_gene",
    "source_id",
    "repeat",
    "rank",
    "response_gene",
    "sign",
]


def parse_genes(text, vocabulary):
    """Signed genes of a completion, in order, as in the model card's
    parse_genes; a gene listed again later is dropped."""
    genes, seen = [], set()
    for token in text.split():
        if token[0] not in "+-":
            continue
        gene = token[1:].upper()
        if gene in vocabulary and gene not in seen:
            seen.add(gene)
            genes.append((gene, 1 if token[0] == "+" else -1))
    return genes


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        logger.info("Generating on cuda (%s)", torch.cuda.get_device_name(0))
    else:
        if meta.get("cpus"):
            torch.set_num_threads(int(meta["cpus"]))
        logger.warning(
            "No CUDA device visible, generating on the CPU with %i threads",
            torch.get_num_threads(),
        )
    dtype = par["dtype"]
    if dtype == "auto":
        dtype = "bfloat16" if device == "cuda" else "float32"
    tokenizer = AutoTokenizer.from_pretrained(par["model"])
    model = AutoModelForCausalLM.from_pretrained(
        par["model"], dtype=getattr(torch, dtype)
    )
    model = model.to(device).eval()
    logger.info("Loaded %s (%s) from %s", type(model).__name__, dtype, par["model"])
    return tokenizer, model


def generate(tokenizer, model, prompt, seed):
    """`--n_repeats` completions of one prompt."""
    inputs = tokenizer(
        TEMPLATE.format(prompt=prompt), return_tensors="pt", add_special_tokens=False
    ).to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    end_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(END_OF_TURN)]
    torch.manual_seed(seed)
    completions = []
    while len(completions) < par["n_repeats"]:
        n = min(par["forward_batch_size"], par["n_repeats"] - len(completions))
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=par["max_new_tokens"],
                do_sample=True,
                temperature=par["temperature"],
                num_return_sequences=n,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=end_ids,
            )
        completions += [
            tokenizer.decode(output[n_prompt:], skip_special_tokens=True).strip()
            for output in outputs
        ]
    return n_prompt, completions


def main():
    with open(par["input"], encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    logger.info("Read %i prompts from %s", len(records), par["input"])

    vocabulary_path = par["gene_vocabulary"] or str(
        Path(par["model"]) / "kg_sentences.json"
    )
    vocabulary = set(read_vocabulary(vocabulary_path))
    logger.info("Gene vocabulary of %i genes from %s", len(vocabulary), vocabulary_path)

    tokenizer, model = load_model()
    rows, texts = [], []
    for index, record in enumerate(records):
        start = time.time()
        # the seed depends on the prompt id only, not on its position, so a
        # prediction does not change with the way the prompts are batched
        seed = (par["seed"] + zlib.crc32(record["prompt_id"].encode("utf-8"))) % 2**32
        n_prompt, completions = generate(tokenizer, model, record["prompt"], seed)
        base = {
            "prompt_id": record["prompt_id"],
            "perturbation_id": record["perturbation_id"],
            "type": record.get("type", ""),
            "name": record.get("name", ""),
            "target_gene": record.get("gene", ""),
            "source_id": record.get("source_id", ""),
        }
        n_genes = []
        for repeat, text in enumerate(completions):
            genes = parse_genes(text, vocabulary)
            n_genes.append(len(genes))
            if not genes:
                rows.append(
                    {
                        **base,
                        "repeat": repeat,
                        "rank": 0,
                        "response_gene": "",
                        "sign": 0,
                    }
                )
            for rank, (gene, sign) in enumerate(genes, start=1):
                rows.append(
                    {
                        **base,
                        "repeat": repeat,
                        "rank": rank,
                        "response_gene": gene,
                        "sign": sign,
                    }
                )
            texts.append({**base, "repeat": repeat, "text": text})
        logger.info(
            "Prompt %i/%i %s: %i prompt tokens, %s genes per repeat, %.1f s",
            index + 1,
            len(records),
            record["prompt_id"],
            n_prompt,
            n_genes,
            time.time() - start,
        )

    pd.DataFrame(rows, columns=COLUMNS).to_csv(par["output"], sep="\t", index=False)
    if par["output_text"]:
        with open(par["output_text"], "w", encoding="utf-8") as handle:
            for text in texts:
                handle.write(json.dumps(text) + "\n")


if __name__ == "__main__":
    main()
