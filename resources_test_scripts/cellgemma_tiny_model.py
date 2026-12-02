"""Build a tiny, randomly initialised CellGemma model for the tests.

Keeps the real CellGemma tokenizer, vocabulary size and generation config, and
shrinks every other dimension, so the model runs on a CPU in seconds. Its
output is meaningless; it only exercises the generation and parsing code.

A random model of this size samples arbitrary tokens, and gene tokens decode
without a space, so it hardly ever produces a parseable `+GENE -GENE` list.
The model is therefore made a bigram model that alternates a sign and a gene,
like the real model's output:
  - every weight except the token embedding and the final norm is zero, so the
    residual stream is the embedding of the current token
  - only `+`, `-`, the genes of --genes and the newline get a non-zero
    embedding: signs point along -d1, genes and the newline along +d1, each
    with a small own direction
  - the final norm keeps only d1 and flips it, so after a sign the genes score
    highest and after a gene (or the newline that ends the prompt) the signs
The embedding is tied, so the same rows are the output embedding.

Usage, inside the cellgemma engine image (see cellgemma.sh):
  python cellgemma_tiny_model.py --source <dir with the downloaded files>
    --output <dir> --genes MYC,TP53,...
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

COPIED = [
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "kg_sentences.json",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--genes", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    source, output = Path(args.source), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config.update(
        {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "hidden_size_per_layer_input": 4,
            "num_kv_shared_layers": 0,
            "per_layer_config": {},
            "sliding_window": 16,
        }
    )
    config = AutoConfig.for_model(**config)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(source)
    # chr(0x2581) is the SentencePiece word boundary: "+" or "-" after a space
    space = chr(0x2581)
    signs = tokenizer.convert_tokens_to_ids([space + "+", space + "-"])
    genes = args.genes.split(",")
    gene_ids = tokenizer.convert_tokens_to_ids(genes)
    unknown = [
        t
        for t, i in zip([space + "+", space + "-"] + genes, signs + gene_ids)
        if i == tokenizer.unk_token_id
    ]
    if unknown:
        raise ValueError(f"Tokens {unknown} are not in the tokenizer.")
    (newline,) = tokenizer("\n", add_special_tokens=False)["input_ids"]

    hidden = config.hidden_size
    if hidden < 2 + len(signs) + len(gene_ids):
        raise ValueError("hidden_size is too small for the number of genes.")
    scale, own = 10.0, 3.0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name not in ("model.embed_tokens.weight", "model.norm.weight"):
                parameter.zero_()
        embedding = model.model.embed_tokens.weight
        embedding.zero_()
        for i, token in enumerate(signs):
            embedding[token, 1] = -scale
            embedding[token, 2 + i] = own
        for i, token in enumerate(gene_ids):
            embedding[token, 1] = scale
            embedding[token, 2 + len(signs) + i] = own
        embedding[newline, 1] = scale
        norm = torch.zeros(hidden)
        norm[1] = -1.0
        model.model.norm.weight.copy_(norm)
    model.save_pretrained(output)
    for name in COPIED:
        shutil.copyfile(source / name, output / name)
    print(
        f"Wrote a {sum(p.numel() for p in model.parameters())} parameter model to {output}"
    )


if __name__ == "__main__":
    main()
