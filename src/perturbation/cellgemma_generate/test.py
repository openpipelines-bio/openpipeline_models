import json
import sys

import pandas as pd
import pytest

## VIASH START
meta = {
    "executable": "./target/executable/perturbation/cellgemma_generate/cellgemma_generate",
    "resources_dir": "resources_test",
    "config": "./src/perturbation/cellgemma_generate/config.vsh.yaml",
}
## VIASH END

MODEL = f"{meta['resources_dir']}/cellgemma/tiny_random_cellgemma"
N_REPEATS = 3


def reference_parse(text, vocabulary):
    """parse_genes of the CellGemma model card, keeping the first listing of a
    gene and the order of the completion."""
    genes = []
    for token in text.split():
        if token.startswith("+") or token.startswith("-"):
            gene = token[1:].upper()
            if gene in vocabulary and gene not in [g for g, _ in genes]:
                genes.append((gene, 1 if token[0] == "+" else -1))
    return genes


@pytest.fixture
def vocabulary():
    with open(f"{MODEL}/kg_sentences.json", encoding="utf-8") as handle:
        return {k.upper() for k in json.load(handle)}


@pytest.fixture
def prompts_path(tmp_path):
    records = [
        {
            "prompt_id": "knockdown_CD74|disease_mean",
            "perturbation_id": "knockdown_CD74",
            "type": "knockdown",
            "name": "",
            "gene": "CD74",
            "source_id": "disease_mean",
            "prompt": "Gene knockdown: CD74\nCD74 functional MIF\n\n"
            "Source: CD74 B2M LYZ\n\nMean Global prediction: CD74 B2M LYZ\nTarget: ",
        },
        {
            "prompt_id": "pano|disease_mean",
            "perturbation_id": "pano",
            "type": "drug",
            "name": "Panobinostat",
            "gene": "",
            "source_id": "disease_mean",
            "prompt": "Drug name: Panobinostat\nConcentration: 0.5 uM\n\n"
            "Source: FTL ACTB\n\nMean Global prediction: FTL ACTB\nTarget: ",
        },
    ]
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def run(run_component, prompts_path, tmp_path, *extra, seed="0"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    output, text = tmp_path / "generated.tsv", tmp_path / "generated.jsonl"
    run_component(
        [
            "--input",
            prompts_path,
            "--model",
            MODEL,
            "--n_repeats",
            str(N_REPEATS),
            "--forward_batch_size",
            "2",
            "--max_new_tokens",
            "40",
            "--seed",
            seed,
            "--output",
            output,
            "--output_text",
            text,
            *extra,
        ]
    )
    generated = pd.read_csv(
        output, sep="\t", dtype={"response_gene": str}, keep_default_na=False
    )
    with open(text, encoding="utf-8") as handle:
        texts = [json.loads(line) for line in handle]
    return generated, texts


def test_generate_and_parse(run_component, prompts_path, tmp_path, vocabulary):
    generated, texts = run(run_component, prompts_path, tmp_path)
    assert list(generated.columns) == [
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
    # every prompt and repeat is present, also when no gene was parsed
    pairs = set(zip(generated["prompt_id"], generated["repeat"]))
    assert pairs == {
        (p, r)
        for p in ["knockdown_CD74|disease_mean", "pano|disease_mean"]
        for r in range(N_REPEATS)
    }
    assert len(texts) == 2 * N_REPEATS
    knockdown = generated[generated["perturbation_id"] == "knockdown_CD74"]
    assert (knockdown["target_gene"] == "CD74").all()
    assert (knockdown["type"] == "knockdown").all()

    # the table is the model card parse of the raw completions
    n_genes = 0
    for record in texts:
        expected = reference_parse(record["text"], vocabulary)
        replicate = generated[
            (generated["prompt_id"] == record["prompt_id"])
            & (generated["repeat"] == record["repeat"])
        ].sort_values("rank")
        if not expected:
            assert replicate[["rank", "response_gene", "sign"]].values.tolist() == [
                [0, "", 0]
            ]
            continue
        n_genes += len(expected)
        assert list(replicate["rank"]) == list(range(1, len(expected) + 1))
        assert list(zip(replicate["response_gene"], replicate["sign"])) == expected
    # the tiny model favours + / - and gene tokens, so some genes are parsed
    assert n_genes > 0, [t["text"] for t in texts]


def test_seed(run_component, prompts_path, tmp_path):
    first, first_texts = run(run_component, prompts_path, tmp_path / "a")
    again, again_texts = run(run_component, prompts_path, tmp_path / "b")
    other, other_texts = run(run_component, prompts_path, tmp_path / "c", seed="7")
    assert [t["text"] for t in first_texts] == [t["text"] for t in again_texts]
    pd.testing.assert_frame_equal(first, again)
    assert [t["text"] for t in first_texts] != [t["text"] for t in other_texts]


def test_prediction_independent_of_position(run_component, prompts_path, tmp_path):
    """A prompt gets the same predictions wherever it is in the prompt file,
    so the result does not depend on the batching of the workflow."""
    lines = prompts_path.read_text(encoding="utf-8").splitlines(keepends=True)
    reversed_path = tmp_path / "reversed.jsonl"
    reversed_path.write_text("".join(reversed(lines)), encoding="utf-8")
    _, first = run(run_component, prompts_path, tmp_path / "a")
    _, second = run(run_component, reversed_path, tmp_path / "b")

    def by_prompt(texts):
        return {(t["prompt_id"], t["repeat"]): t["text"] for t in texts}

    assert by_prompt(first) == by_prompt(second)


def test_gene_vocabulary(run_component, prompts_path, tmp_path):
    vocabulary = tmp_path / "genes.txt"
    vocabulary.write_text("cd74\nB2M\nLYZ\n", encoding="utf-8")
    generated, _ = run(
        run_component, prompts_path, tmp_path, "--gene_vocabulary", vocabulary
    )
    assert set(generated["response_gene"]) <= {"CD74", "B2M", "LYZ", ""}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
