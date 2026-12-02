#!/bin/bash

set -eo pipefail

# get the root of the directory
REPO_ROOT=$(git rev-parse --show-toplevel)

# ensure that the command below is run from the root of the repository
cd "$REPO_ROOT"

ID=cellgemma
OUT=resources_test/$ID

# The CellGemma model (google/cellgemma-e4b) is 15.6 GB and needs a GPU, so the
# tests use a tiny randomly initialised model with the same architecture
# (Gemma4ForCausalLM), the real tokenizer and the real gene vocabulary
# (kg_sentences.json). Its predictions are meaningless; it only exercises the
# code. Pinned to one commit of the model repository.
COMMIT=6212145e0131d3744171739ea5232afc6aaa7c76
MODEL_URL="https://huggingface.co/google/cellgemma-e4b/resolve/$COMMIT"
DOWNLOAD_DIR="$OUT/download"
MODEL_DIR="$OUT/tiny_random_cellgemma"

mkdir -p "$DOWNLOAD_DIR" "$MODEL_DIR"
for file in config.json generation_config.json tokenizer.json tokenizer_config.json \
  kg_sentences.json decoders/k562/mean_delta_global.json; do
  target="$DOWNLOAD_DIR/$(basename "$file")"
  if [ ! -s "$target" ]; then
    echo "Downloading $file"
    wget -q "$MODEL_URL/$file" -O "$target"
  fi
done
cp "$DOWNLOAD_DIR/mean_delta_global.json" "$OUT/mean_delta_global.json"

# The tiny model is built with the transformers version of the cellgemma
# engine, inside the docker image of perturbation/cellgemma_generate.
BUILD_DIR=$(mktemp -d)
viash build src/perturbation/cellgemma_generate/config.vsh.yaml \
  --setup cachedbuild -o "$BUILD_DIR"
rm -r "$BUILD_DIR"
IMAGE=ghcr.io/openpipelines-bio/openpipeline_models/perturbation/cellgemma_generate:latest

# genes of the pbmc_1k_protein_v3 test data whose tokens the tiny model favours
GENES=CD74,B2M,LYZ,S100A9,CD3E,MS4A1,NKG7,GNLY,HLA-DRA,FTL,TMSB4X,ACTB

# resources_test can be a symlink, so mount its resolved path separately
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HF_HOME=/tmp/hf \
  -v "$REPO_ROOT/resources_test_scripts:/scripts:ro" \
  -v "$(realpath "$OUT"):/out" \
  "$IMAGE" \
  python /scripts/cellgemma_tiny_model.py \
    --source /out/download \
    --output /out/tiny_random_cellgemma \
    --genes "$GENES"

# A small perturbation catalogue covering every prompt type.
cat > "$OUT/perturbations.tsv" << 'EOF'
id	type	name	gene	smiles	concentration	description
knockdown_CD74	knockdown		CD74
knockdown_MYC	knockdown		MYC
activation_IFNG_TNF	activation		IFNG+TNF
cytokine_IFNG	cytokine		IFNG
panobinostat	drug	Panobinostat		Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1	0.5 uM	A histone deacetylase inhibitor.
EOF

rm -r "$DOWNLOAD_DIR"

# The workflow tests also use the shared pbmc_1k_protein_v3 dataset, which is
# created by resources_test_scripts/pbmc_1k_protein_v3.sh in openpipelines-bio/openpipeline.

# aws s3 sync --profile di "$OUT" "s3://openpipelines-data/$ID" --delete --dryrun
