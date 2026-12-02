openpipeline_models x.x.x (unreleased)

## NEW FUNCTIONALITY

* `transform/geneformer_tokenize`: added a component to tokenize raw counts into Geneformer rank value encodings, stored in `.obsm` (PR #3).

* `dimred/geneformer_embeddings_extract`: added a component to extract Geneformer cell embeddings from tokenized cells into `.obsm`, on a GPU when available (PR #3).

* `workflows/integration/geneformer_leiden`: added a workflow to embed cells with a pretrained Geneformer model, followed by neighbour calculations, leiden clustering and UMAP (PR #4).

* `perturbation/label_cells`, `perturbation/sample_cells`, `perturbation/compute_centroids`, `perturbation/geneformer_virtual_cells`, `perturbation/similarity_shift`, `perturbation/rank_genes`: added components for an in silico single-gene knockout with Geneformer: label and select the disease and healthy cells, compute their centroids, build knockout virtual cells in token space, score their cosine similarity shift towards both centroids and rank the genes (PR #5).

* `workflows/perturbation/geneformer_insilico`: added a workflow to rank the single-gene knockouts that move disease cells towards the healthy state, scattered over batches of disease cells (PR #6).

* `convert/from_h5mu_to_geneformer_dataset`, `annotate/geneformer_classifier_hyperopt`, `annotate/geneformer_classifier_train`, `annotate/geneformer_classifier_evaluate`: added components to fine-tune a Geneformer cell classifier: split the labelled cells per donor into train, eval and test sets, search the hyperparameters with Ray Tune, train the final model and evaluate it on the test set (PR #7).

* `workflows/embedding_model/geneformer_finetune`: added a workflow to fine-tune a Geneformer model on disease and healthy cells, with one hyperparameter search per number of frozen layers (PR #7).

* `convert/to_cellgemma_pseudobulk`, `perturbation/expression_signature`, `transform/cellgemma_prompt`, `perturbation/cellgemma_generate`, `perturbation/cellgemma_score`: added components for a CellGemma virtual perturbation screen: aggregate cells into balanced k-means micro-pseudobulks, compute a disease versus healthy signature, build CellGemma prompts for knockdowns, activations, cytokines and drugs, generate the ranked gene lists on a GPU and rank the perturbations by replicate-consistent signature reversal (PR #9).

* `perturbation/combine_screens`: added a component to combine ranked screens, e.g. a CellGemma and a Geneformer screen, by the harmonic mean of their normalised ranks; not part of any workflow (PR #9).

* `workflows/perturbation/cellgemma_screen`: added a workflow to screen perturbations with CellGemma from disease and healthy clusters, with a `--dry_run` that stops before the GPU step (PR #10).

## MINOR CHANGES

* `dimred/geneformer_embeddings_extract`: accept a fine-tuned Geneformer cell classifier as `--model`; the model type is read from its `config.json` (PR #7).

* Geneformer docker engine: install `ray[tune]` and `datasets~=3.6` for the fine-tuning, and make the classifier training and evaluation run on a CPU-only node (PR #7).
