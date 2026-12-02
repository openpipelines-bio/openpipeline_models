workflow run_wf {
  take:
  input_ch

  main:
  prompts_ch = input_ch
    | map {id, state ->
      if (!workflow.stubRun) {
        assert state.perturbations || state.knockdown_all :
          "Give --perturbations, --knockdown_all or both."
        assert !(state.signature && state.readout_gene) :
          "Give --signature or --readout_gene, not both."
      }
      def new_state = state + ["kg_sentences": state.model.resolve("kg_sentences.json")]
      // no signature is computed when one is given or a readout gene is scored
      if (state.signature || state.readout_gene) {
        new_state = new_state.findAll { k, v -> k != "output_signature" }
      }
      [id, new_state]
    }
    // 1. disease / healthy / unused labels from the clusterings
    | label_cells.run(
      fromState: [
        "input": "input",
        "modality": "modality",
        "obs_cluster": "obs_cluster",
        "obs_reference": "obs_reference",
        "disease_clusters": "disease_clusters",
        "disease_reference_clusters": "disease_reference_clusters",
        "healthy_clusters": "healthy_clusters",
        "healthy_reference_clusters": "healthy_reference_clusters",
      ],
      toState: ["labelled": "output"]
    )
    // 2. QC of both groups; the selected cells are aggregated next
    | sample_cells.run(
      fromState: [
        "input": "labelled",
        "modality": "modality",
        "input_layer": "layer",
        "var_gene_names": "var_gene_names",
        "skip_qc": "skip_qc",
        "nmads": "nmads",
        "nmads_mt": "nmads_mt",
        "pct_mt_max": "pct_mt_max",
        "min_genes": "min_genes",
        "n_disease_cells": "n_disease_cells",
        "seed": "sample_seed",
      ],
      toState: ["labelled": "output"]
    )
    // 3. micro-pseudobulks on the CellGemma gene vocabulary
    | to_cellgemma_pseudobulk.run(
      fromState: [
        "input": "labelled",
        "modality": "modality",
        "input_layer": "layer",
        "var_gene_names": "var_gene_names",
        "obs_batch": "obs_batch",
        "gene_vocabulary": "kg_sentences",
        "n_cells": "n_cells",
        "n_pcs": "n_pcs",
        "max_cells_per_chunk": "max_cells_per_chunk",
        "target_library_size": "target_library_size",
        "min_pseudobulks": "min_pseudobulks",
        "output": "output_pseudobulk",
      ],
      args: [
        "obs_group": "perturbation_group",
        "groups": ["disease", "healthy"],
        "obs_filter": "perturbation_selected",
      ],
      toState: ["output_pseudobulk": "output"]
    )
    // 4. disease versus healthy signature, unless one was given
    | expression_signature.run(
      runIf: {id, state -> !state.signature && !state.readout_gene},
      fromState: [
        "input": "output_pseudobulk",
        "modality": "modality",
        "output": "output_signature",
      ],
      toState: ["output_signature": "output", "signature": "output"]
    )
    // 5. one prompt per perturbation and source profile, in batches
    | cellgemma_prompt.run(
      fromState: [
        "input": "output_pseudobulk",
        "modality": "modality",
        "perturbations": "perturbations",
        "kg_sentences": "kg_sentences",
        "mean_delta": "mean_delta",
        "knockdown_all": "knockdown_all",
        "source_mode": "source_mode",
        "max_sources": "max_sources",
        "n_source_genes": "n_source_genes",
        "prompts_per_file": "batch_size",
        "output": "output_prompts",
      ],
      toState: ["output_prompts": "output", "prompt_files": "output_files"]
    )

  // with --dry_run, stop after the prompts
  dry_run_ch = prompts_ch
    | filter {id, state -> state.dry_run}
    | map {id, state ->
      def not_run = ["output_generated", "output_ranked", "output_top"]
      [id, state.findAll { k, v -> !(k in not_run) }]
    }

  // 6. one event per prompt file, generated on a GPU
  generated_ch = prompts_ch
    | filter {id, state -> !state.dry_run}
    | flatMap {id, state ->
      state.prompt_files.splitCsv(header: true)
        .sort { it.name }
        .collect { row ->
          [
            "${id}_${row.name}".toString(),
            state + [
              "run_id": id,
              "prompt_file": state.output_prompts.resolve(row.filename),
            ]
          ]
        }
    }
    | cellgemma_generate.run(
      fromState: [
        "input": "prompt_file",
        "model": "model",
        "n_repeats": "n_repeats",
        "temperature": "temperature",
        "max_new_tokens": "max_new_tokens",
        "forward_batch_size": "forward_batch_size",
        "seed": "generate_seed",
      ],
      toState: ["generated": "output"]
    )

  // 7. gather the prompt files, score and rank the perturbations
  scored_ch = generated_ch
    | map {id, state -> [state.run_id, state]}
    | groupTuple(sort: { a, b -> a.prompt_file.name <=> b.prompt_file.name })
    | map {id, states ->
      [id, states[0] + ["output_generated": states.collect { it.generated }]]
    }
    | cellgemma_score.run(
      fromState: [
        "input": "output_generated",
        "signature": "signature",
        "readout_gene": "readout_gene",
        "readout_direction": "readout_direction",
        "signature_column": "signature_column",
        "signature_max_qvalue": "signature_max_qvalue",
        "top_n": "top_n",
        "output_ranked": "output_ranked",
        "output_top": "output_top",
      ],
      toState: ["output_ranked": "output_ranked", "output_top": "output_top"]
    )

  output_ch = dry_run_ch.mix(scored_ch)
    | setState([
      "output_pseudobulk",
      "output_signature",
      "output_prompts",
      "output_generated",
      "output_ranked",
      "output_top",
    ])

  emit:
  output_ch
}
