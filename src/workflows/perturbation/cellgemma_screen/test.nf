nextflow.enable.dsl=2

include { cellgemma_screen } from params.rootDir + "/target/nextflow/workflows/perturbation/cellgemma_screen/main.nf"

params.resources_test = params.rootDir + "/resources_test"

workflow test_wf {

  resources_test = file(params.resources_test)
  // tiny random model with the real tokenizer and vocabulary; its
  // predictions are meaningless, see resources_test_scripts/cellgemma.sh
  model = resources_test.resolve("cellgemma/tiny_random_cellgemma")
  input = resources_test.resolve("pbmc_1k_protein_v3/pbmc_1k_protein_v3_mms.h5mu")

  shared = [
    input: input,
    model: model,
    var_gene_names: "gene_symbol",
    obs_cluster: "harmony_integration_leiden_1.0",
    disease_clusters: ["0"],
    healthy_clusters: ["1"],
    skip_qc: true,
    n_pcs: 10,
  ]

  output_ch = Channel.fromList([
      // full run: computed signature, 5 perturbations in files of 2
      shared + [
        id: "signature_test",
        perturbations: resources_test.resolve("cellgemma/perturbations.tsv"),
        mean_delta: resources_test.resolve("cellgemma/mean_delta_global.json"),
        batch_size: 2,
        n_repeats: 2,
        max_new_tokens: 20,
        forward_batch_size: 2,
      ],
      // dry run: knockdown of every expressed gene, 2 sources, no generation
      shared + [
        id: "dry_run_test",
        knockdown_all: true,
        source_mode: "each",
        max_sources: 2,
        batch_size: 1000,
        readout_gene: "CD74",
        dry_run: true,
      ],
    ])
    | map{ state -> [state.id, state] }
    | cellgemma_screen
    | view { output ->
      assert output.size() == 2 : "Outputs should contain two elements; [id, state]"
      def id = output[0]
      def state = output[1]
      assert state instanceof Map : "State should be a map. Found: ${state}"
      assert state.output_pseudobulk.isFile() : "'output_pseudobulk' should be a file."
      assert state.output_prompts.isDirectory() : "'output_prompts' should be a directory."
      def prompt_files = state.output_prompts.listFiles().findAll { it.name.endsWith(".jsonl") }

      if (id == "signature_test") {
        assert prompt_files.size() == 3 : "5 prompts in files of 2, got ${prompt_files.size()} files"
        assert state.output_signature.isFile() : "the signature should be computed"
        assert state.output_signature.readLines()[0] ==
          "gene\tlfc\tscore\tpvalue\tqvalue\tmean_disease\tmean_healthy"

        assert state.output_generated instanceof List : "'output_generated' should be a list"
        assert state.output_generated.size() == 3 : "one table per prompt file"
        def ranked = state.output_ranked.readLines()
        assert ranked[0] == "rank,perturbation_id,type,name,target_gene,mean,sd,n_replicates,t,z,pass"
        assert ranked.size() == 6 : "expected 5 ranked perturbations, got ${ranked.size() - 1}"
        assert ranked.drop(1).every { it.split(",")[7] == "2" } : "2 repeats of 1 source each"
        assert state.output_top.isFile()
      } else if (id == "dry_run_test") {
        def n_prompts = prompt_files.sum { it.readLines().size() }
        assert n_prompts > 1000 && n_prompts % 2 == 0 : "2 sources per knockdown, got $n_prompts prompts"
        assert prompt_files.size() == Math.ceil(n_prompts / 1000) : "files of 1000 prompts"
        assert !state.output_ranked : "a dry run should not rank"
        assert !state.output_generated : "a dry run should not generate"
        assert !state.output_signature : "no signature with --readout_gene"
      } else {
        assert false : "unexpected id $id"
      }
      "Output: $output"
    }
    | toSortedList({a, b -> a[0] <=> b[0]})
    | map { output_list ->
      assert output_list.size() == 2 : "output channel should contain 2 events"
    }
}
