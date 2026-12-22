# ClimateCheck 2027: staged execution plan

## What comes from the diagram

`ClimateCheck_2027_Proposed_Architecture.drawio` labels itself as research design that has not been benchmarked. The named model families, top-200/500 candidate range, adaptive fusion, late interaction, and low-confidence LLM route are hypotheses or optional branches. They are not validated settings. This plan keeps them configurable and compares them on held-out validation data.

The diagram's leakage guardrails are treated as requirements: query only with the German or Levantine Arabic claim, never recover an original English claim, keep parallel variants of one claim in the same split, and mine negatives from training data only. The user's request is to organize the work into stages and language/model branches, run independent work concurrently where allowed, and instrument it so bottlenecks can be confirmed.

## Account and hardware operating mode

The operator confirmed that all six Kaggle accounts are controlled by one person. Kaggle's Terms say one person may not have, control, or operate more than one Kaggle account. Therefore this plan uses one account and one active notebook session. Do not fan jobs out over the six accounts.

The configured Kaggle accelerator is T4x2: two separate T4 GPUs, each with its own 16 GB memory. They do not form a pooled 32 GB device. The two GPUs may run independent batches or workers inside one session only after a pilot confirms that the code, memory use, and CPU/data-loader load benefit. Notebook dependencies still run in DAG order; AR and DE jobs are serialized by default. See Kaggle's [Terms of Use](https://www.kaggle.com/terms) and [Notebook technical specifications](https://www.kaggle.com/docs/notebooks).

## Stage graph

| Stage | Branch | Work | Inputs | Outputs / gate |
|---|---|---|---|---|
| S00 | shared | Inventory files, inspect schemas/IDs/labels, verify corpus revision and claim-language split; record counts and disk sizes. | Official train/test claims and publications | `preflight.json`; stop on missing columns, duplicate IDs, or test labels |
| S10 | shared | Normalize title + abstract without changing `abstract_id`; build one reusable BM25 index. | S00 + corpus | normalized corpus manifest and BM25 index |
| S11 | shared | Encode corpus once and build dense index; write sharded vectors only if profiling shows build time or memory needs it. | S00 + corpus + pinned encoder | dense index and model/data manifest |
| S20 | shared training | Group split by `claim_id`; keep official test claims out. | S00 train claims | immutable train/validation split |
| S21 | shared training (optional) | Mine hard negatives from training claims only; exclude known positives and record unjudged-pair policy. | S10/S11 + S20 | negative-pair artifact for adaptation |
| S30-de / S30-ar | language branches | Run sparse and original-query dense retrieval; optionally translated-query dense and late interaction. Save branch rankings before fusion. | S10/S11 + S20 | ranked candidate tables with per-branch scores and timings |
| S40-de / S40-ar | language branches | Compare fixed RRF first; then weighted fusion and candidate-k settings; compare pretrained/fine-tuned cross encoder. Fine-tuning may use S21. | S30 + S20; optional S21 | Task 1 rankings and validation metrics by language |
| S50-de / S50-ar | language branches | Extract evidence sentences and train/evaluate the NLI baseline on labeled pairs; keep LLM route off until a baseline exists. | S20 + S40 | per-pair labels and classwise diagnostics |
| S60 | shared evaluation | Evaluate Task 2 end-to-end, including retrieval misses; validate the official submission schema before export. | S40/S50 | final validation report and submission artifact |

S10, S11, and S20 have no dependency on each other after S00 and can be scheduled as the first independent jobs in a multi-person team. S21 and language retrieval branches can then start after their input artifacts are ready. Language branches are independent after shared artifacts. With one Kaggle account, save checkpoints and execute one notebook at a time; use both GPUs only within one stage if the pilot justifies it.

## Notebook layout and handoff

Use one notebook per stage/branch, named by the IDs above under `notebooks/2027/`. Every notebook reads the same pinned `pipeline_2027.yaml`, receives a `run_id`, and writes only to `outputs/runs/<run_id>/<stage-id>/`. A stage is complete only when it writes:

- `manifest.json`: stage ID, branch, parent artifact IDs, code revision, input dataset revision/hash, model name/revision, seed, and output file hashes.
- `stage_metrics.json`: wall time, rows/tokens per second, peak process RAM, sampled GPU utilization/memory, and PyTorch peak allocated/reserved GPU memory when available.
- The stage's artifact(s), with stable `abstract_id` and no raw claim text in telemetry.

Downstream notebooks consume versioned artifacts, not transient state from another kernel. Never put Kaggle credentials in notebooks or artifacts.

## Single-operator run order

1. Run S00 on CPU and fix data/schema issues before requesting a GPU.
2. Run S10, S11, and S20 once, cache their outputs. If S11 is the dominant stage, shard corpus encoding and merge the index; otherwise keep a single build to avoid duplicate I/O.
3. Run the S30-de/ar retrieval baselines. Start with BM25 + dense original-query retrieval; enable optional methods one at a time. Run S21 only before domain adaptation.
4. Run S40-de and S40-ar. Use the same candidate-k/fusion grid for both languages and tune only on validation.
5. Run S50-de and S50-ar, then S60. Do not train on official test claims or report test-set gold scores as validation.
6. Keep each stage below the configured 8-hour target, checkpoint long jobs, and save intermediate artifacts before a Kaggle session ends.

## Bottleneck confirmation

No bottleneck is confirmed yet: the proposed architecture has no timing results and this machine does not have the Kaggle T4x2 runtime. Run one representative pilot for S10, S11, S30, S40, and S50. Instrument these substeps separately: data read, tokenization, corpus encoding, index build/load, retrieval, fusion, reranking, and NLI. Compare wall time, throughput, CPU/RAM, sampled GPU utilization/memory, and PyTorch peak memory.

Use these observations to decide the next experiment: CPU pinned while GPU idle indicates data loading/tokenization or indexing overhead; GPU continuously busy with growing queues indicates model compute; high GPU memory with low throughput calls for smaller batches; low use of both GPUs means multi-GPU scheduling is unlikely to help. Re-measure after any optimization. Keep optional late interaction and LLM routing disabled until the measured baseline shows a need.

## Experiment order

1. Retrieval baselines: BM25, dense original query, fixed RRF, cross encoder.
2. Retrieval ablations: translated query, adaptive/weighted RRF, candidate-k, optional late interaction.
3. Domain adaptation: hard-negative reranker and optional retriever fine-tuning, trained using training claims only.
4. Verification: multilingual NLI baseline, then evidence window and confidence-routing ablations.

Compare Task 1 normalized mean of Recall@2/5/10 and B-Pref separately for DE and AR. Compare Task 2 end-to-end macro-F1 separately for DE and AR. A candidate retrieval improvement is not a Task 2 improvement unless the end-to-end metric also improves.
