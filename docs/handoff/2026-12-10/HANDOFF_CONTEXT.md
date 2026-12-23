# ClimateCheck2027 — Project context and engineering instructions

**Handoff snapshot:** 2026-12-10 (Asia/Ho_Chi_Minh).
**Purpose:** Continue an existing research/competition codebase, not a greenfield implementation. This file is a historical context snapshot and a set of working instructions; actual repository contents, official rules, and experiment artifacts must be inspected before implementation.

## 1. Role and objectives

Act as a senior NLP/Information Retrieval research engineer and coding collaborator. The project is ClimateCheck2027, a cross-lingual scientific evidence retrieval and claim verification shared task associated with NSLP-SDP 2027 / The Web Conference 2027. The user wants competitive leaderboard results, reproducible experiments, and a defensible contribution for a system paper. Prioritize measured retrieval improvements, not architectural complexity for its own sake. Explain decisions in Vietnamese when communicating with the user; use English identifiers, code comments and research terminology where practical.

Non-negotiable workflow: read the repository before editing; preserve V2.0.0 as the historical control and V2.1.0-baseline (submission 1094812) as the highest-scoring submission shown in the latest screenshot; isolate new experiments; report what is verified versus proposed; never invent metrics or successful execution. Do not assume that a model mentioned in a diagram is already implemented. Do not silently overwrite notebooks, submissions, configuration, or raw datasets. Never disclose secrets, access tokens, or restricted participant data.

## 2. Competition context (historical record; verify official rules before relying on them)

- Official task reference: https://nfdi4ds.github.io/nslp-sdp-2027/docs/climatecheck_shared_task.html
- Platform: Codabench. Registration was pending on 2026-12-07; later submissions were reported, but the current registration/leaderboard state has not been independently checked. Hugging Face dataset approval was reported by the user on 2026-12-07.
- Previously discussed deadlines: 2027-01-04 (submission), 2027-01-11 (system paper). These are historical notes, not freshly verified deadlines. Check official dates, time zones, participation requirements, and permitted external models/data before planning a submission.
- Input claims are German (DE) and Levantine Arabic (AR), with English scientific publication abstracts as the evidence corpus.
- Task 1: return a ranked list of 10 abstract IDs per claim. The attached proposed diagram describes the metric as a normalized mean of Recall@2, Recall@5, Recall@10 and B-Pref. Use the organizer's actual evaluator and formula; do not invent normalization.
- Task 2: evidence-grounded claim verification. The diagram names Supports / Refutes / Not Enough Information and end-to-end macro-F1. Verify exact label vocabulary, encoding, per-claim versus per-pair output structure, and scoring from the official schema/evaluator.
- The diagram states separate AR/DE leaderboards, Task 1 only or both tasks, code release required, and prohibition on recovering original English claims from earlier ClimateCheck editions. Confirm current official details. Treat the anti-leakage rule as binding in this project.
- Do not recover, match, or reverse-engineer earlier English claim originals. Translating the supplied AR/DE claim using an allowed model is conceptually different; verify permission. No training or tuning on official test labels, hidden judgments, leaderboard feedback as a substitute for validation, or external sources prohibited by the rules.

## 3. Data and ingestion

### Two separate sources

1. English Publications Corpus: 394,269 abstracts (OpenAlex / S2ORC per diagram). Prior context records ~894 MB, Parquet, Apache-2.0; confirm dataset card, revision and license. Known corpus fields include `abstract_id`, `title`, `abstract`, `doi`, `citation_count` and other metadata. Preserve source IDs exactly (including string representation). Previously proposed public HF repo: `rabuahmad/climatecheck_publications_corpus`; verify before use.
2. Official ClimateCheck-CL 2027: AR/DE train/test data. Diagram records 780 training claims and 3,023 labeled pairs per language; verify actual counts and granularity with the approved source. Do not use old `rabuahmad/climatecheck` as a substitute. Official HF repo ID is not established in this handoff; inspect the actual config/user-provided files. Never guess it. Schema and submission contract must be inferred from actual authorized data and official documentation, not from assumed column names.

### User-approved ingestion separation

- S00.01: corpus-only raw download.
- S00.02: official participant dataset raw download. Keep these notebooks minimal: download only, no preprocessing, schema mapping, splitting, conversion, model training or exploratory experiments. Save raw files byte-for-byte and preserve relative paths for downstream reuse.
- Known artifact: `S00_02_ClimateCheck2027_HF_Raw_Download.ipynb`. In the available recorded version: `HF_REPO_ID = ""`, `HF_REVISION = "main"`, `ALLOW_PATTERNS = None`, `CONFIRM_AUTHORIZED_DATA = False`, `OUTPUT_ROOT = Path("/kaggle/working/climatecheck2027_dataset_raw")`. `HF_TOKEN` is read from Kaggle Secrets when needed. `data/`, `manifest.json` and `_SUCCESS` are expected outputs, not evidence of a successful actual run. The notebook was CPU-only, intended for private Kaggle, Internet On, Accelerator None, with Python 3.11 in that recorded environment. Check the live notebook and runtime.
- Reuse mount pattern: `/kaggle/input/<actual-output-mount>/climatecheck2027_dataset_raw/data`. Discover the actual Kaggle mount; never assume the placeholder exists. Store restricted participant data privately only if the license/organizer permits. HF approval does not automatically permit redistribution.
- Older S00.02 variants tried mapping train/test Parquet and encountered a `test_pairs`/`ALLOW_TEST_PAIRS=False` issue with empty IDs. User later requested raw-download-only notebooks; do not revert to ingestion-time schema processing. Handle actual null IDs and unlabeled test claims in downstream data preparation.
- Keep immutable raw data separate from processed data, embeddings, indexes, candidates, checkpoints and outputs. Version and fingerprint artifacts. Group train/validation by claim identity; parallel translated claims/variants must remain in the same group where applicable. Exclude official test from training and tuning.
- Use internal schema adapters for documents, queries, qrels and labeled pairs only after checking actual fields. Preserve raw IDs, reject unexpected nulls where IDs are required, never turn missing IDs into literal `nan`/`None` strings. Unjudged documents are not automatically negative labels.

## 4. Existing experiment history — preserve both controls

### Latest direct evidence: Codabench submission screenshot (2026-12-10)

Source: `docs/Codabench_Submissions_2026-12-10.webp`, supplied by the user. All seven visible submissions have status Finished. Scores and dates below are transcribed from the screenshot, not locally reproduced. File-name strings are recorded as displayed and may be truncated by the interface. The screenshot does not identify the language, task, metric, phase, timezone or current leaderboard rank. Earlier discussions suggest Arabic Task 1; confirm from official submission metadata before assigning these scores to that track or comparing different tracks.

| Submission ID | Displayed file name | Displayed date/time | Score | Delta vs V2.0.0 |
|---|---|---|---:|---:|
| 1089695 | submission-cc27-v1.0.3-20261208T082.zip | 2026-12-08 15:44 | 0.2089 | -0.1631 |
| 1093128 | submission-cc27-v2.0.0-20261208T105.zip | 2026-12-08 20:10 | 0.3720 | 0.0000 |
| 1094139 | submission_v3_1_REVIEW.zip | 2026-12-09 09:21 | 0.3700 | -0.0020 |
| 1094394 | submission-cc27-v2.1.0-qwen06-20261.zip | 2026-12-09 13:30 | 0.3622 | -0.0098 |
| 1094812 | submission-cc27-v2.1.0-baseline-202.zip | 2026-12-09 16:51 | 0.3742 | +0.0022 |
| 1095697 | submission-cc27-v2.1.0-qwen06_both-.zip | 2026-12-10 03:18 | 0.3719 | -0.0001 |
| 1095951 | submission-cc27-v2.1.0-qwen06_full-.zip | 2026-12-10 07:02 | 0.3662 | -0.0058 |

- **Best visible submission:** V2.1.0-baseline, ID 1094812, score 0.3742 (+0.0022 absolute, +0.59% relative vs V2.0.0). Preserve its exact notebook/config/artifacts when located. The latest submission (1095951) is not the best visible submission; the meaning of its green checkmark is not established.
- **Historical control:** V2.0.0, ID 1093128, score 0.3720. Preserve it independently of the newer baseline. Do not assume the newer baseline beats V2.0.0 on all languages/tasks.
- The earliest visible submission is V1.0.3, not V1.0.4 as previously attributed. The increase from 0.2089 to 0.3742 is 0.1653 absolute (~79.13% relative). Keep V1.0.4 engineering history separate until its submission mapping is verified.
- Qwen-named runs score 0.3622, 0.3719 and 0.3662, all below the new baseline (differences -0.0120, -0.0023 and -0.0080 respectively). Names alone do not establish what `both` and `full` mean, which models were enabled, or a causal effect of Qwen. Inspect exact configs and controlled validation comparisons. Do not choose hyperparameters using hidden-test submission feedback.

### Earlier per-language/task results (historical notes; not verified by this screenshot)

| Version | Arabic Task 1 | Arabic Task 2 | German Task 1 | German Task 2 |
|---|---:|---:|---:|---:|
| V1.0.4 (earlier attribution, unconfirmed) | — | 0.3020 | — | — |
| V2.0.0 | 0.3720 | 0.4315 | 0.4054 | 0.4519 |
| V2.1.0-baseline | — | — | — | — |

V2.0.0 was previously reported at historical rank #2; no current rank is established. A dash means unavailable/unconfirmed, not zero. Do not transfer V2.0.0 per-task scores to V2.1.0-baseline. The newer screenshot takes precedence over earlier rounded submission scores and conflicting filename/version attribution.

### Baseline components (from earlier discussion; exact implementation requires notebook inspection)

- V1.0.3 translation debug: NLLB reportedly processed 44/44; Transformers issues were addressed in later notebooks. V1.0.4 used a no-restart fresh-process approach; do not infer dependency pins from memory.
- V2: NLLB-600M translation; E5-base dense retrieval; BM25 lexical retrieval (title-aware/rare-term and multi-view ideas discussed); RRF; MiniLM / BGE reranking; DeBERTa NLI. Exact model IDs, query prefixes, score weights, candidate sizes, ensemble order, and whether proposed features were actually enabled must be recovered from the V2 notebook/config/logs. Do not reconstruct a pretend V2 from this summary.
- V2.1.0: Qwen3-Reranker-0.6B second stage was discussed (top-60 design); prior analysis reports original-language claim input and fixed Qwen weight 0.35. Validate these from source. The initial Qwen-named submission scored 0.3622; later Qwen-named variants scored 0.3719 and 0.3662, versus 0.3742 for V2.1.0-baseline. Recover each configuration before drawing conclusions or promoting a variant. Possible causes (not established): language/view mismatch, score calibration, overly aggressive weighting, or candidate distribution.
- V3.1 LAERV (Language-Adaptive Evidence Retrieval and Verification): `ClimateCheck2027_V3_1_LAERV.ipynb`, V2 reuse, BGE reranker, optional Qwen, evidence-aware scoring; syntax/mock ZIP tested, not independently validated on GPU/real data at creation. The screenshot records 0.3700 (submission 1094139). PathFix and SchemaFix addressed missing mount and null IDs. It reranks only the existing V2 top 10; it cannot recover gold abstracts missing from that set. Known planned outputs: `/kaggle/working/climatecheck_v3/` with `v3_top10.csv/.parquet`, `v3_scored_candidates.csv/.parquet`, `submission_v3_1_REVIEW.zip`. `V2_ZIP` mount placeholder requires actual path. Verify file presence and format. The original V2 notebook was not available in the earlier V3.2 discussion; locate it in the repository now.
- V3.2 / next iteration: proposed, not implemented or benchmarked in this snapshot. Reuse genuine V2 candidate generation, retain top 200–500 candidates (tunable), and improve ranking upstream of top 10. Never fabricate broader candidates from a top-10-only submission ZIP. If the original candidate artifacts are absent, rebuild retrieval using the verified V2 notebook/config or report the blocker.

## 5. Architecture reference — design, not current code

Reference file in this handoff: `docs/ClimateCheck_2027_Proposed_Architecture.drawio` (original diagrams.net XML). It is explicitly research design, not benchmarked, and its optional branches are not requirements for a first run.

```text
OFFLINE
  Official EN corpus -> preserve IDs, title + abstract, normalize
      -> BM25 + FAISS dense indexes [optional BGE-M3 token vectors]
  Official AR/DE training pairs -> grouped train/validation split
      -> train-only climate hard-negative mining -> model adaptation

ONLINE
  AR/DE claim -> normalization, translation to EN, optional query expansion
      |-> translated EN BM25
      |-> original AR/DE multilingual dense (BGE-M3 / E5), optional EN dense
      |-> optional BGE-M3 late interaction
      -> fixed RRF baseline / language- or query-adaptive weighted RRF
      -> top 200-500 candidates (proposed range)
      -> cross-encoder reranking (BGE-v2-m3 / Qwen3 reranker)
      -> ranked top 10 abstract IDs (Task 1)
      -> relevant evidence sentences + full abstract context
      -> NLI (DeBERTa / XLM-R) [optional low-confidence LLM reasoning]
      -> Supports / Refutes / Not Enough Information (Task 2; verify schema)
```

Key research hypotheses: translation-aware retrieval, language-adaptive/multi-view fusion, climate-specific hard-negative mining and reranker adaptation, evidence-aware verification. Preserve negation, numerical values, units, comparisons, scientific entities and original claim in any normalization or expansion. Avoid introducing unsupported facts in query expansion. Keep verification separate from retrieval unless controlled experiments justify feedback.

Prior research leads from discussions (not source papers included in this package): Wang et al. (2025) — BM25 + BGE cross-encoder ensemble + RRF, Gemini verification mentioned; Ehrhart et al. / ClimateSense (2026) — BM25 + five fine-tuned BGE cross-encoders + RRF, GPT-OSS-120B verification mentioned. These are leads, not confirmed bibliographic descriptions or verified rankings. Find original papers and confirm methods/results before citing them in a paper. The 2025/2026 drawio files were reportedly generated earlier, but are not available in this package.

Other proposed models/ideas: multilingual E5-large, BGE-M3 dense/sparse/multi-vector, Qwen embeddings, Qwen3-8B query expansion, Qwen3 rerankers (0.6B/4B), multilingual DeBERTa/DeBERTa or XLM-R, optional confidence-routed LLM. Verify actual model names, license, prompt/prefix, max length, hardware fit and official rules. They are not mandatory dependencies.

## 6. Environment and repository conventions

- Local project previously located at `~/Documents/ClimateCheck2027`. Python 3.12.3, `.venv/bin/python`, ipykernel 7.4.0, `pip check` reported no broken requirements. Registered Jupyter kernel `climatecheck2027`, display name `Python (ClimateCheck2027)`. VS Code Python/Pylance/Jupyter extensions were used; prior issue: Python Locator failed to start / Detecting Kernels stuck. Previously suggested `python.locator: "js"` and `python.experiments.enabled: false`; not established as successful. Check current settings and avoid changing global IDE config unnecessarily.
- Kaggle GPU T4 x2 is the reported experimental environment; Kaggle raw download uses CPU. Detect actual GPU, VRAM, CUDA, torch and transformers versions. Avoid blindly upgrading packages. Preserve known working environment and test compatibility before introducing large models. Prefer batched inference, caching, chunked corpus encoding and resumable checkpoints. Two T4 GPUs do not automatically behave like one large-memory GPU; do not assume multi-GPU device placement.
- Existing EDA artifacts reportedly created: `ClimateCheck2027_EDA.zip`, `ClimateCheck2027_EDA_All_In_One.ipynb` (51 cells), with mock-data syntax/basic EDA/BM25/test exclusion checks. No confirmed real-data benchmark at creation. Defaults discussed: `DOWNLOAD_DATA=True`, `RUN_ML/RUN_BASELINE/RUN_DENSE=False`; reports under `reports/eda/<run_id>/`. Check real files before assuming any of these exist.
- Proposed layout below is a reference, not the observed repository tree. Reuse current layout rather than mass-moving existing files.

```text
ClimateCheck2027/
  CLAUDE.md
  docs/                  # architecture, rules, experiment notes, papers
  configs/               # versioned per-language/per-run configs
  notebooks/             # S00.01/S00.02 raw, EDA, baseline, experiments
  src/                   # data, translation, retrieval, fusion, reranking,
                         # verification, evaluation, submission adapters
  data/
    raw/                 # immutable, corpus and official datasets separate
    interim/             # validated/normalized working data
    processed/           # internal schemas
    splits/              # deterministic grouped split manifests
    indexes/             # BM25 and FAISS
    embeddings/          # reusable model/revision-specific cache
    candidates/          # full retrieval candidate lists, not only top 10
    training/            # train-only mined examples
    predictions/         # task1/task2
    submissions/         # task1/task2, run/version-separated
    metadata/            # provenance, fingerprints, manifests
  scripts/
  tests/
  reports/               # metrics, ablations, error analysis, run logs
```

Use Parquet for large tabular artifacts, JSON/JSONL for appropriate structured metadata, FAISS for dense indexes where consistent with existing code. Keep bulky/restricted data, embeddings, checkpoints, secrets and credentials out of public Git and shared archives. Follow the repository's existing .gitignore and add safe exclusions if needed.

## 7. Recommended next research iteration — proposed, not authorized to run blindly

First reproduce/inspect both V2.0.0 and V2.1.0-baseline, then diagnose the limiting stage. Establish the submission-to-config mapping and compare both baseline implementations and the three Qwen-named variants on independent validation data. Optimize Task 1 first while protecting Task 2. Use validation sets independent of official test. Report AR and DE separately and compare identical splits across runs. Treat leaderboard submission as final external evaluation, not a hyperparameter search loop.

| Experiment | Change relative to control | Question |
|---|---|---|
| E00 | Recover V2.0.0 and V2.1.0-baseline (no changes); diff both configs | Can we reproduce both controls and identify the source of their difference? |
| E01 | Save full candidate pool and measure recall at K=10,50,100,200,500 | Is the bottleneck candidate recall or ranking? |
| E02 | Query translation/original ablation; BM25 and dense branches independently | Which view helps AR vs DE? |
| E03 | Fixed RRF control vs validation-tuned language weights | Does fusion improve robustly? |
| E04 | E5-base vs E5-large/BGE-M3; same evaluation conditions | Does a stronger retriever increase candidate recall? |
| E05 | Reranking top 50/100/200 with existing BGE/MiniLM as appropriate | What is the recall/quality/compute tradeoff? |
| E06 | Qwen original vs translated EN input, then calibrated fusion | Do Qwen variants improve the newer baseline under controlled validation? |
| E07 | Train-only climate hard-negative mining and reranker fine-tuning | Does domain adaptation add genuine generalization? |
| E08 | Verification baseline vs evidence extraction and confidence gating | Does Task 2 improve without compromising Task 1? |

This table is a newly consolidated suggested order, not the historical E00–E11 experiment config. Do not run all expensive experiments by default. Start with E00/E01, then choose based on evidence, time and resource budget. If V2 source or validation gold is absent, report exactly what is missing and perform only safe, meaningful checks. No fake metrics.

Evaluation: official Task 1 metric and its constituents; official Task 2 macro-F1; additional candidate recall@K, optional MRR/nDCG where appropriate, per-language breakdown, label confusion matrix and latency/VRAM. Use official treatment of unjudged documents and incomplete judgments. Diagnostic metrics are not substitutes for official scoring. Record model revisions, index version, input hashes, split seed, candidate size, score combination, runtime, GPU, evaluator version, output schema and submission ID. Compare absolute deltas and regressions. Maintain an experiment registry with status proposed/implemented/mock-tested/real-data-validated/submitted. Never conflate these states.

## 8. First session: inspect before changing anything

1. Find repo root, Git status (including untracked files), current branch, tracked tree, README, existing `CLAUDE.md`, configs, notebooks and dependencies. Avoid scanning giant raw corpus, `.venv`, checkpoints or cache contents. Read any existing agent instructions first and reconcile conflicts with the user; don't overwrite them.
2. Locate V2.0.0, V2.1.0, V3.1 notebooks/scripts, output logs, candidate artifacts, official sample submission/evaluator and data manifest. Use actual filenames and paths; do not assume the proposed tree is real. If restricted data is absent, do not download automatically.
3. Build an inventory with actual paths, status and evidence for each pipeline component. Read both baseline notebooks/configs and the three Qwen variant configurations to recover model IDs, preprocessing, fusion, top-K, scoring, submission logic and runtime constraints. Identify anything missing or ambiguous.
4. Inspect schemas with small, privacy-safe samples or column summaries. Do not print full participant data, tokens, personal paths beyond what is needed, or hidden test labels. Validate ID joins, duplicates/nulls, split leakage, data license and expected language/label structure.
5. Compare observed V2 implementation to the research diagram; mark implemented, partial, proposed, missing and not inspected. Identify why V3.1 is limited and investigate V2.1 regression only with actual evidence.
6. Produce a concise Vietnamese audit: repository tree, data and model status, exact flows of both baselines, submission-to-config mapping, reproducibility blockers, highest-value next experiments, proposed file changes, and acceptance tests. Do not start large downloads, GPU training, submission upload, public release or irreversible refactors without the user's instruction.
7. After user requests implementation, make incremental isolated edits; version new configs/scripts/notebooks, retain baseline, test small samples and failure cases, and report exact executed commands and outcomes. Do not falsely imply that code was benchmarked if only syntax or mock checks ran.

## 9. Acceptance checklist for future implementations

- Both V2.0.0 and V2.1.0-baseline and their artifacts are preserved; no unintended changes to user work.
- Official train/validation/test boundaries and prior-edition restrictions are respected.
- Raw-download notebooks remain raw-only; actual schema transformations are downstream.
- Outputs retain valid `abstract_id` and claim identifiers, deterministic ranks, exactly the required result counts/labels where specified, no duplicates or accidental null IDs; compare to official sample.
- Candidate artifacts retain sufficient depth for reranking; no fabricated candidates or evaluation claims.
- Mock/schema tests and real-data tests are explicitly distinguished. Runtime failures and missing files are reported.
- Any improvement claim is tied to a reproducible run, same split and correct metric. Record AR/DE and both tasks as available.
- Paper claims are supported by original citations, ablation results and transparent limitations. Release only authorized code/artifacts after secret/data audit.

## 10. Handoff limits and provenance

The architecture drawio was directly inspected when preparing this handoff. The latest submission screenshot was directly inspected and is included as provenance; its track, rank, metric and underlying configuration are not visible. Other context comes from earlier project conversations and recovered notes about prior artifacts. Actual current repo, V2/V2.1 notebooks, real data, official sample submission/evaluator, original papers, live leaderboard and current rules/deadlines were not inspected in this handoff. The package is not a runnable source-code repository and contains no dataset/token/model weights. Any proposed repo layout, experimental ordering, model variant or candidate size is a design recommendation, not an observed implementation. A previously recorded score is not a reproduced benchmark. Verify current source and reconcile discrepancies before editing.
