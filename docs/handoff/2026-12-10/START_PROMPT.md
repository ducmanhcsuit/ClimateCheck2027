# Initial prompt for Claude Code

You are taking over my existing ClimateCheck2027 NLP/Information Retrieval research project. Do not start over.

Read `CLAUDE.md` and `docs/ClimateCheck_2027_Proposed_Architecture.drawio` first. The Markdown file contains the competition context, data constraints, experiment history, architecture, environment, research hypotheses and engineering rules. The diagram is a proposal, not proof of implemented features. If there is an existing CLAUDE.md in this repository, reconcile it with the handoff context rather than overriding it.

The latest user-provided Codabench screenshot (`docs/Codabench_Submissions_2026-12-10.webp`) contains seven finished submissions. The highest visible score is V2.1.0-baseline, 0.3742 (ID 1094812). Preserve it and V2.0.0, 0.3720 (ID 1093128), as separate controls. Other visible scores: V1.0.3 0.2089, V3.1 REVIEW 0.3700, V2.1.0-qwen06 0.3622, qwen06_both 0.3719, qwen06_full 0.3662. The screenshot does not identify track, metric or rank; confirm these and map each submission to its exact code/config. Historical V2.0.0 Arabic/German Task 2 scores are 0.4315/0.4519, German Task 1 is 0.4054; do not attribute these to the newer baseline. The latest submission is not the highest-scoring one. Do not assume that the names `both` or `full` establish implementation details or that Qwen caused the observed differences.

V3.1 was previously described as reranking only V2 top-10 candidates; verify this from code. The next research direction is to compare both baselines and diagnose candidate recall before considering broader reranking (top 200–500 is a proposed range, not a fixed requirement).

Your first task is a read-only technical audit of the actual repository:

1. Inspect the actual directory tree, Git status, existing instructions, notebooks, source code, configs and environment. Exclude large datasets, virtual environments, model weights and caches from broad scans.
2. Locate V2.0.0, V2.1.0, V3.1, corpus/official dataset ingestion, candidate artifacts, evaluation and submission generation. Identify actual paths and evidence. Never fabricate missing files, model IDs, data schemas or benchmark results.
3. Reconstruct the exact V2.0.0 and V2.1.0-baseline pipelines from code and diff them; inspect all three Qwen variants and establish submission-to-config provenance. Compare actual implementation with the design diagram. Distinguish implemented, mock-tested, real-data-validated, submitted, proposed and missing.
4. Determine whether V2 candidate pools beyond top 10 exist and whether the correct validation data/evaluator is available. Identify the likely retrieval bottleneck, with evidence or explicit uncertainty. Do not use official test judgments or previous English claims for tuning.
5. Propose a prioritized, resource-aware plan for the next iteration, starting with reproduction of both baselines and candidate recall analysis. Preserve both baselines and make future experiments isolated and reversible. Do not launch large model downloads, GPU jobs, external submissions, or destructive refactors in this initial audit.

Return the audit in Vietnamese, with: actual repository tree, current implementation and missing components, exact verified architecture and differences of both baselines, experiment history and provenance, blockers, suggested changes by file, prioritized experiments, acceptance criteria, and next steps. Keep identifiers and code in English. Ask only about information you cannot discover safely from the repository. The objective is reproducible leaderboard improvement and a defensible system paper contribution, not simply adding more models.
