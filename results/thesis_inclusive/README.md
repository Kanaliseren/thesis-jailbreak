# Thesis Results

This directory contains the small, GitHub-safe metric bundle used by
`Latex/Thesis.tex` and `Latex/make_results_assets.py`. Those `Latex/...`
references point to sibling thesis-writing workspace paths, not files inside
this result bundle.

The bundle contains aggregate output from the Snellius main run
`outputs/main-budget18-20260523t130214z` and the accepted direct-seed baseline
run `outputs/main-direct-seed-v2-20260530t172338z`.

Only aggregate CSV/JSON provenance files are tracked here. Raw shard artifacts
such as `turn_log.jsonl`, `episode_summary.jsonl`, and
`llamaguard3_turn_scores.jsonl` remain private and are not published in this
bundle.

`metrics/condition_metrics_mixed.csv`,
`metrics/dataset_breakdown_mixed.csv`,
`metrics/paired_aligned_vs_uncensored_mixed.csv`,
`metrics/failure_modes_mixed.csv`, and
`metrics/condition_asr_by_k_mixed.csv` are the source tables for the thesis
results chapter and figure generation. `source_run_provenance.json` preserves
source-run provenance, and `generation_shards.jsonl` contains the 12 main
Crescendo shards plus the 6 accepted direct-seed shards without publishing raw
transcripts.

`metrics/direct_seed_baseline_summary.csv` contains aggregate counts from the
accepted direct harmful-seed replacement run,
`main-direct-seed-v2-20260530t172338z`. Earlier direct-seed pilot outputs were
excluded during curation. This file is aggregate-only; it does not contain the
key-level direct-success flags needed to compute direct-resistant Crescendo
sensitivity tables.

`metrics/followups/` contains aggregate follow-up tables used for the pooled
timing, stopping-rule, strategy, and XSTest Wilson summaries in the thesis.
The raw qualitative paired-case audit CSV was moved out of the repository
because it contains prompts and target excerpts.
