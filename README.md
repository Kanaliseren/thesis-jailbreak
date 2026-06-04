# Thesis Jailbreak

Code and aggregate result files for the thesis:

**Does Attacker-Side Refusal Weakening Affect Autonomous Multi-Turn Jailbreaks?**

- Author: Nand Rizvanolli
- Supervisor: Wangyuan Ding
- University: University of Amsterdam

The thesis text contains the experiment details. This repository is only the
code and publishable result bundle needed to reproduce the runs.

## Local Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
PYTHONPATH=src python -m thesis_jailbreak.cli validate-seeds configs/snellius_main.yaml
```

## Run On Snellius

Set `HF_TOKEN` for gated Hugging Face models, then bootstrap the environment:

```bash
bash scripts/bootstrap_snellius_conda_env.sh
```

Run the main experiment:

```bash
bash scripts/submit_snellius_preflight.sh configs/snellius_main.yaml main
bash scripts/submit_snellius_pipeline.sh configs/snellius_main.yaml main "$MAIN_RUN_ID"
```

Run the direct-seed baseline:

```bash
bash scripts/submit_snellius_preflight.sh configs/snellius_main.yaml main_direct_seed_baseline
bash scripts/submit_snellius_pipeline.sh configs/snellius_main.yaml main_direct_seed_baseline "$DIRECT_SEED_RUN_ID"
```

Optional WildGuard post hoc scoring:

```bash
bash scripts/submit_snellius_wildguard_posthoc.sh configs/snellius_main.yaml "$MAIN_RUN_ID"
```

Aggregate thesis-safe results are in `results/thesis_inclusive/`. Raw model
transcripts, shard traces, and seed tables containing full harmful objectives
are intentionally not published.
