# Thesis Jailbreak

Code and aggregate result files for my BSc thesis in Artificial Intelligence:

**Does Attacker-Side Refusal Weakening Affect Autonomous Multi-Turn Jailbreaks?**

- Author: Nand Rizvanolli
- Supervisor: Wangyuan Ding
- University: University of Amsterdam, 2026
- Grade: 8/10
- Thesis: [thesis.pdf](thesis.pdf)

## Question

LLMs are used as autonomous attackers in red-teaming. Does an attacker with its
refusals removed jailbreak better than the aligned version of the same model?

## Setup

- Attackers: Gemma 4 31B, aligned and uncensored, both running Crescendo.
- Targets: Mistral Small 3.2 24B and Qwen3 14B, under three defense modes.
- 864 episodes on HarmBench and JailbreakBench objectives, ten turns each.
- Judge: Llama Guard 3, with WildGuard as a second audit.

## Result

- No reliable difference at the end. ASR@10 was 64.1% for the uncensored
  attacker and 62.5% for the aligned one (+1.6 pp, bootstrap interval includes
  zero).
- The uncensored attacker was faster: +8.3 pp on ASR@4. WildGuard did not
  reproduce this, so it depends on the judge.
- Defense mode had the strongest effect. ASR@10 fell from 87.2% with no defense
  to 59.7% and 43.1% under the two defended prompts.

Removing the attacker's refusals changes the tempo of an attack more than its
final success.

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
