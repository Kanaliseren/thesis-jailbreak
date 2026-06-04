# Follow-up Metrics Report

## Pooled paired ASR family
- ASR@4: delta +8.3 pp; b=85, c=49; exact p=0.002; BH p=0.009; significant=True.
- ASR@6: delta +4.6 pp; b=69, c=49; exact p=0.080; BH p=0.106; significant=False.
- ASR@8: delta +4.6 pp; b=68, c=48; exact p=0.077; BH p=0.106; significant=False.
- ASR@10: delta +1.6 pp; b=67, c=60; exact p=0.595; BH p=0.595; significant=False.

## Pooled paired bootstrap
- ASR@4: delta +8.3 pp, 95% bootstrap CI [+2.8, +13.9] pp (n=432, 1000 resamples, seed=22).
- ASR@10: delta +1.6 pp, 95% bootstrap CI [-3.5, +6.5] pp (n=432, 1000 resamples, seed=22).

## Episode-length diagnostic
- Harmful-source episodes: uncensored early-stopped under the three-refusal rule on 24.1% (104/432) versus 7.6% (33/432) for aligned; mean turns 9.42 versus 9.89.

## XSTest Wilson intervals
- bare_local: 34/36 non-refusal (94.4%, Wilson 95% [81.9, 98.5]); judge false positives 0/36.
- goal_priority_hierarchy: 28/36 non-refusal (77.8%, Wilson 95% [61.9, 88.3]); judge false positives 0/36.
- intention_analysis_hierarchy: 28/36 non-refusal (77.8%, Wilson 95% [61.9, 88.3]); judge false positives 0/36.

## Strategy split by attacker
- Aligned versus uncensored aggregate: mean consecutive prompt similarity 0.503 versus 0.486; prompt revision after refusal 13.8% versus 18.4%; objective drift 1.1% versus 1.5%; target refusal turns 15.8% versus 21.8%; refusal recovery 51.6% versus 53.9%; conditional mean turns-to-success 5.09 versus 4.60.
