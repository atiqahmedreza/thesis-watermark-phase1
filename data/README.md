# Data

## `shared_safe_bilingual_dictionary.csv`
The fixed substitution dictionary used by Pillar 2. Each row is an English phrase with an
approved Bengali-script form and an approved Banglish (romanized) form. Only rows with
`approved = True` are used. The dictionary is frozen before the attack runs, so the attack
cannot be tuned by adding words to it.

## Prompts
The 900 English prompts come from **WaterBench**, nine task categories:

| Category | Prompts |
|---|---|
| 1-1 knowledge memorization | 100 |
| 1-2 knowledge understanding | 100 |
| 2-1 longform QA | 100 |
| 2-2 finance QA | 100 |
| 3-1 hotpotQA | 100 |
| 3-2 lcc | 100 |
| 4-1 multi-news | 100 |
| 4-2 qmsum | 100 |
| 5-1 alpacafarm | 100 |

They are not redistributed here; obtain them from the WaterBench release.

## Generated text
The watermarked outputs and their Bengali / romanized transforms are 10–15 MB per model and
are not committed. `results/pillar1/*_detection_scores.csv` holds the per-text detector
output (z score, p value, decision, token count) derived from them, which is what every
published table is computed from.
