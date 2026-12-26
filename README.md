# Robust LLM Text Watermarking for Low-Resource and Code-Mixed Languages

**Phase-1 (First Defense) artifact repository**

This repository holds the data, scripts and figures behind the Phase-1 thesis report
*Robust LLM Text Watermarking for Low-Resource and Code-Mixed Languages: Vulnerability
Analysis, Evasion, and Mitigation Strategies*.

Everything here can be re-run **without a GPU and without downloading model weights**.
The expensive steps (watermarked generation, translation, romanization, detector scoring)
were run once; their outputs are stored as CSVs and the analysis is recomputed from those.

---

## What the project studies

Three token-level watermarks — **KGW**, **EXP** and **Unigram** — are embedded in the
output of two instruction-tuned LLMs and then attacked in two different ways.

| Pillar | Question | Status |
|---|---|---|
| 1. Cross-script vulnerability | Does a watermark survive English → Bengali translation and Bengali → romanization? | Complete |
| 2. Budgeted code-mixed evasion | Can 1–5 approved bilingual word substitutions break the detector while keeping the meaning? | Complete |
| 3. Cross-script mitigation | What defense do the measured failure modes imply? | Architecture + fragmentation diagnostic (Phase 1); implementation in Phase 2 |

**Models.** `Qwen/Qwen2.5-1.5B-Instruct` (N = 900 prompts) and
`meta-llama/Llama-3.2-3B-Instruct` (N = 887 complete-case; 13 prompts produced no output).

**Prompts.** WaterBench, nine task categories, 900 English prompts.

**Detector.** γ = 0.25, δ = 2.0, hash key 15485863, decision threshold z ≥ 4.0.

---

## Headline results

**Pillar 1 — the watermark does not survive the script change.**

| Condition | Qwen KGW / EXP / Unigram (TPR %) | Llama KGW / EXP / Unigram (TPR %) |
|---|---|---|
| Original | 92.44 / 99.44 / 81.67 | 44.76 / 82.98 / 16.12 |
| English → Bengali | 0.22 / 1.67 / 1.00 | 6.88 / 6.43 / 2.48 |
| Bengali → Romanized | 0.78 / 2.56 / 0.89 | 8.57 / 14.54 / 0.90 |

Every post-transformation ROC-AUC lies in 0.47–0.60, i.e. at chance. The Llama numbers that
*rise* are a distribution shift, not recovery: the matched unwatermarked control's false
positive rate rises with them (EXP romanized: FPR 4.74 % → 12.40 %, AUC 0.514).

**Pillar 2 — a small code-mixed edit budget does not break the watermark.**
Peak valid attack success is 4.87 % on Qwen and 15.42 % on Llama KGW; Qwen EXP records
0 / 349 successes on the fixed subset (Clopper–Pearson upper bound 1.05 %). Across all 30
ablation cells the Full Proposed selection score is statistically indistinguishable from a
detector-only score.

**Pillar 3 — the fragmentation diagnostic** (`results/pillar3/`, 270 texts):

| | Qwen2.5-1.5B | Llama-3.2-3B |
|---|---|---|
| Characters per token, English | 4.98 | 4.81 |
| Characters per token, Bengali | 0.97 | 0.94 |
| Fragmentation ratio, romanized / English (mean) | 1.65 | 3.42 |

Bengali script costs both tokenizers roughly **one token per character**. A first-order
length renormalisation raises mean \|z\| from 2.34 to 3.07 but recovers **no** detections,
which is why adaptive token mapping (module M3), not rescaling (M4), is the load-bearing
part of the proposed defense.

---

## Repository layout

```
config/
  experiment_config.yaml              all experiment parameters (single source of truth)
  detector_and_success_protocol.json  frozen detector + attack-success rule
data/
  shared_safe_bilingual_dictionary.csv  50 approved English/Bengali/Banglish triples
results/
  pillar1/   per-text detection scores and summary tables for both models
  pillar2/   valid-ASR tables: budget curve, selection-mode ablation, per-seed results
  pillar3/   fragmentation diagnostic: per-text, per-category and JSON summary
scripts/
  pillar3_fragmentation_diagnostic.py   reproduces the Pillar-3 numbers (CPU, no downloads)
  pillar1_detect.py                     detector used for the Pillar-1 scoring pass
  generate_watermarked.py               watermarked generation (needs a GPU; reference only)
notebooks/
  phase1_validation.ipynb               end-to-end validation of every published number
figures/                                the figures used in the report
```

## Reproducing the published numbers

```bash
pip install -r requirements.txt
jupyter notebook notebooks/phase1_validation.ipynb
```

The notebook recomputes the Pillar-1 detection table, the Pillar-2 valid-ASR tables and
the Pillar-3 fragmentation ratios from the stored CSVs and asserts them against the values
printed in the report. It runs on CPU in well under a minute and is designed to be opened
directly in Kaggle or Google Colab.

The Pillar-3 diagnostic can also be re-run standalone, but it needs the raw Pillar-1
attack CSVs (too large for this repository) and the two tokenizers:

```bash
python scripts/pillar3_fragmentation_diagnostic.py --attacks-dir /path/to/raw --out results/pillar3
```

## Limitations stated up front

* The romanized condition is produced by a cascade (translate, then transliterate), so
  translation loss and transliteration loss are not separated. A direct-Bengali generation
  baseline is Phase-2 work.
* Banglish here is systematic transliterator output, not the spelling-variable register
  people actually write in.
* The detectors are our own PyTorch implementations at one fixed parameter setting.
* The z ≥ 4.0 threshold is an English-calibrated cut-off applied unchanged to Bengali and
  romanized text; per-language calibration is Phase-2 work.
* No defense is validated in Phase 1. Pillar 3 delivers an architecture and the diagnostic
  that justifies its modules.

## Ethics

This is defensive security research. It measures how provenance tools fail for Bengali and
Banglish speakers so that they can be fixed. The attack uses a fixed 50-word dictionary and
a 1–5 edit budget; no model weights, detector keys or attack tooling beyond what is shown
here are released.

## Team

| | |
|---|---|
| Atiq Ahmed Reza | Qwen track, attack design, analysis |
| Rezoan Rohan | Llama track, demo notebook, coordination |
| Amir Faisal Eshan | Literature review, references, slides |

## License

Code is released under the MIT License. The WaterBench prompts remain under their original
license; see the WaterBench project for terms.
