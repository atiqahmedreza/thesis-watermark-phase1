# Pillar-3 fragmentation diagnostic

The Phase-1 measurement behind the proposed Adaptive Token Mapping and Cross-Script
Recovery defense. It answers one question: **how much does the cross-script cascade inflate
the token sequence the detector scores?**

This matters because the detector statistic is

```
z = (|s|_G − γT) / sqrt(T · γ · (1 − γ))
```

so z falls as 1/√T. If translation and romanization inflate T, part of the detection loss
could be an artefact of sequence length rather than destruction of the watermark signal.
Module M4 of the proposed defense exists to correct exactly that. The diagnostic decides
whether M4 is needed, and the pre-registered rule was stated before the run:

* ratio substantially above 1 → M4 is justified, calibrate its constant from the sample
* ratio near 1 → the fragmentation hypothesis is wrong, drop M4 and strengthen M3

## Protocol

| | |
|---|---|
| Sample | 5 prompts from each of the 9 WaterBench categories = 45 prompts per generator |
| Texts | KGW, EXP and Unigram outputs per prompt = 135 texts per generator, 270 in total |
| Seed | 20261225 |
| Tokenizers | each generator's own; special tokens excluded |
| Conditions | original English, Bengali translation, romanized Bengali |
| Ratio | computed per text, then averaged (paired; not a ratio of means) |
| Compute | CPU only, no regeneration, no GPU |

## Results

| Measure | Qwen2.5-1.5B | Llama-3.2-3B |
|---|---|---|
| Mean tokens, English | 209.2 | 178.7 |
| Mean tokens, Bengali | 471.6 | 966.5 |
| Mean tokens, romanized | 305.6 | 613.6 |
| Ratio BN / EN, mean [median] | 2.55 [2.32] | 5.48 [5.17] |
| Ratio ROM / EN, mean [median] | 1.65 [1.53] | 3.42 [3.26] |
| Texts with ROM / EN > 1 | 78.5 % | 100 % |
| Characters per token, English | 4.98 | 4.81 |
| Characters per token, Bengali | 0.97 | 0.94 |
| Characters per token, romanized | 1.72 | 1.69 |

Bengali script costs both tokenizers roughly **one token per character** — an efficiency
loss of about 5.1× against English on both models. Byte-level BPE vocabularies trained
predominantly on English hold almost no merges for Bengali code points, so the encoder
falls back to near-byte granularity. Romanization recovers part of this because Latin
characters do have merges, but romanized text still costs 2.9× more tokens per character
than English.

**Cross-check.** Recomputing the ratios from the stored per-text token counts of all 2,700
Qwen Pillar-1 detection records gives BN / EN = 2.52 and ROM / EN = 1.63, against the
45-prompt sample's 2.55 and 1.65 — agreement to about 1 %.

## The M4 check, and why M3 is the critical module

Since z ∝ 1/√T, rescaling the romanized score by √(T_rom / T_en) gives the z the same
green-token surplus would produce over the original sequence length. On the 135 Qwen texts:

| | before | after √r rescaling |
|---|---|---|
| mean \|z\| | 2.34 | 3.07 |
| mean signed z | −0.87 | −1.09 |
| share reaching z ≥ 4.0 | 0.74 % | 0.74 % |

Length renormalisation alone recovers **no** detections. Both outcomes the protocol allowed
for turned out to be informative:

1. Fragmentation is real and larger than the architecture assumed, so **M4 stays**, with its
   normalisation constant calibrated per model rather than shared.
2. The watermark evidence destroyed by the script change is not merely diluted by a longer
   sequence — it is gone from the token stream. **M3**, the adaptive token mapping that
   brings romanized text back into a comparable token space, is therefore the load-bearing
   module, and M4 is a correction on top of it rather than a defense in its own right.

This is what the diagnostic was for: the Phase-2 build order is now set by measurement
instead of expectation.

## Reproducing

The numbers are checked in `notebooks/phase1_validation.ipynb`, section 7, against the
stored outputs in `results/pillar3/`. To re-run from the raw Pillar-1 exports:

```bash
python scripts/pillar3_fragmentation_diagnostic.py \
    --attacks-dir /path/to/raw_pillar1_exports \
    --out results/pillar3
```

The raw exports (`qwen_phase4_offline_attacks.csv`, `llama_phase4_attacks.csv`) are 10–15 MB
each and are not committed here.
