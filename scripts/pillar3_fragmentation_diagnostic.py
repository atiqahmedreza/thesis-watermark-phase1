#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pillar-3 Phase-1 mini-diagnostic: token fragmentation under Bengali translation
and romanization, measured with each generator's own tokenizer.

Protocol (Section 3.5.3 of the Phase-1 report):
  * stratified sample of 45 prompts (5 from each of the nine WaterBench categories)
  * for each sampled prompt, tokenize the original English output, its Bengali
    translation and its romanized form under the generator's own tokenizer
  * report mean token counts and paired fragmentation ratios
  * first-order M4 check: z_M4 = z_rom * sqrt(T_rom / T_en)

Outputs a CSV of per-text measurements and a JSON summary.

Example:
  python scripts/pillar3_fragmentation_diagnostic.py \\
      --attacks-dir /path/to/raw_pillar1_exports \\
      --out results/pillar3
"""
import os
import json
import argparse

import pandas as pd
import numpy as np

ap = argparse.ArgumentParser(
    description="Pillar-3 token fragmentation diagnostic.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
ap.add_argument("--attacks-dir", required=True,
                help="folder holding qwen_phase4_offline_attacks.csv and "
                     "llama_phase4_attacks.csv (the raw Pillar-1 exports; they are too "
                     "large to ship in this repository)")
ap.add_argument("--out", default="results/pillar3", help="output folder")
ap.add_argument("--scores-dir", default=None,
                help="folder holding qwen_phase5_detection_scores.csv; defaults to "
                     "--attacks-dir. Needed only for the M4 check and the full-corpus "
                     "cross-check")
ap.add_argument("--qwen-tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--llama-tokenizer", default="meta-llama/Llama-3.2-3B-Instruct")
ap.add_argument("--offline", action="store_true",
                help="load tokenizers from the local Hugging Face cache only")
ap.add_argument("--seed", type=int, default=20261225, help="sampling seed")
ap.add_argument("--per-category", type=int, default=5,
                help="prompts sampled from each WaterBench category")
args = ap.parse_args()

if args.offline:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = args.attacks_dir
SCORES = args.scores_dir or args.attacks_dir
OUT = args.out
os.makedirs(OUT, exist_ok=True)

from transformers import AutoTokenizer

tok_q = AutoTokenizer.from_pretrained(args.qwen_tokenizer)
tok_l = AutoTokenizer.from_pretrained(args.llama_tokenizer)
print("tokenizers loaded: Qwen vocab", len(tok_q), "| Llama vocab", len(tok_l))

SEED = args.seed
N_PER_CATEGORY = args.per_category


def load_attacks(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    return df


qwen = load_attacks(os.path.join(ROOT, "qwen_phase4_offline_attacks.csv"))
llama = load_attacks(os.path.join(ROOT, "llama_phase4_attacks.csv"))
print("qwen rows", qwen.shape, "| llama rows", llama.shape)
print("qwen methods:", sorted(qwen["method"].unique()))


def stratified_prompts(df, n_per_cat, seed):
    """Pick n_per_cat prompt_ids per category that have all three texts non-empty
    for every watermark method."""
    ok = df.copy()
    for col in ("original_text", "bengali_text", "banglish_text"):
        ok = ok[ok[col].notna() & (ok[col].astype(str).str.strip() != "")]
    # keep prompt_ids complete across the three watermarked methods
    wm = ok[ok["method"].isin(["KGW", "EXP", "Unigram"])]
    counts = wm.groupby("prompt_id")["method"].nunique()
    complete = set(counts[counts == 3].index)
    wm = wm[wm["prompt_id"].isin(complete)]
    cats = sorted(wm["category"].unique())
    rng = np.random.default_rng(seed)
    chosen = []
    for c in cats:
        ids = sorted(wm[wm["category"] == c]["prompt_id"].unique())
        take = min(n_per_cat, len(ids))
        chosen += list(rng.choice(ids, size=take, replace=False))
    return sorted(int(i) for i in chosen), cats


def measure(df, tok, model_name, n_per_cat=N_PER_CATEGORY, seed=SEED):
    ids, cats = stratified_prompts(df, n_per_cat, seed)
    sub = df[(df["prompt_id"].isin(ids)) & (df["method"].isin(["KGW", "EXP", "Unigram"]))]
    rows = []
    for _, r in sub.iterrows():
        en = str(r["original_text"])
        bn = str(r["bengali_text"])
        rm = str(r["banglish_text"])
        if not en.strip() or not bn.strip() or not rm.strip():
            continue
        t_en = len(tok(en, add_special_tokens=False)["input_ids"])
        t_bn = len(tok(bn, add_special_tokens=False)["input_ids"])
        t_rm = len(tok(rm, add_special_tokens=False)["input_ids"])
        if t_en == 0:
            continue
        rows.append(dict(model=model_name, prompt_id=int(r["prompt_id"]),
                         category=r["category"], method=r["method"],
                         chars_en=len(en), chars_bn=len(bn), chars_rom=len(rm),
                         tokens_en=t_en, tokens_bn=t_bn, tokens_rom=t_rm,
                         ratio_bn_en=t_bn / t_en, ratio_rom_en=t_rm / t_en,
                         ratio_rom_bn=t_rm / t_bn if t_bn else np.nan))
    out = pd.DataFrame(rows)
    print(f"{model_name}: {out['prompt_id'].nunique()} prompts x "
          f"{out['method'].nunique()} methods = {len(out)} texts, "
          f"{out['category'].nunique()} categories")
    return out


m_q = measure(qwen, tok_q, "Qwen2.5-1.5B")
m_l = measure(llama, tok_l, "Llama-3.2-3B")
meas = pd.concat([m_q, m_l], ignore_index=True)
meas.to_csv(os.path.join(OUT, "pillar3_fragmentation_per_text.csv"),
            index=False, encoding="utf-8")


# ---------------------------------------------------------------- M4 check
def m4_check(model_key, meas_df, scores_path=None, llama_mode=False):
    """z_M4 = z_rom * sqrt(T_rom / T_en) -- the z the same green surplus would give
    if it were measured over the original sequence length."""
    if scores_path is None or not os.path.exists(scores_path):
        return None
    sc = pd.read_csv(scores_path, encoding="utf-8-sig")
    sc.columns = [c.strip().lstrip("\ufeff") for c in sc.columns]
    if "prompt_id" not in sc.columns:
        return None
    rom = sc[(sc["source"].astype(str).str.lower().str.contains("banglish"))]
    rom = rom[rom["generated_method"] == rom["detector"]]
    key = meas_df.merge(rom[["prompt_id", "detector", "z_score"]],
                        left_on=["prompt_id", "method"],
                        right_on=["prompt_id", "detector"], how="inner")
    if key.empty:
        return None
    key["z_m4"] = key["z_score"] * np.sqrt(key["ratio_rom_en"])
    return dict(
        n=int(len(key)),
        mean_abs_z_rom=float(key["z_score"].abs().mean()),
        mean_abs_z_m4=float(key["z_m4"].abs().mean()),
        mean_z_rom=float(key["z_score"].mean()),
        mean_z_m4=float(key["z_m4"].mean()),
        pct_z_ge_4_rom=float((key["z_score"] >= 4).mean() * 100),
        pct_z_ge_4_m4=float((key["z_m4"] >= 4).mean() * 100),
    )


m4_q = m4_check("Qwen", m_q,
                os.path.join(SCORES, "qwen_phase5_detection_scores.csv"))
m4_l = m4_check("Llama", m_l,
                os.path.join(SCORES, "llama_phase5_detection_scores.csv"))


# -------------------------------------------- full-corpus cross-check (Qwen)
full = None
p5 = os.path.join(SCORES, "qwen_phase5_detection_scores.csv")
if os.path.exists(p5):
    s = pd.read_csv(p5, encoding="utf-8-sig")
    s = s[s["generated_method"] == s["detector"]]
    piv = s.pivot_table(index=["prompt_id", "detector"], columns="source",
                        values="token_count")
    piv = piv.dropna()
    full = dict(
        n_pairs=int(len(piv)),
        mean_tokens_en=float(piv["original"].mean()),
        mean_tokens_bn=float(piv["bengali_translation"].mean()),
        mean_tokens_rom=float(piv["banglish_transliteration"].mean()),
        mean_ratio_bn_en=float((piv["bengali_translation"] / piv["original"]).mean()),
        mean_ratio_rom_en=float((piv["banglish_transliteration"] / piv["original"]).mean()),
        median_ratio_bn_en=float((piv["bengali_translation"] / piv["original"]).median()),
        median_ratio_rom_en=float((piv["banglish_transliteration"] / piv["original"]).median()),
    )


def summarise(df, name):
    g = df
    return {
        "model": name,
        "n_prompts": int(g["prompt_id"].nunique()),
        "n_categories": int(g["category"].nunique()),
        "n_texts": int(len(g)),
        "mean_tokens_en": float(g["tokens_en"].mean()),
        "mean_tokens_bn": float(g["tokens_bn"].mean()),
        "mean_tokens_rom": float(g["tokens_rom"].mean()),
        "median_tokens_en": float(g["tokens_en"].median()),
        "median_tokens_bn": float(g["tokens_bn"].median()),
        "median_tokens_rom": float(g["tokens_rom"].median()),
        "mean_ratio_bn_en": float(g["ratio_bn_en"].mean()),
        "sd_ratio_bn_en": float(g["ratio_bn_en"].std()),
        "median_ratio_bn_en": float(g["ratio_bn_en"].median()),
        "mean_ratio_rom_en": float(g["ratio_rom_en"].mean()),
        "sd_ratio_rom_en": float(g["ratio_rom_en"].std()),
        "median_ratio_rom_en": float(g["ratio_rom_en"].median()),
        "mean_ratio_rom_bn": float(g["ratio_rom_bn"].mean()),
        "pct_texts_ratio_rom_gt_1": float((g["ratio_rom_en"] > 1).mean() * 100),
        "mean_chars_en": float(g["chars_en"].mean()),
        "mean_chars_bn": float(g["chars_bn"].mean()),
        "mean_chars_rom": float(g["chars_rom"].mean()),
    }


summary = {
    "protocol": {
        "sample": "stratified, 5 prompts per WaterBench category",
        "seed": SEED,
        "texts_per_prompt": "KGW, EXP, Unigram watermarked outputs",
        "tokenizers": {"Qwen": args.qwen_tokenizer,
                       "Llama": args.llama_tokenizer},
        "add_special_tokens": False,
    },
    "qwen": summarise(m_q, "Qwen2.5-1.5B"),
    "llama": summarise(m_l, "Llama-3.2-3B"),
    "m4_firstorder_check": {"qwen": m4_q, "llama": m4_l},
    "qwen_full_corpus_crosscheck_from_phase5_token_count": full,
}
with open(os.path.join(OUT, "pillar3_diagnostic_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))

# per-category table (Qwen) for the appendix
cat = (meas.groupby(["model", "category"])
       .agg(n=("tokens_en", "size"),
            tok_en=("tokens_en", "mean"),
            tok_bn=("tokens_bn", "mean"),
            tok_rom=("tokens_rom", "mean"),
            r_bn=("ratio_bn_en", "mean"),
            r_rom=("ratio_rom_en", "mean")).round(3).reset_index())
cat.to_csv(os.path.join(OUT, "pillar3_fragmentation_by_category.csv"),
           index=False, encoding="utf-8")
print(cat.to_string())
print("\nwritten to", OUT)
