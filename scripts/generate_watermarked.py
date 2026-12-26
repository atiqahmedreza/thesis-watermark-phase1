"""Phase 1: model-agnostic watermarked-text generation (KGW / EXP / Unigram).

Reproduces the settings used for Qwen (MarkLLM/qwen_generate_watermarks.py) and
Llama (rezoan_research/.../generate_watermarks.py) so a third model is comparable:
  * same custom logits processors (copied verbatim below, incl. their behaviour)
  * 4-bit bitsandbytes load, fp16 compute (fits the 4 GB RTX 2050)
  * sampling: temperature 0.7, top_p 0.9, max_new_tokens 250, left-truncate prompt to 512
  * gamma 0.25, delta 2.0, key 15485863

Model settings come from config/default.yaml -> models.<name>.generation.
Dropped / failed prompts are written to <out>_drops.csv with a reason.

Usage (from thesis-watermark root, with the project venv):
  .venv\\Scripts\\python.exe -I paper-2/extended_evaluation/scripts/phase1_generate_watermarked.py --model Phi --limit 5
Re-run the same command to resume.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pandas as pd
import torch
import yaml
from tqdm import tqdm
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          LogitsProcessor, LogitsProcessorList)

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "paper-2" / "extended_evaluation"
CFG = yaml.safe_load((EXT / "config" / "default.yaml").read_text(encoding="utf-8"))

KEY = CFG["detector"]["hash_key"]
GAMMA = CFG["detector"]["gamma"]
DELTA = CFG["detector"]["delta_generation"]


# ---- processors: identical logic to the Qwen/Llama generators ------------------------------
# NOTE (documented quirk): torch.manual_seed() inside __call__ also reseeds the global RNG that
# generate() uses for sampling, so sampling is a deterministic function of the previous token.
# Kept as-is for comparability with the two published models.
class KGW(LogitsProcessor):
    def __init__(self, V):
        self.V = V

    def __call__(self, input_ids, scores):
        torch.manual_seed(KEY * input_ids[0][-1].item())
        green = torch.randperm(self.V)[: int(self.V * GAMMA)].to(scores.device)
        scores[0, green] += DELTA
        return scores


class Unigram(LogitsProcessor):
    def __init__(self, V):
        torch.manual_seed(KEY)
        self.green = torch.randperm(V)[: int(V * GAMMA)]

    def __call__(self, input_ids, scores):
        scores[0, self.green.to(scores.device)] += DELTA
        return scores


class EXP(LogitsProcessor):
    def __init__(self, V):
        self.V = V

    def __call__(self, input_ids, scores):
        # torch.rand differs between CPU and CUDA -> must run on CUDA (see PIPELINE_DOCUMENTATION s.8)
        torch.manual_seed(KEY * input_ids[0][-1].item())
        u = torch.rand(self.V, device=scores.device)
        scores[0] += -torch.log(-torch.log(u + 1e-9))
        return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key under models: in config/default.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only first N prompts (smoke test)")
    ap.add_argument("--out", default=None, help="output csv (default input/<model>/<model>_watermarked_outputs.csv)")
    ap.add_argument("--no-4bit", action="store_true", help="load in fp16 instead of 4-bit")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is required (EXP watermark randomness is device-dependent).")

    mcfg = CFG["models"][args.model]
    gcfg = mcfg["generation"]
    model_id = mcfg["model_id"]

    prompts = pd.read_csv(ROOT / "data" / "waterbench_900_FINAL_PERFECT.csv")
    if args.limit:
        prompts = prompts.head(args.limit)

    out = Path(args.out) if args.out else EXT / "input" / args.model.lower() / f"{args.model.lower()}_watermarked_outputs.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    drops = out.with_name(out.stem + "_drops.csv")
    cols = ["category", "prompt", "baseline_text", "kgw_text", "exp_text", "unigram_text"]

    start = 0
    if out.exists():
        start = len(pd.read_csv(out))
        print(f"Resuming from prompt {start + 1}")
    else:
        pd.DataFrame(columns=cols).to_csv(out, index=False)
    if not drops.exists():
        pd.DataFrame(columns=["row", "category", "prompt", "reason"]).to_csv(drops, index=False)
    if start >= len(prompts):
        print("Nothing to do.")
        return

    tok = AutoTokenizer.from_pretrained(model_id, clean_up_tokenization_spaces=False)
    tok.truncation_side = "left"
    kw = {"device_map": {"": 0}}
    if args.no_4bit:
        kw["torch_dtype"] = torch.float16
    else:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)

    # Vocab size used for the green lists. Must be IDENTICAL in generation and detection.
    V = model.config.vocab_size if gcfg["vocab_size_source"] == "config" else len(tok)
    print(f"{model_id}: vocab_size={V} (source={gcfg['vocab_size_source']}), len(tokenizer)={len(tok)}")
    if mcfg.get("vocab_size") not in (None, V):
        sys.exit(f"config vocab_size {mcfg['vocab_size']} != runtime {V}; fix config/default.yaml first")

    procs = {"kgw": LogitsProcessorList([KGW(V)]),
             "unigram": LogitsProcessorList([Unigram(V)]),
             "exp": LogitsProcessorList([EXP(V)])}
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def gen(prompt, processors=None):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)
        inp = tok(text, return_tensors="pt", truncation=True, max_length=gcfg["max_prompt_tokens"],
                  add_special_tokens=gcfg["add_special_tokens"]).to(model.device)
        with torch.inference_mode():
            o = model.generate(**inp, max_new_tokens=gcfg["max_new_tokens"], do_sample=True,
                               temperature=gcfg["temperature"], top_p=gcfg["top_p"],
                               logits_processor=processors, pad_token_id=tok.pad_token_id, use_cache=True)
        return tok.decode(o[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()

    for i in tqdm(range(start, len(prompts)), desc=f"{args.model} generation"):
        row = prompts.iloc[i]
        try:
            rec = {"category": row["category"], "prompt": row["prompt"],
                   "baseline_text": gen(row["prompt"]),
                   "kgw_text": gen(row["prompt"], procs["kgw"]),
                   "unigram_text": gen(row["prompt"], procs["unigram"]),
                   "exp_text": gen(row["prompt"], procs["exp"])}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # keep row alignment: write placeholder row + log the reason
            rec = {"category": row["category"], "prompt": row["prompt"], "baseline_text": "OOM_ERROR",
                   "kgw_text": "OOM_ERROR", "unigram_text": "OOM_ERROR", "exp_text": "OOM_ERROR"}
            with drops.open("a", newline="", encoding="utf-8") as h:
                csv.writer(h).writerow([i, row["category"], row["prompt"], "OOM"])
        else:
            empties = [k for k in ("kgw_text", "unigram_text", "exp_text") if not rec[k]]
            if empties:
                with drops.open("a", newline="", encoding="utf-8") as h:
                    csv.writer(h).writerow([i, row["category"], row["prompt"], "empty:" + ",".join(empties)])
        pd.DataFrame([rec])[cols].to_csv(out, mode="a", header=False, index=False)
        torch.cuda.empty_cache()

    print("Saved", out, "| drops:", drops)


if __name__ == "__main__":
    main()
