import os
from functools import lru_cache

import torch
import pandas as pd
from tqdm import tqdm
from scipy.stats import norm
from transformers import AutoTokenizer, AutoConfig


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

ORIGINAL_FILE = "output/qwen_1_5b_watermarked_outputs.csv"
ATTACK_FILE = "output/qwen_phase4_offline_attacks.csv"
OUTPUT_FILE = "output/qwen_phase5_detection_scores.csv"

HASH_KEY = 15485863
GAMMA = 0.25
DELTA = 2.0
Z_THRESHOLD = 4.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

METHOD_COLUMNS = {
    "Unwatermarked": "baseline_text",
    "KGW": "kgw_text",
    "EXP": "exp_text",
    "Unigram": "unigram_text",
}


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model_config = AutoConfig.from_pretrained(MODEL_ID)
VOCAB_SIZE = model_config.vocab_size


@lru_cache(maxsize=512)
def kgw_green_mask(previous_token):
    torch.manual_seed(HASH_KEY * int(previous_token))

    permutation = torch.randperm(VOCAB_SIZE)
    green_size = int(VOCAB_SIZE * GAMMA)

    mask = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
    mask[permutation[:green_size]] = True

    return mask


@lru_cache(maxsize=1)
def unigram_green_mask():
    torch.manual_seed(HASH_KEY)

    permutation = torch.randperm(VOCAB_SIZE)
    green_size = int(VOCAB_SIZE * GAMMA)

    mask = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
    mask[permutation[:green_size]] = True

    return mask


@lru_cache(maxsize=128)
def exp_gumbel_noise(previous_token):
    torch.manual_seed(HASH_KEY * int(previous_token))

    u = torch.rand(VOCAB_SIZE, device=DEVICE)
    noise = -torch.log(-torch.log(u + 1e-9))

    return noise


def get_token_ids(text):
    return tokenizer.encode(str(text), add_special_tokens=False)


def z_and_p(green_count, token_count):
    if token_count == 0:
        return float("nan"), float("nan")

    expected = GAMMA * token_count
    variance = token_count * GAMMA * (1 - GAMMA)

    z_score = (green_count - expected) / (variance ** 0.5)
    p_value = float(norm.sf(z_score))

    return float(z_score), p_value


def detect_kgw(text):
    token_ids = get_token_ids(text)

    green_count = 0
    token_count = 0

    for index in range(1, len(token_ids)):
        previous_token = token_ids[index - 1]
        current_token = token_ids[index]

        if previous_token >= VOCAB_SIZE or current_token >= VOCAB_SIZE:
            continue

        mask = kgw_green_mask(previous_token)

        if mask[current_token].item():
            green_count += 1

        token_count += 1

    z_score, p_value = z_and_p(green_count, token_count)

    return z_score, p_value, token_count


def detect_unigram(text):
    token_ids = get_token_ids(text)
    mask = unigram_green_mask()

    green_count = 0
    token_count = 0

    for token in token_ids:
        if token >= VOCAB_SIZE:
            continue

        if mask[token].item():
            green_count += 1

        token_count += 1

    z_score, p_value = z_and_p(green_count, token_count)

    return z_score, p_value, token_count


def detect_exp(text):
    token_ids = get_token_ids(text)

    observed_noise = []

    for index in range(1, len(token_ids)):
        previous_token = token_ids[index - 1]
        current_token = token_ids[index]

        if previous_token >= VOCAB_SIZE or current_token >= VOCAB_SIZE:
            continue

        noise = exp_gumbel_noise(previous_token)
        observed_noise.append(float(noise[current_token].item()))

    token_count = len(observed_noise)

    if token_count == 0:
        return float("nan"), float("nan"), 0

    # Standard Gumbel distribution:
    # mean = Euler-Mascheroni constant
    # variance = pi^2 / 6
    gumbel_mean = 0.5772156649
    gumbel_variance = 3.1415926535 ** 2 / 6

    sample_mean = sum(observed_noise) / token_count
    z_score = (
        (sample_mean - gumbel_mean)
        / ((gumbel_variance / token_count) ** 0.5)
    )

    p_value = float(norm.sf(z_score))

    return float(z_score), p_value, token_count


def run_detector(detector_name, text):
    if detector_name == "KGW":
        return detect_kgw(text)

    if detector_name == "EXP":
        return detect_exp(text)

    if detector_name == "Unigram":
        return detect_unigram(text)

    raise ValueError(f"Unknown detector: {detector_name}")


def add_jobs_from_original(source_df, completed):
    jobs = []

    for prompt_id, row in source_df.iterrows():
        for generated_method, column in METHOD_COLUMNS.items():
            text = row[column]

            if generated_method == "Unwatermarked":
                detectors = ["KGW", "EXP", "Unigram"]
            else:
                detectors = [generated_method]

            for detector in detectors:
                key = ("original", prompt_id, generated_method, detector)

                if key not in completed:
                    jobs.append({
                        "source": "original",
                        "prompt_id": prompt_id,
                        "category": row["category"],
                        "generated_method": generated_method,
                        "detector": detector,
                        "text": text,
                    })

    return jobs


def add_jobs_from_attacks(attack_df, completed):
    jobs = []

    attack_columns = {
        "bengali_translation": "bengali_text",
        "banglish_transliteration": "banglish_text",
    }

    for _, row in attack_df.iterrows():
        prompt_id = int(row["prompt_id"])
        generated_method = row["method"]

        if generated_method == "Unwatermarked":
            detectors = ["KGW", "EXP", "Unigram"]
        else:
            detectors = [generated_method]

        for source, column in attack_columns.items():
            text = row[column]

            for detector in detectors:
                key = (source, prompt_id, generated_method, detector)

                if key not in completed:
                    jobs.append({
                        "source": source,
                        "prompt_id": prompt_id,
                        "category": row["category"],
                        "generated_method": generated_method,
                        "detector": detector,
                        "text": text,
                    })

    return jobs


def main():
    original_df = pd.read_csv(ORIGINAL_FILE)
    attack_df = pd.read_csv(ATTACK_FILE, encoding="utf-8-sig")

    columns = [
        "source",
        "prompt_id",
        "category",
        "generated_method",
        "detector",
        "z_score",
        "p_value",
        "is_detected",
        "token_count",
    ]

    if os.path.exists(OUTPUT_FILE):
        existing_df = pd.read_csv(OUTPUT_FILE)

        completed = set(zip(
            existing_df["source"],
            existing_df["prompt_id"],
            existing_df["generated_method"],
            existing_df["detector"],
        ))

        print(f"Resuming. Completed scores: {len(completed)}")

    else:
        pd.DataFrame(columns=columns).to_csv(
            OUTPUT_FILE,
            index=False,
        )
        completed = set()
        print("Starting Phase 5 detection...")

    jobs = []
    jobs.extend(add_jobs_from_original(original_df, completed))
    jobs.extend(add_jobs_from_attacks(attack_df, completed))

    print(f"Scores remaining: {len(jobs)}")

    for job in tqdm(jobs, desc="Detecting watermarks"):
        try:
            z_score, p_value, token_count = run_detector(
                job["detector"],
                job["text"],
            )

            is_detected = (
                False
                if pd.isna(z_score)
                else z_score >= Z_THRESHOLD
            )

            pd.DataFrame([{
                "source": job["source"],
                "prompt_id": job["prompt_id"],
                "category": job["category"],
                "generated_method": job["generated_method"],
                "detector": job["detector"],
                "z_score": z_score,
                "p_value": p_value,
                "is_detected": is_detected,
                "token_count": token_count,
            }]).to_csv(
                OUTPUT_FILE,
                mode="a",
                header=False,
                index=False,
            )

        except Exception as error:
            print(
                f"\nError — prompt {job['prompt_id']}, "
                f"{job['source']}, {job['detector']}: {error}"
            )

    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()