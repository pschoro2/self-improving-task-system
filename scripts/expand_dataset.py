"""Generate additional law classification examples via DeepSeek Flash.

Adds 24 fresh examples per class (= 24×4 = 96) split across the four data
splits so each ends at >= 80 rows with even balance.
"""

import csv
import os
import random
import time
from pathlib import Path

from openai import OpenAI

CATEGORIES = ["Contract", "Tort", "Criminal", "Property"]
TARGET_PER_SPLIT = {
    "train_public": 100,
    "dev_public": 80,
    "feedback_hidden": 80,
    "final_hidden": 80,
}

BASE = Path(__file__).parent.parent / "examples" / "law_classification" / "data"

SYSTEM_PROMPT = """You generate synthetic one-paragraph legal case descriptions \
for a law classification task. Each description must be a single short paragraph \
(1-2 sentences) describing a legal dispute or incident. The description must \
clearly fit one category: Contract, Tort, Criminal, or Property.

Requirements:
- Vary the facts, parties, and language
- Mix between individual/commercial/government parties
- Avoid overused patterns ("A person...", "A company...")
- Each description must be unambiguous in its category
- Use plain English, no legalese, no citations

Output ONLY the case description text, nothing else."""

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)


def generate_text(category: str) -> str:
    prompt = f"Generate ONE brief legal case description that clearly belongs to the category: {category}."
    for attempt in range(5):
        try:
            r = client.chat.completions.create(
                model="deepseek/deepseek-v4-flash",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=120,
                temperature=0.9,
            )
            content = r.choices[0].message.content
            if content:
                text = content.strip().strip('"')
                if len(text) > 40:
                    return text
            print(f"  attempt {attempt}: empty or too short response")
        except Exception as e:
            print(f"  attempt {attempt}: {e}")
        time.sleep(3)
    raise RuntimeError(f"could not generate for {category}")


def load_existing(split: str) -> list[dict]:
    path = BASE / f"{split}.csv"
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_split(split: str, rows: list[dict]) -> None:
    path = BASE / f"{split}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "label"])
        w.writeheader()
        for row in rows:
            w.writerow(row)


def expand_split(split: str) -> None:
    rows = load_existing(split)
    target = TARGET_PER_SPLIT[split]
    # Count per class
    counts = {c: sum(1 for r in rows if r["label"] == c) for c in CATEGORIES}
    per_class_target = target // len(CATEGORIES)
    existing_max_id = 0
    for r in rows:
        try:
            num = int(r["id"].split("_")[-1])
            existing_max_id = max(existing_max_id, num)
        except (ValueError, IndexError):
            pass

    next_id = existing_max_id + 100  # leave space
    for cat in CATEGORIES:
        need = per_class_target - counts[cat]
        print(f"  {split} / {cat}: have {counts[cat]}, need {need}")
        for _ in range(max(0, need)):
            text = generate_text(cat)
            rows.append({
                "id": f"{split}_{cat.lower()}_{next_id:03d}",
                "text": text,
                "label": cat,
            })
            next_id += 1
            time.sleep(0.3)  # avoid rate limit
    write_split(split, rows)
    print(f"  {split}: now {len(rows)} rows")


if __name__ == "__main__":
    random.seed(42)
    for split in ["train_public", "dev_public", "feedback_hidden", "final_hidden"]:
        print(f"\n=== expanding {split} ===")
        expand_split(split)
    print("\ndone")
