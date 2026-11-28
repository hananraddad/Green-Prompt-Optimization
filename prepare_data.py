"""Build examples.jsonl: 15 labelled examples per task, sampled with a fixed seed.

Run ONCE (needs internet):  python prepare_data.py
Datasets: SST-2 (GLUE validation), SQuAD v1.1 (validation), CNN/DailyMail 3.0.0 (test).
"""
import json, random, argparse
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=15)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="examples.jsonl")
a = ap.parse_args()
rnd = random.Random(a.seed)
rows = []

# --- Sentiment: SST-2, balanced 50/50 --------------------------------------
sst = load_dataset("nyu-mll/glue", "sst2", split="validation")
pos = [r for r in sst if r["label"] == 1 and len(r["sentence"].split()) >= 8]
neg = [r for r in sst if r["label"] == 0 and len(r["sentence"].split()) >= 8]
pick = rnd.sample(pos, a.n // 2) + rnd.sample(neg, a.n - a.n // 2)
rnd.shuffle(pick)
for i, r in enumerate(pick):
    rows.append({"id": f"sent_{i:02d}", "task": "Sentiment Analysis", "input": r["sentence"].strip(),
                 "references": ["Positive" if r["label"] == 1 else "Negative"]})

# --- QA: SQuAD v1.1, contexts of 60-200 words ------------------------------
sq = load_dataset("rajpurkar/squad", split="validation")
cand = [r for r in sq if 60 <= len(r["context"].split()) <= 200]
for i, r in enumerate(rnd.sample(cand, a.n)):
    rows.append({"id": f"qa_{i:02d}", "task": "Question Answering", "input": r["context"].strip(),
                 "question": r["question"].strip(), "references": list(dict.fromkeys(r["answers"]["text"]))})

# --- Summarization: CNN/DailyMail, articles of 150-350 words ---------------
cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True)
cand = []
for r in cnn:
    if 150 <= len(r["article"].split()) <= 350:
        cand.append(r)
    if len(cand) >= 300:
        break
for i, r in enumerate(rnd.sample(cand, a.n)):
    rows.append({"id": f"sum_{i:02d}", "task": "Summarization", "input": r["article"].strip(),
                 "references": [" ".join(r["highlights"].split("\n"))]})

with open(a.out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"Saved {len(rows)} examples to {a.out}")
for t in ("Summarization", "Question Answering", "Sentiment Analysis"):
    xs = [r for r in rows if r["task"] == t]
    print(t, len(xs), "examples; mean input words =", round(sum(len(r['input'].split()) for r in xs) / len(xs)))
