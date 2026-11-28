"""Score quality and summarize.  python score_quality.py [--results results.csv] [--examples examples.jsonl]

Outputs: scored.csv (one row per run + quality) and summary.csv (mean, SD, 95% CI per model x task x strategy).
Metrics: Summarization ROUGE-L F1; QA Exact Match and token F1 (SQuAD normalisation, best over references);
Sentiment accuracy.  The answer is the text after the LAST 'Final answer:'; if missing, a fallback is used and parsed=0.
"""
import argparse, json, re, string, collections
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results.csv")
ap.add_argument("--examples", default="examples.jsonl")
a = ap.parse_args()

ex = {}
for l in open(a.examples, encoding="utf-8"):
    e = json.loads(l); ex[e["id"]] = e
df = pd.read_csv(a.results, encoding="utf-8-sig")

def extract(text):
    t = str(text)
    ms = list(re.finditer(r"final answer\s*:", t, flags=re.I))
    if ms:
        ans = t[ms[-1].end():].strip()
        return ans, 1
    return t.strip(), 0

def norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())

def f1(p, g):
    p, g = norm(p).split(), norm(g).split()
    c = collections.Counter(p) & collections.Counter(g); n = sum(c.values())
    if not p or not g or n == 0: return 0.0
    pr, rc = n / len(p), n / len(g); return 2 * pr * rc / (pr + rc)

def sent_label(s):
    # strict: answer must be exactly Positive or Negative (e.g. "Neutral-Positive" counts as wrong)
    t = re.sub(r"[^a-z]", "", s.lower())
    return {"positive": "Positive", "negative": "Negative"}.get(t)

rl = None
rows = []
for _, r in df.iterrows():
    e = ex[r["example_id"]]; ans, parsed = extract(r["response_text"])
    q = {"parsed": parsed, "quality": np.nan, "quality_2": np.nan}
    if r["task"] == "Sentiment Analysis":
        q["quality"] = float(sent_label(ans) == e["references"][0])
    elif r["task"] == "Question Answering":
        first = ans.split("\n")[0]
        q["quality"] = float(max(norm(first) == norm(g) for g in e["references"]))   # Exact Match
        q["quality_2"] = max(f1(first, g) for g in e["references"])                    # token F1
    else:
        if rl is None:
            from rouge_score import rouge_scorer
            rl = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        q["quality"] = rl.score(e["references"][0], ans)["rougeL"].fmeasure
    rows.append(q)
sc = pd.concat([df, pd.DataFrame(rows)], axis=1)
sc.to_csv("scored.csv", index=False, encoding="utf-8-sig")

def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))

def summarize(sc):
    # average repetitions first, so the unit of analysis is the example
    per_ex = sc.groupby(["model", "task", "strategy", "example_id"]).agg(
        energy_mwh=("energy_mwh", "mean"), latency_sec=("latency_sec", "mean"), output_tokens=("output_tokens", "mean"),
        prompt_tokens=("prompt_tokens", "mean"), quality=("quality", "mean"), parsed=("parsed", "mean"),
        truncated=("truncated", "mean")).reset_index()
    g = per_ex.groupby(["model", "task", "strategy"])
    summ = g.agg(n_examples=("example_id", "nunique"), energy_mwh=("energy_mwh", "mean"), energy_sd=("energy_mwh", "std"),
                 latency_sec=("latency_sec", "mean"), output_tokens=("output_tokens", "mean"), prompt_tokens=("prompt_tokens", "mean"),
                 quality=("quality", "mean"), parse_rate=("parsed", "mean"), truncation_rate=("truncated", "mean")).reset_index()
    summ["energy_ci95"] = [ci95(per_ex[(per_ex.model == m) & (per_ex.task == t) & (per_ex.strategy == s)].energy_mwh)
                           for m, t, s in zip(summ.model, summ.task, summ.strategy)]
    return summ

# --- run-quality audit: CodeCarbon thread errors and power outliers -------------------------------
if "power_w" in sc.columns:
    med = sc.groupby("model")["power_w"].transform("median")
    sc["power_outlier"] = ((sc.power_w < 0.6 * med) | (sc.power_w > 1.6 * med)).astype(int)
else:
    sc["power_outlier"] = 0
if "cc_thread_errors" not in sc.columns:
    sc["cc_thread_errors"] = 0
sc["flagged"] = ((sc.cc_thread_errors.fillna(0) > 0) | (sc.power_outlier > 0)).astype(int)
sc.to_csv("scored.csv", index=False, encoding="utf-8-sig")
print(f"Runs: {len(sc)} | with CodeCarbon thread errors: {int((sc.cc_thread_errors.fillna(0) > 0).sum())} | power outliers: {int(sc.power_outlier.sum())} | flagged total: {int(sc.flagged.sum())}")

summ = summarize(sc)
summ.round(4).to_csv("summary.csv", index=False)
if sc.flagged.sum() > 0:
    summarize(sc[sc.flagged == 0]).round(4).to_csv("summary_clean.csv", index=False)
    print("Also wrote summary_clean.csv (flagged runs excluded) for a sensitivity check.")
print(summ.round(3).to_string(index=False))
print("\nOverall parse rate:", round(sc.parsed.mean(), 3), "| truncation rate:", round(sc.truncated.mean(), 3))
