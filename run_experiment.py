"""G06 experiment runner: 2 models x 3 tasks x 4 strategies x N examples x R repetitions.

  python run_experiment.py --pilot     # 1 example, 1 repetition: measures time, checks setup
  python run_experiment.py             # full run (resumable: just run it again after an interruption)
  python run_experiment.py --baseline 60   # idle-power baseline only (60 s)
  python run_experiment.py --dry-run   # fake model + fake energy, to test the pipeline only
"""
import argparse, csv, json, os, random, time, datetime, threading
from strategies import TASKS, STRATEGIES, build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--examples", default="examples.jsonl")
ap.add_argument("--models", nargs="+", default=["qwen2.5:7b", "llama3.1:8b"])
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--pause", type=float, default=2.0, help="seconds between runs")
ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--out", default="results.csv")
ap.add_argument("--logs", default="codecarbon_logs")
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--baseline", type=float, default=0, help="measure idle power for N seconds and exit")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

TEMPERATURE = 0.0

# CodeCarbon 3.3.2 can raise a harmless-looking TypeError in its background power-sampling thread right
# after tracker.stop() on Windows. We count these errors per run so affected runs can be audited/excluded.
CC_ERR = [0]
def _thread_hook(args):
    CC_ERR[0] += 1
    with open("codecarbon_thread_errors.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now()} {args.exc_type.__name__}: {args.exc_value}\n")
threading.excepthook = _thread_hook
COLS = ["run_id", "timestamp", "model", "task", "strategy", "example_id", "rep", "order",
        "prompt_tokens", "output_tokens", "truncated", "latency_sec", "energy_kwh", "energy_mwh",
        "emissions_kg", "power_w", "cc_thread_errors", "cpu_energy_kwh", "gpu_energy_kwh", "ram_energy_kwh", "tracking_mode",
        "country", "cpu_model", "gpu_model", "response_text"]

def make_tracker():
    from codecarbon import EmissionsTracker
    return EmissionsTracker(project_name="Green_Prompt_G06", measure_power_secs=1,
                            save_to_file=True, output_dir=a.logs, log_level="error")

def gen_opts():
    o = {"temperature": TEMPERATURE, "num_predict": a.max_tokens, "seed": a.seed, "num_gpu": 0}  # CPU only
    return o

if a.baseline:
    os.makedirs(a.logs, exist_ok=True)
    t = make_tracker(); t.start(); time.sleep(a.baseline); t.stop()
    d = t.final_emissions_data
    print(f"Idle baseline over {a.baseline:.0f} s: {d.energy_consumed*1e6:.3f} mWh  ({d.energy_consumed*1e6/a.baseline*3600:.1f} mWh per hour idle)")
    print("CPU/GPU/RAM energy (kWh):", d.cpu_energy, d.gpu_energy, d.ram_energy, "| mode:", getattr(d, "tracking_mode", "?"))
    raise SystemExit

examples = [json.loads(l) for l in open(a.examples, encoding="utf-8")]
if a.pilot:
    seen, keep = set(), []
    for e in examples:
        if e["task"] not in seen:
            seen.add(e["task"]); keep.append(e)
    examples, a.reps = keep, 1

done = set()
if os.path.exists(a.out):
    with open(a.out, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            done.add((r["model"], r["task"], r["strategy"], r["example_id"], r["rep"]))
else:
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerow(COLS)
os.makedirs(a.logs, exist_ok=True)

if not a.dry_run:
    import ollama
else:
    ollama = None

def fake_generate(prompt, rnd):
    n = rnd.randint(40, 256)
    ans = "Positive" if "Positive or Negative" in prompt else "the answer"
    return f"Some reasoning here.\nFinal answer: {ans}", len(prompt.split()), n

run_no, t0 = 0, time.time()
for model in a.models:
    plan = [(model, e["task"], s, e, r) for e in examples for s in STRATEGIES for r in range(1, a.reps + 1)]
    random.Random(a.seed).shuffle(plan)          # interleave strategies to avoid drift effects
    todo = [p for p in plan if (p[0], p[1], p[2], p[3]["id"], str(p[4])) not in done]
    print(f"\n=== {model}: {len(plan)} runs planned, {len(plan)-len(todo)} already done, {len(todo)} to go ===")
    if not todo:
        continue
    if not a.dry_run:
        try:
            ollama.generate(model=model, prompt="Hello", options={"num_predict": 5, "num_gpu": 0})   # warm-up
        except Exception as ex:
            print(f"Cannot run {model}: {ex}"); continue
    rnd = random.Random(a.seed)
    for i, (m, task, strat, ex, rep) in enumerate(todo, 1):
        prompt = build_prompt(task, strat, ex)
        order = plan.index((m, task, strat, ex, rep)) + 1
        if a.dry_run:
            text, ptok, otok = fake_generate(prompt, rnd); t_lat = 0.01; d = None
            energy = otok * 1e-6; emis = energy * 0.5161; extra = {}; cc_err = 0
        else:
            err0 = CC_ERR[0]
            tracker = make_tracker(); tracker.start(); t1 = time.perf_counter()
            try:
                resp = ollama.generate(model=m, prompt=prompt, options=gen_opts())
                text = resp["response"].strip(); ptok = resp.get("prompt_eval_count", 0); otok = resp.get("eval_count", 0)
                ok = True
            except Exception as err:
                ok, text, ptok, otok = False, f"Error: {err}", 0, 0
            t_lat = round(time.perf_counter() - t1, 4)
            emis = tracker.stop(); d = tracker.final_emissions_data
            time.sleep(0.5)   # let CodeCarbon's background threads finish so errors are attributed to this run
            cc_err = CC_ERR[0] - err0
            if not ok:
                open("errors.log", "a", encoding="utf-8").write(f"{datetime.datetime.now()} {m} {task} {strat} {ex['id']} {rep} {text}\n")
                time.sleep(a.pause); continue
            energy = d.energy_consumed if d else 0.0
            g = lambda k: getattr(d, k, "") if d else ""
            extra = {"cpu_energy_kwh": g("cpu_energy"), "gpu_energy_kwh": g("gpu_energy"), "ram_energy_kwh": g("ram_energy"),
                     "tracking_mode": g("tracking_mode"), "country": g("country_name"),
                     "cpu_model": g("cpu_model"), "gpu_model": g("gpu_model")}
        row = {"run_id": f"{m}|{task}|{strat}|{ex['id']}|{rep}", "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
               "model": m, "task": task, "strategy": strat, "example_id": ex["id"], "rep": rep, "order": order,
               "prompt_tokens": ptok, "output_tokens": otok, "truncated": int(otok >= a.max_tokens),
               "latency_sec": t_lat, "energy_kwh": energy, "energy_mwh": energy * 1e6, "emissions_kg": emis, "power_w": (energy * 3.6e6 / t_lat) if t_lat else "", "cc_thread_errors": cc_err,
               "response_text": text, **extra}
        with open(a.out, "a", encoding="utf-8-sig", newline="") as f:
            csv.DictWriter(f, fieldnames=COLS).writerow({c: row.get(c, "") for c in COLS})
        run_no += 1
        el = time.time() - t0
        eta = el / run_no * (len(todo) - i) / 60 if run_no else 0
        print(f"[{m}] {i}/{len(todo)} {task[:5]}|{strat[:6]}|{ex['id']}|r{rep}  {t_lat:.1f}s {energy*1e6:.1f}mWh  ETA(model) {eta:.0f} min")
        time.sleep(0 if a.dry_run else a.pause)
print("\nFinished. Results in", a.out)
