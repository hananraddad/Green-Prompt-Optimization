# Green Prompt Optimization — Energy of Prompting Strategies in Local LLMs

Code, prompts, and raw measurements for the paper *"Green Prompt Optimization for Digital Sustainability: Evaluating the Impact of Prompting Strategies on Energy Consumption in Large Language Models"* (Group G06, Palestine Technical University – Kadoorie).

## Design
2 models (qwen2.5:7b, llama3.1:8b via Ollama, CPU only) x 3 tasks (SST-2, SQuAD v1.1, CNN/DailyMail 3.0.0) x 4 strategies (zero-shot, few-shot, CoT, role-based) x 15 examples x 2 repetitions = 720 runs.
Temperature 0, seed 42, max 512 generated tokens, CodeCarbon 3.3.2 (machine mode, 1 s sampling), a new tracker per run.

## Contents
- `code/prepare_data.py` — samples 15 labelled examples per task (seed 42).
- `code/strategies.py` — all prompt templates (the four strategies per task).
- `code/run_experiment.py` — runs the experiment (randomized order, seed 42) and logs energy, latency, and tokens.
- `code/score_quality.py` — scores accuracy, exact match / F1, and ROUGE-L.
- `data/examples.jsonl` — the 45 examples actually used (15 per task: 7 positive and 8 negative SST-2 sentences, 15 SQuAD questions, 15 CNN/DailyMail articles) with their reference answers.
- `data/results_scored.csv` — one row per run (720 rows): tokens, latency, CodeCarbon CPU/GPU/RAM energy, model response, parsed answer, quality score.
- `analysis/analysis.py` — statistics used in the paper (95% CI, Friedman, Wilcoxon + Holm, sensitivity analyses).

## Reproduce
```
pip install ollama codecarbon datasets rouge-score pandas scipy
ollama pull qwen2.5:7b && ollama pull llama3.1:8b
python code/prepare_data.py        # or copy data/examples.jsonl here to reuse the exact examples of the paper
python code/run_experiment.py --baseline 60   # idle power
python code/run_experiment.py
python code/score_quality.py
cd analysis && mkdir -p out && python analysis.py   # statistics (reads ../data/results_scored.csv)
```

## Notes
- Primary energy metric: CPU + RAM (`cpu_energy_kwh + ram_energy_kwh`). The GPU was not used for inference but its idle draw varied, so total energy is a sensitivity analysis.
- On Windows, CodeCarbon's CPU/RAM readings appear to come from a power model; read absolute values as estimates.
- 89 runs are flagged (`flagged`) because a CodeCarbon background thread raised an error after the run finished; they are analyzed separately in the paper.
- Absolute values depend on the hardware (Lenovo LOQ 83DV, i7-13650HX, 24 GB RAM, Windows 11); only relative differences are expected to transfer.

## License
Code: MIT. Data: CC BY 4.0. (Change if the group prefers another license.)
