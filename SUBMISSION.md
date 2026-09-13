# Submission checklist

Everything the brief asks for, and where it is.

| Requirement | Location |
|---|---|
| Local command `python run.py --input turns.jsonl --output results.jsonl --threshold 0.5` | `run.py` |
| Documented defaults | `config/default.yaml` (baseline), `config/final_v2.yaml` (submitted) |
| Setup and model-download instructions | `README.md`, `scripts/download_models.py` |
| Dependencies | `requirements.txt` (note the `numpy<2` and `huggingface_hub<0.26` pins) |
| Hardware / runtime measurements | `reports/investigation.md` §2 |
| Baseline results | §4 |
| Revision rounds with before/after | §5.1–5.4 |
| Rejected changes and negative results | §5.6 |
| Investigation report | `reports/investigation.md` |
| Case log | `reports/case_log.csv` (97 reviewed cases across two sessions); analysis in §8 |
| Dataset with labels and splits | `data/dev/`, `data/eval/` (`turns.jsonl`, `labels.jsonl`, `sessions.json`, `stats.json`, `audio/`) |
| Source links and reuse terms | `data/raw/sources_dev.json`, `data/raw/sources_test.json`; AMI is CC BY 4.0 |
| Preparation scripts | `scripts/fetch_ami.py`, `scripts/build_dataset.py` |
| Metrics on held-out data with counts | §6.2 |
| Threshold sweep | §6.1 (dev halves), §6.2 (eval); see §5.3 on why each point is a separate run |
| Coverage reported | §4, §5.4, §6.2 — unchanged at 0.577 turns / 0.994 participants across all rounds |
| Undefined metrics reported as unavailable | `scripts/evaluate.py` returns `"unavailable"`, never zero |