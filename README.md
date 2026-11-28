# HOPAL technical test: process mining of an emergency department log

This repository cleans an emergency-department event log, discovers a reference
process model from it with pm4py, and compares it with process models generated
by LLMs from a summary of the same log (using POWL, following Kourani et al., 2024).

## Setup

Requires Python 3.12. The Graphviz binary is **not** needed.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in the API keys in .env
```

Linux / macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env          # then fill in the API keys in .env
```

## Data

`data/urgences_journal.csv` is the event log provided with the test. It is kept
as is; all the cleaning is done in `src/cleaning.py`.

## How to run

Commands are shown for Windows. On Linux or macOS, replace `.\.venv\Scripts\python.exe`
with `.venv/bin/python`. Steps 1 to 6 need no API key.

1. Clean the log (Task 1). Writes `outputs/cleaned_log.csv`, the anomaly table and the statistics.
   ```powershell
   .\.venv\Scripts\python.exe -m src.cleaning
   ```
2. Discover and score the reference model (Task 2).
   ```powershell
   .\.venv\Scripts\python.exe -m src.reference_model
   ```
3. Re-run the notebook for Tasks 1 and 2 (it shows the evidence behind each cleaning step).
   ```powershell
   .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_cleaning_and_reference_model.ipynb
   ```
   Use `python -m nbconvert`, not `python -m jupyter nbconvert`: the latter can pick up
   another Python installation. Without the Graphviz binary the models are shown as text.
4. Check the LLM pipeline without any API call.
   ```powershell
   .\.venv\Scripts\python.exe scripts/self_test.py
   ```
5. Re-score the saved LLM responses and run the statistical tests.
   ```powershell
   .\.venv\Scripts\python.exe scripts/run_benchmark.py --replay
   .\.venv\Scripts\python.exe scripts/analyze_results.py
   ```
6. Start the app (Task 3). It opens in the browser.
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
   Without keys, the "Mock" model shows the fix loop and every saved run can be browsed.
7. Optional, with keys in `.env`: list the available models, then run the benchmark
   (finished runs are kept and skipped).
   ```powershell
   .\.venv\Scripts\python.exe scripts/check_llm_access.py
   .\.venv\Scripts\python.exe scripts/run_benchmark.py --runs 10
   ```

## Repository layout

- `data/urgences_journal.csv`: the raw event log. `data/baselines/`: three hand-written models used as reference points.
- `src/cleaning.py`: Task 1, cleaning steps, anomaly table and statistics.
- `src/reference_model.py`: Task 2, Inductive Miner model and the metrics used for every model.
- `src/prompt.py`, `src/powl_json.py`, `src/llm_pipeline.py`, `src/llm_config.py`: Task 3, prompt, model format and validation, LLM calls with the fix loop, model settings.
- `notebooks/`: Tasks 1 and 2 with their outputs.
- `scripts/`: self test, benchmark runner, statistics, API key check.
- `app.py`: the Streamlit app.
- `outputs/`: everything the code produces, including every LLM response (`llm_responses/`) and the runs left out of the benchmark (`excluded_runs/`).
- `SYNTHESE.md`: method, results and answer.

## Reproducibility

Fitness, precision, F1 and the share of fitting traces come from alignments and are deterministic;
the whole pipeline was also checked in a clean `python:3.12-slim` container. Some files change when
they are regenerated without any real difference: `cleaned_log.xes` (order of the extensions),
`reference_model.dot` and `.pnml` (internal ids), the PNG figures, the timing columns, and the
token-replay values of models that use the same activity twice.

## Results

Gemini 3.6 Flash produced the most faithful models. In all 10 runs, its model scores exactly like the Inductive Miner reference (F1 0.9707, every trace fitting), and every one of its runs is above every run of gpt-oss-120b, gpt-oss-20b and Qwen3.8-27B. No LLM did better than the Inductive Miner. Details, statistics and limitations are in [SYNTHESE.md](SYNTHESE.md).
