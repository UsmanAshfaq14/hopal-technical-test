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

## Results
