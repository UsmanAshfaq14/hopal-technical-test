"""Run every LLM several times, save each run, and score all saved runs.

Run with: .venv\\Scripts\\python.exe scripts\\run_benchmark.py --runs 10
          .venv\\Scripts\\python.exe scripts\\run_benchmark.py --replay   (no API calls)
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import llm_config as cfg  # noqa: E402
from src.cleaning import OUT_DIR, load_clean_log  # noqa: E402
from src.llm_pipeline import (BASELINES_DIR, RESPONSES_DIR, evaluate_record, generate_model,  # noqa: E402
                              model_slug, save_record, score_json_model)
from src.prompt import build_prompt, prompt_sha256, save_prompt  # noqa: E402
from src.reference_model import discover_reference_model, evaluate_model, model_size  # noqa: E402

METRICS = ["fitness", "precision", "f1"]


def current_runs(model_name, sha):
    """Saved runs made with the current prompt, and the next free run number."""
    folder = RESPONSES_DIR / model_slug(model_name)
    matching, last = [], 0
    for path in sorted(folder.glob("run_*.json")):
        last = max(last, int(path.stem.split("_")[1]))
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["prompt_sha256"] == sha:
            matching.append(record)
        else:
            print(f"  warning: {path.name} was made with another prompt, skipped")
    return matching, last + 1


def generate_missing(models, n_runs, log, prompt, sha):
    for name in models:
        done, next_run = current_runs(name, sha)
        print(f"{name}: {len(done)}/{n_runs} runs done")
        for run in range(next_run, next_run + max(n_runs - len(done), 0)):
            print(f"  run {run} ...", flush=True)
            record = generate_model(name, log, prompt)
            save_record(record, run)
            print(f"  run {run}: {record['status']}, {len(record['attempts'])} call(s)")


def baseline_rows(log):
    rows = []
    for name in ["reference_powl", "flower", "top_variant"]:
        model = json.loads((BASELINES_DIR / f"{name}.json").read_text(encoding="utf-8"))
        rows.append({"model": f"baseline: {name}", "status": "baseline", **score_json_model(model, log)})
    tree, net, im, fm = discover_reference_model(log)
    m = evaluate_model(log, net, im, fm)
    rows.append({"model": "Inductive Miner (reference)", "status": "baseline",
                 **{k: v for k, v in m.items() if k != "time_s"}, **model_size(net)})
    return rows


def summarise(runs):
    llm = runs[runs["status"].isin(["success", "failed", "api_failed"])]
    rows = []
    for name, g in llm.groupby("model", sort=False):
        ok = g[g["status"] == "success"]
        scored = g[g["status"] != "api_failed"]
        row = {"model": name, "runs": len(g), "api_failed": int((g["status"] == "api_failed").sum()),
               "success_rate": round(len(ok) / len(scored), 3) if len(scored) else None,
               "first_reply_valid_rate": round(scored["first_reply_valid"].mean(), 3) if len(scored) else None}
        for m in METRICS:
            s = ok[m] if m in ok else pd.Series(dtype=float)
            row.update({f"{m}_mean": s.mean(), f"{m}_sd": s.std(), f"{m}_median": s.median(),
                        f"{m}_min": s.min(), f"{m}_max": s.max()})
        for col in ["total_errors", "n_fix_iterations", "n_missing_activities", "transitions",
                    "latency_s", "total_tokens"]:
            source = ok if col in ["n_missing_activities", "transitions"] else scored
            row[f"{col}_mean"] = source[col].mean() if col in source else None
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=cfg.CORE_MODELS)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--replay", action="store_true", help="only re-score the saved runs")
    args = parser.parse_args()

    log = load_clean_log()
    prompt = build_prompt(log)
    sha = prompt_sha256(prompt)
    save_prompt(prompt)
    print(f"prompt: {len(prompt)} characters, sha256 {sha[:12]}")

    if not args.replay:
        generate_missing(args.models, args.runs, log, prompt, sha)

    rows = []
    for name in args.models:
        for record in current_runs(name, sha)[0]:
            rows.append(evaluate_record(record, log))
    runs = pd.DataFrame(rows + baseline_rows(log))
    summary = summarise(runs)
    runs.to_csv(OUT_DIR / "llm_runs.csv", index=False, lineterminator="\n")
    summary.to_csv(OUT_DIR / "llm_summary.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(runs[["model", "run", "status", "n_fix_iterations", "total_errors", "fitness",
                "precision", "f1"]].to_string(index=False))
    print("\n", summary[["model", "runs", "success_rate", "fitness_mean", "precision_mean",
                         "f1_mean", "f1_sd"]].to_string(index=False))


if __name__ == "__main__":
    main()
