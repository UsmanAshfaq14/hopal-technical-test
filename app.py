"""Reference model, live LLM queries and comparison of the LLMs.

Run with: .venv\\Scripts\\python.exe -m streamlit run app.py
"""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pm4py
import streamlit as st

from src import llm_config as cfg
from src.cleaning import OUT_DIR, PROJECT_ROOT, load_clean_log
from src.llm_pipeline import evaluate_record, generate_model, load_records, model_slug
from src.powl_json import to_powl
from src.reference_model import discover_reference_model, evaluate_model, model_size, petri_net_dot

LIVE_DIR = OUT_DIR / "live_runs"  # kept apart from llm_responses, which the benchmark counts
RUNS_CSV = OUT_DIR / "llm_runs.csv"
STATS_CSV = OUT_DIR / "stats_tests.csv"
MOCK_LABEL = "Mock (no API, test double)"
REFERENCES = {"Inductive Miner (reference)": "IM", "baseline: top_variant": "top variant",
              "baseline: flower": "flower"}

st.set_page_config(page_title="HOPAL: LLM process models", layout="wide")


@st.cache_data
def get_log():
    return load_clean_log()


@st.cache_resource
def get_reference(_log):
    tree, net, im, fm = discover_reference_model(_log)
    return tree, petri_net_dot(net, im, fm), evaluate_model(_log, net, im, fm)


@st.cache_data(show_spinner="Scoring the model...")
def score(record_json, _log):
    return evaluate_record(json.loads(record_json), _log)


@st.cache_data
def model_dot(model_json):
    net, im, fm = pm4py.convert_to_petri_net(to_powl(json.loads(model_json)))
    return petri_net_dot(net, im, fm)


def key_available(model_name):
    env = cfg.PROVIDERS[cfg.MODELS[model_name]["provider"]]["api_key_env"]
    return env is None or bool(os.getenv(env))


def show_metrics(m):
    cols = st.columns(4)
    cols[0].metric("Fitness (alignments)", f"{m['fitness']:.4f}")
    cols[1].metric("Traces fitting", f"{m['pct_fitting_traces']:.1f} %")
    cols[2].metric("Precision (alignments)", f"{m['precision']:.4f}")
    cols[3].metric("F1", f"{m['f1']:.4f}")


def show_run(record, log):
    row = score(json.dumps(record), log)
    cols = st.columns(4)
    cols[0].metric("Status", row["status"])
    cols[1].metric("Fix iterations", row["n_fix_iterations"])
    cols[2].metric("Errors", row["total_errors"])
    cols[3].metric("Latency", f"{row['latency_s']:.1f} s")

    errors = [{"attempt": i + 1, "category": e["category"], "message": e["message"]}
              for i, a in enumerate(record["attempts"]) for e in a["errors"]]
    if errors:
        st.dataframe(pd.DataFrame(errors), hide_index=True, width="stretch")

    if record["status"] == "success" and "eval_error" not in row:
        show_metrics(row)
        if row["missing_activities"]:
            st.warning(f"Missing activities: {row['missing_activities']}")
        st.graphviz_chart(model_dot(json.dumps(record["final_model"])))
    elif "eval_error" in row:
        st.error(row["eval_error"])

    with st.expander("Prompt"):
        st.code(record["messages"][0]["content"], language=None)
    fix_prompts = [m["content"] for m in record["messages"][1:] if m["role"] == "user"]
    for i, attempt in enumerate(record["attempts"]):
        with st.expander(f"Reply {i + 1} (finish reason: {attempt['finish_reason']})"):
            st.code(attempt["reply"], language="json")
            if i < len(fix_prompts):
                st.markdown("**Fix prompt sent back:**")
                st.code(fix_prompts[i], language=None)


def save_live_run(record):
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = LIVE_DIR / f"{model_slug(record['model_name'])}_{stamp}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def reference_tab(log):
    st.header("Reference model (Inductive Miner)")
    cols = st.columns(4)
    cols[0].metric("Cases", log["case:concept:name"].nunique())
    cols[1].metric("Events", len(log))
    cols[2].metric("Activities", log["concept:name"].nunique())
    cols[3].metric("Variants", len(pm4py.get_variants(log)))
    tree, dot, metrics = get_reference(log)
    show_metrics(metrics)
    st.graphviz_chart(dot)
    with st.expander("Process tree"):
        st.code(str(tree), language=None)


def query_tab(log):
    st.header("Query an LLM")
    names = list(cfg.MODELS)
    name = st.selectbox("Model", names, format_func=lambda n: MOCK_LABEL if n == "mock" else n)
    model = cfg.MODELS[name]
    st.caption(f"{model['model_id']} | family: {model['family']} | size: {model['size']}")
    ready = key_available(name)
    if not ready:
        env = cfg.PROVIDERS[model["provider"]]["api_key_env"]
        st.info(f"{env} is not set in .env, so this model can't be queried. The mock works without keys.")
    if st.button("Send prompt", disabled=not ready):
        with st.spinner(f"Waiting for {name}..."):
            record = generate_model(name, log)
        record["saved_to"] = save_live_run(record).relative_to(PROJECT_ROOT).as_posix()
        st.session_state.setdefault("live_runs", []).append(record)
    if st.session_state.get("live_runs"):
        record = st.session_state["live_runs"][-1]
        st.subheader(f"Last live run: {record['model_name']}")
        st.caption(f"saved to {record['saved_to']}")
        show_run(record, log)

    st.divider()
    st.header("Browse saved runs")
    records = load_records()
    if not records:
        st.info("No saved benchmark runs yet (scripts/run_benchmark.py).")
        return
    saved_models = list(dict.fromkeys(r["model_name"] for r in records))
    chosen = st.selectbox("Model ", saved_models)
    runs = {r["run"]: r for r in records if r["model_name"] == chosen}
    run = st.selectbox("Run", sorted(runs))
    show_run(runs[run], log)


def comparison_table(runs):
    llm = runs[runs["status"] != "baseline"]
    rows = []
    for name, g in llm.groupby("model", sort=False):
        ok = g[g["status"] == "success"]
        scored = g[g["status"] != "api_failed"]
        rows.append({"model": name, "runs": len(g),
                     "success rate": len(ok) / len(scored) if len(scored) else np.nan,
                     "F1 mean": ok["f1"].mean(), "F1 sd": ok["f1"].std(), "F1 median": ok["f1"].median(),
                     "fitness": ok["fitness"].mean(), "% fitting traces": ok["pct_fitting_traces"].mean(),
                     "precision": ok["precision"].mean(), "fix iterations": scored["n_fix_iterations"].mean(),
                     "errors": scored["total_errors"].mean(),
                     "missing activities": ok["n_missing_activities"].mean(),
                     "transitions": ok["transitions"].mean(), "latency s": scored["latency_s"].mean(),
                     "tokens": scored["total_tokens"].mean()})
    for _, r in runs[runs["status"] == "baseline"].iterrows():
        rows.append({"model": r["model"], "runs": 1, "F1 mean": r["f1"], "F1 median": r["f1"],
                     "fitness": r["fitness"], "% fitting traces": r["pct_fitting_traces"],
                     "precision": r["precision"], "transitions": r["transitions"]})
    return pd.DataFrame(rows).set_index("model")


def f1_chart(runs):
    llm = runs[(runs["status"] == "success") & runs["f1"].notna()]
    models = list(dict.fromkeys(llm["model"]))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    rng = np.random.default_rng(0)
    for i, name in enumerate(models):
        values = llm.loc[llm["model"] == name, "f1"]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, alpha=0.7)
    refs = runs[runs["model"].isin(REFERENCES)].set_index("model")["f1"]
    for name, value in refs.items():
        ax.axhline(value, linestyle="--", linewidth=1, color="grey")
        ax.text(len(models) - 0.5, value, f" {REFERENCES[name]}", va="center", fontsize=8)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("F1 per run")
    fig.tight_layout()
    return fig


def comparison_tab(log):
    st.header("Comparison of the LLMs")
    if st.button("Recompute from saved responses"):
        with st.spinner("Re-scoring every saved run (no API calls)..."):
            subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_benchmark.py"), "--replay"],
                           cwd=PROJECT_ROOT, check=True, capture_output=True)
    if not RUNS_CSV.exists():
        st.info("No results yet: run scripts/run_benchmark.py first.")
        return
    runs = pd.read_csv(RUNS_CSV)
    live = [dict(score(json.dumps(r), log), model=f"live: {r['model_name']}")
            for r in st.session_state.get("live_runs", [])]
    if live:
        runs = pd.concat([runs, pd.DataFrame(live)], ignore_index=True)
    st.dataframe(comparison_table(runs).style.format(precision=4), width="stretch")
    st.pyplot(f1_chart(runs))
    if STATS_CSV.exists():
        st.subheader("Statistical tests")
        st.dataframe(pd.read_csv(STATS_CSV), hide_index=True, width="stretch")


log = get_log()
tab1, tab2, tab3 = st.tabs(["Reference model", "Query an LLM", "Comparison"])
with tab1:
    reference_tab(log)
with tab2:
    query_tab(log)
with tab3:
    comparison_tab(log)
