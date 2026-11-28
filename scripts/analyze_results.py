"""Statistical comparison of the LLM runs (Kruskal-Wallis, Mann-Whitney U with Holm, Cliff's delta).

Run with: .venv\\Scripts\\python.exe scripts\\analyze_results.py
"""
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def cliffs_delta(a, b):
    # share of pairs where a > b minus share where a < b, from -1 to 1
    greater = sum(x > y for x in a for y in b)
    less = sum(x < y for x in a for y in b)
    return (greater - less) / (len(a) * len(b))


def holm(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running_max = [None] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(running_max, 1.0)
    return adjusted


def compare(groups, metric):
    """groups: {model: list of values}. Returns one row for Kruskal-Wallis and one per pair."""
    groups = {m: v for m, v in groups.items() if v}  # a model without any successful run
    rows = []
    try:
        stat, p = kruskal(*groups.values())
        rows.append({"metric": metric, "test": "kruskal-wallis", "pair": "all", "statistic": stat, "p": p})
    except ValueError as exc:  # all values identical
        rows.append({"metric": metric, "test": "kruskal-wallis", "pair": "all",
                     "note": f"not computable ({exc})"})
    pairs = []
    for m1, m2 in combinations(groups, 2):
        a, b = groups[m1], groups[m2]
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
        pairs.append({"metric": metric, "test": "mann-whitney-u", "pair": f"{m1} vs {m2}",
                      "statistic": stat, "p": p, "cliffs_delta": cliffs_delta(a, b),
                      "n1": len(a), "n2": len(b)})
    for row, p_holm in zip(pairs, holm([r["p"] for r in pairs])):
        row["p_holm"] = p_holm
    return rows + pairs


def main():
    runs = pd.read_csv(OUT_DIR / "llm_runs.csv")
    llm = runs[runs["status"].isin(["success", "failed"])]  # api_failed runs are not model results
    ok = llm[llm["status"] == "success"]
    models = list(dict.fromkeys(llm["model"]))

    rows = []
    rows += compare({m: ok.loc[ok["model"] == m, "f1"].tolist() for m in models}, "f1")
    rows += compare({m: ok.loc[ok["model"] == m, "pct_fitting_traces"].tolist() for m in models},
                    "pct_fitting_traces")
    f1_zero = llm.assign(f1=llm["f1"].where(llm["status"] == "success", 0.0))
    rows += compare({m: f1_zero.loc[f1_zero["model"] == m, "f1"].tolist() for m in models},
                    "f1 (failed runs = 0)")

    columns = ["metric", "test", "pair", "statistic", "p", "p_holm", "cliffs_delta", "n1", "n2", "note"]
    stats = pd.DataFrame(rows).reindex(columns=columns)
    stats.to_csv(OUT_DIR / "stats_tests.csv", index=False, lineterminator="\n", float_format="%.6g")

    pd.set_option("display.width", 200, "display.max_columns", 12)
    print(ok.groupby("model", sort=False)["f1"].agg(["count", "median", "mean", "std"]).round(4))
    print()
    print(stats.drop(columns=["n1", "n2"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
