"""Checks the JSON-POWL path and the fix loop without any API key.

Run with: .venv\\Scripts\\python.exe scripts\\self_test.py
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import load_clean_log  # noqa: E402
from src.llm_pipeline import BASELINES_DIR, evaluate_record, generate_model, score_json_model  # noqa: E402
from src.powl_json import extract_json, validate  # noqa: E402


def baseline(name):
    return json.loads((BASELINES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def categories(text, activities):
    try:
        model = extract_json(text)
    except ValueError:
        return ["parse"]
    return [e["category"] for e in validate(model, activities)]


def main():
    log = load_clean_log()
    activities = sorted(log["concept:name"].unique())

    ref = score_json_model(baseline("reference_powl"), log)
    print("reference_powl:", ref)
    assert ref["pct_fitting_traces"] == 100.0
    assert abs(ref["precision"] - 0.9431) <= 0.0005

    flower = score_json_model(baseline("flower"), log)
    print("flower:", flower)
    assert flower["pct_fitting_traces"] == 100.0
    assert flower["precision"] < 0.5

    top = score_json_model(baseline("top_variant"), log)
    print("top_variant:", top)
    assert top["precision"] > 0.99
    assert top["fitness"] < 1.0

    act = lambda label: {"type": "activity", "label": label}
    cases = {
        "broken JSON": ('{"type": "xor", "children": [', "parse"),
        "unknown type": (json.dumps({"type": "sequence", "nodes": []}), "schema"),
        "xor with one child": (json.dumps({"type": "xor", "children": [act("Tri IAO")]}), "schema"),
        "missing accent": (json.dumps(act("Consultation medicale")), "unknown_activity"),
        "cycle": (json.dumps({"type": "partial_order", "nodes": {"a": act("Tri IAO"), "b": act("Biologie")},
                              "order": [["a", "b"], ["b", "a"]]}), "order"),
        "unknown id": (json.dumps({"type": "partial_order", "nodes": {"a": act("Tri IAO")},
                                   "order": [["a", "z"]]}), "order"),
    }
    for name, (text, expected) in cases.items():
        found = categories(text, activities)
        print(f"validator, {name}: {found}")
        assert expected in found, name

    record = generate_model("mock", log)
    row = evaluate_record(record, log)
    print("mock run:", {k: row[k] for k in ["status", "n_calls", "n_fix_iterations", "errors_parse", "precision"]})
    assert row["status"] == "success" and row["n_fix_iterations"] == 1

    print("\nAll self-tests passed.")


if __name__ == "__main__":
    main()
