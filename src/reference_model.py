"""Task 2: Inductive Miner reference model and the metrics shared with the LLM benchmark.

Run with: .venv\\Scripts\\python.exe -m src.reference_model
"""
import json
import time

import pm4py
from pm4py.visualization.petri_net import visualizer as pn_visualizer
from pm4py.visualization.process_tree import visualizer as pt_visualizer

from src.cleaning import OUT_DIR, load_clean_log

# IM without noise filtering gives fitness 1.0 on a clean log, so precision is what matters
REFERENCE_NOISE_THRESHOLD = 0.0


def discover_reference_model(log, noise_threshold=REFERENCE_NOISE_THRESHOLD):
    tree = pm4py.discover_process_tree_inductive(log, noise_threshold=noise_threshold)
    net, im, fm = pm4py.convert_to_petri_net(tree)
    return tree, net, im, fm


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, round(time.perf_counter() - start, 2)


def evaluate_model(log, net, im, fm):
    """Metrics for any Petri net, used unchanged for the LLM models."""
    # alignments are the main metrics, token replay is only a cross-check
    fit, t_fit = timed(pm4py.fitness_alignments, log, net, im, fm)
    prec, t_prec = timed(pm4py.precision_alignments, log, net, im, fm)
    tbr_fit, t_tbr_fit = timed(pm4py.fitness_token_based_replay, log, net, im, fm)
    tbr_prec, t_tbr_prec = timed(pm4py.precision_token_based_replay, log, net, im, fm)
    fitness = fit["log_fitness"]
    f1 = 2 * fitness * prec / (fitness + prec) if fitness + prec > 0 else 0.0
    return {
        "fitness": round(fitness, 4),
        "pct_fitting_traces": round(fit["percentage_of_fitting_traces"], 2),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "tbr_fitness": round(tbr_fit["log_fitness"], 4),
        "tbr_precision": round(tbr_prec, 4),
        "time_s": {"fitness": t_fit, "precision": t_prec,
                   "tbr_fitness": t_tbr_fit, "tbr_precision": t_tbr_prec},
    }


def model_size(net):
    silent = sum(1 for t in net.transitions if t.label is None)
    return {"places": len(net.places), "transitions": len(net.transitions),
            "visible_transitions": len(net.transitions) - silent,
            "silent_transitions": silent, "arcs": len(net.arcs)}


# building the DOT text doesn't need the Graphviz binary, only rendering does
def petri_net_dot(net, im, fm):
    return pn_visualizer.apply(net, im, fm).source


def process_tree_dot(tree):
    return pt_visualizer.apply(tree).source


def main():
    log = load_clean_log()
    (tree, net, im, fm), t_discovery = timed(discover_reference_model, log)
    metrics = evaluate_model(log, net, im, fm)
    metrics["time_s"]["discovery"] = t_discovery
    result = {"algorithm": "Inductive Miner", "noise_threshold": REFERENCE_NOISE_THRESHOLD,
              **metrics, "size": model_size(net)}
    print("Reference process tree:\n", tree, "\n")
    print(json.dumps(result, indent=2))

    OUT_DIR.mkdir(exist_ok=True)
    pm4py.write_pnml(net, im, fm, str(OUT_DIR / "reference_model.pnml"))
    with open(OUT_DIR / "reference_model.dot", "w", encoding="utf-8", newline="\n") as f:
        f.write(petri_net_dot(net, im, fm))
    with open(OUT_DIR / "reference_model_tree.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(str(tree) + "\n")
    with open(OUT_DIR / "reference_metrics.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
    print(f"\nOutputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
