"""The prompt sent to every LLM: role, JSON-POWL format, log abstraction, one example, errors to avoid."""
import hashlib

import pm4py

from src.cleaning import OUT_DIR

PROMPT_PATH = OUT_DIR / "llm_prompt.txt"

ROLE = """You are an expert in process modelling. You are also the owner of the process of a hospital \
emergency department, and you know how patients flow through it. Your task is to build one process \
model that describes this process, based on the event data summarised below."""

FORMAT = """Write the model as ONE JSON object in the following language (POWL). A node is one of:

- {"type": "activity", "label": "<exact activity name>"}
- {"type": "silent"}
  An invisible step. Use it to make something optional: {"type": "xor", "children": [X, {"type": "silent"}]}.
- {"type": "xor", "children": [node, node, ...]}
  Exclusive choice: exactly one child is executed. At least 2 children.
- {"type": "loop", "do": node, "redo": node}
  "do" is executed; then the loop either ends, or "redo" is executed followed by "do" again, any number of times.
- {"type": "partial_order", "nodes": {"id1": node, "id2": node, ...}, "order": [["id1", "id2"], ...]}
  Every node is executed. ["id1", "id2"] means id1 must finish before id2 starts. Nodes that are not
  ordered (directly or through other nodes) can run concurrently, in any order. A sequence is a
  partial order whose order forms a chain."""

EXAMPLE = """Example on a different process (order handling), to show the expected answer.

Activities: Receive order, Check stock, Check credit, Ship goods, Send invoice, Send reminder, Receive payment, Reject order, Close order

Variants:
 Receive order -> Check stock -> Check credit -> Ship goods -> Send invoice -> Receive payment -> Close order ( frequency = 40 )
 Receive order -> Check credit -> Check stock -> Ship goods -> Send invoice -> Send reminder -> Receive payment -> Close order ( frequency = 15 )
 Receive order -> Check stock -> Check credit -> Reject order -> Close order ( frequency = 8 )
 Receive order -> Check credit -> Check stock -> Ship goods -> Send invoice -> Send reminder -> Send reminder -> Receive payment -> Close order ( frequency = 3 )

Answer:
```json
{"type": "partial_order",
 "nodes": {
   "receive": {"type": "activity", "label": "Receive order"},
   "stock": {"type": "activity", "label": "Check stock"},
   "credit": {"type": "activity", "label": "Check credit"},
   "decision": {"type": "xor", "children": [
     {"type": "partial_order",
      "nodes": {
        "ship": {"type": "activity", "label": "Ship goods"},
        "invoice": {"type": "activity", "label": "Send invoice"},
        "reminders": {"type": "loop", "do": {"type": "silent"},
                      "redo": {"type": "activity", "label": "Send reminder"}},
        "pay": {"type": "activity", "label": "Receive payment"}},
      "order": [["ship", "invoice"], ["invoice", "reminders"], ["reminders", "pay"]]},
     {"type": "activity", "label": "Reject order"}]},
   "close": {"type": "activity", "label": "Close order"}},
 "order": [["receive", "stock"], ["receive", "credit"], ["stock", "decision"],
           ["credit", "decision"], ["decision", "close"]]}
```
Check stock and Check credit are unordered, so they can happen in any order."""

AVOID = """Common errors to avoid:
- Using a label that is not in the list of activities, or changing its spelling, case or accents.
- A cycle in "order" (for example a before b and b before a). Use a loop node for repetition.
- An xor with only one child.
- An id in "order" that is not defined in "nodes" of the same partial order.
- Modelling every variant as a separate branch of one big choice instead of the general process.
- Leaving out an activity: every activity of the log must appear in the model.
- Answering anything else than one JSON object: no explanation before or after it."""


def build_prompt(log):
    activities = sorted(log["concept:name"].unique())
    return "\n\n".join([
        ROLE,
        FORMAT,
        "The event log of the emergency department has exactly these activities:\n"
        + "\n".join(f"- {a}" for a in activities),
        pm4py.llm.abstract_variants(log),
        pm4py.llm.abstract_dfg(log),
        "(frequency = number of occurrences; performance = mean duration in seconds)",
        EXAMPLE,
        AVOID,
        "Now answer with the JSON object of the emergency department process, in a ```json block.",
    ])


def fix_prompt(errors):
    lines = "\n".join(f"- [{e['category']}] {e['message']}" for e in errors)
    return ("Your model has the following errors:\n" + lines
            + "\n\nFix them and answer with the corrected JSON object only, in a ```json block.")


def prompt_sha256(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def save_prompt(prompt):
    OUT_DIR.mkdir(exist_ok=True)
    with open(PROMPT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(prompt)
