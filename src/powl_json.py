"""Parse, validate and convert the JSON-POWL models returned by the LLMs.

Format:
  {"type": "activity", "label": "..."}
  {"type": "silent"}
  {"type": "xor", "children": [node, node, ...]}
  {"type": "loop", "do": node, "redo": node}
  {"type": "partial_order", "nodes": {"id": node, ...}, "order": [["id1", "id2"], ...]}
"""
import json
import re

from pm4py.objects.powl.obj import OperatorPOWL, SilentTransition, StrictPartialOrder, Transition
from pm4py.objects.process_tree.obj import Operator

NODE_TYPES = {"activity", "silent", "xor", "loop", "partial_order"}


def extract_json(text):
    """Returns the parsed JSON object, raises ValueError if there is none."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        candidate = fenced[-1]
    else:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in the answer")
        candidate = text[start:end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from None


def error(category, message):
    return {"category": category, "message": message}


def validate(model, activities):
    """List of errors (category + message). An empty list means the model can be converted."""
    errors = []
    if not isinstance(model, dict):
        return [error("schema", "the answer must be one JSON object")]
    _check_node(model, "root", set(activities), errors)
    return errors


def _check_node(node, path, activities, errors):
    if not isinstance(node, dict):
        errors.append(error("schema", f"{path}: a node must be a JSON object"))
        return
    kind = node.get("type")
    if kind not in NODE_TYPES:
        errors.append(error("schema", f"{path}: unknown type {kind!r}, use one of {sorted(NODE_TYPES)}"))
        return

    if kind == "activity":
        label = node.get("label")
        if not isinstance(label, str):
            errors.append(error("schema", f"{path}: activity without a 'label'"))
        elif label not in activities:
            errors.append(error("unknown_activity",
                                f"{path}: {label!r} is not an activity of the log. "
                                f"Allowed labels (exact spelling): {sorted(activities)}"))
    elif kind == "xor":
        children = node.get("children")
        if not isinstance(children, list) or len(children) < 2:
            errors.append(error("schema", f"{path}: xor needs a 'children' list with at least 2 nodes"))
            return
        for i, child in enumerate(children):
            _check_node(child, f"{path}.children[{i}]", activities, errors)
    elif kind == "loop":
        for part in ["do", "redo"]:
            if part not in node:
                errors.append(error("schema", f"{path}: loop without '{part}'"))
            else:
                _check_node(node[part], f"{path}.{part}", activities, errors)
    elif kind == "partial_order":
        nodes, order = node.get("nodes"), node.get("order", [])
        if not isinstance(nodes, dict) or not nodes:
            errors.append(error("schema", f"{path}: partial_order needs a non-empty 'nodes' object"))
            return
        for node_id, child in nodes.items():
            _check_node(child, f"{path}.nodes.{node_id}", activities, errors)
        _check_order(order, nodes, path, errors)


def _check_order(order, nodes, path, errors):
    if not isinstance(order, list):
        errors.append(error("schema", f"{path}: 'order' must be a list of [id1, id2] pairs"))
        return
    edges = set()
    for pair in order:
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
            errors.append(error("schema", f"{path}: order entry {pair!r} is not an [id1, id2] pair"))
            continue
        a, b = pair
        missing = [x for x in (a, b) if x not in nodes]
        if missing:
            errors.append(error("order", f"{path}: order uses ids not defined in 'nodes': {missing}"))
        elif a == b:
            errors.append(error("order", f"{path}: [{a!r}, {a!r}] orders a node before itself"))
        else:
            edges.add((a, b))
    in_cycle = sorted({a for a, b in transitive_closure(edges) if a == b})
    if in_cycle:
        errors.append(error("order", f"{path}: the order has a cycle through {in_cycle}"))


def transitive_closure(edges):
    closure = set(edges)
    while True:
        new = {(a, d) for a, b in closure for c, d in closure if b == c} - closure
        if not new:
            return closure
        closure |= new


def to_powl(node):
    """Convert a validated JSON-POWL model into a pm4py POWL object."""
    kind = node["type"]
    if kind == "activity":
        return Transition(label=node["label"])
    if kind == "silent":
        return SilentTransition()
    if kind == "xor":
        return OperatorPOWL(Operator.XOR, [to_powl(c) for c in node["children"]])
    if kind == "loop":
        return OperatorPOWL(Operator.LOOP, [to_powl(node["do"]), to_powl(node["redo"])])
    children = {node_id: to_powl(child) for node_id, child in node["nodes"].items()}
    po = StrictPartialOrder(nodes=list(children.values()))
    # pm4py expects the order to be transitively closed
    for a, b in transitive_closure({tuple(pair) for pair in node.get("order", [])}):
        po.order.add_edge(children[a], children[b])
    return po


def labels_used(node):
    """All activity labels in the model, with repetitions."""
    if not isinstance(node, dict):
        return []
    kind = node.get("type")
    if kind == "activity":
        return [node.get("label")]
    if kind == "xor":
        return [label for c in node.get("children", []) for label in labels_used(c)]
    if kind == "loop":
        return labels_used(node.get("do")) + labels_used(node.get("redo"))
    if kind == "partial_order":
        return [label for c in node.get("nodes", {}).values() for label in labels_used(c)]
    return []
