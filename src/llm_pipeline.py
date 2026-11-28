"""Ask an LLM for a JSON-POWL model, fix it in a loop, save the run, and score it."""
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone

import openai
import pm4py
from dotenv import load_dotenv
from openai import OpenAI

from src import llm_config as cfg
from src.cleaning import OUT_DIR, PROJECT_ROOT
from src.powl_json import extract_json, labels_used, to_powl, validate
from src.prompt import build_prompt, fix_prompt, prompt_sha256
from src.reference_model import evaluate_model, model_size

RESPONSES_DIR = OUT_DIR / "llm_responses"
BASELINES_DIR = PROJECT_ROOT / "data" / "baselines"
ERROR_CATEGORIES = ["parse", "schema", "unknown_activity", "order"]
RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
             openai.InternalServerError)

load_dotenv(PROJECT_ROOT / ".env")


class ApiFailed(Exception):
    pass


def model_slug(model_name):
    return re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")


def _mock_reply(messages):
    # 1st call: broken JSON, then the hand-written reference model
    if sum(m["role"] == "assistant" for m in messages) == 0:
        return '```json\n{"type": "partial_order", "nodes": {\n```'
    return "```json\n" + (BASELINES_DIR / "reference_powl.json").read_text(encoding="utf-8") + "```"


def call_llm(model_name, messages):
    """One chat call, retried on API problems. Returns a dict with the reply and its metadata."""
    model = cfg.MODELS[model_name]
    provider = cfg.PROVIDERS[model["provider"]]
    if model["provider"] == "mock":
        return {"text": _mock_reply(messages), "finish_reason": "stop", "latency_s": 0.0,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "api_retries": []}

    client = OpenAI(base_url=provider["base_url"], api_key=os.getenv(provider["api_key_env"]),
                    timeout=cfg.API_TIMEOUT_S, max_retries=0)
    retries = []
    for attempt in range(cfg.API_MAX_RETRIES + 1):
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model["model_id"], messages=messages,
                temperature=cfg.TEMPERATURE, max_tokens=cfg.MAX_TOKENS)
        except RETRYABLE as exc:
            wait = cfg.API_RETRY_WAIT_S
            headers = getattr(getattr(exc, "response", None), "headers", None) or {}
            if headers.get("retry-after", "").replace(".", "", 1).isdigit():
                wait = float(headers["retry-after"]) + 1
            retries.append({"error": type(exc).__name__, "message": str(exc)[:300], "wait_s": wait})
            if attempt == cfg.API_MAX_RETRIES:
                raise ApiFailed(retries)
            print(f"    API {type(exc).__name__}, retrying in {wait:.0f} s")
            time.sleep(wait)
            continue
        except openai.APIStatusError as exc:
            # not worth retrying, e.g. 413 when a request exceeds the free tier's tokens per minute
            retries.append({"error": f"{type(exc).__name__} {exc.status_code}", "message": str(exc)[:300]})
            raise ApiFailed(retries)
        choice = response.choices[0]
        usage = response.usage
        return {"text": choice.message.content or "", "finish_reason": choice.finish_reason,
                "latency_s": round(time.perf_counter() - start, 2),
                "usage": {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                          "completion_tokens": getattr(usage, "completion_tokens", None),
                          "total_tokens": getattr(usage, "total_tokens", None)},
                "api_retries": retries}


def check_reply(text, activities):
    try:
        model = extract_json(text)
    except ValueError as exc:
        return None, [{"category": "parse", "message": str(exc)}]
    return model, validate(model, activities)


def generate_model(model_name, log, prompt=None):
    """The generate / validate / fix loop. Returns the run record."""
    prompt = prompt or build_prompt(log)
    activities = sorted(log["concept:name"].unique())
    model = cfg.MODELS[model_name]
    record = {"model_name": model_name, "provider": model["provider"], "model_id": model["model_id"],
              "family": model["family"], "size": model["size"],
              "temperature": cfg.TEMPERATURE, "max_tokens": cfg.MAX_TOKENS,
              "reasoning_effort": "provider default",
              "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "prompt_sha256": prompt_sha256(prompt), "activities": activities,
              "messages": [{"role": "user", "content": prompt}], "attempts": [],
              "final_model": None, "status": None}

    for i in range(cfg.MAX_FIX_ITERATIONS + 1):
        try:
            reply = call_llm(model_name, record["messages"])
        except ApiFailed as exc:
            record["status"] = "api_failed"
            record["api_failure"] = exc.args[0]
            return record
        parsed, errors = check_reply(reply["text"], activities)
        record["messages"].append({"role": "assistant", "content": reply["text"]})
        record["attempts"].append({"reply": reply["text"], "json": parsed, "errors": errors,
                                   "latency_s": reply["latency_s"], "usage": reply["usage"],
                                   "finish_reason": reply["finish_reason"],
                                   "api_retries": reply["api_retries"]})
        if not errors:
            record["final_model"] = parsed
            record["status"] = "success"
            return record
        if i < cfg.MAX_FIX_ITERATIONS:
            record["messages"].append({"role": "user", "content": fix_prompt(errors)})
    record["status"] = "failed"
    return record


def score_json_model(model_json, log):
    """validate -> POWL -> Petri net -> metrics. Same path for LLM answers and baselines."""
    activities = sorted(log["concept:name"].unique())
    errors = validate(model_json, activities)
    if errors:
        raise ValueError(f"invalid model: {errors}")
    net, im, fm = pm4py.convert_to_petri_net(to_powl(model_json))
    metrics = evaluate_model(log, net, im, fm)
    labels = labels_used(model_json)
    missing = sorted(set(activities) - set(labels))
    duplicates = sorted(label for label, n in Counter(labels).items() if n > 1)
    return {"fitness": metrics["fitness"], "pct_fitting_traces": metrics["pct_fitting_traces"],
            "precision": metrics["precision"], "f1": metrics["f1"],
            "tbr_fitness": metrics["tbr_fitness"], "tbr_precision": metrics["tbr_precision"],
            "n_missing_activities": len(missing), "missing_activities": ", ".join(missing),
            "n_duplicate_labels": len(duplicates), "duplicate_labels": ", ".join(duplicates),
            "alignment_time_s": metrics["time_s"]["fitness"] + metrics["time_s"]["precision"],
            **model_size(net)}


def evaluate_record(record, log):
    """One flat row per run, computed from the saved record only."""
    attempts = record["attempts"]
    counts = Counter(e["category"] for a in attempts for e in a["errors"])
    tokens = [a["usage"].get("total_tokens") for a in attempts]
    # a provider rejection after at least one (invalid) answer is a failure, not an outage
    blocked = record["status"] == "api_failed" and bool(attempts)
    row = {"model": record["model_name"], "model_id": record["model_id"], "family": record["family"],
           "size": record["size"], "run": record.get("run"),
           "status": "failed" if blocked else record["status"], "blocked_by_provider": blocked,
           "n_calls": len(attempts), "n_fix_iterations": max(len(attempts) - 1, 0),
           "first_reply_valid": bool(attempts) and not attempts[0]["errors"],
           "total_errors": sum(counts.values()),
           **{f"errors_{c}": counts.get(c, 0) for c in ERROR_CATEGORIES},
           "finish_reasons": ",".join(str(a["finish_reason"]) for a in attempts),
           "api_retries": sum(len(a["api_retries"]) for a in attempts),
           "latency_s": round(sum(a["latency_s"] for a in attempts), 2),
           "total_tokens": sum(t for t in tokens if t is not None) if any(t is not None for t in tokens) else None}
    if record["status"] == "success":
        try:
            row.update(score_json_model(record["final_model"], log))
        except Exception as exc:  # report it instead of stopping a long benchmark
            row["eval_error"] = f"{type(exc).__name__}: {exc}"
    return row


def save_record(record, run):
    record["run"] = run
    folder = RESPONSES_DIR / model_slug(record["model_name"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"run_{run:02d}.json"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return path


def load_records(model_name=None):
    folders = [RESPONSES_DIR / model_slug(model_name)] if model_name else sorted(RESPONSES_DIR.glob("*"))
    records = []
    for folder in folders:
        for path in sorted(folder.glob("run_*.json")):
            with open(path, encoding="utf-8") as f:
                records.append(json.load(f))
    return records
