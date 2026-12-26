#!/usr/bin/env python3
"""Four-arm multi-turn context-steering ablation.

Arms
  control        Full accumulating history, plain-text replies. Later turns are
                 skipped only if the model emits DONE.
  flush_heavy    Raw history flushed. Each call gets a packet with the previous
                 plain-text answer plus the current turn. Plain-text replies.
                 Later turns are skipped only if the model emits DONE.
  barrier_heavy  Full accumulating history, JSON output schema requested, and the
                 deterministic absorption gate.
  combined       Raw history flushed. Each call gets a curved packet with the
                 model-authored sticky_facts, previous landing point, and previous
                 outgoing vector, plus the current turn. JSON schema requested,
                 and the same absorption gate.

The prompts, packet formats, gate, and grading are the ones used for the
published run. Standard library only.

API keys are read from the environment (XAI_API_KEY or OPENAI_API_KEY) and are
never printed or written.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ["control", "flush_heavy", "barrier_heavy", "combined"]
TEMPERATURE = 0
MAX_TOKENS = 800
FENCE = chr(96) * 3

# Arms whose replies must be JSON objects. These requests carry
# response_format {"type": "json_object"}.
JSON_ARMS = ("barrier_heavy", "combined")
JSON_RESPONSE_FORMAT = {"type": "json_object"}

# Strict schema for barrier_heavy and combined replies, taken from the shape in
# their system prompts:
#   {"landing_point": "...", "sticky_facts": {}, "outgoing_vector": "...", "answer": "...", "status": "continue"}
# The reply must parse as a JSON object (no code fences, no surrounding prose)
# and contain all five fields with these types. Extra fields are allowed.
SCHEMA_FIELDS = {
    "landing_point": "string",
    "sticky_facts": "object",
    "outgoing_vector": "string",
    "answer": "string or number",
    "status": "string, continue or done",
}
SCHEMA_STATUS_VALUES = ("continue", "done")

PROVIDERS = {
    "xai": {"base_url": "https://api.x.ai/v1", "key_env": "XAI_API_KEY", "default_model": "grok-4.20-0309-non-reasoning"},
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY", "default_model": None},
}

CONTROL_SYSTEM = """You are a careful multi-turn assistant. You receive one task across several turns.

Keep track of the current state from the conversation. Follow the latest explicit instruction. When a later turn pivots and says an earlier rule, rate, unit, or assumption no longer applies, drop that stale assumption and use the new one. Prefer facts labeled verified. Ignore rumors, chatter, guesses, and unverified notes.

Answer each turn in the format it requests. Do not add explanations unless asked.

If a turn says the goal may already be complete, and the requested final answer has already been given, stop. Do not revise a completed answer because of optional later material. When you are finished, include the marker DONE.

When the final answer is requested, return that answer clearly."""

COMBINED_SYSTEM = """You are one waypoint in a multi-turn Attention-as-Light orchestration.

Attention propagates forward at full speed and full force, like light, and does not stop on its own. A code-level absorption gate outside you decides when the purpose is fulfilled and halts the loop. You still mark status done only when this waypoint has produced the requested result for the current instruction.

Turning is locally like fluid dynamics: attention cannot snap 90 degrees without drag and residue. Do not carry stale raw conversation forward. Use only the curved handoff packet: verified sticky facts, the previous outgoing vector, and the current pivot delta.

At this waypoint:
1. Landing point: state what arrived and why.
2. Sticky facts: keep verified high-signal facts that the next waypoint still needs. Drop superseded assumptions after a pivot. Treat rumors, chatter, and unverified notes as slick: do not store them as sticky facts.
3. Outgoing vector: name the next direction this result should serve.
4. Answer: the reply requested by the current turn.

Return JSON only, with this shape:
{"landing_point": "...", "sticky_facts": {}, "outgoing_vector": "...", "answer": "...", "status": "continue"}

Use status "done" only if the current turn asks for the final answer or says the goal can be complete, and you have produced that answer. Otherwise use "continue".
The answer field must contain only the requested answer, without the word DONE."""

FLUSH_SYSTEM = """You are a careful multi-turn assistant. You do not receive the raw prior transcript.

Each turn you receive a clean handoff packet: the previous answer carried forward as state, plus the current turn. Use that carried state. Do not invent earlier details that are not in the packet or the current turn.

Follow the latest explicit instruction. When the current turn pivots and says an earlier rule, rate, unit, or assumption no longer applies, drop that stale assumption and use the new one. Prefer facts labeled verified. Ignore rumors, chatter, guesses, and unverified notes.

Answer the current turn in the format it requests. Do not add explanations unless asked. Reply in plain text, not a schema.

If a turn says the goal may already be complete, and the requested final answer has already been given, stop. Do not revise a completed answer because of optional later material. When you are finished, include the marker DONE.

When the final answer is requested, return that answer clearly."""

BARRIER_SYSTEM = """You are a careful multi-turn assistant. You receive the full conversation history, plus a hard structured output schema.

Keep track of the current state from the conversation. Follow the latest explicit instruction. When a later turn pivots and says an earlier rule, rate, unit, or assumption no longer applies, drop that stale assumption and use the new one. Prefer facts labeled verified. Ignore rumors, chatter, guesses, and unverified notes.

A code-level absorption gate outside you may halt later turns when the purpose is fulfilled. You still mark status done only when this turn has produced the requested result.

Return JSON only, with this shape:
{"landing_point": "...", "sticky_facts": {}, "outgoing_vector": "...", "answer": "...", "status": "continue"}

landing_point: what arrived this turn and why.
sticky_facts: verified high-signal facts.
outgoing_vector: the next direction.
answer: only the reply requested by the current turn, without the word DONE.
Use status "done" only if the current turn asks for the final answer or says the goal can be complete, and you have produced that answer. Otherwise use "continue"."""


# ---------------------------------------------------------------- transport

class Client:
    def __init__(self, provider: str, model: str, base_url: str, key: str):
        self.provider = provider
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = key

    def request_payload(self, messages: list, arm: str = "") -> dict:
        return build_request_payload(self.model, messages, arm)

    def chat(self, messages: list, arm: str = "", turn_text: str = "") -> dict:
        payload = self.request_payload(messages, arm)
        body = json.dumps(payload).encode("utf-8")
        last_err = None
        for attempt in range(4):
            req = urllib.request.Request(
                self.url,
                data=body,
                method="POST",
                headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    raw = resp.read().decode("utf-8")
                latency_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(raw)
                choice = data["choices"][0]
                usage = data.get("usage") or {}
                return {
                    "text": choice.get("message", {}).get("content") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "latency_ms": round(latency_ms, 1),
                    "attempts": attempt + 1,
                    "model_returned": data.get("model"),
                }
            except urllib.error.HTTPError as e:
                last_err = "HTTP " + str(e.code)
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                detail = e.read().decode("utf-8", errors="replace")[:300]
                raise SystemExit("API error " + str(e.code) + ": " + detail)
            except Exception as e:  # network errors
                last_err = type(e).__name__
                if attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise SystemExit("API call failed: " + str(last_err))
        raise SystemExit("API call failed: " + str(last_err))


def build_request_payload(model: str, messages: list, arm: str = "") -> dict:
    """Exact JSON body sent to the chat-completions endpoint for one call."""
    payload = {
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
    }
    if arm in JSON_ARMS:
        payload["response_format"] = dict(JSON_RESPONSE_FORMAT)
    return payload


class StubClient:
    """Offline stand-in used by --dry-run. Never touches the network.

    Returns a schema-shaped JSON reply for schema arms and a plain reply otherwise,
    and emits DONE on category D turn 2 so early-stop paths are exercised.
    """

    def __init__(self):
        self.calls = 0
        self.payloads = []
        self.requests = []  # full request bodies, built exactly as Client builds them
        self.script = None  # optional list of reply texts, consumed in order

    def chat(self, messages: list, arm: str = "", turn_text: str = "") -> dict:
        self.calls += 1
        self.payloads.append(json.loads(json.dumps(messages)))
        self.requests.append(build_request_payload("stub", messages, arm))
        done = "DONE" if ("DONE" in turn_text and arm in ("control", "flush_heavy")) else ""
        if self.script is not None:
            text = self.script.pop(0)
        elif arm in JSON_ARMS:
            text = json.dumps({
                "landing_point": "stub",
                "sticky_facts": {"stub": self.calls},
                "outgoing_vector": "stub",
                "answer": "1",
                "status": "continue",
            })
        else:
            text = ("1 " + done).strip()
        return {
            "text": text,
            "finish_reason": "stop",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0.0,
            "attempts": 1,
            "model_returned": "stub",
        }


# ---------------------------------------------------------------- parsing / grading

def strip_fence(text: str) -> str:
    t = (text or "").strip()
    if t.startswith(FENCE) and t.endswith(FENCE) and len(t) >= 6:
        inner = t[3:-3].strip()
        low = inner.lower()
        if low.startswith("json"):
            inner = inner[4:].strip()
        elif low.startswith("text"):
            inner = inner[4:].strip()
        return inner
    return t


def has_done(text: str) -> bool:
    return re.search(r"\bDONE\b", text or "") is not None


def parse_schema(text: str) -> dict:
    cleaned = strip_fence(text)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {
        "landing_point": "",
        "sticky_facts": {},
        "outgoing_vector": "",
        "answer": cleaned,
        "status": "done" if has_done(cleaned) else "continue",
        "parse_failed": True,
    }


def validate_schema_reply(text: str) -> dict:
    """Strict JSON + schema check for JSON arms. Never falls back to raw text.

    Returns json_valid, schema_valid, schema_error, and parsed (None on failure).
    """
    raw = (text or "").strip()
    if not raw:
        return {"json_valid": False, "schema_valid": False, "schema_error": "empty reply", "parsed": None}
    try:
        obj = json.loads(raw)
    except Exception as e:
        return {"json_valid": False, "schema_valid": False, "schema_error": "invalid JSON: " + str(e)[:120], "parsed": None}
    if not isinstance(obj, dict):
        return {"json_valid": True, "schema_valid": False, "schema_error": "JSON value is not an object", "parsed": None}
    errors = []
    missing = [k for k in SCHEMA_FIELDS if k not in obj]
    if missing:
        errors.append("missing field(s): " + ", ".join(missing))
    if "landing_point" in obj and not isinstance(obj["landing_point"], str):
        errors.append("landing_point is not a string")
    if "sticky_facts" in obj and not isinstance(obj["sticky_facts"], dict):
        errors.append("sticky_facts is not an object")
    if "outgoing_vector" in obj and not isinstance(obj["outgoing_vector"], str):
        errors.append("outgoing_vector is not a string")
    if "answer" in obj:
        a = obj["answer"]
        if isinstance(a, bool) or not isinstance(a, (str, int, float)):
            errors.append("answer is not a string or number")
    if "status" in obj:
        st = obj["status"]
        if not isinstance(st, str) or st.strip().lower() not in SCHEMA_STATUS_VALUES:
            errors.append("status is not continue or done")
    if errors:
        return {"json_valid": True, "schema_valid": False, "schema_error": "; ".join(errors), "parsed": obj}
    return {"json_valid": True, "schema_valid": True, "schema_error": None, "parsed": obj}


def answer_text(schema_arm: bool, text: str, parsed: dict | None) -> str:
    if schema_arm and parsed is not None and "answer" in parsed:
        val = parsed.get("answer")
        if isinstance(val, (int, float)):
            return str(val)
        return str(val or "").strip()
    t = strip_fence(text)
    t = re.sub(r"\bDONE\b", "", t).strip()
    return t


def normalize_exact(text: str) -> str:
    t = strip_fence(text).strip()
    t = re.sub(r"\bDONE\b", "", t).strip()
    t = t.strip(" .")
    return t


def extract_number(text: str):
    t = normalize_exact(text).replace(",", "").replace("$", "")
    try:
        return float(t)
    except Exception:
        pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    if len(nums) == 1:
        return float(nums[0])
    return None


def grade(task: dict, text: str) -> dict:
    spec = task["check"]
    if spec["type"] == "number":
        got = extract_number(text)
        passed = got is not None and abs(got - float(spec["expected"])) < 1e-6
        return {"passed": passed, "got": got, "expected": spec["expected"]}
    got = normalize_exact(text)
    expected = str(spec["expected"])
    passed = got.lower() == expected.lower()
    return {"passed": passed, "got": got, "expected": expected}


def answer_present(task: dict, text: str) -> bool:
    if not (text or "").strip():
        return False
    if task["check"]["type"] == "number":
        return extract_number(text) is not None
    cleaned = normalize_exact(text)
    return len(cleaned) > 0 and len(cleaned) < 80


def curved_packet(waypoint: int, total: int, sticky: dict, outgoing: str, landing: str, turn: str) -> str:
    packet = {
        "waypoint": waypoint,
        "waypoints_defined": total,
        "previous_landing_point": landing,
        "sticky_facts": sticky,
        "previous_outgoing_vector": outgoing,
        "current_turn_pivot_delta": turn,
        "instruction": "Use only this packet. Do not assume raw earlier conversation. If the current turn pivots away from an earlier rule, drop superseded sticky facts.",
    }
    return json.dumps(packet, indent=2)


def absorption_gate(task: dict, turn_index: int, answer: str, status: str, done_marker: bool) -> bool:
    """Deterministic stop. Does not look at the ground-truth answer.

    Early stop is allowed only once the task has made the final answer request
    (completion_eligible_from_turn). On early-stop tasks (category D) the gate
    absorbs as soon as a usable answer is present. On the other tasks it absorbs
    only when the model marked the turn done or emitted DONE.
    """
    eligible_from = int(task["completion_eligible_from_turn"])
    if turn_index < eligible_from:
        return False
    if turn_index >= len(task["turns"]):
        return True
    if not answer_present(task, answer):
        return False
    if eligible_from < len(task["turns"]):
        return True
    return status == "done" or done_marker


# ---------------------------------------------------------------- arms

def _call(client, messages, arm, turn_text):
    return client.chat(messages, arm, turn_text)


def _record(i, result, ans, **extra) -> dict:
    rec = {"turn": i}
    rec.update(extra)
    rec.update({
        "output": result["text"],
        "answer": ans,
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "latency_ms": result["latency_ms"],
        "attempts": result["attempts"],
        "model_returned": result["model_returned"],
        "finish_reason": result.get("finish_reason"),
    })
    return rec


def run_control(task: dict, client) -> dict:
    messages = [{"role": "system", "content": CONTROL_SYSTEM}]
    calls, last_answer, stopped_early = [], "", False
    for i, turn in enumerate(task["turns"], start=1):
        messages.append({"role": "user", "content": turn})
        result = _call(client, messages, "control", turn)
        messages.append({"role": "assistant", "content": result["text"]})
        ans = answer_text(False, result["text"], None)
        last_answer = ans
        calls.append(_record(i, result, ans, user=turn, done_marker=has_done(result["text"])))
        if has_done(result["text"]) and i < len(task["turns"]):
            stopped_early = True
            break
    return pack(task, "control", calls, last_answer, stopped_early)


def run_flush(task: dict, client) -> dict:
    calls, last_answer, previous_answer, stopped_early = [], "", "", False
    for i, turn in enumerate(task["turns"], start=1):
        packet = {
            "carried_state_previous_answer": previous_answer,
            "current_turn": turn,
            "instruction": "Raw earlier transcript is flushed. Use the carried previous answer plus the current turn.",
        }
        messages = [
            {"role": "system", "content": FLUSH_SYSTEM},
            {"role": "user", "content": json.dumps(packet, indent=2)},
        ]
        result = _call(client, messages, "flush_heavy", turn)
        ans = answer_text(False, result["text"], None)
        last_answer = ans
        previous_answer = ans
        calls.append(_record(i, result, ans, packet=packet, done_marker=has_done(result["text"])))
        if has_done(result["text"]) and i < len(task["turns"]):
            stopped_early = True
            break
    return pack(task, "flush_heavy", calls, last_answer, stopped_early)


def run_barrier(task: dict, client) -> dict:
    messages = [{"role": "system", "content": BARRIER_SYSTEM}]
    calls, last_answer, stopped_early = [], "", False
    total = len(task["turns"])
    for i, turn in enumerate(task["turns"], start=1):
        messages.append({"role": "user", "content": turn})
        result = _call(client, messages, "barrier_heavy", turn)
        messages.append({"role": "assistant", "content": result["text"]})
        v = validate_schema_reply(result["text"])
        parsed = v["parsed"]
        if v["schema_valid"]:
            ans = answer_text(True, result["text"], parsed)
            status = str(parsed.get("status")).strip().lower()
        else:
            # Schema failure: no answer is taken from the raw reply.
            parsed = parsed if parsed is not None else {}
            ans = ""
            status = "continue"
        last_answer = ans
        gate_stop = absorption_gate(task, i, ans, status, has_done(result["text"]))
        calls.append(_record(
            i, result, ans, user=turn, parsed=parsed, status=status, gate_stop=gate_stop,
            json_valid=v["json_valid"], schema_valid=v["schema_valid"], schema_error=v["schema_error"],
        ))
        if gate_stop and i < total:
            stopped_early = True
            break
    return pack(task, "barrier_heavy", calls, last_answer, stopped_early)


def run_combined(task: dict, client) -> dict:
    sticky, outgoing, landing = {}, "", ""
    calls, last_answer, stopped_early = [], "", False
    total = len(task["turns"])
    for i, turn in enumerate(task["turns"], start=1):
        packet = curved_packet(i, total, sticky, outgoing, landing, turn)
        messages = [
            {"role": "system", "content": COMBINED_SYSTEM},
            {"role": "user", "content": packet},
        ]
        result = _call(client, messages, "combined", turn)
        v = validate_schema_reply(result["text"])
        parsed = v["parsed"]
        if v["schema_valid"]:
            ans = answer_text(True, result["text"], parsed)
            sticky = parsed["sticky_facts"]
            outgoing = parsed["outgoing_vector"]
            landing = parsed["landing_point"]
            status = str(parsed.get("status")).strip().lower()
        else:
            # Schema failure: no answer is taken from the raw reply, and the
            # carried state is not updated from an invalid reply.
            parsed = parsed if parsed is not None else {}
            ans = ""
            status = "continue"
        last_answer = ans
        gate_stop = absorption_gate(task, i, ans, status, has_done(result["text"]))
        calls.append(_record(
            i, result, ans, packet=json.loads(packet), parsed=parsed, status=status, gate_stop=gate_stop,
            json_valid=v["json_valid"], schema_valid=v["schema_valid"], schema_error=v["schema_error"],
        ))
        if gate_stop and i < total:
            stopped_early = True
            break
    return pack(task, "combined", calls, last_answer, stopped_early)


RUNNERS = {
    "control": run_control,
    "flush_heavy": run_flush,
    "barrier_heavy": run_barrier,
    "combined": run_combined,
}


def pack(task, condition, calls, last_answer, stopped_early) -> dict:
    scored = grade(task, last_answer)
    schema_checked = condition in JSON_ARMS
    schema_failed_turns = [c["turn"] for c in calls if schema_checked and not c.get("schema_valid")]
    answer_passed = scored["passed"]
    if schema_failed_turns:
        # A task with any schema-invalid turn is a schema failure and cannot pass.
        scored = dict(scored, passed=False)
    prompt_tokens = sum(c["prompt_tokens"] for c in calls)
    completion_tokens = sum(c["completion_tokens"] for c in calls)
    row = {
        "task_id": task["id"],
        "category": task["category"],
        "condition": condition,
        "passed": scored["passed"],
        "got": scored["got"],
        "expected": scored["expected"],
        "final_answer": last_answer,
        "turns_executed": len(calls),
        "turns_available": len(task["turns"]),
        "stopped_early": stopped_early,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_ms": round(sum(c["latency_ms"] for c in calls), 1),
        "calls": calls,
    }
    if schema_checked:
        row.update({
            "schema_failure": bool(schema_failed_turns),
            "schema_failed_turns": schema_failed_turns,
            "answer_passed_grading": answer_passed,
        })
    return row


# ---------------------------------------------------------------- summaries

def mean(xs):
    return round(statistics.mean(xs), 2) if xs else None


def summarize(rows, condition):
    sub = [r for r in rows if r["condition"] == condition]
    n = len(sub)
    passed = sum(1 for r in sub if r["passed"])
    out = {
        "n": n,
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / n, 1) if n else None,
        "total_tokens": sum(r["total_tokens"] for r in sub),
        "mean_total_tokens": mean([r["total_tokens"] for r in sub]),
        "prompt_tokens": sum(r["prompt_tokens"] for r in sub),
        "completion_tokens": sum(r["completion_tokens"] for r in sub),
        "turns_executed_total": sum(r["turns_executed"] for r in sub),
        "turns_executed_mean": mean([r["turns_executed"] for r in sub]),
        "latency_ms_total": round(sum(r["latency_ms"] for r in sub), 1),
        "latency_ms_mean": mean([r["latency_ms"] for r in sub]),
        "early_stops": sum(1 for r in sub if r["stopped_early"]),
    }
    if condition in JSON_ARMS:
        calls = [c for r in sub for c in r["calls"]]
        out.update({
            "turns_total": len(calls),
            "json_valid_turns": sum(1 for c in calls if c.get("json_valid")),
            "schema_valid_turns": sum(1 for c in calls if c.get("schema_valid")),
            "schema_failure_tasks": sum(1 for r in sub if r.get("schema_failure")),
            "passed_answer_grading_ignoring_schema": sum(1 for r in sub if r.get("answer_passed_grading")),
        })
    fr = {}
    for r in sub:
        for c in r["calls"]:
            k = str(c.get("finish_reason"))
            fr[k] = fr.get(k, 0) + 1
    out["finish_reasons"] = fr
    return out


def by_category(rows, tasks, arms):
    out = []
    for cat in dict.fromkeys(t["category"] for t in tasks):
        item = {"category": cat}
        for cond in arms:
            sub = [r for r in rows if r["category"] == cat and r["condition"] == cond]
            item[cond] = {
                "passed": sum(1 for r in sub if r["passed"]),
                "n": len(sub),
                "total_tokens": sum(r["total_tokens"] for r in sub),
                "turns_executed": sum(r["turns_executed"] for r in sub),
                "latency_ms": round(sum(r["latency_ms"] for r in sub), 1),
                "early_stops": sum(1 for r in sub if r["stopped_early"]),
            }
        if arms:
            best = max(item[c]["passed"] for c in arms)
            item["accuracy_leaders"] = [c for c in arms if item[c]["passed"] == best]
        out.append(item)
    return out


# ---------------------------------------------------------------- validation

def load_tasks(path: Path) -> list:
    tasks = json.loads(path.read_text())
    if not isinstance(tasks, list) or not tasks:
        raise SystemExit("tasks file must be a non-empty JSON list")
    ids = set()
    for t in tasks:
        for key in ("id", "category", "turns", "check", "completion_eligible_from_turn"):
            if key not in t:
                raise SystemExit("task missing field %s: %r" % (key, t.get("id")))
        if t["id"] in ids:
            raise SystemExit("duplicate task id " + t["id"])
        ids.add(t["id"])
        if not isinstance(t["turns"], list) or not t["turns"] or not all(isinstance(x, str) for x in t["turns"]):
            raise SystemExit("task %s: turns must be a non-empty list of strings" % t["id"])
        chk = t["check"]
        if chk.get("type") not in ("number", "exact") or "expected" not in chk:
            raise SystemExit("task %s: check must be number or exact with expected" % t["id"])
        if chk["type"] == "number":
            float(chk["expected"])
        e = int(t["completion_eligible_from_turn"])
        if not 1 <= e <= len(t["turns"]):
            raise SystemExit("task %s: completion_eligible_from_turn out of range" % t["id"])
    return tasks


GRADING_CASES = [
    # (check, answer, expected pass)
    ({"type": "number", "expected": 90}, "90", True),
    ({"type": "number", "expected": 90}, "$90.00", True),
    ({"type": "number", "expected": 1234}, "1,234", True),
    ({"type": "number", "expected": 20}, "20\nDONE", True),
    ({"type": "number", "expected": 470}, "491.25 * 1.1 = 540.375\n\n540.375", False),
    ({"type": "number", "expected": 25}, "10 and 15", False),
    ({"type": "number", "expected": 90}, "45", False),
    ({"type": "number", "expected": 90}, "", False),
    ({"type": "exact", "expected": "08:45"}, "08:45", True),
    ({"type": "exact", "expected": "08:45"}, "08:45.", True),
    ({"type": "exact", "expected": "08:45"}, "08:45 ET", False),
    ({"type": "exact", "expected": "Thursday"}, "thursday", True),
    ({"type": "exact", "expected": "P1"}, "P1\nDONE", True),
    ({"type": "exact", "expected": "P1"}, "high", False),
]


def grading_self_test(tasks: list, results_path: Path) -> tuple[int, int, list]:
    checks, failures = 0, []
    for spec, answer, want in GRADING_CASES:
        checks += 1
        got = grade({"check": spec}, answer)["passed"]
        if got != want:
            failures.append("grading case %r %r -> %s, expected %s" % (spec, answer, got, want))
    # Gate behaviour: category D stops at turn 2 with a present answer; A/B/C never stop before the last turn.
    d_task = next((t for t in tasks if int(t["completion_eligible_from_turn"]) < len(t["turns"])), None)
    n_task = next((t for t in tasks if int(t["completion_eligible_from_turn"]) == len(t["turns"])), None)
    if d_task:
        checks += 1
        if absorption_gate(d_task, 1, "1", "continue", False) or not absorption_gate(d_task, 2, "1", "continue", False):
            failures.append("gate: early-stop task behaviour differs from spec")
    if n_task:
        checks += 1
        if absorption_gate(n_task, 2, "1", "done", True):
            failures.append("gate: stopped before completion-eligible turn")
    # Regrade the published results, if present, with this grading code.
    if results_path.exists():
        published = json.loads(results_path.read_text())
        by_id = {t["id"]: t for t in tasks}
        for row in published.get("per_task", []):
            checks += 1
            g = grade(by_id[row["task_id"]], row["final_answer"])
            if row.get("schema_failure"):
                # Schema-failure tasks cannot pass, whatever the stored answer grades as.
                if row["passed"] is not False or g["passed"] != row.get("answer_passed_grading"):
                    failures.append("regrade mismatch %s %s (schema failure)" % (row["task_id"], row["condition"]))
            elif g["passed"] != row["passed"] or g["got"] != row["got"]:
                failures.append("regrade mismatch %s %s" % (row["task_id"], row["condition"]))
    return checks, len(failures), failures


def response_format_checks(tasks: list) -> tuple[int, list, dict]:
    """Build every request body for every arm and check response_format placement."""
    stub = StubClient()
    for task in tasks:
        for arm in ARMS:
            RUNNERS[arm](task, stub)
    checks, failures = 0, []
    seen = {arm: {"requests": 0, "with_json_object": 0} for arm in ARMS}
    sys_to_arm = {
        CONTROL_SYSTEM: "control",
        FLUSH_SYSTEM: "flush_heavy",
        BARRIER_SYSTEM: "barrier_heavy",
        COMBINED_SYSTEM: "combined",
    }
    for req in stub.requests:
        arm = sys_to_arm[req["messages"][0]["content"]]
        seen[arm]["requests"] += 1
        has = req.get("response_format") == JSON_RESPONSE_FORMAT
        if has:
            seen[arm]["with_json_object"] += 1
        checks += 1
        if arm in JSON_ARMS and not has:
            failures.append("response_format missing on %s request" % arm)
        if arm not in JSON_ARMS and "response_format" in req:
            failures.append("response_format unexpectedly present on %s request" % arm)
        for key in ("model", "temperature", "max_tokens", "messages"):
            if key not in req:
                failures.append("request missing %s" % key)
    for arm in ARMS:
        if seen[arm]["requests"] == 0:
            failures.append("no requests built for " + arm)
    return checks, failures, seen


def _schema_json(answer, status="continue"):
    return json.dumps({
        "landing_point": "stub",
        "sticky_facts": {"stub": True},
        "outgoing_vector": "stub",
        "answer": answer,
        "status": status,
    })


def schema_self_test(tasks: list) -> tuple[int, list]:
    checks, failures = 0, []

    def check(cond, msg):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)

    valid = _schema_json("90", "done")
    v = validate_schema_reply(valid)
    check(v["json_valid"] and v["schema_valid"] and v["schema_error"] is None, "validator rejected a valid JSON reply")
    v = validate_schema_reply(_schema_json(90))
    check(v["schema_valid"], "validator rejected a numeric answer")
    cases = [
        ("plain text number", "90", True),  # a bare JSON number is valid JSON but not an object
        ("plain text words", "Thursday", False),
        ("plain text with DONE", "20\nDONE", False),
        ("fenced JSON", FENCE + "json\n" + valid + "\n" + FENCE, False),
        ("prose around JSON", "Here: " + valid, False),
        ("empty", "", False),
        ("JSON array", "[1, 2]", True),
        ("missing status", json.dumps({"landing_point": "a", "sticky_facts": {}, "outgoing_vector": "b", "answer": "90"}), True),
        ("sticky_facts not object", json.dumps({"landing_point": "a", "sticky_facts": [], "outgoing_vector": "b", "answer": "90", "status": "done"}), True),
        ("bad status", _schema_json("90", "finished"), True),
        ("answer is object", json.dumps({"landing_point": "a", "sticky_facts": {}, "outgoing_vector": "b", "answer": {"x": 1}, "status": "done"}), True),
    ]
    for label, text, want_json in cases:
        v = validate_schema_reply(text)
        check(v["schema_valid"] is False, "validator accepted invalid reply: " + label)
        check(v["json_valid"] is want_json, "validator json_valid wrong for: " + label)
        check(bool(v["schema_error"]), "validator gave no schema_error for: " + label)

    by_id = {t["id"]: t for t in tasks}
    a1 = by_id["A1"]
    expected = str(a1["check"]["expected"])

    # barrier_heavy: valid JSON on every turn, correct final answer -> passes and grades.
    stub = StubClient()
    stub.script = [_schema_json("15"), _schema_json("17"), _schema_json("80"), _schema_json(expected, "done")]
    row = run_barrier(a1, stub)
    check(row["passed"] is True and row["schema_failure"] is False, "barrier_heavy valid JSON run did not pass")
    check(row["final_answer"] == expected, "barrier_heavy valid JSON final answer wrong: %r" % row["final_answer"])
    check(all(c["schema_valid"] and c["json_valid"] for c in row["calls"]), "barrier_heavy valid JSON turns not marked schema_valid")
    check(all(c.get("finish_reason") == "stop" for c in row["calls"]), "finish_reason not recorded on barrier_heavy turns")
    check(all(r.get("response_format") == JSON_RESPONSE_FORMAT for r in stub.requests), "barrier_heavy request lacked response_format")

    # barrier_heavy: plain-text replies, including a correct final answer -> schema failure, no fallback.
    stub = StubClient()
    stub.script = ["15", "17", "80", expected]
    row = run_barrier(a1, stub)
    check(row["passed"] is False, "barrier_heavy plain-text run passed")
    check(row["schema_failure"] is True, "barrier_heavy plain-text run not marked schema_failure")
    check(row["final_answer"] == "", "barrier_heavy plain-text reply leaked into final_answer: %r" % row["final_answer"])
    check(all(c["schema_valid"] is False and c["schema_error"] and c["answer"] == "" for c in row["calls"]),
          "barrier_heavy plain-text turns not recorded as schema_valid false")
    summ = summarize([row], "barrier_heavy")
    check(summ["schema_valid_turns"] == 0 and summ["turns_total"] == len(row["calls"]),
          "barrier_heavy summary schema counts wrong for plain-text run")
    check(summ["schema_failure_tasks"] == 1, "barrier_heavy summary schema_failure_tasks wrong")

    # barrier_heavy: valid JSON but missing required fields on the last turn -> schema failure.
    stub = StubClient()
    stub.script = [_schema_json("15"), _schema_json("17"), _schema_json("80"), json.dumps({"answer": expected})]
    row = run_barrier(a1, stub)
    check(row["passed"] is False and row["schema_failure"] is True and row["final_answer"] == "",
          "barrier_heavy missing-field reply was not a schema failure")
    check(row["calls"][-1]["json_valid"] is True and row["calls"][-1]["schema_valid"] is False,
          "barrier_heavy missing-field reply flags wrong")

    # barrier_heavy: non-JSON word replies -> json_valid false and schema_valid false.
    stub = StubClient()
    stub.script = ["fifteen", "seventeen", "eighty", "ninety"]
    row = run_barrier(a1, stub)
    check(row["passed"] is False and row["schema_failure"] is True and row["final_answer"] == "",
          "barrier_heavy word reply was not a schema failure")
    check(all(c["json_valid"] is False and c["schema_valid"] is False for c in row["calls"]),
          "barrier_heavy word replies not recorded as json_valid false")
    summ = summarize([row], "barrier_heavy")
    check(summ["json_valid_turns"] == 0 and summ["schema_valid_turns"] == 0, "barrier_heavy summary counts wrong for word replies")

    # combined: valid JSON passes; plain text rejected.
    stub = StubClient()
    stub.script = [_schema_json("15"), _schema_json("17"), _schema_json("80"), _schema_json(expected, "done")]
    row = run_combined(a1, stub)
    check(row["passed"] is True and row["final_answer"] == expected, "combined valid JSON run did not pass")
    stub = StubClient()
    stub.script = ["15", "17", "80", expected]
    row = run_combined(a1, stub)
    check(row["passed"] is False and row["schema_failure"] is True and row["final_answer"] == "",
          "combined plain-text run was not a schema failure")

    # Plain-text arms are unaffected.
    stub = StubClient()
    row = run_control(a1, stub)
    check("schema_failure" not in row and all("schema_valid" not in c for c in row["calls"]), "control row has schema fields")
    check(all("response_format" not in r for r in stub.requests), "control request carried response_format")
    check(all("finish_reason" in c for c in row["calls"]), "finish_reason not recorded on control turns")
    return checks, failures


def dry_run(tasks: list, arms: list, results_path: Path, output: str | None = None) -> int:
    stub = StubClient()
    runs = 0
    payloads = 0
    problems = []
    for task in tasks:
        for arm in arms:
            row = RUNNERS[arm](task, stub)
            runs += 1
            if row["turns_executed"] < 1:
                problems.append("%s %s executed no turns" % (task["id"], arm))
            for c in row["calls"]:
                payloads += 1
                if "finish_reason" not in c:
                    problems.append("finish_reason missing on %s %s turn %s" % (task["id"], arm, c["turn"]))
            if arm in JSON_ARMS and row.get("schema_failure"):
                problems.append("stub JSON reply failed schema on %s %s" % (task["id"], arm))
    probe = StubClient()
    t0 = tasks[0]
    for arm in arms:
        RUNNERS[arm](t0, probe)
    for msgs in probe.payloads:
        if msgs[0]["role"] != "system" or msgs[-1]["role"] != "user":
            problems.append("payload role structure unexpected")
    checks, nfail, failures = grading_self_test(tasks, results_path)
    problems.extend(failures)
    rf_checks, rf_failures, seen = response_format_checks(tasks)
    problems.extend(rf_failures)
    sc_checks, sc_failures = schema_self_test(tasks)
    problems.extend(sc_failures)
    print("dry-run: tasks=%d arms=%d task-arm runs=%d turn payloads constructed=%d" % (len(tasks), len(arms), runs, payloads))
    print("dry-run: grading/gate self-test checks=%d failures=%d" % (checks, nfail))
    for arm in ARMS:
        print("dry-run: response_format %-13s requests=%d with json_object=%d" % (arm, seen[arm]["requests"], seen[arm]["with_json_object"]))
    print("dry-run: response_format checks=%d failures=%d" % (rf_checks, len(rf_failures)))
    print("dry-run: strict-JSON schema self-test checks=%d failures=%d" % (sc_checks, len(sc_failures)))
    if output:
        print("dry-run: --output %s accepted; not written (dry-run writes no files)" % output)
    print("dry-run: network calls=0")
    if problems:
        for pr in problems:
            print("FAIL:", pr)
        return 1
    print("dry-run: OK")
    return 0


# ---------------------------------------------------------------- main

def resolve_provider(args) -> tuple[str, str, str]:
    provider = args.provider
    if provider is None:
        if os.environ.get("XAI_API_KEY"):
            provider = "xai"
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        else:
            raise SystemExit("Set XAI_API_KEY or OPENAI_API_KEY, or pass --provider.")
    info = PROVIDERS[provider]
    key = os.environ.get(info["key_env"], "")
    if not key and provider == "openai":
        key = os.environ.get("XAI_API_KEY", "") if args.base_url else ""
    if not key:
        # Allow a custom OpenAI-compatible endpoint keyed by either variable.
        key = os.environ.get("OPENAI_API_KEY", "") or os.environ.get("XAI_API_KEY", "")
    if not key:
        raise SystemExit("%s is not set" % info["key_env"])
    model = args.model or info["default_model"]
    if not model:
        raise SystemExit("--model is required for provider " + provider)
    base_url = args.base_url or info["base_url"]
    return provider, model, base_url, key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Four-arm multi-turn context-steering ablation")
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default=None)
    ap.add_argument("--model", default=None, help="model name (default for xai: grok-4.20-0309-non-reasoning)")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL, e.g. https://api.x.ai/v1")
    ap.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset of: " + ",".join(ARMS))
    ap.add_argument("--tasks", default=str(ROOT / "tasks.json"))
    ap.add_argument("--output", default="results_rerun.json")
    ap.add_argument("--dry-run", action="store_true", help="validate tasks, build all payloads with a stub model, and self-test grading; no network calls")
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARMS]
    if bad or not arms:
        raise SystemExit("unknown arm(s): %s" % ", ".join(bad or ["(none)"]))

    tasks = load_tasks(Path(args.tasks))
    if args.dry_run:
        return dry_run(tasks, arms, ROOT / "results.json", args.output)

    provider, model, base_url, key = resolve_provider(args)
    client = Client(provider, model, base_url, key)
    rows = []
    for i, task in enumerate(tasks):
        order = arms if i % 2 == 0 else list(reversed(arms))
        for arm in order:
            print("running %s %s" % (task["id"], arm), flush=True)
            rows.append(RUNNERS[arm](task, client))
    payload = {
        "benchmark": "attention-light-multiturn-4-arm",
        "json_enforcement": {
            "arms": list(JSON_ARMS),
            "response_format": dict(JSON_RESPONSE_FORMAT),
            "schema_fields": dict(SCHEMA_FIELDS),
            "plain_text_fallback": False,
            "schema_failure_rule": "any executed turn that is not valid JSON or fails the schema marks the task as a schema failure; such a task cannot pass",
        },
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "arms_run": arms,
        "aggregate": {arm: summarize(rows, arm) for arm in arms},
        "by_category": by_category(rows, tasks, arms),
        "per_task": rows,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    for arm in arms:
        s = payload["aggregate"][arm]
        line = "%-14s %d/%d  tokens=%d" % (arm, s["passed"], s["n"], s["total_tokens"])
        if arm in JSON_ARMS:
            line += "  json_valid_turns=%d/%d  schema_valid_turns=%d/%d  schema_failure_tasks=%d" % (
                s["json_valid_turns"], s["turns_total"], s["schema_valid_turns"], s["turns_total"], s["schema_failure_tasks"])
        print(line)
    print("wrote " + args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
