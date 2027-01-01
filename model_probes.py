"""Minimal inference requests and response checks used by Tesla scans."""

import math
import re

CHAT = "/v1/chat/completions"
KEY_SLOT_HEADER = "X-Tesla-Key-Slot"
VERIFY_HEADER = "X-Tesla-Verification"
CHAT_PROBE = "Reply with OK."
CHAT_PROBE_TOKENS = 512


def parse_key_slot(value):
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 10:
        slot = int(value)
        if slot > 0:
            return slot
    return None
EMBED = "/v1/embeddings"
COMPLETE = "/v1/completions"
DECISIONS = "/v1/decisions"
SYSTEMONE = "/v1/systemone"
INFERENCE_ROUTES = (CHAT, EMBED, COMPLETE, DECISIONS, SYSTEMONE)

EMBED_NAME = re.compile(r"(?:^|[-/])(?:embed|embedqa)(?:[\d-]|$)")


def model_probe(item):
    model = item["id"]
    declared = item.get("supported_endpoints")
    kind = str(item.get("model_type") or "").lower()
    if model == "nvidia/ai-synthetic-video-detector" or kind in {"audio", "image", "rerank", "video", "tts", "asr"}:
        return None
    if model == "nvidia/nemotron-3.5-decision-8b":
        route = SYSTEMONE
    elif isinstance(declared, list) and declared:
        route = next((path for path in INFERENCE_ROUTES if path in declared), None)
        if route is None:
            return None
    elif kind in {"embedding", "embeddings"} or EMBED_NAME.search(model) or model == "nvidia/nvclip":
        route = EMBED
    else:
        route = CHAT

    payload = {"model": model}
    if route == EMBED:
        payload["input"] = ["Tesla connectivity check."]
        if model != "nvidia/nvclip":
            payload["input_type"] = "query"
    elif route == COMPLETE:
        payload.update(prompt="def add(a, b):\n    return", max_tokens=12, stream=False)
    elif route in {DECISIONS, SYSTEMONE}:
        payload.update(state="The sample text says OK.", questions={
            "check": {"type": "noul", "instructions": "Does the sample say OK?"},
        })
    else:
        payload.update(messages=[{"role": "user", "content": CHAT_PROBE}],
                       max_tokens=CHAT_PROBE_TOKENS, stream=False)
    return route, payload


def verified_model(row):
    return (row.get("status") == "ONLINE" and row.get("http") == 200 and row.get("checks") == 2
            and type(row.get("key_slot")) is int and row["key_slot"] > 0)


def visible_text(content):
    if not isinstance(content, str):
        return ""
    return "".join(ch for ch in content if ch in "\n\t" or 32 <= ord(ch) < 127 or ord(ch) >= 160).strip()


def chat_text(data):
    if not isinstance(data, dict) or data.get("error"):
        return ""
    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            message = choice.get("message") if isinstance(choice, dict) else None
            if isinstance(message, dict):
                content = visible_text(message.get("content"))
                if content:
                    return content
    return ""


def has_inference_result(route, data):
    if not isinstance(data, dict) or data.get("error"):
        return False
    if route == CHAT:
        return bool(chat_text(data))
    if route == EMBED:
        rows = data.get("data")
        return isinstance(rows, list) and any(
            isinstance(vector := row.get("embedding"), list) and vector and all(
                type(value) is int or isinstance(value, float) and math.isfinite(value)
                for value in vector
            )
            for row in rows if isinstance(row, dict)
        )
    if route in {DECISIONS, SYSTEMONE}:
        answers = data.get("answers")
        return isinstance(answers, dict) and isinstance(answers.get("check"), dict) and bool(answers["check"])
    choices = data.get("choices")
    return isinstance(choices, list) and any(
        isinstance(choice, dict) and visible_text(choice.get("text")) for choice in choices
    )
