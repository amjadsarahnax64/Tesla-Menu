"""Minimal inference requests and response checks used by Tesla scans."""

import re

CHAT = "/v1/chat/completions"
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
        payload.update(messages=[{"role": "user", "content": "Reply with OK."}], max_tokens=32, stream=False)
    return route, payload


def has_inference_result(route, data):
    if not isinstance(data, dict) or data.get("error"):
        return False
    if route == EMBED:
        rows = data.get("data")
        return isinstance(rows, list) and any(
            isinstance(row, dict) and row.get("embedding") for row in rows
        )
    if route in {DECISIONS, SYSTEMONE}:
        answers = data.get("answers")
        return isinstance(answers, dict) and isinstance(answers.get("check"), dict)
    choices = data.get("choices")
    return isinstance(choices, list) and any(isinstance(choice, dict) and choice for choice in choices)
