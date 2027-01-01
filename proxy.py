"""Loopback OpenAI-compatible proxy for NVIDIA-hosted inference."""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import UUID

import requests
from flask import Flask, Response, jsonify, request

from model_probes import (
    CHAT, INFERENCE_ROUTES, KEY_SLOT_HEADER, VERIFY_HEADER, parse_key_slot, verified_model,
)
from tesla_config import DEFAULT_MODEL, ENV_FILE, ROOT, STATE_DIR, config, key_entries

NVIDIA = "https://integrate.api.nvidia.com"
REQUESTS_LOG = ROOT / "logs" / "requests.jsonl"
MODEL_REPORT = Path(os.environ.get("TESLA_MODEL_REPORT") or STATE_DIR / "latest.json")
RESPONSE_HEADERS = ("Content-Type", "Retry-After", "NVCF-REQID")


def api_error(message, status):
    return jsonify(error={"message": message}), status


def safe_model_id(value):
    return (
        isinstance(value, str) and 0 < len(value) <= 256
        and value.isascii() and not value.startswith("nvapi-")
        and all(ch.isalnum() or ch in "_.:/-" for ch in value)
    )


def log_attempt(log_path, model, slot, status, started, error=None):
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "key_slot": slot,
        "status": status,
        "latency_ms": int((time.monotonic() - started) * 1000),
        "error": error,
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def wait_for_result(response, headers):
    """Poll NVIDIA's documented status endpoint with the original credentials."""
    if response.status_code != 202:
        return response
    try:
        request_id = UUID(response.headers.get("NVCF-REQID", ""))
    except ValueError:
        return response

    deadline = time.monotonic() + 24
    while response.status_code == 202 and time.monotonic() + 3 < deadline:
        retry = response.headers.get("Retry-After", "2")
        delay = max(1, int(retry)) if retry.isascii() and retry.isdecimal() else 2
        if time.monotonic() + delay + 3 >= deadline:
            break
        response.close()
        time.sleep(delay)
        response = requests.get(f"{NVIDIA}/v1/status/{request_id}", headers=headers,
                                timeout=(3, 3), stream=True, allow_redirects=False)
    return response


def relay(upstream, slot):
    headers = {name: upstream.headers[name] for name in RESPONSE_HEADERS if name in upstream.headers}
    headers[KEY_SLOT_HEADER] = str(slot)
    response = Response(upstream.iter_content(chunk_size=None), status=upstream.status_code, headers=headers)
    response.call_on_close(upstream.close)
    return response


def verified_slot(report_path, model, route):
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        rows = data["models"]
        if isinstance(rows, list):
            for row in rows:
                if (isinstance(row, dict) and row.get("id") == model
                        and row.get("route") == route and verified_model(row)):
                    return row["key_slot"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def create_app(env_path=ENV_FILE, log_path=REQUESTS_LOG, report_path=MODEL_REPORT):
    app = Flask(__name__)
    lock = Lock()
    cursor = 0
    rejected = set()

    @app.get("/healthz")
    def health():
        return jsonify(service="Tesla", status="ok"), 200, {VERIFY_HEADER: "1"}

    @app.get("/v1/models")
    @app.get("/v1/models/<path:model>")
    def list_models(model=None):
        try:
            with requests.get(f"{NVIDIA}/v1/models", timeout=(5, 15), allow_redirects=False) as upstream:
                if upstream.status_code != 200:
                    status = upstream.status_code if upstream.status_code >= 400 else 502
                    headers = {"Retry-After": upstream.headers["Retry-After"]} if "Retry-After" in upstream.headers else {}
                    return jsonify(error={"message": "NVIDIA catalog request failed."}), status, headers
                catalog = upstream.json()
        except requests.Timeout:
            return api_error("NVIDIA catalog timed out.", 504)
        except (requests.RequestException, ValueError):
            return api_error("NVIDIA catalog is unavailable.", 502)

        models = catalog.get("data") if isinstance(catalog, dict) else None
        if not isinstance(models, list):
            return api_error("NVIDIA returned an invalid catalog.", 502)
        models = [entry for entry in models if isinstance(entry, dict) and safe_model_id(entry.get("id"))]
        if model is not None:
            entry = next((entry for entry in models if entry["id"] == model), None)
            return jsonify(entry) if entry else api_error("Model not found in the NVIDIA catalog.", 404)
        return jsonify(object="list", data=models)

    @app.get("/api/tags")
    @app.get("/api/v1/models")
    @app.get("/v1/props")
    @app.get("/props")
    @app.get("/version")
    def legacy_endpoints():
        model = config(env_path).get("TESLA_DEFAULT_MODEL") or DEFAULT_MODEL
        return jsonify(models=[{"id": model}])

    @app.post("/api/show")
    def legacy_show():
        return jsonify(model=config(env_path).get("TESLA_DEFAULT_MODEL") or DEFAULT_MODEL)

    def forward():
        nonlocal cursor
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return api_error("Expected a JSON object.", 400)
        settings = config(env_path)
        default = (settings.get("TESLA_DEFAULT_MODEL") or DEFAULT_MODEL) if request.path == CHAT else None
        model = payload.get("model") or default
        if not safe_model_id(model):
            return api_error("Provide a valid NVIDIA model ID.", 400)
        payload["model"] = model

        keys = {}
        for slot, _, key, disabled in key_entries(settings):
            if not disabled:
                keys.setdefault(key, slot)
        if not keys:
            return jsonify(error={"message": "No NVIDIA API keys are configured."}), 503, {"X-Tesla-Config": "missing-keys"}

        requested = request.headers.get(KEY_SLOT_HEADER)
        slot = parse_key_slot(requested)
        if requested is not None and slot is None:
            return api_error("Provide a valid NVIDIA key slot.", 400)
        if requested is None and request.headers.get(VERIFY_HEADER) != "1":
            slot = verified_slot(report_path, model, request.path)
        with lock:
            rejected.intersection_update(keys)
            active = [(key, key_slot) for key, key_slot in keys.items() if key not in rejected]
            if slot is None:
                offset = cursor % len(active) if active else 0
                cursor += 1
                active = active[offset:] + active[:offset]
            else:
                active = [(key, key_slot) for key, key_slot in active if key_slot == slot]
                if len(active) != 1:
                    return jsonify(error={"message": "The selected key slot is unavailable."}), 409, {
                        "X-Tesla-Config": "key-slot-unavailable",
                    }
        wait = request.headers.get("X-Tesla-Wait") == "1" and not payload.get("stream")

        for key, slot in active:
            started = time.monotonic()
            headers = {"Authorization": f"Bearer {key}"}
            try:
                upstream = requests.post(f"{NVIDIA}{request.path}", headers=headers, json=payload,
                                         timeout=(5, 45 if wait else 120), stream=True, allow_redirects=False)
                if upstream.status_code == 401:
                    upstream.close()
                    with lock:
                        rejected.add(key)
                    record(model, slot, 401, started, "key_rejected")
                    continue
                if wait:
                    upstream = wait_for_result(upstream, headers)
            except requests.Timeout:
                record(model, slot, 504, started, "upstream_timeout")
                return api_error("NVIDIA inference timed out.", 504)
            except requests.RequestException:
                record(model, slot, 502, started, "upstream_connection")
                return api_error("Could not connect to NVIDIA inference.", 502)

            record(model, slot, upstream.status_code, started)
            return relay(upstream, slot)

        return api_error("NVIDIA rejected the configured API keys.", 401)

    def record(model, slot, status, started, error=None):
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_attempt(log_path, model, slot, status, started, error)
        except OSError:
            app.logger.warning("Could not write the request log.")

    for route in INFERENCE_ROUTES:
        app.add_url_rule(route, view_func=forward, methods=["POST"])
    return app


app = create_app()


def serve(port=8080):
    app.run(host="127.0.0.1", port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Tesla NVIDIA proxy on loopback.")
    parser.add_argument("--port", type=int, default=8080)
    serve(parser.parse_args().port)
