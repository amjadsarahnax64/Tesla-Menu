#!/usr/bin/env python3
"""Discover NVIDIA models and run a local inference proxy."""

import argparse
import json
import os
import signal
import subprocess
import sys
import termios
import time
import tty
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from getpass import getpass
from pathlib import Path
from random import choice
from select import select
from socket import create_connection, socket

import requests
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from model_probes import (
    CHAT, CHAT_PROBE, CHAT_PROBE_TOKENS, KEY_SLOT_HEADER, VERIFY_HEADER,
    chat_text, has_inference_result, model_probe, parse_key_slot, verified_model,
)
from tesla_config import ROOT, STATE_DIR, add_key, atomic_write
from tesla_update import background_check, install_update

console = Console()
ACCENT = "#ff6887"
WARM = "#ffb278"
INK = "#fff5f7"
MUTED = "#c2acb9"
SURFACE = "#1b111a"
SELECTION = "#4a2035"
BORDER = "#7d435d"
LATEST = STATE_DIR / "latest.json"
DEFAULT_JOBS = 3
CHAT_MAX_TOKENS = 2048
HEADER = "Tesla-Menu"
MENU_WIDTH = 82
RESTART = object()
WORDMARK = (
    "##### ##### ##### #.... .###.",
    "..#.. #.... #.... #.... #...#",
    "..#.. #.... #.... #.... #...#",
    "..#.. ####. ##### #.... #####",
    "..#.. #.... ....# #.... #...#",
    "..#.. #.... ....# #.... #...#",
    "..#.. ##### ##### ##### #...#",
)
GRADIENT = ("#ff456d", "#ff5672", "#ff6876", "#ff7c79", "#ff937a", "#ffa879", "#ffc080")


def local_request(method, port, path, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        return session.request(method, f"http://127.0.0.1:{port}{path}",
                               allow_redirects=False, **kwargs)


class ProxySession:
    def __init__(self, port, allow_alternate=False):
        self.port = port
        self.child = None
        self.allow_alternate = allow_alternate

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def owned(self):
        return self.child is not None and self.child.poll() is None

    @property
    def script(self):
        return Path(os.environ.get("TESLA_PROXY_SCRIPT") or ROOT / "proxy.py")

    def command(self):
        return [sys.executable, str(self.script), "--port", str(self.port)]

    def environment(self):
        return {**os.environ, "TESLA_MODEL_REPORT": str(LATEST.resolve())}

    def healthy(self, verified=False):
        try:
            response = local_request("GET", self.port, "/healthz", timeout=(0.2, 0.5))
            return (response.status_code == 200 and response.json() == {"service": "Tesla", "status": "ok"}
                    and (not verified or response.headers.get(VERIFY_HEADER) == "1"))
        except (requests.RequestException, ValueError):
            return False

    def start(self, verified=False):
        if self.healthy(verified):
            return "RUNNING" if self.owned else "CONNECTED"
        if self.owned:
            self.stop()
        elif verified and self.healthy():
            if not self.allow_alternate:
                raise ValueError(f"Restart the older proxy on port {self.port} to enable verified scans and chat.")
            with socket() as listener:
                listener.bind(("127.0.0.1", 0))
                self.port = listener.getsockname()[1]
        try:
            with create_connection(("127.0.0.1", self.port), timeout=0.3):
                raise ValueError(f"Port {self.port} is occupied. Try {HEADER} --port 8081.")
        except ConnectionRefusedError:
            pass
        try:
            self.child = subprocess.Popen(self.command(), env=self.environment(), stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, start_new_session=True)
            deadline = time.monotonic() + 5
            while self.owned and time.monotonic() < deadline:
                if self.healthy(verified):
                    return "RUNNING"
                time.sleep(0.1)
            raise ValueError(f"Proxy failed to start on port {self.port}. Run {HEADER} serve for details.")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.owned:
            self.child.terminate()
            try:
                self.child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
        self.child = None


def model_id(value):
    return (
        isinstance(value, str) and 0 < len(value) <= 256
        and value.isascii() and not value.startswith("nvapi-")
        and all(ch.isalnum() or ch in "_.:/-" for ch in value)
    )


def catalog(service, query):
    service.start()
    response = local_request("GET", service.port, "/v1/models", timeout=(3, 25))
    if response.status_code != 200:
        raise ValueError(f"Model catalog returned HTTP {response.status_code}.")
    data = response.json()
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError("The proxy returned an invalid model catalog.")
    names = {item["id"]: item for item in items if isinstance(item, dict) and model_id(item.get("id"))}
    return [names[name] for name in sorted(names) if query.casefold() in name.casefold()]


def inference_headers(slot):
    headers = {"X-Tesla-Wait": "1", VERIFY_HEADER: "1"}
    if slot is not None:
        headers[KEY_SLOT_HEADER] = str(slot)
    return headers


def probe_once(port, row, payload, slot):
    started = time.monotonic()
    retry_after = data = confirmed_slot = None
    row["http"] = None
    try:
        response = local_request("POST", port, row["route"], json=payload, timeout=(3, 75),
                                 headers=inference_headers(slot))
        code = row["http"] = response.status_code
        row["status"] = {
            202: "PENDING", 401: "KEY REJECTED", 403: "FORBIDDEN", 404: "NOT FOUND",
            429: "RATE LIMITED", 503: "UNAVAILABLE", 504: "TIMEOUT",
        }.get(code, "HTTP ERROR")
        if code == 200:
            confirmed_slot = parse_key_slot(response.headers.get(KEY_SLOT_HEADER))
            if confirmed_slot is None or (slot is not None and confirmed_slot != slot):
                row["status"] = "UNVERIFIED KEY"
            else:
                try:
                    data = response.json()
                except ValueError:
                    pass
                row["status"] = "ONLINE" if has_inference_result(row["route"], data) else "INVALID RESPONSE"
        elif code == 503 and response.headers.get("X-Tesla-Config") == "missing-keys":
            row["status"] = "NO KEYS"
        elif code == 409 and response.headers.get("X-Tesla-Config") == "key-slot-unavailable":
            row["status"] = "KEY SLOT UNAVAILABLE"
        retry_after = response.headers.get("Retry-After")
    except requests.Timeout:
        row["status"] = "TIMEOUT"
    except requests.RequestException:
        row["status"] = "CONNECTION ERROR"
    row["latency_ms"] = round((time.monotonic() - started) * 1000)
    return data, confirmed_slot, retry_after


def probe_row(port, row, payload, slot=None):
    row["checks"] = 0
    data, confirmed_slot, retry_after = probe_once(port, row, payload, slot)
    if row["status"] != "ONLINE":
        return row, retry_after
    row["checks"] = 1
    row["key_slot"] = confirmed_slot
    if row["route"] == CHAT:
        payload = {**payload, "messages": payload["messages"] + [
            {"role": "assistant", "content": chat_text(data)},
            {"role": "user", "content": "Now reply with the word ready."},
        ]}
    time.sleep(0.35)
    _, _, retry_after = probe_once(port, row, payload, confirmed_slot)
    if row["status"] == "ONLINE":
        row["checks"] = 2
    return row, retry_after


def retry_delay(value):
    if value:
        if value.isascii() and value.isdecimal():
            return min(int(value), 61) if len(value) < 10 else 61
        try:
            return (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
        except (OverflowError, TypeError, ValueError):
            pass
    return 15


def scan_models(port, models, jobs, progress, key_slot=None, verified_slots=None):
    verified_slots = verified_slots or {}
    rows = {}
    pending = []
    for item in models:
        row = {"id": item["id"], "route": None, "http": None, "latency_ms": None,
               "status": "UNSUPPORTED"}
        rows[item["id"]] = row
        probe = model_probe(item)
        if probe is not None:
            row["route"], payload = probe
            row["status"] = "NOT TESTED"
            pending.append((row, payload))

    executor = ThreadPoolExecutor(max_workers=jobs)
    running = set()
    remaining = iter(pending)
    next_probe = next(remaining, None)
    next_start = 0
    complete = len(rows) - len(pending)
    limits = 0
    note = ""
    try:
        while next_probe is not None or running:
            now = time.monotonic()
            if next_probe is not None and len(running) < jobs and now >= next_start:
                row, payload = next_probe
                slot = key_slot if key_slot is not None else verified_slots.get(row["id"])
                running.add(executor.submit(probe_row, port, row.copy(), payload, slot))
                progress.update(f"Scanning {complete}/{len(rows)} · {row['id']}")
                next_start = now + 0.35
                next_probe = next(remaining, None)

            timeout = None
            if next_probe is not None and len(running) < jobs:
                timeout = max(0, next_start - time.monotonic())
            if not running:
                time.sleep(timeout or 0)
                continue
            finished, running = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
            for future in finished:
                row, retry_after = future.result()
                rows[row["id"]] = row
                complete += 1
                if row["status"] in {"NO KEYS", "KEY REJECTED"}:
                    note = "Scan stopped because NVIDIA credentials are missing or rejected."
                    next_probe = None
                elif row["http"] == 429 and next_probe is not None:
                    limits += 1
                    delay = max(2, retry_delay(retry_after))
                    if limits >= 2 or delay > 60:
                        note = "Scan stopped after NVIDIA rate limiting."
                        next_probe = None
                    else:
                        next_start = max(next_start, time.monotonic() + delay)
                        progress.update(f"NVIDIA rate limit · waiting {delay:.0f}s")
    except KeyboardInterrupt:
        note = "Scan interrupted. Unfinished models are marked NOT TESTED."
    finally:
        executor.shutdown(wait=not running, cancel_futures=True)
    return list(rows.values()), note


def show_report(report, all_rows=False):
    rows = report["models"]
    online = sorted(
        (row for row in rows if verified_model(row)),
        key=lambda row: (row["latency_ms"], row["id"]),
    )
    table = Table(title="Scan details" if all_rows else "Verified models  /  2 successful calls",
                  title_justify="left", title_style=f"bold {ACCENT}",
                  box=box.SIMPLE_HEAD, header_style="bold white")
    table.add_column("Model", overflow="fold")
    if all_rows:
        table.add_column("Status")
    table.add_column("HTTP", justify="right")
    table.add_column("Checks", justify="right")
    table.add_column("Time", justify="right", no_wrap=True)
    for row in rows if all_rows else online:
        elapsed = row["latency_ms"]
        status = row["status"]
        if status == "ONLINE" and not verified_model(row):
            status = "NEEDS RESCAN"
        fields = [Text(row["id"])]
        if all_rows:
            fields.append(Text(status, style="bright_green" if status == "ONLINE" else "yellow"))
        checks = row.get("checks")
        fields.extend([str(row["http"] or "—"), f"{checks}/2" if isinstance(checks, int) else "—",
                       "—" if elapsed is None else f"{elapsed:,} ms"])
        table.add_row(*fields)
    if table.row_count:
        console.print(table)
    else:
        console.print("No models have two verified inference responses. Run a new scan.", style="yellow")
    summary = f"{len(online)} working / {len(rows)} catalog models  ·  {report['finished_at']}"
    if report.get("filter"):
        summary += f"  ·  Filter {report['filter']}"
    console.print(Text(summary, style="dim"))
    if report.get("note"):
        console.print(Text(report["note"], style="yellow"))


def scan(service, query, jobs, all_rows=False, key_slot=None):
    proxy_status(service, verified=True)
    try:
        previous = read_report()["models"]
    except ValueError:
        previous = []
    verified_slots = {row["id"]: row["key_slot"] for row in previous if verified_model(row) and model_id(row.get("id"))}
    with console.status("Loading NVIDIA model catalog…", spinner_style=ACCENT) as progress:
        models = catalog(service, query)
        if not models:
            raise ValueError("No catalog models match that filter.")
        rows, note = scan_models(service.port, models, jobs, progress, key_slot, verified_slots)
    report = {"models": rows, "filter": query, "note": note,
              "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    STATE_DIR.mkdir(mode=0o700, exist_ok=True)
    atomic_write(LATEST, (json.dumps(report, indent=2) + "\n").encode())
    show_report(report, all_rows)
    return 1 if note else 0


def read_report():
    try:
        report = json.loads(LATEST.read_text(encoding="utf-8"))
        if isinstance(report["models"], list) and all(isinstance(row, dict) for row in report["models"]):
            return report
    except FileNotFoundError:
        raise ValueError(f"No saved scan yet. Run {HEADER} scan.") from None
    except (KeyError, TypeError, ValueError):
        pass
    raise ValueError("The saved scan could not be read. Run a new scan to replace it.")


def last(all_rows=False):
    report = read_report()
    try:
        show_report(report, all_rows)
    except (KeyError, TypeError, ValueError):
        raise ValueError("The saved scan could not be read. Run a new scan to replace it.") from None


def working_chat_models():
    rows = [
        row for row in read_report()["models"]
        if row.get("route") == CHAT and verified_model(row) and model_id(row.get("id"))
    ]
    if not rows:
        raise ValueError("No verified chat models in the last scan. Run a new Scan models first.")
    return sorted(rows, key=lambda row: (
        row["latency_ms"] if isinstance(row.get("latency_ms"), int) else float("inf"),
        row["id"],
    ))


def choose_chat_model(rows):
    table = Table(title="Working chat models", title_justify="left",
                  title_style=f"bold {ACCENT}", box=box.SIMPLE_HEAD)
    table.add_column("", justify="right", style=ACCENT)
    table.add_column("Model", overflow="fold")
    table.add_column("Last scan", justify="right", no_wrap=True)
    for index, row in enumerate(rows, 1):
        latency = row.get("latency_ms")
        table.add_row(str(index), Text(row["id"]), f"{latency:,} ms" if isinstance(latency, int) else "—")
    console.print(table)
    while True:
        choice = console.input(Text("Model number [0 back] › ", style=ACCENT)).strip()
        if choice in {"", "0"}:
            return None
        if choice.isascii() and choice.isdecimal() and len(choice) <= len(str(len(rows))):
            index = int(choice) - 1
            if 0 <= index < len(rows):
                return rows[index]
        console.print(f"Choose a model from 1 to {len(rows)}, or 0 to go back.", style="yellow")


def chat_reply(service, model, messages, slot, max_tokens=CHAT_MAX_TOKENS):
    started = time.monotonic()
    try:
        response = local_request("POST", service.port, CHAT, timeout=(3, 75),
                                 headers=inference_headers(slot),
                                 json={"model": model, "messages": messages,
                                       "max_tokens": max_tokens, "stream": False})
    except requests.Timeout:
        raise ValueError("The chat request timed out. Try again.") from None
    except requests.RequestException:
        raise ValueError(f"Could not reach the proxy at {service.url}.") from None

    elapsed = round((time.monotonic() - started) * 1000)
    status = f"HTTP {response.status_code} · {elapsed:,} ms"
    if response.status_code != 200:
        reason = {
            202: "NVIDIA has not completed the request.",
            400: "NVIDIA rejected the request. Try /clear or a shorter prompt.",
            401: "NVIDIA rejected the configured API keys.",
            403: "The configured keys do not have access to this model.",
            404: "NVIDIA did not find this model.",
            409: "The verified key slot is no longer available. Run a new scan.",
            429: "NVIDIA rate-limited the request. Wait before retrying.",
            504: "NVIDIA timed out.",
        }.get(response.status_code, "The chat request failed.")
        if response.status_code == 503 and response.headers.get("X-Tesla-Config") == "missing-keys":
            reason = "Add an NVIDIA API key from the main menu."
        raise ValueError(f"{status} · {reason}")

    if parse_key_slot(response.headers.get(KEY_SLOT_HEADER)) != slot:
        raise ValueError(f"{status} · Could not verify the key slot for this reply.")
    try:
        content = chat_text(response.json())
    except ValueError:
        content = ""
    if not content:
        raise ValueError(f"{status} · The model did not return a text reply.")
    return content, status


def chat_session(service, model, slot):
    width = min(console.width, MENU_WIDTH)
    console.print(Panel(Text.assemble((model, f"bold {INK}"), "\n", (service.url, MUTED)),
                        title="Chat", title_align="left", box=box.ROUNDED, width=width,
                        border_style=BORDER, padding=(0, 2)))
    console.print(Text("/test Check model   /clear Reset chat   /back Pick another model", style=MUTED))
    history = []
    while True:
        prompt = console.input(Text("You › ", style=f"bold {ACCENT}")).strip()
        if not prompt:
            continue
        if prompt == "/back":
            return
        if prompt == "/clear":
            history.clear()
            console.print("Conversation reset.", style=MUTED)
            continue

        test = prompt == "/test"
        text = CHAT_PROBE if test else prompt
        messages = ([] if test else history) + [{"role": "user", "content": text}]
        try:
            with console.status(Text(f"Waiting for {model}…", style=MUTED), spinner_style=ACCENT):
                content, status = chat_reply(service, model, messages, slot,
                                             CHAT_PROBE_TOKENS if test else CHAT_MAX_TOKENS)
        except ValueError as error:
            console.print(Text(str(error), style="bright_red"))
            continue

        title = Text.assemble(("Test" if test else "Model", f"bold {INK}"), ("  ·  " + status, "green"))
        console.print(Panel(Text(content), title=title, title_align="left", box=box.ROUNDED,
                            width=width, border_style=BORDER, padding=(0, 2)))
        if not test:
            history = messages + [{"role": "assistant", "content": content}]


def chat(service):
    if not sys.stdin.isatty():
        raise ValueError("Open an interactive terminal to chat.")
    rows = working_chat_models()
    proxy_status(service, verified=True)
    while rows:
        try:
            row = choose_chat_model(rows)
        except (KeyboardInterrupt, EOFError):
            console.print()
            return
        if row is None:
            return
        model, slot = row["id"], row["key_slot"]
        try:
            with console.status(Text(f"Verifying {model}…", style=MUTED), spinner_style=ACCENT):
                _, status = chat_reply(service, model, [{"role": "user", "content": CHAT_PROBE}],
                                       slot, CHAT_PROBE_TOKENS)
        except ValueError as error:
            console.print(Text(f"{model} · {error}", style="bright_red"))
            rows.remove(row)
            continue
        except KeyboardInterrupt:
            console.print()
            continue
        console.print(Text(f"{model} · {status} · Verified now", style="green"))
        try:
            chat_session(service, model, slot)
        except KeyboardInterrupt:
            console.print()
        except EOFError:
            return
    console.print("No selected model passed the live chat check. Run a new scan.", style="yellow")


def show_catalog(service, query):
    with console.status("Loading NVIDIA model catalog…", spinner_style=ACCENT):
        models = catalog(service, query)
    for model in models:
        console.print(Text(model["id"]))
    console.print(f"{len(models)} catalog models", style="dim")


def save_key():
    if not sys.stdin.isatty():
        raise ValueError("Open an interactive terminal to enter a key.")
    name = add_key(getpass("NVIDIA API key (hidden): "))
    console.print(f"Saved {name}.", style="bright_green")


def run_action(action):
    try:
        return action() or 0
    except (ValueError, OSError, requests.RequestException) as error:
        console.print(Text(str(error), style="bright_red"))
        return 1


def show_banner():
    quote = choice((ROOT / "quotes-en.txt").read_text(encoding="utf-8").splitlines())
    width = min(console.width, MENU_WIDTH)
    title = Text.assemble((HEADER, f"bold {INK}"))
    if width >= 50:
        title.append("  /  NVIDIA MODEL CHECKER", style=MUTED)
    reflection = Text.assemble(("“", f"bold {WARM}"), (quote, f"italic {INK}"), ("”", f"bold {WARM}"))
    if width >= 36:
        scale = 2 if width >= 64 else 1
        logo = Text()
        for row, color in zip(WORDMARK, GRADIENT):
            pixels = row.replace(".", " ").replace("#", "█").ljust(29)
            logo.append("".join(pixel * scale for pixel in pixels).rstrip() + "\n", style=color)
        body = Group(logo, title, Text(), reflection)
    else:
        body = Group(title, Text(), reflection)
    console.print(Panel(body, box=box.ROUNDED, width=width, padding=(1, 2),
                        style=f"{INK} on {SURFACE}", border_style=BORDER))


def proxy_status(service, verified=False):
    status = service.start(verified)
    console.print(Text.assemble(("  ● ", "bright_green"), (f"Proxy {status.lower()}", f"bold {INK}"),
                                ("  " + service.url, MUTED)))


def toggle_proxy(service):
    if service.owned:
        service.stop()
        console.print("Proxy stopped.", style="yellow")
    else:
        proxy_status(service)


def follow_proxy_logs(service):
    log = service.script.resolve().parent / "logs" / "requests.jsonl"
    console.print(Text(f"Following {log}", style=ACCENT), highlight=False)
    console.print("Ctrl+C stops the log view.", style=MUTED)
    try:
        status = subprocess.call(["tail", "-n", "20", "-F", "--", str(log)])
    except KeyboardInterrupt:
        return 130
    return 130 if status == -signal.SIGINT else status


def update_status(updates):
    if updates is None:
        return "", None
    if not updates.done():
        return "Checking GitHub…", None
    if updates.exception() is not None:
        return "Check GitHub again", None
    if updates.result().available:
        return "Install the available update", "!"
    return "Check GitHub for a new version", None


def offer_update(updates):
    with console.status("Checking GitHub…", spinner_style=ACCENT):
        update = updates.result()
    if not update.available:
        console.print(Text(f"Tesla-Menu is up to date ({update.installed[:7]}).", style="green"))
        return
    console.print(Text(f"Update available  {update.installed[:7]} → {update.latest[:7]}", style=WARM))
    prompt = Text("Install the update and restart? [Yes/No, default No] › ", style=ACCENT)
    while True:
        answer = console.input(prompt).strip().casefold()
        if answer in {"", "n", "no"}:
            return
        if answer in {"y", "yes"}:
            break
        console.print("Choose Yes or No.", style="yellow")
    with console.status("Installing the approved update…", spinner_style=ACCENT):
        install_update(ROOT, update)
    console.print(Text("Update installed. Restarting Tesla-Menu…", style="green"))
    return RESTART


def action_panel(actions, selected=None, updates=None):
    width = min(console.width, MENU_WIDTH)
    table = Table.grid(expand=True, padding=(0, 1))
    table.add_column(width=4, no_wrap=True)
    table.add_column(width=23 if width >= 68 else None, overflow="fold")
    if width >= 68:
        table.add_column()
    for index, (key, label, detail, _) in enumerate(actions):
        active = index == selected
        marker = "›" if active else " "
        text = Text(label, style=f"bold {INK}" if active else INK)
        if key == "9":
            status, badge = update_status(updates)
            detail = status or detail
            if badge:
                text = Text.assemble((badge + " ", f"bold {WARM}"), text)
        row = [Text(f"{marker} {key}", style=f"bold {ACCENT}" if active else MUTED), text]
        if width >= 68:
            row.append(Text(detail, style=MUTED))
        table.add_row(*row, style=f"on {SELECTION}" if active else "")
    return Panel(table, box=box.ROUNDED, width=width, padding=(1, 1),
                 style=f"{INK} on {SURFACE}", border_style=BORDER)


def read_menu_key(fd):
    key = os.read(fd, 1)
    if key == b"\x1b" and select([fd], [], [], 0.05)[0]:
        prefix = os.read(fd, 1)
        if prefix in {b"[", b"O"} and select([fd], [], [], 0.05)[0]:
            return key + prefix + os.read(fd, 1)
        return None
    return key


def choose_action(actions, selected, updates=None):
    if not console.is_interactive or os.environ.get("TERM") == "dumb":
        console.print(action_panel(actions, updates=updates))
        return console.input(f"[bold {ACCENT}]{HEADER} › [/]").strip()

    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    keys = {key.encode(): index for index, (key, *_) in enumerate(actions)}
    hint = Text("  ↑ ↓ Move   Enter Select   0–9 Jump   Esc Exit", style=MUTED)
    checked = updates is None or updates.done()
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        with Live(Group(action_panel(actions, selected, updates), hint), console=console,
                  auto_refresh=False, transient=True, vertical_overflow="visible") as live:
            while True:
                if not checked:
                    readable = select([fd], [], [], 0.15)[0]
                    if updates.done():
                        checked = True
                        live.update(Group(action_panel(actions, selected, updates), hint), refresh=True)
                    if not readable:
                        continue
                key = read_menu_key(fd)
                if key in {b"", b"\x04", b"\x1b"}:
                    return "0"
                if key in {b"\r", b"\n"}:
                    return actions[selected][0]
                if key in {b"\x1b[A", b"\x1bOA"}:
                    selected = (selected - 1) % len(actions)
                elif key in {b"\x1b[B", b"\x1bOB"}:
                    selected = (selected + 1) % len(actions)
                elif key in keys:
                    selected = keys[key]
                else:
                    continue
                live.update(Group(action_panel(actions, selected, updates), hint), refresh=True)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def menu(service, query, jobs):
    updates = background_check(ROOT)
    show_banner()
    run_action(lambda: proxy_status(service))
    actions = (
        ("1", "Scan models", "Verify two inference replies", lambda: scan(
            service, console.input("Model filter [all] › ").strip() or query, jobs)),
        ("2", "Working models", "Open the last list, fastest first", last),
        ("3", "Scan details", "See every response and timing", lambda: last(True)),
        ("4", "Browse catalog", "List NVIDIA models without inference", lambda: show_catalog(service, query)),
        ("5", "Proxy controls", "Start or stop the local proxy", lambda: toggle_proxy(service)),
        ("6", "Add NVIDIA key", "Save a key to your local configuration", save_key),
        ("7", "Live proxy logs", "Follow requests as they happen", lambda: follow_proxy_logs(service)),
        ("8", "Chat with a model", "Test and chat with working models", lambda: chat(service)),
        ("9", "Update Tesla-Menu", "Check GitHub for a new version", None),
        ("0", "Exit", "Close the menu", None),
    )
    indices = {key: index for index, (key, *_) in enumerate(actions)}
    selected = 0
    while True:
        console.print()
        command = choose_action(actions, selected, updates)
        if command == "0":
            return 0
        if command == "9":
            selected = indices[command]
            try:
                if updates.done() and (updates.exception() is not None or not updates.result().available):
                    updates = background_check(ROOT)
                if run_action(lambda: offer_update(updates)) is RESTART:
                    return RESTART
            except (KeyboardInterrupt, EOFError):
                console.print()
        elif command in indices:
            selected = indices[command]
            _, label, _, action = actions[selected]
            console.print(Text.assemble(("› ", ACCENT), (label, f"bold {INK}")))
            run_action(action)
        else:
            console.print("Choose a number from 0 to 9.", style="yellow")


def main():
    parser = argparse.ArgumentParser(prog=HEADER, description="NVIDIA model checker and loopback proxy")
    parser.add_argument("command", nargs="?",
                        choices=("scan", "last", "catalog", "serve", "add-key", "logs", "chat"))
    parser.add_argument("--filter", default="", help="match part of a model ID")
    parser.add_argument("--port", type=int, help="local proxy port (default 8080)")
    parser.add_argument("--key-slot", type=int, metavar="N",
                        help="verify with a specific configured NVIDIA key slot (scan only)")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=DEFAULT_JOBS,
                        help=f"concurrent model checks (default {DEFAULT_JOBS})")
    parser.add_argument("--all", action="store_true", help="show every scan result")
    args = parser.parse_args()
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.key_slot is not None and not 1 <= args.key_slot <= 9_999_999_999:
        parser.error("--key-slot must be a positive slot number")
    if args.key_slot is not None and args.command != "scan":
        parser.error("--key-slot is only available for scan")
    service = ProxySession(args.port or 8080, allow_alternate=args.port is None)
    actions = {
        "scan": lambda: scan(service, args.filter, args.jobs, args.all, args.key_slot),
        "last": lambda: last(args.all),
        "catalog": lambda: show_catalog(service, args.filter),
        "serve": lambda: subprocess.call(service.command(), env=service.environment()),
        "add-key": save_key,
        "logs": lambda: follow_proxy_logs(service),
        "chat": lambda: chat(service),
    }
    try:
        if args.command:
            return run_action(actions[args.command])
        if not sys.stdin.isatty():
            parser.print_help()
            return 0
        result = menu(service, args.filter, args.jobs)
        if result is not RESTART:
            return result
    except (KeyboardInterrupt, EOFError):
        return 130
    finally:
        service.stop()
    return run_action(lambda: os.execv(sys.executable, [sys.executable, sys.argv[0], *sys.argv[1:]]))


if __name__ == "__main__":
    sys.exit(main())
