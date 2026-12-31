#!/usr/bin/env python3
"""Discover NVIDIA models and run a local inference proxy."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from getpass import getpass
from random import choice
from socket import create_connection

import requests
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from model_probes import has_inference_result, model_probe
from tesla_config import ROOT, STATE_DIR, add_key, atomic_write

console = Console()
ACCENT = "bright_cyan"
LATEST = STATE_DIR / "latest.json"
DEFAULT_JOBS = 3
HEADER = "Tesla-Menu"


def local_request(method, port, path, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        return session.request(method, f"http://127.0.0.1:{port}{path}",
                               allow_redirects=False, **kwargs)


class ProxySession:
    def __init__(self, port):
        self.port = port
        self.child = None

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def owned(self):
        return self.child is not None and self.child.poll() is None

    def command(self):
        script = os.environ.get("TESLA_PROXY_SCRIPT") or ROOT / "proxy.py"
        return [sys.executable, str(script), "--port", str(self.port)]

    def healthy(self):
        try:
            response = local_request("GET", self.port, "/healthz", timeout=(0.2, 0.5))
            return response.status_code == 200 and response.json() == {"service": "Tesla", "status": "ok"}
        except (requests.RequestException, ValueError):
            return False

    def start(self):
        if self.healthy():
            return "RUNNING" if self.owned else "CONNECTED"
        if self.owned:
            self.stop()
        try:
            with create_connection(("127.0.0.1", self.port), timeout=0.3):
                raise ValueError(f"Port {self.port} is occupied. Try {HEADER} --port 8081.")
        except ConnectionRefusedError:
            pass
        try:
            self.child = subprocess.Popen(self.command(), stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, start_new_session=True)
            deadline = time.monotonic() + 5
            while self.owned and time.monotonic() < deadline:
                if self.healthy():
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


def probe_row(port, row, payload):
    started = time.monotonic()
    retry_after = None
    try:
        response = local_request("POST", port, row["route"], json=payload, timeout=(3, 75),
                                 headers={"X-Tesla-Wait": "1"})
        code = row["http"] = response.status_code
        row["status"] = {
            202: "PENDING", 401: "KEY REJECTED", 403: "FORBIDDEN", 404: "NOT FOUND",
            429: "RATE LIMITED", 503: "UNAVAILABLE", 504: "TIMEOUT",
        }.get(code, "HTTP ERROR")
        if code == 200:
            try:
                valid = has_inference_result(row["route"], response.json())
            except ValueError:
                valid = False
            row["status"] = "ONLINE" if valid else "INVALID RESPONSE"
        elif code == 503 and response.headers.get("X-Tesla-Config") == "missing-keys":
            row["status"] = "NO KEYS"
        retry_after = response.headers.get("Retry-After")
    except requests.Timeout:
        row["status"] = "TIMEOUT"
    except requests.RequestException:
        row["status"] = "CONNECTION ERROR"
    row["latency_ms"] = round((time.monotonic() - started) * 1000)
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


def scan_models(port, models, jobs, progress):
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
                running.add(executor.submit(probe_row, port, row.copy(), payload))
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
        (row for row in rows if row["status"] == "ONLINE" and row["http"] == 200),
        key=lambda row: (row["latency_ms"], row["id"]),
    )
    table = Table(title="Scan details" if all_rows else "Working models  /  HTTP 200",
                  title_justify="left", title_style=f"bold {ACCENT}",
                  box=box.SIMPLE_HEAD, header_style="bold white")
    table.add_column("Model", overflow="fold")
    if all_rows:
        table.add_column("Status")
    table.add_column("HTTP", justify="right")
    table.add_column("Time", justify="right", no_wrap=True)
    for row in rows if all_rows else online:
        elapsed = row["latency_ms"]
        status = row["status"]
        fields = [Text(row["id"])]
        if all_rows:
            fields.append(Text(status, style="bright_green" if status == "ONLINE" else "yellow"))
        fields.extend([str(row["http"] or "—"), "—" if elapsed is None else f"{elapsed:,} ms"])
        table.add_row(*fields)
    if table.row_count:
        console.print(table)
    else:
        console.print("No model returned HTTP 200 with a valid inference result.", style="yellow")
    summary = f"{len(online)} working / {len(rows)} catalog models  ·  {report['finished_at']}"
    if report.get("filter"):
        summary += f"  ·  Filter {report['filter']}"
    console.print(Text(summary, style="dim"))
    if report.get("note"):
        console.print(Text(report["note"], style="yellow"))


def scan(service, query, jobs, all_rows=False):
    with console.status("Loading NVIDIA model catalog…", spinner_style=ACCENT) as progress:
        models = catalog(service, query)
        if not models:
            raise ValueError("No catalog models match that filter.")
        rows, note = scan_models(service.port, models, jobs, progress)
    report = {"models": rows, "filter": query, "note": note,
              "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    STATE_DIR.mkdir(mode=0o700, exist_ok=True)
    atomic_write(LATEST, (json.dumps(report, indent=2) + "\n").encode())
    show_report(report, all_rows)
    return 1 if note else 0


def last(all_rows=False):
    if not LATEST.exists():
        raise ValueError(f"No saved scan yet. Run {HEADER} scan.")
    try:
        report = json.loads(LATEST.read_text(encoding="utf-8"))
        show_report(report, all_rows)
    except (KeyError, TypeError, ValueError):
        raise ValueError("The saved scan could not be read. Run a new scan to replace it.") from None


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
    quote = choice((ROOT / "quotes-ar.txt").read_text(encoding="utf-8").splitlines())
    console.print(Panel(Text.assemble((HEADER, "bold bright_cyan"), "\n\n", (quote, "italic white")),
                        border_style=ACCENT, padding=(1, 2), width=min(console.width, 76)))


def proxy_status(service):
    status = service.start()
    console.print(Text(f"Proxy {status.lower()}  ·  {service.url}", style="bright_green"))


def toggle_proxy(service):
    if service.owned:
        service.stop()
        console.print("Proxy stopped.", style="yellow")
    else:
        proxy_status(service)


def menu(service, query, jobs):
    show_banner()
    run_action(lambda: proxy_status(service))
    actions = {
        "1": ("Scan for working models", lambda: scan(
            service, console.input("Filter by model name [all] > ").strip() or query, jobs)),
        "2": ("Show saved HTTP 200 models", last),
        "3": ("Show full scan details", lambda: last(True)),
        "4": ("Browse model catalog", lambda: show_catalog(service, query)),
        "5": ("Start or stop proxy", lambda: toggle_proxy(service)),
        "6": ("Add NVIDIA API key", save_key),
    }
    while True:
        console.print()
        for key, (label, _) in actions.items():
            console.print(Text.assemble((f"{key}  ", ACCENT), label))
        console.print("0  Exit", style="dim")
        selected = console.input(f"[bold {ACCENT}]{HEADER} > [/]").strip()
        if selected == "0":
            return 0
        if selected in actions:
            run_action(actions[selected][1])
        else:
            console.print("Choose a number from 0 to 6.", style="yellow")


def main():
    parser = argparse.ArgumentParser(prog=HEADER, description="NVIDIA model checker and loopback proxy")
    parser.add_argument("command", nargs="?", choices=("scan", "last", "catalog", "serve", "add-key"))
    parser.add_argument("--filter", default="", help="match part of a model ID")
    parser.add_argument("--port", type=int, default=8080, help="local proxy port (default 8080)")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=DEFAULT_JOBS,
                        help=f"concurrent model checks (default {DEFAULT_JOBS})")
    parser.add_argument("--all", action="store_true", help="show every scan result")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    service = ProxySession(args.port)
    actions = {
        "scan": lambda: scan(service, args.filter, args.jobs, args.all),
        "last": lambda: last(args.all),
        "catalog": lambda: show_catalog(service, args.filter),
        "serve": lambda: subprocess.call(service.command()),
        "add-key": save_key,
    }
    try:
        if args.command:
            return run_action(actions[args.command])
        if sys.stdin.isatty():
            return menu(service, args.filter, args.jobs)
        parser.print_help()
        return 0
    except (KeyboardInterrupt, EOFError):
        return 130
    finally:
        service.stop()


if __name__ == "__main__":
    sys.exit(main())
