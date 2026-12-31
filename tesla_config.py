"""Read and update Tesla's local NVIDIA credentials."""

import fcntl
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
ENV_FILE = Path(os.environ.get("TESLA_ENV_FILE") or ROOT / ".env").expanduser()
STATE_DIR = ROOT / ".tesla"
DEFAULT_MODEL = "nvidia/nemotron-3-super-120b-a12b"
KEY_NAME = re.compile(r"NVIDIA_API_KEY(?:_(\d+))?\Z")
KEY_VALUE = re.compile(r"nvapi-[A-Za-z0-9_-]+\Z")


def config(path=ENV_FILE):
    return {**dotenv_values(path, encoding="utf-8-sig", interpolate=False), **os.environ}


def key_slot(name):
    match = KEY_NAME.fullmatch(name)
    return int(match[1] or 1) if match else None


def key_entries(settings):
    disabled = set(str(settings.get("DISABLED_KEYS") or "").replace(" ", "").split(","))
    entries = []
    for name, value in settings.items():
        slot = key_slot(name)
        value = (value or "").strip()
        if slot is not None and value:
            entries.append((slot, name, value, str(slot) in disabled))
    return sorted(entries)


def atomic_write(path, data):
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name.lstrip('.')}-", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def add_key(value, path=ENV_FILE):
    value = value.strip()
    if not KEY_VALUE.fullmatch(value):
        raise ValueError("Enter a NVIDIA API key beginning with nvapi-.")

    lock = os.open(path.with_name(path.name + ".lock"), os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(lock, "rb+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        file_settings = dotenv_values(path, encoding="utf-8-sig", interpolate=False)
        entries = key_entries(file_settings) + key_entries(os.environ)
        if any(old_value == value for _, _, old_value, _ in entries):
            raise ValueError("This key already exists.")

        settings = {**file_settings, **os.environ}
        occupied = {key_slot(name) for name in os.environ}
        # Include file values even if they are shadowed by the process environment.
        occupied.update(slot for slot, *_ in entries)
        disabled = (settings.get("DISABLED_KEYS") or "").replace(" ", "").split(",")
        occupied.update(int(slot) for slot in disabled if slot.isascii() and slot.isdigit())
        slot = 1
        while slot in occupied:
            slot += 1
        name = "NVIDIA_API_KEY" if slot == 1 else f"NVIDIA_API_KEY_{slot}"

        original = path.read_bytes() if path.exists() else b""
        newline = b"\r\n" if b"\r\n" in original else b"\n"
        separator = newline if original and not original.endswith(b"\n") else b""
        atomic_write(path, original + separator + f"{name}={value}".encode("ascii") + newline)
        return name
