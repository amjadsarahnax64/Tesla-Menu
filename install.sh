#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ -n "${TESLA_MENU_PYTHON:-}" ]]; then
    menu_python=$TESLA_MENU_PYTHON
    "$menu_python" -c 'import dotenv, flask, requests, rich'
else
    menu_python="$project_dir/.venv/bin/python"
    if [[ ! -x "$menu_python" ]]; then
        python3 -m venv "$project_dir/.venv"
    fi
    "$menu_python" -m pip install -r "$project_dir/requirements.txt"
fi

"$menu_python" - "$project_dir" <<'PY'
import os
import re
import sys
from pathlib import Path
from shlex import join, quote

bashrc = Path.home() / ".bashrc"
start = b"# >>> Tesla-Menu >>>"
end = b"# <<< Tesla-Menu <<<"
command = ["env", "PYTHONDONTWRITEBYTECODE=1"]
for name in ("TESLA_ENV_FILE", "TESLA_PROXY_SCRIPT"):
    if value := os.environ.get(name):
        command.append(f"{name}={Path(value).expanduser().resolve()}")
command.extend([sys.executable, str(Path(sys.argv[1]) / "tesla_menu.py")])
assignment = f"alias Tesla-Menu={quote(join(command))}".encode()
block = b"\n".join((start, assignment, end, b""))
original = bashrc.read_bytes() if bashrc.exists() else b""
pattern = re.compile(rb"^" + re.escape(start) + rb"\r?\n.*?^" + re.escape(end)
                     + rb"(?:\r?\n|$)", re.M | re.S)
if pattern.search(original):
    updated = pattern.sub(lambda _: block, original, count=1)
else:
    separator = b"\n\n" if original and not original.endswith(b"\n") else b"\n" if original else b""
    updated = original + separator + block
if original != updated:
    bashrc.write_bytes(updated)
print("Open a new Bash terminal or run: source ~/.bashrc")
print("Then run: Tesla-Menu")
PY
