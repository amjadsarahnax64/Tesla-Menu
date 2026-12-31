# Tesla-Menu

A WSL and Linux terminal menu for NVIDIA models. It starts a local proxy, shows a random English quote from a collection of 1,000, and finds working models with a small inference request.

![The Tesla-Menu terminal with its gradient TESLA banner and interactive menu](docs/tesla-menu.png)

## Install

Use Bash, Git, and Python 3.10 or newer with the `venv` module. In Ubuntu, including Ubuntu on WSL, install any missing prerequisites first.

```bash
sudo apt update
sudo apt install -y git python3 python3-venv
```

```bash
git clone https://github.com/amjadsarahnax64/Tesla-Menu.git
cd Tesla-Menu
bash install.sh
source ~/.bashrc
Tesla-Menu
```

Use your own NVIDIA API key from [NVIDIA Build](https://build.nvidia.com/). Choose **Add NVIDIA key** in the menu to save it privately in the project's `.env`, then choose **Scan models**. The installer saves the `Tesla-Menu` alias in `~/.bashrc` so it works from any directory in new Bash sessions.

The menu starts the proxy on `127.0.0.1:8080` and stops its own proxy when it exits. It can also connect to an already-running Tesla proxy on that port.

Use the arrow keys or a number to highlight an action. Press Enter to select it, or Esc to exit.

## Commands

```bash
Tesla-Menu scan
Tesla-Menu scan --filter embed
Tesla-Menu scan --jobs 1 --all
Tesla-Menu last
Tesla-Menu last --all
Tesla-Menu catalog
Tesla-Menu serve --port 8081
Tesla-Menu logs
```

**Scan** makes real inference requests using your NVIDIA credentials. It checks up to three models at a time by default and pauses when NVIDIA sends HTTP 429. Working models return HTTP 200 with a valid result and appear in order of measured response time. The full report includes unsuccessful and unsupported models. **Catalog** lists the advertised models without calling inference. Reports are stored locally in `.tesla/latest.json`.

**Serve** keeps the proxy in the foreground for other local clients. Use `http://127.0.0.1:8080/v1` as the base URL when using the default port. The proxy listens on loopback and uses your configured NVIDIA API keys for inference.

## Watch live proxy logs

Choose **7 · Live proxy logs** in the menu, or run `Tesla-Menu logs` in a second terminal while the proxy is serving. The viewer shows the latest 20 entries from the proxy's `logs/requests.jsonl` and follows new entries, including when the file is replaced. Each record shows the model, upstream status, elapsed time, and key slot. Press Ctrl+C to close the viewer. If opened from the menu, this brings you back to the menu while the proxy keeps running.

## Use an existing Tesla proxy installation

Point the installer at your existing Python environment and configuration. It saves these paths in the Bash alias.

```bash
TESLA_MENU_PYTHON=~/proxy/.venv/bin/python \
TESLA_ENV_FILE=~/proxy/.env \
TESLA_PROXY_SCRIPT=~/proxy/proxy.py \
  bash install.sh
```
