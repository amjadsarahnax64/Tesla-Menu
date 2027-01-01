# Tesla-Menu

A WSL and Linux terminal menu for NVIDIA models. It starts a local proxy, shows a random English quote from a collection of 1,000, verifies models with two inference requests, and lets you chat with verified models.

![Tesla-Menu with a red ANSI Shadow wordmark and an English quote between cyan lines on charcoal](docs/tesla-menu.png)

## Install

Use Bash, Git, and Python 3.10 or newer with the `venv` module. In Ubuntu, including Ubuntu on WSL, install any missing prerequisites first.

```bash
sudo apt update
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

## Update Tesla-Menu

The menu checks GitHub in the background when it opens. A **!** next to **9 · Update Tesla-Menu** means a new commit is available. Select that option and choose **Yes** to download and install it. Select **No** to keep the current version. After a successful update, the menu restarts.

If your installed menu has no update option yet, run `git pull --ff-only` from its project directory once.

The updater uses a fast-forward on the official Git clone's main branch. Commit or stash local changes before updating. If a release changes Python dependencies, rerun the installer to refresh them. Update a separately configured proxy in its own installation.

## Verify models with a 2/2 scan

1. Choose **1 · Scan models**. Leave the filter blank to scan the full catalog.
2. Choose **2 · Working models** to see only models that passed both checks.
3. Choose **3 · Scan details** to see all outcomes, including failures and unsupported endpoints.

```bash
Tesla-Menu scan --all         # Full scan with all results
Tesla-Menu last               # Verified models from the last scan
Tesla-Menu last --all         # Full saved report
Tesla-Menu scan --filter embed --jobs 1
```

A model earns **2/2** only when both requests return HTTP 200 with usable inference results from the same NVIDIA key slot. A chat model must return visible text on both turns. Results describe the time of the scan and the key slot used. Run a new scan to replace an older report. Scan records live in `.tesla/latest.json`.

A repeat scan reuses a model's verified key slot from the last report. To select a specific configured slot, pass `--key-slot N`. The scanner makes real inference calls, checks up to three models concurrently by default, and pauses on HTTP 429. Use `Tesla-Menu catalog` to list advertised models without running inference.

## Chat with a verified model

1. Run a scan, then choose **8 · Chat with a model** or run `Tesla-Menu chat`.
2. Choose a model by number. The tool starts the local proxy if needed and rechecks the model on its verified key slot before opening the chat.
3. Type a message. Each reply shows its HTTP status and response time.

| Command | Action |
| --- | --- |
| `/test` | Check connectivity without changing the conversation |
| `/clear` | Clear the current conversation |
| `/back` | Return to the model picker |

Conversations stay in memory for the session.

## Connect another tool

Run `Tesla-Menu serve` in a terminal to keep the proxy running for other local clients. The default OpenAI-compatible base URL is `http://127.0.0.1:8080/v1`. Use the URL shown by Serve if you choose a different port. If you already have an older Tesla proxy running, restart it to use verified routing.

Use the exact verified model ID. The proxy uses the verified key slot for that model and endpoint. Run a new scan if that slot becomes unavailable.

```bash
python3 examples/proxy_summary.py --base-url http://127.0.0.1:8080/v1 --model MODEL_ID "Text to summarize"
```

### Hermes Agent

Run Hermes and Tesla-Menu in the same WSL distro or on the same Linux host. In Tesla-Menu, add your NVIDIA key, run a scan, and pick a verified chat model from the output of `Tesla-Menu last`.

Start the proxy and leave it running in its terminal.

```bash
Tesla-Menu serve
```

In a second terminal, run `hermes model`, select **Custom endpoint**, and enter these settings.

| Setting | Example |
| --- | --- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API mode, if prompted | **Chat Completions** |
| Model ID | `poolside/laguna-xs-2.1`, or the exact ID of your verified model |
| API key | `local` |

Start a session with `hermes chat` and try a short prompt such as `Reply with OK.`. Replace `8080` if you started Tesla-Menu on a different port. The `local` value is a placeholder for Hermes. Tesla-Menu uses the NVIDIA key from its own configuration.

For manual setup, merge these settings into the `model` section of your Hermes `config.yaml`. The context length shown is specific to Laguna XS 2.1. Use your model's supported context length if you choose another model.

```yaml
model:
  provider: custom
  default: poolside/laguna-xs-2.1
  base_url: http://127.0.0.1:8080/v1
  api_key: "local"
  context_length: 262144
```

[Hermes custom endpoint documentation](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/integrations/providers.md#custom--self-hosted-llm-providers) · [Laguna XS 2.1 model card](https://build.nvidia.com/poolside/laguna-xs-2.1/modelcard)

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
