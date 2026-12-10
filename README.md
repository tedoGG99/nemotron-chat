# Nemotron Chat Plugin

[![Release](https://img.shields.io/badge/release-v1.1.0-76B900?style=flat-square)](https://github.com/tedoGG99/nemotron-chat/releases/tag/v1.1.0)
[![NVIDIA Nemotron](https://img.shields.io/badge/NVIDIA-Nemotron-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://huggingface.co/nvidia)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Router%20%26%20Jobs-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co)
[![MCP App](https://img.shields.io/badge/MCP-App-2563EB?style=flat-square)](https://modelcontextprotocol.io)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](LICENSE)

> Use **NVIDIA Nemotron** inside Antigravity like Claude Code — with local workspace access, diff-approved file edits, live Hugging Face credits/billing, and one-click **HF Router ↔ HF GPU Job** switching.

![Nemotron Chat Demo](docs/demo.gif)

<details>
<summary>High-resolution UI screenshot (diff approval &amp; live HF billing)</summary>

![Nemotron Chat Screenshot](docs/screenshot.png)

</details>

Global Antigravity plugin and interactive MCP App for chatting with **NVIDIA Nemotron** inside Antigravity (side pane or full-page sidebar tab) across all workspaces.

## Installation

```bash
git clone https://github.com/tedoGG99/nemotron-chat.git \
  ~/.gemini/config/plugins/nemotron-chat
pip install -r ~/.gemini/config/plugins/nemotron-chat/requirements.txt
hf auth login
```

Antigravity automatically discovers any plugin under `~/.gemini/config/plugins/` that contains `plugin.json`. The bundled UI (`dist/app.html`) is included; if you modify `ui/src/`, rebuild it with `cd ui && npm install && npm run build`.

## Features

- **Two backends in one UI:**
  - **HF Router (`https://router.huggingface.co/v1`)**: Serverless pay-per-token chat using your Hugging Face token (`HF_TOKEN` or `~/.cache/huggingface/token`) and HF PRO monthly credits. Default model: `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`.
  - **HF GPU Job (`hf jobs run`)**: Launches and attaches to a `llama.cpp` server (`https://<job_id>--8080.hf.jobs/v1`) mounting your configured Hugging Face model repo (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` by default). Works out-of-the-box without a bucket (auto-launching `llama-server` on `/models`), or optionally mounts an HF bucket (`username/bucket-name` in **Settings**) running `/bucket/code/serve.sh`.
- **Cost & security controls:**
  - Defaults to private `--expose 8080` (authenticated by your Hugging Face token) instead of `--expose-public`.
  - **HF Router billing & spend:** Shows your live Hugging Face credits balance (`HfApi.get_credits()`), per-reply estimated USD cost (from `router.huggingface.co/v1/models` input/output rates), chat/total tracked Router spend, and a **Billing** shortcut (`https://huggingface.co/settings/billing`).
  - **HF Job cost:** Shows GPU flavor rates (`t4-small` $0.40/h, `l4x1` $0.80/h, `a10g-small` $1.00/h, `l40sx1` $1.80/h, `a100-large` $2.50/h, `h200` $5.00/h), live elapsed runtime, estimated session cost, and a **Stop Job** button (`cancel_job`) plus `--timeout` guard.
- **Responsive Chat UI:**
  - Shows your message immediately with a live thinking indicator (`pendingTurn`) while waiting for Nemotron's reply, surviving background job status polling.
- **Workspace Directory Access & Tools:**
  - **Automatic Antigravity workspace detection:** A plugin lifecycle hook (`hooks.json` + `hooks/sync_workspace.py`) plus MCP `roots/list` automatically detects your currently opened Antigravity folder and syncs it into the **Workspace** bar (use **Sync** in the bar or toggle auto-sync in **Settings**).
  - You can also configure extra **Allowed Workspace Directories** in **Settings** (`+ Dir`), or seed directories on startup via `--allow-dir /path:ro` / `--allow-dir /path:rw` or `NEMOTRON_ALLOWED_DIRS` (comma-separated).
  - Manually added directories start **read-only (`RO`)** by default with strict path containment and symlink checks; auto-detected open folders default to `RW` (configurable in **Settings**) with write approval enabled.
  - **Read tools** (`list_dir`, `read_file`, `grep_search`) and **Write tools** (`edit_file`, `write_file` on `RW` directories) run in a bounded agentic loop, with atomic writes and a color-coded inline **Approve & Continue / Reject** diff gate before any write hits disk (enabled by default).
  - **Sensitive-file protection:** Blocks reading, searching, or attaching `.env`, private keys (`*.pem`, `*.key`, `id_rsa*`), and credential files by default (while keeping `.env.example` readable; configurable in **Settings**).
  - **Attach files** directly from allowed directories via the composer's **Attach** picker.
- **Agent integration:**
  - Exposes `open_nemotron_chat`, `ask_nemotron`, `start_nemotron_job`, `nemotron_job_status`, and `stop_nemotron_job` to the main Antigravity conversation, plus **Send to Antigravity** directly from the chat panel when opened in a conversation side pane.

## Token Setup

The MCP server reads your token from:
1. `HF_TOKEN` environment variable (if set), or
2. Your local Hugging Face CLI login token (`~/.cache/huggingface/token` via `huggingface_hub.get_token()`).

No raw token is ever written to `state.json` or returned in tool outputs.

## License

MIT License — see [LICENSE](LICENSE).
