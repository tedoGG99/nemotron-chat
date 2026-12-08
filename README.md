# Nemotron Chat Plugin

Global Antigravity plugin and interactive MCP App for chatting with **NVIDIA Nemotron** inside Antigravity (side pane or full-page sidebar tab) across all workspaces.

## Installation

```bash
git clone https://github.com/<your-username>/nemotron-chat.git \
  ~/.gemini/config/plugins/nemotron-chat
pip install -r ~/.gemini/config/plugins/nemotron-chat/requirements.txt
hf auth login
```

Antigravity automatically discovers any plugin under `~/.gemini/config/plugins/` that contains `plugin.json`. The bundled UI (`dist/app.html`) is included; if you modify `ui/src/`, rebuild it with `cd ui && npm install && npm run build`.

## Features

- **Two backends in one UI:**
  - **HF Router (`https://router.huggingface.co/v1`)**: Serverless pay-per-token chat using your Hugging Face token (`HF_TOKEN` or `~/.cache/huggingface/token`) and HF PRO monthly credits. Default model: `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`.
  - **HF GPU Job (`hf jobs run`)**: Launches and attaches to a `llama.cpp` server (`https://<job_id>--8080.hf.jobs/v1`) mounting your configured Hugging Face model repo (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` by default) and your Hugging Face bucket (`username/bucket-name` set in **Settings**).
- **Cost & security controls:**
  - Defaults to private `--expose 8080` (authenticated by your Hugging Face token) instead of `--expose-public`.
  - Shows GPU flavor rates (`t4-small` $0.40/h, `l4x1` $0.80/h, `a10g-small` $1.00/h, `l40sx1` $1.80/h, `a100-large` $2.50/h, `h200` $5.00/h), live elapsed runtime, estimated session cost, and a **Stop Job** button (`cancel_job`) plus `--timeout` guard.
- **Agent integration:**
  - Exposes `open_nemotron_chat`, `ask_nemotron`, `start_nemotron_job`, `nemotron_job_status`, and `stop_nemotron_job` to the main Antigravity conversation, plus **Send to Antigravity** directly from the chat panel when opened in a conversation side pane.

## Token Setup

The MCP server reads your token from:
1. `HF_TOKEN` environment variable (if set), or
2. Your local Hugging Face CLI login token (`~/.cache/huggingface/token` via `huggingface_hub.get_token()`).

No raw token is ever written to `state.json` or returned in tool outputs.

## License

MIT License — see [LICENSE](LICENSE).
