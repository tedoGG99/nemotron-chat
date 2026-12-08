#!/usr/bin/env python3
"""Global Antigravity MCP server and MCP App backend for chatting with NVIDIA Nemotron."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

import httpx
from huggingface_hub import HfApi, Volume, get_token
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

APP_URI = "ui://nemotron-chat/app.html"
ROUTER_BASE_URL = "https://router.huggingface.co/v1"

FLAVOR_RATES: dict[str, float] = {
    "t4-small": 0.40,
    "t4-medium": 0.60,
    "l4x1": 0.80,
    "a10g-small": 1.00,
    "a10g-large": 1.50,
    "l40sx1": 1.80,
    "a100-large": 2.50,
    "h200": 5.00,
}

ROUTER_MODEL_PRESETS: list[dict[str, str]] = [
    {"id": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "label": "NVIDIA Nemotron 3 Ultra (550B / 55B)"},
    {"id": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", "label": "NVIDIA Nemotron 3.5 Super VL (120B / 12B)"},
    {"id": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "label": "NVIDIA Nemotron 3.5 Lightning (30B / 3B)"},
    {"id": "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8", "label": "NVIDIA Nemotron 3 Super (120B / 12B FP8)"},
    {"id": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "label": "NVIDIA Nemotron 3 Nano (30B / 3B)"},
]

APP_AND_MODEL_META: dict[str, Any] = {"ui": {"visibility": ["model", "app"]}}
APP_ONLY_META: dict[str, Any] = {"ui": {"visibility": ["app"]}}
ENTRYPOINTS_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Nemotron Chat"},
            {"type": "global", "title": "Nemotron Chat"},
        ]
    },
}

DEFAULT_JOB_CONFIG: dict[str, Any] = {
    "flavor": "l4x1",
    "timeout": "2h",
    "exposePublic": False,
    "image": "ghcr.io/ggml-org/llama.cpp:full-cuda13-b11459",
    "modelRepo": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
    "bucket": "",
    "command": ["/bin/sh", "/bucket/code/serve.sh"],
}

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

_STATE_LOCK = RLock()
_DATA_DIR = Path.home() / ".gemini" / "config" / "plugins" / "nemotron-chat" / "data"


def _log(msg: str) -> None:
    print(f"[nemotron-chat] {msg}", file=sys.stderr, flush=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def resolve_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    try:
        tok = get_token()
        return tok.strip() if tok and tok.strip() else None
    except Exception:
        return None


def _new_conversation(title: str = "New Chat", system_prompt: str = "") -> dict[str, Any]:
    now = _now_iso()
    return {
        "id": uuid.uuid4().hex[:12],
        "title": title,
        "createdAt": now,
        "updatedAt": now,
        "systemPrompt": system_prompt,
        "messages": [],
    }


def _default_state() -> dict[str, Any]:
    first = _new_conversation()
    return {
        "mode": "router",
        "routerModel": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
        "temperature": 0.6,
        "maxTokens": 4096,
        "jobConfig": dict(DEFAULT_JOB_CONFIG),
        "activeJob": None,
        "activeConversationId": first["id"],
        "conversations": [first],
        "routerModels": list(ROUTER_MODEL_PRESETS),
    }


def _state_path() -> Path:
    return _DATA_DIR / "state.json"


def load_state() -> dict[str, Any]:
    with _STATE_LOCK:
        path = _state_path()
        if not path.exists():
            state = _default_state()
            save_state(state)
            return state
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            _log(f"Failed to read state.json ({exc}); resetting cleanly")
            state = _default_state()
            save_state(state)
            return state

        base = _default_state()
        merged_job = dict(DEFAULT_JOB_CONFIG)
        if isinstance(raw.get("jobConfig"), dict):
            merged_job.update(raw["jobConfig"])
        base["mode"] = raw.get("mode") if raw.get("mode") in ("router", "job") else "router"
        base["routerModel"] = raw.get("routerModel") or base["routerModel"]
        base["temperature"] = float(raw.get("temperature", base["temperature"]))
        base["maxTokens"] = int(raw.get("maxTokens", base["maxTokens"]))
        base["jobConfig"] = merged_job
        base["activeJob"] = raw.get("activeJob") if isinstance(raw.get("activeJob"), dict) else None
        convs = raw.get("conversations")
        if isinstance(convs, list) and convs:
            base["conversations"] = convs
            active_id = raw.get("activeConversationId")
            if any(c.get("id") == active_id for c in convs):
                base["activeConversationId"] = active_id
            else:
                base["activeConversationId"] = convs[0]["id"]
        if isinstance(raw.get("routerModels"), list) and raw["routerModels"]:
            base["routerModels"] = raw["routerModels"]
        return base


def save_state(state: dict[str, Any]) -> None:
    with _STATE_LOCK:
        _DATA_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(_DATA_DIR, 0o700)
        except OSError:
            pass
        target = _state_path()
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, target)


def _get_conversation(state: dict[str, Any], conv_id: str | None) -> dict[str, Any]:
    convs = state.get("conversations", [])
    if conv_id:
        for conv in convs:
            if conv.get("id") == conv_id:
                return conv
    active_id = state.get("activeConversationId")
    for conv in convs:
        if conv.get("id") == active_id:
            return conv
    if not convs:
        fresh = _new_conversation()
        convs.append(fresh)
        state["conversations"] = convs
        state["activeConversationId"] = fresh["id"]
        return fresh
    state["activeConversationId"] = convs[0]["id"]
    return convs[0]


def _job_url_from_info(info: Any) -> str:
    urls = getattr(info.status, "expose_urls", None) or []
    for url in urls:
        if isinstance(url, str) and "8080" in url:
            return url.rstrip("/")
    if urls and isinstance(urls[0], str):
        return urls[0].rstrip("/")
    return f"https://{info.id}--8080.hf.jobs"


def _stage_str(info: Any) -> str:
    stage = getattr(info.status, "stage", "UNKNOWN")
    return str(getattr(stage, "value", stage))


def _flavor_str(info: Any, fallback: str) -> str:
    flavor = getattr(info, "flavor", None)
    if flavor is None:
        return fallback
    return str(getattr(flavor, "value", flavor))


def _enrich_job(job: dict[str, Any] | None) -> dict[str, Any] | None:
    if not job:
        return None
    out = dict(job)
    flavor = out.get("flavor") or "l4x1"
    rate = FLAVOR_RATES.get(flavor, 0.0)
    out["ratePerHour"] = rate
    running_secs = out.get("runningSecs")
    if running_secs is None and out.get("stage") == "RUNNING":
        started = _parse_iso(out.get("startedAt") or out.get("createdAt"))
        if started:
            running_secs = max(0, int((datetime.now(timezone.utc) - started).total_seconds()))
    if running_secs is None:
        running_secs = 0
    out["runningSecs"] = running_secs
    out["elapsedMinutes"] = round(running_secs / 60.0, 1)
    out["estimatedCostUsd"] = round((running_secs / 3600.0) * rate, 4)
    return out


async def _probe_job_health(url: str, token: str | None) -> bool:
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    base = url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.5), follow_redirects=True) as client:
            resp = await client.get(f"{base}/health", headers=headers)
            if resp.status_code == 200:
                return True
            if resp.status_code == 404:
                models_resp = await client.get(f"{base}/v1/models", headers=headers)
                return models_resp.status_code == 200
            return False
    except Exception:
        return False


def _format_job_record(info: Any, fallback_config: dict[str, Any], expose_public: bool, ready: bool) -> dict[str, Any]:
    created_at = getattr(info, "created_at", None)
    started_at = getattr(info, "started_at", None)
    durations = getattr(info, "durations", None)
    running_secs = getattr(durations, "running_secs", None) if durations else None
    stage = _stage_str(info)
    flavor = _flavor_str(info, fallback_config.get("flavor", "l4x1"))
    model_repo = fallback_config.get("modelRepo", DEFAULT_JOB_CONFIG["modelRepo"])
    vols = getattr(info, "volumes", None) or []
    for vol in vols:
        if getattr(vol, "type", None) == "model" and getattr(vol, "source", None):
            model_repo = vol.source
            break
    return {
        "id": info.id,
        "url": _job_url_from_info(info),
        "flavor": flavor,
        "timeout": fallback_config.get("timeout", "2h"),
        "exposePublic": bool(getattr(info, "expose_public", None)) if getattr(info, "expose_public", None) is not None else expose_public,
        "modelRepo": model_repo,
        "stage": stage,
        "ready": ready,
        "message": getattr(info.status, "message", None),
        "createdAt": created_at.isoformat().replace("+00:00", "Z") if isinstance(created_at, datetime) else None,
        "startedAt": started_at.isoformat().replace("+00:00", "Z") if isinstance(started_at, datetime) else None,
        "runningSecs": running_secs,
    }


async def _refresh_jobs(state: dict[str, Any], target_job_id: str | None = None, include_running_list: bool = True) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    token = resolve_token()
    running_list: list[dict[str, Any]] = []
    if not token:
        return _enrich_job(state.get("activeJob")), running_list

    api = HfApi(token=token)
    active = state.get("activeJob")
    job_id = target_job_id or (active.get("id") if isinstance(active, dict) else None)
    fallback_cfg = state.get("jobConfig", DEFAULT_JOB_CONFIG)
    expose_public = bool(fallback_cfg.get("exposePublic", False))

    if include_running_list:
        try:
            jobs = await asyncio.to_thread(lambda: list(api.list_jobs(status=["RUNNING", "SCHEDULING"])))
            for j in jobs[:10]:
                running_list.append(_enrich_job(_format_job_record(j, fallback_cfg, bool(getattr(j, "expose_public", None)), False)))
        except Exception as exc:
            _log(f"list_jobs warning: {exc}")

    if not job_id:
        return None, running_list

    try:
        info = await asyncio.to_thread(api.inspect_job, job_id=job_id)
        stage = _stage_str(info)
        url = _job_url_from_info(info)
        ready = False
        if stage == "RUNNING":
            ready = await _probe_job_health(url, token)
        record = _format_job_record(
            info,
            fallback_cfg,
            active.get("exposePublic", expose_public) if isinstance(active, dict) else expose_public,
            ready,
        )
        state["activeJob"] = record
        save_state(state)
        return _enrich_job(record), running_list
    except Exception as exc:
        _log(f"inspect_job warning for {job_id}: {exc}")
        return _enrich_job(active), running_list


def _state_payload(state: dict[str, Any], *, running_jobs: list[dict[str, Any]] | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    active_conv = _get_conversation(state, state.get("activeConversationId"))
    conv_summaries = [
        {
            "id": c["id"],
            "title": c.get("title") or "Chat",
            "updatedAt": c.get("updatedAt"),
            "messageCount": len(c.get("messages", [])),
            "systemPrompt": c.get("systemPrompt", ""),
        }
        for c in state.get("conversations", [])
    ]
    payload: dict[str, Any] = {
        "hfTokenPresent": resolve_token() is not None,
        "mode": state.get("mode", "router"),
        "routerModel": state.get("routerModel", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"),
        "temperature": state.get("temperature", 0.6),
        "maxTokens": state.get("maxTokens", 4096),
        "jobConfig": state.get("jobConfig", dict(DEFAULT_JOB_CONFIG)),
        "activeJob": _enrich_job(state.get("activeJob")),
        "flavorRates": FLAVOR_RATES,
        "routerModels": state.get("routerModels", list(ROUTER_MODEL_PRESETS)),
        "conversations": conv_summaries,
        "activeConversationId": active_conv["id"],
        "activeConversation": active_conv,
    }
    if running_jobs is not None:
        payload["runningJobs"] = running_jobs
    if extra:
        payload.update(extra)
    return payload


def _result(summary: str, payload: dict[str, Any], *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=summary)],
        structuredContent=payload,
        isError=is_error,
    )


def _split_think(text: str, explicit_reasoning: str | None) -> tuple[str, str | None]:
    parts: list[str] = []
    if explicit_reasoning and explicit_reasoning.strip():
        parts.append(explicit_reasoning.strip())
    matches = THINK_RE.findall(text or "")
    for m in matches:
        if m.strip():
            parts.append(m.strip())
    cleaned = THINK_RE.sub("", text or "").strip()
    reasoning = "\n\n".join(parts).strip() if parts else None
    return cleaned, reasoning


def _trim_title(prompt: str) -> str:
    single = " ".join(prompt.split())
    return single[:44] + "..." if len(single) > 47 else (single or "New Chat")


async def _run_completion(
    state: dict[str, Any],
    conv: dict[str, Any],
    user_text: str,
    *,
    mode: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    token = resolve_token()
    effective_mode = mode if mode in ("router", "job") else state.get("mode", "router")
    temp = float(state.get("temperature", 0.6) if temperature is None else temperature)
    max_tok = int(state.get("maxTokens", 4096) if max_tokens is None else max_tokens)

    if system_prompt is not None:
        conv["systemPrompt"] = system_prompt

    if effective_mode == "router":
        if not token:
            return state, None, "No Hugging Face token found. Set HF_TOKEN or run `hf auth login`."
        target_model = (model or state.get("routerModel") or "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16").strip()
        endpoint = f"{ROUTER_BASE_URL}/chat/completions"
    else:
        job = state.get("activeJob")
        if not job or not job.get("url"):
            return state, None, "No active HF Job is attached. Start an HF Job (or attach a running Job ID) first."
        if job.get("stage") in ("CANCELED", "COMPLETED", "ERROR", "DELETED"):
            return state, None, f"HF Job {job.get('id')} is {job.get('stage')}. Start a new HF Job first."
        if not token and not job.get("exposePublic"):
            return state, None, "No Hugging Face token found for authenticating to your private HF Job (`--expose 8080`)."
        target_model = (model or state.get("jobConfig", {}).get("modelRepo") or "nemotron").strip()
        endpoint = f"{job['url'].rstrip('/')}/v1/chat/completions"

    api_messages: list[dict[str, str]] = []
    sys_msg = (conv.get("systemPrompt") or "").strip()
    if sys_msg:
        api_messages.append({"role": "system", "content": sys_msg})
    for m in conv.get("messages", []):
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            api_messages.append({"role": m["role"], "content": m["content"]})
    api_messages.append({"role": "user", "content": user_text})

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    body = {
        "model": target_model,
        "messages": api_messages,
        "temperature": temp,
        "max_tokens": max_tok,
        "stream": False,
    }

    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=15.0), follow_redirects=True) as client:
            resp = await client.post(endpoint, headers=headers, json=body)
    except httpx.TimeoutException:
        return state, None, f"Timed out waiting for response from {effective_mode} ({endpoint})."
    except Exception as exc:
        return state, None, f"Request failed ({type(exc).__name__}): {exc}"

    latency_ms = int((time.monotonic() - t0) * 1000)

    if resp.status_code == 503 and effective_mode == "job":
        return state, None, "HF Job server is still loading Nemotron weights (HTTP 503). Wait a few seconds until status shows READY."
    if resp.status_code >= 400:
        detail = resp.text.strip()
        if len(detail) > 400:
            detail = detail[:400] + "..."
        return state, None, f"Backend returned HTTP {resp.status_code}: {detail}"

    try:
        data = resp.json()
        choice = data["choices"][0]
        msg_obj = choice["message"]
        raw_content = msg_obj.get("content") or ""
        explicit_reasoning = msg_obj.get("reasoning_content") or msg_obj.get("reasoning")
    except Exception as exc:
        return state, None, f"Unexpected response format from backend: {exc}"

    content, reasoning = _split_think(raw_content, explicit_reasoning)
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
    used_model = data.get("model") or target_model

    now = _now_iso()
    user_entry = {
        "id": uuid.uuid4().hex[:10],
        "role": "user",
        "content": user_text,
        "createdAt": now,
    }
    assistant_entry: dict[str, Any] = {
        "id": uuid.uuid4().hex[:10],
        "role": "assistant",
        "content": content,
        "model": used_model,
        "backend": effective_mode,
        "latencyMs": latency_ms,
        "createdAt": _now_iso(),
    }
    if reasoning:
        assistant_entry["reasoning"] = reasoning
    if usage:
        assistant_entry["tokens"] = {
            "prompt": usage.get("prompt_tokens"),
            "completion": usage.get("completion_tokens"),
            "total": usage.get("total_tokens"),
        }

    messages = conv.setdefault("messages", [])
    if not messages and conv.get("title") == "New Chat":
        conv["title"] = _trim_title(user_text)
    messages.append(user_entry)
    messages.append(assistant_entry)
    conv["updatedAt"] = assistant_entry["createdAt"]
    save_state(state)
    return state, assistant_entry, None


mcp = FastMCP("nemotron_chat")


@mcp.resource(
    APP_URI,
    name="Nemotron Chat",
    description="Interactive NVIDIA Nemotron Chat MCP App",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def app_html() -> str:
    override = os.environ.get("NEMOTRON_APP_HTML")
    html_path = Path(override) if override else Path(__file__).resolve().parent / "dist" / "app.html"
    if not html_path.exists():
        return "<!doctype html><html><body><h3>Nemotron Chat UI bundle missing.</h3></body></html>"
    return html_path.read_text(encoding="utf-8")


@mcp.tool(
    name="open_nemotron_chat",
    title="Nemotron Chat",
    description="Open the interactive NVIDIA Nemotron Chat panel (supports HF Router and private HF GPU Jobs).",
    meta=ENTRYPOINTS_META,
)
async def open_nemotron_chat(
    mode: str | None = None,
    model: str | None = None,
) -> CallToolResult:
    state = load_state()
    if mode in ("router", "job"):
        state["mode"] = mode
    if model and model.strip():
        state["routerModel"] = model.strip()
    if mode or model:
        save_state(state)
    active_job, running_jobs = await _refresh_jobs(state, include_running_list=True)
    payload = _state_payload(state, running_jobs=running_jobs)
    summary = (
        f"Nemotron Chat ready (mode={state['mode']}, model={state['routerModel']}, "
        f"hfTokenPresent={payload['hfTokenPresent']}, activeJob={active_job['id'] + ' ' + active_job['stage'] if active_job else 'none'})."
    )
    return _result(summary, payload)


@mcp.tool(
    name="ask_nemotron",
    title="Ask NVIDIA Nemotron",
    description="Send a prompt to NVIDIA Nemotron via HF Router or the running HF GPU Job and return its reply.",
    meta=APP_AND_MODEL_META,
)
async def ask_nemotron(
    prompt: str,
    mode: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    conversation_id: str | None = None,
) -> CallToolResult:
    if not prompt or not prompt.strip():
        return _result("Prompt must not be empty.", _state_payload(load_state()), is_error=True)
    state = load_state()
    conv = _get_conversation(state, conversation_id)
    state["activeConversationId"] = conv["id"]
    state, reply, err = await _run_completion(
        state,
        conv,
        prompt.strip(),
        mode=mode,
        model=model,
        system_prompt=system_prompt,
    )
    if err:
        return _result(err, _state_payload(state), is_error=True)
    assert reply is not None
    return _result(
        reply["content"],
        _state_payload(state, extra={"lastReply": reply}),
    )


@mcp.tool(
    name="start_nemotron_job",
    title="Start Nemotron HF Job",
    description="Launch a Hugging Face GPU Job running NVIDIA Nemotron llama-server on port 8080.",
    meta=APP_AND_MODEL_META,
)
async def start_nemotron_job(
    flavor: str | None = None,
    timeout: str | None = None,
    expose_public: bool | None = None,
    model_repo: str | None = None,
    bucket: str | None = None,
    image: str | None = None,
) -> CallToolResult:
    token = resolve_token()
    state = load_state()
    if not token:
        return _result(
            "No Hugging Face token found. Set HF_TOKEN or run `hf auth login` before starting an HF Job.",
            _state_payload(state),
            is_error=True,
        )

    cfg = dict(state.get("jobConfig", DEFAULT_JOB_CONFIG))
    if flavor and flavor.strip():
        cfg["flavor"] = flavor.strip()
    if timeout and timeout.strip():
        cfg["timeout"] = timeout.strip()
    if expose_public is not None:
        cfg["exposePublic"] = bool(expose_public)
    if model_repo and model_repo.strip():
        cfg["modelRepo"] = model_repo.strip()
    if bucket and bucket.strip():
        cfg["bucket"] = bucket.strip()
    if image and image.strip():
        cfg["image"] = image.strip()

    state["jobConfig"] = cfg
    use_public = bool(cfg.get("exposePublic", False))
    command_list = list(cfg.get("command") or DEFAULT_JOB_CONFIG["command"])
    bucket_name = (cfg.get("bucket") or "").strip()
    if not bucket_name and any("/bucket" in part for part in command_list):
        return _result(
            "No Hugging Face bucket is configured. Open Settings and set Job Bucket (`username/bucket-name`) before starting an HF Job.",
            _state_payload(state),
            is_error=True,
        )

    api = HfApi(token=token)
    volumes = [
        Volume(type="model", source=cfg["modelRepo"], mount_path="/models", read_only=True),
    ]
    if bucket_name:
        volumes.append(Volume(type="bucket", source=bucket_name, mount_path="/bucket", read_only=False))

    try:
        info = await asyncio.to_thread(
            api.run_job,
            image=cfg["image"],
            command=command_list,
            flavor=cfg["flavor"],
            timeout=cfg["timeout"],
            labels={"app": "nemotron-chat"},
            volumes=volumes,
            expose=None if use_public else [8080],
            expose_public=[8080] if use_public else None,
        )
    except Exception as exc:
        return _result(
            f"Failed to start HF Job ({cfg['flavor']}): {exc}",
            _state_payload(state),
            is_error=True,
        )

    record = _format_job_record(info, cfg, use_public, False)
    state["activeJob"] = record
    state["mode"] = "job"
    save_state(state)
    enriched = _enrich_job(record)
    rate = FLAVOR_RATES.get(cfg["flavor"], 0.0)
    summary = (
        f"Started HF Job {info.id} on {cfg['flavor']} (${rate:.2f}/hr, timeout {cfg['timeout']}, "
        f"{'public' if use_public else 'private --expose 8080'}). Stage: {record['stage']}. URL: {record['url']}"
    )
    return _result(summary, _state_payload(state, extra={"activeJob": enriched}))


@mcp.tool(
    name="nemotron_job_status",
    title="Check Nemotron HF Job Status",
    description="Check status, health readiness, elapsed runtime, and estimated cost of the active (or specified) HF Job.",
    meta=APP_AND_MODEL_META,
)
async def nemotron_job_status(job_id: str | None = None) -> CallToolResult:
    state = load_state()
    if job_id and job_id.strip():
        state["activeJob"] = {"id": job_id.strip()}
        save_state(state)
    job, running_jobs = await _refresh_jobs(state, target_job_id=job_id.strip() if job_id else None, include_running_list=True)
    if not job:
        summary = f"No active HF Job. {len(running_jobs)} running/scheduling job(s) found on account."
    else:
        summary = (
            f"HF Job {job['id']} ({job.get('flavor')}, ${job.get('ratePerHour', 0.0):.2f}/hr): "
            f"stage={job.get('stage')}, serverReady={job.get('ready')}, "
            f"elapsed={job.get('elapsedMinutes')} min, estCost=${job.get('estimatedCostUsd', 0.0):.4f}."
        )
    return _result(summary, _state_payload(state, running_jobs=running_jobs))


@mcp.tool(
    name="stop_nemotron_job",
    title="Stop Nemotron HF Job",
    description="Cancel the active (or specified) Hugging Face GPU Job immediately so billing stops.",
    meta=APP_AND_MODEL_META,
)
async def stop_nemotron_job(job_id: str | None = None) -> CallToolResult:
    token = resolve_token()
    state = load_state()
    active = state.get("activeJob")
    target_id = (job_id or (active.get("id") if isinstance(active, dict) else "") or "").strip()
    if not target_id:
        return _result("No active HF Job to stop.", _state_payload(state))
    if not token:
        return _result(
            "No Hugging Face token found. Set HF_TOKEN or run `hf auth login`.",
            _state_payload(state),
            is_error=True,
        )

    api = HfApi(token=token)
    try:
        await asyncio.to_thread(api.cancel_job, job_id=target_id)
    except Exception as exc:
        return _result(
            f"Failed to cancel HF Job {target_id}: {exc}",
            _state_payload(state),
            is_error=True,
        )

    if isinstance(active, dict) and active.get("id") == target_id:
        active["stage"] = "CANCELED"
        active["ready"] = False
        state["activeJob"] = active
    save_state(state)
    job, running_jobs = await _refresh_jobs(state, target_job_id=target_id, include_running_list=True)
    return _result(
        f"Stopped HF Job {target_id} (stage={job.get('stage') if job else 'CANCELED'}).",
        _state_payload(state, running_jobs=running_jobs),
    )


@mcp.tool(
    name="app_get_state",
    description="Return current Nemotron Chat UI state and refresh HF Job status.",
    meta=APP_ONLY_META,
)
async def app_get_state() -> CallToolResult:
    state = load_state()
    _, running_jobs = await _refresh_jobs(state, include_running_list=True)
    return _result("State loaded.", _state_payload(state, running_jobs=running_jobs))


@mcp.tool(
    name="app_send_message",
    description="Send a chat message from the Nemotron Chat UI and return the updated conversation.",
    meta=APP_ONLY_META,
)
async def app_send_message(
    conversation_id: str,
    message: str,
    mode: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> CallToolResult:
    if not message or not message.strip():
        return _result("Message cannot be empty.", _state_payload(load_state()), is_error=True)
    state = load_state()
    conv = _get_conversation(state, conversation_id)
    state["activeConversationId"] = conv["id"]
    state, reply, err = await _run_completion(
        state,
        conv,
        message.strip(),
        mode=mode,
        model=model,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if err:
        return _result(err, _state_payload(state, extra={"error": err}), is_error=True)
    return _result("Reply received.", _state_payload(state, extra={"lastReply": reply}))


@mcp.tool(
    name="app_list_router_models",
    description="Fetch available Nemotron models from Hugging Face Inference Providers router.",
    meta=APP_ONLY_META,
)
async def app_list_router_models() -> CallToolResult:
    state = load_state()
    token = resolve_token()
    models = list(ROUTER_MODEL_PRESETS)
    seen = {m["id"] for m in models}
    warning: str | None = None

    if token:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0)) as client:
                resp = await client.get(
                    f"{ROUTER_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {token}"},
                )
            if resp.status_code == 200:
                items = resp.json().get("data", [])
                discovered: list[dict[str, str]] = []
                for item in items:
                    mid = item.get("id")
                    if not isinstance(mid, str):
                        continue
                    if "nemotron" in mid.lower() or mid.lower().startswith("nvidia/"):
                        if mid not in seen:
                            seen.add(mid)
                        discovered.append({"id": mid, "label": mid})
                preset_rank = {p["id"]: idx for idx, p in enumerate(ROUTER_MODEL_PRESETS)}
                discovered.sort(key=lambda x: (0, preset_rank[x["id"]]) if x["id"] in preset_rank else (1, x["id"]))
                if discovered:
                    models = discovered
            else:
                warning = f"Router /v1/models returned HTTP {resp.status_code}; keeping presets."
        except Exception as exc:
            warning = f"Could not reach HF Router ({exc}); keeping presets."

    state["routerModels"] = models
    save_state(state)
    return _result(
        warning or f"Loaded {len(models)} Nemotron model option(s).",
        _state_payload(state, extra={"warning": warning} if warning else None),
    )


@mcp.tool(
    name="app_manage_conversation",
    description="Create, select, clear, delete, or update system prompt for a Nemotron conversation.",
    meta=APP_ONLY_META,
)
async def app_manage_conversation(
    action: str,
    conversation_id: str | None = None,
    title: str | None = None,
    system_prompt: str | None = None,
) -> CallToolResult:
    state = load_state()
    convs: list[dict[str, Any]] = state.get("conversations", [])

    if action == "new":
        fresh = _new_conversation(title=title or "New Chat", system_prompt=system_prompt or "")
        convs.insert(0, fresh)
        state["conversations"] = convs
        state["activeConversationId"] = fresh["id"]
    elif action == "select":
        conv = _get_conversation(state, conversation_id)
        state["activeConversationId"] = conv["id"]
    elif action == "clear":
        conv = _get_conversation(state, conversation_id)
        conv["messages"] = []
        conv["updatedAt"] = _now_iso()
    elif action == "delete":
        target_id = conversation_id or state.get("activeConversationId")
        convs = [c for c in convs if c.get("id") != target_id]
        if not convs:
            convs = [_new_conversation()]
        state["conversations"] = convs
        if state.get("activeConversationId") == target_id or not any(
            c["id"] == state.get("activeConversationId") for c in convs
        ):
            state["activeConversationId"] = convs[0]["id"]
    elif action == "update_system":
        conv = _get_conversation(state, conversation_id)
        if system_prompt is not None:
            conv["systemPrompt"] = system_prompt
        if title and title.strip():
            conv["title"] = title.strip()
        conv["updatedAt"] = _now_iso()
    else:
        return _result(f"Unknown action: {action}", _state_payload(state), is_error=True)

    save_state(state)
    return _result(f"Conversation action '{action}' applied.", _state_payload(state))


@mcp.tool(
    name="app_update_settings",
    description="Update backend mode, model selection, inference parameters, HF Job config, or attach an existing Job ID.",
    meta=APP_ONLY_META,
)
async def app_update_settings(
    mode: str | None = None,
    router_model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    job_config: dict[str, Any] | None = None,
    attach_job_id: str | None = None,
) -> CallToolResult:
    state = load_state()
    if mode in ("router", "job"):
        state["mode"] = mode
    if router_model and router_model.strip():
        state["routerModel"] = router_model.strip()
    if temperature is not None:
        state["temperature"] = max(0.0, min(2.0, float(temperature)))
    if max_tokens is not None:
        state["maxTokens"] = max(128, min(65536, int(max_tokens)))
    if isinstance(job_config, dict):
        merged = dict(state.get("jobConfig", DEFAULT_JOB_CONFIG))
        for key in ("flavor", "timeout", "image", "modelRepo", "bucket"):
            val = job_config.get(key)
            if isinstance(val, str) and val.strip():
                merged[key] = val.strip()
        if "exposePublic" in job_config:
            merged["exposePublic"] = bool(job_config["exposePublic"])
        state["jobConfig"] = merged

    save_state(state)

    running_jobs: list[dict[str, Any]] | None = None
    if attach_job_id and attach_job_id.strip():
        state["activeJob"] = {"id": attach_job_id.strip()}
        state["mode"] = "job"
        save_state(state)
        _, running_jobs = await _refresh_jobs(state, target_job_id=attach_job_id.strip(), include_running_list=True)

    return _result("Settings updated.", _state_payload(state, running_jobs=running_jobs))


def main() -> None:
    global _DATA_DIR
    parser = argparse.ArgumentParser(description="Nemotron Chat MCP server")
    parser.add_argument(
        "--data-dir",
        default=str(_DATA_DIR),
        help="Persistent data directory for conversations and job state",
    )
    args, _unknown = parser.parse_known_args()
    _DATA_DIR = Path(args.data_dir)
    _log(f"Starting Nemotron Chat MCP server (data_dir={_DATA_DIR})")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
