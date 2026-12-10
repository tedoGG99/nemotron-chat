#!/usr/bin/env python3
"""Global Antigravity MCP server and MCP App backend for chatting with NVIDIA Nemotron."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import fnmatch
import json
import os
import re
import sys
import time
import urllib.parse
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

import httpx
from huggingface_hub import HfApi, Volume, get_token
from mcp.server.fastmcp import Context, FastMCP
from mcp.types import CallToolResult, ClientCapabilities, RootsCapability, TextContent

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

LEGACY_BUCKET_JOB_COMMAND: list[str] = ["/bin/sh", "/bucket/code/serve.sh"]
DEFAULT_ZERO_BUCKET_COMMAND: list[str] = [
    "/bin/sh",
    "-c",
    'MODEL=$(find /models -maxdepth 3 -name "*.gguf" | sort | head -n 1); '
    'if [ -z "$MODEL" ]; then echo "No GGUF model found in /models" >&2; exit 1; fi; '
    'exec llama-server -m "$MODEL" --host 0.0.0.0 --port 8080 --jinja -ngl 99 -c 32768',
]

DEFAULT_JOB_CONFIG: dict[str, Any] = {
    "flavor": "l4x1",
    "timeout": "2h",
    "exposePublic": False,
    "image": "ghcr.io/ggml-org/llama.cpp:full-cuda13-b11459",
    "modelRepo": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
    "bucket": "",
    "command": [],
}

DEFAULT_WORKSPACE_CONFIG: dict[str, Any] = {
    "allowedDirs": [],
    "activeWorkingDir": "",
    "toolsEnabled": True,
    "requireWriteApproval": True,
    "blockSensitiveFiles": True,
    "autoSyncWorkspace": True,
    "autoWorkspaceWritable": True,
    "lastAutoWorkspace": "",
    "ignoredAutoDirs": [],
    "detectedWorkspaces": [],
}

SENSITIVE_FILE_ALLOW_NAMES: set[str] = {
    ".env.example",
    ".env.sample",
    ".env.template",
    ".env.dist",
}

SENSITIVE_FILE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "*credentials*.json",
    "*service-account*.json",
    "*service_account*.json",
)

SKIP_DIRS: set[str] = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    "target",
    ".next",
}

MAX_READ_LINES = 400
MAX_READ_BYTES = 32_768
MAX_READ_FILE_BYTES = 8 * 1024 * 1024
MAX_EDIT_SOURCE_BYTES = 2 * 1024 * 1024
MAX_ATTACH_BYTES = 24_576
MAX_WRITE_BYTES = 256_000
MAX_LIST_ENTRIES = 200
MAX_GREP_MATCHES = 80
MAX_TOOL_STEPS = 10
RUNTIME_RECORD_TTL_SECS = 900.0

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

_STATE_LOCK = RLock()
_DATA_DIR = Path.home() / ".gemini" / "config" / "plugins" / "nemotron-chat" / "data"
_SEEDED_ALLOWED_DIRS: list[dict[str, Any]] = []
_PENDING_APPROVALS: dict[str, dict[str, Any]] = {}
_ACTIVE_TURNS: dict[str, dict[str, Any]] = {}
_CREDITS_CACHE: dict[str, Any] = {"data": None, "fetchedAt": 0.0}
CREDITS_CACHE_TTL_SECS = 60.0
CREDITS_ERROR_TTL_SECS = 30.0
_REAL_ASYNC_CLIENT = httpx.AsyncClient
_SHARED_HTTP_CLIENT: httpx.AsyncClient | None = None
_SHARED_HTTP_LOOP_ID: int | None = None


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


def _parse_dir_spec(spec: str) -> dict[str, Any] | None:
    raw = (spec or "").strip()
    if not raw:
        return None
    writable = False
    if raw.endswith(":rw"):
        raw = raw[:-3].strip()
        writable = True
    elif raw.endswith(":ro"):
        raw = raw[:-3].strip()
        writable = False
    if not raw:
        return None
    resolved = Path(raw).expanduser().resolve(strict=False)
    return {"path": str(resolved), "writable": writable}


def _normalize_allowed_dirs(raw_dirs: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_dirs, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_dirs:
        source = "manual"
        if isinstance(item, str):
            parsed = _parse_dir_spec(item)
            if not parsed:
                continue
            norm_path = parsed["path"]
            writable = bool(parsed["writable"])
        elif isinstance(item, dict):
            raw_path = str(item.get("path") or "").strip()
            if not raw_path:
                continue
            norm_path = str(Path(raw_path).expanduser().resolve(strict=False))
            writable = bool(item.get("writable", False))
            if item.get("source") == "auto":
                source = "auto"
        else:
            continue
        if norm_path in seen:
            continue
        seen.add(norm_path)
        entry: dict[str, Any] = {"path": norm_path, "writable": writable}
        if source == "auto":
            entry["source"] = "auto"
        out.append(entry)
    return out


def _normalize_path_list(raw_list: Any) -> list[str]:
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_list:
        if not isinstance(item, str) or not item.strip():
            continue
        norm = str(Path(item.strip()).expanduser().resolve(strict=False))
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _normalize_workspace(raw_ws: Any) -> dict[str, Any]:
    ws: dict[str, Any] = {
        "allowedDirs": [],
        "activeWorkingDir": "",
        "toolsEnabled": True,
        "requireWriteApproval": True,
        "blockSensitiveFiles": True,
        "autoSyncWorkspace": True,
        "autoWorkspaceWritable": True,
        "lastAutoWorkspace": "",
        "ignoredAutoDirs": [],
        "detectedWorkspaces": [],
    }
    if isinstance(raw_ws, dict):
        ws["allowedDirs"] = _normalize_allowed_dirs(raw_ws.get("allowedDirs"))
        ws["activeWorkingDir"] = str(raw_ws.get("activeWorkingDir") or "").strip()
        if "toolsEnabled" in raw_ws:
            ws["toolsEnabled"] = bool(raw_ws["toolsEnabled"])
        if "requireWriteApproval" in raw_ws:
            ws["requireWriteApproval"] = bool(raw_ws["requireWriteApproval"])
        if "blockSensitiveFiles" in raw_ws:
            ws["blockSensitiveFiles"] = bool(raw_ws["blockSensitiveFiles"])
        if "autoSyncWorkspace" in raw_ws:
            ws["autoSyncWorkspace"] = bool(raw_ws["autoSyncWorkspace"])
        if "autoWorkspaceWritable" in raw_ws:
            ws["autoWorkspaceWritable"] = bool(raw_ws["autoWorkspaceWritable"])
        last_auto = str(raw_ws.get("lastAutoWorkspace") or "").strip()
        if last_auto:
            ws["lastAutoWorkspace"] = str(Path(last_auto).expanduser().resolve(strict=False))
        ws["ignoredAutoDirs"] = _normalize_path_list(raw_ws.get("ignoredAutoDirs"))
        ws["detectedWorkspaces"] = _normalize_path_list(raw_ws.get("detectedWorkspaces"))

    existing_paths = {d["path"] for d in ws["allowedDirs"]}
    for seeded in _SEEDED_ALLOWED_DIRS:
        if seeded["path"] not in existing_paths:
            ws["allowedDirs"].append(dict(seeded))
            existing_paths.add(seeded["path"])

    if ws["activeWorkingDir"]:
        active_norm = str(Path(ws["activeWorkingDir"]).expanduser().resolve(strict=False))
        if active_norm in existing_paths:
            ws["activeWorkingDir"] = active_norm
        else:
            ws["activeWorkingDir"] = ""
    return ws


def _detected_workspaces_path() -> Path:
    return _DATA_DIR / "detected_workspaces.json"


def _filter_existing_dirs(paths: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        if not raw or not raw.strip():
            continue
        try:
            resolved = Path(raw.strip()).expanduser().resolve(strict=False)
        except OSError:
            continue
        if not resolved.exists() or not resolved.is_dir():
            continue
        s = str(resolved)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _read_hook_detected_workspaces() -> list[str]:
    path = _detected_workspaces_path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    candidates: list[str] = []
    raw_ws = raw.get("workspacePaths")
    if isinstance(raw_ws, list):
        candidates.extend(str(p) for p in raw_ws if isinstance(p, str))
    if not candidates and isinstance(raw.get("cwd"), str):
        candidates.append(raw["cwd"])
    return _filter_existing_dirs(candidates)


def _file_uri_to_path(uri: str) -> str | None:
    if not uri:
        return None
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "file":
        return None
    path_str = urllib.parse.unquote(parsed.path)
    return path_str or None


async def _fetch_mcp_roots(ctx: Context | None) -> list[str]:
    if ctx is None:
        return []
    try:
        session = getattr(ctx, "session", None)
        if session is None:
            return []
        if not session.check_client_capability(ClientCapabilities(roots=RootsCapability())):
            return []
        result = await asyncio.wait_for(session.list_roots(), timeout=2.0)
        raw_paths: list[str] = []
        for root in getattr(result, "roots", []) or []:
            uri_str = str(getattr(root, "uri", "") or "")
            local_path = _file_uri_to_path(uri_str)
            if local_path:
                raw_paths.append(local_path)
        return _filter_existing_dirs(raw_paths)
    except Exception as exc:
        _log(f"roots/list lookup skipped: {exc}")
        return []


def _sync_detected_workspaces(
    state: dict[str, Any],
    *,
    extra_roots: list[str] | None = None,
    force: bool = False,
) -> bool:
    ws = _normalize_workspace(state.get("workspace"))
    before = json.dumps(ws, sort_keys=True)

    combined = list(extra_roots or []) + _read_hook_detected_workspaces()
    detected = _filter_existing_dirs(combined)
    ws["detectedWorkspaces"] = detected

    if detected and (ws.get("autoSyncWorkspace", True) or force):
        ignored = list(ws.get("ignoredAutoDirs") or [])
        if force:
            detected_set = set(detected)
            ignored = [p for p in ignored if p not in detected_set]
            ws["ignoredAutoDirs"] = ignored

        ignored_set = set(ignored)
        eligible = [p for p in detected if p not in ignored_set]
        existing_paths = {d["path"] for d in ws["allowedDirs"]}
        auto_writable = bool(ws.get("autoWorkspaceWritable", True))

        new_entries: list[dict[str, Any]] = []
        for p in eligible:
            if p not in existing_paths:
                new_entries.append({"path": p, "writable": auto_writable, "source": "auto"})
                existing_paths.add(p)
        if new_entries:
            ws["allowedDirs"] = new_entries + ws["allowedDirs"]

        if eligible:
            primary = eligible[0]
            if force or not ws.get("activeWorkingDir") or ws.get("lastAutoWorkspace") != primary:
                ws["activeWorkingDir"] = primary
                ws["lastAutoWorkspace"] = primary

    normalized = _normalize_workspace(ws)
    state["workspace"] = normalized
    changed = json.dumps(normalized, sort_keys=True) != before
    if changed:
        save_state(state)
    return changed


def _default_state() -> dict[str, Any]:
    first = _new_conversation()
    return {
        "mode": "router",
        "routerModel": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
        "temperature": 0.6,
        "maxTokens": 4096,
        "jobConfig": dict(DEFAULT_JOB_CONFIG),
        "workspace": _normalize_workspace(DEFAULT_WORKSPACE_CONFIG),
        "activeJob": None,
        "activeConversationId": first["id"],
        "conversations": [first],
        "routerModels": list(ROUTER_MODEL_PRESETS),
        "routerPricing": {},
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
        base["workspace"] = _normalize_workspace(raw.get("workspace"))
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
        if isinstance(raw.get("routerPricing"), dict):
            base["routerPricing"] = raw["routerPricing"]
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


def _resolve_job_command(cfg: dict[str, Any]) -> list[str]:
    """Select an HF Job entrypoint command, working with or without a bucket."""
    raw_cmd = cfg.get("command")
    bucket_name = (cfg.get("bucket") or "").strip()
    if isinstance(raw_cmd, list) and raw_cmd and raw_cmd != LEGACY_BUCKET_JOB_COMMAND:
        return [str(part) for part in raw_cmd]
    if bucket_name:
        return list(LEGACY_BUCKET_JOB_COMMAND)
    return list(DEFAULT_ZERO_BUCKET_COMMAND)


def save_conversation_update(
    conv: dict[str, Any],
    *,
    router_pricing: dict[str, Any] | None = None,
    active_job_n_ctx: tuple[str, int] | None = None,
) -> dict[str, Any]:
    """Merge a background conversation/pricing update onto the latest state.json."""
    with _STATE_LOCK:
        latest = load_state()
        if conv.get("id"):
            convs = latest.setdefault("conversations", [])
            replaced = False
            for idx, existing in enumerate(convs):
                if existing.get("id") == conv.get("id"):
                    convs[idx] = conv
                    replaced = True
                    break
            if not replaced:
                convs.append(conv)
        if router_pricing:
            pricing = latest.setdefault("routerPricing", {})
            pricing.update(router_pricing)
        if active_job_n_ctx:
            job_id, n_ctx = active_job_n_ctx
            active_job = latest.get("activeJob")
            if isinstance(active_job, dict) and active_job.get("id") == job_id and n_ctx > 0:
                active_job["nCtx"] = n_ctx
        save_state(latest)
        return latest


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


async def _probe_job_ctx_size(url: str, token: str | None) -> int | None:
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    base = url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(2.5), follow_redirects=True) as client:
            resp = await client.get(f"{base}/props", headers=headers)
            if resp.status_code != 200:
                return None
            data = resp.json()
            if not isinstance(data, dict):
                return None
            dgs = data.get("default_generation_settings")
            raw_ctx = dgs.get("n_ctx") if isinstance(dgs, dict) else None
            if raw_ctx is None:
                raw_ctx = data.get("n_ctx")
            if isinstance(raw_ctx, int) and raw_ctx > 0:
                return raw_ctx
    except Exception:
        return None
    return None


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
        n_ctx: int | None = active.get("nCtx") if isinstance(active, dict) and active.get("id") == info.id else None
        if stage == "RUNNING":
            ready = await _probe_job_health(url, token)
            if ready and not (isinstance(n_ctx, int) and n_ctx > 0):
                n_ctx = await _probe_job_ctx_size(url, token)
        record = _format_job_record(
            info,
            fallback_cfg,
            active.get("exposePublic", expose_public) if isinstance(active, dict) else expose_public,
            ready,
        )
        if isinstance(n_ctx, int) and n_ctx > 0:
            record["nCtx"] = n_ctx
        state["activeJob"] = record
        save_state(state)
        return _enrich_job(record), running_list
    except Exception as exc:
        _log(f"inspect_job warning for {job_id}: {exc}")
        return _enrich_job(active), running_list


def _public_approval(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if not record:
        return None
    return {
        "id": record["id"],
        "conversationId": record["conversationId"],
        "toolName": record["toolName"],
        "targetPath": record["targetPath"],
        "summary": record["summary"],
        "diff": record["diff"],
        "arguments": record["arguments"],
    }


def _find_pending_approval_for_conv(conv_id: str) -> dict[str, Any] | None:
    for record in _PENDING_APPROVALS.values():
        if record.get("conversationId") == conv_id:
            return _public_approval(record)
    return None


def _public_turn(turn: dict[str, Any] | None) -> dict[str, Any] | None:
    if not turn:
        return None
    return {
        "id": turn["id"],
        "conversationId": turn["conversationId"],
        "status": turn["status"],
        "statusText": turn.get("statusText") or "Working...",
        "toolSteps": list(turn.get("toolSteps") or []),
        "elapsedSec": round(max(0.0, time.monotonic() - float(turn.get("startedMono") or time.monotonic())), 1),
        "error": turn.get("error"),
    }


def _find_running_turn_for_conv(conv_id: str) -> dict[str, Any] | None:
    for turn in _ACTIVE_TURNS.values():
        if turn.get("conversationId") == conv_id and turn.get("status") == "running":
            return _public_turn(turn)
    return None


def _cancel_turns_for_conv(conv_id: str) -> None:
    for tid in list(_ACTIVE_TURNS.keys()):
        turn = _ACTIVE_TURNS.get(tid)
        if not turn or turn.get("conversationId") != conv_id:
            continue
        task = turn.get("task")
        if task is not None and not task.done():
            task.cancel()
        turn["status"] = "canceled"
        turn["statusText"] = "Cancelled."
        _ACTIVE_TURNS.pop(tid, None)


def _extract_pricing_from_model_item(item: dict[str, Any]) -> dict[str, Any] | None:
    providers_raw = item.get("providers")
    if not isinstance(providers_raw, list) or not providers_raw:
        return None
    providers_map: dict[str, dict[str, float]] = {}
    default_entry: dict[str, Any] | None = None
    for prov in providers_raw:
        if not isinstance(prov, dict):
            continue
        status = prov.get("status")
        if status and status != "live":
            continue
        pricing = prov.get("pricing")
        if not isinstance(pricing, dict):
            continue
        inp = pricing.get("input")
        out = pricing.get("output")
        if isinstance(inp, bool) or isinstance(out, bool):
            continue
        if not isinstance(inp, (int, float)) or not isinstance(out, (int, float)):
            continue
        prov_name = str(prov.get("provider") or "default").strip() or "default"
        rates = {"inputPer1M": float(inp), "outputPer1M": float(out)}
        providers_map[prov_name] = rates
        if default_entry is None:
            default_entry = {"provider": prov_name, "inputPer1M": rates["inputPer1M"], "outputPer1M": rates["outputPer1M"]}
    if default_entry is None:
        return None
    default_entry["providers"] = providers_map
    return default_entry


def _split_model_provider(model_id: str) -> tuple[str, str]:
    raw = (model_id or "").strip()
    if ":" in raw:
        base, suffix = raw.rsplit(":", 1)
        return base.strip(), suffix.strip()
    return raw, ""


def _lookup_model_pricing(state: dict[str, Any], model_id: str) -> dict[str, Any] | None:
    pricing_map = state.get("routerPricing")
    if not isinstance(pricing_map, dict) or not model_id:
        return None
    base_id, suffix = _split_model_provider(model_id)
    entry = pricing_map.get(base_id) or pricing_map.get(model_id.strip())
    if not isinstance(entry, dict):
        return None
    providers = entry.get("providers")
    if suffix and isinstance(providers, dict) and isinstance(providers.get(suffix), dict):
        p = providers[suffix]
        return {
            "provider": suffix,
            "inputPer1M": float(p["inputPer1M"]),
            "outputPer1M": float(p["outputPer1M"]),
        }
    inp = entry.get("inputPer1M")
    out = entry.get("outputPer1M")
    if isinstance(inp, (int, float)) and isinstance(out, (int, float)):
        return {
            "provider": str(entry.get("provider") or "default"),
            "inputPer1M": float(inp),
            "outputPer1M": float(out),
        }
    return None


def _estimate_router_cost(state: dict[str, Any], model_id: str, usage: dict[str, Any] | None) -> float | None:
    if not isinstance(usage, dict):
        return None
    prompt_tok = usage.get("prompt")
    comp_tok = usage.get("completion")
    if prompt_tok is None and comp_tok is None:
        return None
    pricing = _lookup_model_pricing(state, model_id)
    if not pricing:
        return None
    p_cnt = int(prompt_tok) if isinstance(prompt_tok, int) else 0
    c_cnt = int(comp_tok) if isinstance(comp_tok, int) else 0
    cost = (p_cnt / 1_000_000.0) * pricing["inputPer1M"] + (c_cnt / 1_000_000.0) * pricing["outputPer1M"]
    return round(cost, 6)


async def _ensure_router_pricing(state: dict[str, Any], model_id: str) -> None:
    if _lookup_model_pricing(state, model_id) is not None:
        return
    token = resolve_token()
    if not token:
        return
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(4.0)) as client:
            resp = await client.get(
                f"{ROUTER_BASE_URL}/models",
                headers={"Authorization": f"Bearer {token}"},
            )
        if resp.status_code != 200:
            return
        items = resp.json().get("data", [])
        pricing_map = dict(state.get("routerPricing") or {})
        base_id, _ = _split_model_provider(model_id)
        updated = False
        for item in items:
            if not isinstance(item, dict):
                continue
            mid = item.get("id")
            if not isinstance(mid, str):
                continue
            if mid == base_id or "nemotron" in mid.lower() or mid.lower().startswith("nvidia/"):
                parsed = _extract_pricing_from_model_item(item)
                if parsed:
                    pricing_map[mid] = parsed
                    updated = True
        if updated:
            state["routerPricing"] = pricing_map
            save_state(state)
    except Exception:
        return


async def _fetch_hf_credits(force: bool = False) -> dict[str, Any] | None:
    token = resolve_token()
    if not token:
        _CREDITS_CACHE["data"] = None
        _CREDITS_CACHE["fetchedAt"] = 0.0
        return None

    now_mono = time.monotonic()
    cached = _CREDITS_CACHE.get("data")
    fetched_at = float(_CREDITS_CACHE.get("fetchedAt") or 0.0)
    if not force and isinstance(cached, dict):
        ttl = CREDITS_CACHE_TTL_SECS if cached.get("available") else CREDITS_ERROR_TTL_SECS
        if now_mono - fetched_at < ttl:
            return cached

    try:
        info = await asyncio.to_thread(lambda: HfApi(token=token).get_credits())
        balances_out: list[dict[str, Any]] = []
        for b in getattr(info, "balances", None) or []:
            exp = getattr(b, "expires_at", None)
            balances_out.append({
                "type": str(getattr(b, "type", "included")),
                "balanceUsd": round(float(getattr(b, "balance_usd", 0.0)), 4),
                "name": getattr(b, "name", None),
                "expiresAt": exp.isoformat().replace("+00:00", "Z") if isinstance(exp, datetime) else None,
            })
        result: dict[str, Any] = {
            "available": True,
            "balanceUsd": round(float(getattr(info, "balance_usd", 0.0)), 4),
            "billingMode": str(getattr(info, "billing_mode", "prepaid")),
            "balances": balances_out,
            "updatedAt": _now_iso(),
            "error": None,
        }
    except Exception as exc:
        err_str = str(exc)
        if "401" in err_str or "403" in err_str or "scope" in err_str.lower() or "permission" in err_str.lower():
            msg = "Enable Billing > Read billing usage permission on your HF token to show live credits."
        else:
            msg = f"Could not fetch HF credits ({type(exc).__name__})."
        result = {
            "available": False,
            "updatedAt": _now_iso(),
            "error": msg,
        }

    _CREDITS_CACHE["data"] = result
    _CREDITS_CACHE["fetchedAt"] = now_mono
    return result


def _compute_router_spend(state: dict[str, Any], active_conv: dict[str, Any]) -> dict[str, Any]:
    conv_cost = 0.0
    conv_tokens = 0
    total_cost = 0.0
    total_tokens = 0

    for conv in state.get("conversations", []):
        is_active = conv.get("id") == active_conv.get("id")
        for m in conv.get("messages", []):
            if m.get("role") != "assistant" or m.get("backend") != "router":
                continue
            cost = m.get("estimatedCostUsd")
            if cost is None and isinstance(m.get("tokens"), dict) and m.get("model"):
                cost = _estimate_router_cost(state, str(m["model"]), m["tokens"])
            if isinstance(cost, (int, float)):
                total_cost += float(cost)
                if is_active:
                    conv_cost += float(cost)
            toks = m.get("tokens")
            if isinstance(toks, dict) and isinstance(toks.get("total"), int):
                total_tokens += int(toks["total"])
                if is_active:
                    conv_tokens += int(toks["total"])

    return {
        "conversationCostUsd": round(conv_cost, 6),
        "conversationTokens": conv_tokens,
        "totalTrackedCostUsd": round(total_cost, 6),
        "totalTrackedTokens": total_tokens,
        "activeModelPricing": _lookup_model_pricing(state, str(state.get("routerModel") or "")),
    }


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
        "workspace": state.get("workspace", _normalize_workspace(DEFAULT_WORKSPACE_CONFIG)),
        "pendingApproval": _find_pending_approval_for_conv(active_conv["id"]),
        "activeTurn": _find_running_turn_for_conv(active_conv["id"]),
        "activeJob": _enrich_job(state.get("activeJob")),
        "hfBilling": _CREDITS_CACHE.get("data"),
        "routerSpend": _compute_router_spend(state, active_conv),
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


def _is_sensitive_file(path: Path) -> bool:
    name = path.name.lower()
    if not name or name in SENSITIVE_FILE_ALLOW_NAMES:
        return False
    return any(fnmatch.fnmatch(name, pat) for pat in SENSITIVE_FILE_PATTERNS)


def _atomic_write_text(target: Path, content: str) -> None:
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(content, encoding="utf-8")
        if target.exists():
            try:
                os.chmod(tmp, target.stat().st_mode & 0o777)
            except OSError:
                pass
        os.replace(tmp, target)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _resolve_allowed_path(
    raw_path: str,
    allowed_dirs: list[dict[str, Any]],
    active_dir: str = "",
    *,
    require_write: bool = False,
    block_sensitive: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Resolve a path and enforce strict containment within configured allowedDirs."""
    if not allowed_dirs:
        raise PermissionError("No allowed directories are configured. Add one in Workspace Settings.")

    raw = (raw_path or "").strip() or "."
    expanded = Path(raw).expanduser()
    if not expanded.is_absolute():
        if active_dir and active_dir.strip():
            base = Path(active_dir.strip()).expanduser()
        elif len(allowed_dirs) == 1:
            base = Path(allowed_dirs[0]["path"]).expanduser()
        else:
            raise PermissionError("Relative path requires an active working directory to be selected.")
        candidate = base / expanded
    else:
        candidate = expanded

    target = candidate.resolve(strict=False)

    matched_entry: dict[str, Any] | None = None
    best_depth = -1
    for entry in allowed_dirs:
        root = Path(entry["path"]).expanduser().resolve(strict=False)
        if target == root or root in target.parents:
            depth = len(root.parts)
            if depth > best_depth:
                best_depth = depth
                matched_entry = entry

    if matched_entry is None:
        raise PermissionError(f"Access denied: '{target}' is outside allowed directories.")
    if require_write and not matched_entry.get("writable", False):
        raise PermissionError(f"Write denied: '{matched_entry['path']}' is read-only.")
    if block_sensitive and _is_sensitive_file(target) and not target.is_dir():
        raise PermissionError(
            f"Access blocked: '{target.name}' looks like a sensitive file (disable 'Block sensitive files' in Settings to allow)."
        )
    return target, matched_entry


def _is_within_allowed(path: Path, allowed_dirs: list[dict[str, Any]]) -> bool:
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        return False
    for entry in allowed_dirs:
        root = Path(entry["path"]).expanduser().resolve(strict=False)
        if resolved == root or root in resolved.parents:
            return True
    return False


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def _tool_list_dir(args: dict[str, Any], allowed_dirs: list[dict[str, Any]], active_dir: str) -> dict[str, Any]:
    raw_path = str(args.get("path") or ".")
    max_depth = max(1, min(4, int(args.get("max_depth", 2) or 2)))
    target, _ = _resolve_allowed_path(raw_path, allowed_dirs, active_dir, require_write=False)
    if not target.exists():
        raise FileNotFoundError(f"Directory does not exist: {target}")
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {target}")

    entries: list[str] = []
    truncated = False

    def _walk(cur: Path, depth: int, prefix: str) -> None:
        nonlocal truncated
        if truncated or depth > max_depth:
            return
        try:
            children = list(os.scandir(cur))
        except OSError:
            return
        dirs = sorted(
            (c for c in children if c.is_dir(follow_symlinks=False) and c.name not in SKIP_DIRS),
            key=lambda c: c.name.lower(),
        )
        files = sorted(
            (c for c in children if not c.is_dir(follow_symlinks=False)),
            key=lambda c: c.name.lower(),
        )
        for d in dirs:
            if len(entries) >= MAX_LIST_ENTRIES:
                truncated = True
                return
            rel = f"{prefix}{d.name}/"
            entries.append(rel)
            if depth < max_depth:
                _walk(Path(d.path), depth + 1, rel)
        for f in files:
            if len(entries) >= MAX_LIST_ENTRIES:
                truncated = True
                return
            if f.is_symlink() and not _is_within_allowed(Path(f.path), allowed_dirs):
                continue
            try:
                size = f.stat(follow_symlinks=False).st_size
            except OSError:
                size = 0
            entries.append(f"{prefix}{f.name} ({size} B)")

    _walk(target, 1, "")
    body = "\n".join(entries) if entries else "(empty directory)"
    if truncated:
        body += f"\n... (truncated at {MAX_LIST_ENTRIES} entries)"
    return {
        "ok": True,
        "summary": f"Listed {len(entries)} item(s) in {target.name or str(target)}",
        "content": f"Directory: {target}\n{body}",
    }


def _tool_read_file(
    args: dict[str, Any],
    allowed_dirs: list[dict[str, Any]],
    active_dir: str,
    *,
    max_bytes: int = MAX_READ_BYTES,
    default_span: int = 200,
    block_sensitive: bool = True,
) -> dict[str, Any]:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        raise ValueError("path is required")
    start_line = max(1, int(args.get("start_line", 1) or 1))
    requested_end = args.get("end_line")
    end_line = int(requested_end) if requested_end is not None else start_line + max(1, default_span) - 1
    if end_line < start_line:
        end_line = start_line
    end_line = min(end_line, start_line + MAX_READ_LINES - 1)

    target, _ = _resolve_allowed_path(
        raw_path, allowed_dirs, active_dir, require_write=False, block_sensitive=block_sensitive
    )
    if not target.exists():
        raise FileNotFoundError(f"File does not exist: {target}")
    if not target.is_file():
        raise IsADirectoryError(f"Path is not a file: {target}")

    file_size = target.stat().st_size
    if file_size > MAX_READ_FILE_BYTES:
        raise ValueError(
            f"File is too large to read ({file_size} bytes > {MAX_READ_FILE_BYTES} byte limit): {target}"
        )

    with target.open("rb") as fb:
        head = fb.read(2048)
    if _is_binary_bytes(head):
        raise ValueError(f"Cannot read binary file: {target}")

    selected: list[str] = []
    byte_count = 0
    byte_truncated = False
    actual_end = start_line - 1
    total_lines = 0
    read_cap = max(1024, min(MAX_READ_BYTES, max_bytes))

    with target.open("r", encoding="utf-8", errors="replace") as ft:
        for lineno, raw_line in enumerate(ft, start=1):
            total_lines = lineno
            if lineno < start_line:
                continue
            if lineno <= end_line and not byte_truncated:
                line_text = raw_line.rstrip("\r\n")
                formatted = f"{lineno}: {line_text}"
                added = len(formatted.encode("utf-8")) + 1
                if byte_count + added > read_cap and selected:
                    byte_truncated = True
                    continue
                selected.append(formatted)
                byte_count += added
                actual_end = lineno

    if total_lines == 0:
        return {
            "ok": True,
            "summary": f"Read empty file {target.name}",
            "content": f"File: {target} (0 lines, empty)",
        }

    if start_line > total_lines:
        return {
            "ok": True,
            "summary": f"Read {target.name} (beyond EOF)",
            "content": f"File: {target} has only {total_lines} line(s); requested start_line={start_line}.",
        }

    header = f"File: {target} (lines {start_line}-{actual_end} of {total_lines})"
    if byte_truncated or actual_end < total_lines:
        header += f" [more lines remain: {actual_end + 1}-{total_lines}]"
    return {
        "ok": True,
        "summary": f"Read {target.name} L{start_line}-{actual_end}",
        "content": header + "\n" + "\n".join(selected),
    }


def _tool_grep_search(
    args: dict[str, Any],
    allowed_dirs: list[dict[str, Any]],
    active_dir: str,
    *,
    block_sensitive: bool = True,
) -> dict[str, Any]:
    query = str(args.get("query") or "")
    if not query:
        raise ValueError("query is required")
    raw_path = str(args.get("path") or ".")
    glob_pat = args.get("glob")
    glob_str = str(glob_pat).strip() if isinstance(glob_pat, str) and glob_pat.strip() else None
    case_sensitive = bool(args.get("case_sensitive", False))
    is_regex = bool(args.get("is_regex", False))

    target, _ = _resolve_allowed_path(
        raw_path, allowed_dirs, active_dir, require_write=False, block_sensitive=block_sensitive
    )
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")

    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        pattern = re.compile(query if is_regex else re.escape(query), flags)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern: {exc}") from exc

    matches: list[str] = []
    truncated = False

    def _search_file(file_path: Path, rel_label: str) -> None:
        nonlocal truncated
        if truncated:
            return
        if block_sensitive and _is_sensitive_file(file_path):
            return
        if glob_str and not (
            fnmatch.fnmatch(file_path.name, glob_str) or fnmatch.fnmatch(rel_label, glob_str)
        ):
            return
        try:
            if file_path.stat().st_size > 1_048_576:
                return
            sample = file_path.read_bytes()
        except OSError:
            return
        if _is_binary_bytes(sample[:2048]):
            return
        for lineno, line in enumerate(sample.decode("utf-8", errors="replace").splitlines(), start=1):
            if pattern.search(line):
                snippet = line if len(line) <= 240 else line[:240] + "..."
                matches.append(f"{rel_label}:{lineno}: {snippet}")
                if len(matches) >= MAX_GREP_MATCHES:
                    truncated = True
                    return

    if target.is_file():
        _search_file(target, target.name)
    else:
        for root_str, dirnames, filenames in os.walk(target, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            root_path = Path(root_str)
            for fname in sorted(filenames):
                if truncated:
                    break
                fpath = root_path / fname
                if fpath.is_symlink() and not _is_within_allowed(fpath, allowed_dirs):
                    continue
                try:
                    rel = str(fpath.relative_to(target))
                except ValueError:
                    rel = fname
                _search_file(fpath, rel)
            if truncated:
                break

    body = "\n".join(matches) if matches else "No matches found."
    if truncated:
        body += f"\n... (truncated at {MAX_GREP_MATCHES} matches)"
    return {
        "ok": True,
        "summary": f"Found {len(matches)} match(es) for '{query[:32]}'",
        "content": f"Search root: {target}\n{body}",
    }


def _truncate_diff(diff_text: str, max_lines: int = 200, max_bytes: int = 16_384) -> str:
    lines = diff_text.splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more lines omitted)"]
    joined = "\n".join(lines)
    encoded = joined.encode("utf-8")
    if len(encoded) > max_bytes:
        joined = encoded[:max_bytes].decode("utf-8", errors="ignore") + "\n... (preview truncated)"
    return joined


def _prepare_edit_text(
    target: Path,
    old_text: str,
    new_text: str,
    replace_all: bool,
) -> tuple[str, str, int]:
    if not target.exists():
        raise FileNotFoundError(f"File does not exist: {target}")
    if not target.is_file():
        raise IsADirectoryError(f"Path is not a file: {target}")
    file_size = target.stat().st_size
    if file_size > MAX_EDIT_SOURCE_BYTES:
        raise ValueError(
            f"File is too large to edit ({file_size} bytes > {MAX_EDIT_SOURCE_BYTES} byte limit): {target}"
        )
    raw_bytes = target.read_bytes()
    if _is_binary_bytes(raw_bytes[:2048]):
        raise ValueError(f"Cannot edit binary file: {target}")
    original = raw_bytes.decode("utf-8")
    count = original.count(old_text)
    if count == 0:
        raise ValueError("old_text not found in file.")
    if count > 1 and not replace_all:
        raise ValueError(f"old_text matched {count} times; provide more surrounding context or set replace_all=true.")
    updated = original.replace(old_text, new_text) if replace_all else original.replace(old_text, new_text, 1)
    if len(updated.encode("utf-8")) > MAX_WRITE_BYTES:
        raise ValueError(f"Resulting file exceeds {MAX_WRITE_BYTES} byte limit.")
    return original, updated, count


def _tool_write_file(
    args: dict[str, Any],
    allowed_dirs: list[dict[str, Any]],
    active_dir: str,
    *,
    block_sensitive: bool = True,
) -> dict[str, Any]:
    raw_path = str(args.get("path") or "").strip()
    content = args.get("content")
    if not raw_path:
        raise ValueError("path is required")
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    encoded = content.encode("utf-8")
    if len(encoded) > MAX_WRITE_BYTES:
        raise ValueError(f"content exceeds {MAX_WRITE_BYTES} byte limit")

    target, _ = _resolve_allowed_path(
        raw_path, allowed_dirs, active_dir, require_write=True, block_sensitive=block_sensitive
    )
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Target path is a directory: {target}")
    _resolve_allowed_path(
        str(target.parent), allowed_dirs, active_dir, require_write=True, block_sensitive=block_sensitive
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(target, content)
    return {
        "ok": True,
        "summary": f"Wrote {len(encoded)} bytes to {target.name}",
        "content": f"Successfully wrote {len(encoded)} bytes to {target}.",
    }


def _tool_edit_file(
    args: dict[str, Any],
    allowed_dirs: list[dict[str, Any]],
    active_dir: str,
    *,
    block_sensitive: bool = True,
) -> dict[str, Any]:
    raw_path = str(args.get("path") or "").strip()
    old_text = args.get("old_text")
    new_text = args.get("new_text")
    replace_all = bool(args.get("replace_all", False))
    if not raw_path:
        raise ValueError("path is required")
    if not isinstance(old_text, str) or old_text == "":
        raise ValueError("old_text must be a non-empty string")
    if not isinstance(new_text, str):
        raise ValueError("new_text must be a string")

    target, _ = _resolve_allowed_path(
        raw_path, allowed_dirs, active_dir, require_write=True, block_sensitive=block_sensitive
    )
    _, updated, count = _prepare_edit_text(target, old_text, new_text, replace_all)
    _atomic_write_text(target, updated)
    return {
        "ok": True,
        "summary": f"Edited {target.name} ({count if replace_all else 1} replacement(s))",
        "content": f"Successfully edited {target} ({count if replace_all else 1} replacement(s)).",
    }


def _build_write_preview(
    fn_name: str,
    fn_args: dict[str, Any],
    allowed_dirs: list[dict[str, Any]],
    active_dir: str,
    *,
    block_sensitive: bool = True,
) -> dict[str, str]:
    raw_path = str(fn_args.get("path") or "").strip()
    if not raw_path:
        raise ValueError("path is required")
    target, _ = _resolve_allowed_path(
        raw_path, allowed_dirs, active_dir, require_write=True, block_sensitive=block_sensitive
    )

    if fn_name == "write_file":
        content = fn_args.get("content")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
            raise ValueError(f"content exceeds {MAX_WRITE_BYTES} byte limit")
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Target path is a directory: {target}")
        _resolve_allowed_path(
            str(target.parent), allowed_dirs, active_dir, require_write=True, block_sensitive=block_sensitive
        )

        if target.exists():
            if target.stat().st_size > MAX_EDIT_SOURCE_BYTES:
                diff = f"(Overwriting large existing file {target}, {target.stat().st_size} bytes -> {len(content.encode('utf-8'))} bytes)"
            else:
                raw_old = target.read_bytes()
                if _is_binary_bytes(raw_old[:2048]):
                    diff = f"(Overwriting existing binary file {target}, {len(content.encode('utf-8'))} bytes)"
                else:
                    old_lines = raw_old.decode("utf-8", errors="replace").splitlines(keepends=True)
                    new_lines = content.splitlines(keepends=True)
                    diff = "".join(
                        difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{target.name}", tofile=f"b/{target.name}")
                    ) or "(No content changes)"
            summary = f"Overwrite {target.name} ({len(content.encode('utf-8'))} bytes)"
        else:
            preview_lines = [f"+ {line}" for line in content.splitlines()[:120]]
            diff = f"--- /dev/null\n+++ b/{target.name}\n" + "\n".join(preview_lines)
            summary = f"Create {target.name} ({len(content.encode('utf-8'))} bytes)"
        return {"targetPath": str(target), "summary": summary, "diff": _truncate_diff(diff)}

    if fn_name == "edit_file":
        old_text = fn_args.get("old_text")
        new_text = fn_args.get("new_text")
        replace_all = bool(fn_args.get("replace_all", False))
        if not isinstance(old_text, str) or old_text == "":
            raise ValueError("old_text must be a non-empty string")
        if not isinstance(new_text, str):
            raise ValueError("new_text must be a string")
        original, updated, count = _prepare_edit_text(target, old_text, new_text, replace_all)
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{target.name}",
                tofile=f"b/{target.name}",
            )
        ) or "(No diff)"
        applied = count if replace_all else 1
        return {
            "targetPath": str(target),
            "summary": f"Edit {target.name} ({applied} replacement(s))",
            "diff": _truncate_diff(diff),
        }

    raise ValueError(f"Unsupported write tool: {fn_name}")


def _tool_output_budget(effective_mode: str, n_ctx: int | None) -> int:
    if isinstance(n_ctx, int) and n_ctx > 0 and n_ctx <= 16384:
        return max(2_400, min(6_000, int(n_ctx * 0.75)))
    if effective_mode == "job":
        return 6_000
    return 24_000


def _truncate_tool_output(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    suffix = "\n... [truncated to fit context window; use read_file with narrower start_line/end_line or grep_search]"
    keep = max(200, max_chars - len(suffix))
    head = text[:keep]
    nl = head.rfind("\n")
    if nl > len(head) // 2:
        head = head[:nl]
    return head + suffix


def _execute_workspace_tool(
    fn_name: str,
    fn_args: dict[str, Any],
    allowed_dirs: list[dict[str, Any]],
    active_dir: str,
    *,
    max_output_chars: int | None = None,
    block_sensitive: bool = True,
) -> dict[str, Any]:
    try:
        if fn_name == "list_dir":
            res = _tool_list_dir(fn_args, allowed_dirs, active_dir)
        elif fn_name == "read_file":
            if max_output_chars is not None:
                res = _tool_read_file(
                    fn_args,
                    allowed_dirs,
                    active_dir,
                    max_bytes=min(MAX_READ_BYTES, max_output_chars),
                    default_span=100 if max_output_chars <= 8_000 else 200,
                    block_sensitive=block_sensitive,
                )
            else:
                res = _tool_read_file(fn_args, allowed_dirs, active_dir, block_sensitive=block_sensitive)
        elif fn_name == "grep_search":
            res = _tool_grep_search(fn_args, allowed_dirs, active_dir, block_sensitive=block_sensitive)
        elif fn_name == "write_file":
            res = _tool_write_file(fn_args, allowed_dirs, active_dir, block_sensitive=block_sensitive)
        elif fn_name == "edit_file":
            res = _tool_edit_file(fn_args, allowed_dirs, active_dir, block_sensitive=block_sensitive)
        else:
            return {"ok": False, "summary": f"Unknown tool: {fn_name}", "content": f"Error: Unknown tool '{fn_name}'."}
        if max_output_chars is not None and isinstance(res.get("content"), str):
            res["content"] = _truncate_tool_output(res["content"], max_output_chars)
        return res
    except Exception as exc:
        return {"ok": False, "summary": f"{fn_name} failed: {exc}", "content": f"Error: {exc}"}


def _build_workspace_tools(allowed_dirs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not allowed_dirs:
        return []
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List files and subdirectories inside an allowed workspace directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path (absolute or relative to active working directory). Defaults to '.'."},
                        "max_depth": {"type": "integer", "description": "Maximum traversal depth (1-4). Defaults to 2."},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file with line numbers inside an allowed workspace directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path (absolute or relative to active working directory)."},
                        "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                        "end_line": {"type": "integer", "description": "1-based inclusive end line (default start_line + 199)."},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search text or regex patterns across files in an allowed workspace directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search substring or regular expression."},
                        "path": {"type": "string", "description": "Directory or file path to search (default '.')."},
                        "glob": {"type": "string", "description": "Optional filename/path glob filter, e.g. '*.py'."},
                        "case_sensitive": {"type": "boolean", "description": "Case-sensitive search (default false)."},
                        "is_regex": {"type": "boolean", "description": "Interpret query as regex (default false)."},
                    },
                    "required": ["query"],
                },
            },
        },
    ]

    if any(d.get("writable", False) for d in allowed_dirs):
        tools.extend([
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace exact text inside a writable file in an allowed directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "File path to edit."},
                            "old_text": {"type": "string", "description": "Exact existing text to replace."},
                            "new_text": {"type": "string", "description": "Replacement text."},
                            "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
                        },
                        "required": ["path", "old_text", "new_text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file in a writable allowed directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Destination file path."},
                            "content": {"type": "string", "description": "Full file contents."},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
        ])
    return tools


def _workspace_system_note(workspace: dict[str, Any]) -> str:
    allowed = workspace.get("allowedDirs") or []
    if not allowed or not workspace.get("toolsEnabled", True):
        return ""
    lines = ["IMPORTANT: You have direct local filesystem access through the provided workspace tools. Never claim you cannot access local files—use list_dir, read_file, or grep_search immediately. Allowed directories:"]
    for d in allowed:
        mode_tag = "read-write" if d.get("writable") else "read-only"
        lines.append(f"- {d['path']} ({mode_tag})")
    active_dir = (workspace.get("activeWorkingDir") or "").strip()
    if active_dir:
        lines.append(f"Active working directory: {active_dir}")
    if any(d.get("writable") for d in allowed):
        lines.append("For files in read-write directories, you can also use edit_file or write_file when asked to make changes.")
    return "\n".join(lines)


def _load_attached_files(
    attached_files: list[str] | None,
    allowed_dirs: list[dict[str, Any]],
    active_dir: str,
    *,
    block_sensitive: bool = True,
) -> tuple[list[dict[str, str]], str]:
    if not attached_files:
        return [], ""
    metas: list[dict[str, str]] = []
    blocks: list[str] = []
    seen: set[str] = set()
    for raw in attached_files:
        raw_str = str(raw or "").strip()
        if not raw_str:
            continue
        target, _ = _resolve_allowed_path(
            raw_str, allowed_dirs, active_dir, require_write=False, block_sensitive=block_sensitive
        )
        resolved_str = str(target)
        if resolved_str in seen:
            continue
        seen.add(resolved_str)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Attached file not found: {target}")
        with target.open("rb") as fb:
            raw_bytes = fb.read(MAX_ATTACH_BYTES + 1)
        if _is_binary_bytes(raw_bytes[:2048]):
            raise ValueError(f"Attached file is binary and cannot be included: {target}")
        truncated = len(raw_bytes) > MAX_ATTACH_BYTES
        snippet = raw_bytes[:MAX_ATTACH_BYTES].decode("utf-8", errors="replace")
        if truncated:
            snippet += f"\n... (truncated at {MAX_ATTACH_BYTES} bytes)"
        metas.append({"path": resolved_str, "name": target.name})
        blocks.append(f'<attached_file path="{resolved_str}">\n{snippet}\n</attached_file>')
    return metas, "\n\n".join(blocks)


def _get_shared_http_client() -> httpx.AsyncClient:
    """Return a reusable AsyncClient bound to the active asyncio event loop."""
    global _SHARED_HTTP_CLIENT, _SHARED_HTTP_LOOP_ID
    loop_id = id(asyncio.get_running_loop())
    if _SHARED_HTTP_CLIENT is None or _SHARED_HTTP_CLIENT.is_closed or _SHARED_HTTP_LOOP_ID != loop_id:
        _SHARED_HTTP_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(180.0, connect=15.0),
            follow_redirects=True,
        )
        _SHARED_HTTP_LOOP_ID = loop_id
    return _SHARED_HTTP_CLIENT


async def _post_chat_completion(
    endpoint: str,
    headers: dict[str, str],
    body: dict[str, Any],
    effective_mode: str,
) -> tuple[dict[str, Any] | None, str | None, int | None]:
    try:
        if httpx.AsyncClient is not _REAL_ASYNC_CLIENT:
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=15.0), follow_redirects=True) as client:
                resp = await client.post(endpoint, headers=headers, json=body)
        else:
            client = _get_shared_http_client()
            resp = await client.post(endpoint, headers=headers, json=body)
    except httpx.TimeoutException:
        return None, f"Timed out waiting for response from {effective_mode} ({endpoint}).", None
    except Exception as exc:
        return None, f"Request failed ({type(exc).__name__}): {exc}", None

    if resp.status_code == 503 and effective_mode == "job":
        return None, "HF Job server is still loading Nemotron weights (HTTP 503). Wait a few seconds until status shows READY.", 503
    if resp.status_code >= 400:
        detail = resp.text.strip()
        if len(detail) > 400:
            detail = detail[:400] + "..."
        return None, f"Backend returned HTTP {resp.status_code}: {detail}", resp.status_code

    try:
        data = resp.json()
        _ = data["choices"][0]["message"]
    except Exception as exc:
        return None, f"Unexpected response format from backend: {exc}", resp.status_code
    return data, None, resp.status_code


def _accumulate_usage(acc: dict[str, int], usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    for src, dst in (("prompt_tokens", "prompt"), ("completion_tokens", "completion"), ("total_tokens", "total")):
        val = usage.get(src)
        if isinstance(val, int):
            acc[dst] = acc.get(dst, 0) + val


def _clear_pending_approvals_for_conv(conv_id: str) -> None:
    to_delete = [aid for aid, rec in _PENDING_APPROVALS.items() if rec.get("conversationId") == conv_id]
    for aid in to_delete:
        _PENDING_APPROVALS.pop(aid, None)


def _prune_stale_runtime_records(
    now_mono: float | None = None,
    ttl_secs: float = RUNTIME_RECORD_TTL_SECS,
) -> None:
    now = time.monotonic() if now_mono is None else now_mono
    stale_approvals = [
        aid
        for aid, rec in list(_PENDING_APPROVALS.items())
        if (now - float(rec.get("createdMono") or now)) > ttl_secs
    ]
    for aid in stale_approvals:
        _PENDING_APPROVALS.pop(aid, None)

    stale_turns = [
        tid
        for tid, rec in list(_ACTIVE_TURNS.items())
        if rec.get("status") != "running" and (now - float(rec.get("finishedMono") or rec.get("startedMono") or now)) > ttl_secs
    ]
    for tid in stale_turns:
        _ACTIVE_TURNS.pop(tid, None)


def _parse_context_overflow(err_text: str) -> tuple[bool, int | None, int | None]:
    if not err_text:
        return False, None, None
    lower = err_text.lower()
    markers = (
        "exceed_context_error",
        "exceeds the available context size",
        "context_length_exceeded",
        "maximum context length",
    )
    matched = any(m in lower for m in markers) or ("n_ctx" in lower and "n_prompt_tokens" in lower)
    if not matched:
        return False, None, None

    n_prompt: int | None = None
    n_ctx: int | None = None
    json_match = re.search(r"\{.*\}", err_text, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, dict):
                err_obj = parsed.get("error") if isinstance(parsed.get("error"), dict) else parsed
                if isinstance(err_obj.get("n_prompt_tokens"), int):
                    n_prompt = err_obj["n_prompt_tokens"]
                if isinstance(err_obj.get("n_ctx"), int) and err_obj["n_ctx"] > 0:
                    n_ctx = err_obj["n_ctx"]
        except Exception:
            pass

    if n_prompt is None:
        m_p = re.search(r'"?n_prompt_tokens"?\s*:\s*(\d+)', err_text)
        if m_p:
            n_prompt = int(m_p.group(1))
    if n_ctx is None:
        m_c = re.search(r'"?n_ctx"?\s*:\s*(\d+)', err_text)
        if m_c and int(m_c.group(1)) > 0:
            n_ctx = int(m_c.group(1))
    return True, n_prompt, n_ctx


def _estimate_messages_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
    chars = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            chars += len(content)
        tool_calls = m.get("tool_calls")
        if tool_calls:
            chars += len(json.dumps(tool_calls))
        chars += 16
    if tools:
        chars += len(json.dumps(tools))
    return max(1, int(chars / 3.4))


def _trim_api_messages(
    api_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    target_tokens: int,
    turn_start_idx: int,
) -> tuple[bool, int]:
    changed = False
    cur_turn_idx = max(0, min(turn_start_idx, len(api_messages)))
    history_start = 1 if (api_messages and api_messages[0].get("role") == "system") else 0

    # Phase 1: Drop oldest prior conversation turns while keeping the current turn intact.
    while _estimate_messages_tokens(api_messages, tools) > target_tokens and cur_turn_idx > history_start:
        api_messages.pop(history_start)
        cur_turn_idx -= 1
        changed = True
        if cur_turn_idx > history_start and api_messages[history_start].get("role") == "assistant":
            api_messages.pop(history_start)
            cur_turn_idx -= 1

    # Phase 2: Shrink large tool outputs inside the current turn without breaking tool_call pairing.
    if _estimate_messages_tokens(api_messages, tools) > target_tokens:
        suffix = "\n... [earlier tool output trimmed to fit context]"
        tool_indices = [
            idx
            for idx in range(cur_turn_idx, len(api_messages))
            if api_messages[idx].get("role") == "tool" and len(str(api_messages[idx].get("content") or "")) > 600
        ]
        for idx in tool_indices:
            if _estimate_messages_tokens(api_messages, tools) <= target_tokens:
                break
            content = str(api_messages[idx].get("content") or "")
            excess_chars = int((_estimate_messages_tokens(api_messages, tools) - target_tokens) * 3.4) + 120
            new_len = max(600, len(content) - excess_chars)
            if new_len < len(content):
                keep = max(200, new_len - len(suffix))
                api_messages[idx]["content"] = content[:keep] + suffix
                changed = True

    # Phase 3: Trim attached file context in the current user prompt if still over budget.
    if _estimate_messages_tokens(api_messages, tools) > target_tokens and cur_turn_idx < len(api_messages):
        u_content = str(api_messages[cur_turn_idx].get("content") or "")
        if len(u_content) > 1200:
            excess_chars = int((_estimate_messages_tokens(api_messages, tools) - target_tokens) * 3.4) + 120
            keep_chars = max(800, len(u_content) - excess_chars)
            if keep_chars < len(u_content):
                marker = "</attached_file>"
                last_marker = u_content.rfind(marker)
                if last_marker != -1:
                    tail = u_content[last_marker + len(marker) :]
                    head_budget = max(200, keep_chars - len(tail) - 64)
                    api_messages[cur_turn_idx]["content"] = (
                        u_content[:head_budget] + "\n... [attached context trimmed to fit context]\n</attached_file>" + tail
                    )
                else:
                    api_messages[cur_turn_idx]["content"] = u_content[:keep_chars] + "\n... [prompt trimmed to fit context]"
                changed = True

    return changed, cur_turn_idx


def _persist_user_entry_if_needed(conv: dict[str, Any], user_entry: dict[str, Any], user_persisted: bool) -> bool:
    if user_persisted:
        return True
    messages = conv.setdefault("messages", [])
    if not messages and conv.get("title") == "New Chat":
        conv["title"] = _trim_title(user_entry["content"])
    messages.append(user_entry)
    conv["updatedAt"] = user_entry["createdAt"]
    return True


async def _execute_agent_loop(
    state: dict[str, Any],
    conv: dict[str, Any],
    *,
    endpoint: str,
    headers: dict[str, str],
    target_model: str,
    effective_mode: str,
    temp: float,
    max_tok: int,
    api_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    allowed_dirs: list[dict[str, Any]],
    active_dir: str,
    require_write_approval: bool,
    user_entry: dict[str, Any],
    user_persisted: bool,
    tool_steps: list[dict[str, Any]],
    usage_acc: dict[str, int],
    t0: float,
    allow_approval_pause: bool,
    step_start: int = 0,
    tool_warning: str | None = None,
    effective_n_ctx: int | None = None,
    turn_start_idx: int = 0,
    block_sensitive: bool = True,
    progress_cb: Callable[[str, list[dict[str, Any]]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None, dict[str, Any] | None]:
    active_tools = list(tools)
    used_model = target_model
    reasoning_parts: list[str] = []
    max_steps = 6 if effective_mode == "job" else MAX_TOOL_STEPS

    def _report(status_text: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(status_text, tool_steps)
            except Exception:
                pass

    def _build_body(is_final_forced: bool) -> dict[str, Any]:
        req_tools = active_tools if (active_tools and not is_final_forced) else []
        req_max_tok = max_tok
        if isinstance(effective_n_ctx, int) and effective_n_ctx > 0:
            est = _estimate_messages_tokens(api_messages, req_tools)
            headroom = effective_n_ctx - est - 64
            if headroom > 256:
                req_max_tok = max(256, min(max_tok, headroom))
        b: dict[str, Any] = {
            "model": target_model,
            "messages": api_messages,
            "temperature": temp,
            "max_tokens": req_max_tok,
            "stream": False,
        }
        if req_tools:
            b["tools"] = req_tools
            b["tool_choice"] = "auto"
        return b

    for step in range(step_start, max_steps + 1):
        is_final_forced = step >= max_steps
        req_tools = active_tools if (active_tools and not is_final_forced) else []

        if is_final_forced and api_messages and api_messages[-1].get("role") == "tool":
            api_messages.append({
                "role": "user",
                "content": "You have reached the workspace tool step limit. Summarize your findings and answer clearly using the gathered tool results.",
            })

        if isinstance(effective_n_ctx, int) and effective_n_ctx > 0:
            did_trim, turn_start_idx = _trim_api_messages(
                api_messages,
                req_tools,
                max(512, int(effective_n_ctx * 0.80)),
                turn_start_idx,
            )
            if did_trim and not tool_warning:
                tool_warning = f"Trimmed older history/tool output to fit model context limit ({effective_n_ctx} tokens)."

        _report(f"Thinking (step {step + 1}/{max_steps})..." if step > 0 else "Waiting for Nemotron...")
        body = _build_body(is_final_forced)
        data, err, status_code = await _post_chat_completion(endpoint, headers, body, effective_mode)

        if err:
            is_overflow, _err_prompt_tok, err_n_ctx = _parse_context_overflow(err)
            if is_overflow:
                effective_n_ctx = err_n_ctx or effective_n_ctx or 8192
                if effective_mode == "job" and isinstance(state.get("activeJob"), dict):
                    state["activeJob"]["nCtx"] = effective_n_ctx
                    job_id = str(state["activeJob"].get("id") or "")
                    if job_id:
                        save_conversation_update(conv, active_job_n_ctx=(job_id, effective_n_ctx))
                _report(f"Trimming context to fit {effective_n_ctx} tokens...")
                for ratio in (0.72, 0.55):
                    did_trim, turn_start_idx = _trim_api_messages(
                        api_messages,
                        req_tools,
                        max(512, int(effective_n_ctx * ratio)),
                        turn_start_idx,
                    )
                    if did_trim:
                        tool_warning = f"Trimmed older history/tool output to fit model context limit ({effective_n_ctx} tokens)."
                    body = _build_body(is_final_forced)
                    data, err, status_code = await _post_chat_completion(endpoint, headers, body, effective_mode)
                    if not err or not _parse_context_overflow(err)[0]:
                        break
                if err and _parse_context_overflow(err)[0]:
                    err = (
                        f"Request exceeded the model context window ({effective_n_ctx} tokens) even after trimming. "
                        "Start a + New chat, increase `-c` in your HF Job `serve.sh`, or switch to HF Router."
                    )
            elif active_tools and status_code in (400, 422):
                _log(f"Backend rejected tools payload (HTTP {status_code}); retrying without tools.")
                active_tools = []
                tool_warning = "Selected model/provider rejected tool calling; responded without workspace tools."
                body.pop("tools", None)
                body.pop("tool_choice", None)
                data, err, status_code = await _post_chat_completion(endpoint, headers, body, effective_mode)

        if err:
            if user_persisted:
                state = save_conversation_update(conv)
            return state, None, err, None

        assert data is not None
        _accumulate_usage(usage_acc, data.get("usage"))
        used_model = data.get("model") or used_model
        msg_obj = data["choices"][0]["message"]
        raw_content = msg_obj.get("content") or ""
        explicit_reasoning = msg_obj.get("reasoning_content") or msg_obj.get("reasoning")
        cleaned_step, step_reasoning = _split_think(raw_content, explicit_reasoning)
        if step_reasoning:
            reasoning_parts.append(step_reasoning)

        tool_calls = msg_obj.get("tool_calls") if not is_final_forced else None
        if not tool_calls:
            latency_ms = int((time.monotonic() - t0) * 1000)
            user_persisted = _persist_user_entry_if_needed(conv, user_entry, user_persisted)
            assistant_entry: dict[str, Any] = {
                "id": uuid.uuid4().hex[:10],
                "role": "assistant",
                "content": cleaned_step,
                "model": used_model,
                "backend": effective_mode,
                "latencyMs": latency_ms,
                "createdAt": _now_iso(),
            }
            combined_reasoning = "\n\n".join(reasoning_parts).strip()
            if combined_reasoning:
                assistant_entry["reasoning"] = combined_reasoning
            if tool_steps:
                assistant_entry["toolSteps"] = tool_steps
            if tool_warning:
                assistant_entry["toolWarning"] = tool_warning
            if usage_acc:
                assistant_entry["tokens"] = dict(usage_acc)
                if effective_mode == "router":
                    await _ensure_router_pricing(state, used_model)
                    est_cost = _estimate_router_cost(state, used_model, usage_acc)
                    if est_cost is not None:
                        assistant_entry["estimatedCostUsd"] = est_cost
                    _CREDITS_CACHE["fetchedAt"] = 0.0

            conv.setdefault("messages", []).append(assistant_entry)
            conv["updatedAt"] = assistant_entry["createdAt"]
            active_job_ctx = None
            if effective_mode == "job" and isinstance(state.get("activeJob"), dict) and isinstance(effective_n_ctx, int) and effective_n_ctx > 0:
                active_job_ctx = (str(state["activeJob"].get("id") or ""), effective_n_ctx)
            state = save_conversation_update(
                conv,
                router_pricing=state.get("routerPricing") if effective_mode == "router" else None,
                active_job_n_ctx=active_job_ctx,
            )
            return state, assistant_entry, None, None

        api_messages.append({
            "role": "assistant",
            "content": raw_content,
            "tool_calls": tool_calls,
        })

        for idx, tc in enumerate(tool_calls):
            tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
            fn_obj = tc.get("function") or {}
            fn_name = str(fn_obj.get("name") or "")
            raw_args = fn_obj.get("arguments")
            if isinstance(raw_args, dict):
                fn_args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed_args = json.loads(raw_args)
                    fn_args = parsed_args if isinstance(parsed_args, dict) else {}
                except json.JSONDecodeError as exc:
                    err_msg = f"Error: Invalid JSON arguments for {fn_name}: {exc}"
                    tool_steps.append({"tool": fn_name, "ok": False, "summary": f"Invalid args for {fn_name}"})
                    api_messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_msg})
                    continue
            else:
                fn_args = {}

            if fn_name in ("write_file", "edit_file") and require_write_approval:
                try:
                    preview = _build_write_preview(
                        fn_name, fn_args, allowed_dirs, active_dir, block_sensitive=block_sensitive
                    )
                except Exception as exc:
                    err_msg = f"Error: {exc}"
                    tool_steps.append({"tool": fn_name, "ok": False, "summary": f"{fn_name} denied/invalid: {exc}"})
                    api_messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_msg})
                    continue

                if not allow_approval_pause:
                    err_msg = "Write approval is required. Open the Nemotron Chat UI to approve file edits."
                    tool_steps.append({"tool": fn_name, "ok": False, "summary": f"{fn_name} requires UI approval"})
                    api_messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"Error: {err_msg}"})
                    continue

                user_persisted = _persist_user_entry_if_needed(conv, user_entry, user_persisted)
                state = save_conversation_update(conv)
                _clear_pending_approvals_for_conv(conv["id"])
                approval_id = uuid.uuid4().hex[:12]
                approval_record: dict[str, Any] = {
                    "id": approval_id,
                    "createdMono": time.monotonic(),
                    "conversationId": conv["id"],
                    "toolName": fn_name,
                    "toolCallId": tc_id,
                    "targetPath": preview["targetPath"],
                    "summary": preview["summary"],
                    "diff": preview["diff"],
                    "arguments": fn_args,
                    "remainingToolCalls": tool_calls[idx + 1 :],
                    "endpoint": endpoint,
                    "headers": headers,
                    "targetModel": target_model,
                    "effectiveMode": effective_mode,
                    "temp": temp,
                    "maxTok": max_tok,
                    "apiMessages": api_messages,
                    "tools": active_tools,
                    "allowedDirs": allowed_dirs,
                    "activeDir": active_dir,
                    "requireWriteApproval": require_write_approval,
                    "blockSensitiveFiles": block_sensitive,
                    "userEntry": user_entry,
                    "toolSteps": tool_steps,
                    "usageAcc": usage_acc,
                    "t0": t0,
                    "nextStep": step + 1,
                    "toolWarning": tool_warning,
                    "effectiveNCtx": effective_n_ctx,
                    "turnStartIdx": turn_start_idx,
                }
                _PENDING_APPROVALS[approval_id] = approval_record
                return state, None, None, _public_approval(approval_record)

            _report(f"Running {fn_name}...")
            output_cap = _tool_output_budget(effective_mode, effective_n_ctx)
            res = await asyncio.to_thread(
                _execute_workspace_tool,
                fn_name,
                fn_args,
                allowed_dirs,
                active_dir,
                max_output_chars=output_cap,
                block_sensitive=block_sensitive,
            )
            tool_steps.append({
                "tool": fn_name,
                "ok": bool(res.get("ok")),
                "summary": str(res.get("summary") or fn_name),
            })
            _report(str(res.get("summary") or fn_name))
            api_messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": str(res.get("content") or ""),
            })

    return state, None, "Exceeded maximum tool steps without completion.", None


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
    attached_files: list[str] | None = None,
    working_dir: str | None = None,
    allow_approval_pause: bool = True,
    progress_cb: Callable[[str, list[dict[str, Any]]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None, dict[str, Any] | None]:
    token = resolve_token()
    effective_mode = mode if mode in ("router", "job") else state.get("mode", "router")
    temp = float(state.get("temperature", 0.6) if temperature is None else temperature)
    max_tok = int(state.get("maxTokens", 4096) if max_tokens is None else max_tokens)

    if system_prompt is not None:
        conv["systemPrompt"] = system_prompt

    effective_n_ctx: int | None = None
    if effective_mode == "router":
        if not token:
            return state, None, "No Hugging Face token found. Set HF_TOKEN or run `hf auth login`.", None
        target_model = (model or state.get("routerModel") or "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16").strip()
        endpoint = f"{ROUTER_BASE_URL}/chat/completions"
    else:
        job = state.get("activeJob")
        if not job or not job.get("url"):
            return state, None, "No active HF Job is attached. Start an HF Job (or attach a running Job ID) first.", None
        if job.get("stage") in ("CANCELED", "COMPLETED", "ERROR", "DELETED"):
            return state, None, f"HF Job {job.get('id')} is {job.get('stage')}. Start a new HF Job first.", None
        if not token and not job.get("exposePublic"):
            return state, None, "No Hugging Face token found for authenticating to your private HF Job (`--expose 8080`).", None
        target_model = (model or state.get("jobConfig", {}).get("modelRepo") or "nemotron").strip()
        endpoint = f"{job['url'].rstrip('/')}/v1/chat/completions"
        raw_ctx = job.get("nCtx")
        if isinstance(raw_ctx, int) and raw_ctx > 0:
            effective_n_ctx = raw_ctx
        else:
            probed_ctx = await _probe_job_ctx_size(job["url"], token)
            if isinstance(probed_ctx, int) and probed_ctx > 0:
                effective_n_ctx = probed_ctx
                job["nCtx"] = probed_ctx
                job_id = str(job.get("id") or "")
                if job_id:
                    save_conversation_update(conv, active_job_n_ctx=(job_id, probed_ctx))

    ws = dict(state.get("workspace") or _normalize_workspace(DEFAULT_WORKSPACE_CONFIG))
    allowed_dirs: list[dict[str, Any]] = ws.get("allowedDirs") or []
    active_dir = str(ws.get("activeWorkingDir") or "")
    block_sensitive = bool(ws.get("blockSensitiveFiles", True))
    if working_dir and working_dir.strip():
        resolved_wd, _ = _resolve_allowed_path(
            working_dir.strip(), allowed_dirs, active_dir, require_write=False, block_sensitive=block_sensitive
        )
        if not resolved_wd.is_dir():
            return state, None, f"Working directory is not a directory: {resolved_wd}", None
        active_dir = str(resolved_wd)
        ws["activeWorkingDir"] = active_dir

    try:
        attachments_meta, attachments_block = await asyncio.to_thread(
            _load_attached_files, attached_files, allowed_dirs, active_dir, block_sensitive=block_sensitive
        )
    except Exception as exc:
        return state, None, f"Attachment error: {exc}", None

    tools_enabled = bool(ws.get("toolsEnabled", True)) and bool(allowed_dirs)
    tools = _build_workspace_tools(allowed_dirs) if tools_enabled else []
    require_write_approval = bool(ws.get("requireWriteApproval", True))

    api_messages: list[dict[str, Any]] = []
    sys_parts: list[str] = []
    conv_sys = (conv.get("systemPrompt") or "").strip()
    if conv_sys:
        sys_parts.append(conv_sys)
    ws_note = _workspace_system_note(ws) if tools_enabled else ""
    if ws_note:
        sys_parts.append(ws_note)
    if sys_parts:
        api_messages.append({"role": "system", "content": "\n\n".join(sys_parts)})

    for m in conv.get("messages", []):
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            api_messages.append({"role": m["role"], "content": m["content"]})

    model_user_content = f"{attachments_block}\n\n{user_text}" if attachments_block else user_text
    turn_start_idx = len(api_messages)
    api_messages.append({"role": "user", "content": model_user_content})

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    user_entry: dict[str, Any] = {
        "id": uuid.uuid4().hex[:10],
        "role": "user",
        "content": user_text,
        "createdAt": _now_iso(),
    }
    if attachments_meta:
        user_entry["attachments"] = attachments_meta

    return await _execute_agent_loop(
        state,
        conv,
        endpoint=endpoint,
        headers=headers,
        target_model=target_model,
        effective_mode=effective_mode,
        temp=temp,
        max_tok=max_tok,
        api_messages=api_messages,
        tools=tools,
        allowed_dirs=allowed_dirs,
        active_dir=active_dir,
        require_write_approval=require_write_approval,
        user_entry=user_entry,
        user_persisted=False,
        tool_steps=[],
        usage_acc={},
        t0=time.monotonic(),
        allow_approval_pause=allow_approval_pause,
        effective_n_ctx=effective_n_ctx,
        turn_start_idx=turn_start_idx,
        block_sensitive=block_sensitive,
        progress_cb=progress_cb,
    )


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
    workspace_path: str | None = None,
    ctx: Context | None = None,
) -> CallToolResult:
    state = load_state()
    if mode in ("router", "job"):
        state["mode"] = mode
    if model and model.strip():
        state["routerModel"] = model.strip()
    if mode or model:
        save_state(state)

    extra_roots = await _fetch_mcp_roots(ctx)
    if workspace_path and workspace_path.strip():
        extra_roots = _filter_existing_dirs([workspace_path.strip()] + extra_roots)
    _sync_detected_workspaces(state, extra_roots=extra_roots)

    active_job, running_jobs = await _refresh_jobs(state, include_running_list=True)
    await _fetch_hf_credits(force=False)
    await _ensure_router_pricing(state, str(state.get("routerModel") or ""))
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
    working_dir: str | None = None,
    attached_files: list[str] | None = None,
    ctx: Context | None = None,
) -> CallToolResult:
    if not prompt or not prompt.strip():
        return _result("Prompt must not be empty.", _state_payload(load_state()), is_error=True)
    state = load_state()
    extra_roots = await _fetch_mcp_roots(ctx)
    if working_dir and working_dir.strip():
        extra_roots = _filter_existing_dirs([working_dir.strip()] + extra_roots)
    _sync_detected_workspaces(state, extra_roots=extra_roots)

    conv = _get_conversation(state, conversation_id)
    state["activeConversationId"] = conv["id"]
    state, reply, err, _pending = await _run_completion(
        state,
        conv,
        prompt.strip(),
        mode=mode,
        model=model,
        system_prompt=system_prompt,
        working_dir=working_dir,
        attached_files=attached_files,
        allow_approval_pause=False,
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
    command_list = _resolve_job_command(cfg)
    bucket_name = (cfg.get("bucket") or "").strip()
    if not bucket_name and any("/bucket" in part for part in command_list):
        return _result(
            "No Hugging Face bucket is configured for your custom /bucket command. Set Job Bucket in Settings or clear the custom command.",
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
async def app_get_state(ctx: Context | None = None) -> CallToolResult:
    _prune_stale_runtime_records()
    state = load_state()
    extra_roots = await _fetch_mcp_roots(ctx)
    _sync_detected_workspaces(state, extra_roots=extra_roots)
    _, running_jobs = await _refresh_jobs(state, include_running_list=True)
    await _fetch_hf_credits(force=False)
    await _ensure_router_pricing(state, str(state.get("routerModel") or ""))
    return _result("State loaded.", _state_payload(state, running_jobs=running_jobs))


@mcp.tool(
    name="app_refresh_billing",
    description="Refresh Hugging Face credits balance and HF Router model pricing.",
    meta=APP_ONLY_META,
)
async def app_refresh_billing() -> CallToolResult:
    state = load_state()
    billing = await _fetch_hf_credits(force=True)
    await _ensure_router_pricing(state, str(state.get("routerModel") or ""))
    if billing and billing.get("available"):
        summary = f"HF Credits: ${billing['balanceUsd']:.2f} ({billing.get('billingMode', 'prepaid')})."
    elif billing and billing.get("error"):
        summary = str(billing["error"])
    else:
        summary = "No Hugging Face token configured."
    return _result(summary, _state_payload(state))


@mcp.tool(
    name="app_sync_workspace",
    description="Force sync with the currently opened Antigravity workspace folder(s).",
    meta=APP_ONLY_META,
)
async def app_sync_workspace(ctx: Context | None = None) -> CallToolResult:
    state = load_state()
    extra_roots = await _fetch_mcp_roots(ctx)
    _sync_detected_workspaces(state, extra_roots=extra_roots, force=True)
    ws = state.get("workspace") or {}
    active = ws.get("activeWorkingDir") or ""
    detected = ws.get("detectedWorkspaces") or []
    if detected:
        summary = f"Synced open workspace: {active or detected[0]}"
    else:
        summary = "No open Antigravity workspace detected yet (send a message or open a workspace)."
    return _result(summary, _state_payload(state))


@mcp.tool(
    name="app_start_message",
    description="Start a Nemotron chat turn in the background and return a turn ID for polling.",
    meta=APP_ONLY_META,
)
async def app_start_message(
    conversation_id: str,
    message: str,
    mode: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    attached_files: list[str] | None = None,
    ctx: Context | None = None,
) -> CallToolResult:
    if not message or not message.strip():
        return _result("Message cannot be empty.", _state_payload(load_state()), is_error=True)

    _prune_stale_runtime_records()
    state = load_state()
    extra_roots = await _fetch_mcp_roots(ctx)
    _sync_detected_workspaces(state, extra_roots=extra_roots)
    conv = _get_conversation(state, conversation_id)
    state["activeConversationId"] = conv["id"]
    save_state(state)

    _cancel_turns_for_conv(conv["id"])

    turn_id = uuid.uuid4().hex[:12]
    turn: dict[str, Any] = {
        "id": turn_id,
        "conversationId": conv["id"],
        "status": "running",
        "statusText": "Sending to Nemotron...",
        "toolSteps": [],
        "startedMono": time.monotonic(),
        "error": None,
        "task": None,
    }

    def _on_progress(status_text: str, steps: list[dict[str, Any]]) -> None:
        turn["statusText"] = status_text
        turn["toolSteps"] = list(steps)

    async def _bg() -> None:
        try:
            bg_state = load_state()
            bg_conv = _get_conversation(bg_state, conv["id"])
            _st, reply, err, pending = await _run_completion(
                bg_state,
                bg_conv,
                message.strip(),
                mode=mode,
                model=model,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                attached_files=attached_files,
                allow_approval_pause=True,
                progress_cb=_on_progress,
            )
            if err:
                turn["status"] = "error"
                turn["error"] = err
                turn["statusText"] = "Failed"
                turn["finishedMono"] = time.monotonic()
            elif pending:
                turn["status"] = "approval"
                turn["pendingApproval"] = pending
                turn["statusText"] = "Waiting for approval"
                turn["finishedMono"] = time.monotonic()
            else:
                turn["status"] = "done"
                turn["lastReply"] = reply
                turn["statusText"] = "Done"
                turn["finishedMono"] = time.monotonic()
        except asyncio.CancelledError:
            turn["status"] = "canceled"
            turn["statusText"] = "Cancelled."
            turn["finishedMono"] = time.monotonic()
            raise
        except Exception as exc:
            turn["status"] = "error"
            turn["error"] = f"Turn failed ({type(exc).__name__}): {exc}"
            turn["statusText"] = "Failed"
            turn["finishedMono"] = time.monotonic()

    turn["task"] = asyncio.create_task(_bg())
    _ACTIVE_TURNS[turn_id] = turn
    return _result("Turn started.", _state_payload(state, extra={"turn": _public_turn(turn)}))


@mcp.tool(
    name="app_poll_turn",
    description="Poll the progress or final result of an in-flight Nemotron turn.",
    meta=APP_ONLY_META,
)
async def app_poll_turn(turn_id: str) -> CallToolResult:
    _prune_stale_runtime_records()
    turn = _ACTIVE_TURNS.get(turn_id)
    if not turn:
        return _result("Turn not found.", _state_payload(load_state()), is_error=True)

    if turn["status"] == "running":
        return _result(turn.get("statusText") or "Working...", {"turn": _public_turn(turn)})

    _ACTIVE_TURNS.pop(turn_id, None)
    if turn["status"] == "done" and _CREDITS_CACHE.get("fetchedAt") == 0.0:
        await _fetch_hf_credits(force=False)
    state = load_state()
    extra: dict[str, Any] = {"turn": _public_turn(turn)}
    if turn.get("lastReply") is not None:
        extra["lastReply"] = turn["lastReply"]
    if turn.get("pendingApproval") is not None:
        extra["pendingApproval"] = turn["pendingApproval"]
    if turn.get("error"):
        extra["error"] = turn["error"]

    payload = _state_payload(state, extra=extra)
    if turn["status"] == "error":
        return _result(turn.get("error") or "Turn failed.", payload, is_error=True)
    if turn["status"] == "approval":
        return _result("Write approval required.", payload)
    if turn["status"] == "canceled":
        return _result("Turn cancelled.", payload)
    return _result("Reply received.", payload)


@mcp.tool(
    name="app_cancel_turn",
    description="Cancel an in-flight Nemotron turn.",
    meta=APP_ONLY_META,
)
async def app_cancel_turn(turn_id: str) -> CallToolResult:
    turn = _ACTIVE_TURNS.pop(turn_id, None)
    if turn:
        task = turn.get("task")
        if task is not None and not task.done():
            task.cancel()
        turn["status"] = "canceled"
        turn["statusText"] = "Cancelled."
    return _result("Turn cancelled.", _state_payload(load_state()))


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
    attached_files: list[str] | None = None,
    ctx: Context | None = None,
) -> CallToolResult:
    if not message or not message.strip():
        return _result("Message cannot be empty.", _state_payload(load_state()), is_error=True)
    state = load_state()
    extra_roots = await _fetch_mcp_roots(ctx)
    _sync_detected_workspaces(state, extra_roots=extra_roots)
    conv = _get_conversation(state, conversation_id)
    state["activeConversationId"] = conv["id"]
    state, reply, err, pending = await _run_completion(
        state,
        conv,
        message.strip(),
        mode=mode,
        model=model,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        attached_files=attached_files,
        allow_approval_pause=True,
    )
    if err:
        return _result(err, _state_payload(state, extra={"error": err}), is_error=True)
    if pending:
        return _result("Write approval required.", _state_payload(state, extra={"pendingApproval": pending}))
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
                discovered: list[dict[str, Any]] = []
                pricing_map = dict(state.get("routerPricing") or {})
                for item in items:
                    mid = item.get("id")
                    if not isinstance(mid, str):
                        continue
                    if "nemotron" in mid.lower() or mid.lower().startswith("nvidia/"):
                        if mid not in seen:
                            seen.add(mid)
                        parsed_price = _extract_pricing_from_model_item(item)
                        if parsed_price:
                            pricing_map[mid] = parsed_price
                        entry: dict[str, Any] = {"id": mid, "label": mid}
                        if parsed_price:
                            entry["inputPer1M"] = parsed_price["inputPer1M"]
                            entry["outputPer1M"] = parsed_price["outputPer1M"]
                        discovered.append(entry)
                state["routerPricing"] = pricing_map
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
        _clear_pending_approvals_for_conv(conv["id"])
        _cancel_turns_for_conv(conv["id"])
    elif action == "delete":
        target_id = conversation_id or state.get("activeConversationId")
        _clear_pending_approvals_for_conv(str(target_id))
        _cancel_turns_for_conv(str(target_id))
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
    description="Update backend mode, model selection, inference parameters, HF Job config, workspace options, or attach an existing Job ID.",
    meta=APP_ONLY_META,
)
async def app_update_settings(
    mode: str | None = None,
    router_model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    job_config: dict[str, Any] | None = None,
    attach_job_id: str | None = None,
    workspace: dict[str, Any] | None = None,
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
        for key in ("flavor", "timeout", "image", "modelRepo"):
            val = job_config.get(key)
            if isinstance(val, str) and val.strip():
                merged[key] = val.strip()
        if "bucket" in job_config and isinstance(job_config["bucket"], str):
            merged["bucket"] = job_config["bucket"].strip()
        if "exposePublic" in job_config:
            merged["exposePublic"] = bool(job_config["exposePublic"])
        state["jobConfig"] = merged
    if isinstance(workspace, dict):
        cur_ws = dict(state.get("workspace") or _normalize_workspace(DEFAULT_WORKSPACE_CONFIG))
        cur_ws.update(workspace)
        state["workspace"] = _normalize_workspace(cur_ws)

    save_state(state)

    running_jobs: list[dict[str, Any]] | None = None
    if attach_job_id and attach_job_id.strip():
        state["activeJob"] = {"id": attach_job_id.strip()}
        state["mode"] = "job"
        save_state(state)
        _, running_jobs = await _refresh_jobs(state, target_job_id=attach_job_id.strip(), include_running_list=True)

    return _result("Settings updated.", _state_payload(state, running_jobs=running_jobs))


@mcp.tool(
    name="app_manage_workspace",
    description="Manage allowed workspace directories, permissions (read-only vs read-write), active working dir, and tool options.",
    meta=APP_ONLY_META,
)
async def app_manage_workspace(
    action: str,
    path: str | None = None,
    writable: bool | None = None,
    tools_enabled: bool | None = None,
    require_write_approval: bool | None = None,
    auto_sync_workspace: bool | None = None,
    auto_workspace_writable: bool | None = None,
) -> CallToolResult:
    state = load_state()
    ws = _normalize_workspace(state.get("workspace"))
    allowed: list[dict[str, Any]] = list(ws.get("allowedDirs") or [])

    if action == "add_dir":
        raw = (path or "").strip()
        if not raw:
            return _result("Directory path is required.", _state_payload(state), is_error=True)
        resolved = Path(raw).expanduser().resolve(strict=False)
        if not resolved.exists() or not resolved.is_dir():
            return _result(f"Directory does not exist: {resolved}", _state_payload(state), is_error=True)
        resolved_str = str(resolved)
        is_rw = bool(writable) if writable is not None else False
        updated = False
        for entry in allowed:
            if entry["path"] == resolved_str:
                if writable is not None:
                    entry["writable"] = is_rw
                entry.pop("source", None)
                updated = True
                break
        if not updated:
            allowed.append({"path": resolved_str, "writable": is_rw})
        ws["allowedDirs"] = allowed
        ws["ignoredAutoDirs"] = [p for p in (ws.get("ignoredAutoDirs") or []) if p != resolved_str]
        if not ws.get("activeWorkingDir"):
            ws["activeWorkingDir"] = resolved_str

    elif action == "remove_dir":
        raw = (path or "").strip()
        if not raw:
            return _result("Directory path is required.", _state_payload(state), is_error=True)
        resolved_str = str(Path(raw).expanduser().resolve(strict=False))
        ws["allowedDirs"] = [d for d in allowed if d["path"] != resolved_str]
        if resolved_str in (ws.get("detectedWorkspaces") or []):
            ignored = list(ws.get("ignoredAutoDirs") or [])
            if resolved_str not in ignored:
                ignored.append(resolved_str)
            ws["ignoredAutoDirs"] = ignored
        if ws.get("activeWorkingDir") == resolved_str:
            ws["activeWorkingDir"] = ws["allowedDirs"][0]["path"] if ws["allowedDirs"] else ""

    elif action == "toggle_writable":
        raw = (path or "").strip()
        if not raw:
            return _result("Directory path is required.", _state_payload(state), is_error=True)
        resolved_str = str(Path(raw).expanduser().resolve(strict=False))
        found = False
        for entry in allowed:
            if entry["path"] == resolved_str:
                entry["writable"] = bool(writable) if writable is not None else (not bool(entry.get("writable")))
                found = True
                break
        if not found:
            return _result(f"Directory is not in allowed list: {resolved_str}", _state_payload(state), is_error=True)
        ws["allowedDirs"] = allowed

    elif action == "set_active_dir":
        raw = (path or "").strip()
        if not raw:
            ws["activeWorkingDir"] = ""
        else:
            try:
                resolved, _ = _resolve_allowed_path(raw, allowed, "", require_write=False)
            except Exception as exc:
                return _result(str(exc), _state_payload(state), is_error=True)
            if not resolved.exists() or not resolved.is_dir():
                return _result(f"Directory does not exist: {resolved}", _state_payload(state), is_error=True)
            ws["activeWorkingDir"] = str(resolved)

    elif action == "set_options":
        if tools_enabled is not None:
            ws["toolsEnabled"] = bool(tools_enabled)
        if require_write_approval is not None:
            ws["requireWriteApproval"] = bool(require_write_approval)
        if auto_sync_workspace is not None:
            ws["autoSyncWorkspace"] = bool(auto_sync_workspace)
        if auto_workspace_writable is not None:
            ws["autoWorkspaceWritable"] = bool(auto_workspace_writable)
    else:
        return _result(f"Unknown workspace action: {action}", _state_payload(state), is_error=True)

    state["workspace"] = _normalize_workspace(ws)
    save_state(state)
    return _result(f"Workspace action '{action}' applied.", _state_payload(state))


@mcp.tool(
    name="app_browse_dir",
    description="Browse allowed workspace directories and files for attaching context in the UI.",
    meta=APP_ONLY_META,
)
async def app_browse_dir(path: str | None = None, ctx: Context | None = None) -> CallToolResult:
    state = load_state()
    extra_roots = await _fetch_mcp_roots(ctx)
    _sync_detected_workspaces(state, extra_roots=extra_roots)
    ws = _normalize_workspace(state.get("workspace"))
    allowed: list[dict[str, Any]] = ws.get("allowedDirs") or []
    active_dir = str(ws.get("activeWorkingDir") or "")

    raw = (path or "").strip()
    if not raw:
        entries = [
            {
                "name": Path(d["path"]).name or d["path"],
                "path": d["path"],
                "isDir": True,
                "writable": bool(d.get("writable")),
                "exists": Path(d["path"]).is_dir(),
            }
            for d in allowed
        ]
        browse = {
            "currentPath": "",
            "parentPath": "",
            "isRoot": True,
            "entries": entries,
        }
        return _result("Allowed directory roots listed.", _state_payload(state, extra={"browse": browse}))

    try:
        target, _ = _resolve_allowed_path(raw, allowed, active_dir, require_write=False)
    except Exception as exc:
        return _result(str(exc), _state_payload(state), is_error=True)

    if not target.exists() or not target.is_dir():
        return _result(f"Directory does not exist: {target}", _state_payload(state), is_error=True)

    parent_path = str(target.parent) if target.parent != target and _is_within_allowed(target.parent, allowed) else ""
    items: list[dict[str, Any]] = []
    try:
        children = list(os.scandir(target))
    except OSError as exc:
        return _result(f"Failed to list directory: {exc}", _state_payload(state), is_error=True)

    dirs = sorted(
        (c for c in children if c.is_dir(follow_symlinks=False) and c.name not in SKIP_DIRS),
        key=lambda c: c.name.lower(),
    )
    files = sorted(
        (c for c in children if not c.is_dir(follow_symlinks=False)),
        key=lambda c: c.name.lower(),
    )
    for d in dirs:
        if len(items) >= MAX_LIST_ENTRIES:
            break
        items.append({"name": d.name, "path": str(Path(d.path).resolve(strict=False)), "isDir": True})
    for f in files:
        if len(items) >= MAX_LIST_ENTRIES:
            break
        if f.is_symlink() and not _is_within_allowed(Path(f.path), allowed):
            continue
        try:
            size = f.stat(follow_symlinks=False).st_size
        except OSError:
            size = 0
        items.append({
            "name": f.name,
            "path": str(Path(f.path).resolve(strict=False)),
            "isDir": False,
            "size": size,
        })

    browse = {
        "currentPath": str(target),
        "parentPath": parent_path,
        "isRoot": False,
        "entries": items,
    }
    return _result(f"Browsed {target}", _state_payload(state, extra={"browse": browse}))


async def _resume_approval_record(
    record: dict[str, Any],
    approved: bool,
    *,
    progress_cb: Callable[[str, list[dict[str, Any]]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None, dict[str, Any] | None]:
    state = load_state()
    conv = _get_conversation(state, record["conversationId"])
    state["activeConversationId"] = conv["id"]

    allowed_dirs: list[dict[str, Any]] = record["allowedDirs"]
    active_dir: str = record["activeDir"]
    api_messages: list[dict[str, Any]] = record["apiMessages"]
    tool_steps: list[dict[str, Any]] = record["toolSteps"]
    require_write_approval: bool = bool(record["requireWriteApproval"])
    ws_latest = state.get("workspace") or {}
    block_sensitive: bool = bool(record.get("blockSensitiveFiles", ws_latest.get("blockSensitiveFiles", True)))

    def _report(status_text: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(status_text, tool_steps)
            except Exception:
                pass

    if approved:
        _report(f"Applying {record['toolName']}...")
        res = await asyncio.to_thread(
            _execute_workspace_tool,
            record["toolName"],
            record["arguments"],
            allowed_dirs,
            active_dir,
            block_sensitive=block_sensitive,
        )
    else:
        res = {
            "ok": False,
            "summary": f"Rejected {record['toolName']} on {Path(record['targetPath']).name}",
            "content": "User rejected this write operation. Do not retry the same write unless the user asks.",
        }

    tool_steps.append({
        "tool": record["toolName"],
        "ok": bool(res.get("ok")),
        "summary": str(res.get("summary") or record["toolName"]),
    })
    _report(str(res.get("summary") or record["toolName"]))
    api_messages.append({
        "role": "tool",
        "tool_call_id": record["toolCallId"],
        "content": str(res.get("content") or ""),
    })

    remaining: list[dict[str, Any]] = record.get("remainingToolCalls") or []
    for idx, tc in enumerate(remaining):
        tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        fn_obj = tc.get("function") or {}
        fn_name = str(fn_obj.get("name") or "")
        raw_args = fn_obj.get("arguments")
        if isinstance(raw_args, dict):
            fn_args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed_args = json.loads(raw_args)
                fn_args = parsed_args if isinstance(parsed_args, dict) else {}
            except json.JSONDecodeError as exc:
                tool_steps.append({"tool": fn_name, "ok": False, "summary": f"Invalid args for {fn_name}"})
                api_messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"Error: {exc}"})
                continue
        else:
            fn_args = {}

        if fn_name in ("write_file", "edit_file") and require_write_approval:
            try:
                preview = _build_write_preview(
                    fn_name, fn_args, allowed_dirs, active_dir, block_sensitive=block_sensitive
                )
            except Exception as exc:
                tool_steps.append({"tool": fn_name, "ok": False, "summary": f"{fn_name} denied/invalid: {exc}"})
                api_messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"Error: {exc}"})
                continue

            next_id = uuid.uuid4().hex[:12]
            next_record = dict(record)
            next_record.update({
                "id": next_id,
                "createdMono": time.monotonic(),
                "toolName": fn_name,
                "toolCallId": tc_id,
                "targetPath": preview["targetPath"],
                "summary": preview["summary"],
                "diff": preview["diff"],
                "arguments": fn_args,
                "remainingToolCalls": remaining[idx + 1 :],
            })
            _PENDING_APPROVALS[next_id] = next_record
            return state, None, None, _public_approval(next_record)

        _report(f"Running {fn_name}...")
        sub_res = await asyncio.to_thread(
            _execute_workspace_tool,
            fn_name,
            fn_args,
            allowed_dirs,
            active_dir,
            max_output_chars=_tool_output_budget(record["effectiveMode"], record.get("effectiveNCtx")),
            block_sensitive=block_sensitive,
        )
        tool_steps.append({
            "tool": fn_name,
            "ok": bool(sub_res.get("ok")),
            "summary": str(sub_res.get("summary") or fn_name),
        })
        _report(str(sub_res.get("summary") or fn_name))
        api_messages.append({
            "role": "tool",
            "tool_call_id": tc_id,
            "content": str(sub_res.get("content") or ""),
        })

    return await _execute_agent_loop(
        state,
        conv,
        endpoint=record["endpoint"],
        headers=record["headers"],
        target_model=record["targetModel"],
        effective_mode=record["effectiveMode"],
        temp=record["temp"],
        max_tok=record["maxTok"],
        api_messages=api_messages,
        tools=record["tools"],
        allowed_dirs=allowed_dirs,
        active_dir=active_dir,
        require_write_approval=require_write_approval,
        user_entry=record["userEntry"],
        user_persisted=True,
        tool_steps=tool_steps,
        usage_acc=record["usageAcc"],
        t0=record["t0"],
        allow_approval_pause=True,
        step_start=record["nextStep"],
        tool_warning=record.get("toolWarning"),
        effective_n_ctx=record.get("effectiveNCtx"),
        turn_start_idx=int(record.get("turnStartIdx") or 0),
        block_sensitive=block_sensitive,
        progress_cb=progress_cb,
    )


@mcp.tool(
    name="app_start_tool_approval",
    description="Approve or reject a pending write/edit operation asynchronously and return a turn ID for polling.",
    meta=APP_ONLY_META,
)
async def app_start_tool_approval(approval_id: str, approved: bool) -> CallToolResult:
    _prune_stale_runtime_records()
    record = _PENDING_APPROVALS.pop(approval_id, None)
    if not record:
        return _result("Approval request expired or not found.", _state_payload(load_state()), is_error=True)

    state = load_state()
    conv_id = record["conversationId"]
    _cancel_turns_for_conv(conv_id)

    turn_id = uuid.uuid4().hex[:12]
    turn: dict[str, Any] = {
        "id": turn_id,
        "conversationId": conv_id,
        "status": "running",
        "statusText": "Applying change..." if approved else "Notifying Nemotron...",
        "toolSteps": list(record.get("toolSteps") or []),
        "startedMono": time.monotonic(),
        "error": None,
        "task": None,
    }

    def _on_progress(status_text: str, steps: list[dict[str, Any]]) -> None:
        turn["statusText"] = status_text
        turn["toolSteps"] = list(steps)

    async def _bg() -> None:
        try:
            _st, reply, err, pending = await _resume_approval_record(record, approved, progress_cb=_on_progress)
            if err:
                turn["status"] = "error"
                turn["error"] = err
                turn["statusText"] = "Failed"
                turn["finishedMono"] = time.monotonic()
            elif pending:
                turn["status"] = "approval"
                turn["pendingApproval"] = pending
                turn["statusText"] = "Waiting for approval"
                turn["finishedMono"] = time.monotonic()
            else:
                turn["status"] = "done"
                turn["lastReply"] = reply
                turn["statusText"] = "Done"
                turn["finishedMono"] = time.monotonic()
        except asyncio.CancelledError:
            turn["status"] = "canceled"
            turn["statusText"] = "Cancelled."
            turn["finishedMono"] = time.monotonic()
            raise
        except Exception as exc:
            turn["status"] = "error"
            turn["error"] = f"Approval turn failed ({type(exc).__name__}): {exc}"
            turn["statusText"] = "Failed"
            turn["finishedMono"] = time.monotonic()

    turn["task"] = asyncio.create_task(_bg())
    _ACTIVE_TURNS[turn_id] = turn
    return _result("Approval turn started.", _state_payload(state, extra={"turn": _public_turn(turn)}))


@mcp.tool(
    name="app_resolve_tool_approval",
    description="Approve or reject a pending file write/edit operation and resume the Nemotron turn.",
    meta=APP_ONLY_META,
)
async def app_resolve_tool_approval(approval_id: str, approved: bool) -> CallToolResult:
    record = _PENDING_APPROVALS.pop(approval_id, None)
    if not record:
        return _result("Approval request expired or not found.", _state_payload(load_state()), is_error=True)

    state, reply, err, pending = await _resume_approval_record(record, approved)
    if err:
        return _result(err, _state_payload(state, extra={"error": err}), is_error=True)
    if pending:
        return _result("Write approval required.", _state_payload(state, extra={"pendingApproval": pending}))
    return _result("Reply received.", _state_payload(state, extra={"lastReply": reply}))


def _parse_seeded_allowed_dirs(cli_dirs: list[str] | None = None, env_value: str | None = None) -> list[dict[str, Any]]:
    specs: list[str] = []
    if cli_dirs:
        for item in cli_dirs:
            if item and item.strip():
                specs.append(item.strip())
    if env_value:
        for chunk in re.split(r"[,;\n]+", env_value):
            if chunk.strip():
                specs.append(chunk.strip())
    return _normalize_allowed_dirs(specs)


def main() -> None:
    global _DATA_DIR, _SEEDED_ALLOWED_DIRS
    parser = argparse.ArgumentParser(description="Nemotron Chat MCP server")
    parser.add_argument(
        "--data-dir",
        default=str(_DATA_DIR),
        help="Persistent data directory for conversations and job state",
    )
    parser.add_argument(
        "--allow-dir",
        action="append",
        default=[],
        help="Seed an allowed workspace directory (supports /path, /path:ro, or /path:rw)",
    )
    args, _unknown = parser.parse_known_args()
    _DATA_DIR = Path(args.data_dir)
    _SEEDED_ALLOWED_DIRS = _parse_seeded_allowed_dirs(args.allow_dir, os.environ.get("NEMOTRON_ALLOWED_DIRS"))
    _log(f"Starting Nemotron Chat MCP server (data_dir={_DATA_DIR}, seeded_dirs={len(_SEEDED_ALLOWED_DIRS)})")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
