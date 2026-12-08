#!/usr/bin/env python3
"""Antigravity plugin hook to record the currently opened workspace folder(s)."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _emit_ok() -> None:
    sys.stdout.write("{}\n")
    sys.stdout.flush()


def _normalize_dirs(raw_paths: Any, cwd: str) -> list[str]:
    candidates: list[str] = []
    if isinstance(raw_paths, list):
        for item in raw_paths:
            if isinstance(item, str) and item.strip():
                candidates.append(item.strip())
    if not candidates and cwd.strip():
        candidates.append(cwd.strip())

    out: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        try:
            resolved = Path(raw).expanduser().resolve(strict=False)
        except OSError:
            continue
        if not resolved.exists() or not resolved.is_dir():
            continue
        s = str(resolved)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def main() -> None:
    try:
        raw_stdin = sys.stdin.read()
        payload = json.loads(raw_stdin) if raw_stdin.strip() else {}
    except Exception:
        _emit_ok()
        return

    if not isinstance(payload, dict):
        _emit_ok()
        return

    if payload.get("hookEventName") == "PreInvocation":
        inv_num = payload.get("invocationNum")
        if inv_num not in (None, 0):
            _emit_ok()
            return

    cwd = str(payload.get("cwd") or "").strip()
    resolved_cwd = ""
    if cwd:
        try:
            cwd_path = Path(cwd).expanduser().resolve(strict=False)
            if cwd_path.exists() and cwd_path.is_dir():
                resolved_cwd = str(cwd_path)
        except OSError:
            resolved_cwd = ""

    workspaces = _normalize_dirs(payload.get("workspacePaths"), resolved_cwd)
    if not workspaces and not resolved_cwd:
        _emit_ok()
        return

    data_dir_env = os.environ.get("PLUGIN_DATA", "").strip()
    data_dir = (
        Path(data_dir_env)
        if data_dir_env
        else Path.home() / ".gemini" / "config" / "plugins" / "nemotron-chat" / "data"
    )
    target = data_dir / "detected_workspaces.json"

    try:
        if target.exists():
            existing = json.loads(target.read_text(encoding="utf-8"))
            if (
                isinstance(existing, dict)
                and existing.get("workspacePaths") == workspaces
                and existing.get("cwd", "") == resolved_cwd
            ):
                _emit_ok()
                return
    except Exception:
        pass

    record = {
        "workspacePaths": workspaces,
        "cwd": resolved_cwd,
        "conversationId": str(payload.get("conversationId") or ""),
        "updatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(data_dir, 0o700)
        except OSError:
            pass
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, target)
    except Exception:
        pass

    _emit_ok()


if __name__ == "__main__":
    main()
