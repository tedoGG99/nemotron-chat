import asyncio
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server  # noqa: E402


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self) -> dict:
        return self._payload


class WorkspaceAndLoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_dir = self.root / "data"
        self.ro_dir = self.root / "ro_proj"
        self.rw_dir = self.root / "rw_proj"
        self.outside_dir = self.root / "outside"
        self.ro_dir.mkdir(parents=True)
        self.rw_dir.mkdir(parents=True)
        self.outside_dir.mkdir(parents=True)

        (self.ro_dir / ".git").mkdir()
        (self.ro_dir / ".git" / "config").write_text("secret", encoding="utf-8")
        (self.ro_dir / "hello.py").write_text("line1\nneedle_token = 42\nline3\n", encoding="utf-8")
        (self.ro_dir / "bin.dat").write_bytes(b"\x00\x01\x02\x03")
        (self.outside_dir / "secret.txt").write_text("top secret", encoding="utf-8")
        (self.rw_dir / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

        self.orig_data_dir = server._DATA_DIR
        self.orig_seeded = list(server._SEEDED_ALLOWED_DIRS)
        server._DATA_DIR = self.data_dir
        server._SEEDED_ALLOWED_DIRS = []
        server._PENDING_APPROVALS.clear()
        server._ACTIVE_TURNS.clear()
        server._CREDITS_CACHE["data"] = None
        server._CREDITS_CACHE["fetchedAt"] = 0.0

    def tearDown(self) -> None:
        for turn in list(server._ACTIVE_TURNS.values()):
            task = turn.get("task")
            if task is not None and not task.done():
                task.cancel()
        server._DATA_DIR = self.orig_data_dir
        server._SEEDED_ALLOWED_DIRS = self.orig_seeded
        server._PENDING_APPROVALS.clear()
        server._ACTIVE_TURNS.clear()
        server._CREDITS_CACHE["data"] = None
        server._CREDITS_CACHE["fetchedAt"] = 0.0
        self.tmp.cleanup()

    def test_path_containment_and_symlink_escape(self) -> None:
        allowed = [
            {"path": str(self.ro_dir), "writable": False},
            {"path": str(self.rw_dir), "writable": True},
        ]
        # Allowed read inside ro_dir
        target, entry = server._resolve_allowed_path("hello.py", allowed, str(self.ro_dir), require_write=False)
        self.assertEqual(target, self.ro_dir.resolve() / "hello.py")
        self.assertFalse(entry["writable"])

        # Write denied on read-only dir
        with self.assertRaises(PermissionError):
            server._resolve_allowed_path("hello.py", allowed, str(self.ro_dir), require_write=True)

        # Path traversal outside allowed dirs
        with self.assertRaises(PermissionError):
            server._resolve_allowed_path("../outside/secret.txt", allowed, str(self.ro_dir), require_write=False)

        # Symlink escape outside allowed dirs
        symlink_path = self.ro_dir / "escape.txt"
        symlink_path.symlink_to(self.outside_dir / "secret.txt")
        with self.assertRaises(PermissionError):
            server._resolve_allowed_path(str(symlink_path), allowed, str(self.ro_dir), require_write=False)

        # Nested dir specificity: nested rw inside ro should allow write
        nested_rw = self.ro_dir / "writable_sub"
        nested_rw.mkdir()
        nested_allowed = [
            {"path": str(self.ro_dir), "writable": False},
            {"path": str(nested_rw), "writable": True},
        ]
        _, nested_entry = server._resolve_allowed_path(
            str(nested_rw / "out.txt"), nested_allowed, str(self.ro_dir), require_write=True
        )
        self.assertTrue(nested_entry["writable"])

    def test_workspace_tools_read_grep_write_edit(self) -> None:
        allowed = [
            {"path": str(self.ro_dir), "writable": False},
            {"path": str(self.rw_dir), "writable": True},
        ]
        listed = server._tool_list_dir({"path": ".", "max_depth": 2}, allowed, str(self.ro_dir))
        self.assertIn("hello.py", listed["content"])
        self.assertNotIn(".git", listed["content"])

        read_res = server._tool_read_file({"path": "hello.py", "start_line": 2, "end_line": 3}, allowed, str(self.ro_dir))
        self.assertIn("2: needle_token = 42", read_res["content"])

        with self.assertRaises(ValueError):
            server._tool_read_file({"path": "bin.dat"}, allowed, str(self.ro_dir))

        grep_res = server._tool_grep_search(
            {"query": r"needle_\w+\s*=\s*\d+", "is_regex": True, "glob": "*.py"},
            allowed,
            str(self.ro_dir),
        )
        self.assertIn("hello.py:2:", grep_res["content"])

        # Ambiguous edit rejected
        (self.rw_dir / "dup.txt").write_text("dup\ndup\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            server._tool_edit_file(
                {"path": "dup.txt", "old_text": "dup", "new_text": "one"},
                allowed,
                str(self.rw_dir),
            )

        # Unique edit succeeds
        edit_res = server._tool_edit_file(
            {"path": "notes.txt", "old_text": "beta", "new_text": "BETA"},
            allowed,
            str(self.rw_dir),
        )
        self.assertTrue(edit_res["ok"])
        self.assertEqual((self.rw_dir / "notes.txt").read_text(encoding="utf-8"), "alpha\nBETA\ngamma\n")

        # Write new file
        write_res = server._tool_write_file(
            {"path": "sub/new.txt", "content": "created"},
            allowed,
            str(self.rw_dir),
        )
        self.assertTrue(write_res["ok"])
        self.assertEqual((self.rw_dir / "sub" / "new.txt").read_text(encoding="utf-8"), "created")

    def test_seeded_cli_and_env_parsing(self) -> None:
        parsed = server._parse_seeded_allowed_dirs(
            [f"{self.ro_dir}:ro"],
            f"{self.rw_dir}:rw,{self.ro_dir}:rw",
        )
        # First seen wins in deduplication, both paths normalized
        self.assertEqual(len(parsed), 2)
        by_path = {p["path"]: p["writable"] for p in parsed}
        self.assertTrue(by_path[str(self.rw_dir.resolve())])
        self.assertFalse(by_path[str(self.ro_dir.resolve())])

    async def test_browse_dir_and_manage_workspace(self) -> None:
        res_add = await server.app_manage_workspace("add_dir", path=str(self.ro_dir), writable=False)
        self.assertFalse(res_add.isError)
        ws = res_add.structuredContent["workspace"]
        self.assertEqual(len(ws["allowedDirs"]), 1)
        self.assertEqual(ws["activeWorkingDir"], str(self.ro_dir.resolve()))

        res_roots = await server.app_browse_dir()
        self.assertTrue(res_roots.structuredContent["browse"]["isRoot"])
        self.assertEqual(len(res_roots.structuredContent["browse"]["entries"]), 1)

        res_dir = await server.app_browse_dir(str(self.ro_dir))
        names = [e["name"] for e in res_dir.structuredContent["browse"]["entries"]]
        self.assertIn("hello.py", names)
        self.assertNotIn(".git", names)
        self.assertEqual(res_dir.structuredContent["browse"]["parentPath"], "")

        res_outside = await server.app_browse_dir(str(self.outside_dir))
        self.assertTrue(res_outside.isError)

    async def test_agent_loop_read_tools_and_attachments(self) -> None:
        await server.app_manage_workspace("add_dir", path=str(self.ro_dir), writable=False)
        state = server.load_state()
        conv_id = state["activeConversationId"]

        responses = [
            FakeResponse(
                200,
                {
                    "model": "nvidia/test-model",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "hello.py"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                },
            ),
            FakeResponse(
                200,
                {
                    "model": "nvidia/test-model",
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "The token value is 42.",
                            }
                        }
                    ],
                },
            ),
        ]

        captured_bodies: list[dict] = []

        async def fake_post(_self, _url, headers=None, json=None):
            captured_bodies.append(copy.deepcopy(json))
            return responses.pop(0)

        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.httpx.AsyncClient, "post", new=fake_post
        ):
            res = await server.app_send_message(
                conversation_id=conv_id,
                message="What is needle_token?",
                attached_files=[str(self.ro_dir / "hello.py")],
            )

        self.assertFalse(res.isError)
        payload = res.structuredContent
        msgs = payload["activeConversation"]["messages"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["attachments"][0]["name"], "hello.py")
        self.assertEqual(msgs[1]["content"], "The token value is 42.")
        self.assertEqual(msgs[1]["toolSteps"][0]["tool"], "read_file")
        self.assertTrue(msgs[1]["toolSteps"][0]["ok"])
        self.assertEqual(msgs[1]["tokens"]["total"], 45)
        self.assertIn("<attached_file", captured_bodies[0]["messages"][-1]["content"])

    async def test_write_approval_pause_approve_and_reject(self) -> None:
        await server.app_manage_workspace("add_dir", path=str(self.rw_dir), writable=True)
        state = server.load_state()
        conv_id = state["activeConversationId"]

        edit_call_resp = FakeResponse(
            200,
            {
                "model": "nvidia/test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_edit",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps({
                                            "path": "notes.txt",
                                            "old_text": "beta",
                                            "new_text": "BETA_APPROVED",
                                        }),
                                    },
                                }
                            ],
                        }
                    }
                ],
            },
        )
        final_resp = FakeResponse(
            200,
            {
                "model": "nvidia/test-model",
                "choices": [{"message": {"role": "assistant", "content": "Updated notes.txt."}}],
            },
        )

        # First test approval path
        mock_post = AsyncMock(side_effect=[edit_call_resp, final_resp])
        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.httpx.AsyncClient, "post", new=mock_post
        ):
            res1 = await server.app_send_message(conversation_id=conv_id, message="Update beta")
            self.assertFalse(res1.isError)
            pending = res1.structuredContent.get("pendingApproval")
            self.assertIsNotNone(pending)
            self.assertIn("BETA_APPROVED", pending["diff"])
            # User message already persisted, file NOT modified yet
            self.assertEqual(len(res1.structuredContent["activeConversation"]["messages"]), 1)
            self.assertEqual((self.rw_dir / "notes.txt").read_text(encoding="utf-8"), "alpha\nbeta\ngamma\n")

            res2 = await server.app_resolve_tool_approval(pending["id"], True)
            self.assertFalse(res2.isError)
            self.assertIsNone(res2.structuredContent.get("pendingApproval"))
            self.assertEqual((self.rw_dir / "notes.txt").read_text(encoding="utf-8"), "alpha\nBETA_APPROVED\ngamma\n")
            self.assertEqual(len(res2.structuredContent["activeConversation"]["messages"]), 2)

        # Now test rejection path
        write_call_resp = FakeResponse(
            200,
            {
                "model": "nvidia/test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_write",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "blocked.txt", "content": "nope"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
            },
        )
        reject_final = FakeResponse(
            200,
            {"model": "nvidia/test-model", "choices": [{"message": {"role": "assistant", "content": "Understood, not written."}}]},
        )
        mock_post_rej = AsyncMock(side_effect=[write_call_resp, reject_final])
        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.httpx.AsyncClient, "post", new=mock_post_rej
        ):
            res3 = await server.app_send_message(conversation_id=conv_id, message="Create blocked.txt")
            pending2 = res3.structuredContent["pendingApproval"]
            res4 = await server.app_resolve_tool_approval(pending2["id"], False)
            self.assertFalse(res4.isError)
            self.assertFalse((self.rw_dir / "blocked.txt").exists())
            self.assertEqual(res4.structuredContent["activeConversation"]["messages"][-1]["content"], "Understood, not written.")

    async def test_provider_400_tools_fallback(self) -> None:
        await server.app_manage_workspace("add_dir", path=str(self.ro_dir), writable=False)
        state = server.load_state()
        conv_id = state["activeConversationId"]

        bad_req = FakeResponse(400, text="tools parameter is not supported for this model")
        ok_resp = FakeResponse(
            200,
            {"model": "nvidia/fallback-model", "choices": [{"message": {"role": "assistant", "content": "Plain reply"}}]},
        )

        mock_post = AsyncMock(side_effect=[bad_req, ok_resp])
        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.httpx.AsyncClient, "post", new=mock_post
        ):
            res = await server.app_send_message(conversation_id=conv_id, message="Hi")

        self.assertFalse(res.isError)
        assistant_msg = res.structuredContent["activeConversation"]["messages"][-1]
        self.assertEqual(assistant_msg["content"], "Plain reply")
        self.assertIn("rejected tool calling", assistant_msg["toolWarning"])

    def test_sync_workspace_hook_subprocess(self) -> None:
        hook_script = Path(__file__).resolve().parent.parent / "hooks" / "sync_workspace.py"
        env = dict(os.environ, PLUGIN_DATA=str(self.data_dir))

        # 1. SessionStart records workspacePaths and emits {}
        proc1 = subprocess.run(
            [sys.executable, str(hook_script)],
            input=json.dumps({
                "hookEventName": "SessionStart",
                "workspacePaths": [str(self.ro_dir)],
                "cwd": str(self.ro_dir),
                "conversationId": "conv_1",
            }),
            text=True,
            capture_output=True,
            env=env,
            check=True,
        )
        self.assertEqual(json.loads(proc1.stdout), {})
        detected_file = self.data_dir / "detected_workspaces.json"
        self.assertTrue(detected_file.exists())
        saved = json.loads(detected_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["workspacePaths"], [str(self.ro_dir.resolve())])

        # 2. PreInvocation invocationNum=2 should be a fast no-op
        proc2 = subprocess.run(
            [sys.executable, str(hook_script)],
            input=json.dumps({
                "hookEventName": "PreInvocation",
                "invocationNum": 2,
                "workspacePaths": [str(self.rw_dir)],
                "cwd": str(self.rw_dir),
            }),
            text=True,
            capture_output=True,
            env=env,
            check=True,
        )
        self.assertEqual(json.loads(proc2.stdout), {})
        saved_after_noop = json.loads(detected_file.read_text(encoding="utf-8"))
        self.assertEqual(saved_after_noop["workspacePaths"], [str(self.ro_dir.resolve())])

        # 3. PreInvocation invocationNum=0 updates to new workspace
        proc3 = subprocess.run(
            [sys.executable, str(hook_script)],
            input=json.dumps({
                "hookEventName": "PreInvocation",
                "invocationNum": 0,
                "workspacePaths": [str(self.rw_dir)],
                "cwd": str(self.rw_dir),
            }),
            text=True,
            capture_output=True,
            env=env,
            check=True,
        )
        self.assertEqual(json.loads(proc3.stdout), {})
        saved_updated = json.loads(detected_file.read_text(encoding="utf-8"))
        self.assertEqual(saved_updated["workspacePaths"], [str(self.rw_dir.resolve())])

    async def test_auto_sync_workspace_lifecycle_and_mcp_roots(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        detected_file = self.data_dir / "detected_workspaces.json"
        detected_file.write_text(
            json.dumps({"workspacePaths": [str(self.ro_dir)], "cwd": str(self.ro_dir)}),
            encoding="utf-8",
        )

        # Initial app_get_state auto-adds ro_dir as writable (default autoWorkspaceWritable=True)
        res1 = await server.app_get_state()
        ws1 = res1.structuredContent["workspace"]
        self.assertEqual(ws1["activeWorkingDir"], str(self.ro_dir.resolve()))
        self.assertEqual(ws1["detectedWorkspaces"], [str(self.ro_dir.resolve())])
        self.assertTrue(ws1["allowedDirs"][0]["writable"])

        # Add manual dir and switch activeWorkingDir to it while Antigravity stays on ro_dir
        await server.app_manage_workspace("add_dir", path=str(self.rw_dir), writable=True)
        await server.app_manage_workspace("set_active_dir", path=str(self.rw_dir))
        res_stay = await server.app_get_state()
        self.assertEqual(res_stay.structuredContent["workspace"]["activeWorkingDir"], str(self.rw_dir.resolve()))

        # Switch Antigravity opened folder -> activeWorkingDir follows newly opened folder
        new_proj = self.root / "new_proj"
        new_proj.mkdir()
        detected_file.write_text(
            json.dumps({"workspacePaths": [str(new_proj)], "cwd": str(new_proj)}),
            encoding="utf-8",
        )
        res_switch = await server.app_get_state()
        ws_switch = res_switch.structuredContent["workspace"]
        self.assertEqual(ws_switch["activeWorkingDir"], str(new_proj.resolve()))

        # Remove auto-detected dir -> ignored until force sync
        await server.app_manage_workspace("remove_dir", path=str(new_proj))
        res_after_rm = await server.app_get_state()
        paths_after_rm = [d["path"] for d in res_after_rm.structuredContent["workspace"]["allowedDirs"]]
        self.assertNotIn(str(new_proj.resolve()), paths_after_rm)

        res_force = await server.app_sync_workspace()
        ws_force = res_force.structuredContent["workspace"]
        self.assertEqual(ws_force["activeWorkingDir"], str(new_proj.resolve()))

        # Mock MCP Context with roots/list capability
        fake_session = SimpleNamespace(
            check_client_capability=lambda _cap: True,
            list_roots=AsyncMock(
                return_value=SimpleNamespace(
                    roots=[SimpleNamespace(uri=f"file://{self.outside_dir}")]
                )
            ),
        )
        fake_ctx = SimpleNamespace(session=fake_session)
        roots = await server._fetch_mcp_roots(fake_ctx)
        self.assertEqual(roots, [str(self.outside_dir.resolve())])

    def test_parse_context_overflow_and_job_tool_budget(self) -> None:
        raw = (
            'Backend returned HTTP 400: {"error":{"code":400,"message":"request (8986 tokens) '
            'exceeds the available context size (8192 tokens), try increasing it",'
            '"type":"exceed_context_error","n_prompt_tokens":8986,"n_ctx":8192}}'
        )
        is_ov, n_prompt, n_ctx = server._parse_context_overflow(raw)
        self.assertTrue(is_ov)
        self.assertEqual(n_prompt, 8986)
        self.assertEqual(n_ctx, 8192)

        is_other, _, _ = server._parse_context_overflow("Backend returned HTTP 400: tools unsupported")
        self.assertFalse(is_other)

        # Compact tool output budget in job mode
        big_file = self.ro_dir / "big.txt"
        big_file.write_text("\n".join(f"line {i:04d} " + ("x" * 80) for i in range(400)), encoding="utf-8")
        cap = server._tool_output_budget("job", 8192)
        self.assertLessEqual(cap, 6000)
        res = server._execute_workspace_tool(
            "read_file",
            {"path": str(big_file)},
            [{"path": str(self.ro_dir), "writable": False}],
            str(self.ro_dir),
            max_output_chars=cap,
        )
        self.assertTrue(res["ok"])
        self.assertLessEqual(len(res["content"]), cap)

    async def test_exceed_context_recovery_preserves_tools_and_trims(self) -> None:
        await server.app_manage_workspace("add_dir", path=str(self.ro_dir), writable=False)
        state = server.load_state()
        conv = server._get_conversation(state, None)
        # Seed long prior history (> 8192 tokens estimated)
        for i in range(6):
            conv["messages"].append({"id": f"u{i}", "role": "user", "content": "old question " + ("A" * 3500)})
            conv["messages"].append({"id": f"a{i}", "role": "assistant", "content": "old reply " + ("B" * 3500)})
        state["mode"] = "job"
        state["activeJob"] = {
            "id": "job123",
            "url": "https://job123--8080.hf.jobs",
            "stage": "RUNNING",
            "ready": True,
            "exposePublic": True,
        }
        server.save_state(state)

        overflow_resp = FakeResponse(
            400,
            {
                "error": {
                    "code": 400,
                    "message": "request (8986 tokens) exceeds the available context size (8192 tokens), try increasing it",
                    "type": "exceed_context_error",
                    "n_prompt_tokens": 8986,
                    "n_ctx": 8192,
                }
            },
        )
        ok_resp = FakeResponse(
            200,
            {"model": "nemotron-bolt", "choices": [{"message": {"role": "assistant", "content": "Evaluated!"}}]},
        )

        captured_bodies: list[dict] = []

        async def fake_post(_self, _url, headers=None, json=None):
            captured_bodies.append(copy.deepcopy(json))
            if len(captured_bodies) == 1:
                return overflow_resp
            return ok_resp

        with patch.object(server, "_probe_job_ctx_size", new=AsyncMock(return_value=None)), patch.object(
            server.httpx.AsyncClient, "post", new=fake_post
        ):
            res = await server.app_send_message(conversation_id=conv["id"], message="Evaluate the repo")

        self.assertFalse(res.isError)
        self.assertEqual(len(captured_bodies), 2)
        # Tools must NOT be stripped on exceed_context_error
        self.assertIn("tools", captured_bodies[1])
        self.assertLess(len(captured_bodies[1]["messages"]), len(captured_bodies[0]["messages"]))
        payload = res.structuredContent
        self.assertEqual(payload["activeJob"]["nCtx"], 8192)
        last_msg = payload["activeConversation"]["messages"][-1]
        self.assertEqual(last_msg["content"], "Evaluated!")
        self.assertIn("8192", last_msg["toolWarning"])

    async def test_async_turn_poll_approval_and_cancel(self) -> None:
        await server.app_manage_workspace("add_dir", path=str(self.rw_dir), writable=True)
        state = server.load_state()
        conv_id = state["activeConversationId"]

        # 1. Start message that runs read_file -> then asks approval for edit_file
        tool_read_resp = FakeResponse(
            200,
            {
                "model": "nvidia/test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_r",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": json.dumps({"path": "notes.txt"})},
                                }
                            ],
                        }
                    }
                ],
            },
        )
        tool_edit_resp = FakeResponse(
            200,
            {
                "model": "nvidia/test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_e",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps({
                                            "path": "notes.txt",
                                            "old_text": "alpha",
                                            "new_text": "ALPHA_ASYNC",
                                        }),
                                    },
                                }
                            ],
                        }
                    }
                ],
            },
        )
        final_resp = FakeResponse(
            200,
            {"model": "nvidia/test-model", "choices": [{"message": {"role": "assistant", "content": "Async edit done."}}]},
        )

        async def slow_post(_self, _url, headers=None, json=None):
            await asyncio.sleep(0.03)
            return slow_post.responses.pop(0)

        slow_post.responses = [tool_read_resp, tool_edit_resp, final_resp]

        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.httpx.AsyncClient, "post", new=slow_post
        ):
            start_res = await server.app_start_message(conversation_id=conv_id, message="Edit alpha")
            self.assertFalse(start_res.isError)
            turn_id = start_res.structuredContent["turn"]["id"]

            # Poll until approval pause
            poll_res = None
            for _ in range(40):
                await asyncio.sleep(0.02)
                poll_res = await server.app_poll_turn(turn_id)
                if poll_res.structuredContent.get("turn", {}).get("status") != "running":
                    break

            assert poll_res is not None
            self.assertEqual(poll_res.structuredContent["turn"]["status"], "approval")
            pending = poll_res.structuredContent["pendingApproval"]
            self.assertIn("ALPHA_ASYNC", pending["diff"])

            # Start approval asynchronously and poll until done
            app_start = await server.app_start_tool_approval(pending["id"], True)
            self.assertFalse(app_start.isError)
            turn_id2 = app_start.structuredContent["turn"]["id"]

            poll_res2 = None
            for _ in range(40):
                await asyncio.sleep(0.02)
                poll_res2 = await server.app_poll_turn(turn_id2)
                if poll_res2.structuredContent.get("turn", {}).get("status") != "running":
                    break

            assert poll_res2 is not None
            self.assertEqual(poll_res2.structuredContent["turn"]["status"], "done")
            self.assertEqual((self.rw_dir / "notes.txt").read_text(encoding="utf-8"), "ALPHA_ASYNC\nbeta\ngamma\n")
            self.assertEqual(poll_res2.structuredContent["activeConversation"]["messages"][-1]["content"], "Async edit done.")

        # 2. Test app_cancel_turn
        async def hang_post(_self, _url, headers=None, json=None):
            await asyncio.sleep(5.0)
            return final_resp

        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.httpx.AsyncClient, "post", new=hang_post
        ):
            start_hang = await server.app_start_message(conversation_id=conv_id, message="Hang test")
            tid_hang = start_hang.structuredContent["turn"]["id"]
            await asyncio.sleep(0.02)
            cancel_res = await server.app_cancel_turn(tid_hang)
            self.assertFalse(cancel_res.isError)
            self.assertNotIn(tid_hang, server._ACTIVE_TURNS)

    async def test_router_pricing_credits_and_spend_tracking(self) -> None:
        sample_item = {
            "id": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
            "providers": [
                {"provider": "together", "status": "live", "pricing": {"input": 0.40, "output": 1.60}},
                {"provider": "fireworks", "status": "live", "pricing": {"input": 0.50, "output": 2.00}},
            ],
        }
        parsed = server._extract_pricing_from_model_item(sample_item)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["provider"], "together")
        self.assertEqual(parsed["inputPer1M"], 0.40)

        state = server.load_state()
        state["routerPricing"] = {sample_item["id"]: parsed}
        server.save_state(state)

        p_base = server._lookup_model_pricing(state, sample_item["id"])
        self.assertEqual(p_base["inputPer1M"], 0.40)
        p_fw = server._lookup_model_pricing(state, f"{sample_item['id']}:fireworks")
        self.assertEqual(p_fw["inputPer1M"], 0.50)

        est = server._estimate_router_cost(state, f"{sample_item['id']}:fireworks", {"prompt": 1000, "completion": 500})
        # (1000/1e6)*0.50 + (500/1e6)*2.00 = 0.0005 + 0.0010 = 0.0015
        self.assertAlmostEqual(est, 0.0015, places=6)

        # Mock HfApi.get_credits success & 403 fallback
        fake_credits = SimpleNamespace(
            balance_usd=12.5,
            billing_mode="prepaid",
            balances=[SimpleNamespace(type="included", balance_usd=2.0, name="HF PRO", expires_at=None)],
        )
        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.HfApi, "get_credits", return_value=fake_credits
        ):
            res_b = await server.app_refresh_billing()
            self.assertFalse(res_b.isError)
            billing = res_b.structuredContent["hfBilling"]
            self.assertTrue(billing["available"])
            self.assertEqual(billing["balanceUsd"], 12.5)

        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.HfApi, "get_credits", side_effect=PermissionError("403 Forbidden: missing read-billing scope")
        ):
            err_b = await server._fetch_hf_credits(force=True)
            self.assertFalse(err_b["available"])
            self.assertIn("Billing", err_b["error"])

        # Router completion attaches estimatedCostUsd & populates routerSpend
        conv_id = state["activeConversationId"]
        reply_resp = FakeResponse(
            200,
            {
                "model": sample_item["id"],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 1000, "total_tokens": 3000},
                "choices": [{"message": {"role": "assistant", "content": "Priced reply."}}],
            },
        )
        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.httpx.AsyncClient, "post", new=AsyncMock(return_value=reply_resp)
        ):
            res_msg = await server.app_send_message(conversation_id=conv_id, message="Hi", mode="router")

        self.assertFalse(res_msg.isError)
        payload = res_msg.structuredContent
        last_msg = payload["activeConversation"]["messages"][-1]
        # (2000/1e6)*0.40 + (1000/1e6)*1.60 = 0.0008 + 0.0016 = 0.0024
        self.assertAlmostEqual(last_msg["estimatedCostUsd"], 0.0024, places=6)
        self.assertAlmostEqual(payload["routerSpend"]["conversationCostUsd"], 0.0024, places=6)
        self.assertAlmostEqual(payload["routerSpend"]["totalTrackedCostUsd"], 0.0024, places=6)

    async def test_zero_bucket_job_command_and_clear_bucket(self) -> None:
        self.assertEqual(
            server._resolve_job_command({"bucket": "", "command": []}),
            server.DEFAULT_ZERO_BUCKET_COMMAND,
        )
        # Legacy default command without bucket should auto-upgrade to zero-bucket launcher
        self.assertEqual(
            server._resolve_job_command({"bucket": "", "command": list(server.LEGACY_BUCKET_JOB_COMMAND)}),
            server.DEFAULT_ZERO_BUCKET_COMMAND,
        )
        # With bucket set, use bucket serve.sh
        self.assertEqual(
            server._resolve_job_command({"bucket": "user/my-bucket", "command": []}),
            server.LEGACY_BUCKET_JOB_COMMAND,
        )
        # Custom explicit command is preserved
        custom_cmd = ["/bin/sh", "-c", "echo custom"]
        self.assertEqual(server._resolve_job_command({"bucket": "", "command": custom_cmd}), custom_cmd)

        # Updating bucket then clearing it back to "" works cleanly
        await server.app_update_settings(job_config={"bucket": "user/my-bucket"})
        self.assertEqual(server.load_state()["jobConfig"]["bucket"], "user/my-bucket")
        await server.app_update_settings(job_config={"bucket": ""})
        self.assertEqual(server.load_state()["jobConfig"]["bucket"], "")

        # start_nemotron_job succeeds without a bucket using Volume(type="model") only
        fake_job = SimpleNamespace(
            id="job_zero_bucket_1",
            status=SimpleNamespace(stage="SCHEDULING", message=None),
            flavor="t4-small",
            created_at=None,
            started_at=None,
            durations=None,
            volumes=[],
        )
        with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}), patch.object(
            server.HfApi, "run_job", return_value=fake_job
        ) as mock_run:
            res = await server.start_nemotron_job(flavor="t4-small")
            self.assertFalse(res.isError)
            kwargs = mock_run.call_args.kwargs
            self.assertEqual(kwargs["command"], server.DEFAULT_ZERO_BUCKET_COMMAND)
            self.assertEqual(len(kwargs["volumes"]), 1)
            self.assertEqual(kwargs["volumes"][0].type, "model")

    def test_save_conversation_update_preserves_concurrent_settings(self) -> None:
        initial = server.load_state()
        conv = copy.deepcopy(initial["conversations"][0])

        # Simulate user changing Settings on disk while background turn is running
        updated_settings = server.load_state()
        updated_settings["mode"] = "job"
        updated_settings["temperature"] = 0.2
        updated_settings["jobConfig"]["flavor"] = "a10g-small"
        server.save_state(updated_settings)

        # Background turn saves a new message using save_conversation_update
        conv["messages"].append({"id": "m1", "role": "user", "content": "Hello", "createdAt": "2026-12-09T00:00:00Z"})
        merged = server.save_conversation_update(conv, router_pricing={"m/x": {"provider": "p", "inputPer1M": 0.1, "outputPer1M": 0.2}})

        self.assertEqual(merged["mode"], "job")
        self.assertEqual(merged["temperature"], 0.2)
        self.assertEqual(merged["jobConfig"]["flavor"], "a10g-small")
        self.assertEqual(len(merged["conversations"][0]["messages"]), 1)
        self.assertIn("m/x", merged["routerPricing"])

    def test_sensitive_files_large_files_atomic_write_and_ttl_prune(self) -> None:
        allowed = [{"path": str(self.rw_dir), "writable": True}]
        (self.rw_dir / ".env").write_text("API_SECRET=supersecret123\n", encoding="utf-8")
        (self.rw_dir / ".env.example").write_text("API_SECRET=changeme\n", encoding="utf-8")
        (self.rw_dir / "private.key").write_text("PRIVATE KEY\n", encoding="utf-8")
        (self.rw_dir / "code.py").write_text("API_SECRET = 'ok_in_code'\n", encoding="utf-8")

        # Sensitive files blocked by default for read, grep, write/edit, and attachments
        with self.assertRaises(PermissionError):
            server._tool_read_file({"path": ".env"}, allowed, str(self.rw_dir), block_sensitive=True)
        with self.assertRaises(PermissionError):
            server._tool_read_file({"path": "private.key"}, allowed, str(self.rw_dir), block_sensitive=True)
        with self.assertRaises(PermissionError):
            server._tool_edit_file(
                {"path": ".env", "old_text": "supersecret123", "new_text": "x"},
                allowed,
                str(self.rw_dir),
                block_sensitive=True,
            )
        with self.assertRaises(PermissionError):
            server._load_attached_files([".env"], allowed, str(self.rw_dir), block_sensitive=True)

        # .env.example remains readable
        ex = server._tool_read_file({"path": ".env.example"}, allowed, str(self.rw_dir), block_sensitive=True)
        self.assertIn("changeme", ex["content"])

        # Grep skips .env when block_sensitive=True, includes code.py
        grep_safe = server._tool_grep_search({"query": "API_SECRET"}, allowed, str(self.rw_dir), block_sensitive=True)
        self.assertIn("code.py:1:", grep_safe["content"])
        self.assertNotIn("supersecret123", grep_safe["content"])

        # Opting out allows reading .env
        env_allowed = server._tool_read_file({"path": ".env"}, allowed, str(self.rw_dir), block_sensitive=False)
        self.assertIn("supersecret123", env_allowed["content"])

        # Large file size guard prevents loading multi-MB files
        huge = self.rw_dir / "huge.log"
        huge.write_text("x\n", encoding="utf-8")
        with patch.object(server, "MAX_READ_FILE_BYTES", 10):
            huge.write_text("0123456789abcdef\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                server._tool_read_file({"path": "huge.log"}, allowed, str(self.rw_dir))

        # Bounded attachment truncation uses bounded read
        big_att = self.rw_dir / "big_att.txt"
        big_att.write_text("A" * (server.MAX_ATTACH_BYTES + 500), encoding="utf-8")
        metas, block = server._load_attached_files(["big_att.txt"], allowed, str(self.rw_dir))
        self.assertEqual(len(metas), 1)
        self.assertIn("truncated at", block)

        # Atomic write leaves no stray .tmp files behind
        server._tool_write_file({"path": "atomic.txt", "content": "v1"}, allowed, str(self.rw_dir))
        server._tool_edit_file({"path": "atomic.txt", "old_text": "v1", "new_text": "v2"}, allowed, str(self.rw_dir))
        self.assertEqual((self.rw_dir / "atomic.txt").read_text(encoding="utf-8"), "v2")
        leftovers = [p.name for p in self.rw_dir.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

        # TTL pruning removes old finished turns & approvals, keeps active/fresh ones
        server._PENDING_APPROVALS["old_a"] = {"id": "old_a", "createdMono": 100.0}
        server._PENDING_APPROVALS["new_a"] = {"id": "new_a", "createdMono": 1950.0}
        server._ACTIVE_TURNS["old_t"] = {"id": "old_t", "status": "done", "startedMono": 90.0, "finishedMono": 100.0}
        server._ACTIVE_TURNS["run_t"] = {"id": "run_t", "status": "running", "startedMono": 100.0}
        server._ACTIVE_TURNS["new_t"] = {"id": "new_t", "status": "done", "startedMono": 1940.0, "finishedMono": 1950.0}

        server._prune_stale_runtime_records(now_mono=2000.0, ttl_secs=900.0)
        self.assertNotIn("old_a", server._PENDING_APPROVALS)
        self.assertIn("new_a", server._PENDING_APPROVALS)
        self.assertNotIn("old_t", server._ACTIVE_TURNS)
        self.assertIn("run_t", server._ACTIVE_TURNS)
        self.assertIn("new_t", server._ACTIVE_TURNS)


if __name__ == "__main__":
    unittest.main()
