"""Real-subprocess wire-level HTTP E2E tests for fork, fanout, --verify race, --readonly, and --git-only.

Spins up a deterministic local OpenAI-compatible HTTP SSE server (stdlib `ThreadingHTTPServer`,
zero network/API cost) and drives actual `python -m btr` child processes end-to-end to verify:
  1. Live self-forking mid-tool-call (`btr fanout $BTR_SESSION_ID -w --race --verify ... --git-apply`)
     while the parent holds `session.lock`.
  2. Wire-level byte-for-byte KV-cache prefix parity (`X-Session-ID`, `prompt_cache_key`, `tools`,
     `messages[0..k]`) across parent, worktree children, and `--readonly` OS-sandboxed children.
  3. Real OS process propagation of `BTR_SESSION_ID`, `BTR_DEPTH`, `BTR_PARENT_SESSION_ID`.
  4. Real subprocess CLI lifecycle (`btr fork`, `btr diff --patch`, `btr merge --git-only --git-apply`,
     `btr tree`, `mem tree`, `btr worktree list`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from btr.config import Config
from btr.readonly_shell import ReadOnlySandboxUnavailableError, resolve_readonly_sandbox_backend
from btr.session import SessionStore
from btr.types import AssistantItem, UserItem


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _init_buggy_calc_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@btr.local")
    _git(repo, "config", "user.name", "BTR Test")
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "import unittest\n"
        "from calc import add\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n"
        "        self.assertEqual(add(-1, 4), 3)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial buggy calc")


@dataclass
class CapturedHttpRequest:
    index: int
    headers: dict[str, str]
    body: dict[str, Any]
    role_tag: str
    shared_prefix_bytes: int
    total_prompt_bytes: int


class _MockOpenAISSEServer:
    """Thread-safe local OpenAI Chat Completions SSE server with scripted multi-agent routing."""

    def __init__(self, handler_fn: Any) -> None:
        self._handler_fn = handler_fn
        self.requests: list[CapturedHttpRequest] = []
        self._lock = threading.Lock()
        self._cache_history: dict[str, list[bytes]] = {}
        self._stop_event = threading.Event()
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}

                # Measure wire-level prefix overlap against prior requests under the same cache key.
                cache_key = str(body.get("prompt_cache_key") or hdrs.get("x-session-id") or "")
                canonical = json.dumps(
                    {
                        "model": body.get("model"),
                        "tools": body.get("tools"),
                        "messages": body.get("messages"),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode("utf-8")

                with server_ref._lock:
                    prior_list = server_ref._cache_history.setdefault(cache_key, [])
                    best_lcp = 0
                    for prev in prior_list:
                        lim = min(len(prev), len(canonical))
                        i = 0
                        while i < lim and prev[i] == canonical[i]:
                            i += 1
                        if i > best_lcp:
                            best_lcp = i
                    prior_list.append(canonical)
                    req_idx = len(server_ref.requests)

                role_tag, action = server_ref._handler_fn(body, hdrs, server_ref._stop_event)

                with server_ref._lock:
                    server_ref.requests.append(
                        CapturedHttpRequest(
                            index=req_idx,
                            headers=hdrs,
                            body=body,
                            role_tag=role_tag,
                            shared_prefix_bytes=best_lcp,
                            total_prompt_bytes=len(canonical),
                        )
                    )

                delay_s = float(action.get("delay_s", 0.0))
                if delay_s > 0:
                    server_ref._stop_event.wait(delay_s)

                prompt_tok = max(1, len(canonical) // 4)
                cached_tok = min(prompt_tok, best_lcp // 4)
                chunks: list[dict[str, Any]] = []
                tool_calls = action.get("tool_calls") or []
                content = str(action.get("content") or "")

                if tool_calls:
                    for tc_i, tc in enumerate(tool_calls):
                        chunks.append(
                            {
                                "id": f"chatcmpl_{req_idx}",
                                "model": body.get("model", "gpt-5.4"),
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "content": content if tc_i == 0 else None,
                                            "tool_calls": [
                                                {
                                                    "index": tc_i,
                                                    "id": tc["id"],
                                                    "type": "function",
                                                    "function": {
                                                        "name": "shell",
                                                        "arguments": json.dumps(
                                                            {
                                                                "command": tc["command"],
                                                                "description": tc["description"],
                                                            }
                                                        ),
                                                    },
                                                }
                                            ],
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    chunks.append(
                        {
                            "id": f"chatcmpl_{req_idx}",
                            "model": body.get("model", "gpt-5.4"),
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                            "usage": {
                                "prompt_tokens": prompt_tok,
                                "completion_tokens": 32,
                                "prompt_tokens_details": {"cached_tokens": cached_tok},
                            },
                        }
                    )
                else:
                    chunks.append(
                        {
                            "id": f"chatcmpl_{req_idx}",
                            "model": body.get("model", "gpt-5.4"),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": content},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": prompt_tok,
                                "completion_tokens": 24,
                                "prompt_tokens_details": {"cached_tokens": cached_tok},
                            },
                        }
                    )

                payload_bytes = b"".join(
                    f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode() for c in chunks
                ) + b"data: [DONE]\n\n"

                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(payload_bytes)))
                    self.end_headers()
                    self.wfile.write(payload_bytes)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _MockOpenAISSEServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop_event.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


def _extract_user_texts(messages: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            out.append(m["content"])
    return out


class TestForkMergeRealSubprocessE2E(unittest.TestCase):
    def test_live_self_forking_agent_verified_worktree_race_over_real_http_wire(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "btr_home"
            repo = root / "repo"
            _init_buggy_calc_repo(repo)
            py = sys.executable

            def route_request(body: dict[str, Any], hdrs: dict[str, str], stop_ev: threading.Event) -> tuple[str, dict[str, Any]]:
                _ = hdrs, stop_ev
                msgs = body["messages"]
                user_texts = _extract_user_texts(msgs)
                joined_users = "\n".join(user_texts)
                tool_msgs = [m for m in msgs if m.get("role") == "tool"]

                # Branch C (slow): stalls on HTTP until cancelled by winner Branch B.
                if "BRANCH_C_SLOW" in joined_users:
                    return "branch_c", {"delay_s": 15.0, "content": "Slow branch C finished"}

                # Branch A (broken): writes wrong formula, fails --verify.
                if "BRANCH_A_BROKEN" in joined_users:
                    if not any("calc_a_done" in str(m.get("content", "")) for m in tool_msgs):
                        return "branch_a", {
                            "content": "Trying multiplication fix A.",
                            "tool_calls": [
                                {
                                    "id": "call_a_edit",
                                    "command": (
                                        f"{py} -c \"from pathlib import Path; "
                                        "Path('calc.py').write_text('def add(a: int, b: int) -> int:\\n    return a * b\\n')\" "
                                        "&& echo calc_a_done"
                                    ),
                                    "description": "Write broken formula A",
                                }
                            ],
                        }
                    return "branch_a", {"content": "Applied broken fix A."}

                # Branch B (correct): slight delay so A enters verify_failed, then writes real fix and wins!
                if "BRANCH_B_FIXED" in joined_users:
                    if not any("calc_b_done" in str(m.get("content", "")) for m in tool_msgs):
                        return "branch_b", {
                            "delay_s": 0.15,
                            "content": "Trying addition fix B.",
                            "tool_calls": [
                                {
                                    "id": "call_b_edit",
                                    "command": (
                                        f"{py} -c \"from pathlib import Path; "
                                        "Path('calc.py').write_text('def add(a: int, b: int) -> int:\\n    return a + b\\n')\" "
                                        "&& echo \"calc_b_done DEPTH=$BTR_DEPTH PARENT=$BTR_PARENT_SESSION_ID\""
                                    ),
                                    "description": "Write correct formula B and report depth",
                                }
                            ],
                        }
                    return "branch_b", {"content": "Applied correct addition fix B."}

                # Parent session flow:
                # Turn 1: inspect repo files
                if not tool_msgs:
                    return "parent_t1", {
                        "content": "Inspecting calc.py and test_calc.py first.",
                        "tool_calls": [
                            {
                                "id": "call_p1_cat",
                                "command": "cat calc.py && echo '---' && cat test_calc.py",
                                "description": "Read buggy source and unit tests",
                            }
                        ],
                    }

                # Turn 2: live self-fork speculative verified race with lock-free --git-apply & full cleanup!
                if len(tool_msgs) == 1:
                    fanout_cmd = (
                        f"{py} -m btr fanout \"$BTR_SESSION_ID\" --home {home} "
                        f"--worktree --race --verify \"{py} -m unittest -q\" "
                        "-p BRANCH_A_BROKEN -p BRANCH_B_FIXED -p BRANCH_C_SLOW "
                        "--git-apply --cleanup-worktree --cleanup-losers --delete-branch --quiet --json"
                    )
                    return "parent_t2", {
                        "content": "Launching parallel speculative worktree race with --verify.",
                        "tool_calls": [
                            {
                                "id": "call_p2_fanout",
                                "command": fanout_cmd,
                                "description": "Run verified speculative worktree race",
                            }
                        ],
                    }

                # Turn 3: verify parent repo tests now pass after lock-free --git-apply!
                if len(tool_msgs) == 2:
                    return "parent_t3", {
                        "content": "Verifying unit tests in parent repo.",
                        "tool_calls": [
                            {
                                "id": "call_p3_test",
                                "command": f"{py} -m unittest -q && cat calc.py",
                                "description": "Run unit tests in parent repo",
                            }
                        ],
                    }

                return "parent_t4", {"content": "Verified fix applied cleanly to parent repo."}

            with _MockOpenAISSEServer(route_request) as srv:
                env = dict(os.environ)
                env["BTR_OPENAI_BASE_URL"] = srv.base_url
                env["OPENAI_API_KEY"] = "test-openai-key"
                env.pop("BTR_SESSION_ID", None)
                env.pop("BTR_DEPTH", None)
                env.pop("BTR_PARENT_SESSION_ID", None)

                proc = subprocess.run(
                    [
                        py,
                        "-m",
                        "btr",
                        "--home",
                        str(home),
                        "--workdir",
                        str(repo),
                        "--provider",
                        "openai",
                        "--model",
                        "gpt-5.4",
                        "--max-turns",
                        "8",
                        "-p",
                        "Fix calc.py using speculative worktree branches.",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
                self.assertIn("Verified fix applied cleanly", proc.stdout)

                # 1. Parent repo must now have Branch B's fix and pass unittest!
                self.assertIn("return a + b", (repo / "calc.py").read_text(encoding="utf-8"))
                test_run = subprocess.run([py, "-m", "unittest", "-q"], cwd=str(repo), capture_output=True, text=True)
                self.assertEqual(test_run.returncode, 0, test_run.stderr)

                # 2. Zero leaked worktrees and zero leaked btr/* git branches!
                wt_porcelain = _git(repo, "worktree", "list", "--porcelain")
                wt_entries = [ln for ln in wt_porcelain.splitlines() if ln.startswith("worktree ")]
                self.assertEqual(len(wt_entries), 1, f"Leaked worktrees:\n{wt_porcelain}")
                branches = [ln.strip() for ln in _git(repo, "branch", "--list", "btr/*").splitlines() if ln.strip()]
                self.assertEqual(branches, [], f"Leaked git branches: {branches}")

                # 3. Inspect wire HTTP requests for exact KV-cache prefix preservation!
                parent_t1 = next(r for r in srv.requests if r.role_tag == "parent_t1")
                parent_t2 = next(r for r in srv.requests if r.role_tag == "parent_t2")
                parent_t3 = next(r for r in srv.requests if r.role_tag == "parent_t3")
                branch_a_reqs = [r for r in srv.requests if r.role_tag == "branch_a"]
                branch_b_reqs = [r for r in srv.requests if r.role_tag == "branch_b"]
                self.assertGreaterEqual(len(branch_a_reqs), 1)
                self.assertGreaterEqual(len(branch_b_reqs), 2)

                parent_sid = parent_t1.headers["x-session-id"]
                self.assertTrue(parent_sid)
                self.assertEqual(parent_t1.body["prompt_cache_key"], parent_sid)

                for br_req in (branch_a_reqs[0], branch_b_reqs[0]):
                    # Identical cache routing headers + keys + tools + system prompt!
                    self.assertEqual(br_req.headers["x-session-id"], parent_sid)
                    self.assertEqual(br_req.body["prompt_cache_key"], parent_sid)
                    self.assertEqual(br_req.body["tools"], parent_t2.body["tools"])
                    self.assertEqual(br_req.body["messages"][0], parent_t2.body["messages"][0])

                    # 100% byte-identical message prefix up through parent Turn 2's messages, followed by
                    # the flushed in-flight Turn 2 assistant call, its child-only synthetic tool closure,
                    # the virtual ForkBoundary note, and the branch prompt!
                    p2_msgs = parent_t2.body["messages"]
                    self.assertEqual(br_req.body["messages"][: len(p2_msgs)], p2_msgs)
                    self.assertEqual(br_req.body["messages"][len(p2_msgs)]["role"], "assistant")
                    self.assertEqual(br_req.body["messages"][len(p2_msgs) + 1]["role"], "tool")
                    boundary_idx = len(p2_msgs) + 2
                    self.assertEqual(br_req.body["messages"][boundary_idx]["role"], "user")
                    self.assertIn("[btr] forked from session", br_req.body["messages"][boundary_idx]["content"])
                    self.assertIn("git_worktree:", br_req.body["messages"][boundary_idx]["content"])
                    self.assertEqual(br_req.body["messages"][boundary_idx + 1]["role"], "user")

                # Verify BTR_DEPTH=1 and BTR_PARENT_SESSION_ID propagated into Branch B's real OS shell!
                b_turn2_tools = [m["content"] for m in branch_b_reqs[1].body["messages"] if m.get("role") == "tool"]
                self.assertTrue(
                    any(f"DEPTH=1 PARENT={parent_sid}" in txt for txt in b_turn2_tools),
                    f"Missing depth/parent env in branch B tools: {b_turn2_tools}",
                )

                # Verify Parent Turn 3 kept 100% prefix match with Parent Turn 2 AND received full fanout JSON!
                self.assertEqual(
                    parent_t3.body["messages"][: len(parent_t2.body["messages"])],
                    parent_t2.body["messages"],
                )
                fanout_tool_payload = json.loads(
                    [m for m in parent_t3.body["messages"] if m.get("role") == "tool"][-1]["content"]
                )
                self.assertEqual(fanout_tool_payload["exit_code"], 0, fanout_tool_payload["output"])
                fanout_json, _ = json.JSONDecoder().raw_decode(fanout_tool_payload["output"].lstrip())
                self.assertEqual(fanout_json["strategy"], "race")
                self.assertEqual(fanout_json["git_integration"]["action"], "apply")
                self.assertTrue(fanout_json["git_integration"]["worktree_cleanup"]["removed_worktree"])
                statuses = {r["prompt"]: r["status"] for r in fanout_json["results"]}
                self.assertEqual(statuses["BRANCH_A_BROKEN"], "verify_failed")
                self.assertEqual(statuses["BRANCH_B_FIXED"], "done")
                self.assertEqual(statuses["BRANCH_C_SLOW"], "cancelled")
                self.assertEqual(
                    fanout_json["winner_session_id"],
                    next(r["session_id"] for r in fanout_json["results"] if r["prompt"] == "BRANCH_B_FIXED"),
                )

    def test_live_self_fork_readonly_seatbelt_wire_http_prefix_and_isolation(self) -> None:
        try:
            resolve_readonly_sandbox_backend()
        except ReadOnlySandboxUnavailableError as exc:
            self.skipTest(str(exc))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "btr_home"
            repo = root / "repo"
            _init_buggy_calc_repo(repo)
            py = sys.executable

            def route_request(body: dict[str, Any], hdrs: dict[str, str], stop_ev: threading.Event) -> tuple[str, dict[str, Any]]:
                _ = hdrs, stop_ev
                msgs = body["messages"]
                joined_users = "\n".join(_extract_user_texts(msgs))
                tool_msgs = [m for m in msgs if m.get("role") == "tool"]

                if "RO_SCOUT_AUDIT" in joined_users:
                    if not any("SCOUT_DONE" in str(m.get("content", "")) for m in tool_msgs):
                        return "ro_scout_t1", {
                            "content": "Probing read-only sandbox.",
                            "tool_calls": [
                                {
                                    "id": "call_ro_probe",
                                    "command": (
                                        "touch host_escape.txt 2>&1; WRC=$?; "
                                        "echo \"WRITE_RC=$WRC DEPTH=$BTR_DEPTH PARENT=$BTR_PARENT_SESSION_ID\"; "
                                        "cat calc.py; echo SCOUT_DONE"
                                    ),
                                    "description": "Test read-only write block and file read",
                                }
                            ],
                        }
                    return "ro_scout_t2", {"content": "Read-only audit complete."}

                if not tool_msgs:
                    return "parent_t1", {
                        "content": "Spawning read-only scout fork.",
                        "tool_calls": [
                            {
                                "id": "call_p1_ro_fork",
                                "command": (
                                    f"{py} -m btr fork \"$BTR_SESSION_ID\" --home {home} "
                                    "--readonly --run RO_SCOUT_AUDIT --quiet --json"
                                ),
                                "description": "Run read-only self-fork scout",
                            }
                        ],
                    }

                return "parent_t2", {"content": "Scout report received."}

            with _MockOpenAISSEServer(route_request) as srv:
                env = dict(os.environ)
                env["BTR_OPENAI_BASE_URL"] = srv.base_url
                env["OPENAI_API_KEY"] = "test-openai-key"
                env.pop("BTR_SESSION_ID", None)
                env.pop("BTR_DEPTH", None)
                env.pop("BTR_PARENT_SESSION_ID", None)

                proc = subprocess.run(
                    [
                        py,
                        "-m",
                        "btr",
                        "--home",
                        str(home),
                        "--workdir",
                        str(repo),
                        "--provider",
                        "openai",
                        "--model",
                        "gpt-5.4",
                        "-p",
                        "Spawn a read-only scout.",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
                self.assertFalse((repo / "host_escape.txt").exists(), "Read-only sandbox allowed host write!")

                p1 = next(r for r in srv.requests if r.role_tag == "parent_t1")
                ro1 = next(r for r in srv.requests if r.role_tag == "ro_scout_t1")
                ro2 = next(r for r in srv.requests if r.role_tag == "ro_scout_t2")
                parent_sid = p1.headers["x-session-id"]

                # Wire-level proof of Wave 6 provider tool-schema + system-prompt KV-cache pinning!
                self.assertEqual(ro1.headers["x-session-id"], parent_sid)
                self.assertEqual(ro1.body["prompt_cache_key"], parent_sid)
                self.assertEqual(ro1.body["tools"], p1.body["tools"])
                self.assertEqual(ro1.body["messages"][0], p1.body["messages"][0])
                self.assertEqual(ro1.body["messages"][: len(p1.body["messages"])], p1.body["messages"])

                # In-flight parent assistant call + child synthetic tool closure precede the virtual ForkBoundary note.
                p1_len = len(p1.body["messages"])
                self.assertEqual(ro1.body["messages"][p1_len]["role"], "assistant")
                self.assertEqual(ro1.body["messages"][p1_len + 1]["role"], "tool")
                boundary_msg = ro1.body["messages"][p1_len + 2]["content"]
                self.assertIn("sandbox: read-only", boundary_msg)

                # Confirm OS sandbox denied write while allowing repo read + env propagation.
                ro_tool_txt = "\n".join(m["content"] for m in ro2.body["messages"] if m.get("role") == "tool")
                self.assertNotIn("WRITE_RC=0", ro_tool_txt)
                self.assertIn(f"DEPTH=1 PARENT={parent_sid}", ro_tool_txt)
                self.assertIn("def add(a: int, b: int)", ro_tool_txt)

    def test_real_cli_subprocesses_fork_diff_merge_git_only_tree_and_mem_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "btr_home"
            repo = root / "repo"
            _init_buggy_calc_repo(repo)
            py = sys.executable

            store = SessionStore(home)
            with store.create(Config(workdir=str(repo)), title="Main Repo Session") as parent:
                parent.append_transcript(
                    [UserItem(id="u_1", content="Inspect repo"), AssistantItem(id="a_1", content="Ready to fork.")],
                    reason="seed",
                )
                parent_sid = parent.session_id

            # 1. `btr fork <parent> --worktree --json`
            r_fork = subprocess.run(
                [py, "-m", "btr", "fork", parent_sid, "--home", str(home), "--worktree", "--title", "FixCalc", "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            fork_data = json.loads(r_fork.stdout)
            branch_sid = fork_data["session_id"]
            wt_path = Path(fork_data["worktree_path"])
            self.assertTrue(wt_path.is_dir())
            (wt_path / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

            # 2. `btr diff <branch> --patch --json`
            r_diff = subprocess.run(
                [py, "-m", "btr", "diff", branch_sid, "--home", str(home), "--patch", "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            diff_data = json.loads(r_diff.stdout)
            self.assertEqual(diff_data["git_diff"]["files_changed"], ["calc.py"])
            self.assertIn("return a + b", diff_data["git_patch"])

            # 3. `btr merge <branch> --git-only --git-apply --cleanup-worktree --delete-branch` WHILE parent is LOCKED!
            with store.open(parent_sid):
                r_merge = subprocess.run(
                    [
                        py,
                        "-m",
                        "btr",
                        "merge",
                        branch_sid,
                        "--home",
                        str(home),
                        "--git-only",
                        "--git-apply",
                        "--cleanup-worktree",
                        "--delete-branch",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_merge.returncode, 0, f"stderr:\n{r_merge.stderr}")
                merge_data = json.loads(r_merge.stdout)
                self.assertTrue(merge_data["git_only"])
                self.assertEqual(merge_data["git_integration"]["action"], "apply")
                self.assertTrue(merge_data["git_integration"]["worktree_cleanup"]["removed_worktree"])
                self.assertTrue(merge_data["git_integration"]["worktree_cleanup"]["deleted_branch"])

            self.assertIn("return a + b", (repo / "calc.py").read_text(encoding="utf-8"))
            self.assertFalse(wt_path.exists())

            # 4. `btr tree`, `mem tree`, and `btr worktree list` all exit 0 with valid JSON!
            r_tree = subprocess.run(
                [py, "-m", "btr", "tree", parent_sid, "--home", str(home), "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            tree_data = json.loads(r_tree.stdout)
            self.assertIn(branch_sid, tree_data["nodes"])

            r_mem_tree = subprocess.run(
                [py, "-m", "btr.memory.cli", "--db", str(home / "memory.db"), "tree", parent_sid[-6:], "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            mem_tree_data = json.loads(r_mem_tree.stdout)
            self.assertEqual(mem_tree_data["focus_session_id"], parent_sid)

            r_wt = subprocess.run(
                [py, "-m", "btr", "worktree", "list", "--home", str(home), "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            wt_list = json.loads(r_wt.stdout)
            self.assertIsInstance(wt_list, list)


if __name__ == "__main__":
    unittest.main()
