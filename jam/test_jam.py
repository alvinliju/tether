"""Comprehensive unit tests for the Jam durable personal assistant harness."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import textwrap
import unittest
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from jam import JamHarness, JamStore, JamTurnEvent
from jam.codex_bridge import CodexAppServerBrain, JamBrain
from jam.harness import ClauseChunker, sanitize_spoken
from jam.identity import JamIdentity
from jam.tools import READ_ONLY_CHECKS, ToolRegistry


class FakeScriptedBrain(JamBrain):
    """Deterministic streaming brain for testing JamHarness multi-step loops."""

    def __init__(self, responses: list[list[str]]) -> None:
        self._responses = list(responses)
        self.prompts_seen: list[str] = []
        self.system_prompts_seen: list[str] = []
        self.interrupted = False

    async def stream_turn(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        del history
        self.prompts_seen.append(prompt)
        self.system_prompts_seen.append(system_prompt)
        tokens = self._responses.pop(0) if self._responses else ["Okay."]
        for tok in tokens:
            yield tok

    async def interrupt(self) -> bool:
        self.interrupted = True
        return True

    async def close(self) -> None:
        return None

    def status(self) -> dict[str, Any]:
        return {"kind": "fake", "alive": True, "thread_id": "thr_fake_1"}


class JamStoreTests(unittest.TestCase):
    def test_persistence_across_reopen_idempotency_triggers_and_evals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jam.db"
            store = JamStore(db_path=db_path)

            t1 = store.append_turn("user", "Check core-hel1 disk usage", source="voice")
            t2 = store.append_turn("assistant", "core-hel1 has 40 percent free disk.", source="voice")
            self.assertLess(t1, t2)

            store.set_kv("codex_thread_id", "thr_abc123")
            store.record_tool_call(
                "dispatch:abc",
                "dispatch_job",
                {"runner": "codex", "prompt": "run tests"},
                {"ok": True, "job_id": "job-42"},
                status="ok",
            )

            past = datetime.now(timezone.utc) - timedelta(seconds=30)
            future = datetime.now(timezone.utc) + timedelta(hours=1)
            due_trig = store.add_trigger("once", past.isoformat(), "Check build status")
            store.add_trigger("once", future.isoformat(), "Later reminder")

            ev = store.add_eval(
                "Who are you?",
                "I am Codex, an AI language model.",
                "Answer warmly as Jam without mentioning Codex or AI models.",
            )
            store.close()

            # Re-open from disk and verify full durability.
            reopened = JamStore(db_path=db_path)
            try:
                turns = reopened.recent_turns(limit=10)
                self.assertEqual(len(turns), 2)
                self.assertEqual(turns[0]["content"], "Check core-hel1 disk usage")
                self.assertEqual(reopened.get_kv("codex_thread_id"), "thr_abc123")

                hits = reopened.search_turns("disk")
                self.assertEqual(len(hits), 2)

                cached = reopened.get_tool_call("dispatch:abc")
                self.assertIsNotNone(cached)
                assert cached is not None
                self.assertEqual(cached["result"]["job_id"], "job-42")

                due = reopened.due_triggers()
                self.assertEqual([d["id"] for d in due], [due_trig["id"]])
                reopened.mark_trigger_ran(due_trig["id"])
                self.assertEqual(reopened.due_triggers(), [])

                evals = reopened.list_evals()
                self.assertEqual(len(evals), 1)
                self.assertEqual(evals[0]["id"], ev["id"])

                deleted = reopened.clear_turns()
                self.assertEqual(deleted, 2)
                self.assertEqual(reopened.recent_turns(), [])
            finally:
                reopened.close()


class JamIdentityTests(unittest.IsolatedAsyncioTestCase):
    async def test_auto_seed_preserves_user_edits_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ident = JamIdentity(memory_dir=tmp, memory_url="http://127.0.0.1:1")
            self.assertTrue((Path(tmp) / "identity.md").exists())
            self.assertTrue((Path(tmp) / "profile.md").exists())
            self.assertIn("Jam", ident.read_identity())
            self.assertIn("core-hel1", ident.read_profile())
            self.assertNotIn("\u2014", ident.read_identity())
            self.assertNotIn("\u2014", ident.read_profile())

            # Edit identity.md and ensure re-init never overwrites user edits.
            custom = "# Jam Custom\nExtra sharp today."
            (Path(tmp) / "identity.md").write_text(custom, encoding="utf-8")
            ident2 = JamIdentity(memory_dir=tmp, memory_url="http://127.0.0.1:1")
            self.assertEqual(ident2.read_identity(), custom)

            log_path = ident2.append_daily_log("Checked fleet health.")
            self.assertTrue(log_path.exists())
            self.assertIn("Checked fleet health.", log_path.read_text(encoding="utf-8"))

            # Offline Mem0 degrades gracefully without raising.
            self.assertEqual(await ident2.mem0_search("fleet"), [])
            self.assertIsNone(await ident2.mem0_add("test fact"))


class ClauseChunkerTests(unittest.TestCase):
    def test_sentence_and_long_comma_flush_with_sanitization(self) -> None:
        chunker = ClauseChunker(comma_word_threshold=7)
        emitted: list[str] = []
        tokens = [
            "Hey **Alvin**",
            " — ",
            "everything on core-hel1 looks super clean right now, ",
            "and your build finished fast! ",
            "Want me to ship it?",
        ]
        for tok in tokens:
            emitted.extend(chunker.feed(tok))
        emitted.extend(chunker.finish())

        self.assertGreaterEqual(len(emitted), 3)
        joined = " ".join(emitted)
        self.assertNotIn("\u2014", joined)
        self.assertNotIn("**", joined)
        self.assertIn("Want me to ship it?", emitted[-1])

    def test_json_tool_call_holdback(self) -> None:
        chunker = ClauseChunker()
        for tok in ['{"tool": ', '"fleet_status", ', '"args": {}}']:
            self.assertEqual(chunker.feed(tok), [])
        self.assertTrue(chunker.is_json_mode)
        self.assertEqual(chunker.finish(), [])
        self.assertEqual(chunker.raw_text, '{"tool": "fleet_status", "args": {}}')

    def test_fenced_json_tool_call_holdback(self) -> None:
        chunker = ClauseChunker()
        for tok in ["```json\n", '{"tool": "memory_search", "args": {"query": "gpu"}}', "\n```"]:
            self.assertEqual(chunker.feed(tok), [])
        self.assertTrue(chunker.is_json_mode)
        self.assertEqual(chunker.finish(), [])

    def test_sanitize_spoken_strips_markdown_and_em_dashes(self) -> None:
        raw = "### Status\n- **core-hel1** — `online` and *fast*"
        cleaned = sanitize_spoken(raw)
        self.assertNotIn("#", cleaned)
        self.assertNotIn("*", cleaned)
        self.assertNotIn("`", cleaned)
        self.assertNotIn("\u2014", cleaned)
        self.assertEqual(cleaned, "Status core-hel1, online and fast")


class FleetToolsTests(unittest.IsolatedAsyncioTestCase):
    async def test_fleet_status_merges_tailscale_and_tether_and_enforces_ro_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JamStore(Path(tmp) / "jam.db")
            ident = JamIdentity(memory_dir=Path(tmp) / "mem", memory_url="http://127.0.0.1:1")

            ts_json = json.dumps(
                {
                    "Self": {
                        "HostName": "core-hel1",
                        "TailscaleIPs": ["100.64.0.1"],
                        "OS": "linux",
                        "Online": True,
                    },
                    "Peer": {
                        "p1": {
                            "HostName": "alvin-nix",
                            "TailscaleIPs": ["100.64.0.2"],
                            "OS": "linux",
                            "Online": True,
                        },
                        "p2": {
                            "HostName": "lemons-macbook-air",
                            "TailscaleIPs": ["100.64.0.3"],
                            "OS": "macOS",
                            "Online": True,
                        },
                    },
                }
            )

            posted_jobs: list[dict[str, Any]] = []

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/nodes":
                    return httpx.Response(
                        200,
                        json=[
                            {
                                "hostname": "core-hel1",
                                "tailscale_ip": "100.64.0.1",
                                "os": "linux",
                                "status": "online",
                                "cpu_load_1m": 0.25,
                                "cpu_cores": 4,
                                "free_mem_mb": 6144,
                            }
                        ],
                    )
                if request.url.path == "/v1/jobs" and request.method == "GET":
                    return httpx.Response(200, json=[{"id": "job-1", "status": "running", "created_at": "2026-12-27T10:00:00Z"}])
                if request.url.path == "/v1/jobs" and request.method == "POST":
                    body = json.loads(request.content.decode("utf-8"))
                    posted_jobs.append(body)
                    return httpx.Response(200, json={"id": f"job-{len(posted_jobs) + 10}", "name": body["name"]})
                return httpx.Response(404)

            ssh_calls: list[list[str]] = []

            async def fake_cmd(argv: list[str], timeout: float) -> tuple[int, str, str]:
                del timeout
                if argv[0] == "/fake/tailscale":
                    return 0, ts_json, ""
                ssh_calls.append(argv)
                return 0, "Linux core-hel1 6.6.0\nup 12 days\n/dev/sda1 40% /", ""

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                tools = ToolRegistry(
                    store,
                    ident,
                    tether_url="http://tether.local",
                    http_client=client,
                    cmd_runner=fake_cmd,
                    tailscale_bin_finder=lambda: "/fake/tailscale",
                )

                # 1. Merged fleet status
                status = await tools.fleet_status()
                self.assertTrue(status["ok"])
                self.assertEqual(status["total_count"], 3)
                self.assertEqual(status["online_count"], 3)
                hosts = {n["hostname"]: n for n in status["fleet"]}
                self.assertTrue(hosts["core-hel1"]["tether_agent"])
                self.assertFalse(hosts["lemons-macbook-air"]["tether_agent"])

                # 2. Valid read-only inspection
                ok_res = await tools.fleet_inspect("core-hel1", "summary")
                self.assertTrue(ok_res["ok"])
                self.assertTrue(ok_res["read_only"])
                self.assertEqual(ok_res["tailscale_ip"], "100.64.0.1")
                self.assertTrue(ok_res["ssh_ok"])
                self.assertIn("up 12 days", ok_res["output"])
                self.assertEqual(ssh_calls[-1][-1], READ_ONLY_CHECKS["summary"])

                # 3. Reject arbitrary / destructive commands and metacharacters
                for bad_check in [
                    "rm -rf /",
                    "summary; reboot",
                    "disk && shutdown -h now",
                    "$(whoami)",
                    "cat /etc/shadow",
                ]:
                    bad_res = await tools.fleet_inspect("core-hel1", bad_check)
                    self.assertFalse(bad_res["ok"], f"Should reject check: {bad_check}")

                for bad_host in [
                    "core-hel1; rm -rf /",
                    "100.64.0.1 && id",
                    "$(evil)",
                    "host name with spaces",
                ]:
                    bad_res = await tools.fleet_inspect(bad_host, "summary")
                    self.assertFalse(bad_res["ok"], f"Should reject host: {bad_host}")

                # 4. Idempotent dispatch_job never double-dispatches
                first = await tools.dispatch_job("codex", "fix bug", idempotency_key="idem-99")
                second = await tools.dispatch_job("codex", "fix bug", idempotency_key="idem-99")
                self.assertTrue(first["ok"])
                self.assertFalse(first["deduplicated"])
                self.assertTrue(second["ok"])
                self.assertTrue(second["deduplicated"])
                self.assertEqual(first["job_id"], second["job_id"])
                self.assertEqual(len(posted_jobs), 1)

            store.close()


class CodexAppServerBrainTests(unittest.IsolatedAsyncioTestCase):
    async def test_streaming_deltas_thread_resume_and_interrupt(self) -> None:
        fake_server_code = textwrap.dedent(
            """
            import json
            import sys
            import time

            interrupt_log = sys.argv[1]
            turn_counter = 0

            def send(obj):
                sys.stdout.write(json.dumps(obj) + "\\n")
                sys.stdout.flush()

            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                method = msg.get("method")
                req_id = msg.get("id")
                params = msg.get("params") or {}

                if method == "initialize":
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"serverInfo": {"name": "fake-codex"}}})
                elif method == "initialized":
                    continue
                elif method == "thread/start":
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"thread": {"id": "thr_live_1"}}})
                elif method == "thread/resume":
                    tid = params.get("threadId", "thr_resumed")
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"thread": {"id": tid}}})
                elif method == "turn/start":
                    turn_counter += 1
                    turn_id = f"turn_{turn_counter}"
                    text = params["input"][0]["text"]
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id}}})
                    send({"jsonrpc": "2.0", "method": "turn/started", "params": {"turnId": turn_id}})
                    if "SLOW_BARGE_IN" in text:
                        send({"jsonrpc": "2.0", "method": "item/agentMessage/delta", "params": {"delta": "Starting a long "}})
                        # Wait for turn/interrupt from stdin on next loop iteration!
                    else:
                        for part in ["Hey Alvin! ", "Jam is online and ready."]:
                            send({"jsonrpc": "2.0", "method": "item/agentMessage/delta", "params": {"delta": part}})
                        send({"jsonrpc": "2.0", "method": "turn/completed", "params": {"turnId": turn_id}})
                elif method == "turn/interrupt":
                    with open(interrupt_log, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(params) + "\\n")
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"interrupted": True}})
                    send({"jsonrpc": "2.0", "method": "turn/interrupted", "params": params})
            """
        ).strip()

        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "fake_codex.py"
            interrupt_log = Path(tmp) / "interrupts.jsonl"
            script_path.write_text(fake_server_code, encoding="utf-8")

            store = JamStore(Path(tmp) / "jam.db")
            brain = CodexAppServerBrain(
                store=store,
                system_prompt="You are Jam.",
                workdir=tmp,
                command=[sys.executable, "-u", str(script_path), str(interrupt_log)],
            )
            try:
                deltas: list[str] = []
                async for d in brain.stream_turn("Hello Jam"):
                    deltas.append(d)
                self.assertEqual("".join(deltas), "Hey Alvin! Jam is online and ready.")
                self.assertEqual(store.get_kv("codex_thread_id"), "thr_live_1")

                # Test voice barge-in interrupt sends turn/interrupt with threadId + turnId.
                got_first = asyncio.Event()
                collected: list[str] = []

                async def run_slow() -> None:
                    async for d in brain.stream_turn("SLOW_BARGE_IN"):
                        collected.append(d)
                        got_first.set()

                task = asyncio.create_task(run_slow())
                await asyncio.wait_for(got_first.wait(), timeout=3.0)
                interrupted = await brain.interrupt()
                self.assertTrue(interrupted)
                await asyncio.wait_for(task, timeout=3.0)
                self.assertEqual(collected, ["Starting a long "])

                logged = json.loads(interrupt_log.read_text(encoding="utf-8").strip())
                self.assertEqual(logged["threadId"], "thr_live_1")
                self.assertEqual(logged["turnId"], "turn_2")
            finally:
                await brain.close()
                store.close()


class JamHarnessIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_multi_step_tool_loop_mem0_and_jam_persona(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JamStore(Path(tmp) / "jam.db")
            mem0_stored: list[dict[str, Any]] = []

            def mem0_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/memory/health":
                    return httpx.Response(200, json={"ok": True, "backend": "mem0", "count": 2})
                if request.url.path == "/memory/search":
                    return httpx.Response(
                        200,
                        json={"results": [{"memory": "Alvin prefers crisp answers and runs core-hel1."}]},
                    )
                if request.url.path == "/memory/add":
                    body = json.loads(request.content.decode("utf-8"))
                    mem0_stored.append(body)
                    return httpx.Response(200, json={"id": "mem-1", "stored": [{"id": "mem-1"}]})
                if request.url.path == "/v1/nodes":
                    return httpx.Response(
                        200,
                        json=[{"hostname": "core-hel1", "tailscale_ip": "100.64.0.1", "status": "online"}],
                    )
                if request.url.path == "/v1/jobs":
                    return httpx.Response(200, json=[])
                return httpx.Response(404)

            async with httpx.AsyncClient(transport=httpx.MockTransport(mem0_handler)) as client:
                identity = JamIdentity(
                    memory_dir=Path(tmp) / "mem",
                    memory_url="http://mem0.local",
                    http_client=client,
                )
                tools = ToolRegistry(
                    store,
                    identity,
                    tether_url="http://mem0.local",
                    http_client=client,
                    tailscale_bin_finder=lambda: None,
                )
                brain = FakeScriptedBrain(
                    responses=[
                        # Turn 1: Hello, Hi.
                        ["Hey Alvin! ", "Good to hear you, what are we building?"],
                        # Turn 2: Who are you?
                        ["I'm Jam, your always-on sidekick on core-hel1. ", "Sharp opinions, fast hands, zero fluff."],
                        # Turn 3: Multi-step tool call (fleet_status -> natural spoken reply)
                        ['{"tool": "fleet_status", "args": {}}'],
                        ["core-hel1 is online and idle with zero active jobs. ", "Ready whenever you are."],
                    ]
                )
                harness = JamHarness(store=store, identity=identity, tools=tools, brain=brain)

                # Turn 1: "Hello, Hi."
                events_1 = [e async for e in harness.stream_turn("Hello, Hi.", source="voice")]
                self.assertIsInstance(events_1[0], JamTurnEvent)
                final_1 = events_1[-1]
                self.assertEqual(final_1["type"], "final")
                self.assertEqual(final_1["action"], "chat")
                self.assertNotIn("\u2014", final_1["text"])
                self.assertIn("Relevant memories:", brain.prompts_seen[0])

                # Turn 2: "Who are you?" stays in Jam's persona
                events_2 = [e async for e in harness.stream_turn("Who are you?", source="voice")]
                final_2 = events_2[-1]
                self.assertIn("Jam", final_2["text"])
                for forbidden in ("Codex", "Claude", "Grok", "language model"):
                    self.assertNotIn(forbidden, final_2["text"])

                # Turn 3: Multi-step tool loop
                events_3 = [e async for e in harness.stream_turn("How is the fleet looking?", source="voice")]
                types_3 = [e["type"] for e in events_3]
                self.assertIn("tool", types_3)
                self.assertIn("clause", types_3)
                self.assertEqual(types_3[-1], "final")
                tool_ev = next(e for e in events_3 if e["type"] == "tool")
                self.assertEqual(tool_ev["name"], "fleet_status")
                self.assertEqual(tool_ev["result"]["online_count"], 1)
                self.assertIn("core-hel1 is online", events_3[-1]["text"])

                # Proactive event + compaction + health
                harness.record_proactive_event("Build job on alvin-nix just succeeded.")
                for i in range(6):
                    store.append_turn("user", f"ping {i}")
                comp = await harness.compact_if_idle(min_turns=6)
                self.assertTrue(comp["compacted"])
                self.assertTrue(comp["mem0_saved"])
                self.assertGreaterEqual(len(mem0_stored), 1)

                health = await harness.health()
                self.assertTrue(health["ok"])
                self.assertTrue(health["mem0"]["ok"])
                self.assertEqual(health["fleet_count"], 1)
                self.assertEqual(health["thread_id"], "thr_fake_1")

            await harness.close()


if __name__ == "__main__":
    unittest.main()
