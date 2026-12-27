"""Unit and integration tests for the Tether Jarvis Voice Gateway."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

VOICE_DIR = Path(__file__).resolve().parent
if str(VOICE_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_DIR))

import orchestrator  # noqa: E402
import server  # noqa: E402


class SentenceChunkingTests(unittest.TestCase):
    def test_splits_multiple_sentences(self) -> None:
        text = "Two machines are online: MacBook and core-hel1. All clear! Ready?"
        self.assertEqual(
            server.split_sentences(text),
            [
                "Two machines are online: MacBook and core-hel1.",
                "All clear!",
                "Ready?",
            ],
        )

    def test_preserves_abbreviations_and_decimals(self) -> None:
        text = "Load is 1.25 on e.g. alvin-nix running v1.0. Everything looks healthy."
        self.assertEqual(
            server.split_sentences(text),
            [
                "Load is 1.25 on e.g. alvin-nix running v1.0.",
                "Everything looks healthy.",
            ],
        )

    def test_empty_string(self) -> None:
        self.assertEqual(server.split_sentences("   "), [])


class GpuDiscoveryAndFailoverTests(unittest.IsolatedAsyncioTestCase):
    async def test_pick_gpu_backends_filters_sorts_and_deduplicates(self) -> None:
        nodes = [
            {
                "id": "n1",
                "hostname": "friend-gpu",
                "tailscale_ip": "100.64.0.20",
                "status": "online",
                "cpu_load_1m": 4.0,
                "cpu_cores": 4,  # load 1.0
                "tags": ["voice-gpu", "gpu"],
            },
            {
                "id": "n2",
                "hostname": "alvin-nix",
                "tailscale_ip": "100.64.0.10",
                "status": "online",
                "cpu_load_1m": 1.0,
                "cpu_cores": 8,  # load 0.125 (lowest)
                "tags": ["voice-gpu"],
            },
            {
                "id": "n3",
                "hostname": "offline-gpu",
                "tailscale_ip": "100.64.0.30",
                "status": "offline",
                "cpu_load_1m": 0.0,
                "cpu_cores": 8,
                "tags": ["voice-gpu"],
            },
            {
                "id": "n4",
                "hostname": "macbook",
                "tailscale_ip": "100.64.0.40",
                "status": "online",
                "cpu_load_1m": 0.1,
                "cpu_cores": 8,
                "tags": ["laptop"],
            },
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/v1/nodes")
            return httpx.Response(200, json=nodes)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            with patch.dict(
                os.environ,
                {
                    "TETHER_SERVER": "http://tether.local:7420",
                    "VOICE_GPU_URLS": "http://100.64.0.10:8000, http://100.64.0.99:8000/",
                },
                clear=False,
            ):
                backends = await server.pick_gpu_backends(client=client)

        self.assertEqual(
            [b["url"] for b in backends],
            [
                "http://100.64.0.10:8000",  # alvin-nix (lowest load)
                "http://100.64.0.20:8000",  # friend-gpu
                "http://100.64.0.99:8000",  # static fallback (deduplicated)
            ],
        )
        self.assertEqual(backends[0]["name"], "alvin-nix")
        self.assertEqual(backends[1]["name"], "friend-gpu")

    async def test_stt_failover_to_second_gpu_node(self) -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            if request.url.host == "100.64.0.10":
                raise httpx.ConnectTimeout("alvin-nix unreachable")
            return httpx.Response(200, json={"text": "check cluster status"})

        backends = [
            {"name": "alvin-nix", "url": "http://100.64.0.10:8000", "load": 0.1},
            {"name": "friend-gpu", "url": "http://100.64.0.20:8000", "load": 0.5},
        ]
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            text, used = await server.transcribe_audio(
                b"fake-audio",
                backends=backends,
                client=client,
            )

        self.assertEqual(text, "check cluster status")
        self.assertEqual(used, "friend-gpu")
        self.assertEqual(len(calls), 2)

    async def test_tts_failover_to_second_gpu_node(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "100.64.0.10":
                return httpx.Response(503, text="overloaded")
            body = json.loads(request.content.decode())
            self.assertEqual(body["voice"], "bf_emma")
            return httpx.Response(200, content=b"ID3-fake-mp3-bytes")

        backends = [
            {"name": "alvin-nix", "url": "http://100.64.0.10:8000", "load": 0.1},
            {"name": "friend-gpu", "url": "http://100.64.0.20:8000", "load": 0.5},
        ]
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            audio, media_type, used = await server.synthesize_speech(
                "All clear.",
                voice="bf_emma",
                backends=backends,
                client=client,
            )

        self.assertEqual(audio, b"ID3-fake-mp3-bytes")
        self.assertEqual(media_type, "audio/mpeg")
        self.assertEqual(used, "friend-gpu")

    async def test_tts_raises_when_all_backends_fail(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        backends = [{"name": "alvin-nix", "url": "http://100.64.0.10:8000"}]
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            with self.assertRaises(server.NoGpuBackendError):
                await server.synthesize_speech("Hello", backends=backends, client=client)


class IntentRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_nodes_status_intent(self) -> None:
        nodes = [
            {"id": "1", "hostname": "MacBook Air", "status": "online"},
            {"id": "2", "hostname": "core-hel1", "status": "online"},
            {"id": "3", "hostname": "alvin-nix", "status": "offline"},
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/v1/nodes")
            return httpx.Response(200, json=nodes)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            res = await server.route_intent("What's online?", client=client)

        self.assertEqual(res.action, "status")
        self.assertIn("Two machines are online", res.reply)
        self.assertIn("MacBook Air and core-hel1", res.reply)

    async def test_jobs_intent(self) -> None:
        jobs = [
            {
                "id": "j1",
                "name": "refactor-auth",
                "runner": "codex",
                "status": "running",
                "created_at": "2026-12-27T11:00:00Z",
            },
            {
                "id": "j2",
                "name": "nightly-lint",
                "runner": "shell",
                "status": "queued",
                "created_at": "2026-12-27T10:00:00Z",
            },
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/v1/jobs")
            return httpx.Response(200, json=jobs)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            res = await server.route_intent("What's running?", client=client)

        self.assertEqual(res.action, "jobs")
        self.assertIn("1 running: refactor-auth", res.reply)
        self.assertIn("1 queued", res.reply)

    async def test_cancel_intent(self) -> None:
        jobs = [
            {
                "id": "job-old",
                "name": "old-job",
                "status": "succeeded",
                "created_at": "2026-12-27T09:00:00Z",
            },
            {
                "id": "job-live",
                "name": "build-release",
                "status": "running",
                "created_at": "2026-12-27T11:30:00Z",
            },
        ]
        canceled: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path == "/v1/jobs":
                return httpx.Response(200, json=jobs)
            if request.method == "POST" and request.url.path == "/v1/jobs/job-live/cancel":
                canceled.append("job-live")
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            res = await server.route_intent("Cancel", client=client)

        self.assertEqual(res.action, "cancel")
        self.assertEqual(canceled, ["job-live"])
        self.assertIn("build-release", res.reply)

    async def test_dispatch_intents_for_all_runners(self) -> None:
        cases = [
            ("Ask codex to fix the failing tests", "codex", "fix the failing tests"),
            ("run codex add retry logic", "codex", "add retry logic"),
            ("Ask grok to review the architecture", "grok", "review the architecture"),
            ("ask agy to scaffold the migration", "agy", "scaffold the migration"),
            ("run shell df -h", "shell", "df -h"),
            ("Refactor the scheduler loop", "codex", "Refactor the scheduler loop"),
            ("Ask codex to check cluster status", "codex", "check cluster status"),
        ]

        for utterance, expected_runner, expected_prompt in cases:
            submitted: list[dict] = []

            def handler(request: httpx.Request) -> httpx.Response:
                self.assertEqual(request.method, "POST")
                self.assertEqual(request.url.path, "/v1/jobs")
                body = json.loads(request.content.decode())
                submitted.append(body)
                return httpx.Response(
                    201,
                    json={"id": "job-123", "name": body["name"], "runner": body["runner"]},
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                res = await server.route_intent(utterance, client=client)

            self.assertEqual(res.action, "dispatch", msg=utterance)
            self.assertEqual(res.runner, expected_runner, msg=utterance)
            self.assertEqual(res.job_id, "job-123", msg=utterance)
            self.assertEqual(submitted[0]["runner"], expected_runner, msg=utterance)
            self.assertEqual(submitted[0]["prompt"], expected_prompt, msg=utterance)
            self.assertIn(expected_runner, res.reply)


class GatewayEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(server.app)

    def test_pwa_and_health_endpoints(self) -> None:
        with patch.object(server, "pick_gpu_backends", new=AsyncMock(return_value=[])):
            for path in ("/jam", "/jam/", "/jarvis", "/jarvis/"):
                r_html = self.client.get(path)
                self.assertEqual(r_html.status_code, 200, msg=path)
                self.assertIn("<title>Jam</title>", r_html.text, msg=path)
                self.assertIn("bf_emma", r_html.text, msg=path)

            for mpath in ("/jam/manifest.json", "/jarvis/manifest.json"):
                r_manifest = self.client.get(mpath)
                self.assertEqual(r_manifest.status_code, 200, msg=mpath)
                manifest = r_manifest.json()
                self.assertEqual(manifest["short_name"], "Jam")
                self.assertEqual(manifest["start_url"], "/jam")

            for hpath in ("/voice/health", "/jam/health"):
                r_health = self.client.get(hpath)
                self.assertEqual(r_health.status_code, 200, msg=hpath)
                body = r_health.json()
                self.assertTrue(body["ok"])
                self.assertEqual(body["name"], "Jam")
                self.assertEqual(body["default_voice"], "bf_emma")
                self.assertIn("gpu_backends", body)
                self.assertIn("jam", body)

    def test_session_history_reset_evals_and_triggers_endpoints(self) -> None:
        class FakeStore:
            def __init__(self) -> None:
                self.turns = [{"role": "user", "content": "Hey Jam"}]

            def recent_turns(self):
                return list(self.turns)

            def clear_turns(self):
                self.turns.clear()

            def list_evals(self):
                return [{"id": "e1", "score": 1.0}]

            def list_triggers(self):
                return [{"id": "t1", "name": "morning"}]

        class FakeHarness:
            def __init__(self) -> None:
                self.store = FakeStore()

            def health(self):
                return {"ok": True, "engine": "fake"}

        fake = FakeHarness()
        with patch.object(server, "harness", fake):
            for hpath in ("/voice/session/history", "/jam/history"):
                r_hist = self.client.get(hpath)
                self.assertEqual(r_hist.status_code, 200)
                self.assertEqual(len(r_hist.json()["messages"]), 1)

            r_evals = self.client.get("/jam/evals")
            self.assertEqual(r_evals.status_code, 200)
            self.assertEqual(r_evals.json()["evals"], [{"id": "e1", "score": 1.0}])

            r_triggers = self.client.get("/jam/triggers")
            self.assertEqual(r_triggers.status_code, 200)
            self.assertEqual(r_triggers.json()["triggers"], [{"id": "t1", "name": "morning"}])

            r_reset = self.client.post("/jam/reset")
            self.assertEqual(r_reset.status_code, 200)
            self.assertEqual(r_reset.json()["messages"], [])
            self.assertEqual(self.client.get("/voice/session/history").json()["messages"], [])

    def test_websocket_empty_transcript_is_silent(self) -> None:
        stream_called = False

        async def fake_stream_turn(user_text: str, source: str = "voice"):
            nonlocal stream_called
            stream_called = True
            yield {"type": "final", "text": "should not run"}

        with (
            patch.object(
                server, "transcribe_audio", new=AsyncMock(return_value=("", "alvin-nix"))
            ),
            patch.object(server, "synthesize_speech", new=AsyncMock()) as mock_tts,
            patch.object(server.harness, "stream_turn", side_effect=fake_stream_turn),
        ):
            with self.client.websocket_connect("/voice/session") as ws:
                ws.send_bytes(b"silent-audio-frame")
                msg1 = ws.receive_json()
                self.assertEqual(msg1["type"], "transcript")
                self.assertEqual(msg1["text"], "")
                msg2 = ws.receive_json()
                self.assertEqual(msg2["type"], "silence")
                msg3 = ws.receive_json()
                self.assertEqual(msg3["type"], "turn_done")
            mock_tts.assert_not_awaited()
            self.assertFalse(stream_called)

    def test_websocket_text_turn_browser_tts_fallback(self) -> None:
        async def fake_stream_turn(user_text: str, source: str = "voice"):
            self.assertEqual(source, "voice")
            yield {"type": "clause", "text": "Two machines are online."}
            yield {"type": "clause", "text": "All clear."}
            yield {"type": "final", "text": "Two machines are online. All clear.", "action": "status", "job_id": None}

        with (
            patch.object(server, "pick_gpu_backends", new=AsyncMock(return_value=[])),
            patch.object(server.harness, "stream_turn", side_effect=fake_stream_turn),
        ):
            with self.client.websocket_connect("/voice/session") as ws:
                ws.send_json({"type": "text", "text": "status"})
                msg1 = ws.receive_json()
                self.assertEqual(msg1["type"], "transcript")
                phase_msg = ws.receive_json()
                self.assertEqual(phase_msg["type"], "phase")
                self.assertEqual(phase_msg["phase"], "thinking")
                c1 = ws.receive_json()
                self.assertEqual(c1["type"], "reply_text")
                self.assertEqual(c1["text"], "Two machines are online.")
                self.assertFalse(c1["append"])
                self.assertTrue(c1["fallback_browser_tts"])
                c2 = ws.receive_json()
                self.assertEqual(c2["type"], "reply_text")
                self.assertEqual(c2["text"], "All clear.")
                self.assertTrue(c2["append"])
                self.assertTrue(c2["fallback_browser_tts"])
                done = ws.receive_json()
                self.assertEqual(done["type"], "turn_done")

    def test_websocket_streaming_clause_to_tts_pipelining(self) -> None:
        fake_backends = [{"name": "alvin-nix", "url": "http://100.64.0.10:8000", "load": 0.1}]

        async def fake_stream_turn(user_text: str, source: str = "voice"):
            yield {"type": "clause", "text": "First clause."}
            yield {"type": "clause", "text": "Second clause."}
            yield {"type": "final", "text": "First clause. Second clause.", "action": "chat", "job_id": None}

        with (
            patch.object(
                server, "pick_gpu_backends", new=AsyncMock(return_value=fake_backends)
            ),
            patch.object(server.harness, "stream_turn", side_effect=fake_stream_turn),
            patch.object(
                server,
                "synthesize_speech",
                new=AsyncMock(
                    side_effect=[
                        (b"audio-chunk-1", "audio/wav", "alvin-nix"),
                        (b"audio-chunk-2", "audio/wav", "alvin-nix"),
                    ]
                ),
            ),
        ):
            with self.client.websocket_connect("/voice/session") as ws:
                ws.send_json({"type": "config", "voice": "bf_emma"})
                ack = ws.receive_json()
                self.assertEqual(ack["type"], "config_ack")
                self.assertEqual(ack["config"]["voice"], "bf_emma")

                ws.send_json({"type": "text", "text": "hello jam"})
                self.assertEqual(ws.receive_json()["type"], "transcript")
                self.assertEqual(ws.receive_json()["type"], "phase")

                # Clause 1 arrives with audio immediately before clause 2
                r1 = ws.receive_json()
                self.assertEqual(r1["type"], "reply_text")
                self.assertEqual(r1["text"], "First clause.")
                self.assertFalse(r1["append"])
                self.assertFalse(r1["fallback_browser_tts"])
                self.assertEqual(r1["backend"], "alvin-nix")
                self.assertEqual(ws.receive_bytes(), b"audio-chunk-1")

                # Clause 2 arrives with append=True and its audio
                r2 = ws.receive_json()
                self.assertEqual(r2["type"], "reply_text")
                self.assertEqual(r2["text"], "Second clause.")
                self.assertTrue(r2["append"])
                self.assertEqual(ws.receive_bytes(), b"audio-chunk-2")

                self.assertEqual(ws.receive_json()["type"], "turn_done")

    def test_websocket_barge_in_calls_harness_interrupt(self) -> None:
        mock_interrupt = AsyncMock()
        with patch.object(server.harness, "interrupt", new=mock_interrupt):
            with self.client.websocket_connect("/voice/session") as ws:
                ws.send_json({"type": "barge_in"})
                ack = ws.receive_json()
                self.assertEqual(ack["type"], "barge_in_ack")
        mock_interrupt.assert_awaited_once()


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.session_file = Path(self._tmpdir.name) / "jarvis-session.json"
        self.orch = orchestrator.JarvisOrchestrator(session_file=self.session_file)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_greetings_and_casual_chat_never_dispatch_codex(self) -> None:
        dispatched: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            dispatched.append(f"{request.method} {request.url.path}")
            return httpx.Response(201, json={"id": "should-not-happen"})

        casual_utterances = [
            "Hello, Hi.",
            "Hey Jarvis",
            "Good morning!",
            "How are you?",
            "Just got back from grabbing coffee",
            "Nice weather outside today",
        ]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for utterance in casual_utterances:
                res = await self.orch.handle_turn(utterance, client=client, use_brain=False)
                self.assertEqual(res.action, "chat", msg=utterance)
                self.assertIsNone(res.job_id, msg=utterance)

        self.assertEqual(dispatched, [])

    async def test_multi_turn_session_retention_and_persistence(self) -> None:
        seen_histories: list[list[dict[str, str]]] = []

        async def fake_brain(messages, system_prompt, backends=None, client=None):
            seen_histories.append(list(messages))
            if len(seen_histories) == 1:
                return "Got it, we are focusing on the Tether voice gateway."
            return "Still focused on the Tether voice gateway, ready when you are."

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/nodes":
                return httpx.Response(200, json=[])
            if request.url.path == "/v1/jobs":
                return httpx.Response(200, json=[])
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch.object(orchestrator, "call_brain", new=fake_brain):
                r1 = await self.orch.handle_turn(
                    "We are working on the Tether voice gateway.", client=client, use_brain=True
                )
                r2 = await self.orch.handle_turn(
                    "What are we working on again?", client=client, use_brain=True
                )

        self.assertEqual(r1.action, "chat")
        self.assertEqual(r2.action, "chat")
        self.assertEqual(len(seen_histories[0]), 1)
        self.assertEqual(len(seen_histories[1]), 3)  # user1, assistant1, user2
        self.assertEqual(seen_histories[1][0]["content"], "We are working on the Tether voice gateway.")

        # Verify JSON persistence across restart
        reloaded = orchestrator.JarvisOrchestrator(session_file=self.session_file)
        self.assertEqual(len(reloaded.history()), 4)
        self.assertEqual(reloaded.history()[0]["content"], "We are working on the Tether voice gateway.")

    async def test_brain_tool_calls_dispatch_remember_cancel(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        def tether_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode()) if request.content else None
            calls.append((request.method, request.url.path, body))
            if request.method == "GET" and request.url.path == "/v1/nodes":
                return httpx.Response(200, json=[])
            if request.method == "GET" and request.url.path == "/v1/jobs":
                return httpx.Response(
                    200,
                    json=[{"id": "job-99", "name": "deploy-api", "status": "running", "created_at": "2026-12-27T12:00:00Z"}],
                )
            if request.method == "POST" and request.url.path == "/v1/jobs":
                return httpx.Response(201, json={"id": "job-42", "name": "voice-fix-auth", "runner": body["runner"]})
            if request.method == "POST" and request.url.path == "/v1/jobs/job-99/cancel":
                return httpx.Response(200, json={"ok": True})
            if request.method == "POST" and request.url.path == "/memory/add":
                return httpx.Response(200, json={"ok": True})
            if request.method == "POST" and request.url.path == "/memory/search":
                return httpx.Response(200, json={"results": []})
            return httpx.Response(404)

        tool_outputs = [
            json.dumps({
                "tool": "dispatch_job",
                "runner": "codex",
                "prompt": "fix auth middleware",
                "repo": "tether",
                "say": "On it, spinning up a codex worker for auth.",
            }),
            "```json\n" + json.dumps({
                "tool": "remember",
                "fact": "Alvin prefers concise spoken replies.",
                "say": "Got it, I'll remember that.",
            }) + "\n```",
            json.dumps({
                "tool": "cancel_job",
                "job_id": "job-99",
                "say": "Canceled deploy-api.",
            }),
        ]

        async with httpx.AsyncClient(transport=httpx.MockTransport(tether_handler)) as client:
            with patch.object(orchestrator, "call_brain", new=AsyncMock(side_effect=tool_outputs)):
                r_dispatch = await self.orch.handle_turn(
                    "Spin up codex to fix auth middleware",
                    client=client,
                    memory_client=client,
                    use_brain=True,
                )
                r_remember = await self.orch.handle_turn(
                    "Remember that I prefer concise spoken replies",
                    client=client,
                    memory_client=client,
                    use_brain=True,
                )
                r_cancel = await self.orch.handle_turn(
                    "Cancel the deploy job",
                    client=client,
                    memory_client=client,
                    use_brain=True,
                )

        self.assertEqual(r_dispatch.action, "dispatch")
        self.assertEqual(r_dispatch.job_id, "job-42")
        self.assertEqual(r_dispatch.runner, "codex")
        self.assertIn("spinning up", r_dispatch.reply)

        self.assertEqual(r_remember.action, "memory_add")
        self.assertEqual(r_remember.reply, "Got it, I'll remember that.")

        self.assertEqual(r_cancel.action, "cancel")
        self.assertEqual(r_cancel.job_id, "job-99")
        self.assertEqual(r_cancel.reply, "Canceled deploy-api.")

    async def test_graceful_fallback_when_chat_completions_unavailable(self) -> None:
        def brain_down_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"detail": "No local brain available"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(brain_down_handler)) as brain_client:
            with patch.dict(
                os.environ,
                {"JARVIS_LLM_URL": "http://127.0.0.1:9999", "JARVIS_BRAIN_CLI": "none"},
                clear=False,
            ):
                reply = await orchestrator.call_brain(
                    [{"role": "user", "content": "Hello, Hi."}],
                    "You are Jarvis.",
                    backends=[{"name": "alvin-nix", "url": "http://100.64.0.10:8000"}],
                    client=brain_client,
                )
        self.assertIsNone(reply)

        # Full handle_turn falls back cleanly without crashing or dispatching
        def tether_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/nodes":
                return httpx.Response(200, json=[])
            if request.url.path == "/v1/jobs":
                return httpx.Response(200, json=[])
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(tether_handler)) as client:
            with patch.object(orchestrator, "call_brain", new=AsyncMock(return_value=None)):
                res = await self.orch.handle_turn("Hello, Hi.", client=client, use_brain=True)
        self.assertEqual(res.action, "chat")
        self.assertEqual(res.brain, "deterministic")
        self.assertIsNone(res.job_id)

    def test_merge_fleet_nodes_combines_tether_and_tailscale(self) -> None:
        tether_nodes = [
            {
                "id": "n1",
                "hostname": "lemons-macbook-air",
                "tailscale_ip": "100.64.0.10",
                "status": "online",
                "tags": ["voice-gpu"],
            }
        ]
        ts_peers = [
            {
                "hostname": "lemons-macbook-air",
                "tailscale_ip": "100.64.0.10",
                "os": "macOS",
                "online": True,
            },
            {
                "hostname": "core-hel1",
                "tailscale_ip": "100.64.0.2",
                "os": "linux",
                "online": True,
            },
            {
                "hostname": "alvin-nix",
                "tailscale_ip": "100.64.0.3",
                "os": "linux",
                "online": False,
            },
        ]
        merged = orchestrator.merge_fleet_nodes(tether_nodes, ts_peers)
        self.assertEqual(len(merged), 3)
        by_name = {m["hostname"]: m for m in merged}
        self.assertTrue(by_name["lemons-macbook-air"]["tether_agent"])
        self.assertEqual(by_name["lemons-macbook-air"]["os"], "macOS")
        self.assertFalse(by_name["core-hel1"]["tether_agent"])
        self.assertTrue(by_name["core-hel1"]["online"])
        self.assertFalse(by_name["alvin-nix"]["online"])


class LocalChotuAndMetricsTests(unittest.IsolatedAsyncioTestCase):
    async def test_synthesize_chotu_local_encodes_wav_and_caches_backend(self) -> None:
        init_calls: list[tuple[str, str]] = []
        voice_calls: list[str] = []

        class FakeOnnxBackend:
            sample_rate = 24000

            def __init__(self, model_path: str, vocab_path: str) -> None:
                init_calls.append((model_path, vocab_path))

            def synthesize(self, text: str, voice: str, voice_path: str):
                return np.linspace(-0.5, 0.5, 480, dtype=np.float32)

        fake_mod = types.ModuleType("chotu_tts")
        fake_mod.OnnxBackend = FakeOnnxBackend
        fake_mod.get_onnx_model_path = lambda variant: f"/fake/{variant}.onnx"
        fake_mod.get_vocab_path = lambda: "/fake/vocab.json"

        def _fake_voice_path(v: str) -> str:
            voice_calls.append(v)
            return f"/fake/{v}.npy"

        fake_mod.get_voice_path = _fake_voice_path

        with (
            patch.dict(sys.modules, {"chotu_tts": fake_mod}),
            patch.object(server, "_chotu_backend", None),
            patch.object(server, "_chotu_voice_paths", {}),
            patch.object(server, "_chotu_available", return_value=True),
            patch.dict(os.environ, {"TTS_LOCAL_FIRST": "true"}, clear=False),
        ):
            audio1, media_type1, backend1 = await server.synthesize_speech(
                "Hello there.", voice="bf_emma"
            )
            audio2, media_type2, backend2 = await server.synthesize_speech(
                "Second sentence.", voice="bf_emma"
            )

        self.assertEqual(media_type1, "audio/wav")
        self.assertEqual(backend1, "chotu-local")
        self.assertEqual(media_type2, "audio/wav")
        self.assertEqual(backend2, "chotu-local")
        self.assertEqual(audio1[:4], b"RIFF")
        with wave.open(io.BytesIO(audio1), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 480)
        # Backend and voice path should be cached across calls
        self.assertEqual(len(init_calls), 1)
        self.assertEqual(voice_calls, ["bf_emma"])

    async def test_tts_local_first_false_uses_gpu_backend(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"GPU-AUDIO", headers={"content-type": "audio/wav"})

        fake_backends = [{"name": "mac-mlx", "url": "http://100.64.0.10:8000", "load": 0.1}]
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            with (
                patch.object(server, "_chotu_available", return_value=True),
                patch.object(server, "_synthesize_chotu_local", return_value=b"RIFF-local") as mock_local,
                patch.object(server, "pick_gpu_backends", new=AsyncMock(return_value=fake_backends)),
                patch.dict(os.environ, {"TTS_LOCAL_FIRST": "false"}, clear=False),
            ):
                audio, media_type, backend = await server.synthesize_speech(
                    "GPU only.", voice="bf_emma", client=client
                )

        mock_local.assert_not_called()
        self.assertEqual(audio, b"GPU-AUDIO")
        self.assertEqual(media_type, "audio/wav")
        self.assertEqual(backend, "mac-mlx")

    def test_health_reports_local_tts(self) -> None:
        client = TestClient(server.app)
        with (
            patch.object(server, "pick_gpu_backends", new=AsyncMock(return_value=[])),
            patch.object(server, "_chotu_available", return_value=True),
        ):
            for path in ("/voice/health", "/jam/health"):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["local_tts"], "chotu-tts")

        with (
            patch.object(server, "pick_gpu_backends", new=AsyncMock(return_value=[])),
            patch.object(server, "_chotu_available", return_value=False),
        ):
            for path in ("/voice/health", "/jam/health"):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200)
                self.assertIsNone(resp.json()["local_tts"])

    def test_websocket_turn_done_includes_latency_metrics(self) -> None:
        client = TestClient(server.app)

        async def fake_stream_turn(user_text: str, source: str = "voice"):
            yield {"type": "clause", "text": "All systems nominal."}
            yield {"type": "final", "text": "All systems nominal.", "action": "chat", "job_id": None}

        with (
            patch.object(server, "pick_gpu_backends", new=AsyncMock(return_value=[])),
            patch.object(server, "_chotu_available", return_value=True),
            patch.object(server, "_synthesize_chotu_local", return_value=b"RIFF-chotu-wav"),
            patch.object(server, "transcribe_audio", new=AsyncMock(return_value=("status check", "mac-mlx"))),
            patch.object(server.harness, "stream_turn", side_effect=fake_stream_turn),
            patch.dict(os.environ, {"TTS_LOCAL_FIRST": "true"}, clear=False),
        ):
            with client.websocket_connect("/voice/session") as ws:
                ws.send_bytes(b"fake-audio-payload")
                t_msg = ws.receive_json()
                self.assertEqual(t_msg["type"], "transcript")
                self.assertEqual(t_msg["text"], "status check")
                self.assertEqual(ws.receive_json()["type"], "phase")
                reply = ws.receive_json()
                self.assertEqual(reply["type"], "reply_text")
                self.assertEqual(reply["backend"], "chotu-local")
                self.assertEqual(reply["media_type"], "audio/wav")
                self.assertFalse(reply["fallback_browser_tts"])
                self.assertEqual(ws.receive_bytes(), b"RIFF-chotu-wav")
                done = ws.receive_json()
                self.assertEqual(done["type"], "turn_done")
                metrics = done.get("metrics")
                self.assertIsInstance(metrics, dict)
                self.assertIsInstance(metrics["stt_ms"], (int, float))
                self.assertIsInstance(metrics["first_clause_ms"], (int, float))
                self.assertIsInstance(metrics["tts_first_ms"], (int, float))
                self.assertIsInstance(metrics["total_ms"], (int, float))
                self.assertEqual(metrics["tts_backend"], "chotu-local")


if __name__ == "__main__":
    unittest.main()
