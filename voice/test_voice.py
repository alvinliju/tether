"""Unit and integration tests for the Tether Jarvis Voice Gateway."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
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
            self.assertEqual(body["voice"], "am_adam")
            return httpx.Response(200, content=b"ID3-fake-mp3-bytes")

        backends = [
            {"name": "alvin-nix", "url": "http://100.64.0.10:8000", "load": 0.1},
            {"name": "friend-gpu", "url": "http://100.64.0.20:8000", "load": 0.5},
        ]
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            audio, media_type, used = await server.synthesize_speech(
                "All clear.",
                voice="am_adam",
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
            r_html = self.client.get("/jarvis")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("Jarvis", r_html.text)

            r_manifest = self.client.get("/jarvis/manifest.json")
            self.assertEqual(r_manifest.status_code, 200)
            self.assertEqual(r_manifest.json()["short_name"], "Jarvis")

            r_health = self.client.get("/voice/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertTrue(r_health.json()["ok"])
            self.assertEqual(r_health.json()["default_voice"], "am_adam")
            self.assertIn("brain_mode", r_health.json())

    def test_session_history_and_reset_endpoints(self) -> None:
        server.orchestrator.reset()
        server.orchestrator.session.add_message("user", "Hey Jarvis")
        server.orchestrator.record_proactive_event("Build finished cleanly.")

        r_hist = self.client.get("/voice/session/history")
        self.assertEqual(r_hist.status_code, 200)
        msgs = r_hist.json()["messages"]
        self.assertEqual(len(msgs), 2)
        self.assertIn("Build finished cleanly.", msgs[1]["content"])

        r_reset = self.client.post("/voice/session/reset")
        self.assertEqual(r_reset.status_code, 200)
        self.assertEqual(r_reset.json()["messages"], [])
        self.assertEqual(self.client.get("/voice/session/history").json()["messages"], [])

    def test_websocket_empty_transcript_is_silent(self) -> None:
        with (
            patch.object(
                server, "transcribe_audio", new=AsyncMock(return_value=("", "alvin-nix"))
            ),
            patch.object(server, "synthesize_speech", new=AsyncMock()) as mock_tts,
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

    def test_websocket_text_turn_browser_tts_fallback(self) -> None:
        with (
            patch.object(server, "pick_gpu_backends", new=AsyncMock(return_value=[])),
            patch.object(
                server,
                "route_intent",
                new=AsyncMock(
                    return_value=server.IntentResult(
                        reply="Two machines are online. All clear.",
                        action="status",
                    )
                ),
            ),
        ):
            with self.client.websocket_connect("/voice/session") as ws:
                ws.send_json({"type": "text", "text": "status"})
                msg1 = ws.receive_json()
                self.assertEqual(msg1["type"], "transcript")
                ack_msg = ws.receive_json()
                self.assertEqual(ack_msg["type"], "ack")
                phase_msg = ws.receive_json()
                self.assertEqual(phase_msg["type"], "phase")
                self.assertEqual(phase_msg["phase"], "thinking")
                msg2 = ws.receive_json()
                self.assertEqual(msg2["type"], "reply_text")
                self.assertTrue(msg2["fallback_browser_tts"])
                msg3 = ws.receive_json()
                self.assertEqual(msg3["type"], "turn_done")

    def test_websocket_text_turn_streams_gpu_audio_sentences(self) -> None:
        fake_backends = [{"name": "alvin-nix", "url": "http://100.64.0.10:8000", "load": 0.1}]
        with (
            patch.object(
                server, "pick_gpu_backends", new=AsyncMock(return_value=fake_backends)
            ),
            patch.object(
                server,
                "route_intent",
                new=AsyncMock(
                    return_value=server.IntentResult(
                        reply="First sentence. Second sentence.",
                        action="status",
                    )
                ),
            ),
            patch.object(
                server,
                "synthesize_speech",
                new=AsyncMock(
                    side_effect=[
                        (b"audio-chunk-1", "audio/mpeg", "alvin-nix"),
                        (b"audio-chunk-2", "audio/mpeg", "alvin-nix"),
                    ]
                ),
            ),
        ):
            with self.client.websocket_connect("/voice/session") as ws:
                ws.send_json({"type": "config", "voice": "af_heart"})
                ack = ws.receive_json()
                self.assertEqual(ack["type"], "config_ack")
                self.assertEqual(ack["config"]["voice"], "af_heart")

                ws.send_json({"type": "text", "text": "status"})
                self.assertEqual(ws.receive_json()["type"], "transcript")
                self.assertEqual(ws.receive_json()["type"], "ack")
                self.assertEqual(ws.receive_json()["type"], "phase")
                reply_msg = ws.receive_json()
                self.assertEqual(reply_msg["type"], "reply_text")
                self.assertFalse(reply_msg["fallback_browser_tts"])
                self.assertEqual(reply_msg["backend"], "alvin-nix")
                self.assertEqual(ws.receive_bytes(), b"audio-chunk-1")
                self.assertEqual(ws.receive_bytes(), b"audio-chunk-2")
                self.assertEqual(ws.receive_json()["type"], "turn_done")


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


if __name__ == "__main__":
    unittest.main()
