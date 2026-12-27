"""Unit and integration tests for the Tether Jarvis Voice Gateway."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

VOICE_DIR = Path(__file__).resolve().parent
if str(VOICE_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_DIR))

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


if __name__ == "__main__":
    unittest.main()
