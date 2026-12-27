"""Unit and integration tests for the Tether Memory Service and Voice memory hooks."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

MEMORY_DIR = Path(__file__).resolve().parent
MEMORY_SERVER_PATH = MEMORY_DIR / "server.py"
VOICE_SERVER_PATH = MEMORY_DIR.parent / "voice" / "server.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mem_server = _load_module("tether_memory_server", MEMORY_SERVER_PATH)
voice_server = _load_module("tether_voice_server", VOICE_SERVER_PATH)


class MemoryServiceEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "memories.sqlite3"
        self.env_patch = patch.dict(
            os.environ,
            {
                "MEMORY_DB_PATH": str(self.db_path),
                "MEMORY_BACKEND": "sqlite",
                "MEMORY_DISABLE_EMBEDDINGS": "1",
                "MEMORY_EXTRACTOR_CMD": "",
                "OPENAI_API_KEY": "",
            },
            clear=False,
        )
        self.env_patch.start()
        mem_server.set_store(mem_server.LocalHybridStore(db_path=self.db_path))
        self.client = TestClient(mem_server.app)

    def tearDown(self) -> None:
        mem_server.set_store(None)
        self.env_patch.stop()
        self._tmpdir.cleanup()

    def test_health_zero_api_key(self) -> None:
        resp = self.client.get("/memory/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["backend"], "sqlite-hybrid")
        self.assertEqual(data["count"], 0)

    def test_add_get_all_delete_and_persistence(self) -> None:
        # Empty text rejected
        bad = self.client.post("/memory/add", json={"text": "   "})
        self.assertEqual(bad.status_code, 400)

        r1 = self.client.post(
            "/memory/add",
            json={
                "text": "Alvin deploys Tether on Hetzner core-hel1 using NixOS.",
                "user_id": "alvin",
                "source": "voice",
                "metadata": {"topic": "infra"},
            },
        )
        self.assertEqual(r1.status_code, 200)
        body1 = r1.json()
        self.assertTrue(body1["id"])
        self.assertEqual(len(body1["stored"]), 1)
        self.assertEqual(body1["stored"][0]["source"], "voice")
        self.assertEqual(body1["stored"][0]["metadata"], {"topic": "infra"})

        # Add for another user to verify isolation
        self.client.post(
            "/memory/add",
            json={"text": "Bob likes green tea.", "user_id": "bob", "source": "cli"},
        )

        all_alvin = self.client.get("/memory/all", params={"user_id": "alvin", "limit": 50})
        self.assertEqual(all_alvin.status_code, 200)
        mems = all_alvin.json()["memories"]
        self.assertEqual(len(mems), 1)
        self.assertIn("core-hel1", mems[0]["text"])

        # Re-open store from disk to verify SQLite persistence
        mem_server.set_store(mem_server.LocalHybridStore(db_path=self.db_path))
        health = self.client.get("/memory/health").json()
        self.assertEqual(health["count"], 2)

        # Delete existing -> 204, delete again -> 404
        mem_id = body1["id"]
        d1 = self.client.delete(f"/memory/{mem_id}")
        self.assertEqual(d1.status_code, 204)
        d2 = self.client.delete(f"/memory/{mem_id}")
        self.assertEqual(d2.status_code, 404)

    def test_hybrid_tfidf_search_ranking_and_isolation(self) -> None:
        facts = [
            "Alvin prefers dark roast espresso every morning.",
            "GPU voice worker runs Parakeet STT and Kokoro TTS on alvin-nix.",
            "Hetzner server core-hel1 runs PostgreSQL 16 with pgvector.",
            "Tailscale mesh connects MacBook Air and alvin-nix.",
        ]
        for f in facts:
            resp = self.client.post(
                "/memory/add",
                json={"text": f, "user_id": "alvin", "source": "voice"},
            )
            self.assertEqual(resp.status_code, 200)

        self.client.post(
            "/memory/add",
            json={"text": "Secret espresso recipe for guest.", "user_id": "guest", "source": "api"},
        )

        # Search for GPU voice worker
        res = self.client.post(
            "/memory/search",
            json={"query": "Kokoro TTS voice worker", "user_id": "alvin", "limit": 2},
        )
        self.assertEqual(res.status_code, 200)
        results = res.json()["results"]
        self.assertGreaterEqual(len(results), 1)
        self.assertIn("Kokoro TTS", results[0]["text"])
        self.assertGreater(results[0]["score"], 0.2)
        self.assertEqual(results[0]["source"], "voice")
        self.assertTrue(results[0]["created_at"].endswith("Z"))

        # Search for espresso (must not leak guest's memory)
        res2 = self.client.post(
            "/memory/search",
            json={"query": "espresso preference", "user_id": "alvin", "limit": 5},
        )
        texts = [r["text"] for r in res2.json()["results"]]
        self.assertTrue(any("dark roast espresso" in t for t in texts))
        self.assertFalse(any("guest" in t for t in texts))

        # Unrelated query returns empty list
        res3 = self.client.post(
            "/memory/search",
            json={"query": "quantum submarine bananas", "user_id": "alvin", "limit": 5},
        )
        self.assertEqual(res3.json()["results"], [])

    def test_cli_extractor_splits_facts_and_falls_back_on_error(self) -> None:
        # Mock CLI that prints a JSON array of extracted atomic facts
        py_ok = (
            f"{sys.executable} -c "
            "'import json; print(json.dumps([\"User uses NixOS\", \"User likes Rust\"]))'"
        )
        with patch.dict(os.environ, {"MEMORY_EXTRACTOR_CMD": py_ok}, clear=False):
            r = self.client.post(
                "/memory/add",
                json={"text": "I use NixOS and I like Rust.", "user_id": "alvin", "source": "cli"},
            )
        self.assertEqual(r.status_code, 200)
        stored = r.json()["stored"]
        self.assertEqual(len(stored), 2)
        self.assertEqual([s["text"] for s in stored], ["User uses NixOS", "User likes Rust"])

        # Failing CLI falls back cleanly to original text
        py_fail = f"{sys.executable} -c 'import sys; sys.exit(1)'"
        with patch.dict(os.environ, {"MEMORY_EXTRACTOR_CMD": py_fail}, clear=False):
            r2 = self.client.post(
                "/memory/add",
                json={"text": "Fallback fact preserved.", "user_id": "alvin", "source": "cli"},
            )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["stored"][0]["text"], "Fallback fact preserved.")


class Mem0WrapperTests(unittest.TestCase):
    def test_mem0_backend_store_wrapper(self) -> None:
        class FakeMem0:
            def __init__(self) -> None:
                self.items: dict[str, dict] = {}

            def add(self, text: str, user_id: str = "alvin", metadata: dict | None = None):
                mid = f"m-{len(self.items) + 1}"
                self.items[mid] = {
                    "id": mid,
                    "memory": text,
                    "user_id": user_id,
                    "metadata": metadata or {},
                    "created_at": "2026-12-27T12:00:00Z",
                }
                return {"results": [self.items[mid]]}

            def search(self, query: str, user_id: str = "alvin", limit: int = 5):
                hits = [
                    {**v, "score": 0.91}
                    for v in self.items.values()
                    if v["user_id"] == user_id and query.lower() in v["memory"].lower()
                ]
                return {"results": hits[:limit]}

            def get_all(self, user_id: str = "alvin"):
                return {
                    "results": [v for v in self.items.values() if v["user_id"] == user_id]
                }

            def delete(self, memory_id: str):
                if memory_id not in self.items:
                    raise KeyError(memory_id)
                del self.items[memory_id]

        store = mem_server.Mem0BackendStore(FakeMem0(), backend_name="mem0-ollama")
        added = store.add("Alvin loves Tailscale", user_id="alvin", source="voice")
        self.assertEqual(len(added), 1)
        self.assertEqual(store.count("alvin"), 1)

        found = store.search("Tailscale", user_id="alvin", limit=3)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["score"], 0.91)
        self.assertEqual(found[0]["source"], "voice")

        self.assertTrue(store.delete(added[0]["id"]))
        self.assertFalse(store.delete("nonexistent"))


class VoiceMemoryHookIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "voice_mem.sqlite3"
        mem_server.set_store(mem_server.LocalHybridStore(db_path=self.db_path))

    def tearDown(self) -> None:
        mem_server.set_store(None)
        self._tmpdir.cleanup()

    async def test_voice_remember_recall_and_dispatch_context_injection(self) -> None:
        mem_transport = httpx.ASGITransport(app=mem_server.app)
        submitted_jobs: list[dict] = []

        def tether_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/v1/jobs")
            body = json.loads(request.content.decode())
            submitted_jobs.append(body)
            return httpx.Response(
                201,
                json={"id": "job-42", "name": body["name"], "runner": body["runner"]},
            )

        tether_transport = httpx.MockTransport(tether_handler)

        with patch.dict(
            os.environ,
            {"MEMORY_URL": "http://memory.local", "MEMORY_USER_ID": "alvin"},
            clear=False,
        ):
            async with (
                httpx.AsyncClient(transport=tether_transport) as tether_client,
                httpx.AsyncClient(transport=mem_transport) as mem_client,
            ):
                # 1. Remember via voice
                r_add = await voice_server.route_intent(
                    "Remember that our production database is PostgreSQL 16 on core-hel1",
                    client=tether_client,
                    memory_client=mem_client,
                )
                self.assertEqual(r_add.action, "memory_add")
                self.assertEqual(r_add.reply, "Got it, I'll remember that.")

                # 2. Recall via voice
                r_rec = await voice_server.route_intent(
                    "What do you remember about our production database?",
                    client=tether_client,
                    memory_client=mem_client,
                )
                self.assertEqual(r_rec.action, "memory_search")
                self.assertIn("PostgreSQL 16", r_rec.reply)
                self.assertIn("core-hel1", r_rec.reply)

                # 3. Recall with "recall ..." phrasing
                r_rec2 = await voice_server.route_intent(
                    "Recall core-hel1",
                    client=tether_client,
                    memory_client=mem_client,
                )
                self.assertEqual(r_rec2.action, "memory_search")
                self.assertIn("PostgreSQL 16", r_rec2.reply)

                # 4. Dispatch job injects relevant memories into prompt
                r_disp = await voice_server.route_intent(
                    "Ask codex to tune the production database indexes",
                    client=tether_client,
                    memory_client=mem_client,
                )
                self.assertEqual(r_disp.action, "dispatch")
                self.assertEqual(len(submitted_jobs), 1)
                self.assertIn("tune the production database indexes", submitted_jobs[0]["prompt"])
                self.assertIn("Relevant memories:", submitted_jobs[0]["prompt"])
                self.assertIn("PostgreSQL 16 on core-hel1", submitted_jobs[0]["prompt"])

    async def test_dispatch_never_blocks_when_memory_service_is_down(self) -> None:
        submitted_jobs: list[dict] = []

        def tether_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode())
            submitted_jobs.append(body)
            return httpx.Response(
                201,
                json={"id": "job-99", "name": body["name"], "runner": body["runner"]},
            )

        def broken_mem_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("memory service down")

        with patch.dict(os.environ, {"MEMORY_URL": "http://memory.local"}, clear=False):
            async with (
                httpx.AsyncClient(transport=httpx.MockTransport(tether_handler)) as tether_client,
                httpx.AsyncClient(transport=httpx.MockTransport(broken_mem_handler)) as mem_client,
            ):
                res = await voice_server.route_intent(
                    "Ask codex to run unit tests",
                    client=tether_client,
                    memory_client=mem_client,
                )

        self.assertEqual(res.action, "dispatch")
        self.assertEqual(res.job_id, "job-99")
        self.assertEqual(submitted_jobs[0]["prompt"], "run unit tests")


if __name__ == "__main__":
    unittest.main()
