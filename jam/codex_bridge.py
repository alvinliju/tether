"""Streaming brain bridges: warm persistent Codex app-server and OpenAI-compatible SSE."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from .store import JamStore

DEFAULT_CODEX_CMD = ["codex", "app-server", "--listen", "stdio://"]


class JamBrain(ABC):
    """Abstract streaming brain interface for Jam."""

    @abstractmethod
    async def stream_turn(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        """Yield streamed text deltas for a single model turn."""
        raise NotImplementedError
        yield ""  # pragma: no cover

    @abstractmethod
    async def interrupt(self) -> bool:
        """Interrupt any currently active turn."""
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        """Release underlying subprocess or HTTP resources."""
        raise NotImplementedError

    @abstractmethod
    def status(self) -> dict[str, Any]:
        """Return health/status metadata for the brain."""
        raise NotImplementedError


def _extract_id(obj: Any, *keys: str) -> str | None:
    if not isinstance(obj, dict):
        return None
    for k in keys:
        val = obj.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            nested = val.get("id")
            if isinstance(nested, str) and nested.strip():
                return nested.strip()
    return None


class CodexAppServerBrain(JamBrain):
    """Warm persistent `codex app-server --listen stdio://` JSON-RPC 2.0 streaming client."""

    def __init__(
        self,
        store: JamStore,
        *,
        system_prompt: str = "",
        workdir: str | Path | None = None,
        command: list[str] | None = None,
        effort: str = "low",
        rpc_timeout: float = 15.0,
    ) -> None:
        self.store = store
        self.system_prompt = system_prompt
        self.workdir = str(Path(workdir).resolve()) if workdir else os.getcwd()
        self.effort = effort
        self.rpc_timeout = rpc_timeout
        if command is not None:
            self.command = list(command)
        else:
            env_cmd = os.getenv("JAM_CODEX_CMD", "").strip()
            self.command = shlex.split(env_cmd) if env_cmd else list(DEFAULT_CODEX_CMD)

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()

        self.thread_id: str | None = self.store.get_kv("codex_thread_id")
        self.active_turn_id: str | None = None
        self._turn_queue: asyncio.Queue[dict[str, Any] | None] | None = None
        self._interrupted = False
        self._restart_count = 0

    def _is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def status(self) -> dict[str, Any]:
        return {
            "kind": "codex-app-server",
            "alive": self._is_alive(),
            "thread_id": self.thread_id,
            "active_turn_id": self.active_turn_id,
            "restarts": self._restart_count,
        }

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if not self._is_alive() or self._proc is None or self._proc.stdin is None:
            raise RuntimeError("codex app-server process is not running")
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(line)
            await self._proc.stdin.drain()

    async def _rpc_call(
        self,
        method: str,
        params: dict[str, Any],
        timeout: float | None = None,
    ) -> dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        try:
            await self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": method,
                    "params": params,
                }
            )
            result = await asyncio.wait_for(fut, timeout=timeout or self.rpc_timeout)
            return result
        finally:
            self._pending.pop(req_id, None)

    async def _rpc_notify(self, method: str, params: dict[str, Any]) -> None:
        await self._send_json(
            {
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
            }
        )

    async def _reader_loop(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                if "id" in msg and ("result" in msg or "error" in msg):
                    req_id = msg.get("id")
                    fut = self._pending.get(req_id)
                    if fut is not None and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            detail = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            fut.set_exception(RuntimeError(f"JSON-RPC error: {detail}"))
                        else:
                            res = msg.get("result")
                            fut.set_result(res if isinstance(res, dict) else {"value": res})
                    continue

                method = msg.get("method")
                params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                if method == "turn/started":
                    tid = _extract_id(params, "turnId", "turn", "id")
                    if tid:
                        self.active_turn_id = tid
                if self._turn_queue is not None and isinstance(method, str):
                    await self._turn_queue.put({"method": method, "params": params})
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        finally:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(RuntimeError("codex app-server exited unexpectedly"))
            self._pending.clear()
            if self._turn_queue is not None:
                await self._turn_queue.put(None)

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    logger.warning("[codex-app-server stderr] %s", text[:300])
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def ensure_started(self, system_prompt: str | None = None) -> None:
        """Ensure the warm app-server subprocess is alive and initialized with a thread."""
        async with self._start_lock:
            if system_prompt:
                self.system_prompt = system_prompt
            if self._is_alive() and self.thread_id:
                return

            if self._proc is not None:
                self._restart_count += 1
                await self._cleanup_proc()

            exe = self.command[0]
            if not os.path.isabs(exe) and shutil.which(exe) is None:
                raise FileNotFoundError(f"Codex executable not found: {exe}")

            child_env = os.environ.copy()
            home_dir = child_env.get("HOME", "")
            if home_dir and os.path.isdir(home_dir) and os.access(home_dir, os.W_OK):
                tmp_dir = os.path.join(home_dir, "tmp")
                os.makedirs(tmp_dir, exist_ok=True)
                child_env["TMPDIR"] = tmp_dir
                child_env["CODEX_HOME"] = os.path.join(home_dir, ".codex")

            proc = await asyncio.create_subprocess_exec(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=child_env,
                limit=10 * 1024 * 1024,
            )
            self._proc = proc
            self._next_id = 0
            self._pending.clear()
            self._reader_task = asyncio.create_task(self._reader_loop(proc))
            self._stderr_task = asyncio.create_task(self._drain_stderr(proc))

            # 1. initialize
            await self._rpc_call(
                "initialize",
                {"clientInfo": {"name": "jam", "version": "0.1.0"}},
            )
            # 2. initialized notification
            await self._rpc_notify("initialized", {})

            # 3. thread/resume (if persisted) else thread/start
            saved_tid = self.store.get_kv("codex_thread_id") or self.thread_id
            thread_params: dict[str, Any] = {
                "cwd": self.workdir,
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "baseInstructions": self.system_prompt,
            }
            res: dict[str, Any] | None = None
            if saved_tid:
                try:
                    res = await self._rpc_call(
                        "thread/resume",
                        {"threadId": saved_tid, **thread_params},
                    )
                except Exception:
                    res = None

            if res is None:
                res = await self._rpc_call("thread/start", thread_params)

            tid = _extract_id(res, "threadId", "thread", "id") or saved_tid
            if not tid:
                raise RuntimeError(f"codex app-server did not return a threadId: {res}")
            self.thread_id = tid
            self.store.set_kv("codex_thread_id", tid)

    async def stream_turn(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        del history  # Codex thread maintains its own conversation state.
        await self.ensure_started(system_prompt=system_prompt or self.system_prompt)
        assert self.thread_id is not None

        self._interrupted = False
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._turn_queue = queue
        self.active_turn_id = None

        try:
            try:
                start_res = await self._rpc_call(
                    "turn/start",
                    {
                        "threadId": self.thread_id,
                        "input": [{"type": "text", "text": prompt}],
                        "effort": self.effort,
                    },
                )
            except Exception:
                # Auto-restart once if the persistent process died between turns.
                await self._cleanup_proc()
                await self.ensure_started(system_prompt=system_prompt or self.system_prompt)
                assert self.thread_id is not None
                self._turn_queue = queue
                start_res = await self._rpc_call(
                    "turn/start",
                    {
                        "threadId": self.thread_id,
                        "input": [{"type": "text", "text": prompt}],
                        "effort": self.effort,
                    },
                )

            tid = _extract_id(start_res, "turnId", "turn", "id")
            if tid:
                self.active_turn_id = tid

            while True:
                event = await queue.get()
                if event is None:
                    break
                method = event.get("method", "")
                params = event.get("params") or {}
                if method == "item/agentMessage/delta":
                    delta = params.get("delta")
                    if isinstance(delta, str) and delta:
                        yield delta
                elif method in {"turn/completed", "turn/interrupted", "turn/failed", "error"}:
                    break
                if self._interrupted:
                    break
        finally:
            self._turn_queue = None
            self.active_turn_id = None

    async def interrupt(self) -> bool:
        self._interrupted = True
        sent = False
        if self._is_alive() and self.thread_id and self.active_turn_id:
            try:
                await self._rpc_call(
                    "turn/interrupt",
                    {
                        "threadId": self.thread_id,
                        "turnId": self.active_turn_id,
                    },
                    timeout=2.0,
                )
                sent = True
            except Exception:
                sent = False
        if self._turn_queue is not None:
            await self._turn_queue.put(None)
        return sent

    async def _cleanup_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._reader_task = None
        self._stderr_task = None

    async def close(self) -> None:
        await self._cleanup_proc()


class OpenAIStreamBrain(JamBrain):
    """Plug-and-play OpenAI-compatible SSE streaming brain when JAM_LLM_URL is set."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        system_prompt: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        raw_url = (base_url or os.getenv("JAM_LLM_URL", "")).strip().rstrip("/")
        if raw_url and not raw_url.endswith("/chat/completions"):
            if raw_url.endswith("/v1"):
                raw_url = f"{raw_url}/chat/completions"
            else:
                raw_url = f"{raw_url}/v1/chat/completions"
        self.url = raw_url
        self.model = (model or os.getenv("JAM_LLM_MODEL", "gpt-4o-mini")).strip()
        self.api_key = (
            api_key
            if api_key is not None
            else os.getenv("JAM_LLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))
        ).strip()
        self.system_prompt = system_prompt
        self._http_client = http_client
        self._cancel_event: asyncio.Event | None = None

    def status(self) -> dict[str, Any]:
        return {
            "kind": "openai-sse",
            "alive": bool(self.url),
            "url": self.url,
            "model": self.model,
            "thread_id": None,
        }

    async def stream_turn(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        if not self.url:
            raise RuntimeError("JAM_LLM_URL is not configured")

        messages: list[dict[str, str]] = []
        sys_text = (system_prompt or self.system_prompt).strip()
        if sys_text:
            messages.append({"role": "system", "content": sys_text})
        if history:
            for item in history:
                role = item.get("role", "user")
                content = item.get("content", "")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
        }

        cancel_event = asyncio.Event()
        self._cancel_event = cancel_event
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=30.0)
        try:
            async with client.stream("POST", self.url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if cancel_event.is_set():
                        break
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        yield text
        finally:
            self._cancel_event = None
            if owns_client:
                await client.aclose()

    async def interrupt(self) -> bool:
        if self._cancel_event is not None:
            self._cancel_event.set()
            return True
        return False

    async def close(self) -> None:
        await self.interrupt()


def create_default_brain(
    store: JamStore,
    *,
    system_prompt: str = "",
    workdir: str | Path | None = None,
) -> JamBrain:
    """Use OpenAIStreamBrain when JAM_LLM_URL is set, otherwise CodexAppServerBrain."""
    if os.getenv("JAM_LLM_URL", "").strip():
        return OpenAIStreamBrain(system_prompt=system_prompt)
    return CodexAppServerBrain(store=store, system_prompt=system_prompt, workdir=workdir)
