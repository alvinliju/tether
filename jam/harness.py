"""Jam core harness: 3-tier execution, ClauseChunker, multi-step tool loop, compaction, and health."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from .codex_bridge import JamBrain, create_default_brain
from .identity import JamIdentity
from .router import LocalConversationBrain, classify_tier, parse_reflex_intent
from .store import JamStore
from .tools import ToolRegistry

MAX_TOOL_HOPS = 3

_MD_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\n?|```")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
_MD_INLINE_RE = re.compile(r"[*_`~]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)[.!?](?=\s|$)")
_CLAUSE_SPLIT_RE = re.compile(r"[,:](?=\s)")


def sanitize_spoken(text: str) -> str:
    """Strip markdown, code fences, bullets, and em dashes for crisp spoken output."""
    if not text:
        return ""
    cleaned = text.replace("\u2014", ", ").replace("\u2013", ", ")
    cleaned = _MD_FENCE_RE.sub("", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_INLINE_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
    return cleaned


def _join_names(names: list[str]) -> str:
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _build_deep_work_ack(user_text: str) -> str:
    """Return a crisp, immediate spoken acknowledgement tailored to a deep-work request."""
    low = user_text.lower()
    if "codex" in low:
        return "On it, spinning up Codex for that now."
    if "agy" in low:
        return "On it, handing that to Agy now."
    if "grok" in low:
        return "On it, checking with Grok now."
    if "claude" in low:
        return "On it, running that through Claude now."
    if "deploy" in low:
        return "On it, checking the deploy details now."
    if "test" in low or "pytest" in low or "unittest" in low:
        return "On it, looking at the tests now."
    if any(k in low for k in ("inspect", "disk", "memory", "processes", "services", "logs")):
        return "On it, checking the system now."
    return "On it, looking into that now."


class JamTurnEvent(dict[str, Any]):
    """Structured event yielded by JamHarness.stream_turn (dict + attribute access)."""

    def __init__(self, type: str, **fields: Any) -> None:
        super().__init__(type=type, **fields)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class ClauseChunker:
    """Streams natural spoken clauses while holding back JSON tool calls."""

    def __init__(self, comma_word_threshold: int = 7) -> None:
        self.comma_word_threshold = comma_word_threshold
        self._buf = ""
        self._raw_parts: list[str] = []
        self._json_mode: bool | None = None

    @property
    def raw_text(self) -> str:
        return "".join(self._raw_parts)

    @property
    def is_json_mode(self) -> bool:
        return bool(self._json_mode)

    def _detect_mode(self) -> None:
        if self._json_mode is not None:
            return
        stripped = self._buf.lstrip()
        if not stripped:
            return
        if stripped.startswith("{") or stripped.startswith("```json"):
            self._json_mode = True
            return
        # If it starts with backticks, wait a few chars to see if a JSON object follows.
        if stripped.startswith("```"):
            if len(stripped) < 10 and "{" not in stripped:
                return
            after_fence = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
            if after_fence.startswith("{"):
                self._json_mode = True
                return
            if after_fence:
                self._json_mode = False
                return
            return
        self._json_mode = False

    def feed(self, token: str) -> list[str]:
        if not token:
            return []
        self._raw_parts.append(token)
        self._buf += token
        self._detect_mode()
        if self._json_mode is not False:
            return []

        emitted: list[str] = []
        while True:
            cut_idx = self._find_flush_index(self._buf)
            if cut_idx is None:
                break
            chunk = self._buf[:cut_idx]
            self._buf = self._buf[cut_idx:].lstrip()
            spoken = sanitize_spoken(chunk)
            if spoken:
                emitted.append(spoken)
        return emitted

    def _find_flush_index(self, text: str) -> int | None:
        # Priority 1: sentence boundary (., !, ?) followed by whitespace.
        for m in _SENTENCE_SPLIT_RE.finditer(text):
            end = m.end()
            # Wait for at least one space/newline after punctuation so we don't split domains or decimals.
            if end < len(text) and text[end].isspace():
                return end

        # Priority 2: comma or colon after >= comma_word_threshold words.
        for m in _CLAUSE_SPLIT_RE.finditer(text):
            prefix = text[: m.start()]
            words = [w for w in prefix.split() if w]
            if len(words) >= self.comma_word_threshold:
                return m.end()
        return None

    def finish(self) -> list[str]:
        if self._json_mode:
            return []
        spoken = sanitize_spoken(self._buf)
        self._buf = ""
        return [spoken] if spoken else []


def parse_tool_call(raw_text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse a JSON tool call object `{"tool": "...", "args": {...}}` if present."""
    text = raw_text.strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    tool_name = data.get("tool")
    if not isinstance(tool_name, str) or not tool_name.strip():
        return None
    args = data.get("args")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return tool_name.strip(), args


class JamHarness:
    """Durable personal assistant harness coordinating identity, store, tools, and 3-tier execution."""

    def __init__(
        self,
        *,
        store: JamStore | None = None,
        identity: JamIdentity | None = None,
        tools: ToolRegistry | None = None,
        brain: JamBrain | None = None,
        fast_brain: LocalConversationBrain | None = None,
        workdir: str | Path | None = None,
    ) -> None:
        self.store = store or JamStore()
        self.identity = identity or JamIdentity()
        self.tools = tools or ToolRegistry(self.store, self.identity)
        self._system_prompt = self.build_system_prompt()
        self.brain = brain or create_default_brain(
            self.store,
            system_prompt=self._system_prompt,
            workdir=workdir,
        )
        self.fast_brain = fast_brain or LocalConversationBrain(
            fleet_provider=self.tools.fleet_status,
        )
        self._cancel_event: asyncio.Event | None = None
        self.last_metrics: dict[str, Any] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()

    def build_system_prompt(self) -> str:
        """Assemble Jam's personality, Alvin's profile, lazy tool list, and learned evals."""
        identity_md = self.identity.read_identity()
        profile_md = self.identity.read_profile()
        tool_list = self.tools.prompt_summary()
        evals = self.store.list_evals(limit=5)
        eval_block = ""
        if evals:
            lines = [
                f"- Avoid: {e['bad_output']} -> Instead: {e['expected_behavior']}"
                for e in evals
            ]
            eval_block = "\n\n## Lessons Learned\n" + "\n".join(lines)

        return (
            f"{identity_md}\n\n"
            f"{profile_md}\n\n"
            "## Tools\n"
            "If you need live fleet data, memory lookup, or to run a Tether action, respond with ONLY a single JSON object:\n"
            '{"tool": "<tool_name>", "args": {...}}\n'
            "Available tools:\n"
            f"{tool_list}\n\n"
            "## Strict Rules\n"
            "- You are Jam. Never say you are Codex, Claude, Grok, or an AI language model.\n"
            "- Never use em dashes in your output.\n"
            "- Keep normal replies to 1 to 3 crisp, natural spoken sentences with zero markdown, bullets, or code blocks.\n"
            "- Lead with the answer, result, or action. Never use generic service-desk openers like 'How can I assist?' or 'What can I help with?'.\n"
            "- Do not add a routine open-ended question to greetings, answers, or completed work. Ask only a specific question that is needed to proceed.\n"
            "- Carry recent conversation and background updates forward. Surface a relevant blocker, result, or next step when the context supports it, without inventing status or claiming unverified work.\n"
            "- If Alvin has already authorized a clear next step, take it instead of asking whether to do it.\n"
            "- Fleet inspection is strictly read-only."
            f"{eval_block}"
        )

    def _format_turn_prompt(
        self,
        user_text: str,
        memories: list[dict[str, Any]],
        source: str,
    ) -> str:
        parts: list[str] = []
        if memories:
            mem_lines = []
            for item in memories:
                text = item.get("memory") or item.get("text") or item.get("content") or ""
                if isinstance(text, str) and text.strip():
                    mem_lines.append(f"- {text.strip()}")
            if mem_lines:
                parts.append("Relevant memories:\n" + "\n".join(mem_lines))
        parts.append(f"User ({source}): {user_text}")
        return "\n\n".join(parts)

    async def _execute_reflex(
        self,
        intent: str,
        args: dict[str, Any],
    ) -> tuple[str, str, str | None, tuple[str, dict[str, Any]] | None]:
        """Execute a Tier 1 reflex and return `(reply_text, action, job_id, tool_event)`."""
        if intent == "greeting":
            return (
                "Hey Alvin. I'm here, and I'll get straight to the useful bit.",
                "chat",
                None,
                None,
            )
        if intent == "who_are_you":
            return (
                "I'm Jam, your always-on sidekick running on core-hel1. Fast hands, sharp opinions, zero fluff.",
                "chat",
                None,
                None,
            )
        if intent == "how_are_you":
            return (
                "I'm here and ready, Alvin. I'll keep the updates useful and get straight to the work.",
                "chat",
                None,
                None,
            )
        if intent == "thanks":
            return (
                "Anytime, Alvin.",
                "chat",
                None,
                None,
            )

        if intent == "fleet_status":
            res = await self.tools.execute("fleet_status")
            fleet = res.get("fleet") if isinstance(res, dict) else []
            online_names = [
                str(n.get("hostname") or "unknown")
                for n in (fleet or [])
                if isinstance(n, dict) and n.get("online")
            ]
            total = int(res.get("total_count", len(fleet or []))) if isinstance(res, dict) else 0
            active_jobs = res.get("active_jobs") if isinstance(res, dict) else []
            job_count = len(active_jobs or [])

            if online_names:
                noun = "machine is" if len(online_names) == 1 else "machines are"
                host_list = _join_names(online_names[:5])
                if len(online_names) > 5:
                    host_list += f", plus {len(online_names) - 5} more"
                job_str = (
                    "No active jobs running."
                    if job_count == 0
                    else f"{job_count} active {'job is' if job_count == 1 else 'jobs are'} running."
                )
                reply = f"{len(online_names)} of {total} {noun} online: {host_list}. {job_str}"
            else:
                reply = "No machines are reporting online right now."
            return sanitize_spoken(reply), "fleet_status", None, ("fleet_status", res)

        if intent == "jobs_status":
            res = await self.tools.execute("fleet_status")
            active_jobs = res.get("active_jobs") if isinstance(res, dict) else []
            if not active_jobs:
                reply = "There are no active jobs running right now."
            else:
                names = [
                    str(j.get("name") or j.get("id") or "unnamed")
                    for j in active_jobs[:3]
                    if isinstance(j, dict)
                ]
                noun = "job is" if len(active_jobs) == 1 else "jobs are"
                reply = f"{len(active_jobs)} {noun} active: {_join_names(names)}."
            return sanitize_spoken(reply), "fleet_status", None, ("fleet_status", res)

        if intent == "memory_remember":
            fact = str(args.get("fact") or "").strip()
            res = await self.tools.execute("memory_remember", {"fact": fact})
            if isinstance(res, dict) and res.get("ok"):
                reply = "Got it, I'll remember that."
            else:
                reply = "I couldn't save that memory right now."
            return sanitize_spoken(reply), "memory_remember", None, ("memory_remember", res)

        if intent == "memory_search":
            query = str(args.get("query") or "").strip()
            res = await self.tools.execute("memory_search", {"query": query})
            snippets: list[str] = []
            if isinstance(res, dict):
                for item in (res.get("mem0") or [])[:2]:
                    if isinstance(item, dict):
                        txt = item.get("memory") or item.get("text") or item.get("content") or ""
                        if isinstance(txt, str) and txt.strip():
                            snippets.append(txt.strip())
                if not snippets:
                    for turn in (res.get("turns") or [])[:2]:
                        if isinstance(turn, dict):
                            txt = str(turn.get("content") or "").strip()
                            if txt and txt.lower() != f"what do you remember about {query.lower()}":
                                snippets.append(txt)
            if snippets:
                joined = " ".join(snippets[:2])
                reply = f"Here's what I remember about {query}: {joined}"
            else:
                reply = f"I don't have anything saved about {query} yet."
            return sanitize_spoken(reply), "memory_search", None, ("memory_search", res)

        if intent == "cancel_job":
            job_id = str(args.get("job_id") or "latest").strip()
            res = await self.tools.execute("cancel_job", {"job_id": job_id})
            canceled_id: str | None = None
            if isinstance(res, dict) and res.get("canceled"):
                canceled_id = str(res.get("job_id") or job_id)
                reply = f"Canceled job {canceled_id}."
            elif isinstance(res, dict) and res.get("ok"):
                reply = "There aren't any active jobs to cancel right now."
            else:
                reply = "I couldn't cancel that job right now."
            return sanitize_spoken(reply), "cancel_job", canceled_id, ("cancel_job", res)

        return "Got it.", "chat", None, None

    async def stream_turn(
        self,
        user_text: str,
        source: str = "voice",
    ) -> AsyncIterator[JamTurnEvent]:
        """Stream spoken clauses, tool calls, and the final event for a user turn."""
        turn_t0 = time.perf_counter()
        cleaned_input = str(user_text or "").strip()
        if not cleaned_input:
            yield JamTurnEvent(type="final", text="", action="noop", job_id=None)
            return

        self.store.append_turn("user", cleaned_input, source=source)
        cancel_event = asyncio.Event()
        self._cancel_event = cancel_event

        route_t0 = time.perf_counter()
        reflex_match = parse_reflex_intent(cleaned_input)
        tier = "reflex" if reflex_match is not None else classify_tier(cleaned_input)
        router_ms = round((time.perf_counter() - route_t0) * 1000.0, 2)
        first_clause_ms: float | None = None

        def _mark_first_clause() -> None:
            nonlocal first_clause_ms
            if first_clause_ms is None:
                first_clause_ms = round((time.perf_counter() - turn_t0) * 1000.0, 2)

        def _record_metrics() -> None:
            total_ms = round((time.perf_counter() - turn_t0) * 1000.0, 2)
            self.last_metrics = {
                "tier": tier,
                "router_ms": router_ms,
                "first_clause_ms": first_clause_ms if first_clause_ms is not None else total_ms,
                "total_ms": total_ms,
            }

        try:
            # ── Tier 1: Reflex (<50ms, zero LLM call) ─────────────────────────
            if tier == "reflex" and reflex_match is not None:
                intent, intent_args = reflex_match
                reply_text, action, job_id, tool_event = await self._execute_reflex(intent, intent_args)
                if tool_event is not None:
                    yield JamTurnEvent(type="tool", name=tool_event[0], result=tool_event[1])
                if reply_text:
                    _mark_first_clause()
                    yield JamTurnEvent(type="clause", text=reply_text)
                    self.store.append_turn("assistant", reply_text, source=source)
                _record_metrics()
                yield JamTurnEvent(
                    type="final",
                    text=reply_text,
                    action="interrupted" if cancel_event.is_set() else action,
                    job_id=job_id,
                )
                return

            final_action = "chat"
            final_job_id: str | None = None
            spoken_clauses: list[str] = []

            # ── Tier 3: Deep Work (instant speculative ack before LLM) ────────
            if tier == "deep_work":
                ack = sanitize_spoken(_build_deep_work_ack(cleaned_input))
                if ack:
                    _mark_first_clause()
                    spoken_clauses.append(ack)
                    yield JamTurnEvent(type="clause", text=ack)

            memories = await self.identity.mem0_search(cleaned_input, limit=4)
            recent = self.store.recent_turns(limit=10)
            history = [
                {
                    "role": t["role"],
                    "content": (
                        f"[Background update] {t['content']}"
                        if t.get("source") == "proactive" and t["role"] == "assistant"
                        else t["content"]
                    ),
                }
                for t in recent[:-1]
                if t.get("role") in {"user", "assistant"}
            ]

            system_prompt = self.build_system_prompt()
            current_prompt = self._format_turn_prompt(cleaned_input, memories, source)

            # ── Tier 2: Conversation (fast local Ollama/SSE first, fallback to brain) ──
            used_fast_brain = False
            if tier == "conversation" and not cancel_event.is_set():
                if await self.fast_brain.is_available():
                    chunker = ClauseChunker()
                    fast_emitted = False
                    try:
                        async for token in self.fast_brain.stream_turn(
                            current_prompt,
                            system_prompt=system_prompt,
                            history=history,
                        ):
                            if cancel_event.is_set():
                                break
                            for clause in chunker.feed(token):
                                _mark_first_clause()
                                fast_emitted = True
                                spoken_clauses.append(clause)
                                yield JamTurnEvent(type="clause", text=clause)

                        if not cancel_event.is_set():
                            # If the fast model emitted a JSON tool call, let the main tool loop handle it.
                            if parse_tool_call(chunker.raw_text) is None:
                                for tail in chunker.finish():
                                    _mark_first_clause()
                                    fast_emitted = True
                                    spoken_clauses.append(tail)
                                    yield JamTurnEvent(type="clause", text=tail)
                                if fast_emitted:
                                    used_fast_brain = True
                        else:
                            used_fast_brain = True
                    except Exception:
                        # Seamlessly fall back to self.brain if nothing was spoken yet.
                        if fast_emitted:
                            used_fast_brain = True

            # ── Warm brain multi-step tool loop (Tier 3 or Tier 2 fallback) ───
            if not used_fast_brain:
                for hop in range(MAX_TOOL_HOPS + 1):
                    if cancel_event.is_set():
                        break

                    chunker = ClauseChunker()
                    async for token in self.brain.stream_turn(
                        current_prompt,
                        system_prompt=system_prompt,
                        history=history,
                    ):
                        if cancel_event.is_set():
                            break
                        for clause in chunker.feed(token):
                            _mark_first_clause()
                            spoken_clauses.append(clause)
                            yield JamTurnEvent(type="clause", text=clause)

                    if cancel_event.is_set():
                        break

                    tool_call = parse_tool_call(chunker.raw_text)
                    if tool_call is not None and hop < MAX_TOOL_HOPS:
                        tool_name, tool_args = tool_call
                        result = await self.tools.execute(tool_name, tool_args)
                        final_action = tool_name
                        if isinstance(result, dict) and result.get("job_id"):
                            final_job_id = str(result["job_id"])
                        yield JamTurnEvent(type="tool", name=tool_name, result=result)

                        result_json = json.dumps(result, ensure_ascii=True)
                        current_prompt = (
                            f"Tool `{tool_name}` returned: {result_json}\n"
                            "Now answer Alvin in 1 to 3 crisp spoken sentences with no markdown and no em dashes. "
                            "Or call one more tool if strictly needed."
                        )
                        continue

                    for tail in chunker.finish():
                        _mark_first_clause()
                        spoken_clauses.append(tail)
                        yield JamTurnEvent(type="clause", text=tail)
                    break

            final_text = sanitize_spoken(" ".join(spoken_clauses))
            if not final_text and not cancel_event.is_set():
                final_text = "Done."
            if final_text:
                self.store.append_turn("assistant", final_text, source=source)

            _record_metrics()
            yield JamTurnEvent(
                type="final",
                text=final_text,
                action="interrupted" if cancel_event.is_set() else final_action,
                job_id=final_job_id,
            )
        finally:
            self._cancel_event = None

    def background_deep_work(
        self,
        user_text: str,
        callback: Callable[[JamTurnEvent], Any] | None = None,
        *,
        source: str = "background",
    ) -> asyncio.Task[JamTurnEvent]:
        """Run a deep-work turn asynchronously and invoke `callback` with the final event."""

        async def _runner() -> JamTurnEvent:
            final_ev = JamTurnEvent(type="final", text="", action="noop", job_id=None)
            async for ev in self.stream_turn(user_text, source=source):
                if ev.get("type") == "final":
                    final_ev = ev
            if callback is not None:
                maybe_awaitable = callback(final_ev)
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
            return final_ev

        task = asyncio.create_task(_runner())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    async def interrupt(self) -> bool:
        """Cancel the active turn immediately on voice barge-in."""
        if self._cancel_event is not None:
            self._cancel_event.set()
        fast_res, brain_res = await asyncio.gather(
            self.fast_brain.interrupt(),
            self.brain.interrupt(),
        )
        return bool(fast_res or brain_res)

    def record_proactive_event(self, text: str, source: str = "proactive") -> int:
        """Record background job or trigger completions into JamStore and daily log."""
        cleaned = sanitize_spoken(text)
        turn_id = self.store.append_turn("assistant", cleaned, source=source)
        self.identity.append_daily_log(f"Proactive ({source}): {cleaned}")
        return turn_id

    async def compact_if_idle(self, min_turns: int = 12) -> dict[str, Any]:
        """Compact older uncompacted turns into Mem0 and today's Markdown log."""
        last_id = int(self.store.get_kv("last_compacted_turn_id", "0") or "0")
        uncompacted = self.store.turns_since(after_id=last_id, limit=200)
        if len(uncompacted) < min_turns:
            return {
                "compacted": False,
                "pending_turns": len(uncompacted),
                "last_compacted_turn_id": last_id,
            }

        # Keep the 4 most recent turns warm; compact the rest.
        to_compact = uncompacted[:-4] if len(uncompacted) > 4 else uncompacted
        summary_lines = [
            f"{t['role']}: {sanitize_spoken(t['content'])[:160]}"
            for t in to_compact
        ]
        summary_text = "Conversation summary: " + " | ".join(summary_lines[:16])

        self.identity.append_daily_log(summary_text)
        mem0_res = await self.identity.mem0_add(
            summary_text,
            metadata={
                "type": "compaction",
                "from_turn_id": to_compact[0]["id"],
                "to_turn_id": to_compact[-1]["id"],
            },
        )
        new_last_id = int(to_compact[-1]["id"])
        self.store.set_kv("last_compacted_turn_id", str(new_last_id))
        return {
            "compacted": True,
            "compacted_turns": len(to_compact),
            "last_compacted_turn_id": new_last_id,
            "mem0_saved": mem0_res is not None,
        }

    async def health(self) -> dict[str, Any]:
        """Return brain status, fast LLM status, metrics, Mem0 status, fleet count, and eval count."""
        mem0_status, fleet_data = await asyncio.gather(
            self.identity.mem0_health(),
            self.tools.fleet_status(),
        )
        brain_status = self.brain.status()
        evals = self.store.list_evals(limit=500)
        return {
            "ok": True,
            "brain": brain_status,
            "fast_llm": self.fast_brain.status(),
            "last_metrics": dict(self.last_metrics),
            "thread_id": brain_status.get("thread_id") or self.store.get_kv("codex_thread_id"),
            "mem0": mem0_status,
            "fleet_count": fleet_data.get("total_count", 0),
            "fleet_online": fleet_data.get("online_count", 0),
            "eval_count": len(evals),
        }

    async def close(self) -> None:
        for task in list(self._background_tasks):
            if not task.done():
                task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._background_tasks.clear()
        await self.fast_brain.close()
        await self.brain.close()
        self.store.close()
