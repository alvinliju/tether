"""Jam core harness: ClauseChunker, multi-step tool loop, compaction, and health."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from .codex_bridge import JamBrain, create_default_brain
from .identity import JamIdentity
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
    """Durable personal assistant harness coordinating identity, store, tools, and streaming brain."""

    def __init__(
        self,
        *,
        store: JamStore | None = None,
        identity: JamIdentity | None = None,
        tools: ToolRegistry | None = None,
        brain: JamBrain | None = None,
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
        self._cancel_event: asyncio.Event | None = None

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

    async def stream_turn(
        self,
        user_text: str,
        source: str = "voice",
    ) -> AsyncIterator[JamTurnEvent]:
        """Stream spoken clauses, tool calls, and the final event for a user turn."""
        cleaned_input = str(user_text or "").strip()
        if not cleaned_input:
            yield JamTurnEvent(type="final", text="", action="noop", job_id=None)
            return

        self.store.append_turn("user", cleaned_input, source=source)
        cancel_event = asyncio.Event()
        self._cancel_event = cancel_event

        memories = await self.identity.mem0_search(cleaned_input, limit=4)
        recent = self.store.recent_turns(limit=10)
        history = [
            {"role": t["role"], "content": t["content"]}
            for t in recent[:-1]
            if t.get("role") in {"user", "assistant"}
        ]

        system_prompt = self.build_system_prompt()
        current_prompt = self._format_turn_prompt(cleaned_input, memories, source)

        final_action = "chat"
        final_job_id: str | None = None
        spoken_clauses: list[str] = []

        try:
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
                    spoken_clauses.append(tail)
                    yield JamTurnEvent(type="clause", text=tail)
                break

            final_text = sanitize_spoken(" ".join(spoken_clauses))
            if not final_text and not cancel_event.is_set():
                final_text = "Done."
            if final_text:
                self.store.append_turn("assistant", final_text, source=source)

            yield JamTurnEvent(
                type="final",
                text=final_text,
                action="interrupted" if cancel_event.is_set() else final_action,
                job_id=final_job_id,
            )
        finally:
            self._cancel_event = None

    async def interrupt(self) -> bool:
        """Cancel the active turn immediately on voice barge-in."""
        if self._cancel_event is not None:
            self._cancel_event.set()
        return await self.brain.interrupt()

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
        """Return brain status, active thread ID, Mem0 status, fleet count, and eval count."""
        mem0_status, fleet_data = await asyncio.gather(
            self.identity.mem0_health(),
            self.tools.fleet_status(),
        )
        brain_status = self.brain.status()
        evals = self.store.list_evals(limit=500)
        return {
            "ok": True,
            "brain": brain_status,
            "thread_id": brain_status.get("thread_id") or self.store.get_kv("codex_thread_id"),
            "mem0": mem0_status,
            "fleet_count": fleet_data.get("total_count", 0),
            "fleet_online": fleet_data.get("online_count", 0),
            "eval_count": len(evals),
        }

    async def close(self) -> None:
        await self.brain.close()
        self.store.close()
