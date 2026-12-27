"""Harness-agnostic, long-running conversational Jarvis Orchestrator for Tether.

Maintains a rolling, JSON-persisted conversational session across turns and
restarts, supports plug-and-play subscription CLIs (codex, claude, grok, agy)
or any OpenAI-compatible chat completions endpoint, executes structured tool
calls against Tether & Mem0, and falls back cleanly to a deterministic
orchestrator when no LLM brain is reachable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("tether.voice.orchestrator")

BRAIN_TIMEOUT = httpx.Timeout(connect=2.0, read=18.0, write=10.0, pool=2.0)
TETHER_TIMEOUT = httpx.Timeout(connect=2.0, read=6.0, write=6.0, pool=2.0)
MEMORY_TIMEOUT = httpx.Timeout(connect=0.5, read=1.0, write=1.0, pool=0.5)
CLI_BRAIN_TIMEOUT_S = 20.0

CLI_ORDER = ("codex", "claude", "grok", "agy")
VALID_RUNNERS = ("codex", "claude", "grok", "agy", "shell")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def session_file_path() -> Path:
    raw = _env("JARVIS_SESSION_FILE", "/tmp/tether-jarvis-session.json")
    return Path(raw or "/tmp/tether-jarvis-session.json")


def tether_server_url() -> str:
    return _env("TETHER_SERVER", "http://127.0.0.1:7420").rstrip("/")


def tether_headers() -> dict[str, str]:
    token = _env("TETHER_TOKEN", "")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def memory_url() -> str:
    raw = os.getenv("MEMORY_URL")
    if raw is None:
        return "http://127.0.0.1:7422"
    return raw.strip().rstrip("/")


def memory_user_id() -> str:
    return _env("MEMORY_USER_ID", "alvin") or "alvin"


def default_dispatch_runner() -> str:
    runner = _env("DEFAULT_DISPATCH_RUNNER", "codex").lower()
    return runner if runner in VALID_RUNNERS else "codex"


def brain_cli_preference() -> str:
    return _env("JARVIS_BRAIN_CLI", "auto").lower() or "auto"


def llm_url_override() -> str:
    return _env("JARVIS_LLM_URL", "").rstrip("/")


@dataclass
class IntentResult:
    reply: str
    action: str
    job_id: str | None = None
    job_name: str | None = None
    runner: str | None = None
    brain: str | None = None


class JarvisSession:
    """Rolling conversation history with optional JSON persistence."""

    def __init__(
        self,
        session_file: str | Path | None = None,
        max_turns: int = 24,
    ) -> None:
        self.session_file = Path(session_file) if session_file is not None else session_file_path()
        self.max_turns = max(1, int(max_turns))
        self.messages: list[dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        if not self.session_file:
            return
        try:
            if self.session_file.exists():
                raw = json.loads(self.session_file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self.messages = [
                        m for m in raw
                        if isinstance(m, dict) and m.get("role") in {"user", "assistant", "system"}
                        and isinstance(m.get("content"), str)
                    ]
                    self._trim()
        except Exception as exc:
            logger.debug("Could not load Jarvis session file %s: %s", self.session_file, exc)

    def save(self) -> None:
        if not self.session_file:
            return
        try:
            self.session_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.session_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.messages, indent=2), encoding="utf-8")
            tmp.replace(self.session_file)
        except Exception as exc:
            logger.debug("Could not save Jarvis session file %s: %s", self.session_file, exc)

    def _trim(self) -> None:
        max_messages = self.max_turns * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

    def add_message(self, role: str, content: str) -> None:
        text = (content or "").strip()
        if not text:
            return
        self.messages.append(
            {
                "role": role,
                "content": text,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
        self._trim()
        self.save()

    def record_proactive_event(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        self.add_message("assistant", f"[Background update] {cleaned}")

    def llm_messages(self) -> list[dict[str, str]]:
        return [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in self.messages
        ]

    def history(self) -> list[dict[str, Any]]:
        return list(self.messages)

    def reset(self) -> None:
        self.messages = []
        self.save()


# ---------------------------------------------------------------------------
# Spoken text & deterministic matching helpers
# ---------------------------------------------------------------------------

_GREETING_WORD = (
    r"(?:hey|hi|hello|yo|sup|hiya|howdy|greetings|"
    r"good\s+(?:morning|afternoon|evening)|jarvis|ultron|tether)"
)
_GREETING_RE = re.compile(
    rf"^{_GREETING_WORD}(?:[\s,!\.\-]+(?:{_GREETING_WORD}|there|man|buddy|again))*[\?\.\!\,]*$",
    re.I,
)
_HOW_ARE_YOU_RE = re.compile(
    r"^(?:how\s+are\s+you|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|"
    r"you\s+there|are\s+you\s+(?:up|there|alive|listening|ready)|can\s+you\s+hear\s+me)[\?\.\!\,]*$",
    re.I,
)
_WHO_ARE_YOU_RE = re.compile(
    r"^(?:who\s+are\s+you|what\s+are\s+you|introduce\s+yourself)[\?\.\!]*$",
    re.I,
)
_THANKS_RE = re.compile(
    r"^(?:thanks|thank\s+you|cheers|nice|awesome|cool|great|perfect|good\s+job|got\s+it|sounds\s+good)"
    r"(?:[\s,]+(?:jarvis|ultron|tether|man|buddy))?[\?\.\!\,]*$",
    re.I,
)
_TEST_CHECK_RE = re.compile(
    r"^(?:test(?:ing)?(?:\s+(?:one\s+two(?:\s+three)?|1\s*2(?:\s*3)?))?|mic\s+check|check\s+check)[\?\.\!\,]*$",
    re.I,
)

_EXPLICIT_DISPATCH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(?:please\s+)?(?:ask|tell|have)\s+codex(?:\s+to)?\s+(.+)$", re.I), "codex"),
    (re.compile(r"^(?:please\s+)?(?:run|use|start)\s+codex(?:\s+to)?\s+(.+)$", re.I), "codex"),
    (re.compile(r"^codex[,:\s]+(.+)$", re.I), "codex"),
    (re.compile(r"^(?:please\s+)?(?:ask|tell|have)\s+claude(?:\s+to)?\s+(.+)$", re.I), "claude"),
    (re.compile(r"^(?:please\s+)?(?:run|use|start)\s+claude(?:\s+to)?\s+(.+)$", re.I), "claude"),
    (re.compile(r"^claude[,:\s]+(.+)$", re.I), "claude"),
    (re.compile(r"^(?:please\s+)?(?:ask|tell|have)\s+grok(?:\s+to)?\s+(.+)$", re.I), "grok"),
    (re.compile(r"^(?:please\s+)?(?:run|use|start)\s+grok(?:\s+to)?\s+(.+)$", re.I), "grok"),
    (re.compile(r"^grok[,:\s]+(.+)$", re.I), "grok"),
    (re.compile(r"^(?:please\s+)?(?:ask|tell|have)\s+(?:agy|antigravity)(?:\s+to)?\s+(.+)$", re.I), "agy"),
    (re.compile(r"^(?:please\s+)?(?:run|use|start)\s+(?:agy|antigravity)(?:\s+to)?\s+(.+)$", re.I), "agy"),
    (re.compile(r"^(?:agy|antigravity)[,:\s]+(.+)$", re.I), "agy"),
    (re.compile(r"^(?:please\s+)?(?:run|execute)\s+(?:a\s+)?(?:shell|bash|command)(?:\s+to)?\s+(.+)$", re.I), "shell"),
    (re.compile(r"^shell[,:\s]+(.+)$", re.I), "shell"),
]

_REMEMBER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(?:please\s+)?remember\s+that\s+(.+)$", re.I),
    re.compile(r"^(?:please\s+)?remember[,:\s]+(.+)$", re.I),
]

_RECALL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(?:please\s+)?what\s+do\s+you\s+remember(?:\s+about)?\s+(.+?)[\?\.\!]*$", re.I),
    re.compile(r"^(?:please\s+)?do\s+you\s+remember(?:\s+anything\s+about|\s+about)?\s+(.+?)[\?\.\!]*$", re.I),
    re.compile(r"^(?:please\s+)?recall(?:\s+anything\s+about|\s+about)?\s+(.+?)[\?\.\!]*$", re.I),
]

_STATUS_RE = re.compile(
    r"\b(status|nodes?|machines?|cluster|what'?s\s+online|who(?:'s|\s+is)\s+online|online\s+nodes?)\b",
    re.I,
)
_JOBS_RE = re.compile(
    r"\b(jobs?|what'?s\s+running|whats\s+running|active\s+jobs?|recent\s+jobs?|job\s+queue|queue)\b",
    re.I,
)
_CANCEL_RE = re.compile(
    r"\b(cancel|abort|stop\s+(?:the\s+|latest\s+|current\s+)?job)\b",
    re.I,
)

# Clear engineering / background task verbs for deterministic fallback only
_ACTIONABLE_TASK_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+|go\s+ahead\s+and\s+)?"
    r"(?:run|build|fix|code|deploy|test|refactor|search|investigate|debug|write|"
    r"create|implement|update|audit|analyze|scaffold|migrate|lint|review|optimize|"
    r"add|remove|delete|install|restart|ship|commit|push|pull|clone|benchmark|profile)\b",
    re.I,
)


def match_smalltalk(text: str) -> str | None:
    """Instant, natural Jarvis replies for greetings and smalltalk."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return None
    if _GREETING_RE.match(cleaned):
        return "Hey, I'm here. What's on your mind?"
    if _HOW_ARE_YOU_RE.match(cleaned):
        return "All systems nominal and listening. What do you need?"
    if _WHO_ARE_YOU_RE.match(cleaned):
        return "I'm Jarvis, your Tether orchestrator across the tailnet. Talk to me directly, ask for cluster status, or tell me to spin up a worker."
    if _THANKS_RE.match(cleaned):
        return "Anytime."
    if _TEST_CHECK_RE.match(cleaned):
        return "Loud and clear."
    return None


def is_fast_smalltalk(text: str) -> bool:
    return match_smalltalk(text) is not None


def _human_join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _count_word(n: int) -> str:
    words = {
        0: "Zero",
        1: "One",
        2: "Two",
        3: "Three",
        4: "Four",
        5: "Five",
        6: "Six",
        7: "Seven",
        8: "Eight",
        9: "Nine",
        10: "Ten",
    }
    return words.get(n, str(n))


def _match_explicit_dispatch(text: str) -> tuple[str, str] | None:
    for pattern, runner in _EXPLICIT_DISPATCH_PATTERNS:
        m = pattern.match(text)
        if m:
            prompt = m.group(1).strip()
            if prompt:
                return runner, prompt
    return None


def _match_remember(text: str) -> str | None:
    for pattern in _REMEMBER_PATTERNS:
        m = pattern.match(text)
        if m:
            fact = m.group(1).strip()
            if fact:
                return fact
    return None


def _match_recall(text: str) -> str | None:
    for pattern in _RECALL_PATTERNS:
        m = pattern.match(text)
        if m:
            query = m.group(1).strip()
            if query:
                return query
    return None


def _short_job_name(prompt: str, runner: str) -> str:
    words = re.findall(r"[A-Za-z0-9_-]+", prompt)
    if not words:
        return f"voice-{runner}"
    snippet = "-".join(words[:5]).lower()
    return f"voice-{snippet[:42]}"


def _format_spoken_memories(query: str, results: list[dict[str, Any]]) -> str:
    texts = [str(item.get("text") or "").strip() for item in results if isinstance(item, dict)]
    texts = [t for t in texts if t]
    if not texts:
        return f"I don't have any memories about {query}."
    formatted: list[str] = []
    for t in texts[:3]:
        if t[-1] not in ".!?":
            t = f"{t}."
        formatted.append(t)
    return f"Here's what I remember: {' '.join(formatted)}"


def sanitize_spoken_reply(text: str) -> str:
    """Keep spoken replies clean, natural, and free of markdown or em dashes."""
    s = (text or "").strip()
    if not s:
        return ""
    # Strip fenced code blocks if any leaked through
    s = re.sub(r"```[\s\S]*?```", "", s)
    # Strip inline code ticks and bold/italic markers
    s = s.replace("`", "").replace("**", "").replace("__", "")
    # Replace em/en dashes with natural pauses
    s = s.replace("—", ", ").replace("–", ", ")
    # Flatten markdown bullets / headings
    lines = []
    for line in s.splitlines():
        line = re.sub(r"^\s*(?:[-*•]+|\d+\.|#+)\s+", "", line).strip()
        if line:
            lines.append(line)
    s = " ".join(lines)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------------------------------------------------------------------
# Tool protocol parsing
# ---------------------------------------------------------------------------

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.I)


def parse_tool_call(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    """Extract an optional JSON tool block from a brain response.

    Returns (tool_dict_or_none, remaining_spoken_text).
    """
    text = (raw_text or "").strip()
    if not text:
        return None, ""

    # 1. Check fenced JSON block first
    m = _FENCED_JSON_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                remainder = (text[: m.start()] + " " + text[m.end() :]).strip()
                return obj, sanitize_spoken_reply(remainder)
        except json.JSONDecodeError:
            pass

    # 2. Check if the entire response is a JSON object
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                return obj, ""
        except json.JSONDecodeError:
            pass

    # 3. Scan for an inline JSON object containing "tool"
    idx = text.find('{"tool"')
    if idx == -1:
        idx = text.find("{")
    while idx != -1:
        depth = 0
        in_str = False
        escape = False
        for end in range(idx, len(text)):
            ch = text[end]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[idx : end + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                                remainder = (text[:idx] + " " + text[end + 1 :]).strip()
                                return obj, sanitize_spoken_reply(remainder)
                        except json.JSONDecodeError:
                            pass
                        break
        idx = text.find("{", idx + 1)

    return None, sanitize_spoken_reply(text)


# ---------------------------------------------------------------------------
# Plug-and-play CLI & OpenAI-compatible Brain bridge
# ---------------------------------------------------------------------------

def detect_local_cli(cli_pref: str | None = None) -> str | None:
    """Return the first available subscription CLI matching cli_pref."""
    pref = (cli_pref or brain_cli_preference()).strip().lower()
    if pref in {"none", "off", "disabled", "deterministic"}:
        return None
    if pref in CLI_ORDER:
        return pref if shutil.which(pref) else None
    for name in CLI_ORDER:
        if shutil.which(name):
            return name
    return None


def _format_cli_conversation(messages: list[dict[str, str]], system_prompt: str | None = None) -> str:
    parts: list[str] = []
    if system_prompt:
        parts.append(f"System instructions:\n{system_prompt.strip()}\n")
    parts.append("Conversation history:")
    for msg in messages:
        role = msg.get("role", "user").capitalize()
        content = (msg.get("content") or "").strip()
        if content:
            parts.append(f"{role}: {content}")
    parts.append("Assistant:")
    return "\n".join(parts)


async def run_cli_brain(
    messages: list[dict[str, str]],
    system_prompt: str,
    cli_name: str | None = None,
    timeout_s: float = CLI_BRAIN_TIMEOUT_S,
) -> str | None:
    """Invoke a local subscription CLI (codex, claude, grok, agy) for one conversational turn."""
    chosen = cli_name or detect_local_cli()
    if not chosen or not shutil.which(chosen):
        return None

    tmp_out: Path | None = None
    try:
        if chosen == "codex":
            fd, tmp_name = tempfile.mkstemp(prefix="jarvis-codex-", suffix=".txt")
            os.close(fd)
            tmp_out = Path(tmp_name)
            cmd = [
                "codex",
                "exec",
                "--skip-git-repo-check",
                "--color",
                "never",
                "--ephemeral",
                "-s",
                _env("JARVIS_CODEX_SANDBOX", "read-only") or "read-only",
                "-o",
                str(tmp_out),
            ]
            codex_model = _env("JARVIS_CODEX_MODEL", "")
            if codex_model:
                cmd.extend(["-m", codex_model])
            cmd.append("-")
            stdin_text = _format_cli_conversation(messages, system_prompt)
        elif chosen == "claude":
            claude_model = _env("JARVIS_CLAUDE_MODEL", "haiku") or "haiku"
            cmd = [
                "claude",
                "-p",
                "--model",
                claude_model,
                "--no-session-persistence",
                "--output-format",
                "text",
                "--system-prompt",
                system_prompt,
            ]
            stdin_text = _format_cli_conversation(messages, system_prompt=None)
        elif chosen == "grok":
            prompt_text = _format_cli_conversation(messages, system_prompt)
            cmd = ["grok", "-p", prompt_text]
            stdin_text = ""
        elif chosen == "agy":
            prompt_text = _format_cli_conversation(messages, system_prompt)
            cmd = ["agy", "-p", "--output-format", "text", "--disable-slash-commands", prompt_text]
            stdin_text = ""
        else:
            return None

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(stdin_text.encode("utf-8") if stdin_text else None),
            timeout=timeout_s,
        )

        if tmp_out is not None and tmp_out.exists():
            file_reply = tmp_out.read_text(encoding="utf-8", errors="replace").strip()
            if file_reply:
                return file_reply

        if proc.returncode != 0:
            err = stderr_bytes.decode("utf-8", errors="replace").strip()
            logger.warning("CLI brain %s exited with %s: %s", chosen, proc.returncode, err[:200])
            return None

        reply = stdout_bytes.decode("utf-8", errors="replace").strip()
        return reply or None
    except asyncio.TimeoutError:
        logger.warning("CLI brain %s timed out after %.1fs", chosen, timeout_s)
        return None
    except Exception as exc:
        logger.warning("CLI brain %s failed: %s", chosen, exc)
        return None
    finally:
        if tmp_out is not None:
            try:
                tmp_out.unlink(missing_ok=True)
            except OSError:
                pass


def _completions_url(base_url: str) -> str:
    norm = base_url.strip().rstrip("/")
    if norm.endswith("/v1/chat/completions"):
        return norm
    return f"{norm}/v1/chat/completions"


async def _post_openai_chat(
    client: httpx.AsyncClient,
    url: str,
    messages: list[dict[str, str]],
    system_prompt: str,
    model: str | None = None,
) -> str | None:
    payload: dict[str, Any] = {
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "temperature": 0.4,
    }
    if model:
        payload["model"] = model
    resp = await client.post(_completions_url(url), json=payload)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") if isinstance(data, dict) else None
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                content = msg["content"].strip()
                if content:
                    return content
    return None


async def call_brain(
    messages: list[dict[str, str]],
    system_prompt: str,
    backends: list[dict[str, Any]] | None = None,
    client: httpx.AsyncClient | None = None,
) -> str | None:
    """Call the configured conversational brain (zero service lock-in).

    Priority:
      1. Explicit `JARVIS_LLM_URL` (OpenAI-compatible `/v1/chat/completions`).
      2. Explicit local `JARVIS_BRAIN_CLI` (`codex|claude|grok|agy`) when installed locally.
      3. Discovered online `voice-gpu` backends' `/v1/chat/completions` bridge.
      4. Local auto-detected subscription CLI (`codex` -> `claude` -> `grok` -> `agy`).
      5. None (caller falls back to built-in deterministic orchestrator).
    """
    pref = brain_cli_preference()
    explicit_url = llm_url_override()

    own_client = client is None
    http_client = httpx.AsyncClient(timeout=BRAIN_TIMEOUT) if own_client else client

    try:
        # 1. Explicit OpenAI-compatible URL override
        if explicit_url:
            try:
                reply = await _post_openai_chat(
                    http_client,
                    explicit_url,
                    messages,
                    system_prompt,
                    model=_env("JARVIS_LLM_MODEL", "") or None,
                )
                if reply:
                    return reply
            except Exception as exc:
                logger.warning("JARVIS_LLM_URL %s failed: %s", explicit_url, exc)

        if pref in {"none", "off", "disabled", "deterministic"}:
            return None

        # 2. If user explicitly pinned a subscription CLI and it's installed locally, use it directly
        if pref in CLI_ORDER and shutil.which(pref):
            reply = await run_cli_brain(messages, system_prompt, cli_name=pref)
            if reply:
                return reply

        # 3. Try discovered worker `/v1/chat/completions` endpoints
        for backend in backends or []:
            base = str(backend.get("url") or "").strip()
            if not base:
                continue
            try:
                reply = await _post_openai_chat(
                    http_client,
                    base,
                    messages,
                    system_prompt,
                    model=pref if pref in CLI_ORDER else None,
                )
                if reply:
                    return reply
            except Exception as exc:
                logger.debug("Worker brain %s unavailable: %s", base, exc)

        # 4. Local auto-detected subscription CLI (codex -> claude -> grok -> agy)
        local_cli = detect_local_cli(pref)
        if local_cli:
            reply = await run_cli_brain(messages, system_prompt, cli_name=local_cli)
            if reply:
                return reply

        return None
    finally:
        if own_client:
            await http_client.aclose()


# ---------------------------------------------------------------------------
# Live context builders & Tether/Mem0 helpers
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_BASE = """You are Jarvis, Alvin's always-on personal orchestrator running across his Tailnet. Never refer to yourself as Codex, Claude, Grok, or an AI language model; you are Jarvis. When asked who you are, answer concisely and naturally as Jarvis.

Voice style rules:
- Reply in 1 to 3 crisp spoken sentences, sharp and natural like Iron Man's Jarvis or Grokbot.
- Plain natural speech only: NO markdown, NO bullet lists, NO code blocks, NO robotic jargon, and NO em dashes.
- Answer greetings, casual chat, follow-up questions, status checks, and memory questions directly in this conversation.
- NEVER dispatch a background job for casual conversation, greetings, or simple questions.

Tool protocol:
Only when Alvin genuinely asks to offload background work to a machine, cancel a running job, or save a fact to long-term memory, respond with a single JSON object (and nothing else):
- Dispatch background job: {"tool": "dispatch_job", "runner": "codex|claude|grok|agy|shell", "prompt": "clear task description", "repo": null, "say": "Short spoken confirmation."}
- Cancel active job: {"tool": "cancel_job", "job_id": "id or latest", "say": "Canceled it."}
- Save memory: {"tool": "remember", "fact": "fact to store", "say": "Got it, I'll remember that."}
"""


async def _fetch_relevant_memories(
    query: str,
    limit: int = 3,
    memory_client: httpx.AsyncClient | None = None,
) -> list[str]:
    mem_base = memory_url()
    if not mem_base or not query.strip():
        return []

    own_client = memory_client is None
    cli = httpx.AsyncClient(timeout=MEMORY_TIMEOUT) if own_client else memory_client
    try:
        resp = await asyncio.wait_for(
            cli.post(
                f"{mem_base}/memory/search",
                json={"query": query, "user_id": memory_user_id(), "limit": limit},
            ),
            timeout=1.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw_results = payload.get("results") if isinstance(payload, dict) else []
        if not isinstance(raw_results, list):
            return []
        memories: list[str] = []
        for item in raw_results[:limit]:
            if isinstance(item, dict):
                txt = str(item.get("text") or "").strip()
                if txt:
                    memories.append(txt)
        return memories
    except Exception as exc:
        logger.debug("Best-effort memory lookup skipped: %s", exc)
        return []
    finally:
        if own_client:
            await cli.aclose()


_TAILSCALE_CACHE_TTL_S = 10.0
_tailscale_cache: tuple[float, list[dict[str, Any]]] | None = None


async def get_tailscale_peers(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Query `tailscale status --json` with a 2s timeout and ~10s cache."""
    global _tailscale_cache
    now = time.monotonic()
    if (
        not force_refresh
        and _tailscale_cache is not None
        and (now - _tailscale_cache[0]) < _TAILSCALE_CACHE_TTL_S
    ):
        return list(_tailscale_cache[1])

    ts_bin = shutil.which("tailscale")
    if not ts_bin:
        for candidate in ("/run/current-system/sw/bin/tailscale", "/usr/bin/tailscale", "/opt/homebrew/bin/tailscale"):
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                ts_bin = candidate
                break
    if not ts_bin:
        _tailscale_cache = (now, [])
        return []

    try:
        proc = await asyncio.create_subprocess_exec(
            ts_bin,
            "status",
            "--json",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
        if proc.returncode != 0 or not stdout_bytes:
            _tailscale_cache = (now, [])
            return []

        payload = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
        if not isinstance(payload, dict):
            _tailscale_cache = (now, [])
            return []

        peers: list[dict[str, Any]] = []

        def _extract(entry: Any, *, is_self: bool = False) -> dict[str, Any] | None:
            if not isinstance(entry, dict):
                return None
            ips = entry.get("TailscaleIPs") or []
            ip = str(ips[0]).strip() if isinstance(ips, list) and ips else ""
            hostname = str(entry.get("HostName") or "").strip()
            if not hostname:
                dns = str(entry.get("DNSName") or "").strip().rstrip(".")
                hostname = dns.split(".")[0] if dns else ip
            if not hostname:
                return None
            online = True if is_self and entry.get("Online") is None else bool(entry.get("Online", False))
            return {
                "hostname": hostname,
                "tailscale_ip": ip,
                "os": str(entry.get("OS") or "").strip(),
                "online": online,
                "is_self": is_self,
            }

        self_node = _extract(payload.get("Self"), is_self=True)
        if self_node:
            peers.append(self_node)

        peer_map = payload.get("Peer")
        if isinstance(peer_map, dict):
            for peer_entry in peer_map.values():
                extracted = _extract(peer_entry, is_self=False)
                if extracted:
                    peers.append(extracted)

        _tailscale_cache = (now, peers)
        return list(peers)
    except Exception as exc:
        logger.debug("tailscale status skipped: %s", exc)
        _tailscale_cache = (now, [])
        return []


def _norm_host(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def merge_fleet_nodes(
    tether_nodes: list[dict[str, Any]],
    tailscale_peers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge Tether /v1/nodes with Tailscale peers into a unified fleet list."""
    by_ip: dict[str, dict[str, Any]] = {}
    by_host: dict[str, dict[str, Any]] = {}
    merged: list[dict[str, Any]] = []

    for node in tether_nodes:
        if not isinstance(node, dict):
            continue
        hostname = str(node.get("hostname") or node.get("id") or "unknown").strip()
        ip = str(node.get("tailscale_ip") or "").strip()
        online = str(node.get("status", "")).lower() == "online"
        entry: dict[str, Any] = {
            "hostname": hostname,
            "tailscale_ip": ip,
            "os": str(node.get("os") or "").strip(),
            "online": online,
            "tether_agent": True,
            "tags": list(node.get("tags") or []),
            "cpu_load_1m": node.get("cpu_load_1m"),
            "cpu_cores": node.get("cpu_cores"),
        }
        merged.append(entry)
        if ip:
            by_ip[ip] = entry
        norm = _norm_host(hostname)
        if norm:
            by_host[norm] = entry

    for peer in tailscale_peers:
        if not isinstance(peer, dict):
            continue
        ip = str(peer.get("tailscale_ip") or "").strip()
        hostname = str(peer.get("hostname") or ip or "unknown").strip()
        norm = _norm_host(hostname)
        existing = (by_ip.get(ip) if ip else None) or (by_host.get(norm) if norm else None)
        if existing is not None:
            if not existing.get("os") and peer.get("os"):
                existing["os"] = peer["os"]
            if not existing.get("tailscale_ip") and ip:
                existing["tailscale_ip"] = ip
            if peer.get("online"):
                existing["online"] = True
            continue

        entry = {
            "hostname": hostname,
            "tailscale_ip": ip,
            "os": str(peer.get("os") or "").strip(),
            "online": bool(peer.get("online", False)),
            "tether_agent": False,
            "tags": [],
            "cpu_load_1m": None,
            "cpu_cores": None,
        }
        merged.append(entry)
        if ip:
            by_ip[ip] = entry
        if norm:
            by_host[norm] = entry

    return merged


async def get_cluster_context(
    client: httpx.AsyncClient,
    *,
    include_tailscale: bool = True,
) -> dict[str, Any]:
    """Fetch merged Tailnet + Tether fleet nodes and recent Tether jobs."""
    base = tether_server_url()
    headers = tether_headers()

    async def _get_nodes() -> list[dict[str, Any]]:
        try:
            resp = await asyncio.wait_for(
                client.get(f"{base}/v1/nodes", headers=headers),
                timeout=1.5,
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []
        except Exception:
            return []

    async def _get_jobs() -> list[dict[str, Any]]:
        try:
            resp = await asyncio.wait_for(
                client.get(f"{base}/v1/jobs", headers=headers),
                timeout=1.5,
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []
        except Exception:
            return []

    async def _get_ts() -> list[dict[str, Any]]:
        if not include_tailscale:
            return []
        return await get_tailscale_peers()

    tether_nodes, ts_peers, jobs = await asyncio.gather(_get_nodes(), _get_ts(), _get_jobs())
    fleet = merge_fleet_nodes(tether_nodes, ts_peers)
    return {"fleet": fleet, "tether_nodes": tether_nodes, "jobs": jobs}


async def _build_live_context(
    utterance: str,
    client: httpx.AsyncClient,
    memory_client: httpx.AsyncClient | None = None,
    *,
    include_tailscale: bool = True,
) -> str:
    cluster, memories = await asyncio.gather(
        get_cluster_context(client, include_tailscale=include_tailscale),
        _fetch_relevant_memories(utterance, limit=3, memory_client=memory_client),
    )

    sections: list[str] = []
    fleet = cluster["fleet"]
    jobs = cluster["jobs"]

    if fleet:
        node_lines = []
        for n in fleet[:16]:
            state = "online" if n.get("online") else "offline"
            details = [state]
            if n.get("os"):
                details.append(str(n["os"]))
            if n.get("tailscale_ip"):
                details.append(str(n["tailscale_ip"]))
            if n.get("tether_agent"):
                tags = ",".join(n.get("tags") or [])
                details.append(f"tether-agent:{tags}" if tags else "tether-agent")
            else:
                details.append("no-tether-agent")
            node_lines.append(f"{n['hostname']} ({', '.join(details)})")
        sections.append("Tailnet fleet: " + "; ".join(node_lines))
    else:
        sections.append("Tailnet fleet: none reported")

    if jobs:
        jobs_sorted = sorted(jobs, key=lambda j: str(j.get("created_at") or ""), reverse=True)[:5]
        job_lines = [
            f"{j.get('id', '?')}: {j.get('name') or j.get('runner') or 'job'} [{j.get('status', '?')}]"
            for j in jobs_sorted
        ]
        sections.append("Recent Tether jobs: " + "; ".join(job_lines))
    else:
        sections.append("Recent Tether jobs: none")

    if memories:
        sections.append("Recalled memories: " + " | ".join(memories))

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# JarvisOrchestrator
# ---------------------------------------------------------------------------

class JarvisOrchestrator:
    """Long-running conversational Jarvis orchestrator."""

    def __init__(
        self,
        session: JarvisSession | None = None,
        session_file: str | Path | None = None,
        max_turns: int = 24,
    ) -> None:
        self.session = session or JarvisSession(session_file=session_file, max_turns=max_turns)

    def history(self) -> list[dict[str, Any]]:
        return self.session.history()

    def reset(self) -> None:
        self.session.reset()

    def record_proactive_event(self, text: str) -> None:
        self.session.record_proactive_event(text)

    def brain_mode(self, backends: list[dict[str, Any]] | None = None) -> str:
        if llm_url_override():
            return f"llm:{llm_url_override()}"
        pref = brain_cli_preference()
        if pref in {"none", "off", "disabled", "deterministic"}:
            return "deterministic"
        if pref in CLI_ORDER and shutil.which(pref):
            return f"cli:{pref}"
        if backends:
            return f"worker-bridge:{pref}"
        local_cli = detect_local_cli(pref)
        if local_cli:
            return f"cli:{local_cli}"
        return "deterministic"

    async def _dispatch_job(
        self,
        client: httpx.AsyncClient,
        runner: str,
        prompt: str,
        repo: str | None = None,
        say: str | None = None,
        memory_client: httpx.AsyncClient | None = None,
    ) -> IntentResult:
        chosen_runner = runner.lower() if runner and runner.lower() in VALID_RUNNERS else default_dispatch_runner()
        name = _short_job_name(prompt, chosen_runner)
        full_prompt = prompt
        memories = await _fetch_relevant_memories(prompt, limit=3, memory_client=memory_client)
        if memories:
            context_lines = "\n".join(f"- {m}" for m in memories)
            full_prompt = f"{prompt}\n\nRelevant memories:\n{context_lines}"
        payload: dict[str, Any] = {
            "name": name,
            "runner": chosen_runner,
            "prompt": full_prompt,
        }
        if repo:
            payload["repo"] = repo

        base = tether_server_url()
        headers = tether_headers()
        resp = await client.post(f"{base}/v1/jobs", headers=headers, json=payload)
        resp.raise_for_status()
        job = resp.json() if resp.content else {}
        job_id = str(job.get("id")) if isinstance(job, dict) and job.get("id") else None
        job_name = str(job.get("name") or name) if isinstance(job, dict) else name
        spoken = sanitize_spoken_reply(say) if say else f"On it. Handing that to {chosen_runner} now."
        return IntentResult(
            reply=spoken,
            action="dispatch",
            job_id=job_id,
            job_name=job_name,
            runner=chosen_runner,
        )

    async def _cancel_job(
        self,
        client: httpx.AsyncClient,
        job_id: str | None = None,
        say: str | None = None,
    ) -> IntentResult:
        base = tether_server_url()
        headers = tether_headers()
        target_id = (job_id or "").strip()
        target_name = target_id[:8] if target_id else ""

        if not target_id or target_id.lower() in {"latest", "current", "active"}:
            resp = await client.get(f"{base}/v1/jobs", headers=headers)
            resp.raise_for_status()
            jobs = resp.json() if isinstance(resp.json(), list) else []
            active = [
                j for j in jobs if str(j.get("status", "")).lower() in {"running", "queued"}
            ]
            if not active:
                return IntentResult(reply="There are no active jobs to cancel.", action="cancel")
            active.sort(key=lambda j: str(j.get("created_at") or ""), reverse=True)
            target = active[0]
            target_id = str(target["id"])
            target_name = str(target.get("name") or target_id[:8])

        cancel_resp = await client.post(
            f"{base}/v1/jobs/{target_id}/cancel",
            headers=headers,
        )
        cancel_resp.raise_for_status()
        spoken = sanitize_spoken_reply(say) if say else f"Canceled {target_name or target_id}."
        return IntentResult(
            reply=spoken,
            action="cancel",
            job_id=target_id,
            job_name=target_name or target_id,
        )

    async def _remember_fact(
        self,
        fact: str,
        client: httpx.AsyncClient,
        say: str | None = None,
        memory_client: httpx.AsyncClient | None = None,
    ) -> IntentResult:
        mem_base = memory_url()
        if not mem_base:
            return IntentResult(reply="Memory service is not configured.", action="error")
        mem_cli = memory_client or client
        try:
            resp = await mem_cli.post(
                f"{mem_base}/memory/add",
                json={
                    "text": fact,
                    "user_id": memory_user_id(),
                    "source": "voice",
                },
            )
            resp.raise_for_status()
            spoken = sanitize_spoken_reply(say) if say else "Got it, I'll remember that."
            return IntentResult(reply=spoken, action="memory_add")
        except Exception as exc:
            logger.warning("Memory add failed: %s", exc)
            return IntentResult(
                reply="I couldn't reach the memory service right now.",
                action="error",
            )

    async def _execute_tool(
        self,
        tool_call: dict[str, Any],
        client: httpx.AsyncClient,
        memory_client: httpx.AsyncClient | None = None,
    ) -> IntentResult:
        tool_name = str(tool_call.get("tool") or "").strip().lower()
        say = str(tool_call.get("say") or "").strip() or None

        if tool_name == "dispatch_job":
            runner = str(tool_call.get("runner") or default_dispatch_runner()).strip().lower()
            prompt = str(tool_call.get("prompt") or "").strip()
            repo = tool_call.get("repo")
            repo_str = str(repo).strip() if isinstance(repo, str) and repo.strip() else None
            if not prompt:
                return IntentResult(
                    reply=say or "Tell me what you want the worker to do.",
                    action="chat",
                )
            res = await self._dispatch_job(
                client=client,
                runner=runner,
                prompt=prompt,
                repo=repo_str,
                say=say,
                memory_client=memory_client,
            )
            self.session.add_message(
                "system",
                f"[Tool result] Dispatched {res.runner} job {res.job_name} (id={res.job_id}).",
            )
            return res

        if tool_name == "cancel_job":
            job_id = str(tool_call.get("job_id") or "").strip() or None
            res = await self._cancel_job(client=client, job_id=job_id, say=say)
            self.session.add_message(
                "system",
                f"[Tool result] Cancel job ({res.job_id or 'none'}): {res.reply}",
            )
            return res

        if tool_name == "remember":
            fact = str(tool_call.get("fact") or "").strip()
            if not fact:
                return IntentResult(reply=say or "What should I remember?", action="chat")
            res = await self._remember_fact(
                fact=fact,
                client=client,
                say=say,
                memory_client=memory_client,
            )
            self.session.add_message("system", f"[Tool result] Remembered: {fact}")
            return res

        return IntentResult(
            reply=say or "Done.",
            action="chat",
        )

    async def _deterministic_turn(
        self,
        cleaned: str,
        client: httpx.AsyncClient,
        memory_client: httpx.AsyncClient | None = None,
        *,
        include_tailscale: bool = False,
    ) -> IntentResult:
        # 0. Smalltalk / greetings
        smalltalk = match_smalltalk(cleaned)
        if smalltalk is not None:
            return IntentResult(reply=smalltalk, action="chat", brain="deterministic")

        # 1. Explicit runner dispatch
        explicit = _match_explicit_dispatch(cleaned)
        if explicit is not None:
            runner, prompt = explicit
            res = await self._dispatch_job(
                client=client,
                runner=runner,
                prompt=prompt,
                memory_client=memory_client,
            )
            res.brain = "deterministic"
            return res

        # 2. Memory: remember
        remember_fact = _match_remember(cleaned)
        if remember_fact is not None:
            res = await self._remember_fact(
                fact=remember_fact,
                client=client,
                memory_client=memory_client,
            )
            res.brain = "deterministic"
            return res

        # 3. Memory: recall
        recall_query = _match_recall(cleaned)
        if recall_query is not None:
            mem_base = memory_url()
            if not mem_base:
                return IntentResult(reply="Memory service is not configured.", action="error")
            mem_cli = memory_client or client
            try:
                resp = await mem_cli.post(
                    f"{mem_base}/memory/search",
                    json={"query": recall_query, "user_id": memory_user_id(), "limit": 3},
                )
                resp.raise_for_status()
                payload = resp.json() if resp.content else {}
                results = payload.get("results", []) if isinstance(payload, dict) else []
                return IntentResult(
                    reply=_format_spoken_memories(recall_query, results),
                    action="memory_search",
                    brain="deterministic",
                )
            except Exception as exc:
                logger.warning("Memory search failed: %s", exc)
                return IntentResult(
                    reply="I couldn't reach the memory service right now.",
                    action="error",
                )

        # 4. Cancel active job
        if _CANCEL_RE.search(cleaned):
            res = await self._cancel_job(client=client)
            res.brain = "deterministic"
            return res

        # 5. Cluster status
        base = tether_server_url()
        headers = tether_headers()
        if _STATUS_RE.search(cleaned):
            resp = await client.get(f"{base}/v1/nodes", headers=headers)
            resp.raise_for_status()
            nodes = resp.json() if isinstance(resp.json(), list) else []
            ts_peers = await get_tailscale_peers() if include_tailscale else []
            fleet = merge_fleet_nodes(nodes, ts_peers)
            online = [n for n in fleet if n.get("online")]
            if not online:
                return IntentResult(
                    reply="No machines are online right now.",
                    action="status",
                    brain="deterministic",
                )
            names = [str(n.get("hostname") or "unknown") for n in online]
            noun = "machine is" if len(online) == 1 else "machines are"
            reply = f"{_count_word(len(online))} {noun} online: {_human_join(names)}. All clear."
            return IntentResult(reply=reply, action="status", brain="deterministic")

        # 6. Recent / active jobs
        if _JOBS_RE.search(cleaned):
            resp = await client.get(f"{base}/v1/jobs", headers=headers)
            resp.raise_for_status()
            jobs = resp.json() if isinstance(resp.json(), list) else []
            if not jobs:
                return IntentResult(
                    reply="No jobs have been run yet.",
                    action="jobs",
                    brain="deterministic",
                )
            jobs_sorted = sorted(
                jobs,
                key=lambda j: str(j.get("created_at") or ""),
                reverse=True,
            )
            running = [j for j in jobs_sorted if str(j.get("status", "")).lower() == "running"]
            queued = [j for j in jobs_sorted if str(j.get("status", "")).lower() == "queued"]
            if running or queued:
                parts: list[str] = []
                if running:
                    names = [str(j.get("name") or j.get("runner") or "job") for j in running[:3]]
                    parts.append(f"{len(running)} running: {_human_join(names)}")
                if queued:
                    parts.append(f"{len(queued)} queued")
                return IntentResult(
                    reply=f"Currently {', and '.join(parts)}.",
                    action="jobs",
                    brain="deterministic",
                )
            latest = jobs_sorted[0]
            latest_name = str(latest.get("name") or latest.get("runner") or "the latest job")
            latest_status = str(latest.get("status") or "finished").lower()
            return IntentResult(
                reply=f"No active jobs. The latest job, {latest_name}, {latest_status}.",
                action="jobs",
                brain="deterministic",
            )

        # 7. Only dispatch a job if the user clearly asked for an engineering/background action
        if _ACTIONABLE_TASK_RE.search(cleaned):
            res = await self._dispatch_job(
                client=client,
                runner=default_dispatch_runner(),
                prompt=cleaned,
                memory_client=memory_client,
            )
            res.brain = "deterministic"
            return res

        # 8. Casual conversation fallback: NEVER blindly dispatch to codex!
        return IntentResult(
            reply="Got you. My full reasoning brain is offline right now, but I'm here. Ask for cluster status, active jobs, or tell me to run a task.",
            action="chat",
            brain="deterministic",
        )

    async def handle_turn(
        self,
        text: str,
        *,
        client: httpx.AsyncClient | None = None,
        memory_client: httpx.AsyncClient | None = None,
        backends: list[dict[str, Any]] | None = None,
        use_brain: bool = True,
    ) -> IntentResult:
        """Process one conversational turn in the long-running Jarvis session."""
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        if not cleaned:
            return IntentResult(reply="I didn't catch that. Try again.", action="noop")

        # Strip polite wake-word prefix if followed by more words
        stripped = re.sub(r"^(?:hey\s+|ok\s+)?jarvis[,:\s]+", "", cleaned, flags=re.I).strip()
        if stripped:
            cleaned = stripped

        self.session.add_message("user", cleaned)

        own_client = client is None
        http_client = httpx.AsyncClient(timeout=TETHER_TIMEOUT) if own_client else client

        try:
            # Fast-path instant greetings so "Hello, Hi." feels zero-latency even with brain enabled
            fast_smalltalk = match_smalltalk(cleaned)
            if fast_smalltalk is not None and not use_brain:
                self.session.add_message("assistant", fast_smalltalk)
                return IntentResult(reply=fast_smalltalk, action="chat", brain="deterministic")

            if use_brain:
                live_context = await _build_live_context(
                    cleaned,
                    http_client,
                    memory_client=memory_client,
                    include_tailscale=own_client,
                )
                system_prompt = f"{_SYSTEM_PROMPT_BASE}\nLive Tether Context:\n{live_context}"
                brain_raw = await call_brain(
                    self.session.llm_messages(),
                    system_prompt,
                    backends=backends,
                )
                if brain_raw:
                    tool_call, spoken = parse_tool_call(brain_raw)
                    if tool_call is not None:
                        res = await self._execute_tool(
                            tool_call,
                            client=http_client,
                            memory_client=memory_client,
                        )
                        res.brain = "brain"
                        self.session.add_message("assistant", res.reply)
                        return res
                    reply_text = spoken or sanitize_spoken_reply(brain_raw)
                    if reply_text:
                        self.session.add_message("assistant", reply_text)
                        return IntentResult(reply=reply_text, action="chat", brain="brain")

            # Fallback to built-in deterministic orchestrator
            res = await self._deterministic_turn(
                cleaned,
                client=http_client,
                memory_client=memory_client,
                include_tailscale=own_client,
            )
            self.session.add_message("assistant", res.reply)
            return res

        except httpx.HTTPStatusError as exc:
            logger.warning("Tether HTTP error: %s", exc)
            reply = f"Tether returned an error: HTTP {exc.response.status_code}."
            self.session.add_message("assistant", reply)
            return IntentResult(reply=reply, action="error")
        except Exception as exc:
            logger.warning("Tether request failed: %s", exc)
            reply = "I couldn't reach the Tether server right now."
            self.session.add_message("assistant", reply)
            return IntentResult(reply=reply, action="error")
        finally:
            if own_client:
                await http_client.aclose()
