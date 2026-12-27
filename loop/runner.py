#!/usr/bin/env python3
"""Autonomous Karpathy `autoresearch`-style solo loop over Tether + Mem0.

Pure Python standard library implementation (zero external dependencies).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

VALID_DIRECTIONS = ("min", "max")
VALID_RUNNERS = ("codex", "grok", "agy", "shell")
TERMINAL_JOB_STATUSES = ("succeeded", "failed", "canceled")
TSV_COLUMNS = ("iter", "job_id", "metric", "status", "branch", "summary")


@dataclasses.dataclass
class ProgramConfig:
    name: str
    repo_url: str
    base_branch: str
    runner: str
    eval_cmd: str
    metric_regex: str
    direction: str
    max_iterations: int = 20
    budget_minutes: int = 60
    require_approval_for_external: bool = True
    body: str = ""
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class IterationResult:
    iteration: int
    job_id: str
    metric: Optional[float]
    status: str  # keep | discard | crash
    branch: str
    summary: str


@dataclasses.dataclass
class JobRunResult:
    job_id: str
    status: str
    exit_code: Optional[int]
    logs: str
    result_summary: Optional[str] = None


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""

    # Single-quoted YAML string: literal except '' -> '
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")

    # Double-quoted YAML string: handle common escapes while preserving unknown escapes like \s
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        inner = val[1:-1]
        out: list[str] = []
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "\\" and i + 1 < len(inner):
                nxt = inner[i + 1]
                escape_map = {
                    "\\": "\\",
                    '"': '"',
                    "n": "\n",
                    "t": "\t",
                    "r": "\r",
                }
                if nxt in escape_map:
                    out.append(escape_map[nxt])
                else:
                    out.append("\\" + nxt)
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out)

    # Inline list: [a, b, c]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in inner.split(",")]

    low = val.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "~"):
        return None

    if re.fullmatch(r"[+-]?\d+", val):
        try:
            return int(val)
        except ValueError:
            pass

    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", val):
        try:
            return float(val)
        except ValueError:
            pass

    return val


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter delimited by `---` lines and return (meta, body)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("program.md must start with YAML frontmatter delimited by '---'")

    end_idx: Optional[int] = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        raise ValueError("Unterminated YAML frontmatter: missing closing '---'")

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()

    meta: dict[str, Any] = {}
    current_list_key: Optional[str] = None

    for raw_line in fm_lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith("- ") and current_list_key is not None:
            meta[current_list_key].append(_parse_yaml_scalar(stripped[2:]))
            continue

        if ":" not in raw_line:
            raise ValueError(f"Invalid frontmatter line (expected 'key: value'): {raw_line!r}")

        key, raw_val = raw_line.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in frontmatter line: {raw_line!r}")

        val_stripped = raw_val.strip()
        if val_stripped == "":
            meta[key] = []
            current_list_key = key
        else:
            meta[key] = _parse_yaml_scalar(val_stripped)
            current_list_key = None

    return meta, body


def parse_program_text(text: str) -> ProgramConfig:
    """Parse program.md contents into a validated ProgramConfig."""
    meta, body = parse_frontmatter(text)

    required = ("name", "eval_cmd", "metric_regex", "direction")
    missing = [k for k in required if not meta.get(k)]
    if missing:
        raise ValueError(f"Missing required frontmatter field(s): {', '.join(missing)}")

    direction = str(meta["direction"]).strip().lower()
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"Invalid direction {direction!r}; expected one of {VALID_DIRECTIONS}")

    runner = str(meta.get("runner", "codex")).strip().lower()
    if runner not in VALID_RUNNERS:
        raise ValueError(f"Invalid runner {runner!r}; expected one of {VALID_RUNNERS}")

    metric_regex = str(meta["metric_regex"])
    try:
        re.compile(metric_regex)
    except re.error as exc:
        raise ValueError(f"Invalid metric_regex {metric_regex!r}: {exc}") from exc

    max_iterations = int(meta.get("max_iterations", 20))
    budget_minutes = int(meta.get("budget_minutes", 60))
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if budget_minutes <= 0:
        raise ValueError("budget_minutes must be positive")

    req_approval = meta.get("require_approval_for_external", True)
    if isinstance(req_approval, str):
        req_approval = req_approval.strip().lower() in ("true", "yes", "1")
    else:
        req_approval = bool(req_approval)

    known_keys = {
        "name",
        "repo_url",
        "base_branch",
        "runner",
        "eval_cmd",
        "metric_regex",
        "direction",
        "max_iterations",
        "budget_minutes",
        "require_approval_for_external",
    }
    extra = {k: v for k, v in meta.items() if k not in known_keys}

    return ProgramConfig(
        name=str(meta["name"]).strip(),
        repo_url=str(meta.get("repo_url") or "").strip(),
        base_branch=str(meta.get("base_branch") or "main").strip(),
        runner=runner,
        eval_cmd=str(meta["eval_cmd"]).strip(),
        metric_regex=metric_regex,
        direction=direction,
        max_iterations=max_iterations,
        budget_minutes=budget_minutes,
        require_approval_for_external=req_approval,
        body=body,
        extra=extra,
    )


def load_program(path: str | Path) -> ProgramConfig:
    return parse_program_text(Path(path).read_text(encoding="utf-8"))


def extract_metric(text: str, metric_regex: str) -> Optional[float]:
    """Extract the last finite float matching metric_regex from text."""
    pattern = re.compile(metric_regex)
    matches = list(pattern.finditer(text))
    if not matches:
        return None

    for match in reversed(matches):
        raw = match.group(1) if match.lastindex and match.lastindex >= 1 else match.group(0)
        try:
            value = float(raw.strip())
        except (ValueError, AttributeError):
            continue
        if math.isfinite(value):
            return value
    return None


def extract_summary(logs: str, fallback: str = "") -> str:
    """Extract a concise one-line summary from job logs."""
    for line in reversed(logs.splitlines()):
        stripped = line.strip()
        if stripped.upper().startswith("SUMMARY:"):
            candidate = stripped.split(":", 1)[1].strip()
            if candidate:
                return _sanitize_tsv_field(candidate)[:240]

    if fallback:
        return _sanitize_tsv_field(fallback)[:240]

    for line in reversed(logs.splitlines()):
        stripped = line.strip()
        if stripped:
            return _sanitize_tsv_field(stripped)[:240]

    return "no summary"


def decide_outcome(
    metric: Optional[float],
    best_metric: Optional[float],
    direction: str,
    exit_code: Optional[int] = 0,
    job_status: str = "succeeded",
) -> tuple[str, Optional[float]]:
    """Return (status, updated_best_metric) where status is keep, discard, or crash."""
    direction = direction.strip().lower()
    if direction not in VALID_DIRECTIONS:
        raise ValueError(f"Invalid direction {direction!r}; expected one of {VALID_DIRECTIONS}")

    if job_status != "succeeded" or (exit_code is not None and exit_code != 0) or metric is None:
        return "crash", best_metric

    if not math.isfinite(metric):
        return "crash", best_metric

    if best_metric is None:
        return "keep", metric

    if direction == "min":
        if metric < best_metric:
            return "keep", metric
        return "discard", best_metric

    # direction == "max"
    if metric > best_metric:
        return "keep", metric
    return "discard", best_metric


def _sanitize_tsv_field(value: str) -> str:
    return " ".join(value.replace("\t", " ").replace("\r", " ").replace("\n", " ").split())


def format_metric(metric: Optional[float]) -> str:
    if metric is None or not math.isfinite(metric):
        return "NA"
    return f"{metric:.6g}"


def append_result_tsv(path: str | Path, result: IterationResult) -> None:
    """Append a single iteration result row to results.tsv, writing header if needed."""
    tsv_path = Path(path)
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not tsv_path.exists() or tsv_path.stat().st_size == 0

    row = "\t".join(
        [
            str(result.iteration),
            _sanitize_tsv_field(result.job_id),
            format_metric(result.metric),
            _sanitize_tsv_field(result.status),
            _sanitize_tsv_field(result.branch),
            _sanitize_tsv_field(result.summary),
        ]
    )

    with tsv_path.open("a", encoding="utf-8") as fh:
        if write_header:
            fh.write("\t".join(TSV_COLUMNS) + "\n")
        fh.write(row + "\n")


def load_results_tsv(path: str | Path) -> list[IterationResult]:
    """Load existing rows from results.tsv if present."""
    tsv_path = Path(path)
    if not tsv_path.exists():
        return []

    rows: list[IterationResult] = []
    with tsv_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if idx == 0 and tuple(parts[: len(TSV_COLUMNS)]) == TSV_COLUMNS:
                continue
            if len(parts) < 6:
                continue
            try:
                iteration = int(parts[0])
            except ValueError:
                continue
            raw_metric = parts[2].strip()
            metric: Optional[float] = None
            if raw_metric and raw_metric.upper() != "NA":
                try:
                    parsed = float(raw_metric)
                    if math.isfinite(parsed):
                        metric = parsed
                except ValueError:
                    metric = None
            rows.append(
                IterationResult(
                    iteration=iteration,
                    job_id=parts[1],
                    metric=metric,
                    status=parts[3],
                    branch=parts[4],
                    summary=parts[5],
                )
            )
    return rows


def build_experiment_prompt(
    program: ProgramConfig,
    iteration: int,
    best_metric: Optional[float],
    current_branch: str,
    recent_results: list[IterationResult],
    memories: list[str],
) -> str:
    """Build a crisp prompt combining program.md, best metric, history, and Mem0 lessons."""
    best_str = format_metric(best_metric) if best_metric is not None else "none yet (baseline)"
    goal_verb = "minimize" if program.direction == "min" else "maximize"

    sections: list[str] = [
        f"# Autoresearch Iteration {iteration}/{program.max_iterations}: {program.name}",
        (
            f"Objective: {goal_verb} the metric matched by `{program.metric_regex}` "
            f"(direction={program.direction}).\n"
            f"Current best metric: `{best_str}` (base branch: `{current_branch}`).\n"
            f"Evaluation command: `{program.eval_cmd}`."
        ),
    ]

    if program.require_approval_for_external:
        sections.append(
            "Safety guardrail: `require_approval_for_external=true`. "
            "Do NOT perform external side effects (network deployments, emails, external API posts, "
            "or paid third-party actions) without explicit human approval."
        )

    if program.body:
        sections.append("## Program Instructions\n" + program.body)

    if memories:
        mem_lines = "\n".join(f"- {m}" for m in memories[:5])
        sections.append("## Relevant Prior Lessons (Mem0)\n" + mem_lines)

    if recent_results:
        hist_lines = ["iter\tmetric\tstatus\tbranch\tsummary"]
        for r in recent_results[-8:]:
            hist_lines.append(
                f"{r.iteration}\t{format_metric(r.metric)}\t{r.status}\t{r.branch}\t{r.summary}"
            )
        sections.append("## Recent Experiment History\n```tsv\n" + "\n".join(hist_lines) + "\n```")

    sections.append(
        "## This Iteration's Task\n"
        "1. Formulate one focused hypothesis that has not already been discarded.\n"
        "2. Implement the minimal code change required.\n"
        f"3. Run `{program.eval_cmd}` and verify the output.\n"
        "4. Print a one-line `SUMMARY: <what you changed and observed>` and ensure the final metric "
        f"matches `{program.metric_regex}`."
    )

    return "\n\n".join(sections)


def _http_json(
    url: str,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 15.0,
) -> Any:
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data: Optional[bytes] = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        if not raw.strip():
            return None
        return json.loads(raw)


class MemoryClient:
    """Best-effort HTTP client for Mem0 service."""

    def __init__(self, base_url: Optional[str], user_id: str = "default", timeout: float = 8.0) -> None:
        self.base_url = base_url.rstrip("/") if base_url else ""
        self.user_id = user_id
        self.timeout = timeout

    def search(self, query: str, limit: int = 5) -> list[str]:
        if not self.base_url:
            return []
        url = f"{self.base_url}/memory/search"
        payload = {
            "query": query,
            "limit": limit,
            "top_k": limit,
            "user_id": self.user_id,
        }
        try:
            data = _http_json(url, method="POST", payload=payload, timeout=self.timeout)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(f"[loop] memory search skipped (offline/error): {exc}", file=sys.stderr)
            return []

        items: Any = data
        if isinstance(data, dict):
            items = data.get("results") or data.get("memories") or data.get("items") or []

        memories: list[str] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str) and item.strip():
                    memories.append(item.strip())
                elif isinstance(item, dict):
                    text = item.get("memory") or item.get("text") or item.get("content")
                    if isinstance(text, str) and text.strip():
                        memories.append(text.strip())
                if len(memories) >= limit:
                    break
        return memories

    def add(self, text: str, metadata: Optional[dict[str, Any]] = None) -> bool:
        if not self.base_url:
            return False
        url = f"{self.base_url}/memory/add"
        meta = dict(metadata or {})
        meta.setdefault("source", "autoresearch")
        payload = {
            "text": text,
            "content": text,
            "source": "autoresearch",
            "user_id": self.user_id,
            "metadata": meta,
        }
        try:
            _http_json(url, method="POST", payload=payload, timeout=self.timeout)
            return True
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(f"[loop] memory add skipped (offline/error): {exc}", file=sys.stderr)
            return False


class TetherClient:
    """HTTP client for Tether control plane (`/v1/jobs`, `/v1/jobs/{id}/logs`)."""

    def __init__(
        self,
        base_url: str,
        token: Optional[str] = None,
        poll_interval: float = 5.0,
        timeout: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token.strip() if token else None
        self.poll_interval = poll_interval
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}

    def submit_job(
        self,
        *,
        name: str,
        runner: str,
        prompt: str,
        repo_url: Optional[str] = None,
        base_branch: Optional[str] = None,
        push_branch: Optional[str] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "runner": runner,
            "prompt": prompt,
            "use_nix_shell": False,
            "constraints": {},
        }
        if repo_url:
            payload["repo_url"] = repo_url
        if base_branch:
            payload["base_branch"] = base_branch
        if push_branch:
            payload["push_branch"] = push_branch

        return _http_json(
            f"{self.base_url}/v1/jobs",
            method="POST",
            payload=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )

    def get_job(self, job_id: str) -> dict[str, Any]:
        return _http_json(
            f"{self.base_url}/v1/jobs/{job_id}",
            method="GET",
            headers=self._headers(),
            timeout=self.timeout,
        )

    def get_logs(self, job_id: str) -> str:
        entries = _http_json(
            f"{self.base_url}/v1/jobs/{job_id}/logs",
            method="GET",
            headers=self._headers(),
            timeout=self.timeout,
        )
        if not isinstance(entries, list):
            return ""
        return "\n".join(str(entry.get("line", "")) for entry in entries if isinstance(entry, dict))

    def run_job(
        self,
        *,
        name: str,
        runner: str,
        prompt: str,
        repo_url: Optional[str],
        base_branch: Optional[str],
        push_branch: Optional[str],
        deadline_monotonic: Optional[float] = None,
    ) -> JobRunResult:
        job = self.submit_job(
            name=name,
            runner=runner,
            prompt=prompt,
            repo_url=repo_url,
            base_branch=base_branch,
            push_branch=push_branch,
        )
        job_id = str(job["id"])

        while True:
            status = str(job.get("status", "")).lower()
            if status in TERMINAL_JOB_STATUSES:
                break
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                logs = self._safe_get_logs(job_id)
                return JobRunResult(
                    job_id=job_id,
                    status="canceled",
                    exit_code=-1,
                    logs=logs,
                    result_summary="budget exceeded while waiting for job",
                )
            time.sleep(self.poll_interval)
            job = self.get_job(job_id)

        logs = self._safe_get_logs(job_id)
        return JobRunResult(
            job_id=job_id,
            status=str(job.get("status", "failed")).lower(),
            exit_code=job.get("exit_code"),
            logs=logs,
            result_summary=job.get("result_summary"),
        )

    def _safe_get_logs(self, job_id: str) -> str:
        try:
            return self.get_logs(job_id)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(f"[loop] failed to fetch logs for {job_id}: {exc}", file=sys.stderr)
            return ""


def run_local_eval(
    eval_cmd: str,
    iteration: int,
    timeout_secs: Optional[float] = None,
) -> JobRunResult:
    """Run eval_cmd locally via shell for `--local` mode."""
    job_id = f"local-iter-{iteration:03d}"
    try:
        proc = subprocess.run(
            eval_cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_secs,
        )
        combined = proc.stdout
        if proc.stderr:
            combined = f"{combined}\n{proc.stderr}" if combined else proc.stderr
        status = "succeeded" if proc.returncode == 0 else "failed"
        return JobRunResult(
            job_id=job_id,
            status=status,
            exit_code=proc.returncode,
            logs=combined,
            result_summary=None,
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        return JobRunResult(
            job_id=job_id,
            status="failed",
            exit_code=-1,
            logs=f"{out}\n{err}\n[timeout after {timeout_secs}s]".strip(),
            result_summary="local eval timed out",
        )


def write_loop_state(path: str | Path, state: dict[str, Any]) -> None:
    """Atomically write loop_state.json for Jarvis Voice progress reporting."""
    state_path = Path(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, state_path)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip().lower()).strip("-")
    return slug or "experiment"


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def run_loop(
    program: ProgramConfig,
    *,
    tether_url: str,
    tether_token: Optional[str] = None,
    memory_url: Optional[str] = None,
    results_path: str | Path = "results.tsv",
    state_path: str | Path = "loop_state.json",
    local_mode: bool = False,
    dry_run: bool = False,
    poll_interval: float = 5.0,
    user_id: str = "default",
    job_executor: Optional[Callable[[int, str, str, str, float], JobRunResult]] = None,
) -> dict[str, Any]:
    """Execute the autonomous research loop until max_iterations or budget_minutes."""
    memory = MemoryClient(memory_url, user_id=user_id)
    tether = TetherClient(tether_url, token=tether_token, poll_interval=poll_interval)

    history = load_results_tsv(results_path)
    best_metric: Optional[float] = None
    best_branch: str = program.base_branch
    best_iteration: Optional[int] = None
    counts = {"keep": 0, "discard": 0, "crash": 0}

    for prev in history:
        if prev.status in counts:
            counts[prev.status] += 1
        if prev.status == "keep" and prev.metric is not None:
            status_check, updated = decide_outcome(prev.metric, best_metric, program.direction)
            if status_check == "keep":
                best_metric = updated
                best_branch = prev.branch or program.base_branch
                best_iteration = prev.iteration

    start_iter = (max((r.iteration for r in history), default=0)) + 1
    current_base_branch = best_branch
    slug = _slugify(program.name)

    started_at = _utc_now_iso()
    start_mono = time.monotonic()
    deadline_mono = start_mono + program.budget_minutes * 60.0

    state: dict[str, Any] = {
        "program": program.name,
        "direction": program.direction,
        "status": "dry_run" if dry_run else "running",
        "started_at": started_at,
        "updated_at": started_at,
        "elapsed_minutes": 0.0,
        "budget_minutes": program.budget_minutes,
        "iteration": start_iter - 1,
        "max_iterations": program.max_iterations,
        "best_metric": best_metric,
        "best_branch": best_branch,
        "best_iteration": best_iteration,
        "counts": dict(counts),
        "last_result": None,
        "results_path": str(results_path),
    }

    if not dry_run:
        write_loop_state(state_path, state)

    iterations_run = 0
    stop_reason = "completed"

    for offset in range(program.max_iterations):
        iteration = start_iter + offset
        now_mono = time.monotonic()
        remaining_secs = deadline_mono - now_mono
        if remaining_secs <= 0:
            stop_reason = "budget_exhausted"
            print(f"[loop] budget of {program.budget_minutes}m exhausted before iter {iteration}")
            break

        # 1. Fetch top 5 relevant prior lessons from Mem0 (best-effort)
        query = f"{program.name} {program.direction} optimization lessons"
        memories = memory.search(query, limit=5)

        # 2. Build experiment prompt
        push_branch = f"autoresearch/{slug}/iter-{iteration:03d}"
        prompt = build_experiment_prompt(
            program=program,
            iteration=iteration,
            best_metric=best_metric,
            current_branch=current_base_branch,
            recent_results=history,
            memories=memories,
        )

        if dry_run:
            print(f"=== DRY RUN iter {iteration} ({push_branch}) ===")
            print(prompt)
            state["iteration"] = iteration
            state["updated_at"] = _utc_now_iso()
            state["elapsed_minutes"] = round((time.monotonic() - start_mono) / 60.0, 2)
            return state

        # 3. Dispatch job via Tether or run locally
        job_name = f"autoresearch-{slug}-iter-{iteration:03d}"
        if job_executor is not None:
            run_res = job_executor(iteration, job_name, prompt, push_branch, remaining_secs)
        elif local_mode:
            run_res = run_local_eval(program.eval_cmd, iteration, timeout_secs=remaining_secs)
        else:
            run_res = tether.run_job(
                name=job_name,
                runner=program.runner,
                prompt=prompt,
                repo_url=program.repo_url or None,
                base_branch=current_base_branch,
                push_branch=push_branch,
                deadline_monotonic=deadline_mono,
            )

        # 4. Extract metric & decide keep / discard / crash
        metric = extract_metric(run_res.logs, program.metric_regex)
        status, new_best = decide_outcome(
            metric=metric,
            best_metric=best_metric,
            direction=program.direction,
            exit_code=run_res.exit_code,
            job_status=run_res.status,
        )
        summary = extract_summary(run_res.logs, fallback=run_res.result_summary or "")

        if status == "keep":
            best_metric = new_best
            best_branch = push_branch
            best_iteration = iteration
            current_base_branch = push_branch

        counts[status] += 1
        result = IterationResult(
            iteration=iteration,
            job_id=run_res.job_id,
            metric=metric,
            status=status,
            branch=push_branch,
            summary=summary,
        )
        history.append(result)
        iterations_run += 1

        # 5. Append to results.tsv & write takeaway to Mem0
        append_result_tsv(results_path, result)
        takeaway = (
            f"[{program.name}] iter {iteration} ({status}): "
            f"metric={format_metric(metric)} (best={format_metric(best_metric)}, "
            f"direction={program.direction}, branch={push_branch}). {summary}"
        )
        memory.add(
            takeaway,
            metadata={
                "source": "autoresearch",
                "program": program.name,
                "iteration": iteration,
                "job_id": run_res.job_id,
                "metric": metric,
                "best_metric": best_metric,
                "status": status,
                "branch": push_branch,
            },
        )

        # 6. Write loop_state.json for Jarvis Voice overnight progress reporting
        state.update(
            {
                "status": "running",
                "updated_at": _utc_now_iso(),
                "elapsed_minutes": round((time.monotonic() - start_mono) / 60.0, 2),
                "iteration": iteration,
                "best_metric": best_metric,
                "best_branch": best_branch,
                "best_iteration": best_iteration,
                "counts": dict(counts),
                "last_result": {
                    "iter": result.iteration,
                    "job_id": result.job_id,
                    "metric": result.metric,
                    "status": result.status,
                    "branch": result.branch,
                    "summary": result.summary,
                },
            }
        )
        write_loop_state(state_path, state)
        print(
            f"[loop] iter={iteration} job={result.job_id} metric={format_metric(metric)} "
            f"status={status} best={format_metric(best_metric)} :: {summary}"
        )

    state["status"] = stop_reason
    state["updated_at"] = _utc_now_iso()
    state["elapsed_minutes"] = round((time.monotonic() - start_mono) / 60.0, 2)
    state["iterations_run"] = iterations_run
    write_loop_state(state_path, state)
    return state


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a Karpathy autoresearch-style autonomous loop over Tether and Mem0."
    )
    parser.add_argument(
        "--program",
        required=True,
        help="Path to program.md (YAML frontmatter + markdown instructions).",
    )
    parser.add_argument(
        "--tether",
        default=os.environ.get("TETHER_SERVER", "http://core-hel1:7420"),
        help="Tether server URL (default: $TETHER_SERVER or http://core-hel1:7420).",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("TETHER_TOKEN"),
        help="Optional Tether bearer token (default: $TETHER_TOKEN).",
    )
    parser.add_argument(
        "--memory",
        default=os.environ.get("MEMORY_URL", "http://127.0.0.1:7422"),
        help="Mem0 HTTP service URL (default: $MEMORY_URL or http://127.0.0.1:7422).",
    )
    parser.add_argument(
        "--results",
        default="results.tsv",
        help="Path to TSV results log (default: results.tsv).",
    )
    parser.add_argument(
        "--state",
        default="loop_state.json",
        help="Path to JSON state file for Jarvis Voice (default: loop_state.json).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run eval_cmd locally instead of dispatching jobs to Tether.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse program.md, build the first iteration prompt, and exit without running a job.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between Tether job status polls (default: 5.0).",
    )
    parser.add_argument(
        "--user-id",
        default=os.environ.get("MEMORY_USER_ID", "default"),
        help="Mem0 user_id namespace (default: $MEMORY_USER_ID or 'default').",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    program = load_program(args.program)
    run_loop(
        program,
        tether_url=args.tether,
        tether_token=args.token,
        memory_url=args.memory,
        results_path=args.results,
        state_path=args.state,
        local_mode=args.local,
        dry_run=args.dry_run,
        poll_interval=args.poll_interval,
        user_id=args.user_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
