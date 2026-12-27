"""Lazy-loaded tool registry for Jam with strict read-only fleet inspection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

import httpx

from .identity import JamIdentity
from .store import JamStore, utc_now_iso

DEFAULT_TETHER_URL = "http://127.0.0.1:7420"

# Explicit read-only allowlist for remote Tailnet inspection.
READ_ONLY_CHECKS: dict[str, str] = {
    "summary": "uname -a; uptime; df -h /",
    "processes": "ps aux | head -n 20",
    "disk": "df -h",
    "memory": "free -h || vm_stat",
    "tailscale": "tailscale status",
    "services": "systemctl --failed --no-pager || true",
}

_SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHELL_META_RE = re.compile(r"[;&|`$><\\()\n\r\t\x00'\"*?\[\]{}]")


def _tether_base_url(explicit: str | None = None) -> str:
    return (
        explicit
        or os.getenv("TETHER_SERVER")
        or os.getenv("TETHER_URL")
        or DEFAULT_TETHER_URL
    ).rstrip("/")


def _tether_headers(token: str | None = None) -> dict[str, str]:
    tok = (token if token is not None else os.getenv("TETHER_TOKEN", "")).strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _norm_host(name: str) -> str:
    return name.strip().lower().split(".")[0]


def _find_tailscale_bin() -> str | None:
    found = shutil.which("tailscale")
    if found:
        return found
    nixos_path = "/run/current-system/sw/bin/tailscale"
    if os.path.exists(nixos_path) and os.access(nixos_path, os.X_OK):
        return nixos_path
    return None


async def _run_local_cmd(argv: list[str], timeout: float = 4.0) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", "command timed out"
    return (
        int(proc.returncode or 0),
        stdout_b.decode("utf-8", errors="replace").strip(),
        stderr_b.decode("utf-8", errors="replace").strip(),
    )


def parse_tailscale_status(raw_json: str) -> list[dict[str, Any]]:
    """Parse `tailscale status --json` output into normalized peer records."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []

    peers: list[dict[str, Any]] = []
    nodes_to_visit: list[dict[str, Any]] = []
    self_node = data.get("Self")
    if isinstance(self_node, dict):
        nodes_to_visit.append(self_node)
    peer_map = data.get("Peer")
    if isinstance(peer_map, dict):
        for p in peer_map.values():
            if isinstance(p, dict):
                nodes_to_visit.append(p)

    for item in nodes_to_visit:
        ips = item.get("TailscaleIPs") or []
        ip = str(ips[0]) if ips else ""
        hostname = str(item.get("HostName") or item.get("DNSName") or ip or "unknown").strip().rstrip(".")
        peers.append(
            {
                "hostname": hostname,
                "tailscale_ip": ip,
                "os": str(item.get("OS") or "").strip(),
                "online": bool(item.get("Online", False)),
            }
        )
    return peers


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
            "free_mem_mb": node.get("free_mem_mb"),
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
            "free_mem_mb": None,
        }
        merged.append(entry)
        if ip:
            by_ip[ip] = entry
        if norm:
            by_host[norm] = entry

    return merged


def _short_job_name(prompt: str, runner: str) -> str:
    words = [w for w in re.sub(r"[^a-zA-Z0-9\s-]", "", prompt).split() if w][:5]
    slug = "-".join(w.lower() for w in words) or "task"
    return f"{runner}-{slug}"[:48]


def _default_idempotency_key(tool_name: str, args: dict[str, Any]) -> str:
    canonical = json.dumps({"tool": tool_name, "args": args}, sort_keys=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{tool_name}:{digest}"


# Lazy-loaded full JSON schemas (kept out of the base prompt unless requested).
_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "fleet_status": {
        "name": "fleet_status",
        "summary": "Check online Tailscale devices, Tether nodes, and active jobs.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "fleet_inspect": {
        "name": "fleet_inspect",
        "summary": "Read-only inspection of a Tailnet host (summary, processes, disk, memory, tailscale, services).",
        "parameters": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "check": {"type": "string", "enum": sorted(READ_ONLY_CHECKS.keys()), "default": "summary"},
            },
            "required": ["host"],
        },
    },
    "memory_search": {
        "name": "memory_search",
        "summary": "Search shared Mem0 memories and past Jam conversation turns.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 4}},
            "required": ["query"],
        },
    },
    "memory_remember": {
        "name": "memory_remember",
        "summary": "Save a durable fact or preference to Mem0 and today's daily log.",
        "parameters": {
            "type": "object",
            "properties": {"fact": {"type": "string"}},
            "required": ["fact"],
        },
    },
    "dispatch_job": {
        "name": "dispatch_job",
        "summary": "Dispatch a coding or shell job to Tether (codex, agy, grok, shell) with idempotency.",
        "parameters": {
            "type": "object",
            "properties": {
                "runner": {"type": "string"},
                "prompt": {"type": "string"},
                "repo": {"type": "string"},
                "idempotency_key": {"type": "string"},
            },
            "required": ["runner", "prompt"],
        },
    },
    "cancel_job": {
        "name": "cancel_job",
        "summary": "Cancel an active Tether job (defaults to latest).",
        "parameters": {
            "type": "object",
            "properties": {"job_id": {"type": "string", "default": "latest"}},
            "required": [],
        },
    },
    "schedule_trigger": {
        "name": "schedule_trigger",
        "summary": "Schedule a durable reminder or recurring trigger by delay seconds, ISO time, or 5-field cron.",
        "parameters": {
            "type": "object",
            "properties": {
                "delay_seconds_or_cron": {"type": "string"},
                "prompt": {"type": "string"},
            },
            "required": ["delay_seconds_or_cron", "prompt"],
        },
    },
    "record_eval": {
        "name": "record_eval",
        "summary": "Record a mistake and expected behavior as a golden eval case.",
        "parameters": {
            "type": "object",
            "properties": {
                "mistake": {"type": "string"},
                "expected": {"type": "string"},
                "user_input": {"type": "string"},
            },
            "required": ["mistake", "expected"],
        },
    },
}


class ToolRegistry:
    """Lazy-loaded tool registry for Jam."""

    def __init__(
        self,
        store: JamStore,
        identity: JamIdentity,
        *,
        tether_url: str | None = None,
        tether_token: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        cmd_runner: Callable[[list[str], float], Awaitable[tuple[int, str, str]]] | None = None,
        tailscale_bin_finder: Callable[[], str | None] | None = None,
    ) -> None:
        self.store = store
        self.identity = identity
        self.tether_url = _tether_base_url(tether_url)
        self.tether_token = tether_token
        self._http_client = http_client
        self._cmd_runner = cmd_runner or _run_local_cmd
        self._tailscale_bin_finder = tailscale_bin_finder or _find_tailscale_bin

        self._handlers: dict[str, Callable[..., Awaitable[dict[str, Any]]]] = {
            "fleet_status": self.fleet_status,
            "fleet_inspect": self.fleet_inspect,
            "memory_search": self.memory_search,
            "memory_remember": self.memory_remember,
            "dispatch_job": self.dispatch_job,
            "cancel_job": self.cancel_job,
            "schedule_trigger": self.schedule_trigger,
            "record_eval": self.record_eval,
        }

    def list_tools(self) -> list[str]:
        return list(self._handlers.keys())

    def prompt_summary(self) -> str:
        """Short one-line tool descriptions for the system prompt (schemas stay lazy)."""
        lines = []
        for name, spec in _TOOL_SCHEMAS.items():
            lines.append(f"- {name}: {spec['summary']}")
        return "\n".join(lines)

    def get_schema(self, name: str) -> dict[str, Any] | None:
        """Lazily load full parameter schema for a single tool."""
        spec = _TOOL_SCHEMAS.get(name)
        return dict(spec) if spec is not None else None

    async def execute(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        handler = self._handlers.get(name)
        if handler is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        clean_args = args if isinstance(args, dict) else {}
        try:
            return await handler(**clean_args)
        except TypeError as exc:
            return {"ok": False, "error": f"Invalid arguments for {name}: {exc}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    async def _http_get_json(self, path: str, timeout: float = 2.0) -> Any:
        headers = _tether_headers(self.tether_token)
        url = f"{self.tether_url}{path}"
        try:
            if self._http_client is not None:
                resp = await self._http_client.get(url, headers=headers, timeout=timeout)
            else:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.json()
        except Exception:
            return None

    async def _get_tailscale_peers(self) -> list[dict[str, Any]]:
        ts_bin = self._tailscale_bin_finder()
        if not ts_bin:
            return []
        try:
            rc, out, _ = await self._cmd_runner([ts_bin, "status", "--json"], 3.0)
            if rc != 0 or not out:
                return []
            return parse_tailscale_status(out)
        except Exception:
            return []

    async def fleet_status(self) -> dict[str, Any]:
        nodes_raw, jobs_raw, ts_peers = await asyncio.gather(
            self._http_get_json("/v1/nodes"),
            self._http_get_json("/v1/jobs"),
            self._get_tailscale_peers(),
        )
        tether_nodes = nodes_raw if isinstance(nodes_raw, list) else []
        jobs = jobs_raw if isinstance(jobs_raw, list) else []
        fleet = merge_fleet_nodes(tether_nodes, ts_peers)
        online_count = sum(1 for n in fleet if n.get("online"))
        active_jobs = [
            j for j in jobs if isinstance(j, dict) and str(j.get("status", "")).lower() in {"running", "queued"}
        ]
        return {
            "ok": True,
            "fleet": fleet,
            "online_count": online_count,
            "total_count": len(fleet),
            "active_jobs": active_jobs,
            "recent_jobs": jobs[:10],
        }

    async def fleet_inspect(self, host: str, check: str = "summary") -> dict[str, Any]:
        raw_host = str(host or "").strip()
        raw_check = str(check or "summary").strip()

        # Strict read-only validation: reject shell metacharacters and non-allowlisted checks.
        if not raw_host or _SHELL_META_RE.search(raw_host) or not _SAFE_HOST_RE.match(raw_host):
            return {
                "ok": False,
                "error": "Rejected unsafe host identifier. Only plain hostnames or IPs are allowed.",
            }
        if _SHELL_META_RE.search(raw_check) or raw_check not in READ_ONLY_CHECKS:
            return {
                "ok": False,
                "error": (
                    f"Rejected check '{raw_check}'. Read-only inspection only allows: "
                    + ", ".join(sorted(READ_ONLY_CHECKS.keys()))
                ),
            }

        ro_cmd = READ_ONLY_CHECKS[raw_check]
        status_data = await self.fleet_status()
        fleet = status_data.get("fleet", [])

        norm_target = _norm_host(raw_host)
        matched_node: dict[str, Any] | None = None
        for node in fleet:
            if (
                _norm_host(str(node.get("hostname", ""))) == norm_target
                or str(node.get("tailscale_ip", "")).strip() == raw_host
            ):
                matched_node = node
                break

        ssh_target = (
            str(matched_node.get("tailscale_ip") or matched_node.get("hostname"))
            if matched_node is not None
            else raw_host
        )

        ssh_output: str | None = None
        ssh_ok = False
        ssh_bin = shutil.which("ssh")
        if ssh_bin and ssh_target and (matched_node is None or matched_node.get("online", True)):
            argv = [
                ssh_bin,
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=3",
                ssh_target,
                ro_cmd,
            ]
            try:
                rc, out, err = await self._cmd_runner(argv, 5.0)
                if rc == 0 and out:
                    ssh_ok = True
                    ssh_output = out[:2000]
                elif err:
                    ssh_output = None
            except Exception:
                ssh_output = None

        return {
            "ok": True,
            "host": matched_node["hostname"] if matched_node else raw_host,
            "tailscale_ip": matched_node.get("tailscale_ip") if matched_node else "",
            "check": raw_check,
            "read_only": True,
            "telemetry": matched_node,
            "ssh_ok": ssh_ok,
            "output": ssh_output,
        }

    async def memory_search(self, query: str, limit: int = 4) -> dict[str, Any]:
        cleaned = str(query or "").strip()
        if not cleaned:
            return {"ok": True, "mem0": [], "turns": []}
        mem0_results = await self.identity.mem0_search(cleaned, limit=limit)
        turn_results = self.store.search_turns(cleaned, limit=limit)
        return {
            "ok": True,
            "query": cleaned,
            "mem0": mem0_results,
            "turns": turn_results,
        }

    async def memory_remember(self, fact: str) -> dict[str, Any]:
        cleaned = str(fact or "").strip()
        if not cleaned:
            return {"ok": False, "error": "Fact cannot be empty."}
        log_path = self.identity.append_daily_log(f"Remembered: {cleaned}")
        mem0_res = await self.identity.mem0_add(cleaned, metadata={"type": "fact"})
        return {
            "ok": True,
            "fact": cleaned,
            "mem0_saved": mem0_res is not None,
            "log_file": str(log_path),
        }

    async def dispatch_job(
        self,
        runner: str,
        prompt: str,
        repo: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        chosen_runner = str(runner or "").strip().lower()
        clean_prompt = str(prompt or "").strip()
        if not chosen_runner or not clean_prompt:
            return {"ok": False, "error": "Both runner and prompt are required."}

        args_snapshot: dict[str, Any] = {
            "runner": chosen_runner,
            "prompt": clean_prompt,
            "repo": repo,
        }
        idem_key = (idempotency_key or "").strip() or _default_idempotency_key("dispatch_job", args_snapshot)

        # Idempotency check: never double-dispatch a recorded key.
        existing = self.store.get_tool_call(idem_key)
        if existing is not None and existing.get("status") == "ok":
            cached = existing.get("result")
            if isinstance(cached, dict):
                return {**cached, "deduplicated": True, "idempotency_key": idem_key}

        payload: dict[str, Any] = {
            "name": _short_job_name(clean_prompt, chosen_runner),
            "runner": chosen_runner,
            "prompt": clean_prompt,
        }
        if repo:
            payload["repo"] = str(repo).strip()

        headers = _tether_headers(self.tether_token)
        url = f"{self.tether_url}/v1/jobs"
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(url, headers=headers, json=payload, timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            job = resp.json() if resp.content else {}
        except Exception as exc:
            self.store.record_tool_call(idem_key, "dispatch_job", args_snapshot, {"error": str(exc)}, status="error")
            return {"ok": False, "error": f"Failed to dispatch Tether job: {exc}", "idempotency_key": idem_key}

        result = {
            "ok": True,
            "job_id": str(job.get("id")) if isinstance(job, dict) and job.get("id") else None,
            "job_name": str(job.get("name") or payload["name"]) if isinstance(job, dict) else payload["name"],
            "runner": chosen_runner,
            "idempotency_key": idem_key,
            "deduplicated": False,
        }
        self.store.record_tool_call(idem_key, "dispatch_job", args_snapshot, result, status="ok")
        return result

    async def cancel_job(self, job_id: str = "latest") -> dict[str, Any]:
        target_id = str(job_id or "latest").strip()
        headers = _tether_headers(self.tether_token)

        if not target_id or target_id.lower() in {"latest", "current", "active"}:
            jobs = await self._http_get_json("/v1/jobs")
            if not isinstance(jobs, list):
                return {"ok": False, "error": "Could not fetch active Tether jobs."}
            active = [
                j for j in jobs if isinstance(j, dict) and str(j.get("status", "")).lower() in {"running", "queued"}
            ]
            if not active:
                return {"ok": True, "canceled": False, "message": "No active jobs to cancel."}
            active.sort(key=lambda j: str(j.get("created_at") or ""), reverse=True)
            target_id = str(active[0].get("id") or "")

        if not target_id:
            return {"ok": False, "error": "Missing job id to cancel."}

        url = f"{self.tether_url}/v1/jobs/{target_id}/cancel"
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(url, headers=headers, timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.post(url, headers=headers)
            resp.raise_for_status()
            return {"ok": True, "canceled": True, "job_id": target_id}
        except Exception as exc:
            return {"ok": False, "error": f"Failed to cancel job {target_id}: {exc}", "job_id": target_id}

    async def schedule_trigger(
        self,
        delay_seconds_or_cron: str | int | float,
        prompt: str,
    ) -> dict[str, Any]:
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            return {"ok": False, "error": "Trigger prompt cannot be empty."}

        raw = str(delay_seconds_or_cron).strip()
        now = datetime.now(timezone.utc)
        kind = "once"
        schedule_or_at = raw

        # Numeric delay in seconds
        if re.fullmatch(r"\d+(\.\d+)?", raw):
            target = now + timedelta(seconds=float(raw))
            kind = "once"
            schedule_or_at = utc_now_iso(target)
        elif re.fullmatch(r"every\s+\d+\s*[smh]?", raw.lower()):
            m = re.fullmatch(r"every\s+(\d+)\s*([smh]?)", raw.lower())
            assert m is not None
            val = int(m.group(1))
            unit = m.group(2) or "s"
            mult = 1 if unit == "s" else (60 if unit == "m" else 3600)
            kind = "interval"
            schedule_or_at = str(val * mult)
        elif len(raw.split()) == 5:
            kind = "cron"
            schedule_or_at = raw
        else:
            kind = "once"
            schedule_or_at = raw

        trig = self.store.add_trigger(kind=kind, schedule_or_at=schedule_or_at, prompt=clean_prompt)
        return {"ok": True, "trigger": trig}

    async def record_eval(
        self,
        mistake: str,
        expected: str,
        user_input: str = "",
    ) -> dict[str, Any]:
        clean_mistake = str(mistake or "").strip()
        clean_expected = str(expected or "").strip()
        if not clean_mistake or not clean_expected:
            return {"ok": False, "error": "Both mistake and expected behavior are required."}
        ev = self.store.add_eval(
            user_input=str(user_input or "").strip(),
            bad_output=clean_mistake,
            expected_behavior=clean_expected,
        )
        return {"ok": True, "eval": ev}
