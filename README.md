# Tether

Tether is a Nomad-inspired Rust orchestrator for Tailscale device discovery and idle-compute agent allocation. It lets you pool Macs, Linux desktops, and cloud servers (such as Hetzner boxes) over your tailnet and schedule coding-agent or shell jobs onto machines that are actually idle.

## Architecture

Tether splits cleanly into a single control plane and lightweight worker agents packaged into one Rust binary:

- **Control plane (`tether server`)**: Axum HTTP API backed by PostgreSQL. Stores nodes, jobs, and structured job logs; exposes an embedded status UI; streams live logs over SSE; and queries `tailscale status --json` to surface online tailnet peers that are not yet running an agent.
- **Scheduler**: Scores eligible online nodes on each heartbeat using runner availability, OS/arch/tag/memory constraints, AC power state, user idle time, CPU load per core, and active concurrency slots.
- **Worker agent (`tether agent`)**: Probes local hardware (CPU load, free RAM, AC/battery power, user idle seconds, Tailscale IP, and installed runners), sends periodic heartbeats, claims assigned jobs, prepares optional Git checkouts and `nix develop` environments, runs `agy`, `grok`, `codex`, or `shell`, and streams stdout/stderr back to the server.
- **CLI (`tether nodes|jobs|submit|logs|cancel`)**: Nomad-style terminal interface for inspecting cluster capacity, submitting jobs, tailing SSE logs, and canceling work.

## Quick Start

### 1. Start PostgreSQL and the Control Plane

Create a database and launch `tether server`:

```bash
createdb tether
export DATABASE_URL="postgres://$(whoami)@127.0.0.1:5432/tether"
export TETHER_TOKEN="change-me-to-a-strong-token"

cargo run -- server --bind 0.0.0.0:7420
```

### 2. Start Agents on Your Machines

Run `tether agent` on any Mac, Linux workstation, or Hetzner server on your tailnet:

```bash
# Laptop / Mac workstation (only run jobs when plugged in and idle)
tether agent \
  --server http://100.x.y.z:7420 \
  --token "$TETHER_TOKEN" \
  --tag mac --tag workstation \
  --require-ac \
  --max-load-per-core 0.65 \
  --min-idle-secs 120 \
  --max-concurrency 1

# Always-on Linux / Hetzner server
tether agent \
  --server http://100.x.y.z:7420 \
  --token "$TETHER_TOKEN" \
  --tag hetzner --tag linux \
  --max-load-per-core 0.85 \
  --max-concurrency 2
```

### 3. Inspect the Cluster and Submit Jobs

Set `TETHER_SERVER` and `TETHER_TOKEN` in your shell:

```bash
export TETHER_SERVER="http://100.x.y.z:7420"
export TETHER_TOKEN="change-me-to-a-strong-token"

# View registered nodes and online Tailscale peers without an agent
tether nodes

# Submit a job to each supported runner
tether submit --runner agy   --prompt "Audit error handling in src/" --repo git@github.com:org/repo.git --push-branch fix/errors --follow
tether submit --runner grok  --prompt "Summarize recent API changes" --tag linux --follow
tether submit --runner codex --prompt "Add unit tests for scheduler" --repo git@github.com:org/repo.git --nix --follow
tether submit --runner shell --prompt "uname -a && uptime" --os linux --follow

# List jobs, stream logs, or cancel a job
tether jobs
tether logs <job-id> --follow
tether cancel <job-id>
```

## Auto-scaling Agents

By default, `tether agent` runs with `--max-concurrency 0`, which enables zero-tuning dynamic capacity scaling. On every heartbeat, the agent inspects free RAM (`--mem-per-job-mb`, default `512` MB per slot) and available CPU headroom under `--max-load-per-core` (default `0.85`), computing how many concurrent jobs the machine can safely absorb right now without manual per-host slot tuning.

```bash
# Zero-tuning auto-scaling agent (default --max-concurrency 0)
tether agent \
  --server https://<your-host>.<tailnet>.ts.net \
  --token "$TETHER_TOKEN" \
  --tag linux
```

Pass an explicit `--max-concurrency <N>` only when you want a hard static ceiling.

## Encrypted Secrets

Tether supports end-to-end encrypted secrets so API keys and CLI auth files can be stored on the control plane without exposing plaintext to the server or database. Secrets are encrypted client-side with a local master key (`~/.tether/secret.key`) and decrypted only on workers that share the key.

```bash
# Generate a master key at ~/.tether/secret.key (copy securely to trusted workers)
tether secrets init

# Store an encrypted environment variable
tether secrets set OPENAI_API_KEY "sk-..."

# Encrypt and sync a local auth/config file to workers (defaults to matching ~/... path)
tether secrets push-file codex-auth ~/.codex/auth.json
tether secrets push-file custom-cfg ./local.toml --target ~/.config/tool/config.toml

# Inspect metadata (never prints plaintext) or remove a secret
tether secrets list
tether secrets rm OPENAI_API_KEY
```

## T3 Code, Tailscale Serve HTTPS, and Jarvis Voice Mode

Tether can run alongside **T3 Code** and the **Jarvis Voice Gateway** behind a single Tailnet HTTPS endpoint on port `443` via `tailscale serve`:

- `/v1` proxies to the Tether control-plane API (`127.0.0.1:7420`).
- `/jarvis` and `/voice` proxy to the Jarvis Voice Gateway (`voice/`, `127.0.0.1:7421`).
- `/` proxies to T3 Code (`127.0.0.1:3773`).

The voice stack splits cleanly into two parts:

- **`voice/` (CPU gateway on `core-hel1`)**: Lightweight FastAPI service that handles browser/client audio sessions, dispatches coding tasks to Tether, and routes speech inference to GPU workers.
- **`voice-gpu/` (GPU inference workers)**: Runs **Parakeet-TDT** for speech-to-text and **Kokoro-82M** for text-to-speech (default voice `am_adam`, with `af_heart` and other Kokoro voices supported). Configure `VOICE_GPU_URLS` (or `services.tether.voice.fallbackGpuUrls` in NixOS) with an ordered list of Tailscale GPU hosts for automatic multi-GPU failover.

## Connecting to Tailscale

1. **Peer discovery**: When `tailscale` is installed on the control-plane host, `GET /v1/tailscale/peers` and `tether nodes` list online devices in your tailnet that have not yet registered a Tether agent, making it easy to see unused compute.
2. **Private HTTPS with `tailscale serve`**: Bind `tether server` to loopback (`127.0.0.1:7420`) and expose routes only to your tailnet (automated when `services.tether.tailscaleServe.enable = true`):

```bash
tailscale serve --bg --set-path=/v1 http://127.0.0.1:7420
tailscale serve --bg --set-path=/jarvis http://127.0.0.1:7421
tailscale serve --bg --set-path=/voice http://127.0.0.1:7421
tailscale serve --bg --set-path=/ http://127.0.0.1:3773
```

Agents and CLI clients can then point `TETHER_SERVER` at `https://<your-host>.<tailnet>.ts.net`.

## Nix Flake and NixOS Module

Enter the development shell with Rust, Cargo, PostgreSQL 16, Tailscale, and `pkg-config`:

```bash
nix develop
```

Deploy the control plane, Jarvis Voice Gateway, T3 Code, and Tailscale Serve HTTPS declaratively on NixOS by importing `nixosModules.tether`:

```nix
{
  inputs.tether.url = "path:/path/to/tether";

  outputs = { nixpkgs, tether, ... }: {
    nixosConfigurations.core-hel1 = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        tether.nixosModules.tether
        {
          services.tether = {
            enable = true;
            bind = "127.0.0.1:7420";
            tokenFile = "/run/secrets/tether.env";

            voice = {
              enable = true;
              port = 7421;
              defaultVoice = "am_adam";
              fallbackGpuUrls = [
                "http://gpu-box-1:7422"
                "http://gpu-box-2:7422"
              ];
            };

            t3code = {
              enable = true;
              port = 3773;
              user = "eile";
              workDir = "/home/eile";
            };

            tailscaleServe.enable = true;
          };
        }
      ];
    };
  };
}
```
