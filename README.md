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

## Connecting to Tailscale

1. **Peer discovery**: When `tailscale` is installed on the control-plane host, `GET /v1/tailscale/peers` and `tether nodes` list online devices in your tailnet that have not yet registered a Tether agent, making it easy to see unused compute.
2. **Private HTTPS with `tailscale serve`**: Bind `tether server` to loopback (`127.0.0.1:7420`) and expose it only to your tailnet:

```bash
tailscale serve --bg http://127.0.0.1:7420
```

Agents and CLI clients can then point `TETHER_SERVER` at `https://<your-host>.<tailnet>.ts.net`.

## Nix Flake and NixOS Module

Enter the development shell with Rust, Cargo, PostgreSQL 16, Tailscale, and `pkg-config`:

```bash
nix develop
```

Deploy the control plane declaratively on NixOS by importing `nixosModules.tether`:

```nix
{
  inputs.tether.url = "path:/path/to/tether";

  outputs = { nixpkgs, tether, ... }: {
    nixosConfigurations.control = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        tether.nixosModules.tether
        {
          services.tether = {
            enable = true;
            bind = "127.0.0.1:7420";
            tokenFile = "/run/secrets/tether.env";
          };
        }
      ];
    };
  };
}
```
