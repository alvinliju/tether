# Tether Agent Sandbox

Isolated Ubuntu 24.04 container with a persistent Chromium browser, noVNC desktop, and pre-wired OSS MCP servers. Log into your web accounts once over Tailscale, and let agents operate inside the sandbox while keeping your host machine isolated.

## Quick Start (Docker Compose)

```bash
cd sandbox
docker compose up -d --build
```

The persistent volume `agent-home` mounts at `/home/agent`, preserving:
- Chromium cookies, localStorage, and logged-in sessions (`/home/agent/.config/chromium`)
- Agent workspace files (`/home/agent/workspace`)
- CLI auth tokens and config

## Quick Start (NixOS)

Import `nixos-sandbox.nix` in your NixOS host configuration and enable `services.tether-sandbox`:

```nix
{
  imports = [ ./sandbox/nixos-sandbox.nix ];

  services.tether-sandbox = {
    enable = true;
    image = "tether-sandbox:latest";
    # Optional: connect the sandbox to your Tether control plane
    # tetherServer = "http://127.0.0.1:7420";
    # tetherBinary = "/run/current-system/sw/bin/tether";
  };
}
```

The NixOS module mounts `/var/lib/tether-sandbox` to `/home/agent`, sets `shm_size` to `2g`, binds CDP (`9222`) to loopback only, and opens port `6080` exclusively on `tailscale0` (never on public interfaces).

## One-Time Login Over Tailscale

1. Connect to your tailnet.
2. Open the sandbox browser UI in your local browser:
   `http://core-hel1:6080/vnc.html`
3. Click **Connect** to view the persistent Chromium window.
4. Sign in once to the services you want your agents to access:
   - **Gmail**
   - **Slack**
   - **WhatsApp Web** (scan the QR code)
   - **Blinkit**
5. Close the noVNC tab when finished. Chromium keeps running inside the container, and all sessions survive restarts.

## MCP Servers (`mcp-config.json`)

The sandbox ships with `/etc/tether-sandbox/mcp-config.json` (copied to `/home/agent/.config/mcp-config.json` on first boot):

- **playwright**: Connects to the exact logged-in Chromium instance via `--cdp-endpoint http://127.0.0.1:9222`.
- **filesystem**: Scoped to `/home/agent/workspace`.
- **slack**: Uses `SLACK_BOT_TOKEN` and `SLACK_TEAM_ID` from the container environment.
- **tether-memory**: Points to the Tether memory endpoint at `http://127.0.0.1:7422`.

## Human-Approval Rule (Mandatory)

Agents may browse, search, draft replies, add items to a cart, and prepare forms autonomously inside the sandbox. However, **explicit human approval is strictly required before any irreversible, financial, or external-send action**, including:

- **Blinkit checkout** or placing any order
- **UPI or payment confirmations** of any kind
- **Sending external messages** (Gmail send, WhatsApp Web send, Slack posts to external channels or people)
- **Account or security changes** (passwords, 2FA, permissions, deletions)

Always pause at the final confirmation screen or draft state and ask Alvin for explicit approval before clicking send, pay, or confirm.
