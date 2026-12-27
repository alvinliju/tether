# Tether GPU Voice Worker

1-command CUDA voice worker running [Speaches](https://github.com/speaches-ai/speaches) with:
- **STT:** `nvidia/parakeet-tdt-0.6b-v3`
- **TTS:** `speaches-ai/Kokoro-82M-v1.0-ONNX`

Run it on `alvin-nix` as your primary GPU node, or on a friend's Linux / Windows+WSL2 GPU machine as an automatic Tailscale failover node.

## Option A: NixOS GPU Workstation (`alvin-nix`)

### 1. Import the NixOS module

Add `voice-gpu/nixos-gpu-worker.nix` to your `alvin-nix` configuration:

```nix
{ inputs, pkgs, ... }:
{
  imports = [ /path/to/tether/voice-gpu/nixos-gpu-worker.nix ];

  services.tether-voice-gpu = {
    enable = true;
    tetherPackage = inputs.tether.packages.${pkgs.system}.tether;
    serverUrl = "http://core-hel1:7420";
    tokenFile = "/run/secrets/tether.env"; # optional: TETHER_TOKEN=<secret>
  };
}
```

### 2. Rebuild NixOS

```bash
sudo nixos-rebuild switch
```

This starts `speaches-cuda` with `--gpus=all`, opens port `8000` only on `tailscale0`, pre-downloads both models into the `speaches-hf-cache` volume, and starts `tether-agent` tagged `voice-gpu` and `gpu`.

### 3. Verify

```bash
curl -s http://127.0.0.1:8000/health
tether nodes
```

## Option B: Linux or Windows + WSL2 GPU Machine (Friend Failover Node)

Prerequisites: NVIDIA GPU with Docker + NVIDIA Container Toolkit (on Windows, Docker Desktop with WSL2 GPU support enabled) and Tailscale.

### 1. Join the Tailnet with a tagged auth key

Have the tailnet admin generate a single-use, tagged auth key with `tag:voice-gpu`, then run:

```bash
sudo tailscale up --auth-key=tskey-auth-XXXXX
```

### 2. Start the GPU worker (1 command)

```bash
cd voice-gpu
TETHER_TOKEN="your-shared-token" ./start-gpu-worker.sh
```

The script checks Docker and Tailscale, launches `speaches-cuda`, waits for `/health`, pre-downloads `nvidia/parakeet-tdt-0.6b-v3` and `speaches-ai/Kokoro-82M-v1.0-ONNX` so the first voice turn has zero cold-start delay, and starts `tether agent --server http://core-hel1:7420 --tag voice-gpu --tag gpu` if `tether` is in `PATH`.

Pass `--no-agent` if you only want to run the Speaches container.

### 3. Verify failover

From `core-hel1` (or your laptop on the tailnet):

```bash
curl -s http://<gpu-node-tailscale-ip>:8000/health
tether nodes
```

## Sharing Safely with Tailscale ACLs

To let a friend contribute GPU failover without seeing any other device or service on your tailnet, isolate their node with `tag:voice-gpu` in your Tailscale ACL policy:

```jsonc
{
  "tagOwners": {
    "tag:voice-gpu": ["autogroup:admin"],
    "tag:core": ["autogroup:admin"]
  },
  "acls": [
    // Voice GPU nodes can ONLY register with Tether on core-hel1:7420.
    {
      "action": "accept",
      "src": ["tag:voice-gpu"],
      "dst": ["tag:core:7420"]
    },
    // Core server (tether-voice) can ONLY reach Speaches on port 8000.
    {
      "action": "accept",
      "src": ["tag:core"],
      "dst": ["tag:voice-gpu:8000"]
    }
  ]
}
```

With this policy:
- The friend's machine cannot SSH into, ping, or browse any other device on your tailnet.
- It can only reach `core-hel1:7420` (for Tether heartbeats) and accept STT/TTS requests from `core-hel1` on port `8000`.
- Revoking access is a single click in the Tailscale admin console (remove the node).
