# Declarative NixOS configuration snippet for a Tether GPU voice worker (e.g. alvin-nix).
#
# Import this file in your NixOS host configuration:
#   imports = [ ./path/to/tether/voice-gpu/nixos-gpu-worker.nix ];
#
# Optional overrides in your host configuration:
#   services.tether-voice-gpu = {
#     enable = true;
#     tetherPackage = inputs.tether.packages.${pkgs.system}.tether;
#     serverUrl = "http://core-hel1:7420";
#     tokenFile = "/run/secrets/tether.env"; # contains TETHER_TOKEN=...
#   };
{ config, lib, pkgs, ... }:

let
  cfg = config.services.tether-voice-gpu;
in
{
  options.services.tether-voice-gpu = {
    enable = lib.mkEnableOption "Speaches CUDA voice worker + Tether GPU agent";

    port = lib.mkOption {
      type = lib.types.port;
      default = 8000;
      description = "Port to expose Speaches on over tailscale0.";
    };

    image = lib.mkOption {
      type = lib.types.str;
      default = "ghcr.io/speaches-ai/speaches:latest-cuda";
      description = "Speaches CUDA container image.";
    };

    tetherPackage = lib.mkOption {
      type = lib.types.nullOr lib.types.package;
      default = null;
      description = "Tether package providing bin/tether. Set this to enable the tether-agent service.";
    };

    serverUrl = lib.mkOption {
      type = lib.types.str;
      default = "http://core-hel1:7420";
      description = "Tether control-plane URL reachable over Tailscale.";
    };

    tokenFile = lib.mkOption {
      type = lib.types.nullOr lib.types.path;
      default = null;
      description = "Optional systemd EnvironmentFile containing TETHER_TOKEN=<secret>.";
    };
  };

  config = lib.mkIf cfg.enable {
    hardware.nvidia-container-toolkit.enable = lib.mkDefault true;

    virtualisation.docker.enable = lib.mkDefault true;
    virtualisation.oci-containers = {
      backend = lib.mkDefault "docker";
      containers.speaches-cuda = {
        image = cfg.image;
        autoStart = true;
        ports = [ "${toString cfg.port}:8000" ];
        volumes = [ "speaches-hf-cache:/home/ubuntu/.cache/huggingface" ];
        environment = {
          WHISPER__INFERENCE_DEVICE = "cuda";
          WHISPER__TTL = "-1";
          ENABLE_UI = "false";
          PRELOAD_MODELS = ''["nvidia/parakeet-tdt-0.6b-v3","speaches-ai/Kokoro-82M-v1.0-ONNX"]'';
        };
        extraOptions = [ "--gpus=all" ];
      };
    };

    # Expose Speaches ONLY on the Tailscale interface, never on the public internet.
    networking.firewall.interfaces.tailscale0.allowedTCPPorts = [ cfg.port ];

    # Warm the Hugging Face cache on boot so the first voice turn has zero download delay.
    systemd.services.speaches-preload = {
      description = "Pre-download Parakeet STT and Kokoro TTS models into Speaches";
      after = [ "docker-speaches-cuda.service" "network-online.target" ];
      wants = [ "docker-speaches-cuda.service" "network-online.target" ];
      wantedBy = [ "multi-user.target" ];
      path = [ pkgs.curl ];
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
      };
      script = ''
        for _ in $(seq 1 60); do
          if curl -fsS http://127.0.0.1:${toString cfg.port}/health >/dev/null 2>&1; then
            break
          fi
          sleep 2
        done
        curl -fsS -X POST "http://127.0.0.1:${toString cfg.port}/v1/models/nvidia/parakeet-tdt-0.6b-v3" >/dev/null
        curl -fsS -X POST "http://127.0.0.1:${toString cfg.port}/v1/models/speaches-ai/Kokoro-82M-v1.0-ONNX" >/dev/null
      '';
    };

    systemd.services.tether-agent = lib.mkIf (cfg.tetherPackage != null) {
      description = "Tether Voice GPU Worker Agent";
      after = [ "network-online.target" "tailscaled.service" "docker-speaches-cuda.service" ];
      wants = [ "network-online.target" ];
      wantedBy = [ "multi-user.target" ];
      path = [ pkgs.tailscale ];
      environment = {
        RUST_LOG = "tether=info";
      };
      serviceConfig = {
        DynamicUser = true;
        ExecStart = "${cfg.tetherPackage}/bin/tether agent --server ${cfg.serverUrl} --tag voice-gpu --tag gpu";
        Restart = "on-failure";
        RestartSec = 5;
        EnvironmentFile = lib.mkIf (cfg.tokenFile != null) cfg.tokenFile;
      };
    };
  };
}
