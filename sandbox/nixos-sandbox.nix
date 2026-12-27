{ config, lib, pkgs, ... }:

let
  cfg = config.services.tether-sandbox;
in
{
  options.services.tether-sandbox = {
    enable = lib.mkEnableOption "Persistent Tether Agent Sandbox container (Chromium + noVNC + MCPs)";

    image = lib.mkOption {
      type = lib.types.str;
      default = "tether-sandbox:latest";
      description = "OCI image name for the Tether sandbox container.";
    };

    dataDir = lib.mkOption {
      type = lib.types.path;
      default = "/var/lib/tether-sandbox";
      description = "Host directory mounted at /home/agent for persistent Chromium profiles and workspace files.";
    };

    novncPort = lib.mkOption {
      type = lib.types.port;
      default = 6080;
      description = "Port for the noVNC browser UI (opened ONLY on tailscaleInterface).";
    };

    cdpPort = lib.mkOption {
      type = lib.types.port;
      default = 9222;
      description = "Loopback-only port for Chromium DevTools Protocol (Playwright MCP).";
    };

    tailscaleInterface = lib.mkOption {
      type = lib.types.str;
      default = "tailscale0";
      description = "Tailscale network interface on which novncPort is allowed.";
    };

    shmSize = lib.mkOption {
      type = lib.types.str;
      default = "2g";
      description = "Shared memory size for Chromium stability.";
    };

    tetherServer = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional Tether server URL passed as TETHER_SERVER to auto-start tether agent inside the sandbox.";
    };

    tetherBinary = lib.mkOption {
      type = lib.types.nullOr lib.types.path;
      default = null;
      description = "Optional host path to the tether binary mounted read-only at /usr/local/bin/tether.";
    };

    environmentFile = lib.mkOption {
      type = lib.types.nullOr lib.types.path;
      default = null;
      description = "Optional environment file containing secrets (TETHER_TOKEN, SLACK_BOT_TOKEN, SLACK_TEAM_ID).";
    };
  };

  config = lib.mkIf cfg.enable {
    # Ensure persistent home directory exists and is owned by UID/GID 1000 (container user 'agent')
    systemd.tmpfiles.rules = [
      "d ${cfg.dataDir} 0750 1000 1000 -"
      "d ${cfg.dataDir}/workspace 0750 1000 1000 -"
    ];

    virtualisation.oci-containers.containers.tether-sandbox = {
      image = cfg.image;
      autoStart = true;
      ports = [
        "${toString cfg.novncPort}:6080"
        "127.0.0.1:${toString cfg.cdpPort}:9222"
      ];
      volumes = [
        "${cfg.dataDir}:/home/agent"
      ] ++ lib.optional (cfg.tetherBinary != null) "${cfg.tetherBinary}:/usr/local/bin/tether:ro";
      extraOptions = [
        "--shm-size=${cfg.shmSize}"
      ];
      environment = {
        DISPLAY = ":99";
        SCREEN_RESOLUTION = "1920x1080x24";
      } // lib.optionalAttrs (cfg.tetherServer != null) {
        TETHER_SERVER = cfg.tetherServer;
      };
      environmentFiles = lib.optional (cfg.environmentFile != null) cfg.environmentFile;
    };

    # Expose noVNC ONLY on tailscale0 (never on public interfaces)
    networking.firewall.interfaces.${cfg.tailscaleInterface}.allowedTCPPorts = [
      cfg.novncPort
    ];
  };
}
