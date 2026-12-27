{ self ? null }:
{ config, lib, pkgs, ... }:

let
  cfg = config.services.tether;
  defaultPackage =
    if self != null && builtins.hasAttr pkgs.system self.packages
    then self.packages.${pkgs.system}.tether
    else pkgs.tether;
  voicePython = pkgs.python3.withPackages (ps: [
    ps.fastapi
    ps.uvicorn
    ps.httpx
    ps.python-multipart
    ps.websockets
  ]);
in
{
  options.services.tether = {
    enable = lib.mkEnableOption "Tether control-plane server";

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPackage;
      description = "The tether package to run.";
    };

    bind = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1:7420";
      description = "Address and port for tether-server to listen on (ready for tailscale serve).";
    };

    databaseUrl = lib.mkOption {
      type = lib.types.str;
      default = "postgres://tether@127.0.0.1:5432/tether";
      description = "PostgreSQL connection URL for Tether state.";
    };

    enablePostgres = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Automatically provision a local PostgreSQL instance with a tether database and user.";
    };

    tokenFile = lib.mkOption {
      type = lib.types.nullOr lib.types.path;
      default = null;
      description = "Optional systemd EnvironmentFile containing TETHER_TOKEN=<secret>.";
    };

    memory = {
      enable = lib.mkEnableOption "Tether Shared Memory Service (Mem0 / SQLite hybrid)";

      port = lib.mkOption {
        type = lib.types.int;
        default = 7422;
        description = "Loopback TCP port for the Tether Shared Memory Service.";
      };

      srcDir = lib.mkOption {
        type = lib.types.path;
        default = if self != null then "${self}/memory" else "/opt/tether-src/memory";
        description = "Directory containing the Tether Shared Memory Python source.";
      };

      dbPath = lib.mkOption {
        type = lib.types.str;
        default = "/var/lib/tether/memory.db";
        description = "Path to the persistent SQLite database for tether-memory.";
      };
    };

    voice = {
      enable = lib.mkEnableOption "Tether Jarvis Voice Gateway";

      port = lib.mkOption {
        type = lib.types.int;
        default = 7421;
        description = "Loopback TCP port for the Tether Jarvis Voice Gateway.";
      };

      defaultVoice = lib.mkOption {
        type = lib.types.str;
        default = "bf_emma";
        description = "Default Kokoro-82M TTS voice (e.g. bf_emma, am_adam, af_heart).";
      };

      fallbackGpuUrls = lib.mkOption {
        type = lib.types.listOf lib.types.str;
        default = [ ];
        description = "Ordered list of GPU voice worker base URLs for STT/TTS failover.";
      };

      srcDir = lib.mkOption {
        type = lib.types.path;
        default = if self != null then "${self}/voice" else "/opt/tether-src/voice";
        description = "Directory containing the Tether Jarvis Voice Gateway Python source.";
      };
    };

    t3code = {
      enable = lib.mkEnableOption "T3 Code server";

      port = lib.mkOption {
        type = lib.types.int;
        default = 3773;
        description = "Loopback TCP port for T3 Code.";
      };

      user = lib.mkOption {
        type = lib.types.str;
        default = "eile";
        description = "System user to run T3 Code as.";
      };

      workDir = lib.mkOption {
        type = lib.types.str;
        default = "/home/eile";
        description = "Working directory (and HOME) for the T3 Code service.";
      };

      command = lib.mkOption {
        type = lib.types.str;
        default = "npx --yes t3@latest serve --host 127.0.0.1 --port ${toString cfg.t3code.port}";
        defaultText = lib.literalExpression ''"npx --yes t3@latest serve --host 127.0.0.1 --port ''${toString config.services.tether.t3code.port}"'';
        description = "Command used to launch T3 Code (override to run a local fork or custom binary).";
      };
    };

    tailscaleServe = {
      enable = lib.mkEnableOption "Tailscale Serve HTTPS reverse proxy for Tether, Jarvis Voice, and T3 Code";
    };
  };

  config = lib.mkIf cfg.enable {
    users.users.tether = {
      isSystemUser = true;
      group = "tether";
      description = "Tether orchestrator service user";
    };

    users.groups.tether = { };

    services.postgresql = lib.mkIf cfg.enablePostgres {
      enable = true;
      ensureDatabases = [ "tether" ];
      ensureUsers = [
        {
          name = "tether";
          ensureDBOwnership = true;
        }
      ];
      authentication = lib.mkBefore ''
        host tether tether 127.0.0.1/32 trust
        host tether tether ::1/128 trust
      '';
    };

    # Allow service ports ONLY over Tailscale (never exposed to the public internet).
    networking.firewall.interfaces.tailscale0.allowedTCPPorts =
      [ 7420 ]
      ++ lib.optional cfg.voice.enable cfg.voice.port
      ++ lib.optional cfg.t3code.enable cfg.t3code.port;

    systemd.services.tether-server = {
      description = "Tether Control-Plane Server";
      after =
        [ "network-online.target" "tailscaled.service" ]
        ++ lib.optionals cfg.enablePostgres [ "postgresql.service" "postgresql-setup.service" ];
      wants = [ "network-online.target" ];
      wantedBy = [ "multi-user.target" ];

      path = [ pkgs.tailscale ];

      environment = {
        TETHER_BIND = cfg.bind;
        DATABASE_URL = cfg.databaseUrl;
        RUST_LOG = "tether=info";
      };

      serviceConfig = {
        User = "tether";
        Group = "tether";
        ExecStart = "${cfg.package}/bin/tether server --bind ${cfg.bind}";
        Restart = "on-failure";
        RestartSec = 5;
        EnvironmentFile = lib.mkIf (cfg.tokenFile != null) cfg.tokenFile;

        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ProtectHome = true;
      };
    };

    systemd.services.tether-memory = lib.mkIf cfg.memory.enable {
      description = "Tether Shared Memory Service";
      after = [ "network-online.target" ];
      wants = [ "network-online.target" ];
      wantedBy = [ "multi-user.target" ];

      environment = {
        MEMORY_DB_PATH = cfg.memory.dbPath;
      };

      serviceConfig = {
        User = "tether";
        Group = "tether";
        StateDirectory = "tether";
        WorkingDirectory = cfg.memory.srcDir;
        ExecStart = "${voicePython}/bin/uvicorn server:app --host 127.0.0.1 --port ${toString cfg.memory.port}";
        Restart = "on-failure";
        RestartSec = 5;
        EnvironmentFile = lib.mkIf (cfg.tokenFile != null) cfg.tokenFile;

        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ProtectHome = true;
        ReadWritePaths = [ "/var/lib/tether" ];
      };
    };

    systemd.services.tether-voice = lib.mkIf cfg.voice.enable {
      description = "Tether Jarvis Voice Gateway";
      after =
        [ "network-online.target" "tether-server.service" ]
        ++ lib.optional cfg.memory.enable "tether-memory.service";
      wants =
        [ "network-online.target" ]
        ++ lib.optional cfg.memory.enable "tether-memory.service";
      wantedBy = [ "multi-user.target" ];

      path = [
        "/var/lib/tether/.local"
        "/var/lib/tether/.npm-global"
        pkgs.tailscale
        pkgs.ripgrep
        pkgs.nodejs_22
        pkgs.openssh
        pkgs.git
        pkgs.ffmpeg
      ];

      environment = {
        HOME = "/var/lib/tether";
        TETHER_SERVER = "http://127.0.0.1:7420";
        DEFAULT_VOICE = cfg.voice.defaultVoice;
        VOICE_GPU_URLS = lib.concatStringsSep "," cfg.voice.fallbackGpuUrls;
        LOCAL_STT_ENABLED = "auto";
        JAM_DB_PATH = "/var/lib/tether/jam.db";
        JAM_MEMORY_DIR = "/var/lib/tether/jam-memory";
        MEMORY_URL = "http://127.0.0.1:${toString cfg.memory.port}";
        LD_LIBRARY_PATH = "${pkgs.stdenv.cc.cc.lib}/lib";
        PYTHONPATH = "${cfg.voice.srcDir}/..:/var/lib/tether/pydeps";
      };

      script = ''
        if [ -x /var/lib/tether/venv312/bin/uvicorn ]; then
          exec /var/lib/tether/venv312/bin/uvicorn server:app --host 127.0.0.1 --port ${toString cfg.voice.port}
        fi
        exec ${voicePython}/bin/uvicorn server:app --host 127.0.0.1 --port ${toString cfg.voice.port}
      '';

      serviceConfig = {
        User = "tether";
        Group = "tether";
        StateDirectory = "tether";
        WorkingDirectory = cfg.voice.srcDir;
        Restart = "on-failure";
        RestartSec = 5;
        EnvironmentFile = lib.mkIf (cfg.tokenFile != null) cfg.tokenFile;

        NoNewPrivileges = true;
        ProtectSystem = "strict";
        ReadWritePaths = [ "/var/lib/tether" ];
      };
    };

    systemd.services.tether-t3code = lib.mkIf cfg.t3code.enable {
      description = "T3 Code Server";
      after = [ "network-online.target" "tailscaled.service" ];
      wants = [ "network-online.target" ];
      wantedBy = [ "multi-user.target" ];

      path = [
        pkgs.nodejs_22
        pkgs.git
        pkgs.tailscale
        pkgs.bash
        pkgs.coreutils
      ];

      environment = {
        HOME = cfg.t3code.workDir;
        T3_CMD = cfg.t3code.command;
      };

      script = "exec ${cfg.t3code.command}";

      serviceConfig = {
        User = cfg.t3code.user;
        WorkingDirectory = cfg.t3code.workDir;
        Restart = "on-failure";
        RestartSec = 5;
      };
    };

    systemd.services.tether-tailscale-serve = lib.mkIf cfg.tailscaleServe.enable {
      description = "Configure Tailscale Serve HTTPS routes for Tether stack";
      after =
        [ "network-online.target" "tailscaled.service" "tether-server.service" ]
        ++ lib.optional cfg.voice.enable "tether-voice.service"
        ++ lib.optional cfg.t3code.enable "tether-t3code.service";
      wants = [ "network-online.target" "tailscaled.service" ];
      wantedBy = [ "multi-user.target" ];

      path = [ pkgs.tailscale ];

      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
      };

      script = lib.concatStringsSep "\n" (
        [
          "tailscale serve reset || true"
          "tailscale serve --bg --https=8444 http://127.0.0.1:7420"
        ]
        ++ lib.optional cfg.voice.enable
          "tailscale serve --bg --https=8443 http://127.0.0.1:${toString cfg.voice.port}"
        ++ lib.optional cfg.t3code.enable
          "tailscale serve --bg --https=8445 http://127.0.0.1:${toString cfg.t3code.port}"
      );
    };
  };
}
