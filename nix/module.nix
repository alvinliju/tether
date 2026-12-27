{ self ? null }:
{ config, lib, pkgs, ... }:

let
  cfg = config.services.tether;
  defaultPackage =
    if self != null && builtins.hasAttr pkgs.stdenv.hostPlatform.system self.packages
    then self.packages.${pkgs.stdenv.hostPlatform.system}.tether
    else pkgs.tether;
  codingPath = [
    cfg.package
    "${cfg.t3code.workDir}/.local"
    "${cfg.t3code.workDir}/.nix-profile"
    "${cfg.t3code.workDir}/.grok"
    pkgs.bashInteractive pkgs.git pkgs.nodejs_22 pkgs.openssh pkgs.ripgrep
    pkgs.tailscale pkgs.which pkgs.curl pkgs.gnutar pkgs.gzip pkgs.nix
  ];
  codingEnv = {
    HOME = cfg.t3code.workDir;
    SHELL = "${pkgs.bashInteractive}/bin/bash";
    TETHER_SERVER = "http://127.0.0.1:7420";
  };
  codingService = {
    User = cfg.t3code.user;
    EnvironmentFile = lib.mkIf (cfg.tokenFile != null) cfg.tokenFile;
    Restart = "on-failure";
    RestartSec = 10;
    UMask = "0077";
  };
  memoryPython = pkgs.python3.withPackages (ps: [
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

      projectDir = lib.mkOption {
        type = lib.types.nullOr lib.types.str;
        default = null;
        description = "Optional existing project to open on the first launch.";
      };

      package = lib.mkOption {
        type = lib.types.package;
        default = pkgs.callPackage ./t3code.nix { };
        description = "T3 Code CLI and dashboard.";
      };

      command = lib.mkOption {
        type = lib.types.str;
        default = "t3 --no-browser --host 127.0.0.1 --port ${toString cfg.t3code.port}";
        description = "Command used to launch T3 Code.";
      };

      worker = {
        enable = lib.mkEnableOption "a local Tether worker under the T3 account";
        maxConcurrency = lib.mkOption {
          type = lib.types.ints.unsigned;
          default = 1;
          description = "Maximum concurrent jobs on the control plane host (0 for automatic).";
        };
      };
    };

    tailscaleServe = {
      enable = lib.mkEnableOption "Tailscale Serve HTTPS reverse proxy for Tether and T3 Code";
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

    networking.firewall.interfaces.tailscale0.allowedTCPPorts =
      lib.optional (!lib.hasPrefix "127.0.0.1:" cfg.bind) 7420;

    environment.systemPackages = [ cfg.package ] ++ lib.optional cfg.t3code.enable cfg.t3code.package;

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
        ExecStart = "${memoryPython}/bin/uvicorn server:app --host 127.0.0.1 --port ${toString cfg.memory.port}";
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

    systemd.services.tether-t3code = lib.mkIf cfg.t3code.enable {
      description = "T3 Code Server";
      after = [ "network-online.target" "tether-server.service" ];
      wants = [ "network-online.target" ];
      wantedBy = [ "multi-user.target" ];
      path = [ cfg.t3code.package ] ++ codingPath;
      # The serve subcommand disables project bootstrap even when the flag is set.
      environment = codingEnv // {
        T3CODE_AUTO_BOOTSTRAP_PROJECT_FROM_CWD = lib.boolToString (cfg.t3code.projectDir != null);
      };
      script = "exec ${cfg.t3code.command}";
      startLimitIntervalSec = 300;
      startLimitBurst = 5;
      serviceConfig = codingService // {
        WorkingDirectory = if cfg.t3code.projectDir != null then cfg.t3code.projectDir else cfg.t3code.workDir;
      };
    };

    systemd.services.tether-agent = lib.mkIf (cfg.t3code.enable && cfg.t3code.worker.enable) {
      description = "Tether coding worker";
      after = [ "network-online.target" "tether-server.service" "tailscaled.service" ];
      wants = [ "network-online.target" "tether-server.service" ];
      wantedBy = [ "multi-user.target" ];
      path = codingPath;
      environment = codingEnv;
      serviceConfig = codingService // {
        WorkingDirectory = cfg.t3code.workDir;
        ExecStart = "${cfg.package}/bin/tether agent --tag linux --tag t3 --max-concurrency ${toString cfg.t3code.worker.maxConcurrency}";
        KillSignal = "SIGINT";
        KillMode = "mixed";
      };
    };

    systemd.services.tether-tailscale-serve = lib.mkIf cfg.tailscaleServe.enable {
      description = "Configure Tailscale Serve HTTPS routes for Tether stack";
      after =
        [ "network-online.target" "tailscaled.service" "tether-server.service" ]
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
          "tailscale serve --bg --https=8444 http://127.0.0.1:7420"
        ]
        ++ lib.optional cfg.t3code.enable
          "tailscale serve --bg --https=8445 http://127.0.0.1:${toString cfg.t3code.port}"
      );
    };
  };
}
