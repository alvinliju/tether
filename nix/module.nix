{ self ? null }:
{ config, lib, pkgs, ... }:

let
  cfg = config.services.tether;
  defaultPackage =
    if self != null && builtins.hasAttr pkgs.system self.packages
    then self.packages.${pkgs.system}.tether
    else pkgs.tether;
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

    # Allow port 7420 ONLY over Tailscale (never exposed to the public internet).
    networking.firewall.interfaces.tailscale0.allowedTCPPorts = [ 7420 ];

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
  };
}
