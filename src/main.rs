mod agent;
mod cli;
mod crypto;
mod db;
mod probe;
mod runner;
mod scheduler;
mod server;
mod types;

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use uuid::Uuid;

use crate::types::{JobConstraints, RunnerKind, SubmitJobRequest};

#[derive(Parser, Debug)]
#[command(
    name = "tether",
    version,
    about = "Nomad-inspired Rust orchestrator for Tailscale device discovery and idle-compute agent allocation"
)]
struct Cli {
    /// Tether server base URL
    #[arg(
        long,
        env = "TETHER_SERVER",
        default_value = "http://127.0.0.1:7420",
        global = true
    )]
    server: String,

    /// Shared bearer token for API authentication
    #[arg(long, env = "TETHER_TOKEN", global = true)]
    token: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run the Tether control-plane server
    Server {
        /// Address and port to bind the HTTP server
        #[arg(long, env = "TETHER_BIND", default_value = "0.0.0.0:7420")]
        bind: String,

        /// PostgreSQL connection URL
        #[arg(
            long,
            env = "DATABASE_URL",
            default_value = "postgres://tether@127.0.0.1:5432/tether"
        )]
        database_url: String,
    },

    /// Run a Tether worker agent on this machine
    Agent {
        /// Explicit node identifier (defaults to hostname)
        #[arg(long)]
        node_id: Option<String>,

        /// Node tags for scheduling constraints (repeatable)
        #[arg(long = "tag")]
        tags: Vec<String>,

        /// Maximum concurrent jobs (0 = auto-scale dynamically to free CPU and RAM)
        #[arg(long, default_value_t = 0)]
        max_concurrency: i32,

        /// Estimated free RAM (MB) reserved per concurrent job in auto-scale mode
        #[arg(long, default_value_t = 512)]
        mem_per_job_mb: i64,

        /// Target max 1-minute CPU load per core before backing off
        #[arg(long, default_value_t = 0.85)]
        max_load_per_core: f64,

        /// Only accept idle jobs when connected to AC power
        #[arg(long, default_value_t = false)]
        require_ac: bool,

        /// Minimum user idle seconds before accepting jobs
        #[arg(long, default_value_t = 0)]
        min_idle_secs: i64,

        /// Working directory for job checkouts and scratch files
        #[arg(long)]
        work_dir: Option<PathBuf>,

        /// Heartbeat and poll interval in seconds
        #[arg(long, default_value_t = 5)]
        poll_secs: u64,

        /// Disable automatic GPU/MLX voice worker startup on this node
        #[arg(long, default_value_t = false)]
        no_voice_worker: bool,

        /// Port for the auto-started local GPU/MLX voice worker
        #[arg(long, default_value_t = 8000)]
        voice_port: u16,
    },

    /// List registered nodes and online Tailscale peers
    Nodes,

    /// List recent jobs
    Jobs,

    /// Submit a job to the cluster
    Submit {
        /// Runner to execute the job (agy, grok, codex, shell)
        #[arg(long)]
        runner: String,

        /// Prompt or shell command to execute
        #[arg(long)]
        prompt: String,

        /// Optional human-readable job name
        #[arg(long)]
        name: Option<String>,

        /// Optional Git repository URL to clone before running
        #[arg(long)]
        repo: Option<String>,

        /// Optional base Git branch to check out
        #[arg(long)]
        branch: Option<String>,

        /// Optional Git branch to commit and push results to
        #[arg(long)]
        push_branch: Option<String>,

        /// Run the job inside `nix develop` if flake.nix is present
        #[arg(long, default_value_t = false)]
        nix: bool,

        /// Required node tags (repeatable)
        #[arg(long = "tag")]
        tags: Vec<String>,

        /// Constrain job to a specific OS (e.g. macos, linux)
        #[arg(long)]
        os: Option<String>,

        /// Constrain job to a specific CPU architecture (e.g. aarch64, x86_64)
        #[arg(long)]
        arch: Option<String>,

        /// Minimum free memory in MB required on target node
        #[arg(long)]
        min_mem_mb: Option<i64>,

        /// Prefer scheduling on a specific node ID
        #[arg(long)]
        prefer_node: Option<String>,

        /// Allow scheduling on non-idle nodes if no idle node is available
        #[arg(long, default_value_t = false)]
        allow_busy_fallback: bool,

        /// Job scheduling priority (higher runs first)
        #[arg(long, default_value_t = 50)]
        priority: i32,

        /// Stream live job logs immediately after submission
        #[arg(short, long, default_value_t = false)]
        follow: bool,
    },

    /// Fetch or stream logs for a job
    Logs {
        /// Job UUID
        job_id: Uuid,

        /// Follow live log output over SSE
        #[arg(short, long, default_value_t = false)]
        follow: bool,
    },

    /// Cancel a queued or running job
    Cancel {
        /// Job UUID
        job_id: Uuid,
    },

    /// Manage end-to-end encrypted secrets
    Secrets {
        #[command(subcommand)]
        action: SecretsAction,
    },
}

#[derive(Subcommand, Debug)]
enum SecretsAction {
    /// Generate a new local master key and save it to ~/.tether/secret.key
    Init,

    /// Encrypt and store an environment variable secret
    Set {
        /// Environment variable name (e.g. OPENAI_API_KEY)
        name: String,

        /// Secret value
        value: String,
    },

    /// Encrypt and store a local auth/config file (e.g. ~/.codex/auth.json)
    PushFile {
        /// Secret name
        name: String,

        /// Local file path to encrypt and upload
        local_path: PathBuf,

        /// Target path on worker machines (defaults to ~/... if inside $HOME)
        #[arg(long)]
        target: Option<String>,
    },

    /// List stored encrypted secrets (metadata only, never decrypts values)
    List,

    /// Delete a stored secret
    Rm {
        /// Secret name
        name: String,
    },
}

fn resolve_work_dir(input: Option<PathBuf>) -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    match input {
        None => match home {
            Some(h) => h.join(".tether").join("work"),
            None => PathBuf::from(".tether/work"),
        },
        Some(path) => {
            if let Some(s) = path.to_str() {
                if let Some(stripped) = s.strip_prefix("~/") {
                    if let Some(h) = home {
                        return h.join(stripped);
                    }
                } else if s == "~" {
                    if let Some(h) = home {
                        return h;
                    }
                }
            }
            path
        }
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("tether=info")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();

    let result: Result<(), Box<dyn std::error::Error + Send + Sync>> = match cli.command {
        Commands::Server { bind, database_url } => {
            let cfg = server::ServerConfig {
                bind,
                database_url,
                token: cli.token,
            };
            server::run(cfg).await
        }
        Commands::Agent {
            node_id,
            tags,
            max_concurrency,
            mem_per_job_mb,
            max_load_per_core,
            require_ac,
            min_idle_secs,
            work_dir,
            poll_secs,
            no_voice_worker,
            voice_port,
        } => {
            let cfg = agent::AgentConfig {
                server_url: cli.server,
                token: cli.token,
                node_id,
                tags,
                max_concurrency,
                mem_per_job_mb,
                max_load_per_core,
                require_ac,
                min_idle_secs,
                work_dir: resolve_work_dir(work_dir),
                poll_interval_secs: poll_secs,
                auto_voice: !no_voice_worker,
                voice_port,
            };
            agent::run(cfg).await
        }
        Commands::Nodes => {
            let client = cli::Client::new(cli.server, cli.token);
            client.cmd_nodes().await
        }
        Commands::Jobs => {
            let client = cli::Client::new(cli.server, cli.token);
            client.cmd_jobs().await
        }
        Commands::Submit {
            runner,
            prompt,
            name,
            repo,
            branch,
            push_branch,
            nix,
            tags,
            os,
            arch,
            min_mem_mb,
            prefer_node,
            allow_busy_fallback,
            priority,
            follow,
        } => {
            let parsed_runner = match RunnerKind::parse(&runner) {
                Some(r) => r,
                None => {
                    eprintln!(
                        "error: invalid runner '{runner}' (expected one of: agy, grok, codex, shell)"
                    );
                    std::process::exit(2);
                }
            };

            let req = SubmitJobRequest {
                name,
                runner: parsed_runner.as_str().to_string(),
                prompt,
                repo_url: repo,
                base_branch: branch,
                push_branch,
                use_nix_shell: nix,
                constraints: JobConstraints {
                    os,
                    arch,
                    required_tags: tags,
                    min_mem_free_mb: min_mem_mb,
                    prefer_node_id: prefer_node,
                    allow_busy_fallback,
                },
                priority: Some(priority),
                idempotency_key: None,
            };

            let client = cli::Client::new(cli.server, cli.token);
            client.cmd_submit(req, follow).await
        }
        Commands::Logs { job_id, follow } => {
            let client = cli::Client::new(cli.server, cli.token);
            client.cmd_logs(job_id, follow).await
        }
        Commands::Cancel { job_id } => {
            let client = cli::Client::new(cli.server, cli.token);
            client.cmd_cancel(job_id).await
        }
        Commands::Secrets { action } => match action {
            SecretsAction::Init => cli::Client::cmd_secrets_init(),
            SecretsAction::Set { name, value } => {
                let client = cli::Client::new(cli.server, cli.token);
                client.cmd_secrets_set(&name, &value).await
            }
            SecretsAction::PushFile {
                name,
                local_path,
                target,
            } => {
                let client = cli::Client::new(cli.server, cli.token);
                client
                    .cmd_secrets_push_file(&name, &local_path, target)
                    .await
            }
            SecretsAction::List => {
                let client = cli::Client::new(cli.server, cli.token);
                client.cmd_secrets_list().await
            }
            SecretsAction::Rm { name } => {
                let client = cli::Client::new(cli.server, cli.token);
                client.cmd_secrets_rm(&name).await
            }
        },
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
