use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use reqwest::{Client, RequestBuilder};
use tokio::sync::mpsc;

use crate::crypto;
use crate::probe;
use crate::runner;
use crate::types::{
    AppendLogRequest, CompleteJobRequest, EncryptedSecret, HeartbeatRequest, HeartbeatResponse,
    Job, JobStatus, NodeStatus,
};

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub server_url: String,
    pub token: Option<String>,
    pub node_id: Option<String>,
    pub tags: Vec<String>,
    pub max_concurrency: i32,
    pub mem_per_job_mb: i64,
    pub max_load_per_core: f64,
    pub require_ac: bool,
    pub min_idle_secs: i64,
    pub work_dir: PathBuf,
    pub poll_interval_secs: u64,
    pub auto_voice: bool,
    pub voice_port: u16,
}

struct ActiveJobGuard(Arc<AtomicI32>);

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn with_auth(req: RequestBuilder, token: Option<&str>) -> RequestBuilder {
    match token.filter(|t| !t.trim().is_empty()) {
        Some(t) => req.bearer_auth(t),
        None => req,
    }
}

async fn flush_log_batch(
    client: &Client,
    logs_url: &str,
    token: Option<&str>,
    stream: &str,
    lines: &mut Vec<String>,
) {
    if lines.is_empty() {
        return;
    }
    let payload = AppendLogRequest {
        stream: stream.to_string(),
        lines: std::mem::take(lines),
    };
    let req = with_auth(client.post(logs_url).json(&payload), token);
    if let Err(e) = req.send().await {
        tracing::warn!(url = %logs_url, error = %e, "failed to flush job logs");
    }
}

async fn run_log_flusher(
    client: Client,
    logs_url: String,
    token: Option<String>,
    mut log_rx: mpsc::UnboundedReceiver<(String, String)>,
) {
    let mut current_stream = String::from("stdout");
    let mut batch: Vec<String> = Vec::with_capacity(20);
    let mut ticker = tokio::time::interval(Duration::from_millis(250));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            maybe_item = log_rx.recv() => {
                match maybe_item {
                    Some((stream, line)) => {
                        if !batch.is_empty() && stream != current_stream {
                            flush_log_batch(&client, &logs_url, token.as_deref(), &current_stream, &mut batch).await;
                        }
                        current_stream = stream;
                        batch.push(line);
                        if batch.len() >= 20 {
                            flush_log_batch(&client, &logs_url, token.as_deref(), &current_stream, &mut batch).await;
                        }
                    }
                    None => {
                        flush_log_batch(&client, &logs_url, token.as_deref(), &current_stream, &mut batch).await;
                        break;
                    }
                }
            }
            _ = ticker.tick() => {
                if !batch.is_empty() {
                    flush_log_batch(&client, &logs_url, token.as_deref(), &current_stream, &mut batch).await;
                }
            }
        }
    }
}

async fn report_job_complete(
    client: &Client,
    complete_url: &str,
    token: Option<&str>,
    payload: &CompleteJobRequest,
) {
    for attempt in 1..=3 {
        let req = with_auth(client.post(complete_url).json(payload), token);
        match req.send().await {
            Ok(resp) if resp.status().is_success() => return,
            Ok(resp) => {
                tracing::warn!(
                    url = %complete_url,
                    status = %resp.status(),
                    attempt,
                    "server rejected job completion report"
                );
            }
            Err(e) => {
                tracing::warn!(
                    url = %complete_url,
                    error = %e,
                    attempt,
                    "failed to report job completion"
                );
            }
        }
        if attempt < 3 {
            tokio::time::sleep(Duration::from_millis(500 * attempt)).await;
        }
    }
}

fn expand_tilde(path: &str) -> PathBuf {
    let trimmed = path.trim();
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    } else if trimmed == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
    }
    PathBuf::from(trimmed)
}

async fn prepare_job_secrets(
    client: &Client,
    server_url: &str,
    token: Option<&str>,
) -> HashMap<String, String> {
    let mut env_secrets = HashMap::new();

    let Some(master_key) = crypto::load_master_key() else {
        return env_secrets;
    };

    let url = format!("{server_url}/v1/secrets");
    let resp = match with_auth(client.get(&url), token).send().await {
        Ok(r) if r.status().is_success() => r,
        Ok(r) => {
            tracing::warn!(status = %r.status(), "failed to fetch secrets from server");
            return env_secrets;
        }
        Err(e) => {
            tracing::warn!(error = %e, "failed to fetch secrets from server");
            return env_secrets;
        }
    };

    let secrets: Vec<EncryptedSecret> = match resp.json().await {
        Ok(list) => list,
        Err(e) => {
            tracing::warn!(error = %e, "failed to decode secrets response");
            return env_secrets;
        }
    };

    for secret in secrets {
        let plaintext = match crypto::decrypt_bytes(&secret.ciphertext, &secret.nonce, &master_key)
        {
            Ok(bytes) => bytes,
            Err(e) => {
                tracing::warn!(secret = %secret.name, error = %e, "failed to decrypt secret; skipping");
                continue;
            }
        };

        match secret.kind.as_str() {
            "env" => match String::from_utf8(plaintext) {
                Ok(val) => {
                    env_secrets.insert(secret.name, val);
                }
                Err(e) => {
                    tracing::warn!(secret = %secret.name, error = %e, "env secret is not valid UTF-8; skipping");
                }
            },
            "file" => {
                if let Some(ref target) = secret.target_path {
                    let expanded = expand_tilde(target);
                    if let Err(e) = crypto::write_secret_file(&expanded, &plaintext) {
                        tracing::warn!(
                            secret = %secret.name,
                            path = %expanded.display(),
                            error = %e,
                            "failed to materialize file secret"
                        );
                    }
                }
            }
            other => {
                tracing::warn!(secret = %secret.name, kind = %other, "unknown secret kind; skipping");
            }
        }
    }

    env_secrets
}

fn spawn_job_worker(
    job: Job,
    node_id: String,
    server_url: String,
    token: Option<String>,
    work_dir: PathBuf,
    client: Client,
    active_jobs: Arc<AtomicI32>,
) {
    active_jobs.fetch_add(1, Ordering::SeqCst);
    let guard = ActiveJobGuard(active_jobs);

    tokio::spawn(async move {
        let _guard = guard;
        let job_id = job.id;
        tracing::info!(job_id = %job_id, job_name = %job.name, runner = %job.runner, "starting assigned job");

        let secret_envs = prepare_job_secrets(&client, &server_url, token.as_deref()).await;

        let (log_tx, log_rx) = mpsc::unbounded_channel::<(String, String)>();
        let logs_url = format!("{server_url}/v1/jobs/{job_id}/logs");
        let flusher = tokio::spawn(run_log_flusher(
            client.clone(),
            logs_url,
            token.clone(),
            log_rx,
        ));

        let result = runner::execute_job(&job, &work_dir, log_tx, &secret_envs).await;
        let _ = flusher.await;

        let status = if result.exit_code == 0 {
            JobStatus::Succeeded
        } else {
            JobStatus::Failed
        };

        let complete_url = format!("{server_url}/v1/jobs/{job_id}/complete");
        let payload = CompleteJobRequest {
            node_id,
            status: status.as_str().to_string(),
            exit_code: Some(result.exit_code),
            result_summary: Some(result.summary),
        };
        report_job_complete(&client, &complete_url, token.as_deref(), &payload).await;
        tracing::info!(job_id = %job_id, exit_code = result.exit_code, "finished job");
    });
}

/// Dynamically computes `(effective_max_concurrency, idle_eligible)` from live CPU
/// load, free RAM, AC power, and user idle time. When `cfg.max_concurrency == 0`
/// (auto mode), utilizes all free capacity while gently backing off if a desktop
/// user is actively working.
pub fn compute_dynamic_capacity(
    metrics: &probe::HostMetrics,
    active: i32,
    cfg: &AgentConfig,
    draining: bool,
) -> (i32, bool) {
    let cores = metrics.cpu_cores.max(1);
    let target_load = (cores as f64) * cfg.max_load_per_core.max(0.1);
    let cpu_headroom = (target_load - metrics.cpu_load_1m).floor().max(0.0) as i32;
    let mem_per_job = cfg.mem_per_job_mb.max(128);
    let mem_headroom = if metrics.mem_free_mb > 0 {
        (metrics.mem_free_mb / mem_per_job) as i32
    } else {
        1
    };

    let mut ceiling = if cfg.max_concurrency > 0 {
        cfg.max_concurrency
    } else {
        cores
    };

    // On interactive macOS desktops, stay snappy while the user is actively typing,
    // and open up full capacity once idle for 60s+.
    if cfg.max_concurrency <= 0 && metrics.os == "macos" && metrics.user_idle_secs < 60 {
        ceiling = ceiling.min((cores / 4).max(1));
    }

    let additional = cpu_headroom.min(mem_headroom);
    let effective_max = if cfg.max_concurrency > 0 {
        cfg.max_concurrency
    } else {
        (active + additional).clamp(1, ceiling.max(1))
    };

    let power_ok = !cfg.require_ac || metrics.on_ac_power;
    let user_ok = metrics.user_idle_secs >= cfg.min_idle_secs;
    let resource_ok = if cfg.max_concurrency > 0 {
        (metrics.cpu_load_1m / (cores as f64)) <= cfg.max_load_per_core && mem_headroom > 0
    } else {
        additional > 0 && active < effective_max
    };

    let idle_eligible = !draining && power_ok && user_ok && resource_ok;
    (effective_max, idle_eligible)
}

fn find_voice_gpu_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("voice-gpu"));
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            candidates.push(ancestor.join("voice-gpu"));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let h = PathBuf::from(home);
        candidates.push(h.join("Documents/tether/voice-gpu"));
        candidates.push(h.join("tether/voice-gpu"));
    }
    candidates.push(PathBuf::from("/opt/tether-src/voice-gpu"));

    candidates
        .into_iter()
        .find(|dir| dir.join("mlx_server.py").is_file() || dir.join("start-gpu-worker.sh").is_file())
}

async fn voice_health_ok(client: &Client, port: u16) -> bool {
    let url = format!("http://127.0.0.1:{port}/health");
    match client.get(&url).timeout(Duration::from_secs(2)).send().await {
        Ok(resp) => resp.status().is_success(),
        Err(_) => false,
    }
}

async fn spawn_local_voice_worker(
    client: Client,
    port: u16,
    voice_ready: Arc<AtomicBool>,
    draining: Arc<AtomicBool>,
) -> Option<tokio::process::Child> {
    if voice_health_ok(&client, port).await {
        tracing::info!(port, "detected existing local voice worker on :{}", port);
        voice_ready.store(true, Ordering::SeqCst);
        return None;
    }

    let Some(voice_dir) = find_voice_gpu_dir() else {
        tracing::debug!("voice-gpu directory not found; skipping auto voice worker");
        return None;
    };

    let child = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        if !voice_dir.join("mlx_server.py").is_file() {
            return None;
        }
        tracing::info!(
            dir = %voice_dir.display(),
            port,
            "Apple Silicon detected: auto-starting MLX voice worker (mlx-whisper + Kokoro-82M)"
        );
        tokio::process::Command::new("uv")
            .args([
                "run",
                "--with", "fastapi",
                "--with", "uvicorn[standard]",
                "--with", "python-multipart",
                "--with", "numpy",
                "--with", "mlx-whisper",
                "--with", "mlx-audio",
                "--with", "misaki",
                "--with", "phonemizer",
                "uvicorn",
                "--app-dir",
            ])
            .arg(&voice_dir)
            .args([
                "mlx_server:app",
                "--host", "0.0.0.0",
                "--port", &port.to_string(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .ok()
    } else if cfg!(target_os = "linux") {
        let has_nvidia = tokio::process::Command::new("nvidia-smi")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .await
            .map(|s| s.success())
            .unwrap_or(false);
        let has_rocm = std::path::Path::new("/dev/kfd").exists();
        let script = voice_dir.join("start-gpu-worker.sh");
        if (has_nvidia || has_rocm) && script.is_file() {
            let kind = if has_nvidia { "NVIDIA CUDA" } else { "AMD ROCm" };
            tracing::info!(dir = %voice_dir.display(), port, kind, "GPU detected: auto-starting Speaches voice worker");
            tokio::process::Command::new("bash")
                .arg(&script)
                .arg("--no-agent")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .ok()
        } else {
            None
        }
    } else {
        None
    };

    let health_client = client.clone();
    let ready_flag = voice_ready.clone();
    let drain_flag = draining.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(3));
        loop {
            interval.tick().await;
            if drain_flag.load(Ordering::SeqCst) {
                break;
            }
            let ok = voice_health_ok(&health_client, port).await;
            let prev = ready_flag.swap(ok, Ordering::SeqCst);
            if ok && !prev {
                tracing::info!(port, "local GPU voice worker is healthy and advertised as tag=voice-gpu");
            }
        }
    });

    child
}

async fn send_heartbeat(
    client: &Client,
    server_url: &str,
    token: Option<&str>,
    cfg: &AgentConfig,
    node_id: &str,
    active_jobs: &AtomicI32,
    voice_ready: &AtomicBool,
    draining: bool,
) -> Option<HeartbeatResponse> {
    let (metrics, (hostname, tailscale_ip)) =
        tokio::join!(probe::probe_host(), probe::local_tailscale_identity());

    let active = active_jobs.load(Ordering::SeqCst);
    let (effective_max, idle_eligible) =
        compute_dynamic_capacity(&metrics, active, cfg, draining);

    let mut tags = cfg.tags.clone();
    if voice_ready.load(Ordering::SeqCst) {
        if !tags.iter().any(|t| t == "voice-gpu") {
            tags.push("voice-gpu".to_string());
        }
        if cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && !tags.iter().any(|t| t == "mac-mlx")
        {
            tags.push("mac-mlx".to_string());
        }
    }

    let status = if draining {
        NodeStatus::Draining.as_str().to_string()
    } else {
        NodeStatus::Online.as_str().to_string()
    };

    let req_body = HeartbeatRequest {
        id: node_id.to_string(),
        hostname,
        tailscale_ip,
        os: metrics.os,
        arch: metrics.arch,
        cpu_cores: metrics.cpu_cores,
        cpu_load_1m: metrics.cpu_load_1m,
        mem_total_mb: metrics.mem_total_mb,
        mem_free_mb: metrics.mem_free_mb,
        on_ac_power: metrics.on_ac_power,
        user_idle_secs: metrics.user_idle_secs,
        installed_runners: metrics.installed_runners,
        tags,
        max_concurrency: effective_max,
        active_jobs: active,
        idle_eligible,
        status,
    };

    let url = format!("{server_url}/v1/nodes/heartbeat");
    let req = with_auth(client.post(&url).json(&req_body), token);
    match req.send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<HeartbeatResponse>().await {
            Ok(parsed) => Some(parsed),
            Err(e) => {
                tracing::warn!(error = %e, "failed to decode heartbeat response");
                None
            }
        },
        Ok(resp) => {
            tracing::warn!(status = %resp.status(), "heartbeat request returned non-success status");
            None
        }
        Err(e) => {
            tracing::warn!(error = %e, "heartbeat request failed");
            None
        }
    }
}

pub async fn run(cfg: AgentConfig) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let server_url = cfg.server_url.trim_end_matches('/').to_string();
    tokio::fs::create_dir_all(&cfg.work_dir).await?;

    let (detected_host, _) = probe::local_tailscale_identity().await;
    let node_id = cfg
        .node_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or(detected_host);

    let client = Client::builder().timeout(Duration::from_secs(30)).build()?;
    let active_jobs = Arc::new(AtomicI32::new(0));
    let draining = Arc::new(AtomicBool::new(false));
    let voice_ready = Arc::new(AtomicBool::new(false));
    let _voice_child = if cfg.auto_voice {
        spawn_local_voice_worker(
            client.clone(),
            cfg.voice_port,
            voice_ready.clone(),
            draining.clone(),
        )
        .await
    } else {
        None
    };
    let poll_secs = if cfg.poll_interval_secs == 0 {
        5
    } else {
        cfg.poll_interval_secs
    };

    tracing::info!(
        node_id = %node_id,
        server_url = %server_url,
        poll_secs,
        max_concurrency = cfg.max_concurrency,
        "tether agent started"
    );

    let mut ticker = tokio::time::interval(Duration::from_secs(poll_secs));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let is_draining = draining.load(Ordering::SeqCst);
                if let Some(resp) = send_heartbeat(
                    &client,
                    &server_url,
                    cfg.token.as_deref(),
                    &cfg,
                    &node_id,
                    &active_jobs,
                    &voice_ready,
                    is_draining,
                ).await {
                    if !is_draining {
                        if let Some(job) = resp.assigned_job {
                            spawn_job_worker(
                                job,
                                node_id.clone(),
                                server_url.clone(),
                                cfg.token.clone(),
                                cfg.work_dir.clone(),
                                client.clone(),
                                Arc::clone(&active_jobs),
                            );
                        }
                    }
                }
            }
            ctrl = tokio::signal::ctrl_c() => {
                if let Err(e) = ctrl {
                    tracing::warn!(error = %e, "ctrl_c listener error");
                }
                tracing::info!("received shutdown signal, draining active jobs");
                draining.store(true, Ordering::SeqCst);
                let _ = send_heartbeat(
                    &client,
                    &server_url,
                    cfg.token.as_deref(),
                    &cfg,
                    &node_id,
                    &active_jobs,
                    &voice_ready,
                    true,
                ).await;
                break;
            }
        }
    }

    // Wait for in-flight jobs to finish, or exit immediately on a second Ctrl-C
    while active_jobs.load(Ordering::SeqCst) > 0 {
        tracing::info!(
            active_jobs = active_jobs.load(Ordering::SeqCst),
            "waiting for in-flight jobs to finish"
        );
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(500)) => {}
            _ = tokio::signal::ctrl_c() => {
                tracing::warn!("received second shutdown signal, exiting immediately");
                break;
            }
        }
    }

    tracing::info!(node_id = %node_id, "tether agent stopped");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cfg() -> AgentConfig {
        AgentConfig {
            server_url: "http://127.0.0.1:7420".into(),
            token: None,
            node_id: None,
            tags: vec![],
            max_concurrency: 0,
            mem_per_job_mb: 512,
            max_load_per_core: 0.85,
            require_ac: false,
            min_idle_secs: 0,
            work_dir: PathBuf::from("/tmp"),
            poll_interval_secs: 5,
            auto_voice: false,
            voice_port: 8000,
        }
    }

    fn base_metrics(os: &str) -> probe::HostMetrics {
        probe::HostMetrics {
            os: os.into(),
            arch: "aarch64".into(),
            cpu_cores: 8,
            cpu_load_1m: 0.5,
            mem_total_mb: 16384,
            mem_free_mb: 8192,
            on_ac_power: true,
            user_idle_secs: 600,
            installed_runners: vec!["shell".into()],
        }
    }

    #[test]
    fn auto_scales_to_full_idle_capacity() {
        let cfg = base_cfg();
        let m = base_metrics("macos");
        let (max_c, eligible) = compute_dynamic_capacity(&m, 0, &cfg, false);
        assert!(eligible);
        assert_eq!(max_c, 6); // floor(8 * 0.85 - 0.5) = 6, mem allows 16 -> min(6, 16) = 6
    }

    #[test]
    fn throttles_gently_while_macos_user_is_active() {
        let cfg = base_cfg();
        let mut m = base_metrics("macos");
        m.user_idle_secs = 10;
        let (max_c, eligible) = compute_dynamic_capacity(&m, 0, &cfg, false);
        assert!(eligible);
        assert_eq!(max_c, 2); // cores/4 = 2 while actively typing
    }

    #[test]
    fn backs_off_when_cpu_or_ram_saturated() {
        let cfg = base_cfg();
        let mut m = base_metrics("linux");
        m.cpu_load_1m = 7.5; // > 8 * 0.85 = 6.8
        let (_max_c, eligible) = compute_dynamic_capacity(&m, 1, &cfg, false);
        assert!(!eligible);
    }
}
