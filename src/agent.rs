use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use reqwest::{Client, RequestBuilder};
use tokio::sync::mpsc;

use crate::probe;
use crate::runner;
use crate::types::{
    AppendLogRequest, CompleteJobRequest, HeartbeatRequest, HeartbeatResponse, Job, JobStatus,
    NodeStatus,
};

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub server_url: String,
    pub token: Option<String>,
    pub node_id: Option<String>,
    pub tags: Vec<String>,
    pub max_concurrency: i32,
    pub max_load_per_core: f64,
    pub require_ac: bool,
    pub min_idle_secs: i64,
    pub work_dir: PathBuf,
    pub poll_interval_secs: u64,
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

        let (log_tx, log_rx) = mpsc::unbounded_channel::<(String, String)>();
        let logs_url = format!("{server_url}/v1/jobs/{job_id}/logs");
        let flusher = tokio::spawn(run_log_flusher(
            client.clone(),
            logs_url,
            token.clone(),
            log_rx,
        ));

        let result = runner::execute_job(&job, &work_dir, log_tx).await;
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

async fn send_heartbeat(
    client: &Client,
    server_url: &str,
    token: Option<&str>,
    cfg: &AgentConfig,
    node_id: &str,
    active_jobs: &AtomicI32,
    draining: bool,
) -> Option<HeartbeatResponse> {
    let (metrics, (hostname, tailscale_ip)) =
        tokio::join!(probe::probe_host(), probe::local_tailscale_identity());

    let load_per_core = metrics.cpu_load_1m / (metrics.cpu_cores.max(1) as f64);
    let idle_eligible = !draining
        && (!cfg.require_ac || metrics.on_ac_power)
        && (load_per_core <= cfg.max_load_per_core)
        && (metrics.user_idle_secs >= cfg.min_idle_secs);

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
        tags: cfg.tags.clone(),
        max_concurrency: cfg.max_concurrency.max(1),
        active_jobs: active_jobs.load(Ordering::SeqCst),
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
