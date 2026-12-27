use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::Response;
use axum::routing::{get, post, put};
use axum::{Json, Router};
use chrono::Utc;
use futures::Stream;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::{broadcast, mpsc, RwLock};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use crate::db::Db;
use crate::scheduler;
use crate::types::{
    AppendLogRequest, CompleteJobRequest, EncryptedSecret, HeartbeatRequest, HeartbeatResponse,
    Job, LogEntry, NodeInfo, RunnerKind, SubmitJobRequest, TailscalePeer, UpsertSecretRequest,
};

pub struct ServerConfig {
    pub bind: String,
    pub database_url: String,
    pub token: Option<String>,
}

#[derive(Clone)]
struct AppState {
    db: Db,
    token: Option<String>,
    log_channels: Arc<RwLock<HashMap<Uuid, broadcast::Sender<LogEntry>>>>,
}

impl AppState {
    async fn log_sender(&self, job_id: Uuid) -> broadcast::Sender<LogEntry> {
        {
            let guard = self.log_channels.read().await;
            if let Some(tx) = guard.get(&job_id) {
                return tx.clone();
            }
        }
        let mut guard = self.log_channels.write().await;
        guard
            .entry(job_id)
            .or_insert_with(|| broadcast::channel(512).0)
            .clone()
    }
}

pub async fn run(cfg: ServerConfig) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let db = Db::connect(&cfg.database_url).await?;
    db.init_schema().await?;

    let token = cfg
        .token
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty());

    let state = AppState {
        db: db.clone(),
        token,
        log_channels: Arc::new(RwLock::new(HashMap::new())),
    };

    // Background 10s sweeper marking stale nodes offline (> 30s without heartbeat).
    let sweep_state = state.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(10));
        loop {
            interval.tick().await;
            match sweep_state.db.mark_stale_nodes_offline(30).await {
                Ok(n) if n > 0 => {
                    tracing::info!(marked_offline = n, "marked stale nodes offline");
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(error = %err, "failed to sweep stale nodes");
                }
            }

            // Prune idle broadcast channels with no active listeners.
            let mut guard = sweep_state.log_channels.write().await;
            guard.retain(|_, tx| tx.receiver_count() > 0);
        }
    });

    let api_protected = Router::new()
        .route("/tailscale/peers", get(tailscale_peers))
        .route("/nodes", get(list_nodes))
        .route("/nodes/heartbeat", post(node_heartbeat))
        .route("/jobs", get(list_jobs).post(create_job))
        .route("/jobs/{id}", get(get_job))
        .route("/jobs/{id}/cancel", post(cancel_job))
        .route("/jobs/{id}/logs", get(get_logs).post(append_logs))
        .route("/jobs/{id}/logs/stream", get(stream_logs))
        .route("/jobs/{id}/complete", post(complete_job))
        .route("/secrets", get(list_secrets))
        .route("/secrets/{name}", put(upsert_secret).delete(delete_secret))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth));

    let app = Router::new()
        .route("/", get(index))
        .route("/v1/health", get(health))
        .nest("/v1", api_protected)
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&cfg.bind).await?;
    tracing::info!("tether server listening on http://{}", cfg.bind);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn require_auth(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    let Some(expected) = state.token.as_deref() else {
        return Ok(next.run(req).await);
    };

    if header_matches_token(req.headers(), expected) {
        return Ok(next.run(req).await);
    }

    // Allow `?token=...` fallback for SSE EventSource clients that cannot set headers.
    if let Some(query) = req.uri().query() {
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k == "token" && v == expected {
                    return Ok(next.run(req).await);
                }
            }
        }
    }

    Err(StatusCode::UNAUTHORIZED)
}

fn header_matches_token(headers: &HeaderMap, expected: &str) -> bool {
    let Some(val) = headers.get(axum::http::header::AUTHORIZATION) else {
        return false;
    };
    let Ok(s) = val.to_str() else {
        return false;
    };
    let Some(bearer) = s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")) else {
        return false;
    };
    bearer.trim() == expected
}

async fn index() -> Json<serde_json::Value> {
    Json(json!({
        "service": "tether",
        "version": env!("CARGO_PKG_VERSION"),
        "endpoints": [
            "/v1/health",
            "/v1/nodes",
            "/v1/jobs",
            "/v1/secrets",
            "/v1/tailscale/peers"
        ]
    }))
}

async fn health() -> Json<serde_json::Value> {
    Json(json!({ "ok": true }))
}

async fn tailscale_peers() -> Json<Vec<TailscalePeer>> {
    let peers = crate::probe::discover_tailscale_peers().await;
    Json(peers)
}

async fn list_nodes(
    State(state): State<AppState>,
) -> Result<Json<Vec<NodeInfo>>, (StatusCode, Json<serde_json::Value>)> {
    let nodes = state.db.list_nodes().await.map_err(internal_err)?;
    Ok(Json(nodes))
}

async fn node_heartbeat(
    State(state): State<AppState>,
    Json(hb): Json<HeartbeatRequest>,
) -> Result<Json<HeartbeatResponse>, (StatusCode, Json<serde_json::Value>)> {
    let node = state.db.upsert_node(&hb).await.map_err(internal_err)?;
    let mut assigned_job = None;

    if node.status.eq_ignore_ascii_case("online") && node.active_jobs < node.max_concurrency {
        let queued = state.db.list_queued_jobs().await.map_err(internal_err)?;
        if !queued.is_empty() {
            let all_nodes = state.db.list_nodes().await.map_err(internal_err)?;
            if let Some(job_id) = scheduler::pick_job_for_node(&node, &queued, &all_nodes) {
                assigned_job = state
                    .db
                    .claim_job(job_id, &node.id)
                    .await
                    .map_err(internal_err)?;
            }
        }
    }

    Ok(Json(HeartbeatResponse {
        ok: true,
        server_time: Utc::now(),
        assigned_job,
    }))
}

#[derive(Deserialize)]
struct ListJobsQuery {
    limit: Option<i64>,
}

async fn list_jobs(
    State(state): State<AppState>,
    Query(q): Query<ListJobsQuery>,
) -> Result<Json<Vec<Job>>, (StatusCode, Json<serde_json::Value>)> {
    let jobs = state
        .db
        .list_jobs(q.limit.unwrap_or(100))
        .await
        .map_err(internal_err)?;
    Ok(Json(jobs))
}

async fn create_job(
    State(state): State<AppState>,
    Json(req): Json<SubmitJobRequest>,
) -> Result<(StatusCode, Json<Job>), (StatusCode, Json<serde_json::Value>)> {
    if RunnerKind::parse(&req.runner).is_none() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "invalid runner; expected one of: agy, grok, codex, shell"
            })),
        ));
    }

    if req.prompt.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prompt must not be empty" })),
        ));
    }

    let job = state.db.create_job(&req).await.map_err(internal_err)?;
    Ok((StatusCode::CREATED, Json(job)))
}

async fn get_job(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<Json<Job>, (StatusCode, Json<serde_json::Value>)> {
    match state.db.get_job(id).await.map_err(internal_err)? {
        Some(job) => Ok(Json(job)),
        None => Err((StatusCode::NOT_FOUND, Json(json!({ "error": "job not found" })))),
    }
}

async fn cancel_job(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
) -> Result<Json<Job>, (StatusCode, Json<serde_json::Value>)> {
    if let Some(job) = state.db.cancel_job(id).await.map_err(internal_err)? {
        return Ok(Json(job));
    }
    match state.db.get_job(id).await.map_err(internal_err)? {
        Some(job) => Ok(Json(job)),
        None => Err((StatusCode::NOT_FOUND, Json(json!({ "error": "job not found" })))),
    }
}

async fn append_logs(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
    Json(req): Json<AppendLogRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let entries = state
        .db
        .append_logs(id, &req.stream, &req.lines)
        .await
        .map_err(internal_err)?;

    if !entries.is_empty() {
        let tx = state.log_sender(id).await;
        for entry in &entries {
            let _ = tx.send(entry.clone());
        }
    }

    Ok(Json(json!({
        "ok": true,
        "appended": entries.len()
    })))
}

#[derive(Deserialize)]
struct LogsQuery {
    since: Option<i64>,
}

async fn get_logs(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
    Query(q): Query<LogsQuery>,
) -> Result<Json<Vec<LogEntry>>, (StatusCode, Json<serde_json::Value>)> {
    let logs = state
        .db
        .get_logs(id, q.since.unwrap_or(0))
        .await
        .map_err(internal_err)?;
    Ok(Json(logs))
}

async fn stream_logs(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
    Query(q): Query<LogsQuery>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, (StatusCode, Json<serde_json::Value>)>
{
    let initial_job = state.db.get_job(id).await.map_err(internal_err)?;
    let Some(initial_job) = initial_job else {
        return Err((StatusCode::NOT_FOUND, Json(json!({ "error": "job not found" }))));
    };

    // Subscribe before reading DB snapshot so no live lines are lost in between.
    let tx = state.log_sender(id).await;
    let mut bcast_rx = tx.subscribe();
    let since = q.since.unwrap_or(0);

    let (ev_tx, ev_rx) = mpsc::channel::<Event>(256);

    tokio::spawn(async move {
        let mut last_seq = since;

        if let Ok(existing) = state.db.get_logs(id, last_seq).await {
            for entry in existing {
                if entry.seq > last_seq {
                    last_seq = entry.seq;
                    if let Ok(ev) = Event::default()
                        .event("log")
                        .id(entry.seq.to_string())
                        .json_data(&entry)
                    {
                        if ev_tx.send(ev).await.is_err() {
                            return;
                        }
                    }
                }
            }
        }

        if is_terminal_status(&initial_job.status) {
            if let Ok(ev) = Event::default().event("done").json_data(&initial_job) {
                let _ = ev_tx.send(ev).await;
            }
            return;
        }

        let mut poll = tokio::time::interval(Duration::from_secs(2));
        poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                recv = bcast_rx.recv() => {
                    match recv {
                        Ok(entry) => {
                            if entry.seq > last_seq {
                                last_seq = entry.seq;
                                if let Ok(ev) = Event::default()
                                    .event("log")
                                    .id(entry.seq.to_string())
                                    .json_data(&entry)
                                {
                                    if ev_tx.send(ev).await.is_err() {
                                        return;
                                    }
                                }
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {
                            if let Ok(missed) = state.db.get_logs(id, last_seq).await {
                                for entry in missed {
                                    if entry.seq > last_seq {
                                        last_seq = entry.seq;
                                        if let Ok(ev) = Event::default()
                                            .event("log")
                                            .id(entry.seq.to_string())
                                            .json_data(&entry)
                                        {
                                            if ev_tx.send(ev).await.is_err() {
                                                return;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = poll.tick() => {
                    match state.db.get_job(id).await {
                        Ok(Some(job)) if is_terminal_status(&job.status) => {
                            if let Ok(remaining) = state.db.get_logs(id, last_seq).await {
                                for entry in remaining {
                                    if entry.seq > last_seq {
                                        last_seq = entry.seq;
                                        if let Ok(ev) = Event::default()
                                            .event("log")
                                            .id(entry.seq.to_string())
                                            .json_data(&entry)
                                        {
                                            let _ = ev_tx.send(ev).await;
                                        }
                                    }
                                }
                            }
                            if let Ok(ev) = Event::default().event("done").json_data(&job) {
                                let _ = ev_tx.send(ev).await;
                            }
                            break;
                        }
                        Ok(None) => break,
                        _ => {}
                    }
                }
            }
        }
    });

    let stream = futures::stream::unfold(ev_rx, |mut rx| async move {
        rx.recv().await.map(|ev| (Ok::<Event, Infallible>(ev), rx))
    });

    Ok(Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("ping"),
    ))
}

async fn complete_job(
    State(state): State<AppState>,
    Path(id): Path<Uuid>,
    Json(req): Json<CompleteJobRequest>,
) -> Result<Json<Job>, (StatusCode, Json<serde_json::Value>)> {
    match state.db.complete_job(id, &req).await.map_err(internal_err)? {
        Some(job) => Ok(Json(job)),
        None => Err((StatusCode::NOT_FOUND, Json(json!({ "error": "job not found" })))),
    }
}

async fn list_secrets(
    State(state): State<AppState>,
) -> Result<Json<Vec<EncryptedSecret>>, (StatusCode, Json<serde_json::Value>)> {
    let secrets = state.db.list_secrets().await.map_err(internal_err)?;
    Ok(Json(secrets))
}

async fn upsert_secret(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<UpsertSecretRequest>,
) -> Result<Json<EncryptedSecret>, (StatusCode, Json<serde_json::Value>)> {
    let name = name.trim();
    if name.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "secret name must not be empty" })),
        ));
    }

    let kind = req.kind.trim().to_ascii_lowercase();
    if kind != "env" && kind != "file" {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid secret kind; expected 'env' or 'file'" })),
        ));
    }

    if req.ciphertext.trim().is_empty() || req.nonce.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "ciphertext and nonce must not be empty" })),
        ));
    }

    let target_path = req
        .target_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    if kind == "file" && target_path.is_none() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "target_path is required for file secrets" })),
        ));
    }

    let normalized = UpsertSecretRequest {
        kind,
        target_path,
        ciphertext: req.ciphertext.trim().to_string(),
        nonce: req.nonce.trim().to_string(),
    };

    let saved = state
        .db
        .upsert_secret(name, &normalized)
        .await
        .map_err(internal_err)?;
    Ok(Json(saved))
}

async fn delete_secret(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let deleted = state
        .db
        .delete_secret(name.trim())
        .await
        .map_err(internal_err)?;
    if deleted {
        Ok(Json(json!({ "ok": true, "deleted": name.trim() })))
    } else {
        Err((
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "secret not found" })),
        ))
    }
}

fn is_terminal_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "succeeded" | "failed" | "canceled"
    )
}

fn internal_err(err: sqlx::Error) -> (StatusCode, Json<serde_json::Value>) {
    tracing::error!(error = %err, "database error");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({ "error": err.to_string() })),
    )
}
