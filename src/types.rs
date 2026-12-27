use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunnerKind {
    Agy,
    Grok,
    Codex,
    Shell,
}

impl RunnerKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            RunnerKind::Agy => "agy",
            RunnerKind::Grok => "grok",
            RunnerKind::Codex => "codex",
            RunnerKind::Shell => "shell",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "agy" => Some(RunnerKind::Agy),
            "grok" => Some(RunnerKind::Grok),
            "codex" => Some(RunnerKind::Codex),
            "shell" | "sh" | "bash" => Some(RunnerKind::Shell),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NodeStatus {
    Online,
    Draining,
    Offline,
}

impl NodeStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            NodeStatus::Online => "online",
            NodeStatus::Draining => "draining",
            NodeStatus::Offline => "offline",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
    Canceled,
}

impl JobStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            JobStatus::Queued => "queued",
            JobStatus::Running => "running",
            JobStatus::Succeeded => "succeeded",
            JobStatus::Failed => "failed",
            JobStatus::Canceled => "canceled",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JobConstraints {
    pub os: Option<String>,
    pub arch: Option<String>,
    pub required_tags: Vec<String>,
    pub min_mem_free_mb: Option<i64>,
    pub prefer_node_id: Option<String>,
    #[serde(default)]
    pub allow_busy_fallback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeInfo {
    pub id: String,
    pub hostname: String,
    pub tailscale_ip: String,
    pub os: String,
    pub arch: String,
    pub cpu_cores: i32,
    pub cpu_load_1m: f64,
    pub mem_total_mb: i64,
    pub mem_free_mb: i64,
    pub on_ac_power: bool,
    pub user_idle_secs: i64,
    pub installed_runners: Vec<String>,
    pub tags: Vec<String>,
    pub max_concurrency: i32,
    pub active_jobs: i32,
    pub idle_eligible: bool,
    pub status: String,
    pub last_heartbeat: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatRequest {
    pub id: String,
    pub hostname: String,
    pub tailscale_ip: String,
    pub os: String,
    pub arch: String,
    pub cpu_cores: i32,
    pub cpu_load_1m: f64,
    pub mem_total_mb: i64,
    pub mem_free_mb: i64,
    pub on_ac_power: bool,
    pub user_idle_secs: i64,
    pub installed_runners: Vec<String>,
    pub tags: Vec<String>,
    pub max_concurrency: i32,
    pub active_jobs: i32,
    pub idle_eligible: bool,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatResponse {
    pub ok: bool,
    pub server_time: DateTime<Utc>,
    pub assigned_job: Option<Job>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitJobRequest {
    pub name: Option<String>,
    pub runner: String,
    pub prompt: String,
    pub repo_url: Option<String>,
    pub base_branch: Option<String>,
    pub push_branch: Option<String>,
    #[serde(default)]
    pub use_nix_shell: bool,
    #[serde(default)]
    pub constraints: JobConstraints,
    pub priority: Option<i32>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: Uuid,
    pub name: String,
    pub runner: String,
    pub prompt: String,
    pub repo_url: Option<String>,
    pub base_branch: Option<String>,
    pub push_branch: Option<String>,
    pub use_nix_shell: bool,
    pub constraints: JobConstraints,
    pub priority: i32,
    pub status: String,
    pub assigned_node_id: Option<String>,
    pub exit_code: Option<i32>,
    pub result_summary: Option<String>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    pub created_at: DateTime<Utc>,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppendLogRequest {
    pub stream: String,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntry {
    pub seq: i64,
    pub job_id: Uuid,
    pub stream: String,
    pub line: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompleteJobRequest {
    pub node_id: String,
    pub status: String,
    pub exit_code: Option<i32>,
    pub result_summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TailscalePeer {
    pub hostname: String,
    pub dns_name: String,
    pub tailscale_ip: String,
    pub os: String,
    pub online: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncryptedSecret {
    pub name: String,
    pub kind: String,
    pub target_path: Option<String>,
    pub ciphertext: String,
    pub nonce: String,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertSecretRequest {
    pub kind: String,
    pub target_path: Option<String>,
    pub ciphertext: String,
    pub nonce: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_job_request_idempotency_key_deserialization() {
        let with_key: SubmitJobRequest = serde_json::from_str(
            r#"{
                "runner": "codex",
                "prompt": "fix bug",
                "idempotency_key": "req-123"
            }"#,
        )
        .expect("should deserialize with idempotency_key");
        assert_eq!(with_key.idempotency_key.as_deref(), Some("req-123"));

        let without_key: SubmitJobRequest = serde_json::from_str(
            r#"{
                "runner": "codex",
                "prompt": "fix bug"
            }"#,
        )
        .expect("should deserialize without idempotency_key");
        assert_eq!(without_key.idempotency_key, None);

        let null_key: SubmitJobRequest = serde_json::from_str(
            r#"{
                "runner": "codex",
                "prompt": "fix bug",
                "idempotency_key": null
            }"#,
        )
        .expect("should deserialize null idempotency_key");
        assert_eq!(null_key.idempotency_key, None);
    }

    #[test]
    fn job_idempotency_key_roundtrip() {
        let job = Job {
            id: Uuid::new_v4(),
            name: "test".to_string(),
            runner: "codex".to_string(),
            prompt: "hello".to_string(),
            repo_url: None,
            base_branch: None,
            push_branch: None,
            use_nix_shell: false,
            constraints: JobConstraints::default(),
            priority: 50,
            status: "queued".to_string(),
            assigned_node_id: None,
            exit_code: None,
            result_summary: None,
            idempotency_key: Some("idem-abc".to_string()),
            created_at: Utc::now(),
            started_at: None,
            finished_at: None,
        };

        let json = serde_json::to_string(&job).expect("serialize job");
        let parsed: Job = serde_json::from_str(&json).expect("deserialize job");
        assert_eq!(parsed.idempotency_key.as_deref(), Some("idem-abc"));
    }
}
