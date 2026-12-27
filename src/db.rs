use chrono::{Duration, Utc};
use sqlx::postgres::{PgPoolOptions, PgRow};
use sqlx::types::Json;
use sqlx::{PgPool, Row};
use uuid::Uuid;

use crate::types::{
    CompleteJobRequest, EncryptedSecret, HeartbeatRequest, Job, JobConstraints, LogEntry, NodeInfo,
    RunnerKind, SubmitJobRequest, UpsertSecretRequest,
};

const MIGRATIONS: &[&str] = &[
    include_str!("../migrations/001_init.sql"),
    include_str!("../migrations/002_idempotency.sql"),
];

const ORPHAN_JOB_RESULT_SUMMARY: &str = "Worker node went offline unexpectedly";

const MARK_STALE_NODES_AND_REAP_SQL: &str = r#"
WITH offlined_nodes AS (
    UPDATE nodes
    SET status = 'offline', active_jobs = 0
    WHERE status != 'offline' AND last_heartbeat < $1
    RETURNING id
),
reaped_jobs AS (
    UPDATE jobs
    SET
        status = 'failed',
        finished_at = NOW(),
        result_summary = $2
    WHERE status = 'running'
      AND assigned_node_id IN (SELECT id FROM offlined_nodes)
    RETURNING id
)
SELECT
    (SELECT COUNT(*) FROM offlined_nodes) AS offlined_count,
    (SELECT COUNT(*) FROM reaped_jobs) AS reaped_count
"#;

pub(crate) fn migration_statements() -> Vec<&'static str> {
    MIGRATIONS
        .iter()
        .flat_map(|sql| sql.split(';'))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

pub(crate) fn normalize_idempotency_key(key: Option<&str>) -> Option<String> {
    key.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

#[derive(Clone)]
pub struct Db {
    pool: PgPool,
}

impl Db {
    pub async fn connect(database_url: &str) -> Result<Self, sqlx::Error> {
        let pool = PgPoolOptions::new()
            .max_connections(10)
            .connect(database_url)
            .await?;
        Ok(Self { pool })
    }

    pub async fn init_schema(&self) -> Result<(), sqlx::Error> {
        for stmt in migration_statements() {
            sqlx::query(stmt).execute(&self.pool).await?;
        }
        Ok(())
    }

    pub async fn upsert_node(&self, hb: &HeartbeatRequest) -> Result<NodeInfo, sqlx::Error> {
        let row = sqlx::query(
            r#"
            INSERT INTO nodes (
                id, hostname, tailscale_ip, os, arch,
                cpu_cores, cpu_load_1m, mem_total_mb, mem_free_mb,
                on_ac_power, user_idle_secs, installed_runners, tags,
                max_concurrency, active_jobs, idle_eligible, status, last_heartbeat
            )
            VALUES (
                $1, $2, $3, $4, $5,
                $6, $7, $8, $9,
                $10, $11, $12, $13,
                $14, $15, $16, $17, NOW()
            )
            ON CONFLICT (id) DO UPDATE SET
                hostname = EXCLUDED.hostname,
                tailscale_ip = EXCLUDED.tailscale_ip,
                os = EXCLUDED.os,
                arch = EXCLUDED.arch,
                cpu_cores = EXCLUDED.cpu_cores,
                cpu_load_1m = EXCLUDED.cpu_load_1m,
                mem_total_mb = EXCLUDED.mem_total_mb,
                mem_free_mb = EXCLUDED.mem_free_mb,
                on_ac_power = EXCLUDED.on_ac_power,
                user_idle_secs = EXCLUDED.user_idle_secs,
                installed_runners = EXCLUDED.installed_runners,
                tags = EXCLUDED.tags,
                max_concurrency = EXCLUDED.max_concurrency,
                active_jobs = EXCLUDED.active_jobs,
                idle_eligible = EXCLUDED.idle_eligible,
                status = EXCLUDED.status,
                last_heartbeat = NOW()
            RETURNING *
            "#,
        )
        .bind(&hb.id)
        .bind(&hb.hostname)
        .bind(&hb.tailscale_ip)
        .bind(&hb.os)
        .bind(&hb.arch)
        .bind(hb.cpu_cores)
        .bind(hb.cpu_load_1m)
        .bind(hb.mem_total_mb)
        .bind(hb.mem_free_mb)
        .bind(hb.on_ac_power)
        .bind(hb.user_idle_secs)
        .bind(Json(&hb.installed_runners))
        .bind(Json(&hb.tags))
        .bind(hb.max_concurrency)
        .bind(hb.active_jobs)
        .bind(hb.idle_eligible)
        .bind(&hb.status)
        .fetch_one(&self.pool)
        .await?;

        row_to_node(&row)
    }

    pub async fn list_nodes(&self) -> Result<Vec<NodeInfo>, sqlx::Error> {
        let rows = sqlx::query(
            r#"
            SELECT *
            FROM nodes
            ORDER BY (status = 'online') DESC, hostname ASC, id ASC
            "#,
        )
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(row_to_node).collect()
    }

    pub async fn mark_stale_nodes_offline(&self, stale_secs: i64) -> Result<u64, sqlx::Error> {
        let cutoff = Utc::now() - Duration::seconds(stale_secs.max(1));
        let row = sqlx::query(MARK_STALE_NODES_AND_REAP_SQL)
            .bind(cutoff)
            .bind(ORPHAN_JOB_RESULT_SUMMARY)
            .fetch_one(&self.pool)
            .await?;

        let offlined_count: i64 = row.try_get("offlined_count")?;
        let reaped_count: i64 = row.try_get("reaped_count")?;
        if reaped_count > 0 {
            tracing::warn!(
                offlined_nodes = offlined_count,
                reaped_jobs = reaped_count,
                "failed orphan running jobs on newly offlined nodes"
            );
        }

        Ok(offlined_count.max(0) as u64)
    }

    pub async fn create_job(&self, req: &SubmitJobRequest) -> Result<Job, sqlx::Error> {
        let idempotency_key = normalize_idempotency_key(req.idempotency_key.as_deref());

        if let Some(ref key) = idempotency_key {
            if let Some(existing) = self.get_job_by_idempotency_key(key).await? {
                return Ok(existing);
            }
        }

        let id = Uuid::new_v4();
        let runner = RunnerKind::parse(&req.runner)
            .map(|r| r.as_str().to_string())
            .unwrap_or_else(|| req.runner.trim().to_ascii_lowercase());

        let name = req
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("{}-{}", runner, &id.to_string()[..8]));

        let repo_url = req
            .repo_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let base_branch = req
            .base_branch
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let push_branch = match req
            .push_branch
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(branch) => Some(branch.to_string()),
            None if repo_url.is_some() => Some(format!("tether/{}", &id.to_string()[..8])),
            None => None,
        };

        let priority = req.priority.unwrap_or(50);

        let inserted = sqlx::query(
            r#"
            INSERT INTO jobs (
                id, name, runner, prompt,
                repo_url, base_branch, push_branch,
                use_nix_shell, constraints, priority, status, idempotency_key
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 'queued', $11)
            ON CONFLICT (idempotency_key) DO NOTHING
            RETURNING *
            "#,
        )
        .bind(id)
        .bind(&name)
        .bind(&runner)
        .bind(&req.prompt)
        .bind(&repo_url)
        .bind(&base_branch)
        .bind(&push_branch)
        .bind(req.use_nix_shell)
        .bind(Json(&req.constraints))
        .bind(priority)
        .bind(&idempotency_key)
        .fetch_optional(&self.pool)
        .await?;

        if let Some(row) = inserted {
            return row_to_job(&row);
        }

        if let Some(ref key) = idempotency_key {
            if let Some(existing) = self.get_job_by_idempotency_key(key).await? {
                return Ok(existing);
            }
        }

        Err(sqlx::Error::RowNotFound)
    }

    pub async fn get_job_by_idempotency_key(
        &self,
        idempotency_key: &str,
    ) -> Result<Option<Job>, sqlx::Error> {
        let row = sqlx::query(
            r#"
            SELECT *
            FROM jobs
            WHERE idempotency_key = $1
            "#,
        )
        .bind(idempotency_key)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(row_to_job).transpose()
    }

    pub async fn list_jobs(&self, limit: i64) -> Result<Vec<Job>, sqlx::Error> {
        let clamped = limit.clamp(1, 500);
        let rows = sqlx::query(
            r#"
            SELECT *
            FROM jobs
            ORDER BY created_at DESC
            LIMIT $1
            "#,
        )
        .bind(clamped)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(row_to_job).collect()
    }

    pub async fn list_queued_jobs(&self) -> Result<Vec<Job>, sqlx::Error> {
        let rows = sqlx::query(
            r#"
            SELECT *
            FROM jobs
            WHERE status = 'queued'
            ORDER BY priority DESC, created_at ASC
            "#,
        )
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(row_to_job).collect()
    }

    pub async fn get_job(&self, id: Uuid) -> Result<Option<Job>, sqlx::Error> {
        let row = sqlx::query(
            r#"
            SELECT *
            FROM jobs
            WHERE id = $1
            "#,
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(row_to_job).transpose()
    }

    pub async fn claim_job(&self, job_id: Uuid, node_id: &str) -> Result<Option<Job>, sqlx::Error> {
        let row = sqlx::query(
            r#"
            UPDATE jobs
            SET status = 'running', assigned_node_id = $2, started_at = NOW()
            WHERE id = $1 AND status = 'queued'
            RETURNING *
            "#,
        )
        .bind(job_id)
        .bind(node_id)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(row_to_job).transpose()
    }

    pub async fn complete_job(
        &self,
        job_id: Uuid,
        req: &CompleteJobRequest,
    ) -> Result<Option<Job>, sqlx::Error> {
        let status = match req.status.trim().to_ascii_lowercase().as_str() {
            "succeeded" => "succeeded",
            "failed" => "failed",
            "canceled" => "canceled",
            _ => {
                if req.exit_code == Some(0) {
                    "succeeded"
                } else {
                    "failed"
                }
            }
        };

        let row = sqlx::query(
            r#"
            UPDATE jobs
            SET
                status = $2,
                exit_code = $3,
                result_summary = $4,
                assigned_node_id = COALESCE(assigned_node_id, $5),
                finished_at = NOW()
            WHERE id = $1
            RETURNING *
            "#,
        )
        .bind(job_id)
        .bind(status)
        .bind(req.exit_code)
        .bind(&req.result_summary)
        .bind(&req.node_id)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(row_to_job).transpose()
    }

    pub async fn cancel_job(&self, job_id: Uuid) -> Result<Option<Job>, sqlx::Error> {
        let row = sqlx::query(
            r#"
            UPDATE jobs
            SET status = 'canceled', finished_at = COALESCE(finished_at, NOW())
            WHERE id = $1 AND status IN ('queued', 'running')
            RETURNING *
            "#,
        )
        .bind(job_id)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(row_to_job).transpose()
    }

    pub async fn append_logs(
        &self,
        job_id: Uuid,
        stream: &str,
        lines: &[String],
    ) -> Result<Vec<LogEntry>, sqlx::Error> {
        if lines.is_empty() {
            return Ok(Vec::new());
        }

        let stream_name = match stream.trim().to_ascii_lowercase().as_str() {
            "stderr" => "stderr",
            "system" => "system",
            _ => "stdout",
        };

        let rows = sqlx::query(
            r#"
            INSERT INTO job_logs (job_id, stream, line)
            SELECT $1, $2, u.line
            FROM UNNEST($3::text[]) WITH ORDINALITY AS u(line, ord)
            ORDER BY u.ord
            RETURNING seq, job_id, stream, line, created_at
            "#,
        )
        .bind(job_id)
        .bind(stream_name)
        .bind(lines)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(row_to_log).collect()
    }

    pub async fn get_logs(
        &self,
        job_id: Uuid,
        since_seq: i64,
    ) -> Result<Vec<LogEntry>, sqlx::Error> {
        let rows = sqlx::query(
            r#"
            SELECT seq, job_id, stream, line, created_at
            FROM job_logs
            WHERE job_id = $1 AND seq > $2
            ORDER BY seq ASC
            "#,
        )
        .bind(job_id)
        .bind(since_seq)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(row_to_log).collect()
    }

    pub async fn upsert_secret(
        &self,
        name: &str,
        req: &UpsertSecretRequest,
    ) -> Result<EncryptedSecret, sqlx::Error> {
        let row = sqlx::query(
            r#"
            INSERT INTO secrets (name, kind, target_path, ciphertext, nonce, updated_at)
            VALUES ($1, $2, $3, $4, $5, NOW())
            ON CONFLICT (name) DO UPDATE SET
                kind = EXCLUDED.kind,
                target_path = EXCLUDED.target_path,
                ciphertext = EXCLUDED.ciphertext,
                nonce = EXCLUDED.nonce,
                updated_at = NOW()
            RETURNING name, kind, target_path, ciphertext, nonce, updated_at
            "#,
        )
        .bind(name)
        .bind(&req.kind)
        .bind(&req.target_path)
        .bind(&req.ciphertext)
        .bind(&req.nonce)
        .fetch_one(&self.pool)
        .await?;

        row_to_secret(&row)
    }

    pub async fn list_secrets(&self) -> Result<Vec<EncryptedSecret>, sqlx::Error> {
        let rows = sqlx::query(
            r#"
            SELECT name, kind, target_path, ciphertext, nonce, updated_at
            FROM secrets
            ORDER BY name ASC
            "#,
        )
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(row_to_secret).collect()
    }

    pub async fn delete_secret(&self, name: &str) -> Result<bool, sqlx::Error> {
        let res = sqlx::query("DELETE FROM secrets WHERE name = $1")
            .bind(name)
            .execute(&self.pool)
            .await?;

        Ok(res.rows_affected() > 0)
    }
}

fn row_to_node(row: &PgRow) -> Result<NodeInfo, sqlx::Error> {
    let installed_runners: Json<Vec<String>> = row.try_get("installed_runners")?;
    let tags: Json<Vec<String>> = row.try_get("tags")?;
    Ok(NodeInfo {
        id: row.try_get("id")?,
        hostname: row.try_get("hostname")?,
        tailscale_ip: row.try_get("tailscale_ip")?,
        os: row.try_get("os")?,
        arch: row.try_get("arch")?,
        cpu_cores: row.try_get("cpu_cores")?,
        cpu_load_1m: row.try_get("cpu_load_1m")?,
        mem_total_mb: row.try_get("mem_total_mb")?,
        mem_free_mb: row.try_get("mem_free_mb")?,
        on_ac_power: row.try_get("on_ac_power")?,
        user_idle_secs: row.try_get("user_idle_secs")?,
        installed_runners: installed_runners.0,
        tags: tags.0,
        max_concurrency: row.try_get("max_concurrency")?,
        active_jobs: row.try_get("active_jobs")?,
        idle_eligible: row.try_get("idle_eligible")?,
        status: row.try_get("status")?,
        last_heartbeat: row.try_get("last_heartbeat")?,
    })
}

fn row_to_job(row: &PgRow) -> Result<Job, sqlx::Error> {
    let constraints: Json<JobConstraints> = row.try_get("constraints")?;
    Ok(Job {
        id: row.try_get("id")?,
        name: row.try_get("name")?,
        runner: row.try_get("runner")?,
        prompt: row.try_get("prompt")?,
        repo_url: row.try_get("repo_url")?,
        base_branch: row.try_get("base_branch")?,
        push_branch: row.try_get("push_branch")?,
        use_nix_shell: row.try_get("use_nix_shell")?,
        constraints: constraints.0,
        priority: row.try_get("priority")?,
        status: row.try_get("status")?,
        assigned_node_id: row.try_get("assigned_node_id")?,
        exit_code: row.try_get("exit_code")?,
        result_summary: row.try_get("result_summary")?,
        idempotency_key: row.try_get("idempotency_key")?,
        created_at: row.try_get("created_at")?,
        started_at: row.try_get("started_at")?,
        finished_at: row.try_get("finished_at")?,
    })
}

fn row_to_log(row: &PgRow) -> Result<LogEntry, sqlx::Error> {
    Ok(LogEntry {
        seq: row.try_get("seq")?,
        job_id: row.try_get("job_id")?,
        stream: row.try_get("stream")?,
        line: row.try_get("line")?,
        created_at: row.try_get("created_at")?,
    })
}

fn row_to_secret(row: &PgRow) -> Result<EncryptedSecret, sqlx::Error> {
    Ok(EncryptedSecret {
        name: row.try_get("name")?,
        kind: row.try_get("kind")?,
        target_path: row.try_get("target_path")?,
        ciphertext: row.try_get("ciphertext")?,
        nonce: row.try_get("nonce")?,
        updated_at: row.try_get("updated_at")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrations_include_idempotency_column() {
        let stmts = migration_statements();
        assert!(
            stmts.iter().any(|s| s.contains("CREATE TABLE IF NOT EXISTS jobs")),
            "001_init.sql should be included"
        );
        assert!(
            stmts
                .iter()
                .any(|s| s.contains("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS idempotency_key TEXT UNIQUE")),
            "002_idempotency.sql should be included"
        );
    }

    #[test]
    fn normalize_idempotency_key_trims_and_filters_empty() {
        assert_eq!(normalize_idempotency_key(None), None);
        assert_eq!(normalize_idempotency_key(Some("")), None);
        assert_eq!(normalize_idempotency_key(Some("   \t\n  ")), None);
        assert_eq!(
            normalize_idempotency_key(Some("  job-key-42  ")),
            Some("job-key-42".to_string())
        );
    }

    #[test]
    fn orphan_reaping_query_marks_running_jobs_failed() {
        assert_eq!(
            ORPHAN_JOB_RESULT_SUMMARY,
            "Worker node went offline unexpectedly"
        );
        assert!(MARK_STALE_NODES_AND_REAP_SQL.contains("UPDATE nodes"));
        assert!(MARK_STALE_NODES_AND_REAP_SQL.contains("SET status = 'offline', active_jobs = 0"));
        assert!(MARK_STALE_NODES_AND_REAP_SQL.contains("UPDATE jobs"));
        assert!(MARK_STALE_NODES_AND_REAP_SQL.contains("status = 'failed'"));
        assert!(MARK_STALE_NODES_AND_REAP_SQL.contains("finished_at = NOW()"));
        assert!(MARK_STALE_NODES_AND_REAP_SQL.contains("result_summary = $2"));
        assert!(MARK_STALE_NODES_AND_REAP_SQL.contains("WHERE status = 'running'"));
        assert!(MARK_STALE_NODES_AND_REAP_SQL.contains("assigned_node_id IN (SELECT id FROM offlined_nodes)"));
    }
}
