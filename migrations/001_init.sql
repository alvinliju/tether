CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    hostname TEXT NOT NULL,
    tailscale_ip TEXT NOT NULL DEFAULT '',
    os TEXT NOT NULL,
    arch TEXT NOT NULL,
    cpu_cores INTEGER NOT NULL,
    cpu_load_1m DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mem_total_mb BIGINT NOT NULL DEFAULT 0,
    mem_free_mb BIGINT NOT NULL DEFAULT 0,
    on_ac_power BOOLEAN NOT NULL DEFAULT TRUE,
    user_idle_secs BIGINT NOT NULL DEFAULT 0,
    installed_runners JSONB NOT NULL DEFAULT '[]'::jsonb,
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    max_concurrency INTEGER NOT NULL DEFAULT 1,
    active_jobs INTEGER NOT NULL DEFAULT 0,
    idle_eligible BOOLEAN NOT NULL DEFAULT TRUE,
    status TEXT NOT NULL DEFAULT 'online',
    last_heartbeat TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS jobs (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    runner TEXT NOT NULL,
    prompt TEXT NOT NULL,
    repo_url TEXT,
    base_branch TEXT,
    push_branch TEXT,
    use_nix_shell BOOLEAN NOT NULL DEFAULT FALSE,
    constraints JSONB NOT NULL DEFAULT '{}'::jsonb,
    priority INTEGER NOT NULL DEFAULT 50,
    status TEXT NOT NULL DEFAULT 'queued',
    assigned_node_id TEXT REFERENCES nodes(id) ON DELETE SET NULL,
    exit_code INTEGER,
    result_summary TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_priority ON jobs (status, priority DESC, created_at ASC);

CREATE TABLE IF NOT EXISTS job_logs (
    seq BIGSERIAL PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    stream TEXT NOT NULL DEFAULT 'stdout',
    line TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_job_logs_job_seq ON job_logs (job_id, seq ASC);

CREATE TABLE IF NOT EXISTS secrets (
    name TEXT PRIMARY KEY,
    kind TEXT NOT NULL DEFAULT 'env',
    target_path TEXT,
    ciphertext TEXT NOT NULL,
    nonce TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
