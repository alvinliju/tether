use chrono::Utc;
use uuid::Uuid;

use crate::types::{Job, NodeInfo};

const CLOUD_DEFER_THRESHOLD: f64 = 15.0;
const FALLBACK_WAIT_SECS: i64 = 15;

pub fn is_node_eligible(node: &NodeInfo, job: &Job) -> bool {
    if !node.status.eq_ignore_ascii_case("online") {
        return false;
    }

    if node.active_jobs >= node.max_concurrency {
        return false;
    }

    if !node.idle_eligible && !job.constraints.allow_busy_fallback {
        return false;
    }

    if !node
        .installed_runners
        .iter()
        .any(|r| r.eq_ignore_ascii_case(&job.runner))
    {
        return false;
    }

    if let Some(ref req_os) = job.constraints.os {
        if !node.os.eq_ignore_ascii_case(req_os) {
            return false;
        }
    }

    if let Some(ref req_arch) = job.constraints.arch {
        if !node.arch.eq_ignore_ascii_case(req_arch) {
            return false;
        }
    }

    for req_tag in &job.constraints.required_tags {
        if !node.tags.iter().any(|t| t.eq_ignore_ascii_case(req_tag)) {
            return false;
        }
    }

    if let Some(min_mem) = job.constraints.min_mem_free_mb {
        if node.mem_free_mb < min_mem {
            return false;
        }
    }

    true
}

pub fn score_node(node: &NodeInfo, job: &Job) -> f64 {
    let mut score = 0.0;

    if job.constraints.prefer_node_id.as_deref() == Some(node.id.as_str()) {
        score += 50.0;
    }

    let is_cloud = node.tags.iter().any(|t| {
        let lower = t.to_ascii_lowercase();
        lower == "cloud" || lower == "hetzner"
    });
    if !is_cloud {
        score += 25.0;
    }

    if node.on_ac_power {
        score += 10.0;
    }

    let cores = node.cpu_cores.max(1) as f64;
    let normalized_load = (node.cpu_load_1m / cores).clamp(0.0, 1.0);
    score += (1.0 - normalized_load) * 20.0;

    if node.mem_total_mb > 0 {
        let mem_ratio = (node.mem_free_mb.max(0) as f64 / node.mem_total_mb as f64).clamp(0.0, 1.0);
        score += mem_ratio * 15.0;
    }

    let idle_bonus = (node.user_idle_secs.max(0) as f64 / 600.0).clamp(0.0, 1.0) * 10.0;
    score += idle_bonus;

    score -= (node.active_jobs.max(0) as f64) * 5.0;

    score
}

pub fn pick_job_for_node(
    node: &NodeInfo,
    queued_jobs: &[Job],
    all_nodes: &[NodeInfo],
) -> Option<Uuid> {
    let now = Utc::now();

    for job in queued_jobs {
        if !is_node_eligible(node, job) {
            continue;
        }

        let my_score = score_node(node, job);
        let wait_secs = (now - job.created_at).num_seconds();

        if wait_secs <= FALLBACK_WAIT_SECS {
            let better_peer_available = all_nodes.iter().any(|other| {
                other.id != node.id
                    && is_node_eligible(other, job)
                    && score_node(other, job) > my_score + CLOUD_DEFER_THRESHOLD
            });
            if better_peer_available {
                continue;
            }
        }

        return Some(job.id);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::JobConstraints;
    use chrono::Duration;

    fn make_node(id: &str) -> NodeInfo {
        NodeInfo {
            id: id.to_string(),
            hostname: id.to_string(),
            tailscale_ip: "100.64.0.1".to_string(),
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            cpu_cores: 8,
            cpu_load_1m: 1.0,
            mem_total_mb: 32768,
            mem_free_mb: 16384,
            on_ac_power: true,
            user_idle_secs: 600,
            installed_runners: vec!["agy".into(), "codex".into(), "shell".into()],
            tags: vec!["home".into(), "mac".into()],
            max_concurrency: 2,
            active_jobs: 0,
            idle_eligible: true,
            status: "online".to_string(),
            last_heartbeat: Utc::now(),
        }
    }

    fn make_job() -> Job {
        Job {
            id: Uuid::new_v4(),
            name: "test-job".to_string(),
            runner: "codex".to_string(),
            prompt: "run tests".to_string(),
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
            idempotency_key: None,
            created_at: Utc::now(),
            started_at: None,
            finished_at: None,
        }
    }

    #[test]
    fn test_constraint_filtering() {
        let mut node = make_node("mac-studio");
        let mut job = make_job();

        assert!(is_node_eligible(&node, &job));

        // Offline node is ineligible.
        node.status = "offline".to_string();
        assert!(!is_node_eligible(&node, &job));
        node.status = "online".to_string();

        // Concurrency full.
        node.active_jobs = node.max_concurrency;
        assert!(!is_node_eligible(&node, &job));
        node.active_jobs = 0;

        // Busy node needs allow_busy_fallback.
        node.idle_eligible = false;
        assert!(!is_node_eligible(&node, &job));
        job.constraints.allow_busy_fallback = true;
        assert!(is_node_eligible(&node, &job));
        node.idle_eligible = true;
        job.constraints.allow_busy_fallback = false;

        // Runner matching (case-insensitive).
        job.runner = "CODEX".to_string();
        assert!(is_node_eligible(&node, &job));
        job.runner = "grok".to_string();
        assert!(!is_node_eligible(&node, &job));
        job.runner = "codex".to_string();

        // OS & arch constraints.
        job.constraints.os = Some("linux".to_string());
        assert!(!is_node_eligible(&node, &job));
        job.constraints.os = Some("MACOS".to_string());
        assert!(is_node_eligible(&node, &job));

        job.constraints.arch = Some("x86_64".to_string());
        assert!(!is_node_eligible(&node, &job));
        job.constraints.arch = Some("aarch64".to_string());
        assert!(is_node_eligible(&node, &job));

        // Required tags.
        job.constraints.required_tags = vec!["gpu".to_string()];
        assert!(!is_node_eligible(&node, &job));
        job.constraints.required_tags = vec!["home".to_string()];
        assert!(is_node_eligible(&node, &job));

        // Minimum free memory.
        job.constraints.min_mem_free_mb = Some(20000);
        assert!(!is_node_eligible(&node, &job));
        job.constraints.min_mem_free_mb = Some(16384);
        assert!(is_node_eligible(&node, &job));
    }

    #[test]
    fn test_home_vs_hetzner_preference() {
        let home_mac = make_node("home-mac");
        let mut hetzner = make_node("hetzner-vps");
        hetzner.os = "linux".to_string();
        hetzner.arch = "x86_64".to_string();
        hetzner.tags = vec!["hetzner".into(), "cloud".into()];

        let job = make_job();
        let home_score = score_node(&home_mac, &job);
        let hetzner_score = score_node(&hetzner, &job);

        assert!(
            home_score - hetzner_score >= 25.0,
            "expected home device ({home_score}) to outscore hetzner ({hetzner_score}) by at least 25"
        );

        let all_nodes = vec![home_mac.clone(), hetzner.clone()];
        let jobs = vec![job.clone()];

        // Fresh job: Hetzner should defer to the eligible idle home Mac.
        assert_eq!(pick_job_for_node(&hetzner, &jobs, &all_nodes), None);
        // Home Mac claims it immediately.
        assert_eq!(pick_job_for_node(&home_mac, &jobs, &all_nodes), Some(job.id));
    }

    #[test]
    fn test_ac_power_and_load_scoring() {
        let job = make_job();

        let mut plugged_idle = make_node("mac-plugged");
        plugged_idle.on_ac_power = true;
        plugged_idle.cpu_load_1m = 0.5;
        plugged_idle.user_idle_secs = 600;

        let mut battery_busy = make_node("mac-battery");
        battery_busy.on_ac_power = false;
        battery_busy.cpu_load_1m = 7.0;
        battery_busy.user_idle_secs = 0;

        assert!(score_node(&plugged_idle, &job) > score_node(&battery_busy, &job) + 25.0);
    }

    #[test]
    fn test_prefer_node_id_bonus() {
        let mut job = make_job();
        job.constraints.prefer_node_id = Some("hetzner-vps".to_string());

        let home_mac = make_node("home-mac");
        let mut hetzner = make_node("hetzner-vps");
        hetzner.tags = vec!["hetzner".into()];

        assert!(score_node(&hetzner, &job) > score_node(&home_mac, &job));
        let all_nodes = vec![home_mac, hetzner.clone()];
        assert_eq!(
            pick_job_for_node(&hetzner, &[job.clone()], &all_nodes),
            Some(job.id)
        );
    }

    #[test]
    fn test_fallback_after_wait() {
        let home_mac = make_node("home-mac");
        let mut hetzner = make_node("hetzner-vps");
        hetzner.tags = vec!["hetzner".into(), "cloud".into()];

        let mut old_job = make_job();
        old_job.created_at = Utc::now() - Duration::seconds(20);

        let all_nodes = vec![home_mac, hetzner.clone()];
        // After > 15s wait, Hetzner fallback is allowed to pick up the job.
        assert_eq!(
            pick_job_for_node(&hetzner, &[old_job.clone()], &all_nodes),
            Some(old_job.id)
        );
    }
}
