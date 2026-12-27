use futures::StreamExt;
use reqwest::Method;
use uuid::Uuid;

use crate::types::{Job, LogEntry, NodeInfo, SubmitJobRequest, TailscalePeer};

pub type CliError = Box<dyn std::error::Error + Send + Sync>;

pub struct Client {
    base_url: String,
    token: Option<String>,
    http: reqwest::Client,
}

impl Client {
    pub fn new(base_url: String, token: Option<String>) -> Self {
        let base_url = base_url.trim_end_matches('/').to_string();
        let token = token.and_then(|t| {
            let trimmed = t.trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        });
        Self {
            base_url,
            token,
            http: reqwest::Client::new(),
        }
    }

    fn request(&self, method: Method, path: &str) -> reqwest::RequestBuilder {
        let url = format!("{}{}", self.base_url, path);
        let req = self.http.request(method, url);
        if let Some(ref token) = self.token {
            req.bearer_auth(token)
        } else {
            req
        }
    }

    async fn check_response(resp: reqwest::Response) -> Result<reqwest::Response, CliError> {
        if resp.status().is_success() {
            Ok(resp)
        } else {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            let msg = body.trim();
            if msg.is_empty() {
                Err(format!("request failed with HTTP {status}").into())
            } else {
                Err(format!("request failed with HTTP {status}: {msg}").into())
            }
        }
    }

    pub async fn cmd_nodes(&self) -> Result<(), CliError> {
        let resp = Self::check_response(self.request(Method::GET, "/v1/nodes").send().await?).await?;
        let nodes: Vec<NodeInfo> = resp.json().await?;

        let headers = [
            "ID",
            "HOSTNAME",
            "TAILSCALE IP",
            "OS/ARCH",
            "LOAD",
            "FREE RAM",
            "PWR",
            "RUNNERS",
            "IDLE",
            "STATE",
        ];

        if nodes.is_empty() {
            println!("No Tether agents registered.");
        } else {
            let rows: Vec<Vec<String>> = nodes
                .iter()
                .map(|n| {
                    let ts_ip = if n.tailscale_ip.is_empty() {
                        "-".to_string()
                    } else {
                        n.tailscale_ip.clone()
                    };
                    let os_arch = format!("{}/{}", n.os, n.arch);
                    let load = format!("{:.2}/{}c", n.cpu_load_1m, n.cpu_cores);
                    let free_ram = format!("{}/{}MB", n.mem_free_mb, n.mem_total_mb);
                    let pwr = if n.on_ac_power { "AC" } else { "BAT" }.to_string();
                    let runners = if n.installed_runners.is_empty() {
                        "-".to_string()
                    } else {
                        n.installed_runners.join(",")
                    };
                    let idle = format!(
                        "{} ({})",
                        if n.idle_eligible { "yes" } else { "no" },
                        format_duration(n.user_idle_secs)
                    );
                    let state = format!("{} ({}/{})", n.status, n.active_jobs, n.max_concurrency);

                    vec![
                        n.id.clone(),
                        n.hostname.clone(),
                        ts_ip,
                        os_arch,
                        load,
                        free_ram,
                        pwr,
                        runners,
                        idle,
                        state,
                    ]
                })
                .collect();

            print_table(&headers, &rows);
        }

        // Fetch Tailscale peers and list online peers not yet running tether agent.
        if let Ok(peer_resp) = self.request(Method::GET, "/v1/tailscale/peers").send().await {
            if peer_resp.status().is_success() {
                if let Ok(peers) = peer_resp.json::<Vec<TailscalePeer>>().await {
                    let unmanaged: Vec<&TailscalePeer> = peers
                        .iter()
                        .filter(|p| p.online)
                        .filter(|p| {
                            !nodes.iter().any(|n| {
                                (!p.tailscale_ip.is_empty() && n.tailscale_ip == p.tailscale_ip)
                                    || (!p.hostname.is_empty()
                                        && n.hostname.eq_ignore_ascii_case(&p.hostname))
                            })
                        })
                        .collect();

                    if !unmanaged.is_empty() {
                        println!();
                        println!("Online Tailscale peers without tether agent:");
                        let peer_headers = ["HOSTNAME", "TAILSCALE IP", "OS", "DNS NAME"];
                        let peer_rows: Vec<Vec<String>> = unmanaged
                            .into_iter()
                            .map(|p| {
                                vec![
                                    p.hostname.clone(),
                                    if p.tailscale_ip.is_empty() {
                                        "-".to_string()
                                    } else {
                                        p.tailscale_ip.clone()
                                    },
                                    if p.os.is_empty() {
                                        "-".to_string()
                                    } else {
                                        p.os.clone()
                                    },
                                    if p.dns_name.is_empty() {
                                        "-".to_string()
                                    } else {
                                        p.dns_name.clone()
                                    },
                                ]
                            })
                            .collect();
                        print_table(&peer_headers, &peer_rows);
                    }
                }
            }
        }

        Ok(())
    }

    pub async fn cmd_jobs(&self) -> Result<(), CliError> {
        let resp = Self::check_response(self.request(Method::GET, "/v1/jobs").send().await?).await?;
        let jobs: Vec<Job> = resp.json().await?;

        if jobs.is_empty() {
            println!("No jobs found.");
            return Ok(());
        }

        let headers = ["ID", "NAME", "RUNNER", "STATUS", "NODE", "BRANCH"];
        let rows: Vec<Vec<String>> = jobs
            .iter()
            .map(|j| {
                let status = match (j.status.as_str(), j.exit_code) {
                    ("failed", Some(code)) => format!("failed ({code})"),
                    _ => j.status.clone(),
                };
                let node = j
                    .assigned_node_id
                    .clone()
                    .unwrap_or_else(|| "-".to_string());
                let branch = j
                    .push_branch
                    .clone()
                    .or_else(|| j.base_branch.clone())
                    .unwrap_or_else(|| "-".to_string());

                vec![
                    j.id.to_string(),
                    j.name.clone(),
                    j.runner.clone(),
                    status,
                    node,
                    branch,
                ]
            })
            .collect();

        print_table(&headers, &rows);
        Ok(())
    }

    pub async fn cmd_submit(&self, req: SubmitJobRequest, follow: bool) -> Result<(), CliError> {
        let resp = Self::check_response(
            self.request(Method::POST, "/v1/jobs")
                .json(&req)
                .send()
                .await?,
        )
        .await?;
        let job: Job = resp.json().await?;

        println!("Submitted job {}", job.id);
        println!("  name:   {}", job.name);
        println!("  runner: {}", job.runner);
        println!("  status: {}", job.status);

        if follow {
            println!();
            self.cmd_logs(job.id, true).await?;
        }

        Ok(())
    }

    pub async fn cmd_logs(&self, job_id: Uuid, follow: bool) -> Result<(), CliError> {
        if !follow {
            let path = format!("/v1/jobs/{job_id}/logs?since=0");
            let resp = Self::check_response(self.request(Method::GET, &path).send().await?).await?;
            let entries: Vec<LogEntry> = resp.json().await?;
            for entry in entries {
                print_log_entry(&entry);
            }
            return Ok(());
        }

        let path = format!("/v1/jobs/{job_id}/logs/stream");
        let resp = Self::check_response(
            self.request(Method::GET, &path)
                .header(reqwest::header::ACCEPT, "text/event-stream")
                .send()
                .await?,
        )
        .await?;

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();

        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            let text = String::from_utf8_lossy(&bytes);
            buf.push_str(&text);

            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);
                handle_sse_line(&line);
            }
        }

        let trailing = buf.trim_end_matches('\r');
        if !trailing.is_empty() {
            handle_sse_line(trailing);
        }

        Ok(())
    }

    pub async fn cmd_cancel(&self, job_id: Uuid) -> Result<(), CliError> {
        let path = format!("/v1/jobs/{job_id}/cancel");
        let resp = Self::check_response(self.request(Method::POST, &path).send().await?).await?;
        let body = resp.text().await.unwrap_or_default();

        if let Ok(job) = serde_json::from_str::<Job>(&body) {
            println!("Canceled job {} (status: {})", job.id, job.status);
        } else {
            println!("Canceled job {job_id}");
        }

        Ok(())
    }
}

fn handle_sse_line(line: &str) {
    let Some(rest) = line.strip_prefix("data:") else {
        return;
    };
    let payload = rest.trim();
    if payload.is_empty() {
        return;
    }
    if let Ok(entry) = serde_json::from_str::<LogEntry>(payload) {
        print_log_entry(&entry);
    }
}

fn print_log_entry(entry: &LogEntry) {
    let ts = entry.created_at.format("%H:%M:%S");
    if entry.stream.eq_ignore_ascii_case("stderr") {
        eprintln!("[{ts}] [stderr] {}", entry.line);
    } else {
        println!("[{ts}] [{}] {}", entry.stream, entry.line);
    }
}

fn format_duration(secs: i64) -> String {
    if secs < 0 {
        return "0s".to_string();
    }
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m{}s", secs / 60, secs % 60)
    } else {
        format!("{}h{}m", secs / 3600, (secs % 3600) / 60)
    }
}

fn print_table(headers: &[&str], rows: &[Vec<String>]) {
    let cols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|h| h.len()).collect();

    for row in rows {
        for (i, cell) in row.iter().enumerate().take(cols) {
            if cell.len() > widths[i] {
                widths[i] = cell.len();
            }
        }
    }

    let header_line: Vec<String> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| format!("{:<width$}", h, width = widths[i]))
        .collect();
    println!("{}", header_line.join(" | "));

    let sep_line: Vec<String> = widths.iter().map(|w| "-".repeat(*w)).collect();
    println!("{}", sep_line.join("-+-"));

    for row in rows {
        let formatted: Vec<String> = (0..cols)
            .map(|i| {
                let val = row.get(i).map(|s| s.as_str()).unwrap_or("");
                format!("{:<width$}", val, width = widths[i])
            })
            .collect();
        println!("{}", formatted.join(" | "));
    }
}
