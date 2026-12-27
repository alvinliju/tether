use std::collections::HashMap;
use std::net::Ipv4Addr;

use serde::Deserialize;
use tokio::process::Command;

use crate::types::TailscalePeer;

#[derive(Debug, Clone)]
pub struct HostMetrics {
    pub os: String,
    pub arch: String,
    pub cpu_cores: i32,
    pub cpu_load_1m: f64,
    pub mem_total_mb: i64,
    pub mem_free_mb: i64,
    pub on_ac_power: bool,
    pub user_idle_secs: i64,
    pub installed_runners: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct TsStatusRaw {
    #[serde(rename = "Self")]
    self_node: Option<TsPeerRaw>,
    #[serde(rename = "Peer", default)]
    peers: Option<HashMap<String, TsPeerRaw>>,
}

#[derive(Debug, Deserialize)]
struct TsPeerRaw {
    #[serde(rename = "HostName", default)]
    hostname: String,
    #[serde(rename = "DNSName", default)]
    dns_name: String,
    #[serde(rename = "TailscaleIPs", default)]
    tailscale_ips: Option<Vec<String>>,
    #[serde(rename = "OS", default)]
    os: String,
    #[serde(rename = "Online", default)]
    online: bool,
}

fn first_ipv4(ips: Option<&[String]>) -> String {
    let Some(list) = ips else {
        return String::new();
    };
    if let Some(v4) = list.iter().find(|ip| ip.parse::<Ipv4Addr>().is_ok()) {
        return v4.clone();
    }
    list.first().cloned().unwrap_or_default()
}

fn raw_to_peer(raw: &TsPeerRaw) -> TailscalePeer {
    TailscalePeer {
        hostname: raw.hostname.clone(),
        dns_name: raw.dns_name.trim_end_matches('.').to_string(),
        tailscale_ip: first_ipv4(raw.tailscale_ips.as_deref()),
        os: raw.os.clone(),
        online: raw.online,
    }
}

pub(crate) fn parse_tailscale_status(json: &str) -> (Option<TailscalePeer>, Vec<TailscalePeer>) {
    let Ok(parsed) = serde_json::from_str::<TsStatusRaw>(json) else {
        return (None, Vec::new());
    };

    let mut peers = Vec::new();
    let self_peer = parsed.self_node.as_ref().map(raw_to_peer);
    if let Some(ref me) = self_peer {
        peers.push(me.clone());
    }

    if let Some(map) = parsed.peers {
        let mut remote: Vec<TailscalePeer> = map.values().map(raw_to_peer).collect();
        remote.sort_by(|a, b| {
            a.hostname
                .cmp(&b.hostname)
                .then_with(|| a.tailscale_ip.cmp(&b.tailscale_ip))
        });
        peers.extend(remote);
    }

    (self_peer, peers)
}

async fn run_cmd_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().await.ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

pub async fn discover_tailscale_peers() -> Vec<TailscalePeer> {
    let Some(stdout) = run_cmd_stdout("tailscale", &["status", "--json"]).await else {
        return Vec::new();
    };
    let (_, peers) = parse_tailscale_status(&stdout);
    peers
}

async fn system_hostname() -> String {
    if let Some(out) = run_cmd_stdout("hostname", &[]).await {
        let trimmed = out.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    std::env::var("HOSTNAME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

pub async fn local_tailscale_identity() -> (String, String) {
    if let Some(stdout) = run_cmd_stdout("tailscale", &["status", "--json"]).await {
        let (self_peer, _) = parse_tailscale_status(&stdout);
        if let Some(me) = self_peer {
            let host = if me.hostname.trim().is_empty() {
                system_hostname().await
            } else {
                me.hostname
            };
            return (host, me.tailscale_ip);
        }
    }
    (system_hostname().await, String::new())
}

pub(crate) fn parse_macos_loadavg(output: &str) -> f64 {
    output
        .trim()
        .trim_matches(|c| c == '{' || c == '}')
        .split_whitespace()
        .next()
        .and_then(|tok| tok.parse::<f64>().ok())
        .unwrap_or(0.0)
}

pub(crate) fn parse_linux_loadavg(output: &str) -> f64 {
    output
        .split_whitespace()
        .next()
        .and_then(|tok| tok.parse::<f64>().ok())
        .unwrap_or(0.0)
}

pub(crate) fn parse_proc_meminfo(content: &str) -> (i64, i64) {
    let mut mem_total_kb: Option<i64> = None;
    let mut mem_available_kb: Option<i64> = None;
    let mut mem_free_kb: Option<i64> = None;

    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let value = rest
            .split_whitespace()
            .next()
            .and_then(|v| v.parse::<i64>().ok());
        let Some(kb) = value else {
            continue;
        };
        match key.trim() {
            "MemTotal" => mem_total_kb = Some(kb),
            "MemAvailable" => mem_available_kb = Some(kb),
            "MemFree" => mem_free_kb = Some(kb),
            _ => {}
        }
    }

    let total_mb = mem_total_kb.unwrap_or(0) / 1024;
    let free_mb = mem_available_kb.or(mem_free_kb).unwrap_or(0) / 1024;
    (total_mb, free_mb)
}

pub(crate) fn parse_macos_vm_stat_free_mb(vm_stat_output: &str) -> i64 {
    let mut page_size: i64 = 4096;
    let mut free_pages: i64 = 0;

    for line in vm_stat_output.lines() {
        if let Some(idx) = line.find("page size of ") {
            let after = &line[idx + "page size of ".len()..];
            if let Some(num_str) = after.split_whitespace().next() {
                if let Ok(ps) = num_str.parse::<i64>() {
                    if ps > 0 {
                        page_size = ps;
                    }
                }
            }
            continue;
        }
        if let Some((key, val)) = line.split_once(':') {
            let k = key.trim();
            if matches!(
                k,
                "Pages free" | "Pages inactive" | "Pages speculative" | "Pages purgeable"
            ) {
                let digits = val.trim().trim_end_matches('.');
                if let Ok(pages) = digits.parse::<i64>() {
                    free_pages += pages;
                }
            }
        }
    }

    (free_pages.saturating_mul(page_size)) / (1024 * 1024)
}

pub(crate) fn parse_pmset_ac_power(output: &str) -> bool {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.contains("AC Power") {
        return true;
    }
    if trimmed.contains("Battery Power") {
        return false;
    }
    true
}

pub(crate) fn parse_ioreg_idle_secs(output: &str) -> i64 {
    for line in output.lines() {
        if line.contains("HIDIdleTime") {
            if let Some((_, rhs)) = line.split_once('=') {
                if let Ok(nanos) = rhs.trim().parse::<u64>() {
                    return (nanos / 1_000_000_000) as i64;
                }
            }
        }
    }
    0
}

async fn probe_cpu_load_1m() -> f64 {
    if cfg!(target_os = "macos") {
        if let Some(out) = run_cmd_stdout("sysctl", &["-n", "vm.loadavg"]).await {
            return parse_macos_loadavg(&out);
        }
        0.0
    } else if cfg!(target_os = "linux") {
        if let Ok(content) = tokio::fs::read_to_string("/proc/loadavg").await {
            return parse_linux_loadavg(&content);
        }
        0.0
    } else {
        0.0
    }
}

async fn probe_memory_mb() -> (i64, i64) {
    if cfg!(target_os = "macos") {
        let total_mb = run_cmd_stdout("sysctl", &["-n", "hw.memsize"])
            .await
            .and_then(|s| s.trim().parse::<i64>().ok())
            .map(|bytes| bytes / (1024 * 1024))
            .unwrap_or(0);
        let free_mb = run_cmd_stdout("vm_stat", &[])
            .await
            .map(|s| parse_macos_vm_stat_free_mb(&s))
            .unwrap_or(0);
        (total_mb, free_mb)
    } else if cfg!(target_os = "linux") {
        if let Ok(content) = tokio::fs::read_to_string("/proc/meminfo").await {
            return parse_proc_meminfo(&content);
        }
        (0, 0)
    } else {
        (0, 0)
    }
}

async fn probe_ac_power() -> bool {
    if cfg!(target_os = "macos") {
        if let Some(out) = run_cmd_stdout("pmset", &["-g", "batt"]).await {
            return parse_pmset_ac_power(&out);
        }
        true
    } else if cfg!(target_os = "linux") {
        let Ok(mut entries) = tokio::fs::read_dir("/sys/class/power_supply").await else {
            return true;
        };
        let mut saw_online_file = false;
        let mut any_online = false;
        while let Ok(Some(entry)) = entries.next_entry().await {
            let online_path = entry.path().join("online");
            if let Ok(content) = tokio::fs::read_to_string(&online_path).await {
                saw_online_file = true;
                if content.trim() == "1" {
                    any_online = true;
                }
            }
        }
        if !saw_online_file {
            true
        } else {
            any_online
        }
    } else {
        true
    }
}

async fn probe_user_idle_secs() -> i64 {
    if cfg!(target_os = "macos") {
        if let Some(out) = run_cmd_stdout("ioreg", &["-c", "IOHIDSystem"]).await {
            return parse_ioreg_idle_secs(&out);
        }
        0
    } else {
        3600
    }
}

async fn probe_installed_runners() -> Vec<String> {
    let mut runners = vec!["shell".to_string()];
    for candidate in ["agy", "grok", "codex"] {
        if let Ok(status) = Command::new("which").arg(candidate).status().await {
            if status.success() {
                runners.push(candidate.to_string());
            }
        }
    }
    runners
}

pub async fn probe_host() -> HostMetrics {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(1);

    let (cpu_load_1m, (mem_total_mb, mem_free_mb), on_ac_power, user_idle_secs, installed_runners) =
        tokio::join!(
            probe_cpu_load_1m(),
            probe_memory_mb(),
            probe_ac_power(),
            probe_user_idle_secs(),
            probe_installed_runners(),
        );

    HostMetrics {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_cores,
        cpu_load_1m,
        mem_total_mb,
        mem_free_mb,
        on_ac_power,
        user_idle_secs,
        installed_runners,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_tailscale_status_json() {
        let sample = r#"{
            "Self": {
                "HostName": "studio-mac",
                "DNSName": "studio-mac.tailnet.ts.net.",
                "TailscaleIPs": ["fd7a:115c:a1e0::1", "100.64.0.10"],
                "OS": "macOS",
                "Online": true
            },
            "Peer": {
                "nodekey:bbb": {
                    "HostName": "worker-b",
                    "DNSName": "worker-b.tailnet.ts.net.",
                    "TailscaleIPs": ["100.64.0.22"],
                    "OS": "linux",
                    "Online": false
                },
                "nodekey:aaa": {
                    "HostName": "worker-a",
                    "DNSName": "worker-a.tailnet.ts.net.",
                    "TailscaleIPs": ["100.64.0.21", "fd7a:115c:a1e0::21"],
                    "OS": "linux",
                    "Online": true
                }
            }
        }"#;

        let (self_peer, peers) = parse_tailscale_status(sample);
        let me = self_peer.expect("self peer should be parsed");
        assert_eq!(me.hostname, "studio-mac");
        assert_eq!(me.dns_name, "studio-mac.tailnet.ts.net");
        assert_eq!(me.tailscale_ip, "100.64.0.10");
        assert_eq!(me.os, "macOS");
        assert!(me.online);

        assert_eq!(peers.len(), 3);
        assert_eq!(peers[0].hostname, "studio-mac");
        assert_eq!(peers[1].hostname, "worker-a");
        assert_eq!(peers[1].tailscale_ip, "100.64.0.21");
        assert!(peers[1].online);
        assert_eq!(peers[2].hostname, "worker-b");
        assert!(!peers[2].online);
    }

    #[test]
    fn test_parse_tailscale_status_invalid_and_empty_peers() {
        let (self_none, peers_empty) = parse_tailscale_status("not json");
        assert!(self_none.is_none());
        assert!(peers_empty.is_empty());

        let (self_only, peers) = parse_tailscale_status(
            r#"{"Self":{"HostName":"solo","DNSName":"solo.ts.net.","TailscaleIPs":["100.64.0.1"],"OS":"linux","Online":true},"Peer":null}"#,
        );
        assert_eq!(self_only.unwrap().tailscale_ip, "100.64.0.1");
        assert_eq!(peers.len(), 1);
    }

    #[test]
    fn test_parse_macos_loadavg() {
        assert!((parse_macos_loadavg("{ 1.23 1.10 0.98 }\n") - 1.23).abs() < 1e-6);
        assert!((parse_macos_loadavg("{ 0.05 0.12 0.20 }") - 0.05).abs() < 1e-6);
        assert_eq!(parse_macos_loadavg(""), 0.0);
    }

    #[test]
    fn test_parse_proc_meminfo() {
        let meminfo = "\
MemTotal:       16384000 kB
MemFree:         2048000 kB
MemAvailable:    8192000 kB
Buffers:          512000 kB
";
        assert_eq!(parse_proc_meminfo(meminfo), (16000, 8000));

        let fallback = "\
MemTotal:       4096000 kB
MemFree:        1024000 kB
";
        assert_eq!(parse_proc_meminfo(fallback), (4000, 1000));
    }

    #[test]
    fn test_parse_pmset_ac_power() {
        let ac = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1234)\t100%; charged; 0:00 remaining\n";
        assert!(parse_pmset_ac_power(ac));

        let batt = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1234)\t84%; discharging; 5:12 remaining\n";
        assert!(!parse_pmset_ac_power(batt));

        let desktop = "Now drawing from 'AC Power'\n";
        assert!(parse_pmset_ac_power(desktop));

        assert!(parse_pmset_ac_power(""));
    }

    #[test]
    fn test_parse_macos_vm_stat_and_ioreg() {
        let vm = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               1024.
Pages active:                             5000.
Pages inactive:                           2048.
Pages speculative:                         512.
Pages purgeable:                           512.
";
        // (1024 + 2048 + 512 + 512) * 16384 / (1024 * 1024) = 4096 * 16384 / 1048576 = 64 MB
        assert_eq!(parse_macos_vm_stat_free_mb(vm), 64);

        let ioreg = "    | |   \"HIDIdleTime\" = 45000000000\n";
        assert_eq!(parse_ioreg_idle_secs(ioreg), 45);
    }
}
