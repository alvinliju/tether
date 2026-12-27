use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc::UnboundedSender;

use crate::types::Job;

#[derive(Debug, Clone)]
pub struct RunResult {
    pub exit_code: i32,
    pub summary: String,
}

fn fnv1a_hex(input: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in input.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn log_line(tx: &UnboundedSender<(String, String)>, stream: &str, line: impl Into<String>) {
    let _ = tx.send((stream.to_string(), line.into()));
}

async fn run_git(args: &[&str], cwd: Option<&Path>) -> Result<(i32, String, String), String> {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("GIT_TERMINAL_PROMPT", "0");
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let output = cmd
        .output()
        .await
        .map_err(|e| format!("failed to spawn git: {e}"))?;
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    Ok((code, stdout, stderr))
}

struct GitWorkspace {
    bare_dir: Option<PathBuf>,
    job_dir: PathBuf,
    push_branch: String,
}

async fn prepare_git_workspace(
    job: &Job,
    repo_url: &str,
    work_dir: &Path,
    log_tx: &UnboundedSender<(String, String)>,
) -> Result<GitWorkspace, String> {
    let repos_dir = work_dir.join("repos");
    let worktrees_dir = work_dir.join("worktrees");
    tokio::fs::create_dir_all(&repos_dir)
        .await
        .map_err(|e| format!("failed to create repos dir: {e}"))?;
    tokio::fs::create_dir_all(&worktrees_dir)
        .await
        .map_err(|e| format!("failed to create worktrees dir: {e}"))?;

    let bare_dir = repos_dir.join(format!("{}.git", fnv1a_hex(repo_url)));
    let job_dir = worktrees_dir.join(job.id.to_string());
    if job_dir.exists() {
        let _ = tokio::fs::remove_dir_all(&job_dir).await;
    }

    let push_branch = job
        .push_branch
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("tether/{}", job.id));

    let base_ref = job
        .base_branch
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let bare_dir_str = bare_dir.to_string_lossy().to_string();
    let job_dir_str = job_dir.to_string_lossy().to_string();

    let mut bare_ready = false;
    if !bare_dir.exists() {
        log_line(
            log_tx,
            "stdout",
            format!("[tether] cloning bare cache for {repo_url}"),
        );
        match run_git(&["clone", "--bare", repo_url, &bare_dir_str], None).await {
            Ok((0, _, _)) => bare_ready = true,
            Ok((code, _, err)) => {
                log_line(
                    log_tx,
                    "stderr",
                    format!("[tether] bare clone failed (exit {code}): {err}"),
                );
                let _ = tokio::fs::remove_dir_all(&bare_dir).await;
            }
            Err(e) => {
                log_line(log_tx, "stderr", format!("[tether] bare clone error: {e}"));
                let _ = tokio::fs::remove_dir_all(&bare_dir).await;
            }
        }
    } else {
        log_line(
            log_tx,
            "stdout",
            format!("[tether] fetching updates for {repo_url}"),
        );
        let _ = run_git(
            &["fetch", "origin", "+refs/heads/*:refs/heads/*", "--prune"],
            Some(&bare_dir),
        )
        .await;
        match run_git(&["fetch", "--all", "--prune"], Some(&bare_dir)).await {
            Ok((0, _, _)) => bare_ready = true,
            Ok((code, _, err)) => {
                log_line(
                    log_tx,
                    "stderr",
                    format!("[tether] bare fetch failed (exit {code}): {err}"),
                );
            }
            Err(e) => {
                log_line(log_tx, "stderr", format!("[tether] bare fetch error: {e}"));
            }
        }
    }

    if bare_ready {
        let mut worktree_ok = false;
        let candidate_refs: Vec<String> = match base_ref {
            Some(b) => vec![b.to_string(), format!("origin/{b}"), "HEAD".to_string()],
            None => vec!["HEAD".to_string()],
        };

        for candidate in &candidate_refs {
            match run_git(
                &["worktree", "add", "-B", &push_branch, &job_dir_str, candidate],
                Some(&bare_dir),
            )
            .await
            {
                Ok((0, _, _)) => {
                    worktree_ok = true;
                    break;
                }
                Ok((_, _, err)) => {
                    log_line(
                        log_tx,
                        "stderr",
                        format!("[tether] worktree add from '{candidate}' failed: {err}"),
                    );
                    let _ = tokio::fs::remove_dir_all(&job_dir).await;
                }
                Err(e) => {
                    log_line(log_tx, "stderr", format!("[tether] worktree add error: {e}"));
                }
            }
        }

        if worktree_ok {
            return Ok(GitWorkspace {
                bare_dir: Some(bare_dir),
                job_dir,
                push_branch,
            });
        }
    }

    // Fallback: shallow clone directly into job_dir
    log_line(
        log_tx,
        "stdout",
        format!("[tether] falling back to shallow clone for {repo_url}"),
    );
    if job_dir.exists() {
        let _ = tokio::fs::remove_dir_all(&job_dir).await;
    }

    let mut clone_args: Vec<&str> = vec!["clone", "--depth", "1"];
    if let Some(b) = base_ref {
        clone_args.push("-b");
        clone_args.push(b);
    }
    clone_args.push(repo_url);
    clone_args.push(&job_dir_str);

    match run_git(&clone_args, None).await {
        Ok((0, _, _)) => {
            if let Ok((code, _, err)) =
                run_git(&["checkout", "-B", &push_branch], Some(&job_dir)).await
            {
                if code != 0 {
                    log_line(
                        log_tx,
                        "stderr",
                        format!("[tether] warning: checkout -B {push_branch} failed: {err}"),
                    );
                }
            }
            Ok(GitWorkspace {
                bare_dir: None,
                job_dir,
                push_branch,
            })
        }
        Ok((code, _, err)) => Err(format!("git clone failed (exit {code}): {err}")),
        Err(e) => Err(e),
    }
}

async fn commit_and_push_if_dirty(
    ws: &GitWorkspace,
    job: &Job,
    log_tx: &UnboundedSender<(String, String)>,
) -> Option<String> {
    let status = match run_git(&["status", "--porcelain"], Some(&ws.job_dir)).await {
        Ok((0, out, _)) => out,
        Ok((code, _, err)) => {
            log_line(
                log_tx,
                "stderr",
                format!("[tether] warning: git status failed (exit {code}): {err}"),
            );
            return None;
        }
        Err(e) => {
            log_line(
                log_tx,
                "stderr",
                format!("[tether] warning: git status error: {e}"),
            );
            return None;
        }
    };

    if status.trim().is_empty() {
        return None;
    }

    if let Ok((code, _, err)) = run_git(&["add", "-A"], Some(&ws.job_dir)).await {
        if code != 0 {
            log_line(
                log_tx,
                "stderr",
                format!("[tether] warning: git add -A failed (exit {code}): {err}"),
            );
            return None;
        }
    }

    let commit_msg = format!("tether: {}", job.name);
    let committed = match run_git(&["commit", "-m", &commit_msg], Some(&ws.job_dir)).await {
        Ok((0, _, _)) => true,
        Ok(_) => {
            // Retry with fallback author identity if host has no git user.name/email configured
            matches!(
                run_git(
                    &[
                        "-c",
                        "user.name=Tether",
                        "-c",
                        "user.email=tether@localhost",
                        "commit",
                        "-m",
                        &commit_msg,
                    ],
                    Some(&ws.job_dir),
                )
                .await,
                Ok((0, _, _))
            )
        }
        Err(e) => {
            log_line(
                log_tx,
                "stderr",
                format!("[tether] warning: git commit error: {e}"),
            );
            false
        }
    };

    if !committed {
        log_line(
            log_tx,
            "stderr",
            "[tether] warning: git commit failed; skipping push",
        );
        return Some("git commit failed".to_string());
    }

    match run_git(&["push", "-u", "origin", &ws.push_branch], Some(&ws.job_dir)).await {
        Ok((0, _, _)) => {
            log_line(
                log_tx,
                "stdout",
                format!("[tether] pushed changes to origin/{}", ws.push_branch),
            );
            Some(format!("pushed to {}", ws.push_branch))
        }
        Ok((code, _, err)) => {
            log_line(
                log_tx,
                "stderr",
                format!(
                    "[tether] warning: git push to origin {} failed (exit {code}): {err}",
                    ws.push_branch
                ),
            );
            Some(format!("committed locally; push to {} failed", ws.push_branch))
        }
        Err(e) => {
            log_line(
                log_tx,
                "stderr",
                format!(
                    "[tether] warning: git push to origin {} error: {e}",
                    ws.push_branch
                ),
            );
            Some(format!("committed locally; push to {} failed", ws.push_branch))
        }
    }
}

async fn cleanup_git_workspace(ws: &GitWorkspace) {
    let job_dir_str = ws.job_dir.to_string_lossy().to_string();
    if let Some(ref bare_dir) = ws.bare_dir {
        let _ = run_git(
            &["worktree", "remove", "--force", &job_dir_str],
            Some(bare_dir),
        )
        .await;
        let _ = run_git(&["worktree", "prune"], Some(bare_dir)).await;
    }
    if ws.job_dir.exists() {
        let _ = tokio::fs::remove_dir_all(&ws.job_dir).await;
    }
}

fn build_override_args(template: &str, prompt: &str) -> Option<(String, Vec<String>)> {
    let tokens: Vec<String> = template
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();
    let (program, rest) = tokens.split_first()?;
    let mut replaced = false;
    let mut args = Vec::with_capacity(rest.len() + 1);
    for tok in rest {
        if tok.contains("{prompt}") {
            args.push(tok.replace("{prompt}", prompt));
            replaced = true;
        } else {
            args.push(tok.clone());
        }
    }
    if !replaced {
        args.push(prompt.to_string());
    }
    Some((program.clone(), args))
}

fn build_runner_command(job: &Job, job_dir: &Path) -> Result<(String, Vec<String>), String> {
    let (program, args) = match job.runner.trim().to_ascii_lowercase().as_str() {
        "shell" | "sh" | "bash" => (
            "bash".to_string(),
            vec!["-lc".to_string(), job.prompt.clone()],
        ),
        "codex" => {
            if let Ok(tpl) = std::env::var("TETHER_CODEX_CMD") {
                if !tpl.trim().is_empty() {
                    build_override_args(&tpl, &job.prompt)
                        .ok_or_else(|| "invalid TETHER_CODEX_CMD".to_string())?
                } else {
                    (
                        "codex".to_string(),
                        vec![
                            "exec".to_string(),
                            "--skip-git-repo-check".to_string(),
                            job.prompt.clone(),
                        ],
                    )
                }
            } else {
                (
                    "codex".to_string(),
                    vec![
                        "exec".to_string(),
                        "--skip-git-repo-check".to_string(),
                        job.prompt.clone(),
                    ],
                )
            }
        }
        "grok" => {
            if let Ok(tpl) = std::env::var("TETHER_GROK_CMD") {
                if !tpl.trim().is_empty() {
                    build_override_args(&tpl, &job.prompt)
                        .ok_or_else(|| "invalid TETHER_GROK_CMD".to_string())?
                } else {
                    ("grok".to_string(), vec!["-p".to_string(), job.prompt.clone()])
                }
            } else {
                ("grok".to_string(), vec!["-p".to_string(), job.prompt.clone()])
            }
        }
        "agy" => {
            if let Ok(tpl) = std::env::var("TETHER_AGY_CMD") {
                if !tpl.trim().is_empty() {
                    build_override_args(&tpl, &job.prompt)
                        .ok_or_else(|| "invalid TETHER_AGY_CMD".to_string())?
                } else {
                    ("agy".to_string(), vec!["-p".to_string(), job.prompt.clone()])
                }
            } else {
                ("agy".to_string(), vec!["-p".to_string(), job.prompt.clone()])
            }
        }
        other => return Err(format!("unsupported runner: {other}")),
    };

    if job.use_nix_shell && job_dir.join("flake.nix").exists() {
        let mut nix_args = vec![
            "develop".to_string(),
            "--command".to_string(),
            program,
        ];
        nix_args.extend(args);
        Ok(("nix".to_string(), nix_args))
    } else {
        Ok((program, args))
    }
}

pub async fn execute_job(
    job: &Job,
    work_dir: &Path,
    log_tx: UnboundedSender<(String, String)>,
    extra_envs: &HashMap<String, String>,
) -> RunResult {
    if let Err(e) = tokio::fs::create_dir_all(work_dir).await {
        let msg = format!("failed to create work_dir {}: {e}", work_dir.display());
        log_line(&log_tx, "stderr", format!("[tether] {msg}"));
        return RunResult {
            exit_code: 1,
            summary: msg,
        };
    }

    let repo_url = job
        .repo_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (git_ws, job_dir) = if let Some(url) = repo_url {
        match prepare_git_workspace(job, url, work_dir, &log_tx).await {
            Ok(ws) => {
                let dir = ws.job_dir.clone();
                (Some(ws), dir)
            }
            Err(e) => {
                let msg = format!("failed to prepare git workspace: {e}");
                log_line(&log_tx, "stderr", format!("[tether] {msg}"));
                return RunResult {
                    exit_code: 1,
                    summary: msg,
                };
            }
        }
    } else {
        let dir = work_dir.join("runs").join(job.id.to_string());
        if let Err(e) = tokio::fs::create_dir_all(&dir).await {
            let msg = format!("failed to create run dir {}: {e}", dir.display());
            log_line(&log_tx, "stderr", format!("[tether] {msg}"));
            return RunResult {
                exit_code: 1,
                summary: msg,
            };
        }
        (None, dir)
    };

    let (program, args) = match build_runner_command(job, &job_dir) {
        Ok(cmd) => cmd,
        Err(e) => {
            log_line(&log_tx, "stderr", format!("[tether] {e}"));
            if let Some(ref ws) = git_ws {
                cleanup_git_workspace(ws).await;
            }
            return RunResult {
                exit_code: 127,
                summary: e,
            };
        }
    };

    log_line(
        &log_tx,
        "stdout",
        format!(
            "[tether] starting runner '{}' in {}",
            job.runner,
            job_dir.display()
        ),
    );

    let spawn_res = Command::new(&program)
        .args(&args)
        .current_dir(&job_dir)
        .envs(extra_envs)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();

    let mut child = match spawn_res {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("failed to spawn runner '{program}': {e}");
            log_line(&log_tx, "stderr", format!("[tether] {msg}"));
            if let Some(ref ws) = git_ws {
                cleanup_git_workspace(ws).await;
            }
            return RunResult {
                exit_code: 127,
                summary: msg,
            };
        }
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let tx_out = log_tx.clone();
    let out_task = tokio::spawn(async move {
        let mut last_line = String::new();
        if let Some(pipe) = stdout_pipe {
            let mut lines = BufReader::new(pipe).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.trim().is_empty() {
                    last_line = line.clone();
                }
                let _ = tx_out.send(("stdout".to_string(), line));
            }
        }
        last_line
    });

    let tx_err = log_tx.clone();
    let err_task = tokio::spawn(async move {
        let mut last_line = String::new();
        if let Some(pipe) = stderr_pipe {
            let mut lines = BufReader::new(pipe).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.trim().is_empty() {
                    last_line = line.clone();
                }
                let _ = tx_err.send(("stderr".to_string(), line));
            }
        }
        last_line
    });

    let exit_code = match child.wait().await {
        Ok(status) => status.code().unwrap_or(-1),
        Err(e) => {
            log_line(
                &log_tx,
                "stderr",
                format!("[tether] error waiting for child: {e}"),
            );
            -1
        }
    };

    let last_out = out_task.await.unwrap_or_default();
    let last_err = err_task.await.unwrap_or_default();

    let mut git_note = None;
    if let Some(ref ws) = git_ws {
        if exit_code == 0 {
            git_note = commit_and_push_if_dirty(ws, job, &log_tx).await;
        }
        cleanup_git_workspace(ws).await;
    }

    let summary = if exit_code == 0 {
        match (git_note, last_out.is_empty()) {
            (Some(note), false) => format!("{last_out} ({note})"),
            (Some(note), true) => format!("completed ({note})"),
            (None, false) => last_out,
            (None, true) => "completed successfully".to_string(),
        }
    } else if !last_err.is_empty() {
        format!("exited with code {exit_code}: {last_err}")
    } else if !last_out.is_empty() {
        format!("exited with code {exit_code}: {last_out}")
    } else {
        format!("exited with code {exit_code}")
    };

    RunResult { exit_code, summary }
}
