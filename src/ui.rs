pub const DASHBOARD_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Tether — Idle Compute Orchestrator</title>
<style>
  :root {
    --bg: #0c0f14;
    --surface: #131822;
    --surface-2: #19202e;
    --border: #253045;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --red: #f85149;
    --purple: #bc8cff;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 10;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 16px;
    letter-spacing: 0.02em;
  }
  .dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--muted);
    display: inline-block;
  }
  .dot.ok { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.err { background: var(--red); }
  .controls {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  input, select, textarea, button {
    font-family: inherit;
    font-size: 13px;
    color: var(--text);
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
  }
  input:focus, select:focus, textarea:focus {
    outline: none;
    border-color: var(--accent);
  }
  button {
    cursor: pointer;
    font-weight: 600;
    transition: background 0.15s, border-color 0.15s;
  }
  button:hover { background: #222c3f; border-color: var(--accent); }
  button.primary {
    background: #1f6feb;
    border-color: #388bfd;
    color: #fff;
  }
  button.primary:hover { background: #388bfd; }
  button.danger {
    background: transparent;
    border-color: #6e2b2b;
    color: var(--red);
    padding: 3px 8px;
    font-size: 12px;
  }
  button.danger:hover { background: #3a1a1a; }

  main {
    max-width: 1440px;
    margin: 0 auto;
    padding: 18px 20px 40px;
    display: grid;
    grid-template-columns: 1fr;
    gap: 18px;
  }
  .grid-2 {
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 18px;
  }
  @media (max-width: 1024px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 11px 15px;
    border-bottom: 1px solid var(--border);
    background: rgba(255,255,255,0.015);
  }
  .card-head h2 {
    margin: 0;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .card-body { padding: 14px 15px; }
  .muted { color: var(--muted); }
  .mono { font-family: var(--mono); font-size: 12px; }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }
  th, td {
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  th {
    color: var(--muted);
    font-weight: 600;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  tr:last-child td { border-bottom: none; }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover { background: rgba(88, 166, 255, 0.06); }
  tr.selected { background: rgba(88, 166, 255, 0.12); }

  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    border: 1px solid transparent;
  }
  .b-online, .b-succeeded { color: var(--green); background: rgba(63,185,80,0.12); border-color: rgba(63,185,80,0.3); }
  .b-running { color: var(--accent); background: rgba(88,166,255,0.12); border-color: rgba(88,166,255,0.3); }
  .b-queued, .b-draining { color: var(--amber); background: rgba(210,153,34,0.12); border-color: rgba(210,153,34,0.3); }
  .b-failed, .b-offline { color: var(--red); background: rgba(248,81,73,0.12); border-color: rgba(248,81,73,0.3); }
  .b-canceled { color: var(--muted); background: rgba(139,155,180,0.12); border-color: rgba(139,155,180,0.25); }

  .pill {
    display: inline-block;
    padding: 1px 6px;
    margin: 1px 3px 1px 0;
    border-radius: 4px;
    font-family: var(--mono);
    font-size: 11px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text);
  }
  .pill.runner { border-color: rgba(188,140,255,0.4); color: var(--purple); }
  .pill.cloud { border-color: rgba(210,153,34,0.4); color: var(--amber); }

  .form-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
  }
  .form-grid .full { grid-column: 1 / -1; }
  label.field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 12px;
    color: var(--muted);
  }
  textarea { resize: vertical; min-height: 74px; font-family: var(--mono); }
  .check-row {
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
    font-size: 12px;
    color: var(--muted);
  }
  .check-row label { display: flex; align-items: center; gap: 6px; cursor: pointer; }

  .log-box {
    background: #090c10;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
    height: 340px;
    overflow-y: auto;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .log-line { display: flex; gap: 10px; }
  .log-seq { color: #48566d; user-select: none; min-width: 34px; text-align: right; }
  .log-stderr { color: #ff7b72; }
  .log-system { color: #d29922; }
  .log-stdout { color: #d8e2f0; }

  .job-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 10px;
    font-size: 12px;
    color: var(--muted);
  }
  .peers-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .peer-chip {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .err-banner {
    color: var(--red);
    font-size: 12px;
    margin-top: 6px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span id="healthDot" class="dot"></span>
    <span>TETHER</span>
    <span class="muted mono" id="healthText">connecting...</span>
  </div>
  <div class="controls">
    <input id="tokenInput" type="password" placeholder="Bearer token (optional)" style="width: 190px;" />
    <button id="saveTokenBtn">Set Token</button>
    <button id="refreshBtn">Refresh</button>
  </div>
</header>

<main>
  <section class="card">
    <div class="card-head">
      <h2>Mesh Nodes</h2>
      <span class="muted mono" id="nodeSummary">0 nodes</span>
    </div>
    <div class="card-body" style="padding: 0; overflow-x: auto;">
      <table>
        <thead>
          <tr>
            <th>Node</th>
            <th>Status</th>
            <th>Compute</th>
            <th>Power / Idle</th>
            <th>Runners</th>
            <th>Tags</th>
            <th>Slots</th>
          </tr>
        </thead>
        <tbody id="nodesBody">
          <tr><td colspan="7" class="muted">Loading nodes...</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Tailscale Peers</h2>
      <span class="muted mono" id="peerSummary">discovering...</span>
    </div>
    <div class="card-body">
      <div id="peersStrip" class="peers-strip muted">Checking local tailscale status...</div>
    </div>
  </section>

  <div class="grid-2">
    <section class="card">
      <div class="card-head">
        <h2>Jobs</h2>
        <span class="muted mono" id="jobSummary">0 jobs</span>
      </div>
      <div class="card-body" style="padding: 0; overflow-x: auto; max-height: 460px; overflow-y: auto;">
        <table>
          <thead>
            <tr>
              <th>Job</th>
              <th>Runner</th>
              <th>Status</th>
              <th>Node</th>
              <th>Exit</th>
              <th></th>
            </tr>
          </thead>
          <tbody id="jobsBody">
            <tr><td colspan="6" class="muted">Loading jobs...</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>Submit Job</h2>
        <span class="muted mono">POST /v1/jobs</span>
      </div>
      <div class="card-body">
        <form id="submitForm" class="form-grid">
          <label class="field">
            Runner
            <select id="runnerSelect">
              <option value="agy">agy</option>
              <option value="grok">grok</option>
              <option value="codex">codex</option>
              <option value="shell">shell</option>
            </select>
          </label>
          <label class="field">
            Job Name (optional)
            <input id="nameInput" placeholder="e.g. fix-ci-tests" />
          </label>
          <label class="field full">
            Prompt / Command
            <textarea id="promptInput" placeholder="Describe the task for the agent or shell command..." required></textarea>
          </label>
          <label class="field">
            Git Repo URL (optional)
            <input id="repoInput" placeholder="https://github.com/org/repo.git" />
          </label>
          <label class="field">
            Base Branch (optional)
            <input id="baseBranchInput" placeholder="main" />
          </label>
          <label class="field">
            Required Tags (comma-separated)
            <input id="tagsInput" placeholder="home, mac" />
          </label>
          <label class="field">
            Prefer Node ID (optional)
            <input id="preferNodeInput" placeholder="node-id" />
          </label>
          <div class="full check-row">
            <label><input type="checkbox" id="nixCheck" /> use nix-shell</label>
            <label><input type="checkbox" id="busyCheck" /> allow busy fallback</label>
          </div>
          <div class="full" style="display:flex; justify-content:flex-end; gap:8px;">
            <button type="submit" class="primary">Submit Job</button>
          </div>
          <div id="submitErr" class="full err-banner"></div>
        </form>
      </div>
    </section>
  </div>

  <section class="card">
    <div class="card-head">
      <h2>Live Log Stream (SSE)</h2>
      <div class="controls">
        <span class="muted mono" id="streamStatus">select a job</span>
        <button id="clearLogsBtn" style="padding:3px 8px; font-size:12px;">Clear</button>
      </div>
    </div>
    <div class="card-body">
      <div id="jobMeta" class="job-meta"></div>
      <div id="logBox" class="log-box"><span class="muted">Click any job above to attach to its live SSE log stream.</span></div>
    </div>
  </section>
</main>

<script>
(() => {
  let token = localStorage.getItem('tether_token') || '';
  let selectedJobId = null;
  let eventSource = null;
  let jobsCache = [];

  const $ = (id) => document.getElementById(id);
  $('tokenInput').value = token;

  function authHeaders() {
    const h = { 'Content-Type': 'application/json' };
    if (token) h['Authorization'] = 'Bearer ' + token;
    return h;
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      ...opts,
      headers: { ...authHeaders(), ...(opts.headers || {}) }
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(res.status + ' ' + text);
    }
    return res.json();
  }

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  function fmtIdle(secs) {
    if (secs < 60) return secs + 's';
    if (secs < 3600) return Math.floor(secs / 60) + 'm';
    return (secs / 3600).toFixed(1) + 'h';
  }

  async function refreshHealth() {
    try {
      const data = await fetch('/v1/health').then((r) => r.json());
      $('healthDot').className = 'dot ' + (data.ok ? 'ok' : 'err');
      $('healthText').textContent = data.ok ? 'healthy' : 'unhealthy';
    } catch {
      $('healthDot').className = 'dot err';
      $('healthText').textContent = 'disconnected';
    }
  }

  async function refreshNodes() {
    try {
      const nodes = await api('/v1/nodes');
      const online = nodes.filter((n) => n.status === 'online').length;
      $('nodeSummary').textContent = `${online}/${nodes.length} online`;
      if (!nodes.length) {
        $('nodesBody').innerHTML = '<tr><td colspan="7" class="muted">No nodes registered yet. Run <code>tether agent</code> on a device.</td></tr>';
        return;
      }
      $('nodesBody').innerHTML = nodes.map((n) => {
        const memGbFree = (n.mem_free_mb / 1024).toFixed(1);
        const memGbTot = (n.mem_total_mb / 1024).toFixed(1);
        const runners = (n.installed_runners || []).map((r) => `<span class="pill runner">${esc(r)}</span>`).join('');
        const tags = (n.tags || []).map((t) => {
          const isCloud = t.toLowerCase() === 'cloud' || t.toLowerCase() === 'hetzner';
          return `<span class="pill ${isCloud ? 'cloud' : ''}">${esc(t)}</span>`;
        }).join('');
        return `<tr>
          <td>
            <div><strong>${esc(n.hostname)}</strong></div>
            <div class="muted mono">${esc(n.tailscale_ip || n.id)} · ${esc(n.os)}/${esc(n.arch)}</div>
          </td>
          <td><span class="badge b-${esc(n.status)}">${esc(n.status)}</span></td>
          <td class="mono">
            load ${n.cpu_load_1m.toFixed(2)} / ${n.cpu_cores}c<br/>
            RAM ${memGbFree} / ${memGbTot} GB
          </td>
          <td class="mono">
            ${n.on_ac_power ? 'AC' : 'Battery'} · idle ${fmtIdle(n.user_idle_secs)}<br/>
            <span class="muted">${n.idle_eligible ? 'idle-eligible' : 'busy'}</span>
          </td>
          <td>${runners || '<span class="muted">—</span>'}</td>
          <td>${tags || '<span class="muted">—</span>'}</td>
          <td class="mono">${n.active_jobs} / ${n.max_concurrency}</td>
        </tr>`;
      }).join('');
    } catch (e) {
      $('nodesBody').innerHTML = `<tr><td colspan="7" class="err-banner">Failed to load nodes: ${esc(e.message)}</td></tr>`;
    }
  }

  async function refreshPeers() {
    try {
      const peers = await api('/v1/tailscale/peers');
      $('peerSummary').textContent = `${peers.length} peers`;
      if (!peers.length) {
        $('peersStrip').innerHTML = '<span class="muted">No Tailscale peers detected from server host.</span>';
        return;
      }
      $('peersStrip').innerHTML = peers.map((p) => `
        <div class="peer-chip">
          <span class="dot ${p.online ? 'ok' : ''}"></span>
          <strong>${esc(p.hostname)}</strong>
          <span class="muted mono">${esc(p.tailscale_ip)}</span>
          <span class="muted">${esc(p.os)}</span>
        </div>
      `).join('');
    } catch {
      $('peerSummary').textContent = 'unavailable';
    }
  }

  async function refreshJobs() {
    try {
      const jobs = await api('/v1/jobs');
      jobsCache = jobs;
      $('jobSummary').textContent = `${jobs.length} jobs`;
      if (!jobs.length) {
        $('jobsBody').innerHTML = '<tr><td colspan="6" class="muted">No jobs submitted yet.</td></tr>';
        return;
      }
      $('jobsBody').innerHTML = jobs.map((j) => {
        const active = j.status === 'queued' || j.status === 'running';
        const sel = j.id === selectedJobId ? 'selected' : '';
        return `<tr class="clickable ${sel}" data-job-id="${esc(j.id)}">
          <td>
            <div><strong>${esc(j.name)}</strong></div>
            <div class="muted mono">${esc(j.id.slice(0, 8))} · p${j.priority}</div>
          </td>
          <td><span class="pill runner">${esc(j.runner)}</span></td>
          <td><span class="badge b-${esc(j.status)}">${esc(j.status)}</span></td>
          <td class="mono">${esc(j.assigned_node_id || '—')}</td>
          <td class="mono">${j.exit_code ?? '—'}</td>
          <td>${active ? `<button class="danger" data-cancel-id="${esc(j.id)}">Cancel</button>` : ''}</td>
        </tr>`;
      }).join('');

      document.querySelectorAll('#jobsBody tr[data-job-id]').forEach((row) => {
        row.addEventListener('click', (ev) => {
          if (ev.target.dataset.cancelId) return;
          attachJobStream(row.dataset.jobId);
        });
      });
      document.querySelectorAll('button[data-cancel-id]').forEach((btn) => {
        btn.addEventListener('click', async (ev) => {
          ev.stopPropagation();
          try {
            await api(`/v1/jobs/${btn.dataset.cancelId}/cancel`, { method: 'POST' });
            refreshJobs();
          } catch (e) {
            alert('Cancel failed: ' + e.message);
          }
        });
      });

      if (selectedJobId) {
        const cur = jobs.find((j) => j.id === selectedJobId);
        if (cur) renderJobMeta(cur);
      }
    } catch (e) {
      $('jobsBody').innerHTML = `<tr><td colspan="6" class="err-banner">Failed to load jobs: ${esc(e.message)}</td></tr>`;
    }
  }

  function renderJobMeta(job) {
    $('jobMeta').innerHTML = `
      <span><strong>${esc(job.name)}</strong> (<span class="mono">${esc(job.id)}</span>)</span>
      <span class="badge b-${esc(job.status)}">${esc(job.status)}</span>
      <span>runner: <span class="mono">${esc(job.runner)}</span></span>
      ${job.assigned_node_id ? `<span>node: <span class="mono">${esc(job.assigned_node_id)}</span></span>` : ''}
      ${job.push_branch ? `<span>branch: <span class="mono">${esc(job.push_branch)}</span></span>` : ''}
      ${job.result_summary ? `<span>summary: ${esc(job.result_summary)}</span>` : ''}
    `;
  }

  function appendLogLine(entry) {
    const box = $('logBox');
    const div = document.createElement('div');
    div.className = 'log-line';
    const cls = entry.stream === 'stderr' ? 'log-stderr' : (entry.stream === 'system' ? 'log-system' : 'log-stdout');
    div.innerHTML = `<span class="log-seq">${entry.seq}</span><span class="${cls}">${esc(entry.line)}</span>`;
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
  }

  function attachJobStream(jobId) {
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    selectedJobId = jobId;
    const job = jobsCache.find((j) => j.id === jobId);
    if (job) renderJobMeta(job);

    $('logBox').innerHTML = '';
    $('streamStatus').textContent = `streaming ${jobId.slice(0, 8)}...`;

    const qs = token ? `?token=${encodeURIComponent(token)}` : '';
    const url = `/v1/jobs/${jobId}/logs/stream${qs}`;
    eventSource = new EventSource(url);

    eventSource.addEventListener('log', (ev) => {
      try {
        appendLogLine(JSON.parse(ev.data));
      } catch {}
    });

    eventSource.addEventListener('done', (ev) => {
      try {
        const doneJob = JSON.parse(ev.data);
        renderJobMeta(doneJob);
        $('streamStatus').textContent = `finished (${doneJob.status})`;
      } catch {
        $('streamStatus').textContent = 'finished';
      }
      if (eventSource) {
        eventSource.close();
        eventSource = null;
      }
      refreshJobs();
    });

    eventSource.onerror = () => {
      if (eventSource && eventSource.readyState === EventSource.CLOSED) {
        $('streamStatus').textContent = 'stream closed';
      }
    };

    refreshJobs();
  }

  $('submitForm').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    $('submitErr').textContent = '';
    const tags = $('tagsInput').value.split(',').map((s) => s.trim()).filter(Boolean);
    const payload = {
      name: $('nameInput').value.trim() || null,
      runner: $('runnerSelect').value,
      prompt: $('promptInput').value,
      repo_url: $('repoInput').value.trim() || null,
      base_branch: $('baseBranchInput').value.trim() || null,
      push_branch: null,
      use_nix_shell: $('nixCheck').checked,
      constraints: {
        os: null,
        arch: null,
        required_tags: tags,
        min_mem_free_mb: null,
        prefer_node_id: $('preferNodeInput').value.trim() || null,
        allow_busy_fallback: $('busyCheck').checked
      },
      priority: 50
    };
    try {
      const created = await api('/v1/jobs', {
        method: 'POST',
        body: JSON.stringify(payload)
      });
      $('promptInput').value = '';
      await refreshJobs();
      attachJobStream(created.id);
    } catch (e) {
      $('submitErr').textContent = 'Submit failed: ' + e.message;
    }
  });

  $('saveTokenBtn').addEventListener('click', () => {
    token = $('tokenInput').value.trim();
    localStorage.setItem('tether_token', token);
    refreshAll();
  });

  $('refreshBtn').addEventListener('click', refreshAll);
  $('clearLogsBtn').addEventListener('click', () => { $('logBox').innerHTML = ''; });

  function refreshAll() {
    refreshHealth();
    refreshNodes();
    refreshPeers();
    refreshJobs();
  }

  refreshAll();
  setInterval(() => {
    refreshHealth();
    refreshNodes();
    refreshJobs();
  }, 4000);
})();
</script>
</body>
</html>
"##;
