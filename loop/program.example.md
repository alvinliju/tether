---
name: nanogpt-val-loss
repo_url: git@github.com:example/autoresearch-sandbox.git
base_branch: main
runner: codex
eval_cmd: python3 train.py --eval
metric_regex: 'val_loss:\s*([0-9.]+)'
direction: min
max_iterations: 20
budget_minutes: 60
require_approval_for_external: true
---

# Goal

Minimize `val_loss` on the fixed validation split by making small, hypothesis-driven improvements to the model architecture, optimizer schedule, or training loop in `train.py`.

Each iteration should test **one clear hypothesis**, run the evaluation command (`python3 train.py --eval`), and report a single-line summary of what changed and why.

# Constraints

- Keep every change self-contained, reproducible, and easy to revert.
- Run `eval_cmd` cleanly and print the final metric in the exact format expected by `metric_regex` (for example: `val_loss: 1.2841`).
- Stay within the per-iteration wall-clock budget and avoid adding heavy third-party dependencies.
- Because `require_approval_for_external: true`, do **not** send emails, post to external APIs, deploy to production, open public PRs, or spend external paid credits without explicit human approval.

# What NOT to Touch

- Do **not** modify `eval.py`, the validation dataset, data splits, or the metric calculation logic.
- Do **not** hardcode validation targets, leak validation data into training, or disable evaluation checks.
- Do **not** touch secrets, `.env` files, CI/CD deployment workflows, or unrelated repository tooling.

# Output Format

At the end of the run, print:
1. A one-line summary starting with `SUMMARY:` describing the hypothesis and code change.
2. The exact metric line matching `metric_regex` (e.g. `val_loss: 1.2841`).
