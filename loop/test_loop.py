"""Unit tests for the Tether autoresearch loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import runner


class ProgramParsingTests(unittest.TestCase):
    def test_parse_example_program(self) -> None:
        example_path = Path(__file__).parent / "program.example.md"
        cfg = runner.load_program(example_path)

        self.assertEqual(cfg.name, "nanogpt-val-loss")
        self.assertEqual(cfg.base_branch, "main")
        self.assertEqual(cfg.runner, "codex")
        self.assertEqual(cfg.eval_cmd, "python3 train.py --eval")
        self.assertEqual(cfg.metric_regex, r"val_loss:\s*([0-9.]+)")
        self.assertEqual(cfg.direction, "min")
        self.assertEqual(cfg.max_iterations, 20)
        self.assertEqual(cfg.budget_minutes, 60)
        self.assertTrue(cfg.require_approval_for_external)
        self.assertIn("# Goal", cfg.body)
        self.assertIn("# What NOT to Touch", cfg.body)

    def test_parse_defaults_and_quotes(self) -> None:
        text = """---
# comment line
name: "throughput-bench"
eval_cmd: "cargo test --release"
metric_regex: "tokens_per_sec:\\s*([0-9.]+)"
direction: max
require_approval_for_external: false
---
Optimize decoding throughput without changing outputs.
"""
        cfg = runner.parse_program_text(text)
        self.assertEqual(cfg.name, "throughput-bench")
        self.assertEqual(cfg.base_branch, "main")
        self.assertEqual(cfg.runner, "codex")
        self.assertEqual(cfg.max_iterations, 20)
        self.assertEqual(cfg.budget_minutes, 60)
        self.assertFalse(cfg.require_approval_for_external)
        self.assertEqual(cfg.metric_regex, r"tokens_per_sec:\s*([0-9.]+)")
        self.assertEqual(cfg.body, "Optimize decoding throughput without changing outputs.")

    def test_parse_missing_required_field_raises(self) -> None:
        text = """---
name: incomplete
direction: min
---
Body
"""
        with self.assertRaises(ValueError):
            runner.parse_program_text(text)

    def test_parse_invalid_direction_raises(self) -> None:
        text = """---
name: bad-dir
eval_cmd: echo 1
metric_regex: '([0-9.]+)'
direction: sideways
---
Body
"""
        with self.assertRaises(ValueError):
            runner.parse_program_text(text)


class MetricExtractionTests(unittest.TestCase):
    def test_extracts_last_matching_metric(self) -> None:
        logs = """
step 100 val_loss: 2.150
step 200 val_loss: 1.842
step 300 val_loss: 1.615
SUMMARY: tuned cosine decay
"""
        metric = runner.extract_metric(logs, r"val_loss:\s*([0-9.]+)")
        self.assertAlmostEqual(metric, 1.615)

    def test_returns_none_when_missing(self) -> None:
        logs = "build succeeded\nno metric printed here"
        self.assertIsNone(runner.extract_metric(logs, r"val_loss:\s*([0-9.]+)"))

    def test_ignores_non_finite_values(self) -> None:
        logs = "val_loss: nan\nval_loss: inf"
        self.assertIsNone(runner.extract_metric(logs, r"val_loss:\s*([a-zA-Z0-9.]+)"))


class DecisionLogicTests(unittest.TestCase):
    def test_min_direction_keep_discard_crash(self) -> None:
        # First valid metric is kept
        status, best = runner.decide_outcome(1.50, None, "min")
        self.assertEqual(status, "keep")
        self.assertAlmostEqual(best, 1.50)

        # Strictly lower improves
        status, best = runner.decide_outcome(1.35, best, "min")
        self.assertEqual(status, "keep")
        self.assertAlmostEqual(best, 1.35)

        # Equal or higher is discarded
        status, best = runner.decide_outcome(1.35, best, "min")
        self.assertEqual(status, "discard")
        self.assertAlmostEqual(best, 1.35)

        status, best = runner.decide_outcome(1.42, best, "min")
        self.assertEqual(status, "discard")
        self.assertAlmostEqual(best, 1.35)

        # Non-zero exit or missing metric is crash
        status, best = runner.decide_outcome(1.10, best, "min", exit_code=1, job_status="failed")
        self.assertEqual(status, "crash")
        self.assertAlmostEqual(best, 1.35)

        status, best = runner.decide_outcome(None, best, "min", exit_code=0, job_status="succeeded")
        self.assertEqual(status, "crash")
        self.assertAlmostEqual(best, 1.35)

    def test_max_direction_keep_discard_crash(self) -> None:
        status, best = runner.decide_outcome(80.0, None, "max")
        self.assertEqual(status, "keep")
        self.assertAlmostEqual(best, 80.0)

        # Strictly higher improves
        status, best = runner.decide_outcome(84.5, best, "max")
        self.assertEqual(status, "keep")
        self.assertAlmostEqual(best, 84.5)

        # Equal or lower is discarded
        status, best = runner.decide_outcome(84.5, best, "max")
        self.assertEqual(status, "discard")
        self.assertAlmostEqual(best, 84.5)

        status, best = runner.decide_outcome(79.2, best, "max")
        self.assertEqual(status, "discard")
        self.assertAlmostEqual(best, 84.5)

        # Non-zero exit is crash even if metric looks higher
        status, best = runner.decide_outcome(99.9, best, "max", exit_code=2, job_status="succeeded")
        self.assertEqual(status, "crash")
        self.assertAlmostEqual(best, 84.5)


class TsvAndLoopTests(unittest.TestCase):
    def test_append_and_load_results_tsv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tsv_path = Path(tmp) / "results.tsv"
            r1 = runner.IterationResult(
                iteration=1,
                job_id="job-1",
                metric=1.42,
                status="keep",
                branch="autoresearch/demo/iter-001",
                summary="baseline\twith\nwhitespace",
            )
            r2 = runner.IterationResult(
                iteration=2,
                job_id="job-2",
                metric=None,
                status="crash",
                branch="autoresearch/demo/iter-002",
                summary="OOM during eval",
            )
            runner.append_result_tsv(tsv_path, r1)
            runner.append_result_tsv(tsv_path, r2)

            lines = tsv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "iter\tjob_id\tmetric\tstatus\tbranch\tsummary")
            self.assertEqual(len(lines), 3)

            loaded = runner.load_results_tsv(tsv_path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].iteration, 1)
            self.assertAlmostEqual(loaded[0].metric, 1.42)
            self.assertEqual(loaded[0].status, "keep")
            self.assertEqual(loaded[0].summary, "baseline with whitespace")
            self.assertEqual(loaded[1].iteration, 2)
            self.assertIsNone(loaded[1].metric)
            self.assertEqual(loaded[1].status, "crash")

    def test_run_loop_end_to_end_with_fake_executor(self) -> None:
        program = runner.ProgramConfig(
            name="demo-exp",
            repo_url="",
            base_branch="main",
            runner="codex",
            eval_cmd="echo eval",
            metric_regex=r"val_loss:\s*([0-9.]+)",
            direction="min",
            max_iterations=3,
            budget_minutes=5,
            require_approval_for_external=True,
            body="Minimize val_loss.",
        )

        fake_runs = [
            runner.JobRunResult("job-1", "succeeded", 0, "SUMMARY: baseline\nval_loss: 1.50"),
            runner.JobRunResult("job-2", "succeeded", 0, "SUMMARY: worse lr\nval_loss: 1.60"),
            runner.JobRunResult("job-3", "succeeded", 0, "SUMMARY: better wd\nval_loss: 1.25"),
        ]

        def fake_exec(iteration: int, _name: str, _prompt: str, _branch: str, _rem: float) -> runner.JobRunResult:
            return fake_runs[iteration - 1]

        with tempfile.TemporaryDirectory() as tmp:
            tsv_path = Path(tmp) / "results.tsv"
            state_path = Path(tmp) / "loop_state.json"

            state = runner.run_loop(
                program,
                tether_url="http://127.0.0.1:7420",
                memory_url=None,
                results_path=tsv_path,
                state_path=state_path,
                job_executor=fake_exec,
            )

            self.assertEqual(state["status"], "completed")
            self.assertAlmostEqual(state["best_metric"], 1.25)
            self.assertEqual(state["best_iteration"], 3)
            self.assertEqual(state["counts"], {"keep": 2, "discard": 1, "crash": 0})

            persisted = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(persisted["best_metric"], 1.25)

            rows = runner.load_results_tsv(tsv_path)
            self.assertEqual([r.status for r in rows], ["keep", "discard", "keep"])


if __name__ == "__main__":
    unittest.main()
