"""Unit tests for RQ1 metrics, run repository, multi-run comparison, and RQ2 trajectories."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from szz_analysis import (
    AggregateMetrics,
    CommandTaxonomy,
    JsonRunRepository,
    SearchStrategyClassifier,
    aggregate_metrics,
    build_error_analysis_dataframe,
    build_scores_dataframe,
    build_trajectory_dataframe,
    classify_git_relation,
    classify_initial_strategy,
    compare_runs,
    compute_aggregate_metrics,
    count_git_subcommands,
    load_run_records,
    score_prediction,
    summarize_by_dataset,
    summarize_error_modes,
    used_history_before_blame,
)


class MetricsTest(unittest.TestCase):
    def test_score_prediction_exact_partial_miss_and_empty_ground_truth(self) -> None:
        exact = score_prediction(
            {
                "cve_id": "CVE-1",
                "source_dataset": "back_to_the_roots",
                "project_name": "p1",
                "status": "success",
                "predicted_commits": ["aaa"],
                "ground_truth_inducing_commits": ["aaa"],
                "total_cost_usd": 0.10,
                "duration_ms": 2000,
                "num_turns": 4,
            }
        )
        self.assertEqual((exact.tp, exact.fp, exact.fn), (1, 0, 0))
        self.assertEqual(exact.f1, 1.0)
        self.assertTrue(exact.exact_match)
        self.assertTrue(exact.any_match)

        partial = score_prediction(
            {
                "cve_id": "CVE-2",
                "source_dataset": "back_to_the_roots",
                "project_name": "p2",
                "status": "success",
                "predicted_commits": ["aaa", "bbb"],
                "ground_truth_inducing_commits": ["aaa"],
            }
        )
        self.assertEqual((partial.tp, partial.fp, partial.fn), (1, 1, 0))
        self.assertAlmostEqual(partial.precision or 0.0, 0.5)
        self.assertAlmostEqual(partial.recall or 0.0, 1.0)
        self.assertAlmostEqual(partial.f1 or 0.0, 2 / 3)
        self.assertFalse(partial.exact_match)
        self.assertTrue(partial.any_match)

        empty_gt = score_prediction(
            {
                "cve_id": "CVE-3",
                "source_dataset": "vszz_verified_oracle",
                "project_name": "p3",
                "status": "success",
                "predicted_commits": [],
                "ground_truth_inducing_commits": [],
            }
        )
        self.assertFalse(empty_gt.has_ground_truth)
        self.assertIsNone(empty_gt.recall)
        self.assertIsNone(empty_gt.f1)
        self.assertTrue(empty_gt.exact_match)

    def test_load_run_records_aggregate_and_compare_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results_root = Path(tmp)
            run_dir = results_root / "pilot_01"
            (run_dir / "back_to_the_roots").mkdir(parents=True)
            (run_dir / "vszz_verified_oracle").mkdir(parents=True)

            (run_dir / "run_summary.json").write_text(
                json.dumps({"run_id": "pilot_01"}), encoding="utf-8"
            )
            (run_dir / "back_to_the_roots" / "CVE-1.json").write_text(
                json.dumps(
                    {
                        "run_id": "pilot_01",
                        "source_dataset": "back_to_the_roots",
                        "cve_id": "CVE-1",
                        "project_name": "p1",
                        "status": "success",
                        "predicted_commits": ["aaa"],
                        "ground_truth_inducing_commits": ["aaa"],
                        "total_cost_usd": 0.12,
                        "duration_ms": 1500,
                        "num_turns": 3,
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "vszz_verified_oracle" / "CVE-2.json").write_text(
                json.dumps(
                    {
                        "run_id": "pilot_01",
                        "source_dataset": "vszz_verified_oracle",
                        "cve_id": "CVE-2",
                        "project_name": "p2",
                        "status": "success",
                        "predicted_commits": ["wrong"],
                        "ground_truth_inducing_commits": ["bbb"],
                        "total_cost_usd": 0.08,
                        "duration_ms": 2500,
                        "num_turns": 5,
                    }
                ),
                encoding="utf-8",
            )

            repo = JsonRunRepository()
            self.assertEqual(repo.discover_runs(results_root), [run_dir])
            records = load_run_records(run_dir)
            self.assertEqual(len(records), 2)
            typed_records = repo.load_records(run_dir)
            self.assertEqual(len(typed_records), 2)

            df = build_scores_dataframe(records)
            typed_agg = compute_aggregate_metrics(df)
            self.assertIsInstance(typed_agg, AggregateMetrics)
            overall = aggregate_metrics(df)
            self.assertEqual(overall["entries"], 2)
            self.assertAlmostEqual(overall["micro_f1"], 0.5)
            self.assertAlmostEqual(overall["exact_match_rate"], 0.5)
            self.assertAlmostEqual(overall["total_cost_usd"], 0.20)

            summary = summarize_by_dataset(df)
            self.assertEqual(
                list(summary["scope"]),
                ["back_to_the_roots", "vszz_verified_oracle", "overall"],
            )

            comparison = compare_runs({"pilot_01": records})
            self.assertEqual(list(comparison["run_name"]), ["pilot_01"])
            self.assertAlmostEqual(float(comparison.iloc[0]["micro_f1"]), 0.5)


class TrajectoryTest(unittest.TestCase):
    def test_classifies_search_strategies_and_counts_git_commands(self) -> None:
        history_calls = [
            {"tool_name": "Bash", "git_subcommands": ["show"]},
            {"tool_name": "Bash", "git_subcommands": ["log"]},
            {"tool_name": "Bash", "git_subcommands": ["blame"]},
        ]
        self.assertEqual(classify_initial_strategy(history_calls), "history_first")
        self.assertTrue(used_history_before_blame(history_calls))

        blame_calls = [
            {"tool_name": "Bash", "git_subcommands": ["show"]},
            {"tool_name": "Bash", "git_subcommands": ["blame"]},
            {"tool_name": "Bash", "git_subcommands": ["log"]},
        ]
        self.assertEqual(classify_initial_strategy(blame_calls), "code_tracing_first")
        self.assertFalse(used_history_before_blame(blame_calls))

        file_calls = [{"tool_name": "Grep", "git_subcommands": []}]
        self.assertEqual(classify_initial_strategy(file_calls), "file_search_first")
        self.assertEqual(classify_initial_strategy([]), "no_tools")

        records = [
            {"source_dataset": "back_to_the_roots", "cve_id": "CVE-1", "tool_calls": history_calls},
            {"source_dataset": "vszz_verified_oracle", "cve_id": "CVE-2", "tool_calls": blame_calls},
        ]
        traj_df = build_trajectory_dataframe(records)
        self.assertEqual(list(traj_df["initial_strategy"]), ["history_first", "code_tracing_first"])

        cmd_counts = count_git_subcommands(records).set_index("git_subcommand")["count"].to_dict()
        self.assertEqual(cmd_counts, {"show": 2, "log": 2, "blame": 2})

    def test_custom_command_taxonomy_is_supported(self) -> None:
        custom_classifier = SearchStrategyClassifier(
            CommandTaxonomy(history_subcommands=frozenset({"reflog"}))
        )
        calls = [{"tool_name": "Bash", "git_subcommands": ["reflog"]}]
        self.assertEqual(custom_classifier.classify_initial(calls), "history_first")

    def test_recognizes_antigravity_tool_names_in_trajectory_metrics(self) -> None:
        agy_calls = [
            {"tool_name": "view_file", "tool_input": {"AbsolutePath": "/repo/App.java"}, "git_subcommands": []},
            {"tool_name": "run_command", "git_subcommands": ["show"]},
            {"tool_name": "grep_search", "git_subcommands": []},
            {"tool_name": "find_by_name", "git_subcommands": []},
        ]
        self.assertEqual(classify_initial_strategy(agy_calls), "file_search_first")
        df = build_trajectory_dataframe(
            [{"source_dataset": "back_to_the_roots", "cve_id": "CVE-AGY", "tool_calls": agy_calls}]
        )
        row = df.iloc[0]
        self.assertEqual(int(row["bash_calls"]), 1)
        self.assertEqual(int(row["read_calls"]), 1)
        self.assertEqual(int(row["grep_calls"]), 1)
        self.assertEqual(int(row["glob_calls"]), 1)

    def test_ignores_git_pointer_metadata_reads_when_classifying_strategy(self) -> None:
        calls = [
            {"tool_name": "run_command", "git_subcommands": ["show"]},
            {
                "tool_name": "read_file",
                "tool_input": {"Path": "/tmp/worktrees/fix_12345678_abcd1234/.git"},
                "git_subcommands": [],
            },
            {"tool_name": "run_command", "git_subcommands": ["blame"]},
        ]
        self.assertEqual(classify_initial_strategy(calls), "code_tracing_first")
        df = build_trajectory_dataframe(
            [{"source_dataset": "vszz_verified_oracle", "cve_id": "CVE-GIT", "tool_calls": calls}]
        )
        self.assertEqual(df.iloc[0]["initial_strategy"], "code_tracing_first")
        self.assertEqual(int(df.iloc[0]["read_calls"]), 0)


class ErrorAnalysisTest(unittest.TestCase):
    @staticmethod
    def _git(cwd: Path, *args: str, env: dict[str, str] | None = None) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        return proc.stdout.strip()

    def test_git_relations_and_error_modes_on_real_repo(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "work"
            work.mkdir()
            self._git(work, "init", "-b", "main")
            self._git(work, "config", "user.name", "Tester")
            self._git(work, "config", "user.email", "tester@example.com")

            def commit(filename: str, content: str, message: str, ts: str) -> str:
                (work / filename).write_text(content, encoding="utf-8")
                self._git(work, "add", filename)
                env = {
                    **os.environ,
                    "GIT_AUTHOR_DATE": ts,
                    "GIT_COMMITTER_DATE": ts,
                }
                self._git(work, "commit", "-m", message, env=env)
                return self._git(work, "rev-parse", "HEAD")

            c1 = commit("app.py", "x = 1\n", "Initial file creation", "2020-01-01T00:00:00Z")
            c2 = commit("app.py", "x = vuln()\n", "Add feature with bug", "2020-02-01T00:00:00Z")
            c3 = commit("app.py", "x = vuln()  # formatted\n", "Refactor formatting", "2020-03-01T00:00:00Z")
            c4 = commit("app.py", "x = safe()\n", "Fix vulnerability", "2020-04-01T00:00:00Z")

            # Divergent branch off c1 with same subject as c2 (cherry-pick simulation)
            self._git(work, "checkout", "-b", "side", c1)
            c_side = commit("app.py", "x = vuln()\n", "Add feature with bug (#99)", "2020-02-02T00:00:00Z")

            # Clone into repository/clones/<slug>.git
            repo_root = tmp_path / "repository"
            clone_dir = repo_root / "clones" / "github.com__org__proj.git"
            clone_dir.parent.mkdir(parents=True)
            self._git(tmp_path, "clone", "--bare", str(work), str(clone_dir))

            # Direct relation checks
            rel_anc = classify_git_relation(clone_dir, c1, c2, c4)
            self.assertEqual(rel_anc["git_relation"], "pred_is_ancestor_of_gt")
            self.assertEqual(rel_anc["commits_between"], 1)
            self.assertTrue(rel_anc["pred_creates_fix_file"])

            rel_desc = classify_git_relation(clone_dir, c3, c2, c4)
            self.assertEqual(rel_desc["git_relation"], "pred_is_descendant_of_gt")
            self.assertTrue(rel_desc["pred_refactoring_like"])

            rel_div = classify_git_relation(clone_dir, c_side, c2, c4)
            self.assertEqual(rel_div["git_relation"], "divergent_branch")
            self.assertTrue(rel_div["same_subject"])

            # End-to-end DataFrame + summary
            fake_prefix_sha = c2[:9] + "0" * (40 - 9)
            records = [
                {
                    "source_dataset": "back_to_the_roots",
                    "cve_id": "CVE-ANC",
                    "project_name": "proj",
                    "repository_url": "https://github.com/org/proj",
                    "resolved_commit": c4,
                    "ground_truth_inducing_commits": [c2],
                    "predicted_commits": [c1],
                    "status": "success",
                    "tool_calls": [{"tool_name": "Bash", "git_subcommands": ["show", "log"], "tool_input": {"command": f"git show {c2[:8]}"}}],
                },
                {
                    "source_dataset": "vszz_verified_oracle",
                    "cve_id": "CVE-DESC",
                    "project_name": "proj",
                    "repository_url": "https://github.com/org/proj",
                    "resolved_commit": c4,
                    "ground_truth_inducing_commits": [c2],
                    "predicted_commits": [c3],
                    "status": "success",
                },
                {
                    "source_dataset": "vszz_verified_oracle",
                    "cve_id": "CVE-PREFIX",
                    "project_name": "proj",
                    "repository_url": "https://github.com/org/proj",
                    "resolved_commit": c4,
                    "ground_truth_inducing_commits": [c2],
                    "predicted_commits": [fake_prefix_sha],
                    "status": "success",
                },
                {
                    "source_dataset": "back_to_the_roots",
                    "cve_id": "CVE-PARTIAL",
                    "project_name": "proj",
                    "repository_url": "https://github.com/org/proj",
                    "resolved_commit": c4,
                    "ground_truth_inducing_commits": [c2],
                    "predicted_commits": [c2, c3],
                    "status": "success",
                },
                {
                    "source_dataset": "vszz_verified_oracle",
                    "cve_id": "CVE-EMPTY",
                    "project_name": "proj",
                    "repository_url": "https://github.com/org/proj",
                    "resolved_commit": c4,
                    "ground_truth_inducing_commits": [],
                    "predicted_commits": [c3],
                    "status": "success",
                },
                {
                    "source_dataset": "back_to_the_roots",
                    "cve_id": "CVE-EXACT",
                    "project_name": "proj",
                    "repository_url": "https://github.com/org/proj",
                    "resolved_commit": c4,
                    "ground_truth_inducing_commits": [c2],
                    "predicted_commits": [c2],
                    "status": "success",
                },
            ]
            err_df = build_error_analysis_dataframe(records, repo_root)
            self.assertEqual(len(err_df), 5)
            modes = dict(zip(err_df["cve_id"], err_df["error_mode"]))
            self.assertEqual(modes["CVE-ANC"], "deeper_than_gt_file_creation")
            self.assertEqual(modes["CVE-DESC"], "shallower_than_gt_refactoring_or_large")
            self.assertEqual(modes["CVE-PREFIX"], "sha_completion_hallucination")
            self.assertEqual(modes["CVE-PARTIAL"], "partial_match_overprediction")
            self.assertEqual(modes["CVE-EMPTY"], "empty_gt_false_alarm")
            self.assertTrue(
                bool(err_df.loc[err_df["cve_id"] == "CVE-ANC", "gt_mentioned_in_commands"].iloc[0])
            )

            summary = summarize_error_modes(err_df)
            self.assertEqual(int(summary.loc["total", "total"]), 5)


if __name__ == "__main__":
    unittest.main()
