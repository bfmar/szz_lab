"""Unit tests for RQ1 metrics and RQ2 trajectory analysis in `szz_analysis`."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from szz_analysis import (
    aggregate_metrics,
    build_scores_dataframe,
    build_trajectory_dataframe,
    classify_initial_strategy,
    count_git_subcommands,
    load_run_records,
    score_prediction,
    summarize_by_dataset,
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

    def test_load_run_records_and_aggregate_by_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "pilot_01"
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

            records = load_run_records(run_dir)
            self.assertEqual(len(records), 2)

            df = build_scores_dataframe(records)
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


if __name__ == "__main__":
    unittest.main()
