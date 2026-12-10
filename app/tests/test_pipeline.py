"""Integration tests for RepositoryPipeline and GitPythonClient using real local Git repos."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from git import Repo

from szz_agent.datasets import (
    BackToTheRootsEntry,
    OracleFixingDetail,
    OracleInducingCommit,
    VszzVerifiedOracleEntry,
)
from szz_agent.domain import CheckoutTarget, RepositoryUrlNormalizer, repo_clone_slug
from szz_agent.git import (
    RepositoryPipeline,
    RepositoryPipelineError,
    WorktreeNamingMode,
)


def _create_sample_git_repo(repo_dir: Path) -> dict[str, str]:
    """Create a local Git repository with three commits: intro -> fix -> later."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    with Repo.init(repo_dir, initial_branch="main") as repo:
        with repo.config_writer() as cfg:
            cfg.set_value("user", "name", "Test User")
            cfg.set_value("user", "email", "test@example.com")

        target_file = repo_dir / "App.java"

        target_file.write_text('class App { String state = "vulnerable"; }\n', encoding="utf-8")
        repo.index.add(["App.java"])
        intro_sha = repo.index.commit("Introduce vulnerable code").hexsha

        target_file.write_text('class App { String state = "fixed"; }\n', encoding="utf-8")
        repo.index.add(["App.java"])
        fix_sha = repo.index.commit("Fix vulnerability").hexsha

        target_file.write_text('class App { String state = "latest"; }\n', encoding="utf-8")
        repo.index.add(["App.java"])
        head_sha = repo.index.commit("Subsequent refactor").hexsha

    return {"intro": intro_sha, "fix": fix_sha, "head": head_sha}


class RepoSlugTest(unittest.TestCase):
    def test_slug_canonicalizes_variants_and_mirrors(self) -> None:
        expected = "github.com__apache__struts"
        self.assertEqual(repo_clone_slug("https://github.com/apache/struts"), expected)
        self.assertEqual(repo_clone_slug("https://github.com/apache/struts.git"), expected)
        self.assertEqual(repo_clone_slug("https://github.com/apache/struts/"), expected)
        self.assertEqual(
            repo_clone_slug("https://gitbox.apache.org/repos/asf/struts.git"),
            expected,
        )

    def test_custom_url_normalizer_supports_custom_aliases(self) -> None:
        normalizer = RepositoryUrlNormalizer(
            {"https://mirror.internal/org/app": "https://github.com/org/app"}
        )
        self.assertEqual(
            normalizer.canonicalize("https://mirror.internal/org/app.git"),
            "https://github.com/org/app",
        )


class RepositoryPipelineIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.origin_repo = self.root / "origin" / "demo-project"
        self.commits = _create_sample_git_repo(self.origin_repo)
        self.repo_url = self.origin_repo.as_uri()
        self.repository_root = self.root / "repository"
        self.pipeline = RepositoryPipeline(self.repository_root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_btr_entry(
        self,
        cve: str = "CVE-2026-0001",
        fixing: tuple[str, ...] | None = None,
    ) -> BackToTheRootsEntry:
        return BackToTheRootsEntry(
            cve=cve,
            cwe="CWE-79",
            repository=self.repo_url,
            fixing=fixing if fixing is not None else (self.commits["fix"],),
            introducing=self.commits["intro"],
        )

    def _make_oracle_entry(
        self,
        cve: str = "CVE-2026-0001",
        *,
        fixing: str | None = None,
        duplicated_fixing: tuple[str, ...] = (),
        repo_url: str | None = None,
    ) -> VszzVerifiedOracleEntry:
        return VszzVerifiedOracleEntry(
            project="demo-project",
            cve=cve,
            cve_version_description="before 1.1",
            cve_version_consistent=True,
            fixing_details=(
                OracleFixingDetail(
                    fixing_commit=fixing or self.commits["fix"],
                    duplicated_fixing_commits=duplicated_fixing,
                    inducing_commits=(
                        OracleInducingCommit(
                            commit_id=self.commits["intro"],
                            manual_annotated_version="1.0",
                            is_true_inducing=True,
                            is_version_correct=True,
                        ),
                    ),
                ),
            ),
            resolved_repository_url=repo_url if repo_url is not None else self.repo_url,
        )

    def test_clones_bare_and_checks_out_fix_commit_by_default(self) -> None:
        entry = self._make_btr_entry()
        ws = self.pipeline.prepare_entry(entry)

        self.assertTrue(ws.cloned_now)
        self.assertTrue(ws.worktree_created_now)
        self.assertEqual(ws.checkout_target, CheckoutTarget.FIX_COMMIT)
        self.assertEqual(ws.resolved_commit, self.commits["fix"])
        self.assertTrue(ws.clone_path.name.endswith(".git"))
        with Repo(ws.clone_path) as bare_repo:
            self.assertTrue(bare_repo.bare)
        with Repo(ws.worktree_path) as wt_repo:
            self.assertEqual(wt_repo.head.commit.hexsha, self.commits["fix"])
        self.assertTrue(ws.worktree_path.is_dir())
        self.assertIn(
            'state = "fixed"',
            (ws.worktree_path / "App.java").read_text(encoding="utf-8"),
        )

        # Re-running must reuse both bare clone and existing worktree.
        ws_again = self.pipeline.prepare_entry(entry)
        self.assertFalse(ws_again.cloned_now)
        self.assertFalse(ws_again.worktree_created_now)
        self.assertEqual(ws_again.worktree_path, ws.worktree_path)
        self.assertEqual(ws_again.resolved_commit, self.commits["fix"])

    def test_supports_switching_checkout_target_to_parent_and_head(self) -> None:
        entry = self._make_btr_entry()
        ws_fix = self.pipeline.prepare_entry(entry, checkout_target=CheckoutTarget.FIX_COMMIT)
        self.assertIn(
            'state = "fixed"',
            (ws_fix.worktree_path / "App.java").read_text(encoding="utf-8"),
        )

        ws_parent = self.pipeline.prepare_entry(
            entry, checkout_target=CheckoutTarget.FIX_PARENT
        )
        self.assertEqual(ws_parent.resolved_commit, self.commits["intro"])
        self.assertFalse(ws_parent.worktree_created_now)
        self.assertIn(
            'state = "vulnerable"',
            (ws_parent.worktree_path / "App.java").read_text(encoding="utf-8"),
        )

        ws_head = self.pipeline.prepare_entry(
            entry, checkout_target=CheckoutTarget.DEFAULT_HEAD
        )
        self.assertEqual(ws_head.resolved_commit, self.commits["head"])
        self.assertIn(
            'state = "latest"',
            (ws_head.worktree_path / "App.java").read_text(encoding="utf-8"),
        )

    def test_isolates_worktrees_across_datasets_sharing_same_cve_and_repo(self) -> None:
        btr_entry = self._make_btr_entry(cve="CVE-2026-9999")
        oracle_entry = self._make_oracle_entry(cve="CVE-2026-9999")

        result = self.pipeline.run([btr_entry, oracle_entry])
        self.assertEqual(result.succeeded, 2)
        self.assertEqual(result.failed, 0)

        ws_btr, ws_oracle = result.workspaces
        self.assertEqual(ws_btr.clone_path, ws_oracle.clone_path)
        self.assertNotEqual(ws_btr.worktree_path, ws_oracle.worktree_path)
        self.assertTrue(ws_btr.cloned_now)
        self.assertFalse(ws_oracle.cloned_now)
        self.assertEqual(len(result.by_cve()["CVE-2026-9999"]), 2)

    def test_falls_back_to_duplicated_fixing_commit(self) -> None:
        entry = self._make_oracle_entry(
            cve="CVE-2026-0002",
            fixing="0000000000000000000000000000000000000000",
            duplicated_fixing=(self.commits["fix"],),
        )
        ws = self.pipeline.prepare_entry(entry)
        self.assertEqual(ws.resolved_commit, self.commits["fix"])
        self.assertEqual(ws.target_ref, self.commits["fix"])

    def test_parallel_run_with_shared_repository_is_thread_safe(self) -> None:
        entries = [self._make_btr_entry(cve=f"CVE-2026-100{i}") for i in range(6)]
        result = self.pipeline.run(entries, max_workers=4)

        self.assertEqual(result.succeeded, 6)
        self.assertEqual(result.failed, 0)
        self.assertEqual(
            [ws.entry.cve_id for ws in result.workspaces],
            [entry.cve_id for entry in entries],
        )
        self.assertEqual(sum(1 for ws in result.workspaces if ws.cloned_now), 1)
        self.assertEqual(len({ws.worktree_path for ws in result.workspaces}), 6)

    def test_isolates_failures_and_supports_fail_fast(self) -> None:
        valid = self._make_btr_entry(cve="CVE-2026-2001")
        missing_commit = self._make_btr_entry(
            cve="CVE-2026-2002",
            fixing=("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",),
        )
        missing_repo = VszzVerifiedOracleEntry(
            project="no-url",
            cve="CVE-2026-2003",
            cve_version_description="",
            cve_version_consistent=False,
            resolved_repository_url=None,
        )

        result = self.pipeline.run([valid, missing_commit, missing_repo])
        self.assertEqual(result.succeeded, 1)
        self.assertEqual(result.failed, 2)
        self.assertEqual(result.workspaces[0].entry.cve_id, "CVE-2026-2001")
        self.assertEqual(
            [(f.entry.cve_id, f.stage) for f in result.failures],
            [
                ("CVE-2026-2002", "commit_resolution"),
                ("CVE-2026-2003", "validation"),
            ],
        )

        with self.assertRaises(RepositoryPipelineError):
            self.pipeline.run([missing_repo], fail_fast=True)

    def test_remove_worktree_cleans_directory_and_git_metadata(self) -> None:
        entry = self._make_btr_entry(cve="CVE-2026-3001")
        ws = self.pipeline.prepare_entry(entry)
        self.assertTrue(ws.worktree_path.exists())

        self.pipeline.remove_worktree(ws)
        self.assertFalse(ws.worktree_path.exists())
        with Repo(ws.clone_path) as bare_repo:
            porcelain = bare_repo.git.worktree("list", "--porcelain")
        self.assertNotIn(str(ws.worktree_path.resolve()), porcelain)

    def test_default_worktree_path_anonymizes_cve_and_writes_lookup_index(self) -> None:
        entry = self._make_btr_entry(cve="CVE-2026-4444")
        ws = self.pipeline.prepare_entry(entry)

        # Default anonymized naming hides both CVE ID and dataset name from cwd,
        # while keeping the fixing commit prefix as a traceable reference.
        self.assertNotIn("CVE-2026-4444", str(ws.worktree_path))
        self.assertNotIn("back_to_the_roots", str(ws.worktree_path))
        self.assertTrue(ws.worktree_path.name.startswith(f"fix_{self.commits['fix'][:8]}_"))

        self.assertTrue(self.pipeline.worktree_index_path.is_file())
        index = json.loads(self.pipeline.worktree_index_path.read_text(encoding="utf-8"))
        self.assertIn(ws.worktree_path.name, index)
        self.assertEqual(index[ws.worktree_path.name]["cve_id"], "CVE-2026-4444")
        self.assertEqual(index[ws.worktree_path.name]["source_dataset"], "back_to_the_roots")

        # Explicit naming remains available when explicitly requested.
        explicit_pipeline = RepositoryPipeline(
            self.root / "explicit_repo",
            worktree_naming=WorktreeNamingMode.EXPLICIT,
        )
        explicit_ws = explicit_pipeline.prepare_entry(entry)
        self.assertEqual(explicit_ws.worktree_path.name, "CVE-2026-4444")
        self.assertEqual(explicit_ws.worktree_path.parent.name, "back_to_the_roots")


if __name__ == "__main__":
    unittest.main()
