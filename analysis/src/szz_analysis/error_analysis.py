"""Git-grounded qualitative error analysis utilities for SZZ experiment runs.

Inspects local bare clones (or worktrees) under `repository/` to classify false
positives and misses by their topological, temporal, and structural relationship
to ground-truth inducing commits and fixing commits.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess
from typing import Any
from urllib.parse import urlparse

import pandas as pd

from szz_analysis.models import PredictionRecord
from szz_analysis.scoring import DEFAULT_SCORER, PredictionScorer, _as_prediction_record
from szz_analysis.trajectory import DEFAULT_STRATEGY_CLASSIFIER, SearchStrategyClassifier

# Mirror aliases kept consistent with `szz_agent.domain.urls.DEFAULT_MIRROR_ALIASES`
# so `szz-analysis` remains independent of `szz-agent`.
DEFAULT_MIRROR_ALIASES: dict[str, str] = {
    "https://git-wip-us.apache.org/repos/asf/activemq-apollo": "https://github.com/apache/activemq-apollo",
    "https://git-wip-us.apache.org/repos/asf/camel": "https://github.com/apache/camel",
    "https://git-wip-us.apache.org/repos/asf/cxf": "https://github.com/apache/cxf",
    "https://git-wip-us.apache.org/repos/asf/tomee": "https://github.com/apache/tomee",
    "https://gitbox.apache.org/repos/asf/cordova-plugin-file-transfer": "https://github.com/apache/cordova-plugin-file-transfer",
    "https://gitbox.apache.org/repos/asf/hbase": "https://github.com/apache/hbase",
    "https://gitbox.apache.org/repos/asf/struts": "https://github.com/apache/struts",
    "https://gitbox.apache.org/repos/asf/tapestry-5": "https://github.com/apache/tapestry-5",
    "http://git.bouncycastle.org/repositories/bc-java": "https://github.com/bcgit/bc-java",
    "https://android.googlesource.com/platform/external/conscrypt": "https://github.com/google/conscrypt",
    "https://github.com/eclipse/vert.x": "https://github.com/eclipse-vertx/vert.x",
    "https://github.com/beobal/cassandra": "https://github.com/apache/cassandra",
}

REFACTORING_SUBJECT_RE = re.compile(
    r"\b(refactor\w*|renam\w*|mov(?:e|ed|ing)|reorganiz\w*|format\w*|cleanup|clean\s*up|"
    r"migrat\w*|checkstyle|whitespace|reformat\w*|restructur\w*|import\s+from\s+svn)\b",
    flags=re.IGNORECASE,
)

LARGE_COMMIT_FILE_THRESHOLD = 20


def _slugify_segment(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "unknown"


def _normalize_repo_url(url: str | None) -> str | None:
    if not url or not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = re.sub(r"/+", "/", parsed.path).rstrip("/")
    path = re.sub(r"\.git$", "", path, flags=re.IGNORECASE)
    if scheme and netloc:
        return f"{scheme}://{netloc}{path.lower()}"
    return re.sub(r"\.git$", "", cleaned.rstrip("/"), flags=re.IGNORECASE).lower()


def resolve_bare_clone_path(
    repository_url: str | None,
    repository_root: str | Path,
    *,
    source_dataset: str | None = None,
    cve_id: str | None = None,
) -> Path | None:
    """Resolve the local Git bare clone (or worktree fallback) for a prediction record."""
    root = Path(repository_root)
    if repository_url:
        normalized = _normalize_repo_url(repository_url)
        canonical = DEFAULT_MIRROR_ALIASES.get(normalized or "", normalized or repository_url.strip())
        parsed = urlparse(canonical)
        parts: list[str] = []
        if parsed.netloc:
            parts.append(_slugify_segment(parsed.netloc))
        if parsed.path:
            for seg in parsed.path.strip("/").split("/"):
                if seg:
                    parts.append(_slugify_segment(seg))
        if not parts:
            parts.append(_slugify_segment(canonical))
        slug = "__".join(parts)
        bare_path = root / "clones" / f"{slug}.git"
        if bare_path.is_dir():
            return bare_path

    if source_dataset and cve_id:
        index_path = root / "worktree_index.json"
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                if isinstance(index, dict):
                    for item in index.values():
                        if (
                            isinstance(item, dict)
                            and item.get("source_dataset") == source_dataset
                            and item.get("cve_id") == cve_id
                        ):
                            wt_from_index = Path(str(item.get("worktree_path", "")))
                            if wt_from_index.is_dir():
                                return wt_from_index
            except (OSError, json.JSONDecodeError):
                pass

        wt_path = (
            root
            / "worktrees"
            / _slugify_segment(source_dataset)
            / _slugify_segment(cve_id)
        )
        if wt_path.is_dir():
            return wt_path

    return None


@dataclass(frozen=True)
class CommitMetadata:
    """Metadata extracted from a local Git repository for a single commit."""

    sha: str
    exists: bool
    timestamp: int | None = None
    iso_date: str | None = None
    subject: str = ""
    num_parents: int = 0
    files_changed: frozenset[str] = frozenset()
    added_files: frozenset[str] = frozenset()
    renamed_files: frozenset[str] = frozenset()
    insertions: int = 0
    deletions: int = 0

    @property
    def is_merge(self) -> bool:
        return self.num_parents > 1

    @property
    def is_root_commit(self) -> bool:
        return self.exists and self.num_parents == 0

    @property
    def num_files_changed(self) -> int:
        return len(self.files_changed)


def _run_git(repo_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_path), *args],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )


@lru_cache(maxsize=4096)
def inspect_commit(repo_path_str: str, sha: str) -> CommitMetadata:
    """Inspect a commit in a local Git repository (cached by repo path and SHA)."""
    repo_path = Path(repo_path_str)
    clean_sha = sha.strip()
    if not clean_sha:
        return CommitMetadata(sha=clean_sha, exists=False)

    show_proc = _run_git(
        repo_path,
        "show",
        "-s",
        "--format=%H%x1f%ct%x1f%P%x1f%s",
        clean_sha,
    )
    if show_proc.returncode != 0 or not show_proc.stdout.strip():
        return CommitMetadata(sha=clean_sha, exists=False)

    parts = show_proc.stdout.strip().split("\x1f", 3)
    full_sha = parts[0].strip() if len(parts) > 0 else clean_sha
    ts = int(parts[1]) if len(parts) > 1 and parts[1].strip().isdigit() else None
    parents = parts[2].strip().split() if len(parts) > 2 and parts[2].strip() else []
    subject = parts[3].strip() if len(parts) > 3 else ""
    iso_date = (
        datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        if ts is not None
        else None
    )

    # Files & status (additions, renames, modifications).
    # For merge commits, diff against first parent (-m --first-parent) to capture merged changes.
    name_status_args = [
        "diff-tree",
        "--no-commit-id",
        "--name-status",
        "-r",
        "-M",
        "--root",
    ]
    if len(parents) > 1:
        name_status_args.extend(["-m", "--first-parent"])
    name_status_args.append(full_sha)
    ns_proc = _run_git(repo_path, *name_status_args)

    files: set[str] = set()
    added: set[str] = set()
    renamed: set[str] = set()
    if ns_proc.returncode == 0:
        for line in ns_proc.stdout.splitlines():
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            status_code = cols[0].strip()
            if status_code.startswith("R") and len(cols) >= 3:
                files.add(cols[1])
                files.add(cols[2])
                renamed.add(cols[1])
                renamed.add(cols[2])
            else:
                path = cols[1]
                files.add(path)
                if status_code == "A":
                    added.add(path)

    # Insertions / deletions via --numstat
    numstat_args = ["diff-tree", "--no-commit-id", "--numstat", "-r", "--root"]
    if len(parents) > 1:
        numstat_args.extend(["-m", "--first-parent"])
    numstat_args.append(full_sha)
    stat_proc = _run_git(repo_path, *numstat_args)

    insertions = 0
    deletions = 0
    if stat_proc.returncode == 0:
        for line in stat_proc.stdout.splitlines():
            cols = line.split("\t")
            if len(cols) >= 2:
                if cols[0].isdigit():
                    insertions += int(cols[0])
                if cols[1].isdigit():
                    deletions += int(cols[1])

    return CommitMetadata(
        sha=full_sha,
        exists=True,
        timestamp=ts,
        iso_date=iso_date,
        subject=subject,
        num_parents=len(parents),
        files_changed=frozenset(files),
        added_files=frozenset(added),
        renamed_files=frozenset(renamed),
        insertions=insertions,
        deletions=deletions,
    )


@lru_cache(maxsize=8192)
def is_ancestor(repo_path_str: str, ancestor_sha: str, descendant_sha: str) -> bool:
    """Return True if `ancestor_sha` is an ancestor of `descendant_sha`."""
    proc = _run_git(
        Path(repo_path_str),
        "merge-base",
        "--is-ancestor",
        ancestor_sha,
        descendant_sha,
    )
    return proc.returncode == 0


@lru_cache(maxsize=8192)
def rev_list_count(
    repo_path_str: str,
    older_sha: str,
    newer_sha: str,
    *,
    first_parent: bool = False,
) -> int | None:
    """Count commits reachable from `newer_sha` excluding `older_sha` (`older..newer`)."""
    args = ["rev-list", "--count"]
    if first_parent:
        args.append("--first-parent")
    args.append(f"{older_sha}..{newer_sha}")
    proc = _run_git(Path(repo_path_str), *args)
    if proc.returncode != 0:
        return None
    text = proc.stdout.strip()
    return int(text) if text.isdigit() else None


@lru_cache(maxsize=8192)
def find_merge_base(repo_path_str: str, sha_a: str, sha_b: str) -> str | None:
    """Return the merge-base commit SHA of two commits, or None if unrelated."""
    proc = _run_git(Path(repo_path_str), "merge-base", sha_a, sha_b)
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return out or None


def _normalized_subject(subject: str) -> str:
    cleaned = re.sub(r"\(#\d+\)", "", subject.strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _basenames(paths: frozenset[str]) -> frozenset[str]:
    return frozenset(Path(p).name for p in paths if p)


def _is_refactoring_like(meta: CommitMetadata) -> bool:
    return (
        meta.num_files_changed >= LARGE_COMMIT_FILE_THRESHOLD
        or bool(meta.renamed_files)
        or bool(REFACTORING_SUBJECT_RE.search(meta.subject))
    )


def classify_git_relation(
    repo_path: Path | None,
    pred_sha: str,
    gt_sha: str | None,
    fix_sha: str | None,
) -> dict[str, Any]:
    """Inspect and classify the Git DAG relationship between a predicted commit and ground truth."""
    if not gt_sha:
        return {
            "git_relation": "empty_ground_truth",
            "commits_between": None,
            "first_parent_distance": None,
            "days_diff": None,
            "gt_to_fix_days": None,
            "pred_to_fix_days": None,
            "pred_exists": None,
            "gt_exists": None,
            "pred_date": None,
            "gt_date": None,
            "fix_date": None,
            "pred_subject": "",
            "gt_subject": "",
            "fix_subject": "",
            "pred_num_files": None,
            "gt_num_files": None,
            "pred_churn": None,
            "gt_churn": None,
            "files_overlap_count": None,
            "files_jaccard": None,
            "pred_touches_fix_files": None,
            "gt_touches_fix_files": None,
            "pred_touches_fix_basename": None,
            "gt_touches_fix_basename": None,
            "pred_creates_fix_file": None,
            "gt_creates_fix_file": None,
            "pred_is_merge": None,
            "gt_is_merge": None,
            "pred_is_root": None,
            "gt_is_root": None,
            "pred_refactoring_like": None,
            "gt_refactoring_like": None,
            "same_subject": False,
            "pred_matches_gt_short_prefix": False,
            "pred_after_fix": None,
        }

    if repo_path is None or not repo_path.is_dir():
        return {"git_relation": "repo_missing"}

    repo_str = str(repo_path)
    pred_meta = inspect_commit(repo_str, pred_sha)
    gt_meta = inspect_commit(repo_str, gt_sha)
    fix_meta = inspect_commit(repo_str, fix_sha) if fix_sha else CommitMetadata(sha="", exists=False)

    if not pred_meta.exists:
        relation = "pred_sha_not_found"
    elif not gt_meta.exists:
        relation = "gt_sha_not_found"
    elif pred_meta.sha == gt_meta.sha:
        relation = "exact_match"
    elif fix_meta.exists and pred_meta.sha == fix_meta.sha:
        relation = "pred_equals_fix"
    elif fix_meta.exists and is_ancestor(repo_str, fix_meta.sha, pred_meta.sha):
        relation = "pred_after_fix"
    elif is_ancestor(repo_str, pred_meta.sha, gt_meta.sha):
        relation = "pred_is_ancestor_of_gt"
    elif is_ancestor(repo_str, gt_meta.sha, pred_meta.sha):
        relation = "pred_is_descendant_of_gt"
    else:
        relation = "divergent_branch"

    commits_between: int | None = None
    first_parent_distance: int | None = None
    if relation == "exact_match":
        commits_between = 0
        first_parent_distance = 0
    elif relation == "pred_is_ancestor_of_gt":
        commits_between = rev_list_count(repo_str, pred_meta.sha, gt_meta.sha)
        first_parent_distance = rev_list_count(
            repo_str, pred_meta.sha, gt_meta.sha, first_parent=True
        )
    elif relation == "pred_is_descendant_of_gt":
        commits_between = rev_list_count(repo_str, gt_meta.sha, pred_meta.sha)
        first_parent_distance = rev_list_count(
            repo_str, gt_meta.sha, pred_meta.sha, first_parent=True
        )
    elif relation == "divergent_branch":
        mb = find_merge_base(repo_str, pred_meta.sha, gt_meta.sha)
        if mb:
            d1 = rev_list_count(repo_str, mb, pred_meta.sha)
            d2 = rev_list_count(repo_str, mb, gt_meta.sha)
            if d1 is not None and d2 is not None:
                commits_between = d1 + d2

    days_diff: float | None = None
    if pred_meta.timestamp is not None and gt_meta.timestamp is not None:
        days_diff = round((pred_meta.timestamp - gt_meta.timestamp) / 86400.0, 2)

    gt_to_fix_days: float | None = None
    pred_to_fix_days: float | None = None
    if fix_meta.timestamp is not None:
        if gt_meta.timestamp is not None:
            gt_to_fix_days = round((fix_meta.timestamp - gt_meta.timestamp) / 86400.0, 2)
        if pred_meta.timestamp is not None:
            pred_to_fix_days = round((fix_meta.timestamp - pred_meta.timestamp) / 86400.0, 2)

    overlap = pred_meta.files_changed & gt_meta.files_changed
    union = pred_meta.files_changed | gt_meta.files_changed
    jaccard = round(len(overlap) / len(union), 4) if union else 0.0

    fix_files = fix_meta.files_changed
    fix_basenames = _basenames(fix_files)
    pred_touches_fix = bool(pred_meta.files_changed & fix_files) if fix_files else None
    gt_touches_fix = bool(gt_meta.files_changed & fix_files) if fix_files else None
    pred_touches_fix_basename = (
        bool(_basenames(pred_meta.files_changed) & fix_basenames) if fix_basenames else None
    )
    gt_touches_fix_basename = (
        bool(_basenames(gt_meta.files_changed) & fix_basenames) if fix_basenames else None
    )
    pred_creates_fix_file = bool(pred_meta.added_files & fix_files) if fix_files else None
    gt_creates_fix_file = bool(gt_meta.added_files & fix_files) if fix_files else None

    same_subject = bool(
        pred_meta.subject
        and gt_meta.subject
        and _normalized_subject(pred_meta.subject) == _normalized_subject(gt_meta.subject)
    )
    pred_matches_gt_short_prefix = bool(
        len(pred_sha.strip()) >= 7
        and len(gt_sha.strip()) >= 7
        and pred_sha.strip().lower()[:7] == gt_sha.strip().lower()[:7]
        and pred_sha.strip().lower() != gt_sha.strip().lower()
    )

    return {
        "git_relation": relation,
        "commits_between": commits_between,
        "first_parent_distance": first_parent_distance,
        "days_diff": days_diff,
        "gt_to_fix_days": gt_to_fix_days,
        "pred_to_fix_days": pred_to_fix_days,
        "pred_exists": pred_meta.exists,
        "gt_exists": gt_meta.exists,
        "pred_date": pred_meta.iso_date,
        "gt_date": gt_meta.iso_date,
        "fix_date": fix_meta.iso_date,
        "pred_subject": pred_meta.subject,
        "gt_subject": gt_meta.subject,
        "fix_subject": fix_meta.subject,
        "pred_num_files": pred_meta.num_files_changed if pred_meta.exists else None,
        "gt_num_files": gt_meta.num_files_changed if gt_meta.exists else None,
        "pred_churn": (pred_meta.insertions + pred_meta.deletions) if pred_meta.exists else None,
        "gt_churn": (gt_meta.insertions + gt_meta.deletions) if gt_meta.exists else None,
        "files_overlap_count": len(overlap) if (pred_meta.exists and gt_meta.exists) else None,
        "files_jaccard": jaccard if (pred_meta.exists and gt_meta.exists) else None,
        "pred_touches_fix_files": pred_touches_fix,
        "gt_touches_fix_files": gt_touches_fix,
        "pred_touches_fix_basename": pred_touches_fix_basename,
        "gt_touches_fix_basename": gt_touches_fix_basename,
        "pred_creates_fix_file": pred_creates_fix_file,
        "gt_creates_fix_file": gt_creates_fix_file,
        "pred_is_merge": pred_meta.is_merge if pred_meta.exists else None,
        "gt_is_merge": gt_meta.is_merge if gt_meta.exists else None,
        "pred_is_root": pred_meta.is_root_commit if pred_meta.exists else None,
        "gt_is_root": gt_meta.is_root_commit if gt_meta.exists else None,
        "pred_refactoring_like": _is_refactoring_like(pred_meta) if pred_meta.exists else None,
        "gt_refactoring_like": _is_refactoring_like(gt_meta) if gt_meta.exists else None,
        "same_subject": same_subject,
        "pred_matches_gt_short_prefix": pred_matches_gt_short_prefix,
        "pred_after_fix": relation == "pred_after_fix",
    }


def assign_error_mode(row: Mapping[str, Any]) -> str:
    """Assign an interpretable failure-mode taxonomy label to a false-positive pair."""
    if row.get("entry_outcome") == "partial_match":
        return "partial_match_overprediction"

    relation = row.get("git_relation")
    if relation == "empty_ground_truth":
        return "empty_gt_false_alarm"
    if relation == "pred_sha_not_found":
        if row.get("pred_matches_gt_short_prefix"):
            return "sha_completion_hallucination"
        return "hallucinated_sha"
    if relation in {"pred_equals_fix", "pred_after_fix"}:
        return "invalid_or_post_fix_sha"
    if relation == "pred_is_ancestor_of_gt":
        if row.get("pred_creates_fix_file") or row.get("pred_is_root"):
            return "deeper_than_gt_file_creation"
        return "deeper_than_gt_earlier_commit"
    if relation == "pred_is_descendant_of_gt":
        if row.get("pred_refactoring_like") or row.get("pred_is_merge"):
            return "shallower_than_gt_refactoring_or_large"
        return "shallower_than_gt_intermediate_edit"
    if relation == "divergent_branch":
        if row.get("same_subject"):
            return "divergent_branch_cherry_pick"
        if (row.get("files_overlap_count") or 0) > 0:
            return "divergent_branch_same_files"
        return "divergent_branch_different_files"
    return str(relation or "unknown")


def _gt_mentioned_in_tool_inputs(record_dict: Mapping[str, Any], gt_sha: str | None) -> bool:
    """Check whether the ground-truth SHA prefix (>=7 chars) appeared in any tool input."""
    if not gt_sha:
        return False
    prefix = gt_sha.strip().lower()[:7]
    if len(prefix) < 7:
        return False
    for tc in record_dict.get("tool_calls") or ():
        tool_input = tc.get("tool_input") if isinstance(tc, Mapping) else getattr(tc, "tool_input", None)
        if tool_input and prefix in str(tool_input).lower():
            return True
    return False


def build_error_analysis_dataframe(
    records: Iterable[PredictionRecord | Mapping[str, Any]],
    repository_root: str | Path,
    *,
    scorer: PredictionScorer = DEFAULT_SCORER,
    classifier: SearchStrategyClassifier = DEFAULT_STRATEGY_CLASSIFIER,
) -> pd.DataFrame:
    """Build a per-false-positive Git-grounded error analysis DataFrame.

    Each row represents one false-positive predicted commit (from either a complete
    miss, a partial match with extra commits, or an empty-ground-truth false alarm),
    paired against its closest ground-truth commit (in all current benchmarks GT has
    at most 1 commit).
    """
    rows: list[dict[str, Any]] = []

    for raw in records:
        rec = _as_prediction_record(raw)
        raw_dict: Mapping[str, Any] = raw if isinstance(raw, Mapping) else rec.model_dump()
        score = scorer.score(rec)

        if score.exact_match:
            continue

        if not score.has_ground_truth:
            entry_outcome = "empty_gt_false_alarm"
        elif score.any_match:
            entry_outcome = "partial_match"
        else:
            entry_outcome = "full_miss"

        repo_url = raw_dict.get("repository_url")
        fix_sha = raw_dict.get("resolved_commit")
        if not fix_sha:
            fixes = raw_dict.get("fixing_commits") or ()
            fix_sha = fixes[0] if fixes else None

        repo_path = resolve_bare_clone_path(
            repo_url,
            repository_root,
            source_dataset=rec.source_dataset,
            cve_id=rec.cve_id,
        )

        # Trajectory indicators for RQ2/RQ3 cross-tabulation
        calls = rec.tool_calls
        git_subs = [sub for tc in calls for sub in tc.git_subcommands]
        used_blame = any(sub in {"blame", "annotate"} for sub in git_subs)
        used_log = any(sub in {"log", "rev-list"} for sub in git_subs)
        hist_before_blame = classifier.used_history_before_blame(calls)

        gt_list = list(rec.ground_truth_inducing_commits)
        fp_commits = [c for c in rec.predicted_commits if c.lower() not in rec.ground_truth_set]

        if not fp_commits:
            # Edge case: missed GT because predicted_commits was empty or strict subset of GT
            gt_sha = gt_list[0] if gt_list else None
            rows.append(
                {
                    "source_dataset": rec.source_dataset,
                    "cve_id": rec.cve_id,
                    "project_name": rec.project_name,
                    "cwes": rec.cwes,
                    "entry_outcome": "zero_prediction" if not rec.predicted_commits else "underprediction",
                    "predicted_sha": None,
                    "ground_truth_sha": gt_sha,
                    "fixing_sha": fix_sha,
                    "num_predicted": score.num_predicted,
                    "num_ground_truth": score.num_ground_truth,
                    "git_relation": "missing_prediction",
                    "error_mode": "missing_prediction",
                    "used_git_blame": used_blame,
                    "used_git_log": used_log,
                    "history_before_blame": hist_before_blame,
                    "gt_mentioned_in_commands": _gt_mentioned_in_tool_inputs(raw_dict, gt_sha),
                    "num_turns": rec.num_turns,
                    "num_tool_calls": len(calls),
                    "duration_s": round(rec.duration_ms / 1000.0, 2),
                    "total_cost_usd": rec.total_cost_usd,
                    "reasoning": rec.reasoning,
                }
            )
            continue

        for fp_sha in fp_commits:
            # Pair with the ground-truth commit (if multiple GT exist, pick the closest in Git DAG)
            if not gt_list:
                gt_sha = None
                git_info = classify_git_relation(repo_path, fp_sha, None, fix_sha)
            else:
                candidates = [
                    (g, classify_git_relation(repo_path, fp_sha, g, fix_sha))
                    for g in gt_list
                ]
                gt_sha, git_info = min(
                    candidates,
                    key=lambda item: (
                        item[1].get("commits_between")
                        if item[1].get("commits_between") is not None
                        else 10**9
                    ),
                )

            row: dict[str, Any] = {
                "source_dataset": rec.source_dataset,
                "cve_id": rec.cve_id,
                "project_name": rec.project_name,
                "cwes": rec.cwes,
                "entry_outcome": entry_outcome,
                "predicted_sha": fp_sha,
                "ground_truth_sha": gt_sha,
                "fixing_sha": fix_sha,
                "num_predicted": score.num_predicted,
                "num_ground_truth": score.num_ground_truth,
                "used_git_blame": used_blame,
                "used_git_log": used_log,
                "history_before_blame": hist_before_blame,
                "gt_mentioned_in_commands": _gt_mentioned_in_tool_inputs(raw_dict, gt_sha),
                "num_turns": rec.num_turns,
                "num_tool_calls": len(calls),
                "duration_s": round(rec.duration_ms / 1000.0, 2),
                "total_cost_usd": rec.total_cost_usd,
                "reasoning": rec.reasoning,
                **git_info,
            }
            row["error_mode"] = assign_error_mode(row)
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_error_modes(error_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize false-positive counts and percentages by `error_mode` and dataset."""
    if error_df.empty:
        return pd.DataFrame()

    ct = pd.crosstab(error_df["error_mode"], error_df["source_dataset"], margins=True, margins_name="total")
    total_fps = int(ct.loc["total", "total"])
    ct["pct_of_fps"] = (ct["total"] / total_fps * 100.0).round(1)
    # Sort error modes descending by total, keeping 'total' row at bottom
    body = ct.drop(index="total").sort_values("total", ascending=False)
    return pd.concat([body, ct.loc[["total"]]])
