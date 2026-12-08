"""Unit and integration tests for SZZ dataset models, enrichers, loaders, and registry."""

from __future__ import annotations

from pathlib import Path
import unittest

from szz_agent.datasets import (
    BackToTheRootsEntry,
    BackToTheRootsLoader,
    CommitDiffStats,
    DEFAULT_DATASET_REGISTRY,
    DatasetRegistry,
    DatasetSpec,
    VszzVerifiedOracleEntry,
    VszzVerifiedOracleLoader,
)
from szz_agent.domain import DatasetEntry
from szz_agent.ports import DatasetLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPO_ROOT / "dataset"
BTR_DATASET_PATH = (
    DATASET_ROOT / "back_to_the_roots" / "tool_assisted_manual_dataset.json"
)
VSZZ_ORACLE_PATH = DATASET_ROOT / "vszz" / "v-szz-verified_oracle.json"


class AbstractContractsTest(unittest.TestCase):
    def test_abstract_classes_cannot_be_instantiated_directly(self) -> None:
        with self.assertRaises(TypeError):
            DatasetEntry()  # type: ignore[abstract]

        with self.assertRaises(TypeError):
            DatasetLoader()  # type: ignore[abstract]


class BackToTheRootsEntryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entries = BackToTheRootsLoader().load(BTR_DATASET_PATH)
        cls.by_cve = {entry.cve_id: entry for entry in cls.entries}

    def test_loads_all_entries_and_satisfies_generic_contract(self) -> None:
        self.assertEqual(len(self.entries), 100)
        for entry in self.entries:
            self.assertIsInstance(entry, DatasetEntry)
            self.assertIsInstance(entry, BackToTheRootsEntry)
            self.assertEqual(entry.source_dataset, "back_to_the_roots")
            self.assertTrue(entry.cve_id.startswith("CVE-"))
            self.assertTrue(entry.project_name)
            self.assertIsNotNone(entry.repository_url)
            self.assertGreaterEqual(len(entry.cwes), 1)
            self.assertGreaterEqual(len(entry.fixing_commits), 1)
            self.assertEqual(len(entry.inducing_commits), 1)

            generic = entry.to_generic_dict()
            self.assertEqual(
                set(generic.keys()),
                {
                    "source_dataset",
                    "cve_id",
                    "project_name",
                    "repository_url",
                    "cwes",
                    "fixing_commits",
                    "inducing_commits",
                },
            )

    def test_parses_first_entry_fields_and_stats(self) -> None:
        entry = self.by_cve["CVE-2017-2617"]
        self.assertEqual(entry.cwe, "CWE-434")
        self.assertEqual(entry.cwes, ("CWE-434", "CWE-20"))
        self.assertEqual(entry.project_name, "hawtio")
        self.assertEqual(entry.repository_url, "https://github.com/hawtio/hawtio")
        self.assertEqual(
            entry.fixing_commits,
            ("8cf6848f4d4d4917a4551c9aa49dc00f699eb569",),
        )
        self.assertEqual(
            entry.inducing_commits,
            ("fb3c03549e0c06dedef5eb97e8a1965369689fe1",),
        )
        self.assertEqual(
            entry.intro_stats["fb3c03549e0c06dedef5eb97e8a1965369689fe1"],
            CommitDiffStats(added=474, deleted=44),
        )
        self.assertEqual(entry.days_between, 1085)

    def test_enriches_missing_cwe_from_manual_cwe_csv(self) -> None:
        enriched = self.by_cve["CVE-2018-18389"]
        self.assertEqual(enriched.cwe, "CWE-287")
        self.assertEqual(enriched.cwes, ("CWE-287",))

        raw_only = {
            e.cve_id: e
            for e in BackToTheRootsLoader(auto_discover_siblings=False).load(
                BTR_DATASET_PATH
            )
        }
        self.assertIsNone(raw_only["CVE-2018-18389"].cwe)
        self.assertEqual(raw_only["CVE-2018-18389"].cwes, ())

    def test_handles_zero_stats_edge_case(self) -> None:
        entry = self.by_cve["CVE-2019-11272"]
        self.assertEqual(entry.intro_stats, {})
        self.assertEqual(entry.fixing_stats, {})

    def test_normalizes_and_canonicalizes_repository_urls(self) -> None:
        entry = self.by_cve["CVE-2014-8122"]
        self.assertEqual(entry.repository, "https://github.com/weld/core.git")
        self.assertEqual(entry.repository_url, "https://github.com/weld/core")
        self.assertEqual(entry.project_name, "core")
        self.assertEqual(len(entry.fixing_commits), 3)

        canonical_repos = {e.repository_url for e in self.entries}
        self.assertEqual(len(canonical_repos), 64)


class VszzVerifiedOracleEntryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entries = VszzVerifiedOracleLoader().load(VSZZ_ORACLE_PATH)
        cls.by_cve = {entry.cve_id: entry for entry in cls.entries}

    def test_loads_all_entries_with_100_percent_resolved_repositories(self) -> None:
        self.assertEqual(len(self.entries), 72)
        sources_count: dict[str | None, int] = {}
        cwe_count = 0
        for entry in self.entries:
            self.assertIsInstance(entry, DatasetEntry)
            self.assertIsInstance(entry, VszzVerifiedOracleEntry)
            self.assertEqual(entry.source_dataset, "vszz_verified_oracle")
            self.assertTrue(entry.cve_id.startswith("CVE-"))
            self.assertTrue(entry.project_name)
            self.assertIsNotNone(entry.repository_url)
            self.assertTrue(entry.repository_url.startswith("http"))
            self.assertGreaterEqual(len(entry.fixing_commits), 1)
            self.assertGreaterEqual(len(entry.candidate_inducing_commits), 1)
            sources_count[entry.repository_resolution_source] = (
                sources_count.get(entry.repository_resolution_source, 0) + 1
            )
            if entry.cwes:
                cwe_count += 1

        self.assertEqual(sources_count, {"vszz_cve": 71, "known_fallback": 1})
        self.assertEqual(cwe_count, 70)

        unique_projects = {e.project_name for e in self.entries}
        self.assertEqual(len(unique_projects), 41)

    def test_resolves_blynk_server_via_known_fallback_and_supports_disabling(self) -> None:
        blynk = self.by_cve["CVE-2018-17785"]
        self.assertEqual(blynk.project_name, "blynk-server")
        self.assertEqual(blynk.repository_url, "https://github.com/blynkkk/blynk-server")
        self.assertEqual(blynk.repository_resolution_source, "known_fallback")

        raw_only = {
            e.cve_id: e
            for e in VszzVerifiedOracleLoader(
                auto_discover_siblings=False,
                use_known_fallbacks=False,
            ).load(VSZZ_ORACLE_PATH)
        }
        self.assertIsNone(raw_only["CVE-2018-17785"].repository_url)
        self.assertIsNone(raw_only["CVE-2015-1830"].repository_url)
        self.assertEqual(raw_only["CVE-2015-1830"].cwes, ())

    def test_supports_explicit_project_override(self) -> None:
        entries = VszzVerifiedOracleLoader(
            project_repository_overrides={
                "blynk-server": "https://github.com/custom/blynk-server.git"
            }
        ).load(VSZZ_ORACLE_PATH)
        blynk = next(e for e in entries if e.cve_id == "CVE-2018-17785")
        self.assertEqual(blynk.repository_url, "https://github.com/custom/blynk-server")
        self.assertEqual(blynk.repository_resolution_source, "override")

    def test_handles_fase_typo_in_is_version_correct(self) -> None:
        entry = self.by_cve["CVE-2013-0239"]
        matching = [
            ic
            for fd in entry.fixing_details
            for ic in fd.inducing_commits
            if ic.commit_id == "956ea048b6390f57f2ea68d78139e7c61404c4e1"
        ]
        self.assertEqual(len(matching), 1)
        self.assertFalse(matching[0].is_version_correct)
        self.assertFalse(matching[0].is_true_inducing)

    def test_handles_float_manual_annotated_version(self) -> None:
        entry = self.by_cve["CVE-2017-1000390"]
        matching = [
            ic
            for fd in entry.fixing_details
            for ic in fd.inducing_commits
            if ic.commit_id == "2424cec7a099fe4392f052a754fadc28de9f8d86"
        ]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0].manual_annotated_version, "1.26")

    def test_parses_comma_separated_duplicates_tags_and_cwes(self) -> None:
        entry = self.by_cve["CVE-2015-1830"]
        self.assertTrue(entry.cve_version_consistent)
        self.assertEqual(entry.repository_url, "https://github.com/apache/activemq")
        self.assertEqual(entry.cwes, ("CWE-22",))
        first_detail = entry.fixing_details[0]
        self.assertEqual(
            first_detail.duplicated_fixing_commits,
            ("f8e778ea98c1f6dde7c2ea45541e964e6376ace3",),
        )
        tagged_commit = first_detail.inducing_commits[1]
        self.assertIn("activemq-5.11.1", tagged_commit.affected_version_tags)

        multi_cwe = self.by_cve["CVE-2018-1000054"]
        self.assertEqual(multi_cwe.cwes, ("CWE-611", "CWE-918"))


class DatasetRegistryAndPolymorphicTest(unittest.TestCase):
    def test_unified_processing_via_default_registry(self) -> None:
        self.assertEqual(
            DEFAULT_DATASET_REGISTRY.names(),
            ("back_to_the_roots", "vszz"),
        )
        entries = DEFAULT_DATASET_REGISTRY.load_entries(DATASET_ROOT)
        self.assertEqual(len(entries), 172)
        self.assertTrue(all(entry.repository_url is not None for entry in entries))

        sources = {entry.to_generic_dict()["source_dataset"] for entry in entries}
        self.assertEqual(sources, {"back_to_the_roots", "vszz_verified_oracle"})

    def test_registry_filtering_and_custom_registration(self) -> None:
        filtered = DEFAULT_DATASET_REGISTRY.load_entries(
            DATASET_ROOT,
            dataset_choice="back_to_the_roots",
            cve_filter={"cve-2017-2617"},
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].cve_id, "CVE-2017-2617")

        limited = DEFAULT_DATASET_REGISTRY.load_entries(DATASET_ROOT, limit=5)
        self.assertEqual(len(limited), 5)

        custom_registry = DatasetRegistry()
        custom_registry.register(
            DatasetSpec(
                name="custom_btr",
                relative_path=Path("back_to_the_roots/tool_assisted_manual_dataset.json"),
                loader_factory=BackToTheRootsLoader,
            )
        )
        self.assertEqual(
            len(custom_registry.load_entries(DATASET_ROOT, dataset_choice="custom_btr")),
            100,
        )
        with self.assertRaises(KeyError):
            custom_registry.get("nonexistent")


if __name__ == "__main__":
    unittest.main()
