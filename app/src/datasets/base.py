"""Generic abstractions for vulnerability (SZZ) dataset entries."""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from collections.abc import Iterable, Iterator, Mapping
import csv
import json
from pathlib import Path
import re
from typing import Any, Generic, Self, TypeVar
from urllib.parse import urlparse


MIRROR_ALIASES: dict[str, str] = {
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


def normalize_repo_url(url: str | None) -> str | None:
    """Normalize a repository URL (strip `.git`, trailing slashes, and uppercase)."""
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


def canonical_repo_url(url: str | None) -> str | None:
    """Resolve known repository mirrors/aliases to a canonical URL."""
    normalized = normalize_repo_url(url)
    if normalized is None:
        return None
    return MIRROR_ALIASES.get(normalized, normalized)


def extract_project_name(url: str) -> str:
    """Extract the project name from a repository URL."""
    normalized = normalize_repo_url(url) or url.strip().rstrip("/")
    return normalized.rsplit("/", maxsplit=1)[-1]


def dedupe_preserve_order(items: Iterable[str]) -> tuple[str, ...]:
    """Remove duplicates while preserving insertion order and dropping blanks."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def split_csv_field(value: str | None) -> tuple[str, ...]:
    """Split a comma-separated string field into a deduplicated tuple."""
    if not value or not isinstance(value, str):
        return ()
    return dedupe_preserve_order(part for part in value.split(","))


def parse_bool_flag(value: Any, *, field_name: str = "flag") -> bool:
    """Parse boolean dataset flags (including known typos such as `'Fase'`)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "fase", "0", "no"}:
            return False
    raise ValueError(f"Invalid boolean value for '{field_name}': {value!r}")


def parse_cwe_list(value: Any) -> tuple[str, ...]:
    """Extract a deduplicated tuple of CWE IDs from a string, iterable, or list literal."""
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                return (text,)
            if isinstance(parsed, (list, tuple, set)):
                return dedupe_preserve_order(str(item) for item in parsed if item)
        return (text,)
    if isinstance(value, Iterable):
        return dedupe_preserve_order(str(item) for item in value if item)
    return ()


def load_cwe_csv_map(path: Path) -> dict[str, tuple[str, ...]]:
    """Load an auxiliary CSV with `cve` and `cwe` columns into a `cve_id -> tuple[cwe, ...]` map."""
    cwe_map: dict[str, tuple[str, ...]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            cve = str(row.get("cve", "")).strip()
            if not cve:
                continue
            cwes = parse_cwe_list(row.get("cwe"))
            if cwes:
                existing = cwe_map.get(cve, ())
                cwe_map[cve] = dedupe_preserve_order((*existing, *cwes))
    return cwe_map


class DatasetEntry(ABC):
    """Generic abstract contract for any SZZ dataset entry.

    Concrete dataset implementations inherit from this class and provide the
    canonical properties below so repositories, pipelines, and agents can
    process heterogeneous datasets uniformly.
    """

    @property
    @abstractmethod
    def source_dataset(self) -> str:
        """Identifier of the origin dataset for this entry."""

    @property
    @abstractmethod
    def cve_id(self) -> str:
        """CVE identifier of the vulnerability (e.g., `CVE-2017-2617`)."""

    @property
    @abstractmethod
    def project_name(self) -> str:
        """Target project/repository name."""

    @property
    @abstractmethod
    def repository_url(self) -> str | None:
        """Canonical Git repository URL, when available."""

    @property
    @abstractmethod
    def fixing_commits(self) -> tuple[str, ...]:
        """Fixing commit hashes."""

    @property
    @abstractmethod
    def inducing_commits(self) -> tuple[str, ...]:
        """Ground-truth vulnerability-introducing (inducing) commit hashes."""

    @property
    @abstractmethod
    def cwes(self) -> tuple[str, ...]:
        """CWE identifiers associated with the vulnerability, when available."""

    @classmethod
    @abstractmethod
    def from_raw(cls, record: Mapping[str, Any]) -> Self:
        """Build a typed entry instance from a raw dataset record."""

    def to_generic_dict(self) -> dict[str, Any]:
        """Serialize the entry into the generic dictionary schema shared by all datasets."""
        return {
            "source_dataset": self.source_dataset,
            "cve_id": self.cve_id,
            "project_name": self.project_name,
            "repository_url": self.repository_url,
            "cwes": list(self.cwes),
            "fixing_commits": list(self.fixing_commits),
            "inducing_commits": list(self.inducing_commits),
        }


T_Entry = TypeVar("T_Entry", bound=DatasetEntry)


class DatasetLoader(ABC, Generic[T_Entry]):
    """Abstract loader responsible for reading a dataset file into typed entries."""

    entry_cls: type[T_Entry]

    @abstractmethod
    def _read_raw_records(self, path: Path) -> Iterable[Mapping[str, Any]]:
        """Read raw records from the given dataset file."""

    def iter_entries(self, path: str | Path) -> Iterator[T_Entry]:
        """Yield parsed entries one by one."""
        dataset_path = Path(path)
        for record in self._read_raw_records(dataset_path):
            yield self.entry_cls.from_raw(record)

    def load(self, path: str | Path) -> list[T_Entry]:
        """Load all entries from the dataset file into memory."""
        return list(self.iter_entries(path))


class JsonListDatasetLoader(DatasetLoader[T_Entry]):
    """Concrete loader base for datasets stored as a top-level JSON array."""

    def _read_raw_records(self, path: Path) -> Iterable[Mapping[str, Any]]:
        with path.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
        if not isinstance(payload, list):
            raise ValueError(
                f"Expected a JSON list in {path}, got {type(payload).__name__}."
            )
        return payload
