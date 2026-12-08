"""Repository URL normalization, mirror alias resolution, and filesystem slug utilities."""

from __future__ import annotations

from collections.abc import Mapping
import re
from urllib.parse import urlparse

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

# Backwards-compatible constant alias.
MIRROR_ALIASES = DEFAULT_MIRROR_ALIASES


class RepositoryUrlNormalizer:
    """Normalizes Git URLs and resolves known repository mirrors to canonical URLs."""

    def __init__(self, mirror_aliases: Mapping[str, str] | None = None) -> None:
        raw_aliases = (
            DEFAULT_MIRROR_ALIASES if mirror_aliases is None else mirror_aliases
        )
        self._aliases: dict[str, str] = {
            self.normalize(src) or src: self.normalize(dst) or dst
            for src, dst in raw_aliases.items()
        }

    @staticmethod
    def normalize(url: str | None) -> str | None:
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

    def canonicalize(self, url: str | None) -> str | None:
        """Normalize and resolve known repository mirrors/aliases to a canonical URL."""
        normalized = self.normalize(url)
        if normalized is None:
            return None
        return self._aliases.get(normalized, normalized)

    def extract_project_name(self, url: str) -> str:
        """Extract the repository/project name segment from a URL."""
        normalized = self.normalize(url) or url.strip().rstrip("/")
        return normalized.rsplit("/", maxsplit=1)[-1]

    def clone_slug(self, url: str) -> str:
        """Derive a deterministic, collision-free bare clone directory slug from a URL.

        Example:
            `https://github.com/apache/struts.git` -> `github.com__apache__struts`
        """
        canonical = self.canonicalize(url) or url.strip()
        parsed = urlparse(canonical)
        parts: list[str] = []
        if parsed.netloc:
            parts.append(slugify_segment(parsed.netloc))
        if parsed.path:
            for segment in parsed.path.strip("/").split("/"):
                if segment:
                    parts.append(slugify_segment(segment))
        if not parts:
            parts.append(slugify_segment(canonical))
        return "__".join(parts)


DEFAULT_URL_NORMALIZER = RepositoryUrlNormalizer()


def slugify_segment(value: str) -> str:
    """Convert an arbitrary identifier into a filesystem-safe slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "unknown"


def normalize_repo_url(url: str | None) -> str | None:
    """Normalize a repository URL using the default normalizer."""
    return DEFAULT_URL_NORMALIZER.normalize(url)


def canonical_repo_url(url: str | None) -> str | None:
    """Canonicalize a repository URL using the default mirror aliases."""
    return DEFAULT_URL_NORMALIZER.canonicalize(url)


def extract_project_name(url: str) -> str:
    """Extract the project name from a repository URL."""
    return DEFAULT_URL_NORMALIZER.extract_project_name(url)


def repo_clone_slug(repo_url: str) -> str:
    """Derive a deterministic bare clone directory slug using the default normalizer."""
    return DEFAULT_URL_NORMALIZER.clone_slug(repo_url)
