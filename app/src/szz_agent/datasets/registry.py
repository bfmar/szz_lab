"""Dataset Registry / Factory for extensible, declarative dataset loading."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from szz_agent.datasets.back_to_the_roots import BackToTheRootsLoader
from szz_agent.datasets.vszz_verified_oracle import VszzVerifiedOracleLoader
from szz_agent.domain.models import DatasetEntry
from szz_agent.ports.interfaces import DatasetLoader


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Metadata describing how to locate and instantiate a dataset loader."""

    name: str
    relative_path: Path
    loader_factory: Callable[[], DatasetLoader[Any]]
    description: str = ""


class DatasetRegistry:
    """Registry and Factory for SZZ datasets (Open/Closed Principle)."""

    def __init__(self) -> None:
        self._specs: dict[str, DatasetSpec] = {}

    def register(self, spec: DatasetSpec) -> None:
        """Register a dataset specification by its unique CLI/identifier name."""
        self._specs[spec.name] = spec

    def names(self) -> tuple[str, ...]:
        """Return registered dataset identifiers in registration order."""
        return tuple(self._specs.keys())

    def get(self, name: str) -> DatasetSpec:
        """Look up a registered dataset specification or raise `KeyError`."""
        if name not in self._specs:
            available = ", ".join(self._specs)
            raise KeyError(
                f"Unknown dataset '{name}'. Available datasets: {available}"
            )
        return self._specs[name]

    def list_specs(self) -> tuple[DatasetSpec, ...]:
        """Return all registered dataset specifications."""
        return tuple(self._specs.values())

    def load_entries(
        self,
        dataset_root: Path,
        *,
        dataset_choice: str = "all",
        cve_filter: Collection[str] | None = None,
        limit: int | None = None,
    ) -> list[DatasetEntry]:
        """Load dataset entries matching the selected dataset, CVE filter, and limit."""
        selected_names = (
            self.names() if dataset_choice == "all" else (dataset_choice,)
        )

        entries: list[DatasetEntry] = []
        for name in selected_names:
            spec = self.get(name)
            loader = spec.loader_factory()
            entries.extend(loader.load(dataset_root / spec.relative_path))

        if cve_filter:
            normalized = {cve.strip().upper() for cve in cve_filter if cve.strip()}
            entries = [e for e in entries if e.cve_id.upper() in normalized]

        if limit is not None:
            entries = entries[:limit]

        return entries


def build_default_dataset_registry() -> DatasetRegistry:
    """Construct the default registry pre-populated with built-in SZZ datasets."""
    registry = DatasetRegistry()
    registry.register(
        DatasetSpec(
            name="back_to_the_roots",
            relative_path=Path("back_to_the_roots/tool_assisted_manual_dataset.json"),
            loader_factory=BackToTheRootsLoader,
            description="Back to the Roots tool-assisted manual vulnerability dataset.",
        )
    )
    registry.register(
        DatasetSpec(
            name="vszz",
            relative_path=Path("vszz/v-szz-verified_oracle.json"),
            loader_factory=VszzVerifiedOracleLoader,
            description="V-SZZ manually verified vulnerability oracle.",
        )
    )
    return registry


DEFAULT_DATASET_REGISTRY = build_default_dataset_registry()
