from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import pandas as pd


class MissingInputsError(ValueError):
    def __init__(self, factor: str, missing: Iterable[str]):
        self.factor = factor
        self.missing = tuple(sorted(set(missing)))
        super().__init__(f"{factor} missing required inputs: {', '.join(self.missing)}")


@dataclass(frozen=True)
class FactorSpec:
    name: str
    source: str
    formula: str = ""
    required_inputs: tuple[str, ...] = ("open", "high", "low", "close", "volume")
    frequency: str = "daily"
    direction: int = 1
    status: str = "registered"
    theme: str = ""
    definition_url: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)


class FactorRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, FactorSpec] = {}
        self._compute: dict[str, Callable] = {}

    def register(self, spec: FactorSpec, compute: Callable | None = None) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate factor: {spec.name}")
        self._specs[spec.name] = spec
        if compute is not None:
            self._compute[spec.name] = compute

    def get(self, name: str) -> FactorSpec:
        return self._specs[name]

    def names(self) -> list[str]:
        return sorted(self._specs)

    def specs(self) -> list[FactorSpec]:
        return [self._specs[name] for name in self.names()]

    def compute(self, name: str, data) -> pd.DataFrame | pd.Series:
        spec = self.get(name)
        missing = [field for field in spec.required_inputs if field not in data]
        if missing:
            raise MissingInputsError(name, missing)
        if name not in self._compute:
            raise NotImplementedError(f"{name} has no local implementation; status={spec.status}")
        return self._compute[name](data)

    def coverage_frame(self) -> pd.DataFrame:
        rows = []
        for spec in self.specs():
            row = {
                "name": spec.name, "source": spec.source, "formula": spec.formula,
                "required_inputs": ",".join(spec.required_inputs), "frequency": spec.frequency,
                "direction": spec.direction, "status": spec.status, "theme": spec.theme,
                "definition_url": spec.definition_url, "notes": spec.notes,
            }
            row.update(spec.extra)
            rows.append(row)
        return pd.DataFrame(rows)


REGISTRY = FactorRegistry()
