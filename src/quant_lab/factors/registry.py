"""Unified factor-name resolution and computation for research/backtests."""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .a_share import FACTOR_NAMES as ASHARE50_NAMES
from .a_share_unusual import CANDIDATE_NAMES as UNUSUAL_NAMES
from .a_share_unusual_engine import compute_unusual
from .alpha101 import _ALL_NAMES as ALPHA101_NAMES, compute_alpha101
from .alpha158 import alpha158_catalog, compute_alpha158
from .base import MissingInputsError
from .jkp import compute_jkp_local, jkp_catalog

ALPHA158_NAMES = alpha158_catalog()["name"].tolist()
JKP_CATALOG = jkp_catalog().set_index("name")
JKP_NAMES = JKP_CATALOG.index.tolist()


def available_factor_names(include_blocked: bool = False) -> list[str]:
    names = list(ALPHA101_NAMES) + list(ALPHA158_NAMES) + list(ASHARE50_NAMES) + list(UNUSUAL_NAMES)
    for name, row in JKP_CATALOG.iterrows():
        if include_blocked or row["status"] in {"implemented_daily_approximation", "adapter_ready"}:
            names.append(name)
    return sorted(set(names))


def validate_factor_names(names: Iterable[str], strict: bool = False) -> tuple[list[str], dict[str, str]]:
    selected = list(dict.fromkeys(names))
    known = set(available_factor_names(include_blocked=True))
    unknown = [name for name in selected if name not in known]
    if unknown:
        raise KeyError(f"unknown factors: {','.join(unknown)}")
    blocked = {}
    from .jkp import FUNDAMENTAL_FORMULAS
    for name in selected:
        if name in JKP_CATALOG.index and JKP_CATALOG.loc[name, "status"] == "blocked_data":
            from .jkp import IMPLEMENTED_EXTENDED, LOCAL_PRICE_VOLUME, LOCAL_REFERENCE
            if name in IMPLEMENTED_EXTENDED or name in LOCAL_PRICE_VOLUME or name in LOCAL_REFERENCE or name in FUNDAMENTAL_FORMULAS:
                continue
            row = JKP_CATALOG.loc[name]
            blocked[name] = f"blocked_data: {row['required_inputs']}"
    if blocked and strict:
        raise MissingInputsError("jkp", [f"{name}: {reason}" for name, reason in blocked.items()])
    executable = [name for name in selected if name not in blocked]
    return executable, blocked


def compute_named_factors(data: dict[str, pd.DataFrame], names: Iterable[str],
                          strict: bool = False, progress=None) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    selected, errors = validate_factor_names(names, strict=strict)
    groups: dict[str, list[str]] = {key: [] for key in ("alpha101", "alpha158", "jkp", "a_share50", "unusual")}
    family_sets = {
        "alpha101": set(ALPHA101_NAMES), "alpha158": set(ALPHA158_NAMES),
        "jkp": set(JKP_NAMES), "a_share50": set(ASHARE50_NAMES),
        "unusual": set(UNUSUAL_NAMES),
    }
    for name in selected:
        matches = [family for family, members in family_sets.items() if name in members]
        if len(matches) != 1:
            raise KeyError(f"factor {name} has ambiguous family membership: {matches}")
        groups[matches[0]].append(name)
    output: dict[str, pd.DataFrame] = {}
    computers = {
        "alpha101": lambda values: compute_alpha101(data, names=values, only_implemented=not strict),
        "alpha158": lambda values: compute_alpha158(data, names=values),
        "jkp": lambda values: compute_jkp_local(data, names=values),
        "a_share50": lambda values: _ashare(data, values, strict, errors),
        "unusual": lambda values: compute_unusual(data, values, strict=strict, errors=errors),
    }
    for family, values in groups.items():
        if not values:
            continue
        if progress:
            progress(f"{family}: {len(values)} factors")
        try:
            output.update(computers[family](values))
            continue
        except Exception as exc:
            if strict:
                raise
        # A single unavailable optional input must not discard the other
        # factors in the same family.  Recompute individually only on failure.
        for name in values:
            try:
                output.update(computers[family]([name]))
            except Exception as exc:
                errors.setdefault(name, f"{type(exc).__name__}: {exc}")
    return output, errors


def _ashare(data, names, strict, errors):
    from .a_share import compute_a_share_50
    return compute_a_share_50(data, names=names, strict=strict, errors=errors)
