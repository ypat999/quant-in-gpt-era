"""Incremental rank information of genuinely new signal families.

Cross-sectional ranks are regressed on existing style ranks with ridge.  The
partial Spearman IC below is the correlation of residual ranks with realized
returns, not a causal or tradable alpha estimate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"

CONTROLS = {
    "size": "shares_log",
    "price": "price_level",
    "turnover": "turnover20_low",
    "amount": "amount_log20",
    "volatility": "std20",
    "short_reversal": "roc5",
    "medium_momentum": "roc60",
    "liquidity": "jkp_ami_126d",
}


def rank01(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rank(axis=0, pct=True, method="average")


def residualize(train: pd.DataFrame, controls: pd.DataFrame, ridge: float = 5.0) -> pd.DataFrame:
    """Residualize each column of train on the same complete control rows."""
    result = pd.DataFrame(np.nan, index=train.index, columns=train.columns)
    for column in train:
        joined = controls.join(train[[column]], how="inner").replace([np.inf, -np.inf], np.nan).dropna()
        if len(joined) < 300 or joined[column].nunique() < 3:
            continue
        x = joined[controls.columns].to_numpy(float)
        y = joined[column].to_numpy(float)
        x = np.column_stack([np.ones(len(x)), x])
        penalty = np.eye(x.shape[1]) * ridge
        penalty[0, 0] = 0.0
        try:
            beta = np.linalg.solve(x.T @ x + penalty, x.T @ y)
            result.loc[joined.index, column] = y - x @ beta
        except np.linalg.LinAlgError:
            continue
    return result


def load_family(name: str) -> tuple[pd.DataFrame, str]:
    if name == "announcement":
        frame = pd.read_csv(OUT / "announcement_signal.csv", dtype={"code": str}).set_index("code")
        cols = [c for c in frame if c.startswith("conservative_") and c.endswith(("_count", "_flag"))]
        return frame[cols], "announcement"
    if name == "peer":
        frame = pd.read_csv(OUT / "peer_signal.csv", dtype={"code": str}).set_index("code")
        return frame.drop(columns=["peer_codes"]), "peer"
    if name == "industry":
        frame = pd.read_csv(OUT / "industry_signal.csv", dtype={"code": str}).set_index("code")
        return frame.drop(columns=["industry_group_pit"]), "industry"
    if name == "lhb":
        frame = pd.read_csv(OUT / "exchange_lhb_factor_values.csv", dtype={"code": str}).set_index("code")
        return frame, "lhb"
    if name == "manipulation":
        frame = pd.read_csv(OUT / "manipulation_signal.csv", dtype={"code": str}).set_index("code")
        return frame, "manipulation"
    if name == "manipulation_composite":
        frame = pd.read_csv(OUT / "manipulation_composite_signal.csv", dtype={"code": str}).set_index("code")
        return frame, "manipulation_composite"
    if name == "news_trace":
        frame = pd.read_csv(OUT / "news_trace_signal.csv", dtype={"code": str}).set_index("code")
        return frame, "news_trace"
    if name == "seat_network":
        path = OUT / "seat_network_signal.csv"
        if path.exists():
            frame = pd.read_csv(path, dtype={"code": str}).set_index("code")
            return frame, "seat_network"
        return pd.DataFrame(), name
    if name in ("phase_sequence", "tail_pump"):
        path = OUT / f"{name}_signal.csv"
        if path.exists():
            frame = pd.read_csv(path, dtype={"code": str}).set_index("code")
            return frame, name
        return pd.DataFrame(), name
    if name == "internal":
        path = OUT / "internal_signal.csv"
    elif name == "external":
        path = OUT / "external_signal.csv"
    elif name == "intraday":
        path = OUT / "intraday_signal.csv"
    elif name == "leverage":
        path = OUT / "leverage_factor_values.csv"
    else:
        raise ValueError(name)
    if not path.exists():
        return pd.DataFrame(), name
    frame = pd.read_csv(path, dtype={"code": str}).set_index("code")
    return frame, name


def main() -> None:
    old = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    old = old[old.eligible.fillna(False)]
    controls = rank01(old[[v for v in CONTROLS.values() if v in old]])
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    ret = forward.raw_ret_0911open_to_last.reindex(old.index)
    yrank = ret.rank(pct=True)
    rows = []
    for family in ("announcement", "peer", "industry", "internal", "external", "intraday", "leverage", "lhb",
                   "manipulation", "manipulation_composite", "news_trace", "seat_network",
                   "phase_sequence", "tail_pump"):
        signals, actual_name = load_family(family)
        if signals.empty:
            print(family, "not available")
            continue
        signals = signals.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        # Remove all-old columns and any labels/metadata accidentally included
        # by a family script's merged output.
        excluded = {
            "name_current_not_pit", "coverage_status", "first_date", "last_date",
            "cache_update_utc", "raw_ret_0911open_to_last", "raw_ret_0910close_to_last",
            "raw_ret_first_available_open_to_last", "entry_open_at_limit_approx",
            "entry_one_word_limit_approx", "post_company_action_gap_flag",
            "is_st_20260910", "entry_open_gap", "signal_close_raw", "entry_open_raw",
            "last_close_raw", "signal_date_used", "entry_date", "last_date_local",
            "code", "n_days", "n_window_days", "n_valid_days",
        }
        signals = signals.loc[:, ~signals.columns.isin(set(old.columns) | excluded)]
        signals = signals.loc[:, signals.columns.str.startswith(
            ("im_", "peer_", "external_", "fin_", "event_", "margin_", "lhb_", "chip_",
             "roll_", "cs_", "vpin_", "bvc_", "limit_", "share_", "delay_", "resid_",
             "conservative_", "cutoff_", "ind_", "stock_minus_ind_", "stock_minus_peer_",
             "suppress_", "wash_", "distribute_", "markup_", "leak_", "manip_", "news_", "seat_",
             "phase_", "tail_pump_"))]
        ranks = rank01(signals)
        # Rank-residualizing a 0/1 or heavily tied event indicator turns tiny
        # differences among the zero class into artificial rank dispersion.
        # Use matched event/non-event comparisons for those variables instead.
        continuous = signals.nunique(dropna=True) >= 30
        # A variable can have 30 distinct values yet still be 95% zeros.  Rank
        # residualization then creates artificial dispersion inside the tied
        # zero class; do not report partial IC for such zero-inflated fields.
        for factor in signals.columns:
            observed = signals[factor].dropna()
            if len(observed) and observed.value_counts(normalize=True).iloc[0] > 0.5:
                continuous[factor] = False
        residuals = residualize(ranks.loc[:, continuous[continuous].index], controls)
        for factor in signals:
            raw = ranks[factor]
            pair = pd.concat([raw, yrank], axis=1).dropna()
            partial = residuals[factor] if factor in residuals else pd.Series(dtype=float)
            ppair = pd.concat([partial, yrank], axis=1).dropna()
            if len(pair) < 30:
                continue
            raw_ic = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1]).statistic
            partial_ic = spearmanr(ppair.iloc[:, 0], ppair.iloc[:, 1]).statistic if len(ppair) >= 30 else np.nan
            rows.append({
                "family": family, "factor": factor, "n": len(pair),
                "coverage": signals[factor].notna().mean(),
                "unique_values": signals[factor].nunique(dropna=True),
                "raw_rank_ic": raw_ic, "partial_rank_ic": partial_ic,
                "partial_n": len(ppair),
                "raw_ic_abs": abs(raw_ic) if np.isfinite(raw_ic) else np.nan,
                "partial_ic_abs": abs(partial_ic) if np.isfinite(partial_ic) else np.nan,
            })
        print(family, len(signals), "rows", len(signals.columns), "candidate factors")
    result = pd.DataFrame(rows)
    if result.empty:
        return
    result["bonferroni_alpha_005"] = 0.05 / max(1, len(result))
    result.to_csv(OUT / "incremental_rank_ic.csv", index=False, encoding="utf-8-sig")
    summary = {
        "controls": CONTROLS,
        "ridge": 5.0,
        "factors_tested": len(result),
        "note": "Partial rank IC after ridge residualization on existing style ranks; exploratory, no p-value adjustment by dependence.",
        "top_raw": result.nlargest(30, "raw_ic_abs").to_dict("records"),
        "top_partial": result.nlargest(30, "partial_ic_abs").to_dict("records"),
    }
    (OUT / "incremental_ic_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                                    encoding="utf-8")
    cols = ["family", "factor", "n", "coverage", "unique_values", "raw_rank_ic", "partial_rank_ic"]
    print("\nTOP PARTIAL IC")
    print(result[result.n >= 100].nlargest(30, "partial_ic_abs")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
