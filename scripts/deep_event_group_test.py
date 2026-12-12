"""Full event/non-event group tests with style-matched controls.

Unlike TopN screens, this does not choose one arbitrary code from hundreds of
identical zero/one event scores.  Matching is coarsened within quintiles of
size, volatility, turnover and 20-day momentum.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = {"002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"}


def main() -> None:
    old = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    old = old[old.eligible.fillna(False)].copy()
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(old.index)
    clean = ~forward.entry_open_at_limit_approx.reindex(old.index).fillna(False).astype(bool)
    clean &= ~forward.post_company_action_gap_flag.reindex(old.index).fillna(False).astype(bool)
    signal = pd.read_csv(OUT / "announcement_signal.csv", dtype={"code": str}).set_index("code")
    features = [c for c in signal if c.startswith("conservative_") and c.endswith("_flag")
                and any(f"cal{d}_" in c for d in (30, 60, 90))]
    controls = pd.DataFrame(index=old.index)
    for name, col in {"size": "shares_log", "vol": "std20", "turnover": "turnover20_low",
                      "mom20": "roc20", "amount": "amount_log20"}.items():
        controls[name] = old[col]
        controls[name + "_q"] = controls[name].rank(pct=True).pipe(lambda x: np.ceil(x * 5)).clip(1, 5)
    strata = controls[[c for c in controls if c.endswith("_q")]].astype("Int64").astype(str).agg("|".join, axis=1)
    rows = []
    for feature in features:
        event = pd.to_numeric(signal[feature], errors="coerce").fillna(0).astype(int).reindex(old.index)
        for window in (30, 60, 90):
            if f"cal{window}_" not in feature:
                continue
            for min_count in (1, 2):
                treat = (event >= min_count) & clean & y.notna()
                n = int(treat.sum())
                if n < 5:
                    continue
                control = (~treat) & clean & y.notna()
                # Direct standardization: event-stratum mean minus non-event
                # mean over the same strata, weighted by event distribution.
                diffs, weights = [], []
                for stratum in strata[treat].unique():
                    ti = treat & strata.eq(stratum)
                    ci = control & strata.eq(stratum)
                    if ti.sum() < 1 or ci.sum() < 3:
                        continue
                    diffs.append(y[ti].mean() - y[ci].mean())
                    weights.append(ti.sum())
                matched = float(np.average(diffs, weights=weights)) if diffs else np.nan
                ey, cy = y[treat], y[control]
                rows.append({
                    "factor": feature, "min_count": min_count, "n_event": n,
                    "n_control": int(control.sum()), "event_mean": ey.mean(),
                    "event_median": ey.median(), "event_win_rate": (ey > 0).mean(),
                    "control_mean": cy.mean(), "control_median": cy.median(),
                    "mean_difference": ey.mean() - cy.mean(),
                    "matched_mean_difference": matched,
                    "event_champion_hits": sum(c in CHAMPIONS for c in old.index[treat]),
                    "event_champion_codes": ",".join(c for c in old.index[treat] if c in CHAMPIONS),
                })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "announcement_event_group_tests.csv", index=False, encoding="utf-8-sig")
    summary = {
        "method": "full event vs non-event; quintile strata on size/vol/turnover/mom20/amount; event-weighted standardization",
        "label": "raw 09/11 open to local last; open-limit and >35% raw gap excluded",
        "tests": len(result),
        "strongest_negative_matched": result.nsmallest(30, "matched_mean_difference").to_dict("records"),
        "strongest_positive_matched": result.nlargest(30, "matched_mean_difference").to_dict("records"),
    }
    (OUT / "announcement_event_group_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    cols = ["factor", "min_count", "n_event", "event_mean", "event_median", "control_mean",
            "mean_difference", "matched_mean_difference", "event_champion_hits"]
    print("NEGATIVE")
    print(result[result.n_event >= 20].nsmallest(25, "matched_mean_difference")[cols].to_string(index=False))
    print("POSITIVE")
    print(result[result.n_event >= 20].nlargest(25, "matched_mean_difference")[cols].to_string(index=False))


if __name__ == "__main__":
    main()
