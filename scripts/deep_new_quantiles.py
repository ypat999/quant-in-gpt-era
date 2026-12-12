"""Quantile/event audit for newly discovered factors (single 2026-09-10 cross-section)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]

CANDIDATES = {
    "internal_signal.csv": ["cs_spread60", "cs_spread20", "chip120_profit_ratio", "chip60_profit_ratio",
                            "delay_abs_share60", "resid_down_car60", "bvc_signed_imbalance20"],
    "external_signal.csv": ["fin_ep_ttm", "fin_ep_ttm_bs", "fin_bp_latest", "fin_h1_gross_margin_bs",
                            "fin_h1_yoy_net_profit"],
    "leverage_factor_values.csv": ["margin_crowding_float", "margin_buy_to_amount20", "margin_balance_chg60"],
    "peer_signal.csv": ["peer_mom20_mean", "peer_breadth20", "peer_mom20_max"],
    "industry_signal.csv": ["ind_breadth5", "ind_breadth20", "ind_mom20"],
    "intraday_signal.csv": ["im_realized_vol5m_mean", "im_open_amount_share_mean", "im_max_drawdown_mean"],
}


def main() -> None:
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    eligible = base.index[base.eligible.fillna(False)]
    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    y = forward.raw_ret_0911open_to_last.reindex(eligible)
    blocked = forward.entry_open_at_limit_approx.reindex(eligible).fillna(False).astype(bool)
    action = forward.post_company_action_gap_flag.reindex(eligible).fillna(False).astype(bool)
    clean = ~blocked & ~action

    qrows = []
    selections = {}
    for filename, factors in CANDIDATES.items():
        frame = pd.read_csv(OUT / filename, dtype={"code": str}).set_index("code").reindex(eligible)
        for factor in factors:
            if factor not in frame:
                continue
            x = pd.to_numeric(frame[factor], errors="coerce").replace([np.inf, -np.inf], np.nan)
            observed = x.notna() & y.notna() & clean
            if observed.sum() < 100 or x[observed].nunique() < 30:
                continue
            # Average rank preserves ties; groups are defined by rank position.
            pct = x.rank(pct=True, method="average")
            quintile = np.ceil(pct * 5).clip(1, 5)
            for q in range(1, 6):
                mask = observed & (quintile == q)
                rr = y[mask]
                hits = [c for c in rr.index if c in CHAMPIONS]
                qrows.append({"factor": factor, "quintile": q, "n": len(rr),
                              "x_min": x[mask].min(), "x_max": x[mask].max(),
                              "mean_return": rr.mean(), "median_return": rr.median(),
                              "win_rate": (rr > 0).mean(), "champion_hits": len(hits),
                              "champion_codes": ",".join(hits)})
            for n in (20, 50):
                for direction in (1, -1):
                    top = (x * direction).where(observed).nlargest(n).index
                    rr = y.reindex(top).dropna()
                    selections[(factor, direction, n)] = list(top)
    quantiles = pd.DataFrame(qrows)
    quantiles.to_csv(OUT / "new_factor_quintiles.csv", index=False, encoding="utf-8-sig")

    # LHB count ties: compare any event vs none only among valid observed rows.
    lhb = pd.read_csv(OUT / "exchange_lhb_factor_values.csv", dtype={"code": str}).set_index("code").reindex(eligible)
    erows = []
    for factor in ["lhb_count20", "lhb_count60"]:
        x = lhb[factor]
        for label, mask in [("observed_any", x.notna() & (x > 0)), ("observed_none", x.notna() & (x <= 0)),
                            ("missing_not_ranked", x.isna())]:
            mask = mask & y.notna() & clean
            rr = y[mask]
            hits = [c for c in rr.index if c in CHAMPIONS]
            erows.append({"factor": factor, "group": label, "n": len(rr), "mean_return": rr.mean(),
                          "median_return": rr.median(), "win_rate": (rr > 0).mean(),
                          "champion_hits": len(hits), "champion_codes": ",".join(hits)})
    events = pd.DataFrame(erows)
    events.to_csv(OUT / "lhb_event_groups_final.csv", index=False, encoding="utf-8-sig")

    # Simple fixed equal-weight value/quality defense composite, no fitted weights.
    fin = pd.read_csv(OUT / "external_signal.csv", dtype={"code": str}).set_index("code").reindex(eligible)
    composite_parts = pd.DataFrame(index=eligible)
    composite_parts["ep"] = fin.fin_ep_ttm_bs.rank(pct=True)
    composite_parts["bp"] = fin.fin_bp_latest.rank(pct=True)
    composite_parts["margin"] = fin.fin_h1_gross_margin_bs.rank(pct=True)
    composite = composite_parts.mean(axis=1, skipna=False)
    for n in (20, 50):
        top = composite.where(clean & y.notna()).nlargest(n).index
        selections[("value_quality_equalweight", 1, n)] = list(top)
        rr = y.reindex(top)
        print("composite", n, "mean", rr.mean(), "median", rr.median(),
              "hits", [c for c in top if c in CHAMPIONS])

    serial = {f"{f}|{d}|{n}": codes for (f, d, n), codes in selections.items()}
    (OUT / "new_trade_candidates.json").write_text(json.dumps(serial, ensure_ascii=False, indent=2), encoding="utf-8")

    piv = quantiles.pivot_table(index="factor", columns="quintile", values="mean_return")
    print("\nQUINTILE MEANS (Q1=low, Q5=high)")
    print(piv.round(4).to_string())
    print("\nLHB")
    print(events[["factor", "group", "n", "mean_return", "median_return", "champion_hits"]].to_string(index=False))

    # PIT/data-quality audit from cached publication records.
    cache = OUT / "external_cache/profit_2026q2"
    statuses = fin.fin_data_status.value_counts(dropna=False).to_dict()
    pubs = pd.to_datetime(fin.fin_pub_date, errors="coerce")
    audit = {
        "financial_status": {str(k): int(v) for k, v in statuses.items()},
        "pub_date_min": str(pubs.min().date()), "pub_date_max": str(pubs.max().date()),
        "publications_after_cutoff": int((pubs > pd.Timestamp("2026-09-10")).sum()),
        "q3_read_by_financial_script": False,
        "financial_note": "Only query_profit_data 2026Q2 and local stat_date<=2026-06-30. Local prior-period values may be restated.",
        "intraday_note": "Only 2981/4989 cached; processing order creates board/coverage selection, not full-market IC.",
        "quintile_note": "Single post-hoc cross-section; quantile return means are gross and not transaction-cost adjusted.",
    }
    (OUT / "new_factor_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nAUDIT", audit)


if __name__ == "__main__":
    main()
