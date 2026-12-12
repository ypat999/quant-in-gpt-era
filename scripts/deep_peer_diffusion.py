"""Statistical-peer diffusion factors without current concept membership.

Peer similarity is learned from returns t-120..t-21.  Recent peer returns are
then measured through the 2026-09-10 signal.  This is a data-driven substitute
for unavailable point-in-time theme constituents, not a theme label.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
CHAMPIONS = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]
TOP_NS = (1, 3, 5, 10, 20, 50)


def main() -> None:
    data = pd.read_pickle(OUT / "signal_panels.pkl")
    close = data["close"]
    signal_date = close.index[-1]
    base = pd.read_csv(OUT / "signal_factor_values_all.csv", dtype={"code": str}).set_index("code")
    codes = base.index[base.eligible.fillna(False)].tolist()
    close = close.reindex(columns=codes)
    ret = close.pct_change(fill_method=None).where(close.notna())
    pos = len(close.index) - 1
    formation = ret.iloc[pos - 120:pos - 20]
    valid_days = formation.notna().sum()
    usable = valid_days[valid_days >= 60].index.tolist()
    formation = formation[usable]
    array = formation.to_numpy(dtype=float)
    means = np.nanmean(array, axis=0)
    stds = np.nanstd(array, axis=0, ddof=1)
    z = (array - means) / np.where(stds > 1e-10, stds, np.nan)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(z, axis=0)
    z = z / np.where(norms > 0, norms, 1.0)

    mom5 = (close.iloc[pos] / close.iloc[pos - 5] - 1).reindex(codes)
    mom20 = (close.iloc[pos] / close.iloc[pos - 20] - 1).reindex(codes)
    breadth20 = (close.iloc[pos] > close.iloc[pos - 20]).astype(float).reindex(codes)
    # Missing price/return is not a negative peer vote.
    breadth20 = breadth20.where(close.iloc[pos - 20].notna() & close.iloc[pos].notna())
    columns = {c: i for i, c in enumerate(usable)}
    peer_rows = []
    similarity_rows = []
    for start in range(0, len(usable), 256):
        block = usable[start:start + 256]
        sims = z[:, start:start + 256].T @ z
        for offset, code in enumerate(block):
            j = columns[code]
            sims[offset, j] = -2.0
            k = min(10, len(usable) - 1)
            idx = np.argpartition(sims[offset], -k)[-k:]
            idx = idx[np.argsort(sims[offset, idx])[::-1]]
            peers = [usable[x] for x in idx if sims[offset, x] > 0.05]
            if len(peers) < 3:
                peers = [usable[x] for x in idx[:3]]
            peer_rows.append({
                "code": code,
                "peer_mom5_mean": mom5.reindex(peers).mean(),
                "peer_mom20_mean": mom20.reindex(peers).mean(),
                "peer_breadth20": breadth20.reindex(peers).mean(),
                "peer_mom20_max": mom20.reindex(peers).max(),
                "stock_minus_peer_mom20": mom20.get(code, np.nan) - mom20.reindex(peers).mean(),
                "peer_similarity_mean": float(np.mean([sims[offset, columns[p]] for p in peers])),
                "peer_codes": "|".join(peers),
            })
            if code in CHAMPIONS:
                similarity_rows.extend({"code": code, "peer": p,
                                        "similarity": float(sims[offset, columns[p]])} for p in peers)
    signal = pd.DataFrame(peer_rows).set_index("code")
    signal.to_csv(OUT / "peer_signal.csv", encoding="utf-8-sig")
    pd.DataFrame(similarity_rows).to_csv(OUT / "champion_peer_links.csv", index=False, encoding="utf-8-sig")

    forward = pd.read_csv(OUT / "forward_returns_local.csv", dtype={"code": str}).set_index("code")
    names = base.name_current_not_pit
    features = [c for c in signal.columns if c != "peer_codes"]
    rows, selections = [], []
    for factor in features:
        values = signal[factor]
        for direction in (1, -1):
            score = values * direction
            for n in TOP_NS:
                top = score.dropna().nlargest(n).index
                if len(top) < n:
                    continue
                r = forward.raw_ret_0911open_to_last.reindex(top)
                clean = ~forward.entry_open_at_limit_approx.reindex(top).fillna(False).astype(bool)
                clean &= ~forward.post_company_action_gap_flag.reindex(top).fillna(False).astype(bool)
                rr = r[clean].dropna()
                rows.append({
                    "factor": factor, "direction": direction, "top_n": n,
                    "coverage": float(values.notna().mean()), "n": len(rr),
                    "mean_open_return": rr.mean(), "median_open_return": rr.median(),
                    "win_rate": (rr > 0).mean(), "champion_hits": sum(c in CHAMPIONS for c in top),
                    "top_codes": ",".join(top),
                })
                for rank, code in enumerate(top, 1):
                    selections.append({"factor": factor, "direction": direction, "top_n": n,
                                       "rank": rank, "code": code, "name": names.get(code, ""),
                                       "value": values.get(code), "open_return": r.get(code),
                                       "champion": code in CHAMPIONS})
    screen = pd.DataFrame(rows)
    screen.to_csv(OUT / "peer_factor_screen.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(OUT / "peer_top_selections.csv", index=False, encoding="utf-8-sig")
    summary = {
        "signal_date": str(signal_date.date()), "eligible_codes": len(codes),
        "peer_model": "top10 cosine-correlation peers learned on t-120..t-21; recent returns through t",
        "usable_for_peer_learning": len(usable), "factors": features,
        "champion_values": signal.reindex(CHAMPIONS).drop(columns=["peer_codes"], errors="ignore").to_dict("index"),
        "best_open_groups": screen.nlargest(20, "mean_open_return").to_dict("records"),
        "warning": "Statistical peers are not PIT industry/concept membership; in-sample multiple search."
    }
    (OUT / "peer_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    print(screen.nlargest(20, "mean_open_return")[
        ["factor", "direction", "top_n", "n", "mean_open_return", "champion_hits", "top_codes"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
