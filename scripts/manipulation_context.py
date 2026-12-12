"""Market, industry and title-event context for the recent behavior scan.

Event variables are conservative research annotations from a keyword subset:
they are not semantic proof of good/bad news, manipulation motives, pledged
liquidation lines, or information coordination.  No positive announcement
bonus is added.  Fresh events only provide context; risk disclosures may reduce
the research triage score.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "artifacts/manipulation_recent_scan"

INACTIVE_REDUCTION = re.compile(
    r"减持(?:计划)?(?:期限)?届满|减持完成|减持结果|减持计划实施完毕|实施完毕|未减持|"
    r"提前终止|终止.{0,12}减持|不再减持|不减持|停止减持|实施完成"
)
BOND_FINANCING = re.compile(r"可交换|公司债券|企业债券|债务融资工具|短期融资券|中期票据|可转债")
FORMAL_INVESTIGATION = re.compile(r"立案(?:调查)?")
COMPLETED_PLACEMENT = re.compile(r"发行情况报告书|发行情况的提示性公告|发行结果|上市公告书|发行完成")


def _asof_session(calendar: pd.DatetimeIndex, dt: pd.Timestamp) -> pd.Timestamp:
    if pd.isna(dt):
        return pd.NaT
    midnight = dt.hour == 0 and dt.minute == 0 and dt.second == 0
    after_close = dt.hour >= 15 or midnight
    pos = int(calendar.searchsorted(dt.normalize(), side="right" if after_close else "left"))
    return calendar[pos] if pos < len(calendar) else pd.NaT


def build_event_features(df: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    """Aggregate visible title events; missing coverage stays NaN, never zero."""
    codes = set(df.code)
    base = df[["code", "last_date", "base20_target_date"]].copy()
    base["last_date"] = pd.to_datetime(base.last_date, errors="coerce")
    base["base20_target_date"] = pd.to_datetime(base.base20_target_date, errors="coerce")
    path = OUT / "recent_announcement_events.csv"
    status_path = OUT / "recent_announcement_fetch_status.json"
    if not path.exists():
        base["event_status"] = "missing_event_file"
        return base.drop(columns=["last_date", "base20_target_date"])

    events = pd.read_csv(path, dtype={"code": str}, parse_dates=["date", "datetime"])
    complete = False
    if status_path.exists():
        import json
        status = json.loads(status_path.read_text(encoding="utf-8"))
        complete = bool(status.get("complete"))
    events = events[events.code.isin(codes)].copy()
    calendar = pd.DatetimeIndex(pd.to_datetime(benchmark.date)).unique().sort_values()
    if not events.empty:
        events["effective_date"] = [_asof_session(calendar, x) for x in events.datetime]
    else:
        events["effective_date"] = pd.Series(dtype="datetime64[ns]")

    count_cols = [
        "reduction_active30", "reduction_active90", "pledge_supplement30",
        "pledge_new90", "unlock90", "equity_placement90", "placement_pending90",
        "restructure90",
        "control90", "increase90", "buyback90", "contract90",
        "earnings_positive90", "abnormal30", "formal_investigation90",
        "regulatory90", "catalyst90",
    ]
    last_date_map = base.set_index("code")["last_date"].to_dict()
    base20_date_map = base.set_index("code")["base20_target_date"].to_dict()
    records = {}
    for row in base.itertuples(index=False):
        records[row.code] = {
            "code": row.code,
            **{f"evt_{c}": 0 for c in count_cols},
            "evt_latest_catalyst_date": pd.NaT,
            "evt_latest_risk_date": pd.NaT,
            "evt_pre20_catalyst": False,
            "evt_during20_catalyst": False,
            "evt_recent10_catalyst": False,
            "evt_pending_after_close": 0,
            "evt_pending_risk": 0,
            "evt_pending_titles": "",
            "evt_links": "",
        }

    for event in events.itertuples(index=False):
        rec = records.get(event.code)
        if rec is None:
            continue
        title = str(event.title)
        tags = str(event.tags or "")
        eff = event.effective_date
        last_date = last_date_map.get(event.code, pd.NaT)
        if pd.isna(last_date):
            continue
        if pd.isna(eff) or eff > last_date:
            # Announcements after the last traded session may still be visible
            # before the next session; do not attribute them to past price action.
            if pd.notna(event.date) and event.date <= last_date + pd.Timedelta(days=7):
                rec["evt_pending_after_close"] += 1
                if ("reduction" in tags and not INACTIVE_REDUCTION.search(title)
                        or "pledge" in tags and "补充质押" in title
                        or FORMAL_INVESTIGATION.search(title)):
                    rec["evt_pending_risk"] += 1
                if len(rec["evt_pending_titles"]) < 900:
                    rec["evt_pending_titles"] += f"{event.date.date()} {title} {event.url} || "
            continue
        age = (last_date - eff).days
        if age < 0 or age > 92:
            continue

        reduction_active = "reduction" in tags and not INACTIVE_REDUCTION.search(title)
        pledge_supplement = "补充质押" in title
        pledge_new = ("pledge_new" in tags and "解除质押" not in title
                      and not re.search(r"结构性存款|授信融资", title))
        placement = "private_placement" in tags and not BOND_FINANCING.search(title)
        formal = bool(FORMAL_INVESTIGATION.search(title))
        # "审核问询函回复" is routine issuance review, not a sanction.  Only
        # explicit enforcement/regulatory letters count as regulatory risk.
        regulatory = bool(re.search(
            r"行政处罚|监管函|警示函|监管工作函|责令改正|纪律处分|公开谴责|通报批评", title))
        catalyst = any(x in tags for x in ("restructure", "control_change", "contract",
                                           "earnings_positive", "increase", "buyback"))
        if reduction_active:
            rec["evt_reduction_active90"] += 1
            if age <= 30:
                rec["evt_reduction_active30"] += 1
        if pledge_supplement and age <= 30:
            rec["evt_pledge_supplement30"] += 1
        if pledge_new:
            rec["evt_pledge_new90"] += 1
        if "unlock" in tags:
            rec["evt_unlock90"] += 1
        if placement:
            rec["evt_equity_placement90"] += 1
            if not COMPLETED_PLACEMENT.search(title):
                rec["evt_placement_pending90"] += 1
        if "restructure" in tags:
            rec["evt_restructure90"] += 1
        if "control_change" in tags:
            rec["evt_control90"] += 1
        if "increase" in tags:
            rec["evt_increase90"] += 1
        if "buyback" in tags:
            rec["evt_buyback90"] += 1
        if "contract" in tags:
            rec["evt_contract90"] += 1
        if "earnings_positive" in tags:
            rec["evt_earnings_positive90"] += 1
        if "abnormal" in tags and age <= 30:
            rec["evt_abnormal30"] += 1
        if formal:
            rec["evt_formal_investigation90"] += 1
        if regulatory:
            rec["evt_regulatory90"] += 1
        if catalyst:
            rec["evt_catalyst90"] += 1
            if pd.isna(rec["evt_latest_catalyst_date"]) or eff > rec["evt_latest_catalyst_date"]:
                rec["evt_latest_catalyst_date"] = eff
            base_date = base20_date_map.get(event.code, pd.NaT)
            if pd.notna(base_date):
                if base_date - pd.Timedelta(days=30) <= eff <= base_date:
                    rec["evt_pre20_catalyst"] = True
                if base_date < eff <= last_date:
                    rec["evt_during20_catalyst"] = True
            if age <= 10:
                rec["evt_recent10_catalyst"] = True

        risk = reduction_active or pledge_supplement or formal or regulatory
        if risk and (pd.isna(rec["evt_latest_risk_date"]) or eff > rec["evt_latest_risk_date"]):
            rec["evt_latest_risk_date"] = eff
        if age <= 30 and (catalyst or risk or "abnormal" in tags) and len(rec["evt_links"]) < 1400:
            rec["evt_links"] += f"{eff.date()} {title} {event.url} || "

    out = pd.DataFrame(records.values())
    out["evt_coverage"] = ("complete_14_keywords_90d" if complete
                           else "partial_keyword_coverage_do_not_infer_absence")
    out["evt_absence_meaning"] = "无配置关键词命中；不等于无公告、无政策或无信息配合"
    out["evt_data_cutoff"] = pd.Timestamp(events.date.max()).date().isoformat() if not events.empty else ""
    out.to_csv(OUT / "event_features.csv", index=False, encoding="utf-8-sig")
    return out


def add_market_context(df: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    b = benchmark.dropna(subset=["close"]).sort_values("date").copy()
    close = b.close.astype(float)
    last = close.iloc[-1]
    ret20 = last / close.iloc[-21] - 1
    ret5 = last / close.iloc[-6] - 1
    ma20 = close.iloc[-20:].mean()
    ma60 = close.iloc[-60:].mean()
    slope20 = ma20 / close.iloc[-25:-5].mean() - 1
    rolling20 = close.pct_change(20)
    history = rolling20.dropna().iloc[-756:]
    momentum_pct = float((history <= ret20).mean() * 100) if len(history) else 50.0

    eligible = out.eligible.fillna(False) & out.close.notna() & out.ma20.notna()
    breadth20 = float((out.loc[eligible, "close"] > out.loc[eligible, "ma20"]).mean() * 100)
    breadth60 = float((out.loc[eligible, "close"] > out.loc[eligible, "ma60"]).mean() * 100)
    trend = (50
             + 25 * np.clip((last / ma20 - 1) / .05, -1, 1)
             + 15 * np.clip((ma20 / ma60 - 1) / .05, -1, 1)
             + 10 * np.clip(slope20 / .02, -1, 1))
    market_score = float(np.clip(.4 * momentum_pct + .3 * trend + .3 * breadth20, 0, 100))
    if market_score >= 65:
        regime = "市场环境偏顺风"
    elif market_score <= 35:
        regime = "市场环境偏逆风"
    else:
        regime = "市场环境中性/分化"
    scalar = {
        "market_last_date": str(b.date.iloc[-1].date()),
        "market_ret5": ret5, "market_ret20": ret20,
        "market_ma20": ma20, "market_ma60": ma60, "market_ma20_slope5": slope20,
        "market_ret20_hist_pct": momentum_pct, "market_breadth20_pct": breadth20,
        "market_breadth60_pct": breadth60, "market_score": market_score,
        "market_regime": regime,
    }
    for key, value in scalar.items():
        out[key] = value

    ranked = out[eligible].copy()
    grouped = ranked.groupby("industry", dropna=False)
    industry = grouped.agg(
        industry_ret5_median=("ret5", "median"),
        industry_ret20_median=("ret20", "median"),
        industry_breadth20=("ret20", lambda s: float((s > 0).mean() * 100)),
        industry_breadth5=("ret5", lambda s: float((s > 0).mean() * 100)),
        industry_eligible_n=("code", "size"),
    )
    industry["industry_momentum_rank"] = industry.industry_ret20_median.rank(pct=True) * 100
    industry["industry_score"] = (.6 * industry.industry_momentum_rank
                                   + .4 * industry.industry_breadth20)
    industry["industry_tailwind"] = np.where(
        (industry.industry_score >= 65) & (industry.industry_breadth20 >= 55), "板块顺风",
        np.where((industry.industry_score <= 35) & (industry.industry_breadth20 <= 45),
                 "板块逆风", "板块中性/分化"))
    cols = ["industry_ret5_median", "industry_breadth20", "industry_breadth5",
            "industry_score", "industry_tailwind"]
    for col in cols:
        out[col] = out.industry.map(industry[col])
    out["relative_industry5"] = out.ret5 - out.industry_ret5_median
    return out


def finalize_v2(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    covered = out.evt_coverage.eq("complete_14_keywords_90d") if "evt_coverage" in out else pd.Series(False, index=out.index)
    count_cols = [c for c in out.columns if c.startswith("evt_") and any(
        c.endswith(x) for x in ("30", "90"))]
    for col in count_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").where(covered)

    def ev(name: str) -> pd.Series:
        col = f"evt_{name}"
        if col not in out:
            return pd.Series(0.0, index=out.index)
        return pd.to_numeric(out[col], errors="coerce").fillna(0)

    penalty = (
        3.0 * np.minimum(ev("reduction_active30"), 2)
        + 1.0 * np.minimum(ev("reduction_active90"), 1)
        + 3.0 * np.minimum(ev("pledge_supplement30"), 2)
        + 10.0 * np.minimum(ev("formal_investigation90"), 1)
        + 2.0 * np.minimum(ev("regulatory90"), 1)
        + 1.5 * (ev("placement_pending90") > 0).astype(float)
        + 1.0 * (ev("unlock90") > 0).astype(float)
        + 1.0 * (ev("abnormal30") > 0).astype(float)
        + 3.0 * np.minimum(pd.to_numeric(out.get("evt_pending_risk", 0), errors="coerce").fillna(0), 1)
    )
    out["overhang_penalty"] = penalty.clip(0, 25)
    base_score = pd.to_numeric(out.priority_score, errors="coerce")
    env_score = (.5 * pd.to_numeric(out.market_score, errors="coerce")
                 + .5 * pd.to_numeric(out.industry_score, errors="coerce"))
    out["v2_environment_score"] = env_score
    out["v2_score"] = (0.90 * base_score + 0.10 * env_score - out.overhang_penalty).clip(0, 100)

    catalyst = (out.get("evt_pre20_catalyst", False).fillna(False).astype(bool)
                | out.get("evt_during20_catalyst", False).fillna(False).astype(bool)
                | out.get("evt_recent10_catalyst", False).fillna(False).astype(bool))
    out["event_catalyst_near_launch"] = catalyst.where(covered, False)
    capital = ((ev("reduction_active90") > 0) | (ev("pledge_new90") > 0)
               | (ev("placement_pending90") > 0) | (ev("unlock90") > 0)
               | (ev("control90") > 0) | (ev("restructure90") > 0))
    out["capital_motive_or_supply_flag"] = capital.where(covered, False)

    archetypes = []
    setups = []
    for r in out.itertuples(index=False):
        stage = r.stage_code
        reduction30 = getattr(r, "evt_reduction_active30", 0) or 0
        formal = getattr(r, "evt_formal_investigation90", 0) or 0
        pledge_sup = getattr(r, "evt_pledge_supplement30", 0) or 0
        abnormal = getattr(r, "evt_abnormal30", 0) or 0
        capital_flag = bool(getattr(r, "capital_motive_or_supply_flag", False))
        catalyst_flag = bool(getattr(r, "event_catalyst_near_launch", False))
        relative_ind = float(r.relative_industry20) if pd.notna(r.relative_industry20) else np.nan
        industry_n = int(getattr(r, "industry_early_n", 0) or 0)
        tailwind = getattr(r, "industry_tailwind", "")

        if formal or reduction30 or pledge_sup >= 2:
            archetype = "减持/监管/质押风险事件叠加"
        elif capital_flag:
            archetype = "资本运作/股份供给背景；是否存在护盘或信息配合待核"
        elif abnormal and pd.notna(r.max_runup20) and r.max_runup20 >= .10:
            archetype = "上涨后出现异常波动/风险提示"
        elif catalyst_flag:
            archetype = "公告事件邻近启动；是否信息配合待核"
        elif bool(getattr(r, "evt_coverage", "") == "complete_14_keywords_90d"):
            archetype = "未见配置关键词催化；不等于无消息或无操纵"
        else:
            archetype = "公告覆盖不足，事件背景未知"
        archetypes.append(archetype)

        if stage in ("A", "B") and capital_flag and relative_ind < .10:
            setup = "资本运作/供给约束待核；不按独立进攻优先"
        elif stage == "B" and pd.notna(relative_ind) and relative_ind >= .10 and industry_n <= 2:
            setup = "相对行业独立走强"
        elif stage == "B" and tailwind == "板块顺风":
            setup = "板块共振中的初段"
        elif stage == "B" and not catalyst_flag:
            setup = "交易主导/无关键词事件伴随"
        elif stage in ("A", "B"):
            setup = "混合背景，需核对公告正文"
        else:
            setup = "非A/B阶段，不套用启动分类"
        setups.append(setup)
    out["event_archetype"] = archetypes
    out["setup_type_v2"] = setups

    out["v2_tier"] = "非重点"
    main = out.main_list.fillna(False)
    ab = main & out.stage_code.isin(["A", "B"])
    tech_ok = ((out.close >= out.ma20) & (out.close_loc5 >= .55)
               & (out.distribution_score < 58) & (out.max_drawdown60 >= -.25))
    no_formal = ev("formal_investigation90").eq(0)
    no_recent_reduction = ev("reduction_active30").eq(0)
    low_overhang = out.overhang_penalty < 8

    out.loc[ab & tech_ok & no_formal & no_recent_reduction & low_overhang
            & out.stage_code.eq("B") & (out.v2_score >= 65)
            & (out.trace_score >= 55) & (out.amount_ratio20 >= 1.3),
            "v2_tier"] = "优先-初段进攻确认"
    out.loc[ab & tech_ok & no_formal & low_overhang & out.stage_code.eq("A")
            & (out.v2_score >= 64) & (out.amount_ratio5 >= 1.20),
            "v2_tier"] = "优先-蓄势再点火"
    out.loc[ab & out.v2_tier.eq("非重点") & (out.v2_score >= 55)
            & no_formal, "v2_tier"] = "次级观察"
    out.loc[main & out.stage_code.eq("C") & (out.v2_score >= 60)
            & no_formal, "v2_tier"] = "中段跟踪"
    out.loc[ab & capital_flag & ~out.v2_tier.str.startswith("优先"),
            "v2_tier"] = "资本运作/护盘待核，单列"
    out.loc[out.stage_code.eq("H"), "v2_tier"] = "加速/过热，不按启动前追高"
    out.loc[out.stage_code.eq("D"), "v2_tier"] = "高位分歧/派发风险"
    out.loc[out.stage_code.eq("E"), "v2_tier"] = "退潮/破位"
    out.loc[ev("formal_investigation90").gt(0), "v2_tier"] = "正式立案风险单列"
    out.loc[out.is_st.fillna(False) & out.stage_code.isin(["A", "B", "H"]),
            "v2_tier"] = "ST/风险名单单列"

    core_rule = (
        main & out.stage_code.isin(["A", "B"])
        & out.elastic_watch_profile.fillna(False)
        & (out.close_loc20 >= .52) & (out.distribution_score < 58)
        & (out.ret20 <= .25) & (out.ret60 <= .35)
        & (out.max_drawdown60 >= -.25)
        & (out.overhang_penalty < 8)
        & no_formal & no_recent_reduction
    )
    if "qfq_mismatch" in out:
        core_rule = core_rule & ~out.qfq_mismatch.fillna(False)
    out["core_v2"] = core_rule.fillna(False)
    out["v2_rank"] = out.v2_score.where(ab).rank(ascending=False, method="min")
    return out
