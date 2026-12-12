"""Build the deep-factor discovery report from generated CSV/JSON evidence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/deep_factor_discovery"
REPORT = OUT / "deep_factor_report"


def pct(x, digits=1):
    try:
        x = float(x)
        return "—" if not np.isfinite(x) else f"{x * 100:+.{digits}f}%"
    except Exception:
        return "—"


def esc(x):
    import html
    return html.escape(str(x))


def table(rows, cols):
    head = "".join(f"<th>{esc(label)}</th>" for _, label, _ in cols)
    body = []
    for row in rows:
        cells = []
        for key, _, kind in cols:
            value = row.get(key, "") if isinstance(row, dict) else getattr(row, key, "")
            if kind == "pct":
                raw = pd.to_numeric(value, errors="coerce")
                cls = "pos" if raw > 0 else "neg" if raw < 0 else ""
                text = pct(value)
            elif kind == "rawpct":
                raw = pd.to_numeric(value, errors="coerce")
                cls = "pos" if raw > 0 else "neg" if raw < 0 else ""
                text = f"{float(value):.2f}%" if np.isfinite(raw) else "—"
            elif kind == "num":
                text = "—" if pd.isna(value) else f"{float(value):.3f}"
                cls = ""
            else:
                text, cls = esc(value), ""
            cells.append(f'<td class="{cls}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def main():
    screen = pd.read_csv(OUT / "factor_topn_screen.csv")
    interaction = pd.read_csv(OUT / "interaction_search.csv")
    conditional = pd.read_csv(OUT / "conditional_topn.csv")
    frozen = pd.read_csv(OUT / "frozen50_topn.csv")
    ml = json.loads((OUT / "ml_summary.json").read_text(encoding="utf-8"))
    event = json.loads((OUT / "event_fundamental_notes.json").read_text(encoding="utf-8"))
    doubles = pd.read_csv(OUT / "doubles_factor_percentiles.csv", dtype={"code": str})
    metadata = json.loads((OUT / "signal_metadata.json").read_text(encoding="utf-8"))
    codes = ["002242", "002086", "002164", "301313", "300949", "000530", "301395", "300829"]
    names = {"002242": "九阳股份", "002086": "东方海洋", "002164": "宁波东力",
             "301313": "凡拓数创", "300949": "奥雅股份", "000530": "冰山冷热",
             "301395": "仁信新材", "300829": "金丹科技"}
    feature_rows = []
    for code in codes:
        g = doubles[doubles.code == code].set_index("factor")
        feature_rows.append({
            "code": code, "name": names[code],
            "surge": g.loc["ash_abnormal_volume_5_60", "percentile"] if "ash_abnormal_volume_5_60" in g.index else np.nan,
            "size": g.loc["size_log_cap", "percentile"] if "size_log_cap" in g.index else np.nan,
            "turnover5": g.loc["turnover5", "percentile"] if "turnover5" in g.index else np.nan,
            "vol": g.loc["ash_parkinson_vol20", "percentile"] if "ash_parkinson_vol20" in g.index else np.nan,
            "mom": g.loc["close_to_ma60", "percentile"] if "close_to_ma60" in g.index else np.nan,
            "holders": event["holder_change_vs_latest_prior_report"][code],
            "profit": event["interim_2026"][code]["net_profit_yoy"],
        })
    best_cond = conditional.sort_values("mean", ascending=False).iloc[0]
    low_turn5 = conditional[(conditional.universe == "all") & (conditional.factor == "low_turnover126") &
                            (conditional.n == 5)].iloc[0]
    frozen5 = frozen[frozen.top_n == 5]
    ml_rows = []
    for n, stats in ml["test"]["weekly_topn"].items():
        gross = stats["compound_raw_valid_reweighted"]["return"]
        net = stats["compound_net_valid_reweighted"]["return"]
        ml_rows.append({"top_n": int(n), "periods": stats["n_scheduled_periods"],
                        "gross_compound": gross, "net_compound": net,
                        "mean_period": stats["mean_of_available_period_returns_raw"],
                        "hit_count": int(ml["champion_recall"]["union_recall"][n]["count"])})
    ml_top1 = next(x for x in ml_rows if x["top_n"] == 1)
    ml_top20 = next(x for x in ml_rows if x["top_n"] == 20)
    top_group_stats = []
    for n in (5, 10, 20, 50):
        x = screen[screen.top_n == n]
        top_group_stats.append({"n": n, "directions": len(x), "positive": (x.local_mean_return > 0).mean(),
                                "median": x.local_mean_return.median(), "max": x.local_mean_return.max()})

    # New internal/external discovery evidence.  All tables are generated from
    # the same CSV/JSON artifacts quoted in the narrative.
    incremental = pd.read_csv(OUT / "incremental_rank_ic.csv")
    quintiles = pd.read_csv(OUT / "new_factor_quintiles.csv")
    earlier = pd.read_csv(OUT / "internal_earlier_regime_check.csv")
    fin_earlier = pd.read_csv(OUT / "financial_earlier_quintiles.csv")
    trades = pd.read_csv(OUT / "new_trade_account_summary.csv")
    interactions = pd.read_csv(OUT / "new_interaction_search.csv")
    ann_groups = pd.read_csv(OUT / "announcement_event_group_tests.csv")
    lhb_groups = pd.read_csv(OUT / "lhb_event_groups_final.csv")
    audit = json.loads((OUT / "new_factor_audit.json").read_text(encoding="utf-8"))
    intraday_summary = json.loads((OUT / "intraday_summary.json").read_text(encoding="utf-8"))
    ic_rows = []
    for factor in ("im_realized_vol5m_mean", "cs_spread60", "fin_ep_ttm_bs",
                   "fin_h1_gross_margin_bs", "peer_mom20_mean", "resid_down_car60",
                   "ind_mom20", "margin_buy_to_amount20"):
        hit = incremental[incremental.factor == factor]
        if len(hit):
            r = hit.iloc[0]
            ic_rows.append({"family": r.family, "factor": factor, "n": int(r.n),
                            "raw": r.raw_rank_ic, "partial": r.partial_rank_ic})
    q_rows = []
    q_labels = {"cs_spread60": "CS60价差", "fin_ep_ttm_bs": "TTM-EP",
                "fin_bp_latest": "BP", "fin_h1_yoy_net_profit": "净利润同比",
                "im_realized_vol5m_mean": "5分钟已实现波动", "peer_mom20_mean": "同伴20日动量",
                "margin_crowding_float": "融资拥挤度", "delay_abs_share60": "延迟信息占比"}
    for factor, label in q_labels.items():
        g = quintiles[quintiles.factor == factor].set_index("quintile")
        if len(g) == 5:
            q_rows.append({"factor": label, "q1": g.loc[1, "mean_return"],
                           "q3": g.loc[3, "mean_return"], "q5": g.loc[5, "mean_return"],
                           "hits": int(g.champion_hits.sum())})
    regime_rows = []
    for date in ("2026-03-31", "2026-06-30", "2026-07-31"):
        hit = earlier[(earlier.signal.str.startswith(date)) & (earlier.factor == "cs_spread60")
                      & (earlier.direction == -1) & (earlier.top_n == 50)]
        if len(hit):
            r = hit.iloc[0]
            regime_rows.append({"date": date, "mean": r.mean_return,
                                "baseline": r.baseline_mean, "excess": r.mean_return - r.baseline_mean})
    fin_q_rows = []
    for factor, label in (("ep", "EP代理"), ("bp", "BP代理")):
        for date in sorted(fin_earlier.signal.astype(str).str[:10].unique()):
            g = fin_earlier[(fin_earlier.signal.astype(str).str.startswith(date))
                            & (fin_earlier.factor == factor)].set_index("quintile")
            if 1 in g.index and 5 in g.index:
                fin_q_rows.append({"factor": label, "date": date,
                                   "q1": g.loc[1, "mean_return"], "q5": g.loc[5, "mean_return"]})
    trade_labels = {"cs_spread60|-1|20": "低CS60 Top20", "cs_spread60|-1|50": "低CS60 Top50",
                    "fin_ep_ttm_bs|1|20": "高TTM-EP Top20", "fin_ep_ttm_bs|1|50": "高TTM-EP Top50",
                    "value_quality_equalweight|1|20": "价值质量等权 Top20",
                    "margin_crowding_float|-1|20": "低融资拥挤 Top20",
                    "margin_crowding_float|-1|50": "低融资拥挤 Top50",
                    "im_realized_vol5m_mean|-1|20": "低分钟波动 Top20",
                    "im_realized_vol5m_mean|-1|50": "低分钟波动 Top50",
                    "delay_abs_share60|1|20": "高延迟信息占比 Top20"}
    trade_rows = []
    for key, label in trade_labels.items():
        hit = trades[trades.group == key]
        if len(hit):
            r = hit.iloc[0]
            trade_rows.append({"strategy": label, "net": r.net_return,
                               "bought": f"{int(r.bought)}/{int(r.n)}",
                               "mean1210": r.qfq_1210_mean, "hits": int(r.champion_hits)})
    ann_rows = []
    ann_labels = {"conservative_investigation_cal60_flag": "近60日立案/调查",
                  "conservative_reduction_plan_cal60_flag": "近60日减持计划",
                  "conservative_earnings_preincrease_cal60_flag": "近60日业绩预增",
                  "conservative_abnormal_volatility_cal60_flag": "近60日异常波动",
                  "conservative_buyback_cal60_flag": "近60日回购"}
    for factor, label in ann_labels.items():
        hit = ann_groups[ann_groups.factor == factor]
        if len(hit):
            r = hit.iloc[0]
            ann_rows.append({"event": label, "n": int(r.n_event), "event_mean": r.event_mean,
                             "control_mean": r.control_mean, "matched_diff": r.matched_mean_difference,
                             "hits": int(r.event_champion_hits)})
    lhb60 = lhb_groups[(lhb_groups.factor == "lhb_count60") & (lhb_groups.group == "observed_any")]
    lhb60_mean = float(lhb60.iloc[0].mean_return) if len(lhb60) else np.nan
    lhb60_n = int(lhb60.iloc[0].n) if len(lhb60) else 0
    best_interaction = interactions[(interactions.base == "small_volume") & (interactions.factor == "im_realized_vol5m_mean")
                                    & (interactions.condition == "low20") & (interactions.n >= 100)]
    interaction_note = ""
    if len(best_interaction):
        r = best_interaction.iloc[0]
        interaction_note = (f"低分钟波动条件组 n={int(r.n)}，平均 {pct(r.mean_return)}，"
                            f"基准池 {pct(r.baseline_mean)}，冠军命中 {int(r.champion_hits)} 只。")
    # Third-round manipulation-trace evidence.
    manip_screen = pd.read_csv(OUT / "manipulation_factor_screen.csv")
    phase_screen = pd.read_csv(OUT / "phase_sequence_screen.csv")
    weekly_top = pd.read_csv(OUT / "manipulation_weekly_topn_summary.csv")
    weekly_events = pd.read_csv(OUT / "manipulation_weekly_events.csv")
    activation = pd.read_csv(OUT / "activation_first_events.csv", dtype={"code": str})
    activation_study = pd.read_csv(OUT / "activation_event_study.csv")
    extremes = pd.read_csv(OUT / "manipulation_extreme_profile.csv")
    mtrade = pd.read_csv(OUT / "manipulation_trade_account_summary.csv")
    champ_act = pd.read_csv(OUT / "champion_post_signal_activation.csv", dtype={"code": str})
    path_labels = pd.read_csv(OUT / "manipulation_future_paths.csv", dtype={"code": str})
    case_audit = json.loads((OUT / "manipulation_case_audit.json").read_text(encoding="utf-8"))
    seat_summary = json.loads((OUT / "seat_network_summary.json").read_text(encoding="utf-8"))
    tail_summary = json.loads((OUT / "tail_pump_summary.json").read_text(encoding="utf-8"))
    activation_summary = json.loads((OUT / "activation_event_summary.json").read_text(encoding="utf-8"))
    path_base = {"touch50": int((path_labels.max_close_ret_all >= .5).sum()),
                 "touch100": int((path_labels.max_close_ret_all >= 1).sum())}
    weekly_rows = []
    for r in weekly_top.sort_values("mean_excess20", ascending=False).head(6).itertuples(index=False):
        weekly_rows.append({"rule": f"{r.factor} / dir {r.direction}", "mean20": r.mean_end20,
                            "excess": r.mean_excess20, "positive_dates": r.positive_excess_date_share,
                            "worst": r.worst_excess20})
    activation_rows = []
    for name in ("activation_only", "ready_acc_then_activate", "ready_churn_then_activate",
                 "pump_top_then_activate", "leak_top_then_activate", "ready_acc_no_activation"):
        g = weekly_events[weekly_events.group == name]
        if len(g):
            activation_rows.append({"group": name, "dates": int(g.signal.nunique()),
                                    "n": int(g.n.sum()), "end20": g.end20_mean.mean(),
                                    "excess": g.excess20.mean(), "champions": int(g.champion_hits.sum())})
    champ_rows = []
    for r in champ_act.itertuples(index=False):
        champ_rows.append({"code": r.code, "name": r.name,
                           "date": str(r.first_activation)[:10],
                           "sessions": r.sessions_to_activation if pd.notna(r.sessions_to_activation) else "—",
                           "end_ret": r.end_ret_from_next_open if hasattr(r, "end_ret_from_next_open") else np.nan})
    extreme_rows = []
    for factor, label in (("leak_absret_ratio20", "公告前绝对异动比率20"),
                          ("manip_leakage_attention", "消息前异动注意组合"),
                          ("wash_turnover_sum60", "60日累计换手"),
                          ("suppress_down_range_mean60", "下跌日振幅60")):
        hit = extremes[extremes.factor == factor]
        if len(hit):
            r = hit.iloc[0]
            extreme_rows.append({"factor": label, "endpoint8": r.median_endpoint8_pct,
                                 "touch100": r.median_touch100_pct, "other": r.median_other_pct,
                                 "auc": r.auc_touch100, "partial": r.partial_ic_max40})
    strong_activation = activation_study[(activation_study.factor == "activation_vr")
                                          & (activation_study.group == "top20")]
    strong_activation = strong_activation.iloc[0] if len(strong_activation) else pd.Series(dtype=object)
    trade_rows_m = []
    for r in mtrade.itertuples(index=False):
        trade_rows_m.append({"group": r.group, "net": r.net_return, "bought": f"{r.bought}/{r.n}",
                             "hits": r.champion_hits})
    sources = [
        ("本地日频行情与股本", "D:\\work\\quant\\stock_data\\csv；9月10日截面5,107只，4,989只满足价格、成交额和历史长度条件。", "Local CSV"),
        ("A股50因子/JKP/Alpha158等价实现", "quant_lab.factors 与 scripts/deep_classic_factors.py；仅使用信号日及此前数据。", "src/quant_lab/factors"),
        ("iFinD股东户数与中报", "8只冠军的9月10日股东户数、此前报告期变化、2026中报和实际披露日；不是全市场PIT面板。", "MCP: get_stock_shareholders / get_stock_financials"),
        ("公告与新闻核查", "对8只冠军做有限范围公告、互动易和媒体检索；主要催化日期为本次所见最早日期，非穷尽审查。", "公司公告 / 央广网等，详见上一轮研究记录"),
        ("时序ML", f"HistGradientBoosting，{ml['training']['train_rows']:,}条清洁训练样本、{ml['training']['train_dates']}个信号日；最大训练退出日{ml['training']['train_max_exit']}，固定参数并独立复算。", "artifacts/deep_factor_discovery/ml_summary.json"),
        ("BaoStock 2026中报披露日", "逐股请求2026Q2 profit接口并缓存；4,989只均有pubDate<=9月10日的中报。未请求或读取2026Q3；历史一期本地财务值可能为重述值。", "external_cache/profit_2026q2；external_signal.csv"),
        ("巨潮公告标题", "2026-06-01至09-10，12类关键词、132个日期块全部成功；11,575条去重公告，合格股票事件10,564条。只分析标题和关键词，未读PDF正文。", "announcement_events.csv / announcement_summary.json"),
        ("交易所融资融券与龙虎榜", "沪深融资融券2026-05-06至09-10共317,789行；融资因子覆盖3,397–3,398只，非标的保持缺失。龙虎榜覆盖不完整处不填零，60日有事件1,484只进入事件组。", "exchange_margin_daily.csv / exchange_lhb_factor_values.csv"),
        ("PIT行业与统计同伴", "行业使用update_date<=2026-09-10的最近历史快照，实际最大日期2026-06-29；同伴仅用t-120至t-21收益相关性学习，不使用当前概念成分。", "industry_signal.csv / peer_signal.csv"),
        ("BaoStock 5分钟行情", f"2026-08-13至09-10、21个交易日、每日48根；{int(intraday_summary['data_coverage']['stocks_with_any_factor']):,}/4,989只有因子，顺序下载导致沪市/科创覆盖偏低，不是全市场样本。", "intraday_cache/daily / intraday_summary.json"),
        ("腾讯前复权/不复权日线与账户复核", "对11组候选涉及的216只股票补取至2026-12-10；9/11开盘买入，严格100股整手，佣金万3最低5元、卖出印花税千0.5、过户费万0.1、双边滑点5bp。", "new_trade_tencent_audit.csv / new_trade_account_legs.csv"),
        ("证监会：马学军等操纵倍轻松", case_audit["official_period"] + "；连续买卖、实际控制账户间交易。决定书只用于事后手法与边界核对，不作为9月已知标签。", case_audit["official_url"]),
        ("证监会/交易所操纵与龙虎榜规则", "福达股份、小商品城、张家港行、多伦股份、大连电瓷、廖英强抢帽子及徐翔等案例；公开龙虎榜仅为达到披露条件的前五席位，不是全量账户。", "见 manipulation_case_audit.json 的 official sources；深交所公开信息披露规则"),
        ("第三轮行为痕迹数据", f"50个日线行为因子、24个阶段序列、公告历史反应、尾盘与席位共现；席位网络覆盖{seat_summary['stock_with_seats']:,}只，跨股席位对{seat_summary['cross_stock_pairs']:,}个。缺失不填零。", "manipulation_signal.csv / phase_sequence_signal.csv / news_trace_signal.csv / seat_network_signal.csv"),
        ("第三轮周频与启动事件", f"22个历史信号日动态股票池；{activation_summary['events']:,}次9/10后首次启动，{activation_summary['tradable_clean']:,}次进入清洁事件研究；次日开盘、未计费、价格为raw。", "manipulation_weekly_topn_summary.csv / activation_first_events.csv"),
    ]
    source_items = []
    for i, (t, d, u) in enumerate(sources, 1):
        url_html = (f'<a class="src-url" href="{esc(u)}" target="_blank" rel="noreferrer">{esc(u)}</a>'
                    if str(u).startswith("http") else f'<span class="src-url">{esc(u)}</span>')
        source_items.append(f'<li id="cite-{i}"><span class="src-title"><b>{esc(t)}</b> — {esc(d)}</span>{url_html}</li>')
    source_html = "".join(source_items)
    html_text = f"""<!-- Generated by Trae Work -->
<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>翻倍股深度因子挖掘：发现了共性，却没有找到组合优势</title>
<style>
@font-face{{font-family:Instrument;src:url('./_shared/fonts/InstrumentSans-Regular.ttf')}}@font-face{{font-family:Instrument;src:url('./_shared/fonts/InstrumentSans-Bold.ttf');font-weight:700}}@font-face{{font-family:Jet;src:url('./_shared/fonts/JetBrainsMono-Regular.ttf')}}
:root{{--bg:#f2f0e9;--bg2:#fffdf8;--ink:#17242f;--muted:#65717b;--rule:#d7d0c4;--accent:#0f766e;--accent2:#b42318;--amber:#92400e;--font:Instrument,'Microsoft YaHei',sans-serif;--mono:Jet,monospace;--max:1180px}}
*{{box-sizing:border-box;margin:0;padding:0}}body{{background:var(--bg);color:var(--ink);font:15px/1.72 var(--font);padding:0 18px 54px}}article{{max-width:var(--max);margin:auto}}header{{padding:50px 0 25px;border-bottom:1px solid var(--rule)}}.eyebrow{{font:12px var(--mono);letter-spacing:.12em;color:var(--accent)}}h1{{font-size:clamp(30px,4vw,47px);line-height:1.17;margin:14px 0}}h2{{font-size:25px;margin:40px 0 14px;padding-left:12px;border-left:5px solid var(--accent)}}h3{{font-size:17px;margin:22px 0 8px}}p{{margin:10px 0}}.lede{{font-size:17px;color:var(--muted);max-width:960px}}code{{font:12px var(--mono);background:var(--bg);padding:2px 5px}}strong{{font-weight:700}}.verdict{{background:var(--bg2);border-left:6px solid var(--accent2);padding:21px 24px;margin:24px 0}}.good{{background:#ecfdf3;border-left:5px solid var(--accent);padding:16px 20px;margin:18px 0}}.warn{{background:#fff7ed;border-left:5px solid var(--amber);padding:16px 20px;margin:18px 0}}.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}}.stat{{background:var(--bg2);border:1px solid var(--rule);padding:16px 18px;border-radius:8px}}.stat span{{font-size:12px;color:var(--muted);display:block}}.stat strong{{font-size:28px;display:block}}.stat small{{color:var(--muted);font-size:11px}}.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.card{{background:var(--bg2);border:1px solid var(--rule);padding:18px 20px;border-radius:8px}}.tag{{font-size:11px;color:var(--accent);border:1px solid var(--accent);border-radius:20px;padding:2px 8px}}.table-wrap{{overflow:auto;max-height:620px;background:var(--bg2);border:1px solid var(--rule);border-radius:6px;margin:13px 0}}table{{border-collapse:collapse;width:100%;min-width:800px;font-size:13px}}th{{position:sticky;top:0;background:var(--ink);color:var(--bg2);text-align:left;padding:9px 10px;z-index:1}}td{{padding:8px 10px;border-bottom:1px solid var(--rule);vertical-align:top}}.pos{{color:var(--accent);font-weight:700}}.neg{{color:var(--accent2)}}.note{{font-size:13px;color:var(--muted)}}ul{{padding-left:22px}}li{{margin:6px 0}}.chart{{background:var(--bg2);border:1px solid var(--rule);border-radius:8px;padding:16px 12px;margin:18px 0}}.chart figcaption{{font-weight:700;margin:0 8px 8px}}#chart-groups{{width:100%;min-height:400px}}footer{{margin-top:40px;border-top:1px solid var(--rule);padding-top:18px}}footer ol{{padding-left:1.2rem;font-size:.85rem;color:var(--muted)}}footer li{{margin-bottom:.55rem;word-break:break-all}}.src-title{{color:var(--ink)}}.src-url{{display:block;color:var(--accent);font-size:.8rem}}.disclaimer{{font-size:12px;color:var(--muted);margin-top:18px}}@media(max-width:800px){{.stats{{grid-template-columns:1fr 1fr}}.grid2{{grid-template-columns:1fr}}}}@media(max-width:480px){{.stats{{grid-template-columns:1fr}}body{{padding:0 12px 40px}}}}
</style></head><body><article><header><div class="eyebrow">DEEP FACTOR DISCOVERY · 2026-09-10 → 2026-12-10</div><h1>翻倍股不是“漏了一个简单因子”<br>而是共性太弱、事件太专属</h1><p class="lede">研究依次扩展到148个旧有效因子、1,776组方向/TopN筛查，再加入PIT财务、公告、融资、同行与分钟数据；第三轮从打压吸筹、对倒疑似、拉抬出货、消息异动、席位共现与阶段序列入手，检验“庄家痕迹”能否提供不同于传统风格的信息。</p></header><main>
<div class="verdict"><strong>核心结论：</strong>确实发现了一个此前未充分挖掘的弱共性——8只冠军中5只的5/60日量比位于全市场前20%，4只的小市值代理位于前20%。但“放量+小盘”同样选中大量后来大跌的股票；在所有已测单因子和交互规则中，Top20/Top50最多只能同时命中1只冠军。<strong>没有找到能在9月事前选出多只冠军并实现翻倍的组合。</strong></div>
<div class="stats"><div class="stat"><span>有效因子</span><strong>148</strong><small>1,776组方向与TopN</small></div><div class="stat"><span>Top20最多命中冠军</span><strong>1 / 8</strong><small>单因子与交互搜索</small></div><div class="stat"><span>最佳低换手Top5本地均值</span><strong>{pct(low_turn5['mean'])}</strong><small>冠军命中0；非翻倍</small></div><div class="stat"><span>ML Top1周频毛复利</span><strong>{pct(ml_top1['gross_compound'])}</strong><small>8只冠军零入选；扣费约{pct(ml_top1['net_compound'])}</small></div></div>
<h2>1. 冠军画像：有放量和小盘倾向，但并不统一</h2><p>下表的分位是9月10日在合格股票横截面中的位置，越高表示越偏大市值反向（即小市值）、放量、高换手、高波动或高动量。股东户数为相对最近可得前期报告的变化，净利润为2026中报同比。</p>
{table(feature_rows,[('code','代码','code'),('name','名称','text'),('surge','量比分位','pct'),('size','小市值分位','pct'),('turnover5','5日换手分位','pct'),('vol','波动分位','pct'),('mom','60日趋势分位','pct'),('holders','股东户数变化','pct'),('profit','中报净利同比','rawpct')])}
<p>九阳的振幅扩张、东方海洋的趋势、宁波东力的路径效率、凡拓的高换手、奥雅的小市值与非流动性、金丹的放量各不相同。仁信新材的“缺口延续”极端值还来自接近零分母，已识别为数值伪影。<strong>无法用一个统一的9月截面画像概括8只股票。</strong></p>
<h2>2. 全市场筛查：收益弹性不足，不是费用吃掉翻倍</h2><p>296个因子方向中，没有任何方向的最佳Top组平均收益超过50%。Top5/10/20/50的统计如下；这些是本地未复权、截至12月8–9日的近似收益，主要用于横向比较，不是最终扣费账户。</p>
{table(top_group_stats,[('n','持仓数','num'),('directions','方向数','num'),('positive','正收益方向占比','pct'),('median','组均收益中位数','pct'),('max','最高组均收益','pct')])}
<figure class="chart"><figcaption>不同TopN下取得正平均收益的因子方向占比</figcaption><div id="chart-groups"></div></figure>
<p>Top5最高的一组是低126日换手，平均约{pct(low_turn5['mean'])}，由中国石油、农业银行、工商银行、中国银行、招商港口等组成；腾讯抽查显示中国石油约+9.2%、工商银行约+11.8%、招商港口约+16.6%。这类组合防御性较好，但<strong>没有选中任何冠军，更不是翻倍组合</strong>。</p>
<h2>3. 条件分层：低波防御与冠军捕获相互冲突</h2><p>在全市场、小市值、放量及“小盘+放量”四个池中重新计算IC后，低波动、低换手、接近120日低点始终与更高收益相关。但进一步做真正的池内TopN后，低波/低换手组合依然没有命中冠军；而小盘/放量池追求弹性时，中位数收益更差。</p>
<div class="grid2"><div class="card"><span class="tag">防御侧</span><h3>低波、低换手、近低位</h3><p>在全市场普遍下跌时相对抗跌，部分大盘价值股取得正收益；但收益多为个位数到十几个百分点，且完全错过本轮事件驱动冠军。</p></div><div class="card"><span class="tag">弹性侧</span><h3>放量、小盘、高波动</h3><p>更接近部分冠军启动前的特征，却无法区分后续重组、增持、提价与普通放量出货。“小盘+日内反转+上涨天数”Top10曾命中奥雅股份，组合平均仅约+1.1%。</p></div></div>
<p>前序检查也不支持稳定性：2026年3月“放量”Top20一周平均约−16.7%，6月约+0.3%；“小盘”3月约−0.3%、6月约+6.6%。这些规则具有明显状态依赖。</p>
<h2>4. 事件与财务：主要催化在9月10日之后</h2><p>8只冠军的2026中报没有共同高增长：九阳营收/净利下滑，凡拓亏损扩大，仁信和金丹利润明显下降，宁波东力和东方海洋相对较好。股东户数也没有普遍下降：凡拓反而增加约180%，冰山、奥雅上升。</p>
<div class="warn"><strong>更关键的是时点：</strong>9月前只存在零散的AI、机器人、物理AI、聚乳酸等旧线索；宁波东力控股股东增持（9/24晚）、奥雅债务重组（10/20）、金丹提价（10/10起）、东方海洋董事会争夺及“羊字辈”集中报道等主要催化，多在9月底至11月才出现。事件核查未发现8只共同的9月前重大公告、业绩拐点或统一主题。</div>
<p class="note">这不是穷尽所有公告和互动易后的“无事件证明”，而是有限来源核查；但足以说明不能用事后 narrative 把10–11月的题材倒推成9月已知信息。</p>
<h2>5. 时序ML：更严格复核中，8只冠军零入选</h2><p>独立复算的固定参数HistGradientBoosting使用{ml['training']['train_rows']:,}条清洁样本、{ml['training']['train_dates']}个信号日，训练信号为2025-12-05至2026-08-28，最大训练退出日为{ml['training']['train_max_exit']}。特征为40个截面排名价量变量，测试期结果不参与调参；另有独立复算检查排名、收益和复利。</p>
{table(ml_rows,[('top_n','TopN','num'),('periods','计划期数','num'),('gross_compound','12个有效期毛复利','pct'),('net_compound','扣费复利近似','pct'),('mean_period','有效期平均每期','pct'),('hit_count','冠军入选数（并集）','num')])}
<p>Top1毛复利约{pct(ml_top1['gross_compound'])}、扣费约{pct(ml_top1['net_compound'])}；Top20毛复利约{pct(ml_top20['gross_compound'])}、扣费约{pct(ml_top20['net_compound'])}。8只冠军在各周Top1/3/5/20中均未入选，最佳单只的历史最高名次也仅为第67名。9月10日一次性组合的外部可核验收益同样为负，且Top3/5/20存在缺失标的，未把缺失当0。</p>
<p class="note">此前一个较轻量的ML基线曾在11月6日选中九阳，但它的训练样本、信号日历和标签清洗不如该版严格，且脚本已被独立复核版取代。报告最终采用后者；不同实现的差异本身也说明短样本ML结论不稳定。该模型仍只有价量特征和较短训练历史，不能代表基本面、事件文本或更长历史模型。</p>
<h2>6. 第二轮内外挖掘：新增了什么，哪些真正有增量？</h2><p>第二轮不再重复旧148个价量公式，新增筹码分布、Roll/Corwin–Schultz价差、BVC/VPIN式失衡、涨跌停与炸板、股本供给、残差与延迟beta、26个分钟行为因子、PIT财务、12类公告事件、融资融券、龙虎榜、统计同伴和历史行业扩散。统一增量IC表最终覆盖 <strong>{len(incremental)}</strong> 个变量；其中只有 {int(incremental.partial_rank_ic.notna().sum())} 个非严重并列的连续变量计算偏IC。控制变量为规模、价格、换手、成交额、波动、5/60日收益和Amihud流动性。</p>
<div class="warn"><strong>读数规则：</strong>偏IC是截面排名对旧风格rank做ridge残差化后的相关系数，不是因果Alpha，也不是可交易收益。0/1事件、最高频取值超过50%的零膨胀变量不做偏IC，避免并列零值在残差化后制造虚假离散度。分钟因子只有2,981只，且覆盖顺序有板块偏差。</div>
{table(ic_rows,[('family','族','text'),('factor','因子','text'),('n','样本数','num'),('raw','原始Rank IC','num'),('partial','控制旧风格后','num')])}
<p>CS价差、分钟波动和最大回撤的原始/偏IC绝对值较大；TTM-EP、毛利率、同伴动量、下行残差和行业动量也有一定增量。但IC为正不等于TopN能抓冠军，更不等于跨期稳定。下面的Q1/Q3/Q5是因子值最低、居中、最高三组的9/11开盘至本地最后收盘平均毛收益。</p>
{table(q_rows,[('factor','因子','text'),('q1','Q1低','pct'),('q3','Q3中','pct'),('q5','Q5高','pct'),('hits','五组冠军合计','num')])}
<p class="note">融资拥挤和同行因子的Q1/Q5仅适用于各自有定义的股票；TTM-EP使用BaoStock直接epsTTM/9月10日收盘。冠军合计是五个分位组之和，因此最多8只，不能理解为某一组命中数。</p>
<h2>7. 前序复核：9月的“防御因子”没有稳定方向</h2><p>为避免只在同一截面上反复切分，内部公式在2026-03-31、06-30和07-31用当时及以前数据重算，统一采用下一交易日开盘入场、40个交易日后收盘退出。低CS60 Top50结果如下；“超额”只是相对同截面等权池的毛收益差。</p>
{table(regime_rows,[('date','信号日','text'),('mean','低CS60 Top50','pct'),('baseline','全池基准','pct'),('excess','相对基准','pct')])}
<p>筹码、残差、BVC等方向同样在月份间反转。例如低筹码获利盘Top50在3月约−5.2%、6月约+9.5%、7月约+15.8%；但反向高筹码组在6月约−28.3%，说明收益更多由当时成长/小盘风格和市场状态决定，而非固定的“获利盘越低越好”。</p>
{table(fin_q_rows,[('factor','财务因子','text'),('date','信号日','text'),('q1','Q1低组40日收益','pct'),('q5','Q5高组40日收益','pct')])}
<p class="note">财务前序只用法定截止日前必然披露的报告：3月用2025Q3，6/7月用2026Q1，避免本地CSV没有公告日而造成回填；市值分母使用当时的流通股本字段，因此EP/BP只是与9月近似的代理，不是同口径总股本估值。它们仍可能含后续重述，不是完整原始vintage。融资数据从2026年5月才开始，不能做3月同口径检验；公告关键词也尚未回放至更早月份。</p>
<h2>8. 公告、龙虎榜与股东户数：事件风险有信息，但不是冠军转换器</h2><p>公告采用“保守时点”：只有日期或时间晚于15:00的记录顺延至下一交易日；仍只读标题，不能证明正文内容、订单质量或实际执行。下表为完整事件组，而非把0/1事件按代码排序后取TopN。</p>
{table(ann_rows,[('event','事件（60日）','text'),('n','事件数','num'),('event_mean','事件组均值','pct'),('control_mean','非事件组均值','pct'),('matched_diff','风格匹配差','pct'),('hits','冠军数','num')])}
<p>减持计划、业绩预增和立案调查组在该窗口更弱；异常波动原始均值较差，但控制规模、波动、换手、动量和成交额后差异明显收敛，说明其弱势主要来自既有高波动/小盘暴露。回购组相对抗跌，正向匹配差约1–2个百分点。上述五类事件各自最多命中1只冠军；宽泛的“任意关键词90日出现”组虽覆盖2,846只并包含4只冠军，但已失去筛选意义，不能当作精准召回。</p>
<p>龙虎榜60日有记录的 <strong>{lhb60_n:,}</strong> 只股票平均约 {pct(lhb60_mean)}。脚本没有把其余无记录股票填成零，因此它们是“未排名/缺失”，不能直接解释为已确认未上榜，也不参与全市场TopN。沪市恢复后仍有22只缺少完整席位，且净买入字段的席位口径有限。股东户数因新浪页面只有报告截止日、没有可靠公告日，<strong>未进入9月10日PIT因子</strong>；不能用后续披露的户数变化解释事前选股。</p>
<h2>9. 有界交互与冠军分位：能减亏，仍不能提高翻倍召回</h2><p>在“小市值+放量”等5个预先设定的宽池上，只检验新因子的高低20%/40%和事件有无，共形成{len(interactions):,}条相关检验。{esc(interaction_note)} 更一般地，新因子最好的作用是把宽池平均收益从约−12%改善至约−2%至−5%，但窄Top20/50仍最多命中1只冠军，没有任何规则同时保留多只冠军并形成可执行的集中组合。</p>
<p>8只冠军在新因子上的分布很分散：东方海洋处于行业广度、波动和筹码获利盘高位；凡拓处于筹码获利盘低位、行业广度低位；宁波东力的EP较高，而凡拓、奥雅、仁信EP很低。7只的延迟信息占比处于全市场较低分位，但这是看完冠军后的8样本描述，不能反过来当成入选条件。它们没有共同的高增长、低估值、低波动、回购、增持或行业扩散画像。</p>
<h2>10. 费用、整手与12月10日核验：防御组合多为个位数收益</h2><p>对11组候选涉及的216只股票补取腾讯前复权/不复权日线。以下为100万元按TopN等权分配、严格100股整手、费用和双边滑点后的账户结果；全部以9月11日开盘为入场，12月10日收盘卖出。未触发开盘涨停或无成交量阻断；3只高价股在单腿2万元预算下不足100股，保留现金。</p>
{table(trade_rows,[('strategy','组合（均为事后候选）','text'),('net','账户净收益','pct'),('bought','实际买入','text'),('mean1210','可核验股票qfq平均','pct'),('hits','冠军命中','num')])}
<p>低融资拥挤和低分钟波动组合取得约3%–6%的正收益，明显好于全市场平均和主要指数，但<strong>冠军命中均为0</strong>。EP组合扣费后仍为负。约四成股票检测到期内复权因子变化；对这些股票，期末用前复权收益估计总价值，严格整手只作用于买入股数，未逐笔重建分红、送转和现金到账。3只qfq滞后一日的股票已用最后共同日qfq收益拼接末日raw收益。因此账户数是“费用+整手+总收益近似”的研究结果，不是券商交割单。</p>
<h2>11. 第三轮：从“庄家操纵”角度还能量化什么？</h2><p>这一轮不再把“庄家”当作可观测身份，而是拆成可检验的公开市场痕迹：打压/下影承接、缩量压缩与假破位、高换手不推进、拉抬后冲高回落、消息前异常波动、公告后兑现、尾盘急拉、席位重复与跨股共现、无盈利支撑叠加题材热度。官方案例提供了手法依据，但不能提供全市场违法标签。</p>
<div class="warn"><strong>证据边界必须先说清：</strong>没有账户组、委托队列、撤单、成交对手方、资金流水、通讯和荐股文本，就无法直接识别对倒、联合坐庄、政策内幕、黑嘴或“多方联合蹭热点”。同一营业部可服务大量客户，龙虎榜不是全量账户；放量、长上/下影、涨停和公告前异动也都可由正常消息、流动性、止损或强平产生。以下“吸筹/出货/泄漏”等词仅是指标名称，不是违法认定。</div>
<p>9月静态截面新增50个日线行为因子、24个阶段序列和10个理论等权组合，另有公告历史反应、尾盘及席位网络。窄Top20/50仍最多命中1只冠军，缩量、假破位、洗盘和筹码压缩也没有形成稳定组合。席位网络覆盖{seat_summary['stock_with_seats']:,}只，重复席位/跨股共现指标没有冠军召回；尾盘“30分钟涨超1%且成交额占比超15%、至少3次”的股票仅{tail_summary['stocks_with_3_tail_events']}只，样本不足以推广。</p>
<h3>11.1 “曾经翻倍”与“期末翻倍”不是同一标签</h3><p>4,989只中，{path_base['touch50']}只在9/11后曾有未复权收盘涨幅≥50%，{path_base['touch100']}只曾收盘翻倍；期末翻倍仍是8只。27只曾翻倍股均未触发&gt;35%的公司行动缺口标记；123只曾涨50%股中有2只触发，剔除后为121只。下表中位数为因子截面分位，AUC衡量对“曾翻倍”27只的单变量排序，不是操纵识别率；偏IC的目标是未来40日最大收盘涨幅，并控制旧规模、波动、流动性和动量风格。</p>
{table(extreme_rows,[('factor','指标','text'),('endpoint8','期末8只中位数','num'),('touch100','曾翻倍27只中位数','num'),('other','其余股票中位数','num'),('auc','单变量AUC','num'),('partial','风格调整偏IC','num')])}
<p>公告前异常波动对“曾翻倍”的单变量AUC约0.70，但控制旧风格后偏IC仅约0.014–0.03。它更像高波动、高关注状态的代理，不能解释成“70%内幕识别率”。“前期拉高＋近期放量下跌＋亏损”完整组有221只，包含东方海洋和仁信新材，但组均收益约−14.1%，其中13只后来曾冲高50%以上：它能圈出高风险投机池，不能给出精准买点。</p>
<h3>11.2 更合理的是“启动时识别”，但启动量比仍不是充分条件</h3><p>8只冠军中，九阳和金丹在9/11、9/14附近首次触发启动，其余6只在9/22至10/26才首次启动，其中4只集中在10月中旬。因此9/10尚未出现公开启动痕迹并不奇怪。下表“次日开盘收益”是首次启动后的持有结果，<strong>不是启动当日买入收益</strong>。</p>
{table(champ_rows,[('code','代码','code'),('name','名称','text'),('date','首次启动','text'),('sessions','距9/10交易日','num'),('end_ret','次日开盘至本地末收盘','pct')])}
<p>全市场共识别{activation_summary['events']:,}次9/10后首次启动，剔除开盘涨停/不可成交和公司行动异常后{activation_summary['tradable_clean']:,}次。启动量比最高20%组包含6只冠军，但该组整体20日平均约{pct(strong_activation.get('end20_mean', np.nan))}、胜率约{pct(strong_activation.get('win20', np.nan))}；“准备充分后再启动”也没有稳定提高收益。</p>
<h3>11.3 22个历史信号日：阶段规则方向不稳</h3><p>为避免把同一段未来收益的数千只股票当成独立样本，以下按22个历史信号日汇总，每次持有20个交易日；超额为相对当日动态流动性股票池。动态池仍限定在当前可研究的4,989只名单内，未重建已退市/缺失历史证券全集，因此只能减少固定9月流动性筛选的影响，不能宣称完全消除幸存者偏差。日期之间仍有收益重叠，不能当作22个完全独立试验。</p>
{table(weekly_rows,[('rule','Top50规则','text'),('mean20','平均20日收益','pct'),('excess','平均超额','pct'),('positive_dates','超额为正日期占比','pct'),('worst','最差单期超额','pct')])}
{table(activation_rows,[('group','事件组','text'),('dates','有效期数','num'),('n','股票-事件数','num'),('end20','20日平均收益','pct'),('excess','平均超额','pct'),('champions','冠军事件计数','num')])}
<p>少数Top50规则平均超额约+2%至3%，但最差单期约−31%至−33%，且6月明显反转。“准备后启动”的平均超额接近零，不能宣称找到稳定吸筹→拉抬序列。</p>
<h3>11.4 官方处罚案例的反证：操纵不一定表现为放量暴涨</h3><p>证监会〔2026〕58号认定马学军等在2023-09-21至2024-10-24通过多账户连续买卖、实际控制账户间交易影响“倍轻松”。本地日线的描述性对照显示：260个操纵期交易日的成交额中位数约2,529万元、换手字段中位数约2.00%，对照的341个交易日约4,313万元、2.54%；操纵期首尾收盘累计约−6.6%，日收益波动也未更高。</p>
<p class="note">这不是严格匹配的正常公司研究，也不能推出“操纵通常缩量下跌”。它只证明：长期维持/吸筹阶段可能安静，单一“高换手、急拉、出货”模板无法覆盖全部操纵。其他官方案例中的虚假报撤、尾盘拉抬、公告节奏配合和黑嘴抢帽子，同样不能仅凭公开K线复现。案例来源见页尾。</p>
<h3>11.5 少量账户复核</h3><p>只对三组固定9/10名单做腾讯行情、严格整手和费用复核。它们仍是事后探索组；后两组各命中凡拓数创，但组合整体仍亏损。</p>
{table(trade_rows_m,[('group','组合','text'),('net','账户净收益','pct'),('bought','买入/持仓数','text'),('hits','冠军命中','num')])}
<h2>12. 最终判断与下一步</h2><div class="verdict"><strong>三轮研究后的判断：</strong>传统价量、PIT基本面/事件和操纵行为痕迹都能描述部分风险与极端路径，但尚不能在9月10日稳定识别多只期末翻倍股。操纵视角最有价值的发现是“高关注、高振幅、异常成交与后续极端上涨路径相关”，以及“首次启动时的量比可能提供观察时点”；最有价值的反证是这些特征同样大量存在于失败股票，且控制旧风格后增量很弱。</div>
<div class="good"><strong>下一步若继续，应停止无边界堆公式：</strong>建立按“压缩—假破位—首次放量—连板/消息—高位放量失败”标注的事件时间轴，在多个历史期逐次评估；引入真实可获得的公告时间、互动易/荐股文本和更长龙虎榜席位面板，并保留正常消息股对照。若没有账户级或委托级数据，应把目标定义为“高风险异常交易检测”，而不是“坐庄识别”。任何启动策略都必须按实际启动日重新计算、考虑开盘涨停与重叠持仓，不能用9月静态名单或事后最高点替代。</div>
<h2>13. 可复核文件</h2><p class="note"><code>factor_topn_screen.csv</code>：1,776组旧因子结果；<code>incremental_rank_ic.csv</code>：累计新旧变量原始/偏IC；<code>new_factor_quintiles.csv</code>：第二轮分位组；<code>manipulation_factor_screen.csv</code>、<code>phase_sequence_screen.csv</code>、<code>news_trace_screen.csv</code>、<code>seat_network_screen.csv</code>：第三轮逐族结果；<code>manipulation_weekly_topn_summary.csv</code>和<code>manipulation_weekly_events.csv</code>：22期稳健性；<code>activation_first_events.csv</code>与<code>activation_event_study.csv</code>：首次启动事件；<code>manipulation_extreme_profile.csv</code>：极端路径与风格调整；<code>champion_post_signal_activation.csv</code>：8冠军启动时点诊断；<code>manipulation_trade_account_summary.csv</code>：第三轮账户复核；<code>manipulation_case_audit.json</code>：官方案例和来源。各signal文件保留逐股值，所有“操纵”命名均为代理。</p>
</main><footer><h2>数据与方法来源</h2><ol>{source_html}</ol><p class="disclaimer">所有结果为历史研究与近似回测，不构成投资建议。本地未复权行情、周末重复行、缺失的12月9–10日股票数据、ST/涨跌停近似和样本内多重搜索均可能影响收益数值；冠军事件与财务数据仅用于解释8只样本，不代表全市场因子检验。</p></footer></article>
<script src="./_shared/js/echarts.min.js"></script><script src="assets/charts.js"></script></body></html>"""
    (REPORT / "deep_factor_report.html").write_text(html_text, encoding="utf-8")
    chart = [{"n": int(r["n"]), "positive": round(float(r["positive"]) * 100, 2)} for r in top_group_stats]
    js = """(function(){var s=getComputedStyle(document.documentElement),a=s.getPropertyValue('--accent').trim(),a2=s.getPropertyValue('--accent2').trim(),ink=s.getPropertyValue('--ink').trim(),m=s.getPropertyValue('--muted').trim(),rule=s.getPropertyValue('--rule').trim();var data=DATA;var c=echarts.init(document.getElementById('chart-groups'),null,{renderer:'svg'});c.setOption({animation:false,grid:{left:70,right:40,top:30,bottom:55},tooltip:{trigger:'axis',appendToBody:true,formatter:function(p){return 'Top'+p[0].name+'<br>'+p[0].value+'% 的因子方向取得正平均收益';}},xAxis:{type:'category',data:data.map(function(d){return 'Top'+d.n;}),axisLabel:{color:ink},axisLine:{lineStyle:{color:rule}}},yAxis:{type:'value',name:'正收益方向占比（%）',axisLabel:{color:m,formatter:'{value}%'},splitLine:{lineStyle:{color:rule}}},series:[{type:'bar',data:data.map(function(d){return {value:d.positive,itemStyle:{color:d.positive<5?a2:a}};}),barWidth:52,label:{show:true,position:'top',color:ink,formatter:'{c}%'}}]});window.addEventListener('resize',function(){c.resize();});})();""".replace("DATA", json.dumps(chart, ensure_ascii=False))
    (REPORT / "assets/charts.js").write_text(js, encoding="utf-8")
    print(REPORT / "deep_factor_report.html")


if __name__ == "__main__":
    main()
