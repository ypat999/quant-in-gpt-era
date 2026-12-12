"""Build standalone HTML report for the official manipulation-case study."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "artifacts/manipulation_study"
R = S / "report"


def pct(x, digits=1):
    try:
        x = float(x)
        return "—" if not np.isfinite(x) else f"{x * 100:+.{digits}f}%"
    except Exception:
        return "—"


def num(x, digits=2):
    try:
        x = float(x)
        return "—" if not np.isfinite(x) else f"{x:.{digits}f}"
    except Exception:
        return "—"


def esc(x):
    return html.escape(str(x))


def table(rows, cols, max_height=620):
    head = "".join(f"<th>{esc(label)}</th>" for _, label, _ in cols)
    body = []
    for row in rows:
        cells = []
        for key, _, kind in cols:
            value = row.get(key, "") if isinstance(row, dict) else getattr(row, key, "")
            if kind == "pct":
                text, cls = pct(value), "pos" if pd.to_numeric(value, errors="coerce") > 0 else "neg" if pd.to_numeric(value, errors="coerce") < 0 else ""
            elif kind == "num":
                text, cls = num(value), ""
            elif kind == "auto":
                is_money = key in ("value", "q25", "q75", "pre", "ctrl") and row.get("metric") == "amount"
                text, cls = num(value, 2) if is_money else pct(value), ""
            elif kind == "int":
                text, cls = ("—" if pd.isna(value) else f"{int(value):,}"), ""
            elif kind == "money":
                raw = pd.to_numeric(value, errors="coerce")
                text, cls = ("—" if not np.isfinite(raw) else f"{raw / 1e8:.2f}亿元"), ""
            elif kind == "link":
                url = esc(value)
                text, cls = (f'<a href="{url}" target="_blank" rel="noreferrer">原文</a>' if str(value).startswith("http") else "—"), ""
            else:
                text, cls = esc(value), ""
            cells.append(f'<td class="{cls}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap" style="max-height:{max_height}px"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def main():
    cases = pd.read_csv(S / "cases_official_seed.csv", dtype={"stock_code": str})
    metrics = pd.read_csv(S / "window_metrics.csv")
    stats = pd.read_csv(S / "case_statistics.csv")
    phase = pd.read_csv(S / "phase_comparison.csv")
    news_density = pd.read_csv(S / "news_density_summary.csv", index_col=0)
    news_react = pd.read_csv(S / "news_reaction_by_tag.csv")
    alerts = pd.read_csv(S / "alert_probe.csv")
    pre_market = pd.read_csv(S / "case_pre60_market_percentiles.csv")
    methods = pd.read_csv(S / "method_group_comparison.csv")
    notes = json.loads((S / "cases_official_notes.json").read_text(encoding="utf-8"))
    full = metrics[metrics.window == "full"]
    n = len(full)

    def stat(metric):
        return stats[stats.metric == metric].iloc[0].to_dict()

    phase_rows = []
    for w, label in [("pre60", "操纵前60日"), ("first20", "开始后20日"), ("first60", "开始后60日"),
                     ("early", "前三分之一"), ("middle", "中三分之一"), ("late", "后三分之一"),
                     ("last20", "最后20日"), ("post20", "结束后20日")]:
        for metric in ("return", "excess_return", "amount_median", "daily_vol"):
            hit = phase[(phase.phase == w) & (phase.metric == metric)]
            if len(hit):
                r = hit.iloc[0]
                phase_rows.append({"window": label, "metric": metric, "n": r.n, "median": r["median"],
                                   "paired_n": r.paired_n, "delta": r.control_delta_median})
    # Wide table one row per phase.
    wide = []
    for label in ["操纵前60日", "开始后20日", "开始后60日", "前三分之一", "中三分之一", "后三分之一", "最后20日", "结束后20日"]:
        g = [r for r in phase_rows if r["window"] == label]
        if not g:
            continue
        by = {r["metric"]: r for r in g}
        wide.append({"window": label,
                     "ret": by.get("return", {}).get("median"),
                     "excess": by.get("excess_return", {}).get("median"),
                     "amount": by.get("amount_median", {}).get("median"),
                     "vol": by.get("daily_vol", {}).get("median"),
                     "n": by.get("return", {}).get("n")})

    case_rows = []
    for r in full.sort_values("return").to_dict("records"):
        cr = cases[cases.case_id == r["case_id"]].iloc[0]
        case_rows.append({"case_id": r["case_id"], "code": cr.stock_code,
                          "name": cr.stock_name, "start": str(cr.manipulation_start)[:10],
                          "end": str(cr.manipulation_end)[:10], "sessions": r["n_sessions"],
                          "ret": r["return"], "excess": r["excess_return"], "runup": r["max_runup"],
                          "dd": r["max_drawdown"], "turnover": r["turnover_median"],
                          "limit": r["limit_up_sealed_days"], "url": cr.official_url})

    news_rows = []
    label_map = {"holder_meeting": "股东大会/董事会等", "other": "其他公告", "financing": "融资/募集资金",
                 "results_regular": "定期报告/业绩说明", "equity_change": "股本/质押/解禁",
                 "equity_incentive": "股权激励", "reduction": "减持", "restructure_control": "重组/控制权",
                 "buyback": "回购", "earnings_forecast": "业绩预告", "dividend": "分红",
                 "abnormal_trading": "异常波动"}
    for r in news_react[(news_react.phase == "manipulation") & (news_react.events >= 50)].itertuples(index=False):
        news_rows.append({"tag": label_map.get(r.tag, r.tag), "events": r.events, "cases": r.cases,
                          "pre20": r.pre20_mean, "event0": r.event_ret0_median,
                          "post5": r.post5_excess_mean, "post20": r.post20_excess_mean,
                          "case_post20": r.case_equal_post20})

    density_rows = []
    for metric, label in [("announcements_per_30d", "全部公告"), ("tag_financing_per_30d", "融资类"),
                          ("tag_reduction_per_30d", "减持类"), ("tag_restructure_control_per_30d", "重组/控制权"),
                          ("tag_earnings_forecast_per_30d", "业绩预告"), ("tag_abnormal_trading_per_30d", "异常波动")]:
        if metric in news_density.index:
            r = news_density.loc[metric]
            density_rows.append({"tag": label, "pre": r.pre120, "manip": r.manipulation, "delta": r.manip_minus_pre})

    alert_rows = alerts.to_dict("records")
    pre_market_rows = []
    for col, label in [("ret60_pct", "60日收益"), ("vol60_pct", "日收益波动"),
                       ("amplitude60_pct", "平均振幅"), ("amount60_median_pct", "成交额中位"),
                       ("turnover60_median_pct", "换手中位"), ("up5_days60_pct", "涨超5日数")]:
        pre_market_rows.append({"metric": label, "median_pct": pre_market[col].median(),
                                "top20_share": (pre_market[col] >= .8).mean()})
    source_cards = []
    for i, (title, url) in enumerate([(f"{r.stock_name}（{r.decision_no}）", r.official_url)
                                      for r in cases.itertuples(index=False)], 1):
        source_cards.append(f'<li><b>{esc(title)}</b> — <a href="{esc(url)}" target="_blank" rel="noreferrer">{esc(url)}</a></li>')

    st = {metric: stat(metric) for metric in ("return", "excess_return", "max_runup", "max_drawdown",
                                               "amount_median", "turnover_median")}
    summary_rows = [
        {"metric": "return", "label": "区间收益", "value": st["return"]["median"], "q25": st["return"]["q25"],
         "q75": st["return"]["q75"], "pre": st["return"]["pre_delta_median"], "ctrl": st["return"]["control_delta_median"]},
        {"metric": "excess", "label": "相对沪深300", "value": st["excess_return"]["median"], "q25": st["excess_return"]["q25"],
         "q75": st["excess_return"]["q75"], "pre": st["excess_return"]["pre_delta_median"], "ctrl": st["excess_return"]["control_delta_median"]},
        {"metric": "runup", "label": "最大阶段涨幅", "value": st["max_runup"]["median"], "q25": st["max_runup"]["q25"],
         "q75": st["max_runup"]["q75"], "pre": st["max_runup"]["pre_delta_median"], "ctrl": st["max_runup"]["control_delta_median"]},
        {"metric": "dd", "label": "最大回撤", "value": st["max_drawdown"]["median"], "q25": st["max_drawdown"]["q25"],
         "q75": st["max_drawdown"]["q75"], "pre": st["max_drawdown"]["pre_delta_median"], "ctrl": st["max_drawdown"]["control_delta_median"]},
        {"metric": "amount", "label": "成交额中位数（亿元）", "value": st["amount_median"]["median"] / 1e8,
         "q25": np.nan, "q75": np.nan, "pre": st["amount_median"]["pre_delta_median"] / 1e8,
         "ctrl": st["amount_median"]["control_delta_median"] / 1e8},
        {"metric": "turn", "label": "换手中位数", "value": st["turnover_median"]["median"], "q25": st["turnover_median"]["q25"],
         "q75": st["turnover_median"]["q75"], "pre": st["turnover_median"]["pre_delta_median"],
         "ctrl": st["turnover_median"]["control_delta_median"]},
    ]
    amount_pre_delta_q = st["amount_median"]["pre_delta_median"] / 1e7

    html_text = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A股操纵市场处罚案例：股价与消息特征量化</title>
<style>
:root{{--bg:#f3f1eb;--paper:#fffdf8;--ink:#18252e;--muted:#64717b;--line:#d8d1c5;--teal:#0f766e;--red:#b42318;--amber:#92400e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.75 'Microsoft YaHei',system-ui,sans-serif;padding:0 20px 56px}}article{{max-width:1240px;margin:auto}}header{{padding:52px 0 26px;border-bottom:1px solid var(--line)}}.eyebrow{{font:12px ui-monospace,monospace;letter-spacing:.12em;color:var(--teal)}}h1{{font-size:clamp(30px,4vw,46px);line-height:1.2;margin:14px 0}}h2{{font-size:25px;margin:42px 0 14px;border-left:5px solid var(--teal);padding-left:12px}}h3{{font-size:18px;margin:24px 0 10px}}p{{margin:10px 0}}.lede{{color:var(--muted);font-size:17px;max-width:1040px}}.verdict,.warn,.good{{padding:18px 22px;margin:20px 0;background:var(--paper);border-left:6px solid var(--teal)}}.warn{{border-left-color:var(--amber)}}.verdict{{border-left-color:var(--red)}}.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}}.stat{{background:var(--paper);border:1px solid var(--line);padding:16px 18px;border-radius:8px}}.stat span{{display:block;color:var(--muted);font-size:12px}}.stat strong{{font-size:27px}}.stat small{{color:var(--muted)}}.table-wrap{{overflow:auto;background:var(--paper);border:1px solid var(--line);border-radius:7px;margin:14px 0}}table{{border-collapse:collapse;width:100%;min-width:820px;font-size:13px}}th{{position:sticky;top:0;background:var(--ink);color:white;text-align:left;padding:9px 10px;z-index:1}}td{{padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}}.pos{{color:var(--teal);font-weight:700}}.neg{{color:var(--red)}}.note{{font-size:13px;color:var(--muted)}}code{{background:var(--bg);padding:2px 5px}}footer{{margin-top:42px;border-top:1px solid var(--line)}}footer ol{{font-size:12px;color:var(--muted);padding-left:22px}}footer li{{margin:7px 0;word-break:break-all}}a{{color:var(--teal)}}.files li{{margin:6px 0}}@media(max-width:800px){{.stats{{grid-template-columns:1fr 1fr}}}}@media(max-width:480px){{.stats{{grid-template-columns:1fr}}body{{padding:0 12px 36px}}}}
</style></head><body><article><header><div class="eyebrow">ENFORCEMENT-CASE STUDY · 2021-12-11 → 2026-12-11 DECISIONS</div>
<h1>处罚案例里的“庄家痕迹”<br>能量化出什么，不能证明什么</h1>
<p class="lede">覆盖37个官方A股股票—案件，其中36个有明确操纵区间；对36案计算前复权价格、成交、换手、涨跌停和阶段路径，对36案采集约7,300条公告标题，并为21案构建行业/规模匹配对照。</p></header><main>
<div class="verdict"><strong>核心结论：</strong>这些案件较一致的不是“连续涨停”或某种固定K线，而是<strong>阶段涨幅、成交活跃度和回撤明显放大</strong>。操纵开始后前20/60日相对匹配公司偏强，最后20日普遍转为放量高波动和下跌。但“开始/结束日”来自事后处罚文书，实时并不知道；匹配对照本身也不是“未操纵证明”。因此目前得到的是候选监控特征，不是可直接交易的坐庄识别器。</div>
<div class="stats"><div class="stat"><span>有效量化案件</span><strong>{n}</strong><small>34份处罚决定；36个股票—案件</small></div>
<div class="stat"><span>全期收益中位数</span><strong>{pct(full['return'].median())}</strong><small>{int((full['return']<0).sum())}案全期为负</small></div>
<div class="stat"><span>最大阶段涨幅中位数</span><strong>{pct(full.max_runup.median())}</strong><small>与期末收益不是同一指标</small></div>
<div class="stat"><span>最大回撤中位数</span><strong>{pct(full.max_drawdown.median())}</strong><small>持有过程波动和退出风险很大</small></div></div>
<h2>1. 样本与方法：先区分处罚日、操纵期和可观察时点</h2>
<p>样本以2021-12-11至2026-12-11的证监会及派出机构处罚为主，实际操纵期可追溯至2017—2024年。同一处罚涉及多只股票时拆成多个股票—案件，并按处罚决定聚类检查。它是可核验的<strong>便利种子集，不是五年全部处罚清单</strong>：证监会主站、长篇和单股决定覆盖较好，证监局、多股组合、摘要式决定覆盖不足，不能据此推断年度案发率或总体手法分布。</p>
<p>行情使用BaoStock前复权OHLC、成交额、换手率、历史ST和交易状态；收益与沪深300比较。窗口包括操纵前60日、开始后20/60日、前/中/后三段、最后20日、结束后5/20/60日。公告使用巨潮全部可得标题，按常规公告、融资、重组/控制权、减持、业绩预告、异常波动等分类；不读取PDF正文，不推断未披露的合作或题材。</p>
<div class="warn"><strong>三个不能混淆：</strong>①处罚公告日不是操纵开始日；②监管认定的操纵区间是事后信息，不能直接当成实时标签；③对照股只是“未进入本处罚案例池的同行业、相近规模公司”，不能证明从未被操纵。所有显著性均为描述性，案件之间仍有市场时期和执法选择相关。</div>
<h2>2. 全期共性：收益和成交放大，但分化极大</h2>
<p>36案全期收益中位数约{pct(full['return'].median())}，相对沪深300超额中位数约{pct(full.excess_return.median())}，最大阶段涨幅中位数约{pct(full.max_runup.median())}，最大回撤中位数约{pct(full.max_drawdown.median())}。日收益波动中位数约{num(full.daily_vol.median()*100)}%，中位换手率约{pct(full.turnover_median.median(),2)}，封板天数中位数仅{num(full.limit_up_sealed_days.median(),1)}天。</p>
{table(summary_rows,
[("label","指标","text"),("value","案件中位数","auto"),("q25","25%分位","auto"),("q75","75%分位","auto"),("pre","相对前期变化","auto"),("ctrl","相对对照差","auto")])}
<p class="note">收益、回撤和换手为百分比；成交额行为亿元/日。全期相对前期的成交额变化中位约{amount_pre_delta_q}千万元/日。配对对照只有21案，因此“相对对照差”不是36案全样本。</p>
<p>全期收益有{int((full['return']<0).sum())}/36为负，既有博士眼镜、三夫户外、金陵体育等大幅上涨，也有三星新材、当代东方、楚环科技等明显下跌。倍轻松、天域生态等官方违法所得/亏损口径也说明，操纵不必然带来正收益。用“涨幅大”反推所有操纵，或用“操纵”解释所有大涨，都会产生严重选择偏差。</p>
<h2>3. 阶段特征：早期偏强，末期放量转弱</h2>
{table(wide,[("window","窗口","text"),("n","案件数","int"),("ret","收益中位","pct"),("excess","超额中位","pct"),("amount","成交额中位","money"),("vol","日波动中位","pct")])}
<p>开始后20日收益中位约{pct(phase[(phase.phase=='first20')&(phase.metric=='return')]['median'].iloc[0])}，前60日约{pct(phase[(phase.phase=='first60')&(phase.metric=='return')]['median'].iloc[0])}；最后20日降至约{pct(phase[(phase.phase=='last20')&(phase.metric=='return')]['median'].iloc[0])}，结束后20日约{pct(phase[(phase.phase=='post20')&(phase.metric=='return')]['median'].iloc[0])}。最后20日的成交额和波动显著高于早期，符合“高位交易拥挤、价格回落”的阶段描述。</p>
<p>在21个有匹配对照的案件中，开始后20日超额相对对照的中位差约<strong>{pct(phase[(phase.phase=='first20')&(phase.metric=='excess_return')].control_delta_median.iloc[0])}</strong>，正向比例约<strong>{pct(phase[(phase.phase=='first20')&(phase.metric=='excess_return')].control_delta_positive_share.iloc[0])}</strong>；最后20日收益相对对照中位差约{pct(phase[(phase.phase=='last20')&(phase.metric=='return')].control_delta_median.iloc[0])}。但监管区间结束日常与股价崩塌、资金链或调查节点重合，末期弱势不能直接作为实时逃顶公式。</p>
<h2>4. 消息特征：不是所有案件都靠“消息轰炸”</h2>
{table(density_rows,[("tag","公告类型（每30日）","text"),("pre","操纵前120日","num"),("manip","操纵期","num"),("delta","变化","num")])}
<p>全部公告频率中位数反而由操纵前120日的约{num(news_density.loc['announcements_per_30d','pre120'],1)}条/30日降至操纵期约{num(news_density.loc['announcements_per_30d','manipulation'],1)}条/30日。增加较明显的是融资、减持、业绩预告和异常波动等特定类型，而不是所有公告同步增加。标题关键词只能说明披露主题，不能证明公告被谁策划或利用。</p>
<h3>公告前后的市场调整收益</h3>
{table(news_rows,[("tag","类型","text"),("events","公告数","int"),("cases","股票数","int"),("pre20","公告前20日","pct"),("event0","公告日中位","pct"),("post5","后5日超额","pct"),("post20","后20日超额","pct"),("case_post20","逐股等权后20日","pct")])}
<p>异常波动公告前20日平均已上涨约{pct(news_react[(news_react.phase=='manipulation')&(news_react.tag=='abnormal_trading')].pre20_mean.iloc[0])}，公告当日中位收益约{pct(news_react[(news_react.phase=='manipulation')&(news_react.tag=='abnormal_trading')].event_ret0_median.iloc[0])}，后5日相对沪深300平均约{pct(news_react[(news_react.phase=='manipulation')&(news_react.tag=='abnormal_trading')].post5_excess_mean.iloc[0])}。这更像“上涨后的监管/风险提示”，不能简单说公告导致下跌。重组/控制权公告后的逐条均值较弱，但逐股等权后明显收敛，说明受少数极端案件影响。</p>
<h2>5. 操纵前的全市场位置：并非已经是高热度明星股</h2>
<p>对34个有参考数据的案件，在各自操纵开始日前60日，用当时全市场股票计算分位。下表50%表示处于全市场中位，top20%表示位于该指标最高五分之一的案件占比。</p>
{table(pre_market_rows,[("metric","操纵前60日指标","text"),("median_pct","案件中位分位","pct"),("top20_share","位于前20%的案件占比","pct")])}
<p>收益、波动和成交额的中位分位分别约{pct(pre_market.ret60_pct.median())}、{pct(pre_market.vol60_pct.median())}和{pct(pre_market.amount60_median_pct.median())}；只有约{int((pre_market.amount60_median_pct>=.8).sum())}/34在操纵前已处于成交额前20%。换手中位分位较高而成交额偏低，与较小流通盘相符。由此，更值得检验的是<strong>相对自身历史的突然放量与走强</strong>，而不是只筛选已经高成交、高动量的热门股。该结论仍受本地股票池和历史数据覆盖限制。</p>
<h2>6. 可观察线索：有区分度，但远不能作为报警器</h2>
{table(alert_rows,[("rule","固定规则","text"),("case_alerts","案件触发","int"),("case_n","案件样本","int"),("case_rate","案件覆盖率","pct"),("control_alerts","对照触发","int"),("control_n","对照样本","int"),("control_rate","对照触发率","pct"),("rate_ratio","覆盖率/对照率","num")])}
<p>固定条件“开始后20日相对沪深300超额为正、最大涨幅≥10%、成交额≥前60日中位的1.5倍”在36案中触发10次，在101个匹配对照中触发15次，覆盖率/对照率约1.87。它会漏掉约72%的案件，且对照触发并不罕见。这里的比例是<strong>病例—对照富集样本</strong>，不能换算成全市场精确率、误伤率或收益率；真实监控必须在所有股票的滚动20日窗口上重算。</p>
<h2>7. 逐案明细</h2>
{table(case_rows,[("code","代码","code"),("name","名称","text"),("start","操纵开始","text"),("end","结束","text"),("sessions","交易日","int"),("ret","区间收益","pct"),("excess","超额","pct"),("runup","最大涨幅","pct"),("dd","最大回撤","pct"),("turnover","换手中位","pct"),("limit","封板日","int"),("url","来源","link")],max_height=720)}
<h2>8. 下一步：从处罚复盘转向全市场前序监控</h2>
<ul><li><b>滚动而非事后起点：</b>在每个交易日评估过去20/60日的超额、成交放大、回撤和异常波动，不能使用官方操纵开始日。</li>
<li><b>全市场误报率：</b>统计所有股票、所有历史滚动窗口的触发率及后续收益，按市场状态、行业、市值和上市年限分层。</li>
<li><b>消息与交易联合：</b>将异常波动、重组、减持、业绩预告与公告前涨幅、公告后反转结合，并保留正常消息股对照。</li>
<li><b>更细数据：</b>分钟级拉抬/尾盘行为、龙虎榜席位关联、委托撤单和账户数据才能进一步接近“对倒/虚假申报/联合资金”，日线无法识别。</li>
<li><b>独立验证：</b>按处罚年份和市场阶段留一验证，避免同一时期、同一调查行动的案件同时进入训练和检验。</li></ul>
<div class="verdict"><strong>最终可保留的线索：</strong>“相对市场的阶段强势＋成交显著放大＋随后高波动回撤”比“连续涨停/长上影/固定吸筹形态”更有跨案共性。但它同时是热门股、题材股、流动性交易和市场反弹的 common pattern。处罚案例研究的价值是排除过度叙事、缩小监控范围，而不是提供违法认定或翻倍股公式。</div>
<p class="note">未量化案例、代码映射、日期依据及检索限制见 <code>cases_official_notes.json</code>。所有官方来源在页尾列出；统计明细见 <code>window_metrics.csv</code>、<code>phase_comparison.csv</code>、<code>news_density_summary.csv</code>、<code>news_reaction_by_tag.csv</code>、<code>alert_probe.csv</code>、<code>case_pre60_market_percentiles.csv</code>。37个官方链接均返回HTTP 200且能找到股票简称；自动日期匹配的少量异常经人工核对属于“结束年份省略”或网页文本抽取问题，详见<code>source_text_audit.csv</code>。</p>
</main><footer><h2>官方处罚来源</h2><ol>{''.join(source_cards)}</ol><p class="note">本研究仅为历史数据与量化方法研究，不指向任何当前股票存在违法或操纵行为，不构成投资建议。</p></footer></article></body></html>"""
    (R / "manipulation_case_report.html").write_text(html_text, encoding="utf-8")
    print(R / "manipulation_case_report.html")


if __name__ == "__main__":
    main()
