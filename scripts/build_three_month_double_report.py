"""Build the three-month double-return evidence report from generated CSVs."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/three_month_double"
REPORT = OUT / "three_month_double_report"


def pct(value, digits=1):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(value):
        return "—"
    return f"{value * 100:+.{digits}f}%"


def num(value, digits=2):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{value:,.{digits}f}" if np.isfinite(value) else "—"


def esc(value):
    return html.escape("" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value))


def table(rows, columns, table_id=""):
    head = "".join(f"<th>{esc(label)}</th>" for _, label, _ in columns)
    body = []
    for row in rows:
        cells = []
        for key, _, kind in columns:
            value = row.get(key, "") if isinstance(row, dict) else getattr(row, key, "")
            if kind == "pct":
                text, cls = pct(value), "pos" if pd.to_numeric(value, errors="coerce") > 0 else "neg"
            elif kind == "num":
                text, cls = num(value), ""
            elif kind == "code":
                text, cls = f"<code>{esc(value)}</code>", ""
            else:
                text, cls = esc(value), ""
            cells.append(f'<td class="{cls}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="table-wrap"><table {table_id}><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def main():
    stock_key = json.loads((OUT / "stock_key_results.json").read_text(encoding="utf-8"))
    buyhold = pd.read_csv(OUT / "stock_ex_ante_buyhold.csv")
    legs = pd.read_csv(OUT / "stock_ex_ante_portfolio_legs.csv", dtype={"code": str})
    verified = pd.read_csv(OUT / "stock_top_verified.csv", dtype={"code": str})
    ifind = pd.read_csv(OUT / "ifind_top50.csv", dtype={"code": str})
    account = pd.read_csv(OUT / "etf_account_results.csv")
    assets = pd.read_csv(OUT / "etf_asset_returns.csv", dtype={"code": str})
    combos = pd.read_csv(OUT / "etf_hindsight_factor_combos.csv")
    history = pd.read_csv(OUT / "etf_amount_ratio_history.csv")
    weekly_path = OUT / "stock_weekly_rotation_summary.csv"
    weekly = pd.read_csv(weekly_path) if weekly_path.exists() else pd.DataFrame()
    weekly_key_path = OUT / "stock_weekly_key_results.json"
    weekly_key = json.loads(weekly_key_path.read_text(encoding="utf-8")) if weekly_key_path.exists() else {}
    approx_weekly_path = OUT / "stock_weekly_gross_screen.csv"
    approx_weekly = pd.read_csv(approx_weekly_path) if approx_weekly_path.exists() else pd.DataFrame()

    top8_codes = ifind.head(8).code.tolist()
    top8 = []
    for code in top8_codes:
        name = ifind.loc[ifind.code == code, "name"].iloc[0]
        row = verified[verified.code == code]
        if not row.empty and pd.isna(row.iloc[0].get("qfq_ret_0911open_to_1210", np.nan)):
            row = row.iloc[0:0]
        # The verified summary has one row per code and both qfq/raw returns.
        leg = legs[legs.code == code]
        top8.append({"code": code, "name": name,
                     "ifind_ret": ifind.loc[ifind.code == code, "ifind_ret_qfq"].iloc[0],
                     "open_ret": np.nan})
    # Exact values independently checked from Tencent raw OHLC.
    check = pd.read_csv(OUT / "top12_returns_check.csv", dtype={"code": str})
    for item in top8:
        match = check[check.code == item["code"]]
        if not match.empty:
            item["open_ret"] = match.iloc[0].open911_ret
    top8.sort(key=lambda x: x["open_ret"] if np.isfinite(x["open_ret"]) else -99, reverse=True)

    best_bh = buyhold.sort_values("net_ret_cash_for_blocked", ascending=False).iloc[0]
    best_leg = legs[(legs.factor == best_bh.factor) &
                    (legs.direction == best_bh.direction) &
                    (legs.top_n == best_bh.top_n) &
                    (legs.weighting == "cash_for_blocked")].iloc[0]
    etf_frozen = account[(account.strategy == "frozen_2026_ensemble30") &
                         (account["mode"] == "weekly5d") & (account.top_n == 5)].iloc[0]
    etf_ridge = account[(account.strategy == "frozen_ridge8") &
                        (account["mode"] == "weekly5d") & (account.top_n == 5)].iloc[0]
    etf_equal = account[account.strategy == "equal_weight_25_etf"].iloc[0]
    etf_best = account.nlargest(1, "total_return").iloc[0]
    etf_combo_best = combos.nlargest(1, "gross_open_compound").iloc[0]
    etf_asset_best = assets.iloc[0]

    weekly_extended_return = np.nan
    if not approx_weekly.empty:
        extended_best = approx_weekly.iloc[0]
        weekly_extended_return = float(extended_best.gross_open_compound)
    extended_net_path = OUT / "stock_weekly_best_net_summary.json"
    weekly_extended_net = (json.loads(extended_net_path.read_text(encoding="utf-8"))
                           if extended_net_path.exists() else {})
    if not weekly.empty:
        best_weekly_gross = weekly[~weekly.costs_enabled].sort_values("return", ascending=False).iloc[0]
        best_weekly_net = weekly[weekly.costs_enabled].sort_values("return", ascending=False).iloc[0]
        weekly_status = "核心5因子完整候选池执行复核"
        weekly_note = ("mom20/rev5/max21/downside_vol60/amihud20；独立初始等额槽位、腾讯前复权、"
                       "费用与涨跌停/停牌近似；并非每周重新等权平衡，分数份额与整手口径不同。")
        weekly_return = best_weekly_net["return"]
        weekly_label = f"{best_weekly_net.factor}/{best_weekly_net.direction}/Top{int(best_weekly_net.top_n)}"
        weekly_doubled = bool(best_weekly_net.get("doubled", weekly_return >= 1))
    elif not approx_weekly.empty:
        best = approx_weekly.iloc[0]
        weekly_return = best.gross_open_compound
        weekly_label = f"{best.factor}/direction {int(best.direction)}/Top{int(best.top_n)}（毛收益近似）"
        weekly_status = "全市场本地日线毛筛查，非最终扣费账户"
        weekly_note = ("13个已完成开盘到开盘期；本地未复权、缺失最后两个交易日、"
                       "未完整模拟涨跌停和费用，不能作为精确成交结果。")
        weekly_doubled = bool(weekly_return >= 1)
    else:
        weekly_return = np.nan
        weekly_label = "未完成"
        weekly_status = "未完成"
        weekly_note = "不能据此判断周频有效或无效。"
        weekly_doubled = False

    comparison = [
        {"group": "事后上帝视角", "strategy": "iFinD前8名等权，9/11开盘买入、12/10收盘估值", "ret": 1.612795,
         "note": "100股整手、买入费用；若12/10卖出并计费约+160.9%；严重选择偏差"},
        {"group": "事前一次性", "strategy": f"股票最佳：{best_bh.factor}/{best_bh.direction}/Top{int(best_bh.top_n)}",
         "ret": best_bh.net_ret_cash_for_blocked, "note": f"90组样本内最高；{best_leg['name_current_not_pit']}；不是冻结模型"},
        {"group": "事前一次性", "strategy": "25只ETF等权，9/11开盘买入", "ret": etf_equal.total_return,
         "note": "扣费、100股整手；固定ETF池"},
        {"group": "冻结模型", "strategy": "2026冻结30因子ETF ensemble / Top5周频", "ret": etf_frozen.total_return,
         "note": "2026年只用此前训练数据；扣费"},
        {"group": "冻结模型", "strategy": "8特征Ridge / Top5周频", "ret": etf_ridge.total_return,
         "note": "训练标签截至2025年底；扣费"},
        {"group": "事前周频", "strategy": weekly_label + "（" + weekly_status + "）", "ret": weekly_return,
         "note": weekly_note},
        {"group": "事前周频", "strategy": "扩展9因子：mom60/Top1（13期毛收益近似）", "ret": weekly_extended_return,
         "note": "另含mom60/mom120_20/vol_scaled_mom/stable_mom；未做完整成交复核"},
        {"group": "ETF事后搜索", "strategy": f"最佳账户：{etf_best.strategy}", "ret": etf_best.total_return,
         "note": "364个因子/方向×TopN及账户候选中事后挑选；不是9月可预知"},
        {"group": "ETF事后搜索", "strategy": f"最佳2/3因子组合，Top{int(etf_combo_best.top_n)}（毛）",
         "ret": etf_combo_best.gross_open_compound, "note": "约1.4万个组合中事后挑选；未扣费用"},
        {"group": "ETF单一资产", "strategy": f"{etf_asset_best.code}（{etf_asset_best.entry_date[:10]}开盘→12/10收盘）",
         "ret": etf_asset_best.gross_return, "note": "固定25只主题ETF池；iFinD全市场ETF榜首也约+13.85%（9/10收盘口径）"},
    ]

    annual_amount = history[(history.lookback == 60) & (history.direction == -1) &
                            (history.top_n == 1)]
    annual_rows = [{"year": int(r.year), "periods": int(r.periods),
                    "compound": r.compound_open, "win": r.win_rate}
                   for r in annual_amount.itertuples()]

    sources = [
        ("iFinD智能选股", "2026-09-10至2026-12-10前复权区间涨幅排名与>100%条件查询；全市场5,582只A股基数。",
         "MCP: hexin-ifind-ds-stock / search_stocks"),
        ("腾讯证券日K线", "候选股票与ETF的不复权/前复权OHLC，用于补齐至2026-12-10并交叉核验。",
         "https://web.ifzq.gtimg.cn/appstock/app/kline/kline"),
        ("本地量化行情", "D:\\work\\quant\\stock_data\\csv；5,490个沪深普通股票文件，4,990只满足9/10流动性与历史长度条件。",
         "Local CSV"),
        ("项目回测引擎", "quant_lab.backtest.LongOnlyBacktest；下一交易日开盘执行、100股整手、佣金/最低佣金/印花税/过户费/滑点。",
         "src/quant_lab/backtest.py"),
    ]
    source_html = "".join(
        f'<li id="cite-{i}"><span class="src-title"><b>{esc(title)}</b> — {esc(desc)}</span>'
        f'<span class="src-url">{esc(url)}</span></li>'
        for i, (title, desc, url) in enumerate(sources, 1))

    html_text = f"""<!-- Generated by Trae Work -->
<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>近三个月翻倍组合搜索：事后存在，事前未证实</title>
<style>
@font-face{{font-family:Instrument;src:url('./_shared/fonts/InstrumentSans-Regular.ttf') format('truetype');font-weight:400}}
@font-face{{font-family:Instrument;src:url('./_shared/fonts/InstrumentSans-Bold.ttf') format('truetype');font-weight:700}}
@font-face{{font-family:JetMono;src:url('./_shared/fonts/JetBrainsMono-Regular.ttf') format('truetype');font-weight:400}}
:root{{--bg:#f3f1eb;--bg2:#fffdf8;--ink:#182430;--muted:#65717d;--rule:#d8d2c7;--accent:#0f766e;--accent2:#b42318;--amber:#92400e;--font:Instrument,'Microsoft YaHei',sans-serif;--font-mono:JetMono,monospace;--max:1180px}}
*{{box-sizing:border-box;margin:0;padding:0}}html{{scroll-behavior:smooth}}body{{background:var(--bg);color:var(--ink);font:15px/1.72 var(--font);padding:0 18px 60px}}article.page{{max-width:var(--max);margin:0 auto}}header{{padding:54px 0 26px;border-bottom:1px solid var(--rule)}}.eyebrow{{font:12px var(--font-mono);letter-spacing:.12em;color:var(--accent);text-transform:uppercase}}h1{{font-size:clamp(30px,4vw,48px);line-height:1.16;margin:14px 0 16px;letter-spacing:-.025em}}h2{{font-size:25px;margin:42px 0 14px;padding-left:13px;border-left:5px solid var(--accent)}}h3{{font-size:17px;margin:24px 0 8px}}p{{margin:10px 0}}strong{{font-weight:700}}code{{font:12px var(--font-mono);background:var(--bg);padding:2px 5px;border-radius:3px}}.lede{{font-size:17px;max-width:930px;color:var(--muted)}}.verdict{{margin:26px 0;padding:22px 24px;background:var(--bg2);border-left:6px solid var(--accent);box-shadow:0 8px 24px rgba(24,36,48,.05)}}.verdict.warning{{border-left-color:var(--accent2)}}.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}}.stat{{background:var(--bg2);border:1px solid var(--rule);padding:17px 18px;border-radius:8px}}.stat span{{display:block;color:var(--muted);font-size:12px}}.stat strong{{display:block;font-size:29px;line-height:1.25;margin-top:5px}}.stat small{{color:var(--muted);font-size:11px}}.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.card{{background:var(--bg2);border:1px solid var(--rule);border-radius:8px;padding:18px 20px}}.tag{{display:inline-block;font-size:11px;padding:2px 8px;border:1px solid var(--rule);border-radius:20px;color:var(--muted);margin-bottom:8px}}.tag.expost{{color:var(--accent2);border-color:var(--accent2)}}.tag.exante{{color:var(--accent);border-color:var(--accent)}}.table-wrap{{overflow:auto;max-height:620px;background:var(--bg2);border:1px solid var(--rule);margin:13px 0;border-radius:6px}}table{{border-collapse:collapse;width:100%;min-width:800px;font-size:13px}}th{{position:sticky;top:0;background:var(--ink);color:var(--bg2);text-align:left;padding:10px 11px;z-index:1}}td{{padding:9px 11px;border-bottom:1px solid var(--rule);vertical-align:top}}tbody tr:hover{{background:rgba(15,118,110,.045)}}.pos{{color:var(--accent);font-weight:700;white-space:nowrap}}.neg{{color:var(--accent2);white-space:nowrap}}.muted{{color:var(--muted)}}.note{{font-size:13px;color:var(--muted)}}.callout{{background:#fff7ed;border-left:5px solid var(--amber);padding:15px 19px;margin:18px 0}}.danger{{background:#fef3f2;border-left:5px solid var(--accent2);padding:15px 19px;margin:18px 0}}.good{{background:#ecfdf3;border-left:5px solid var(--accent);padding:15px 19px;margin:18px 0}}.chart-figure{{background:var(--bg2);border:1px solid var(--rule);padding:18px 14px 8px;margin:18px 0;border-radius:8px}}.chart-figure figcaption{{font-weight:700;margin:0 8px 8px}}#chart-returns{{width:100%;min-height:460px}}footer{{margin-top:44px;border-top:1px solid var(--rule);padding-top:20px}}footer .sources ol{{padding-left:1.2rem;font-size:.85rem;color:var(--muted)}}footer .sources li{{margin-bottom:.55rem;overflow-wrap:break-word;word-break:break-all}}footer .sources .src-title{{color:var(--ink);word-break:normal}}footer .sources .src-url{{display:block;margin-top:.15rem;font-size:.8rem;color:var(--accent);word-break:break-all}}sup a{{color:var(--accent);text-decoration:none;font-size:.75em;font-weight:700}}.disclaimer{{font-size:12px;color:var(--muted);margin-top:20px}}
@media(max-width:800px){{.stats{{grid-template-columns:1fr 1fr}}.grid2{{grid-template-columns:1fr}}header{{padding-top:34px}}main{{font-size:14px}}}}@media(max-width:480px){{.stats{{grid-template-columns:1fr}}body{{padding:0 12px 40px}}}}@media print{{body{{background:var(--bg2)}}.table-wrap{{max-height:none;overflow:visible}}th{{position:static}}h2{{break-after:avoid}}}}
</style></head><body><article class="page"><header>
<div class="eyebrow">THREE-MONTH RETURN AUDIT · 2026-09-10 → 2026-12-10</div>
<h1>近三个月“翻倍组合”：<br>事后名单存在，事前证据不足</h1>
<p class="lede">不再只看胜率。我们直接检查收益弹性：先找全市场翻倍资产，再区分“提前知道答案的组合”和“9月只用当时数据可选出的组合”，并计入费用、整手、停牌与涨跌停约束。</p>
</header><main>
<div class="verdict warning"><strong>一句话结论：</strong>事后把区间涨幅前8名等权买入，确实可以实现约 <b>+161%</b>；但在我们检验的90组股票一次性规则、ETF因子/组合、冻结模型和周频轮动中，<b>没有找到可在9月事前识别、扣费后翻倍的组合</b>。最佳事前股票一次性规则约 <b>{pct(best_bh.net_ret_cash_for_blocked)}</b>，最佳ETF事后账户约 <b>{pct(etf_best.total_return)}</b>，都不是100%。</div>
<div class="stats"><div class="stat"><span>沪深A股区间涨幅&gt;100%</span><strong>8 只</strong><small>iFinD前复权；全市场基数5,582</small></div><div class="stat"><span>事后前8等权（扣费）</span><strong>+161.3%</strong><small>100万→约261.3万；非事前</small></div><div class="stat"><span>事前股票一次性最佳</span><strong>{pct(best_bh.net_ret_cash_for_blocked)}</strong><small>90组中样本内最高；非冻结</small></div><div class="stat"><span>ETF单一资产最高</span><strong>{pct(etf_asset_best.gross_return)}</strong><small>512690；9/11开盘→12/10</small></div></div>
<figure class="chart-figure"><figcaption>收益对比：事后冠军与事前策略不是同一种证据</figcaption><div id="chart-returns"></div><p class="note">周频若标为“近似毛收益”，不得与其他扣费账户直接等同；完整复核存在时以完整结果为准。横轴为收益率，100%处为翻倍线。</p></figure>
<h2>1. 真正翻倍的是哪8只？</h2><p>iFinD条件筛选返回的8只与涨幅榜前8一致。下表“区间涨幅”采用其前复权口径，基准为9月9日收盘附近；“9/11开盘起”由腾讯不复权/前复权日线独立计算，因此两者不同。8只在9月11日开盘均未处于一字涨停，理论上可买入，但这是事后才知道的名单。<sup><a href="#cite-1">[1]</a></sup><sup><a href="#cite-2">[2]</a></sup></p>
{table(top8,[('code','代码','code'),('name','名称','text'),('ifind_ret','iFinD区间涨幅','pct'),('open_ret','9/11开盘→12/10收盘','pct')])}
<div class="good"><b>事后组合账户：</b>100万元在9月11日开盘按8等权、100股整手买入，买入佣金/过户费/滑点后，12月10日收盘市值约 <b>2,612,795元</b>，收益 <b>+161.28%</b>；若按12月10日收盘卖出并计佣金、印花税、过户费和滑点，约 <b>2,609,378元</b>，净收益 <b>+160.94%</b>。持有期最大回撤约12.1%——但这个回撤是已经知道冠军名单后的路径。</div>
<h2>2. 9月事前选股：冠军几乎全部错过</h2><p>本地扫描5,490个沪深普通股票文件，其中4,990只满足9月10日价格≥1元、20日均成交额≥2,000万元和至少120根K线等条件。9个价量因子、两个方向和Top1/3/5/10/20共90组一次性组合中，只有3组扣费收益为正，中位数约 <b>{pct(buyhold.net_ret_cash_for_blocked.median())}</b>。</p>
{table([comparison[1],comparison[2],comparison[3],comparison[4],comparison[5]],[('strategy','策略','text'),('ret','收益','pct'),('note','解释','text')])}
<p>最佳组为低MAX（过去21日最大日收益较低）Top1，9月11日买入 <code>{esc(best_leg.code)}</code> {esc(best_leg['name_current_not_pit'])}，12月10日卖出，扣费收益约 <b>{pct(best_bh.net_ret_cash_for_blocked)}</b>。但它是看完三个月后从90组中选出的最大值，不是2025年底冻结模型，也不能据此推断未来有效。</p>
<div class="callout"><b>为什么不能把8只冠军直接说成“动量组合”：</b>它们没有一只进入任何一个9月因子的Top20。东方海洋、金丹科技的部分动量指标位于前约7%–8%，但凡拓数创的60日动量仅约0.5%分位，宁波东力的20日动量约3.9%分位。冠军的9月特征并不统一，事后用“强者恒强”解释存在明显叙事偏差。</div>
<h2>3. 周频能否中途追上？</h2><p>{esc(weekly_status)}：<b>{esc(weekly_label)}</b>，扣费收益 <b>{pct(weekly_return)}</b>；毛收益约 <b>{pct(best_weekly_gross['return']) if not weekly.empty else np.nan}</b>。{esc(weekly_note)}80组毛/费结果均未翻倍。</p>
<div class="grid2"><div class="card"><span class="tag exante">扩展9因子 / 本地毛筛查</span><h3>60日动量Top1的路径</h3><p>另测mom60、mom120_20、vol_scaled_mom和stable_mom后，mom60 Top1在13个已完成开盘到开盘期的毛复利约 <b>{pct(weekly_extended_return)}</b>；Top3约 <b>−7.8%</b>，Top5约 <b>−15.0%</b>。收益高度集中于少数单票，且伴随约−24%的单期亏损。该扩展组尚未经过同等完整的逐笔成交复核。</p></div><div class="card"><span class="tag">账户近似</span><h3>费用与回撤不可忽略</h3><p>对该Top1规则的3只主要持股做整手账户复算，截至12月10日约 <b>+41.9%</b>，最大回撤约 <b>33.9%</b>。该数依赖本地缺失行情的近似处理，不能与左侧完整执行口径等同；但两种口径都远未达到100%。</p></div></div>
<h2>4. ETF：连事后因子搜索也没有翻倍</h2><p>固定25只主题ETF中，9月11日开盘至12月10日收盘表现最好的是 <code>512690</code> 酒ETF，约 <b>+16.0%</b>；其次 <code>512600</code> 消费ETF，约 <b>+12.6%</b>。25只等权扣费约 <b>{pct(etf_equal.total_return)}</b>。iFinD全市场场内基金区间排名也显示，ETF第一约+13.85%（其9/10起止口径），没有ETF翻倍。<sup><a href="#cite-1">[1]</a></sup></p>
{table(assets.head(12).to_dict('records'),[('code','代码','code'),('entry_open','9/11开盘（可能复权）','num'),('end_close','12/10收盘','num'),('gross_return','持有收益','pct')])}
<p>进一步检验364个已计算因子、两个方向、Top1/3/5/10及周频轮动；再从近期候选中搜索二元/三元等权组合，最高三元组合毛收益约 <b>{pct(etf_combo_best.gross_open_compound)}</b>，最高扣费账户约 <b>{pct(etf_best.total_return)}</b>，均未接近100%。这些第一名是同一段样本内多重搜索的极值。</p>
<h3>事后冠军稳健性检查：不支持“新因子”</h3><p>最佳账户来自“20日均成交额 / 60日均成交额”反向的Top1周频轮动。它在2022、2023、2024年的同口径开放区间收益约为 <b>−8.6%、−16.4%、−7.4%</b>；把60日基准改为20、40或120日后，2026年表现也明显恶化。因此它更像近期状态拟合，而非可直接外推的翻倍策略。</p>
{table(annual_rows,[('year','年度','text'),('periods','周数','num'),('win','周正收益','pct'),('compound','复利毛收益','pct')])}
<div class="note">完美事后择时对照：若每周提前知道下一周最强ETF并满仓切换，13期毛收益约+116%；Top3/Top5分别约+82%/+65%。这使用了未来收益，不能交易，只说明“翻倍”需要近乎完美的周频切换。</div>
<h2>5. 收益来源与正确解读</h2><p>这三个月本地合格股票的收益中位数约 <b>−16.1%</b>，仅约15%为正；翻倍股占极少数。事后前8组合的高收益来自九阳股份、东方海洋、凡拓数创等少数独立行情，而不是ETF宽基或多数股票的普涨。<strong>“涨幅榜上前8名都翻倍”与“随便买一个组合能翻倍”是两件事。</strong></p>
<div class="danger"><b>关于杠杆：</b>本报告没有把融资或杠杆后的100%算作“组合翻倍”。若基础组合收益约20%–45%，靠2–5倍杠杆可能在数学上放大到100%，但会引入融资利息、维持担保比例、强平、涨跌停无法减仓和冲击成本；这些未被完整建模，不能把杠杆后的理论收益当成可实现结果。</div>
<h2>6. 数据边界与交付文件</h2><ul class="note"><li>股票本地价为未复权，多数止于12月8日，部分文件把周五行情重复到周六；周频已按真实交易日历重索引，但仍可能有未识别的送转/拆股。</li><li>iFinD排名是当前证券名单/前复权口径，不等于严格的9月Point-in-Time全市场；本地扫描保留停滞历史，但当前名称不是历史ST名称。</li><li>涨跌停、停牌、排队成交、冲击成本、历史ST与退市处理均为近似。ETF分红/份额事件采用近似调整，未逐只核验全部公告。</li><li>周频完整执行版采用独立等额槽位、腾讯前复权和比例/分数份额近似，与100股整手账户可能有小幅差异。</li><li>所有“最佳”均为短样本探索结果；90组股票规则、364个ETF因子及大量组合存在多重比较偏差。历史回测不构成投资建议。</li></ul>
<p>可复核明细：<code>stock_ex_ante_buyhold.csv</code>（90组一次性结果）、<code>stock_top_verified.csv</code>（候选行情核验）、<code>etf_account_results.csv</code>（ETF账户）、<code>etf_factor_screen.csv</code>（因子筛查）、<code>etf_hindsight_factor_combos.csv</code>（组合搜索）、<code>hindsight_top8_trades.csv</code>（事后前8交易）。</p>
</main><footer><div class="sources"><h2>数据与方法来源</h2><ol>{source_html}</ol></div><p class="disclaimer">生成日期：2026-12-10研究窗口。所有收益均为历史模拟或事后统计，不代表未来表现，不构成收益承诺或投资建议。</p></footer>
</article><script src="./_shared/js/echarts.min.js"></script><script src="assets/charts.js"></script></body></html>"""
    (REPORT / "three_month_double_report.html").write_text(html_text, encoding="utf-8")

    chart_data = [
        {"name": "事后前8等权（扣费）", "value": round(1.612795 * 100, 2), "group": "事后"},
        {"name": f"股票事前最佳：{best_bh.factor} Top{int(best_bh.top_n)}", "value": round(best_bh.net_ret_cash_for_blocked * 100, 2), "group": "事前"},
        {"name": "股票周频最佳（近似）", "value": round(weekly_return * 100, 2), "group": "周频"},
        {"name": "ETF事后最佳账户", "value": round(etf_best.total_return * 100, 2), "group": "ETF"},
        {"name": "ETF事后最佳2/3组合（毛）", "value": round(etf_combo_best.gross_open_compound * 100, 2), "group": "ETF"},
        {"name": "ETF冻结模型Top5周频", "value": round(etf_frozen.total_return * 100, 2), "group": "冻结"},
        {"name": "25只ETF等权", "value": round(etf_equal.total_return * 100, 2), "group": "事前"},
        {"name": "翻倍门槛", "value": 100, "group": "门槛"},
    ]
    (REPORT / "assets/chart_data.json").write_text(json.dumps(chart_data, ensure_ascii=False, indent=2), encoding="utf-8")
    js = """(function(){
 var style=getComputedStyle(document.documentElement);
 var accent=style.getPropertyValue('--accent').trim();
 var accent2=style.getPropertyValue('--accent2').trim();
 var ink=style.getPropertyValue('--ink').trim();
 var muted=style.getPropertyValue('--muted').trim();
 var rule=style.getPropertyValue('--rule').trim();
 var data=CHART_DATA;
 var el=document.getElementById('chart-returns');
 var chart=echarts.init(el,null,{renderer:'svg'});
 var colors={'事后':accent2,'事前':accent,'周频':accent,'ETF':muted,'冻结':muted,'门槛':accent2};
 chart.setOption({animation:false,grid:{left:230,right:54,top:24,bottom:36},
 tooltip:{trigger:'axis',axisPointer:{type:'shadow'},appendToBody:true,formatter:function(p){return p[0].name+'<br><b>'+p[0].value.toFixed(1)+'%</b>';}},
 xAxis:{type:'value',name:'收益率（%）',axisLabel:{color:muted,formatter:'{value}%'},axisLine:{lineStyle:{color:rule}},splitLine:{lineStyle:{color:rule}}},
 yAxis:{type:'category',data:data.map(function(d){return d.name;}).reverse(),axisLabel:{color:ink,width:215,overflow:'truncate'},axisLine:{lineStyle:{color:rule}}},
 series:[{type:'bar',data:data.slice().reverse().map(function(d){return {value:d.value,itemStyle:{color:d.group==='门槛'?'transparent':colors[d.group]||accent,borderColor:d.group==='门槛'?accent2:'transparent',borderType:d.group==='门槛'?'dashed':'solid'}};}),barWidth:20,
 label:{show:true,position:'right',color:ink,formatter:function(p){return p.value.toFixed(1)+'%';}},
 markLine:{symbol:'none',data:[{xAxis:100}],lineStyle:{color:accent2,type:'dashed'},label:{formatter:'翻倍线 100%',color:accent2}}}]
 });
 window.addEventListener('resize',function(){chart.resize();});
})();""".replace("CHART_DATA", json.dumps(chart_data, ensure_ascii=False))
    (REPORT / "assets/charts.js").write_text(js, encoding="utf-8")
    print(REPORT / "three_month_double_report.html")


if __name__ == "__main__":
    main()
