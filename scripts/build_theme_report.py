"""Build a self-contained HTML report from theme_factor_backtest artifacts."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from theme_factor_backtest import realized_trade_stats  # noqa: E402


def pct(value):
    return "—" if pd.isna(value) else f"{value * 100:.2f}%"


def num(value, digits=2):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def table(frame: pd.DataFrame, columns: list[tuple[str, str]], table_id: str = "") -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for key, _ in columns:
            value = row.get(key, np.nan)
            if key.endswith(("return", "drawdown", "win_rate", "volatility")):
                text = pct(value)
                cls = "pos" if isinstance(value, (int, float, np.number)) and value > 0 else "neg" if isinstance(value, (int, float, np.number)) and value < 0 else ""
            elif key in {"sharpe", "train_sharpe", "test_sharpe", "avg_trade_return"}:
                text = num(value)
                cls = "pos" if pd.notna(value) and value > 0 else "neg" if pd.notna(value) and value < 0 else ""
            elif key in {"train_ic_mean", "test_ic_mean", "coverage"}:
                text = num(value, 3)
                cls = ""
            else:
                text = html.escape(str(value))
                cls = ""
            cells.append(f'<td class="{cls}">{text}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="table-wrap"><table id="{table_id}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def main():
    source = ROOT / "artifacts" / "theme_factor_backtest"
    report = ROOT / "artifacts" / "theme_factor_backtest" / "report"
    (report / "assets").mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(source / "backtest_summary.csv")
    benchmarks = pd.read_csv(source / "theme_buy_hold.csv")
    coverage = pd.read_csv(source / "factor_coverage.csv")
    metadata = json.loads((source / "run_metadata.json").read_text(encoding="utf-8"))
    universe = pd.read_csv(source / "theme_universe.csv", dtype={"code": str})

    trade_stats = []
    for _, row in summary.iterrows():
        path = source / f"{row.asset}_trades_{row.combo}.csv"
        if path.exists():
            stats = realized_trade_stats(pd.read_csv(path, parse_dates=["date"]))
        else:
            stats = {}
        trade_stats.append(stats)
    trades = pd.DataFrame(trade_stats)
    summary = pd.concat([summary.reset_index(drop=True), trades], axis=1)
    summary.to_csv(source / "backtest_summary_with_trade_stats.csv", index=False, encoding="utf-8-sig")

    distribution_rows = []
    for asset in ("etf", "stock"):
        for selection in ("positive", "negative"):
            part = summary[(summary.asset == asset) & (summary.selection == selection) &
                           (summary.combo == summary.factor)]
            if part.empty:
                continue
            distribution_rows.append({
                "asset": asset, "selection": selection, "n": len(part),
                "test_median": part.test_return.median(), "test_mean": part.test_return.mean(),
                "positive_share": (part.test_return > 0).mean(),
                "test_best": part.test_return.max(), "test_worst": part.test_return.min()})
    distribution = pd.DataFrame(distribution_rows)
    distribution_html = table(distribution, [
        ("asset", "资产"), ("selection", "训练榜"), ("n", "因子数"),
        ("test_median", "测试收益中位数"), ("test_mean", "测试收益均值"),
        ("positive_share", "测试正收益占比"), ("test_best", "测试最佳"),
        ("test_worst", "测试最差")])

    sections = []
    for asset, label in (("etf", "ETF / LOF 主题池"), ("stock", "代表性股票池")):
        subset = summary[summary.asset == asset]
        if subset.empty:
            continue
        for selection, title in (("positive", "训练期表现最好的因子"), ("negative", "训练期表现最弱的因子")):
            part = subset[subset.selection == selection].copy()
            part = part.sort_values("train_return", ascending=selection != "positive")
            cols = [("factor", "因子/组合"), ("family", "族"), ("direction", "方向"),
                    ("train_return", "训练收益"), ("test_return", "测试收益"),
                    ("test_sharpe", "测试 Sharpe"), ("test_max_drawdown", "测试最大回撤"),
                    ("n_trades", "交易笔数"), ("closed_trades", "闭合笔数"),
                    ("trade_win_rate", "交易胜率"), ("avg_trade_return", "平均每笔收益"),
                    ("total_fees", "总费用")]
            sections.append(f"<h3>{label} · {title}</h3>" + table(part, cols))
        bench = benchmarks[benchmarks.asset == asset].sort_values("test_return", ascending=False)
        sections.append(f"<h3>{label} · 主题等权买入持有基准</h3>" + table(
            bench, [("theme", "主题"), ("n_codes", "标的数"), ("test_return", "测试收益"),
                    ("annual_return", "年化"), ("sharpe", "Sharpe"),
                    ("max_drawdown", "最大回撤")]))

    theme_rows = universe.groupby(["asset", "theme"]).agg(
        codes=("code", lambda x: ", ".join(x))).reset_index()
    universe_html = table(theme_rows, [("asset", "资产"), ("theme", "主题"), ("codes", "代码")])
    counts = coverage.groupby(["asset", "family"]).size().reset_index(name="factors")
    coverage_html = table(counts, [("asset", "资产"), ("family", "因子族"), ("factors", "有覆盖因子数")])
    n_codes = len(universe)
    generated = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M")
    best = summary[summary.combo.str.startswith("combo_positive", na=False)]
    worst = summary[summary.combo.str.startswith("combo_negative", na=False)]
    cards = []
    for _, row in pd.concat([best, worst]).iterrows():
        cards.append(f'<div class="stat"><span>{html.escape(row.asset)} · {html.escape(row.combo)}</span>'
                     f'<strong class="{"pos" if row.test_return > 0 else "neg"}">{pct(row.test_return)}</strong>'
                     f'<small>测试收益 / Sharpe {num(row.test_sharpe)} / 回撤 {pct(row.test_max_drawdown)}</small></div>')

    html_text = f"""<!-- Generated by Trae Work -->
<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>热门主题 × 全因子组合回测</title>
<style>
:root{{--bg:#f5f3ee;--bg2:#fffdf8;--ink:#1f2933;--muted:#667085;--rule:#d9d2c5;--accent:#0f766e;--accent2:#b42318;}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}
main{{max-width:1180px;margin:auto;padding:48px 28px 80px}}header{{border-bottom:3px solid var(--ink);padding-bottom:26px;margin-bottom:30px}}
h1{{font-size:36px;line-height:1.25;margin:0 0 12px}}h2{{margin-top:48px;border-left:5px solid var(--accent);padding-left:14px}}h3{{margin-top:32px;color:var(--accent)}}
p{{max-width:920px}}.muted{{color:var(--muted);font-size:13px}}.warning{{background:var(--bg2);border-left:4px solid var(--accent2);padding:16px 20px;margin:24px 0}}
.stats{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}}.stat{{background:var(--bg2);border:1px solid var(--rule);padding:18px;border-radius:8px}}
.stat span,.stat small{{display:block;color:var(--muted)}}.stat strong{{font-size:28px;display:block;margin:6px 0}}
.table-wrap{{overflow:auto;max-height:620px;border:1px solid var(--rule);background:var(--bg2)}}table{{border-collapse:collapse;width:100%;min-width:980px;font-size:13px}}
th{{position:sticky;top:0;background:var(--ink);color:var(--bg2);text-align:left;padding:10px;z-index:1}}td{{padding:9px 10px;border-bottom:1px solid var(--rule);white-space:nowrap}}
tbody tr:hover{{background:#eee9df}}.pos{{color:var(--accent2);font-weight:650}}.neg{{color:var(--accent);font-weight:650}}
a{{color:var(--accent)}}code{{background:var(--bg2);padding:2px 5px}}footer{{margin-top:50px;border-top:1px solid var(--rule);padding-top:20px;color:var(--muted);font-size:13px}}
@media(max-width:760px){{main{{padding:24px 14px}}h1{{font-size:27px}}.stats{{grid-template-columns:1fr}}}}
@media print{{body{{background:white}}.table-wrap{{max-height:none;overflow:visible}}th{{position:static}}}}
</style></head><body><main>
<header><div class="muted">QUANT RESEARCH / THEME FACTOR TEST</div><h1>热门主题 × 全适用因子<br>组合回测与正负组合筛选</h1>
<p>生成时间：{generated}（Asia/Shanghai） · 分析区间：{metadata['start']} 至 {metadata['end']} · 训练截止：{metadata['train_end']}</p></header>
<div class="warning"><strong>先读结论边界：</strong>标的是依据当前常见认知固定的“典型代表”，不是两年前的完整 PIT 主题成分，因此存在幸存者和主题选择偏差。结果用于检验代码与探索因子，不构成有效性证明或投资建议。正负排名按<strong>训练期收益</strong>选择，测试段未参与方向或组合权重拟合。</div>
<div class="stats">{''.join(cards)}</div>
<h2>1. 实验规则</h2>
<p>初始资金 100 万元，每 5 个交易日调仓，目标最多持有 5 个等权标的；T 日收盘信号、下一交易日开盘成交，佣金万三（最低 5 元）、卖出印花税千 0.5、过户费万 0.1、滑点 5bp，股票按 100 股整手。ETF 与股票独立排名和回测，避免跨资产财务字段缺失造成结构性偏差。若旧持仓停牌无法卖出、新目标已成交，可能短暂出现 6 只持仓；审计中最多持续 3 个交易日，总仓位仍接近满额且现金非负。表中的交易胜率与平均收益按 FIFO 闭合段计算，加仓/减仓会拆成多个闭合段，不等同于完整持仓周期收益。</p>
<p>因子先在各自资产池内计算截面百分位，训练 IC 决定冻结方向；再以训练期实际组合收益选出正负各 {metadata['top_k']} 个因子。另将训练期最好/最弱的前 5 个因子等权合成两个组合。测试段约一年，结果仅为小样本 OOS 观察。</p>
<h2>2. 因子覆盖</h2>
<p>注册表共尝试 {metadata['names_attempted']} 个名称；分钟/逐笔、完整龙虎榜、股东、内部人、两融、北向、监管文本、期指和宏观预期等无数据家族已排除。财务、行业、市值与事件输入只用于股票，ETF 使用量价、波动、流动性和适用的时序因子。</p>{coverage_html}
<h2>3. 正负因子与组合回报</h2>
<p>下表汇总训练期正负各 10 个单因子在测试段的分布。它比只看两个五因子等权组合更能说明：训练期赢家在样本外并未稳定延续。</p>{distribution_html}{''.join(sections)}
<h2>4. 主题标的清单</h2><p>共 {n_codes} 个固定代表标的。代码与主题映射同时保存于 <code>theme_universe.csv</code>。</p>{universe_html}
<h2>5. 无法严谨纳入的“策略”</h2>
<p>生肖概念、历史 ST 脱困、完整打板和加减息择时没有用当前名单或宏观报告期值倒填：分别需要 PIT 题材成员、历史 ST/摘帽事件、分钟逐笔与席位、宏观预期及实际发布日期。黄金、原油、猪周期等在此以可交易 ETF/代表股票表达，不等于对应的宏观或产业事件择时策略。</p>
<h2>6. 文件与复现</h2>
<p>完整训练排名、IC、覆盖、逐日权益、交易和汇总 CSV 位于 <code>artifacts/theme_factor_backtest/</code>。复现命令：</p>
<pre><code>$env:PYTHONPATH='src'
python scripts/theme_factor_backtest.py
python scripts/build_theme_report.py</code></pre>
<footer>数据来源：本地真实股票/ETF 日线、BaoStock 参考与财务公告日数据、本地 CSRC 行业历史。基金缓存重复日期已按日期去重并保留最后一条。历史结果不代表未来表现。</footer>
</main></body></html>"""
    target = report / "theme_factor_report.html"
    # Chart data: train/test scatter for selected single factors and test NAV
    # for the four ensembles.  All values are precomputed from saved outputs.
    scatter = []
    for _, row in summary[summary.combo == summary.factor].iterrows():
        scatter.append({"name": row.factor, "asset": row.asset,
                        "selection": row.selection,
                        "train": round(float(row.train_return) * 100, 3),
                        "test": round(float(row.test_return) * 100, 3)})
    nav_series = []
    for _, row in summary[summary.combo.str.startswith("combo_", na=False)].iterrows():
        equity_path = source / f"{row.asset}_equity_{row.combo}.csv"
        equity = pd.read_csv(equity_path, parse_dates=["date"])
        start = pd.Timestamp(metadata["train_end"])
        equity = equity[equity.date > start]
        if equity.empty:
            continue
        nav = equity.nav / equity.nav.iloc[0] * 100
        nav_series.append({"name": f"{row.asset}:{row.combo}",
                           "dates": [d.strftime("%Y-%m-%d") for d in equity.date],
                           "nav": [round(float(v), 3) for v in nav]})
    chart_data = {"scatter": scatter, "nav": nav_series}
    charts_js = """(function(){
var root=getComputedStyle(document.documentElement);
var accent=root.getPropertyValue('--accent').trim();
var accent2=root.getPropertyValue('--accent2').trim();
var ink=root.getPropertyValue('--ink').trim(), muted=root.getPropertyValue('--muted').trim();
var rule=root.getPropertyValue('--rule').trim(), bg2=root.getPropertyValue('--bg2').trim();
var data=__CHART_DATA__;
function base(){return {animation:false,textStyle:{color:ink},tooltip:{trigger:'item',appendToBody:true},
 grid:{left:65,right:25,top:45,bottom:55},xAxis:{axisLine:{lineStyle:{color:rule}},splitLine:{lineStyle:{color:rule}},axisLabel:{color:muted}},
 yAxis:{axisLine:{lineStyle:{color:rule}},splitLine:{lineStyle:{color:rule}},axisLabel:{color:muted}}};}
var el=document.getElementById('chart-scatter'); if(el){var c=echarts.init(el,null,{renderer:'svg'});var o=base();
o.tooltip={trigger:'item',appendToBody:true,formatter:function(p){return p.data[3]+'<br>训练 '+p.data[0]+'% / 测试 '+p.data[1]+'%';}};
o.xAxis.name='训练期收益 (%)';o.yAxis.name='测试期收益 (%)';
o.series=['etf','stock'].map(function(a){return {name:a,type:'scatter',symbolSize:9,
 itemStyle:{color:a==='etf'?accent:accent2},data:data.scatter.filter(function(d){return d.asset===a;}).map(function(d){return [d.train,d.test,d.selection,d.name];})};});
o.legend={top:5,textStyle:{color:muted}};c.setOption(o);window.addEventListener('resize',function(){c.resize();});}
var navEl=document.getElementById('chart-nav'); if(navEl){var n=echarts.init(navEl,null,{renderer:'svg'});var no=base();
no.tooltip={trigger:'axis',appendToBody:true};no.xAxis.type='category';no.yAxis.name='测试期净值（起点=100）';
var dates=data.nav.length?data.nav[0].dates:[];no.xAxis.data=dates;
no.legend={top:5,textStyle:{color:muted}};no.series=data.nav.map(function(s,i){return {name:s.name,type:'line',showSymbol:false,data:s.nav,
 lineStyle:{width:2,color:i%2?accent2:accent},itemStyle:{color:i%2?accent2:accent}};});n.setOption(no);window.addEventListener('resize',function(){n.resize();});}
})();""".replace("__CHART_DATA__", json.dumps(chart_data, ensure_ascii=False))
    (report / "assets" / "charts.js").write_text(charts_js, encoding="utf-8")
    html_text = html_text.replace('<h2>3. 正负因子与组合回报</h2>',
        '<h2>3. 正负因子与组合回报</h2>\n'
        '<figure class="chart-figure"><figcaption>训练期收益与测试期收益：训练赢家并未稳定延续</figcaption>'
        '<div id="chart-scatter" style="width:100%;min-height:430px"></div></figure>\n'
        '<figure class="chart-figure"><figcaption>四个五因子组合的测试期净值（2025-11-28 后，起点归一为 100）</figcaption>'
        '<div id="chart-nav" style="width:100%;min-height:430px"></div></figure>')
    html_text = html_text.replace('</body>', '<script src="./_shared/js/echarts.min.js"></script>\n'
                                            '<script src="assets/charts.js"></script></body>')
    target.write_text(html_text, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
