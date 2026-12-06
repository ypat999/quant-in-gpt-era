"""Report for the 2018-2021 train / 2022-2026 test cycle experiment."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts" / "theme_factor_4y"
REPORT = SOURCE / "report"


def pct(x):
    return "—" if pd.isna(x) else f"{x*100:.2f}%"


def num(x, n=2):
    return "—" if pd.isna(x) else f"{x:.{n}f}"


def table(df, cols, gid=""):
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in cols)
    body = []
    for _, r in df.iterrows():
        cells = []
        for key, _ in cols:
            v = r.get(key, np.nan)
            if key in {"train_return", "test_return", "total_return", "annual_return",
                       "max_drawdown", "win_rate", "avg_trade_return", "positive_share"} or \
               (isinstance(key, str) and key.startswith("20")):
                text, cls = pct(v), "pos" if pd.notna(v) and v > 0 else "neg" if pd.notna(v) and v < 0 else ""
            elif "sharpe" in key:
                text, cls = num(v), "pos" if pd.notna(v) and v > 0 else "neg" if pd.notna(v) and v < 0 else ""
            elif key in {"train_ic_mean", "test_ic_mean"}:
                text, cls = num(v, 3), ""
            else:
                text, cls = html.escape(str(v)), ""
            cells.append(f'<td class="{cls}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap"><table id="{gid}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(SOURCE / "long_cycle_summary.csv")
    s = s.rename(columns={"total_return": "test_return", "sharpe": "test_sharpe",
                          "annual_return": "test_annual_return"})
    # compute_metrics has no n_trades key; recover full-period counts from files.
    counts = {}
    for asset in ("etf", "stock"):
        for path in SOURCE.glob(f"{asset}_trades_*.csv"):
            counts[(asset, path.stem.replace(f"{asset}_trades_", ""))] = len(pd.read_csv(path))
    s["n_trades"] = [counts.get((r.asset, r.combo), 0) for r in s.itertuples()]
    annual = pd.read_csv(SOURCE / "annual_returns.csv")
    watch = pd.read_csv(SOURCE / "latest_watchlist.csv", dtype={"code": str})
    rank = pd.read_csv(SOURCE / "train_factor_ranking.csv")
    meta = json.loads((SOURCE / "run_metadata.json").read_text(encoding="utf-8"))
    # Main frozen weekly results for selected factors and ensembles.
    base = s[s.variant == "weekly"].copy()
    ensemble = base[base.family == "ensemble"]
    daily = s[s.variant == "daily"].copy()
    cost2 = s[s.variant == "weekly_cost2"].copy()
    ma200 = s[s.variant.str.contains("ma200", na=False)].copy()
    sections = []
    for asset in ("etf", "stock"):
        for sel, title in (("positive", "训练期正向 Top10"), ("negative", "训练期负向 Top10")):
            part = base[(base.asset == asset) & (base.selection == sel) & (base.family != "ensemble")]
            cols = [("factor", "因子"), ("family", "族"), ("direction", "方向"),
                    ("train_return", "18–21训练"), ("test_return", "22–26测试"),
                    ("test_sharpe", "测试Sharpe"), ("max_drawdown", "最大回撤"),
                    ("n_trades", "交易数"), ("trade_win_rate", "FIFO胜率")]
            sections.append(f"<h3>{asset} · {title}</h3>" + table(part, cols))
        part = ensemble[ensemble.asset == asset]
        sections.append(f"<h3>{asset} · 五因子组合：日频 / 双倍成本 / MA200过滤</h3>")
        if not part.empty:
            sections.append(table(part, [("combo", "组合"), ("variant", "规则"),
                                         ("train_return", "训练"), ("test_return", "测试"),
                                         ("test_sharpe", "Sharpe"), ("max_drawdown", "回撤"),
                                         ("n_trades", "交易数")]))
        yr = annual[(annual.asset == asset) & (annual.combo.str.startswith("combo_", na=False))]
        if not yr.empty:
            year_cols = [(c, c) for c in yr.columns if c.isdigit()]
            sections.append("<h3>五因子组合分年度收益</h3>" + table(
                yr, [("combo", "组合")] + year_cols))
    # Post-hoc robustness: explicitly not the frozen selection.
    weekly_single = base[(base.family != "ensemble") & (base.selection != "benchmark")]
    robust = weekly_single[(weekly_single.test_return > 0) &
                           (weekly_single.test_sharpe > 0.5)].copy()
    if not cost2.empty:
        c2 = cost2[["asset", "combo", "test_return", "test_sharpe"]].rename(
            columns={"test_return": "cost2_return", "test_sharpe": "cost2_sharpe"})
        robust = robust.merge(c2, on=["asset", "combo"], how="left")
    robust = robust.sort_values(["asset", "test_sharpe"], ascending=[True, False])
    robust_html = table(robust.head(40), [
        ("asset", "资产"), ("factor", "因子"), ("selection", "训练榜"),
        ("train_return", "18–21训练"), ("test_return", "22–26测试"),
        ("test_sharpe", "测试Sharpe"), ("cost2_return", "双倍成本测试"),
        ("cost2_sharpe", "双倍成本Sharpe"), ("max_drawdown", "最大回撤")])
    watch_html = table(watch, [("asof", "信号日"), ("asset", "资产"), ("selection", "组合"),
                               ("code", "代码"), ("theme", "主题"), ("rank", "排名"),
                               ("latest_close", "最新收盘"), ("valid_factor_votes", "有效因子票数"),
                               ("regime_risk_on_510300", "指数MA200之上")])
    bench = base[base.family == "benchmark"]
    bench_html = table(bench, [("asset", "资产"), ("combo", "主题"),
                               ("test_return", "2022–26收益"), ("test_annual_return", "年化"),
                               ("test_sharpe", "Sharpe"), ("max_drawdown", "最大回撤")])
    cards = []
    for _, r in ensemble[ensemble.variant == "weekly_cost1"].iterrows():
        cards.append(f'<div class="stat"><span>{r.asset} · {r.combo}</span>'
                     f'<strong class="{"pos" if r.test_return>0 else "neg"}">{pct(r.test_return)}</strong>'
                     f'<small>训练 {pct(r.train_return)} / Sharpe {num(r.test_sharpe)}</small></div>')
    html_text = f"""<!-- Generated by Trae Work -->
<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>四年牛熊周期：2018–2021训练与2022–2026测试</title><style>
:root{{--bg:#f4f2ec;--bg2:#fffdf8;--ink:#1d2935;--muted:#667085;--rule:#d8d1c4;--accent:#0f766e;--accent2:#b42318}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}
main{{max-width:1200px;margin:auto;padding:46px 26px 80px}}header{{border-bottom:3px solid var(--ink);padding-bottom:24px}}h1{{font-size:34px;line-height:1.3;margin:8px 0}}h2{{margin-top:46px;border-left:5px solid var(--accent);padding-left:13px}}h3{{margin-top:30px;color:var(--accent)}}p{{max-width:980px}}.muted{{color:var(--muted);font-size:13px}}
.warning{{background:var(--bg2);border-left:4px solid var(--accent2);padding:16px 20px;margin:24px 0}}.stats{{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}}.stat{{background:var(--bg2);border:1px solid var(--rule);padding:16px;border-radius:8px}}.stat span,.stat small{{display:block;color:var(--muted)}}.stat strong{{font-size:27px;display:block}}
.table-wrap{{overflow:auto;max-height:650px;border:1px solid var(--rule);background:var(--bg2);margin:12px 0}}table{{border-collapse:collapse;width:100%;min-width:960px;font-size:13px}}th{{position:sticky;top:0;background:var(--ink);color:var(--bg2);text-align:left;padding:9px;z-index:1}}td{{padding:8px 9px;border-bottom:1px solid var(--rule);white-space:nowrap}}.pos{{color:var(--accent2);font-weight:650}}.neg{{color:var(--accent);font-weight:650}}code{{background:var(--bg2);padding:2px 5px}}footer{{margin-top:48px;border-top:1px solid var(--rule);padding-top:18px;color:var(--muted);font-size:13px}}
@media(max-width:760px){{main{{padding:24px 13px}}h1{{font-size:26px}}.stats{{grid-template-columns:1fr}}}}@media print{{.table-wrap{{max-height:none;overflow:visible}}th{{position:static}}}}
</style></head><body><main><header><div class="muted">LONG CYCLE / DAILY TRADING RESEARCH</div><h1>2018–2021 训练，2022–2026 测试<br>四年牛熊假设下的因子稳定性</h1>
<p>信号截止：2026-12-04（本地最新交易日） · 训练 IC 标签净化：5 日 · 数据与标的限制见文末</p></header>
<div class="warning"><strong>不要把“测试期事后稳健榜”当成新的样本外承诺。</strong>正负 Top10 和五因子组合均只由 2018–2021 数据选择，2022–2026 仅用于冻结测试。报告后半部分的稳健因子筛选使用了测试期结果，只能作为下一阶段假设。固定代表标的不是历史完整主题成分，仍有幸存者偏差。</div>
<div class="stats">{''.join(cards)}</div>
<h2>1. 实验设计</h2><p>2018-01-01 至 2021-12-31 为训练段，2022-01-01 至 2026-12-04 为测试段；训练末尾 5 个前瞻标签不参与 IC。先按训练 IC 从全部有覆盖因子中取正负各 30 个进入组合模拟，再按训练实际收益选正负各 10 个及前五等权组合。</p>
<p>基准规则为 5 日调仓、最多 5 只、100 万元、次日开盘、佣金/印花税/过户费/滑点。日频（每 1 日调仓）、双倍成本和沪深300收盘高于200日均线过滤是稳健性检查，不是在测试段重新调参。</p>
<h2>2. 冻结样本外结果</h2>{''.join(sections)}
<h2>3. 主题买入持有基准（2022–2026）</h2>{bench_html}
<h2>4. 测试期事后稳健因子（探索性）</h2><p>筛选条件仅为：测试期收益为正、Sharpe&gt;0.5；表中同时列出双倍成本结果。由于使用了测试期排序，需在下一独立区间或滚动 walk-forward 中验证。</p>{robust_html}
<h2>5. 最新规则观察清单</h2><p>以下为 2026-12-04 收盘后按训练选出的五因子组合计算的排名，不是 2026-12-07 已成交指令；下一交易日开盘还需检查停牌、涨跌停、流动性和实际缺口。若指数在 MA200 下方，MA200 变体应空仓/不新增风险。</p>{watch_html}
<h2>6. 对日级交易的可用结论与边界</h2><p>优先使用“多年度同向、测试期不是只靠一年、双倍成本后仍存活”的因子；对月频季节项，不把前向填充的日数当作独立样本。日频调仓会显著增加换手，必须用费用后收益而非 IC 或毛收益判断。主题ETF与股票分开使用，不把财务因子套到ETF上。</p>
<p>生肖概念、历史ST脱困、完整打板、加减息预期和宏观意外仍缺 PIT 数据；当前结果不能指导这些策略的历史还原。2018 年初行业、部分新上市ETF和财务字段存在自然缺失，未用当前成员或后来发布值回填。</p>
<footer>复现：<code>python scripts/long_cycle_factor_backtest.py</code>；汇总：<code>long_cycle_summary.csv</code>、<code>annual_returns.csv</code>、<code>latest_watchlist.csv</code>。历史回测不构成投资建议。</footer>
</main></body></html>"""
    target = REPORT / "long_cycle_report.html"
    target.write_text(html_text, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
