"""Build a concise Chinese HTML report for the ETF walk-forward baseline."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts" / "etf_walk_forward"


def pct(value) -> str:
    return "—" if pd.isna(value) else f"{value * 100:.2f}%"


def num(value, digits=3) -> str:
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def table(frame: pd.DataFrame, columns: list[tuple[str, str]], table_id: str = "") -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for key, _ in columns:
            value = row.get(key, np.nan)
            if key.startswith("ret_") or key in {
                "total_return", "annual_return", "max_drawdown", "win_rate",
                "trade_win_rate", "top_return", "universe_return", "spread_top_bottom",
                "mean_top_open_return", "mean_universe_open_return",
            }:
                text, cls = pct(value), "pos" if pd.notna(value) and value > 0 else "neg" if pd.notna(value) and value < 0 else ""
            elif key in {"ic", "ic_mean", "sharpe", "score"}:
                text, cls = num(value), "pos" if pd.notna(value) and value > 0 else "neg" if pd.notna(value) and value < 0 else ""
            elif key in {"fees", "total_fees", "realized_pnl"}:
                text, cls = f"{value:,.0f}" if pd.notna(value) else "—", ""
            else:
                text, cls = html.escape(str(value)), ""
            cells.append(f'<td class="{cls}">{text}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="table-wrap"><table id="{table_id}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def main() -> None:
    summary = pd.read_csv(SOURCE / "strategy_summary.csv")
    predictions = pd.read_csv(SOURCE / "prediction_audit.csv", parse_dates=["date", "exit_date"])
    targets = pd.read_csv(SOURCE / "latest_targets.csv", dtype={"code": str})
    events = pd.read_csv(SOURCE / "data_event_audit.csv")
    meta = json.loads((SOURCE / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = meta["prediction_metrics"]
    predictions["year"] = predictions.date.dt.year
    annual_ic = predictions.groupby("year").agg(
        weeks=("date", "count"), ic_mean=("ic", "mean"),
        ic_positive=("ic", lambda x: (x > 0).mean()),
        top_return=("top_return", "mean"), universe_return=("universe_return", "mean"),
        spread=("spread_top_bottom", "mean")).reset_index()
    annual_ic["top_excess"] = annual_ic.top_return - annual_ic.universe_return

    cards = []
    for key, label in (("ic_mean", "周频 Rank IC"), ("icir", "ICIR"),
                       ("mean_top_minus_universe", "Top5 周均超额"),
                       ("mean_top_minus_bottom", "Top−Bottom 周均差")):
        value = metrics.get(key, np.nan)
        cards.append(f'<div class="stat"><span>{label}</span><strong>{num(value) if key in {"ic_mean", "icir"} else pct(value)}</strong></div>')

    strategy_table = table(summary, [
        ("strategy", "策略"), ("total_return", "累计收益"), ("annual_return", "年化"),
        ("sharpe", "Sharpe"), ("max_drawdown", "最大回撤"), ("n_trades", "成交笔数"),
        ("total_fees", "费用"), ("ret_2022", "2022"), ("ret_2023", "2023"),
        ("ret_2024", "2024"), ("ret_2025", "2025"), ("ret_2026", "2026")])
    ic_table = table(annual_ic, [
        ("year", "年度"), ("weeks", "周数"), ("ic_mean", "IC均值"),
        ("ic_positive", "IC>0比例"), ("top_return", "Top5周均"),
        ("universe_return", "ETF池周均"), ("top_excess", "Top5超额"),
        ("spread", "Top−Bottom")])
    target_table = table(targets, [
        ("signal_date", "信号日"), ("code", "代码"), ("rank", "排名"),
        ("score", "模型分数"), ("raw_close", "原始收盘"), ("state", "市场状态"),
        ("exposure_limit", "仓位上限")])
    event_table = table(events, [
        ("date", "日期"), ("code", "代码"), ("previous_close", "前收"),
        ("open", "次日开盘"), ("event_ratio", "开盘/前收")])

    text = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ETF 滚动预测模型基线</title>
<style>
:root{{--bg:#f4f2ec;--paper:#fffdf8;--ink:#1d2935;--muted:#667085;--line:#d8d1c4;--teal:#0f766e;--red:#b42318;--amber:#92400e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}
main{{max-width:1240px;margin:auto;padding:44px 25px 70px}}header{{border-bottom:3px solid var(--ink);padding-bottom:22px}}
h1{{font-size:34px;line-height:1.3;margin:8px 0}}h2{{margin-top:42px;border-left:5px solid var(--teal);padding-left:12px}}h3{{color:var(--teal)}}
.muted{{color:var(--muted);font-size:13px}}.warning{{background:#fff7ed;border-left:5px solid var(--amber);padding:15px 20px;margin:22px 0}}
.bad{{background:#fef3f2;border-left:5px solid var(--red);padding:15px 20px;margin:22px 0}}.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.stat{{background:var(--paper);border:1px solid var(--line);padding:15px;border-radius:8px}}.stat span{{display:block;color:var(--muted);font-size:13px}}.stat strong{{font-size:25px}}
.table-wrap{{overflow:auto;max-height:610px;background:var(--paper);border:1px solid var(--line);margin:12px 0}}table{{border-collapse:collapse;width:100%;min-width:900px;font-size:13px}}
th{{position:sticky;top:0;background:var(--ink);color:white;text-align:left;padding:9px;z-index:1}}td{{padding:8px 9px;border-bottom:1px solid var(--line);white-space:nowrap}}
.pos{{color:var(--red);font-weight:650}}.neg{{color:var(--teal);font-weight:650}}code{{background:var(--paper);padding:2px 5px}}footer{{margin-top:42px;border-top:1px solid var(--line);padding-top:18px;color:var(--muted);font-size:13px}}
@media(max-width:800px){{main{{padding:24px 13px}}h1{{font-size:26px}}.stats{{grid-template-columns:1fr 1fr}}}}
</style></head><body><main>
<header><div class="muted">ETF WALK-FORWARD / EXECUTION-ALIGNED BASELINE</div>
<h1>ETF 多因子预测模型<br>滚动样本外研究基线</h1>
<p>训练：2018–2021 初始窗口，之后年度扩展 · 测试：2022–2026 · 信号：每周最后交易日收盘 · 执行：下一交易日开盘</p></header>
<div class="bad"><strong>结论：尚未达到可实盘依赖的预测能力。</strong>IC 接近零、年度不稳定，双倍成本后累计收益为负。风险控仓降低了回撤，但不能据此证明选股 alpha 有效。当前名单只用于观察和下一轮纸面跟踪，不构成买入建议。</div>
<div class="stats">{''.join(cards)}</div>
<h2>1. 模型与交易规则</h2>
<p>固定使用 8 个特征：20/60/120 日动量、跳过最近 5 日的 5–20 日动量、20 日均线偏离、20 日波动、20 日振幅和成交额变化。每个特征在截面上转为百分位，Ridge 模型学习相对ETF池的下一期开盘到开盘收益。模型按年度扩展窗口训练，不使用测试年度数据调参。</p>
<p>最多持有 5 只、初始资金 100 万元、100 份整数手，沿用现有佣金、最低 5 元、卖出印花税、过户费和滑点设置。风险状态仅在周度信号日确定，在下一交易日开盘执行；`risk_on / range / risk_off` 的目标总仓位分别为 100% / 60% / 30%，这些比例是预设研究值，并非测试期最优参数。</p>
<h2>2. 滚动样本外组合表现</h2>{strategy_table}
<p class="muted">等权ETF池是信号周的开盘到开盘等权收益，不含现实账户的整手、现金和费用，因此只作方向性参照。累计收益不能与其他行的扣费账户净值作完全严格比较。</p>
<h2>3. 预测质量与年度稳定性</h2>{ic_table}
<p>2024 年 IC 为负，说明因子方向并非跨年度稳定。Top5 胜率约 52%，但周均超额很小，扣除换手成本后不足以形成可靠优势。IC 是周度 Spearman 秩相关，不是沪深300次日涨跌预测准确率。</p>
<h2>4. 最新冻结信号与观察名单</h2>
<p>信号日：<strong>2026-12-04</strong>。这是本地数据截止日对应的周度信号；若要用于下一交易日，必须重新检查数据完整性、停牌、涨跌停、溢价和实际开盘。模型给出的风险仓位上限为 30%，并不表示必须用满。</p>{target_table}
<h2>5. 数据质量事件</h2>
<p>本地未复权基金价格存在份额折算/拆分造成的巨大跳空。第一版用“开盘/前收”比率近似调整事件之前的 OHLC，仅用于研究；最新下单价格仍是原始价格。以下 {len(events)} 个事件必须与基金公告和官方复权因子核对，不能把该近似当作含分红的总收益序列。</p>{event_table}
<div class="warning"><strong>样本偏差：</strong>当前 25 只 ETF/LOF 是后来选定的主题代表，不是历史 PIT 全市场ETF池，存在主题选择和幸存者偏差。固定 5 只持仓也使单一主题和单只基金权重较高。</div>
<h2>6. 下一步建议</h2>
<ol><li>扩大到全市场股票ETF/债券ETF/商品ETF的历史可交易池，并保留退市和清盘基金。</li><li>核实官方复权、分红和份额折算，修正ETF/LOF差异化费用与涨跌停成交约束。</li><li>保留本基线，开展至少 3–6 个月的每日或每周纸面预测存档，不用后续结果反向调参。</li><li>只有在扩大样本和独立滚动窗口中，扣费超额、IC 稳定性和换手控制同时改善后，再考虑更复杂模型。</li></ol>
<footer>复现：<code>python scripts/etf_walk_forward.py --end 2026-12-04</code><br>
明细：prediction_audit.csv、strategy_summary.csv、model_coefficients.csv、trades_*.csv、latest_targets.csv。历史回测不构成投资建议。</footer>
</main></body></html>"""
    target = SOURCE / "etf_model_report.html"
    target.write_text(text, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
