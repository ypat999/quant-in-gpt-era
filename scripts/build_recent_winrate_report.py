"""Build a compact evidence report for the recent win-rate search."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/recent_winrate"


def pct(x):
    return "—" if pd.isna(x) else f"{x * 100:.1f}%"


def table(frame, columns):
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            if key in {"win_rate_positive", "win_rate_vs_universe", "period_compound_top_equal_open",
                       "mean_excess", "total_return", "max_drawdown", "trade_win_rate"}:
                text = pct(value)
            elif key in {"sharpe"}:
                text = "—" if pd.isna(value) else f"{value:.2f}"
            elif isinstance(value, (float, np.floating)):
                text = f"{value:.3f}"
            else:
                text = html.escape(str(value))
            cells.append(f"<td>{text}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def main():
    combos = pd.read_csv(OUT / "combination_summary.csv")
    recent = combos[combos.history_year.isna()].copy()
    top5 = recent[recent.top_n == 5].sort_values("win_rate_positive", ascending=False)
    single = pd.read_csv(OUT / "single_factor_recent.csv")
    pair = pd.read_csv(OUT / "pair_search_8of8.csv")
    latest_rows = []
    for combo in ("blend8", "defense4", "lowcorr6"):
        signal = pd.read_csv(OUT / f"combo_{combo}.csv", index_col=0, parse_dates=True)
        scores = signal.loc["2026-12-10"].sort_values(ascending=False)
        for rank, (code, score) in enumerate(scores.head(5).items(), 1):
            latest_rows.append({"combo": combo, "rank": rank, "code": code, "score": score,
                                "execution": "2026-12-11 open; conditional on data/suspension/premium checks"})
    latest = pd.DataFrame(latest_rows)
    periods = pd.read_csv(OUT / "combination_recent_periods.csv")
    blend = periods[(periods.combo == "blend8") & (periods.top_n == 5)]
    history_frames = []
    for combo in ("blend8", "defense4", "lowcorr6"):
        path = OUT / f"history_periods_{combo}.csv"
        hist = pd.read_csv(path, parse_dates=["signal_date"])
        hist["year"] = hist.signal_date.dt.year
        annual = hist.groupby("year").agg(periods=("win", "size"), win_rate=("win", "mean"),
                                          compound=("top_return", lambda x: (1 + x).prod() - 1)).reset_index()
        annual["combo"] = combo
        history_frames.append(annual)
    history = pd.concat(history_frames, ignore_index=True)
    ci = binomtest(7, 8).proportion_ci(method="wilson")
    metadata = {
        "window": "2026-10-08..2026-12-10; eight completed weekly open-to-open periods",
        "raw_p_7_of_8": binomtest(7, 8, 0.5, alternative="greater").pvalue,
        "wilson95_7_of_8": [ci.low, ci.high],
        "factor_directions_tested": int(len(single)),
        "pair_candidates_with_7plus": int(len(pair)),
    }
    (OUT / "conclusion_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    text = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>近两个月高胜率因子组合审计</title><style>
:root{{--bg:#f3f1eb;--paper:#fffdf8;--ink:#1b2733;--muted:#667085;--line:#d8d1c4;--teal:#0f766e;--red:#b42318;--amber:#92400e}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}main{{max-width:1280px;margin:auto;padding:40px 24px 70px}}h1{{font-size:33px;margin:8px 0}}h2{{margin-top:38px;border-left:5px solid var(--teal);padding-left:12px}}.warning{{background:#fff7ed;border-left:5px solid var(--amber);padding:15px 20px;margin:20px 0}}.bad{{background:#fef3f2;border-left:5px solid var(--red);padding:15px 20px;margin:20px 0}}.good{{background:#ecfdf3;border-left:5px solid var(--teal);padding:15px 20px;margin:20px 0}}.stats{{display:flex;gap:12px;flex-wrap:wrap}}.stat{{background:var(--paper);border:1px solid var(--line);padding:13px 20px;border-radius:8px;min-width:160px}}.stat span{{display:block;color:var(--muted);font-size:12px}}.stat strong{{font-size:24px}}.table-wrap{{overflow:auto;max-height:620px;background:var(--paper);border:1px solid var(--line);margin:12px 0}}table{{border-collapse:collapse;width:100%;min-width:850px;font-size:13px}}th{{position:sticky;top:0;background:var(--ink);color:#fff;text-align:left;padding:9px}}td{{padding:8px 9px;border-bottom:1px solid var(--line);white-space:nowrap}}code{{background:var(--paper);padding:2px 5px}}footer{{margin-top:36px;border-top:1px solid var(--line);padding-top:16px;color:var(--muted);font-size:13px}}
</style></head><body><main><header><div class="muted">RECENT TWO-MONTH WIN-RATE AUDIT / 25 ETF + DEFENSIVE ASSETS</div><h1>近两个月高胜率因子组合<br>找到了什么，又不能证明什么</h1>
<p>窗口：2026-10-08 至 2026-12-10。完整周度持有期共 8 个，收益按信号后下一交易日开盘到下一信号后开盘计算。行情来自东方财富与 iFinD 快照并交叉检查。</p></header>
<div class="bad"><b>结论：</b>按“Top1 已平仓交易”或“特定周频 Top1 组合正收益”口径，blend8/blend12/all18 达到 <b>7/8 = 87.5%</b>；但按 5 只组合的账户 FIFO 交易口径，blend8 只有 <b>61.5%</b>，日度净值上涨比例约 <b>48.9%</b>。因此不能笼统宣称存在 80% 胜率的可交易组合。</div>
<div class="stats"><div class="stat"><span>最佳周频正收益</span><strong>87.5%</strong></div><div class="stat"><span>95% Wilson区间</span><strong>52.9–97.8%</strong></div><div class="stat"><span>检验因子方向</span><strong>{metadata['factor_directions_tested']}</strong></div><div class="stat"><span>8/8组合</span><strong>未找到</strong></div></div>
<h2>1. 可达到80%的特定口径</h2><p>blend8 固定由 8 个因子组成：上行半方差（反向）、KUP2、KSFT（反向）、alpha060、Dimson beta（反向）、5日隔夜/日内反转、RSV10（反向）、alpha038。各因子先转截面百分位，再等权合成。它是在近期结果出来后从事前候选中选出的，属于<b>探索性样本内组合</b>，不是2025年底冻结模型。</p>
{table(top5,[('combo','组合'),('top_n','持仓数'),('periods','期数'),('win_rate_positive','正收益期'),('win_rate_vs_universe','跑赢同池'),('period_compound_top_equal_open','累计毛收益'),('mean_excess','平均每期超额')])}
<p>Top1 口径下，blend8、blend12、all18 均为 7/8；Top5 口径下只有 blend8/blend12 为 75%，并非 80%。blend8 Top1 的账户回测为 8 次已平仓交易中 7 次盈利，费用后累计约 +19.9%；这个数字只对应高度集中的单标的轮换，不能外推到 Top5。</p>
<h2>2. blend8 的8个完整持有期</h2>{table(blend,[('signal_date','信号日'),('top_codes','Top5'),('top_return','开盘到开盘'),('universe_return','同池'),('win','正收益'),('win_vs_universe','跑赢同池'),('n_top_positive','Top5上涨数')])}
<h2>3. 历史稳定性：不支持“长期高胜率”</h2>{table(history,[('combo','组合'),('year','年度'),('periods','周数'),('win_rate','周正收益率'),('compound','周收益复合')])}
<p>blend8 在 2022、2023、2026 年前序样本的周正收益比例约 38%、46%、47%；2026 年最近 8 期之前的 8 期也只有 3/8 正收益。近两个月的高胜率具有明显状态依赖。参数邻域也不稳：5日持有期 Top5 为 62.5%，10日为 71.4%，1日为 62.5%。</p>
<h2>4. 多重比较与统计解释</h2><p>单次随机方向下，7/8 或更好的单侧二项 p 值约 <b>{metadata['raw_p_7_of_8']:.4f}</b>；但本轮检验了约 {metadata['factor_directions_tested']} 个因子方向以及后续组合，保守 Bonferroni 校正后不再显著。8 期的 95% Wilson 区间为约 52.9%–97.8%，不足以证明未来胜率超过80%。</p>
<h2>5. 另一种高胜率：货币/低波动资产</h2><p>银华日利 511880 在相同 8 个持有期中 7 期为正（87.5%），但开盘到开盘平均每期仅约 0.019%、累计约 0.15%。这说明“高胜率”可通过低波动现金管理工具实现，但收益很低，且货币ETF的交易费用、折溢价、买卖价差和计价方式必须单独核实，不能与股票ETF组合直接比较。</p>
<h2>6. 2026-12-10收盘后的观察排序</h2><p>对应下一交易日 <b>2026-12-11 开盘</b>，不是已成交建议。实际下单前必须重新检查数据完整性、停牌、涨跌停、IOPV/溢价、买卖价差和券商费用。</p>{table(latest,[('combo','组合'),('rank','排名'),('code','代码'),('score','分数'),('execution','执行条件')])}
<div class="warning"><b>建议：</b>若目标是研究高胜率，优先把 blend8 冻结并做前瞻纸面跟踪，不允许再根据12月11日之后的结果调参；若目标是可交易的 Top5 组合，当前没有达到80%账户胜率的证据，应优先考虑 defense4 的低波动风险特征，而不是追求单标的87.5%的数字。</div>
<footer>明细：single_factor_recent.csv、combination_summary.csv、combination_recent_periods.csv、account_trades_*.csv、pair_search_8of8.csv。历史收益为研究近似；ETF卖出印花税、份额事件、数据精度和成交约束仍需进一步核实。不构成投资建议。</footer>
</main></body></html>"""
    target = OUT / "winrate_report.html"
    target.write_text(text, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
