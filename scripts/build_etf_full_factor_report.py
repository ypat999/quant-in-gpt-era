"""Build the full-factor selection and walk-forward research report."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts" / "etf_full_factors"


def pct(value):
    return "—" if pd.isna(value) else f"{value * 100:.2f}%"


def num(value, digits=3):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def table(frame, columns, table_id=""):
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = []
    for _, row in frame.iterrows():
        cells = []
        for key, _ in columns:
            value = row.get(key, np.nan)
            if key.startswith("ret_") or key in {"total_return", "max_drawdown", "top_return",
                                                  "universe_return", "spread_top_bottom"}:
                text, cls = pct(value), "pos" if pd.notna(value) and value > 0 else "neg" if pd.notna(value) and value < 0 else ""
            elif key in {"sharpe", "ic", "ic_mean", "train_ic", "score"}:
                text, cls = num(value), "pos" if pd.notna(value) and value > 0 else "neg" if pd.notna(value) and value < 0 else ""
            elif key in {"total_fees", "realized_pnl"}:
                text, cls = f"{value:,.0f}" if pd.notna(value) else "—", ""
            elif key == "family_counts":
                text, cls = html.escape(str(value)).replace('"', ""), ""
            else:
                text, cls = html.escape(str(value)), ""
            cells.append(f'<td class="{cls}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap"><table id="{table_id}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def main():
    summary = pd.read_csv(SOURCE / "strategy_summary.csv")
    selection = pd.read_csv(SOURCE / "annual_factor_selection.csv")
    training = pd.read_csv(SOURCE / "training_summary.csv")
    predictions = pd.read_csv(SOURCE / "prediction_audit.csv", parse_dates=["date"])
    targets = pd.read_csv(SOURCE / "latest_targets.csv", dtype={"code": str})
    meta = json.loads((SOURCE / "run_metadata.json").read_text(encoding="utf-8"))
    predictions["year"] = predictions.date.dt.year
    yearly = predictions.groupby("year").agg(
        weeks=("date", "count"), ic_mean=("ic", "mean"), ic_positive=("ic", lambda x: (x > 0).mean()),
        top=("top_return", "mean"), universe=("universe_return", "mean"),
        spread=("spread_top_bottom", "mean")).reset_index()
    yearly["top_excess"] = yearly.top - yearly.universe
    repeat = selection.groupby("factor").agg(
        years=("year", "nunique"), family=("family", "first"),
        mean_train_ic=("train_ic", "mean"),
        directions=("direction", lambda x: "/".join(map(str, sorted(set(x))))),
        best_rank=("selected_rank", "min")).reset_index()
    repeat = repeat.sort_values(["years", "best_rank"], ascending=[False, True])
    latest = targets[targets.model == "ensemble"].head(10)

    cards = []
    for label, value, formatter in (
        ("注册因子", meta.get("factor_count_registry"), lambda x: f"{x}"),
        ("本次产出发作板", meta.get("computed_panels"), lambda x: f"{x}"),
        ("年度入选上限", 60, lambda x: f"{x}"),
        ("集成因子数", 30, lambda x: f"{x}"),
        ("五年均入选", int((repeat.years == 5).sum()), lambda x: f"{x}"),
    ):
        cards.append(f'<div class="stat"><span>{label}</span><strong>{formatter(value)}</strong></div>')

    text = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>全因子组合与滚动样本外结果</title><style>
:root{{--bg:#f3f1eb;--paper:#fffdf8;--ink:#1b2733;--muted:#667085;--line:#d8d1c4;--teal:#0f766e;--red:#b42318;--amber:#92400e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}main{{max-width:1280px;margin:auto;padding:42px 24px 70px}}h1{{font-size:33px;margin:8px 0}}h2{{margin-top:40px;border-left:5px solid var(--teal);padding-left:12px}}.muted{{color:var(--muted);font-size:13px}}
.warning{{background:#fff7ed;border-left:5px solid var(--amber);padding:15px 20px;margin:22px 0}}.bad{{background:#fef3f2;border-left:5px solid var(--red);padding:15px 20px;margin:22px 0}}.stats{{display:flex;gap:12px;flex-wrap:wrap}}.stat{{background:var(--paper);border:1px solid var(--line);padding:13px 20px;border-radius:8px;min-width:140px}}.stat span{{display:block;color:var(--muted);font-size:12px}}.stat strong{{font-size:25px}}
.table-wrap{{overflow:auto;max-height:620px;background:var(--paper);border:1px solid var(--line);margin:12px 0}}table{{border-collapse:collapse;width:100%;min-width:900px;font-size:13px}}th{{position:sticky;top:0;background:var(--ink);color:white;text-align:left;padding:9px;z-index:1}}td{{padding:8px 9px;border-bottom:1px solid var(--line);white-space:nowrap}}.pos{{color:var(--red)}}.neg{{color:var(--teal)}}code{{background:var(--paper);padding:2px 5px}}footer{{margin-top:40px;border-top:1px solid var(--line);padding-top:16px;color:var(--muted);font-size:13px}}
</style></head><body><main><header><div class="muted">FULL FACTOR LIBRARY / TRAIN-ONLY SELECTION / WALK-FORWARD</div><h1>全因子扩大组合<br>年度滚动筛选与样本外检验</h1>
<p>528 个注册因子全部建立说明；可计算项在 25 只 ETF/LOF 上实际尝试。2022–2026 每年仅用之前的训练周确定方向、IC 强度、相关性去重和权重。</p></header>
<div class="warning"><b>这是新的研究假设，不是已确认的独立样本外成功。</b>同一段 2022–2026 数据已被此前多轮实验查看；从数百因子中筛选仍有严重多重比较风险。改善主要来自 2025 年，2022–2024 并不稳定。必须冻结规则做前瞻跟踪，不能直接实盘。</div>
<div class="stats">{''.join(cards)}</div>
<h2>1. 扩大组合怎么做</h2><p>按训练期周频 Rank IC 计算方向和 <code>|IC|×√周数</code> 评分；至少 40 个有效训练周、|IC|≥0.005 才进入候选。按评分排序，单因子族每年最多 20 个，训练周截面 rank 相关绝对值 ≥0.95 视为重复并跳过，最终最多 60 个。</p>
<p><b>ensemble</b> 使用评分最高的 30 个因子，按训练 IC 方向转换为截面排名后等权合成；缺失因子按“有效因子数”平均，不把完全缺失 ETF 当成中性。<b>ridge60</b> 使用最多 60 个因子做 Ridge，缺失 rank 仅在至少 1/3 因子有效时以中性 0 补齐。风险状态只控制 100%/60%/30% 仓位上限，不预测指数次日方向。</p>
{table(training,[('year','测试年'),('train_weeks','训练周'),('candidates','IC候选'),('selected','入选'),('ensemble_k','集成数'),('family_counts','族分布')])}
<h2>2. 扣费组合结果</h2>{table(summary,[('strategy','策略'),('total_return','累计收益'),('sharpe','Sharpe'),('max_drawdown','最大回撤'),('n_trades','成交笔数'),('total_fees','费用'),('ret_2022','2022'),('ret_2023','2023'),('ret_2024','2024'),('ret_2025','2025'),('ret_2026','2026')])}
<p class="muted">等权 ETF 池基准与账户扣费口径并不完全一致，详见逐周预测和此前报告。双倍成本包含佣金最低收费、印花税、过户费和滑点同步加倍。</p>
<h2>3. 逐周预测质量</h2>{table(yearly,[('year','年度'),('weeks','周数'),('ic_mean','IC均值'),('ic_positive','IC>0'),('top','Top5周均'),('universe','ETF池周均'),('top_excess','Top5超额'),('spread','Top−Bottom')])}
<h2>4. 连续入选因子</h2><p>下表只反映<b>训练期</b>入选持续性，不是测试期收益排名。方向可能随年份变化；高度相似的窗口因子即使名称不同，也不应视为独立信息源。完整 60×5 明细见 annual_factor_selection.csv。</p>
{table(repeat.head(50),[('factor','因子'),('family','族'),('years','入选年数'),('mean_train_ic','平均训练IC'),('directions','方向'),('best_rank','最佳顺序')])}
<h2>5. 最新观察名单</h2><p>信号日 {html.escape(str(latest.signal_date.iloc[0]) if len(latest) else '—')}。这是冻结滚动模型在该日的输出，不是 12 月 7 日收盘后的新指令，也不是立即买入建议。</p>
{table(latest,[('code','代码'),('rank','排名'),('score','分数'),('raw_close','原始收盘'),('state','状态'),('exposure_limit','仓位上限')])}
<h2>6. 数据与解释边界</h2><p>ETF 没有上市公司财务、股东、龙虎榜、内部人、订单簿等记录，相关因子即使在股票注册表中可计算，也不能直接套到 ETF。只有具备合法成分股映射和 PIT 聚合时才可扩展。基金份额折算采用事件缺口近似调整，仍需官方复权与分红数据核对。固定 25 只主题代表 ETF 有幸存者和主题选择偏差。</p>
<footer>配套：factor_encyclopedia.html（528项场景与盈亏机制）、factor_run_audit.csv（逐项运行状态）、prediction_audit.csv（逐周预测）、annual_factor_selection.csv（年度训练选择）。历史回测不构成投资建议。</footer>
</main></body></html>"""
    target = SOURCE / "full_factor_report.html"
    target.write_text(text, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
