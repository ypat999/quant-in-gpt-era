"""Render the priority-paper queue and actual mechanism-test results."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "paper_methods"


def pct(value):
    return "—" if pd.isna(value) else f"{value * 100:.2f}%"


def num(value, digits=3):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def table(frame, columns, max_rows=None):
    if max_rows:
        frame = frame.head(max_rows)
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            if key.startswith("ret_") or key in {"total_return", "max_drawdown", "top_return", "universe_return"}:
                text = pct(value)
                cls = "pos" if pd.notna(value) and value > 0 else "neg" if pd.notna(value) and value < 0 else ""
            elif key in {"sharpe", "ic", "mean_ic", "total_fees"}:
                text = f"{value:,.0f}" if key == "total_fees" and pd.notna(value) else num(value)
                cls = "pos" if pd.notna(value) and value > 0 else "neg" if pd.notna(value) and value < 0 else ""
            else:
                text = html.escape(str(value))
                cls = ""
            cells.append(f'<td class="{cls}">{text}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def main():
    papers = pd.read_csv(ROOT / "catalog" / "priority_papers_2026.csv").sort_values("priority")
    summary_path = ROOT / "artifacts/paper_methods_hs/stock/method_summary.csv"
    if not summary_path.exists():
        summary_path = ROOT / "artifacts/paper_methods/stock/method_summary.csv"
    summary = pd.read_csv(summary_path)
    prediction_path = summary_path.parent / "prediction_audit.csv"
    predictions = pd.read_csv(prediction_path, parse_dates=["date"])
    ic = predictions.groupby("method").agg(
        weeks=("date", "count"), mean_ic=("ic", "mean"),
        top_weekly=("top_return", "mean"), universe_weekly=("universe_return", "mean")).reset_index()
    summary = summary.merge(ic, on="method", how="left")
    meta = json.loads((summary_path.parent / "run_metadata.json").read_text(encoding="utf-8"))
    code_n = meta.get("n_codes")
    stress_path = ROOT / "artifacts/paper_methods_stress/stock/method_summary.csv"
    stress = pd.read_csv(stress_path) if stress_path.exists() else pd.DataFrame()
    summary = summary.sort_values("sharpe", ascending=False)
    tested = papers[papers.implementation_status.str.contains("test", na=False)]

    cards = "".join([
        f'<div class="stat"><span>优先论文/方向</span><strong>{len(papers)}</strong></div>',
        f'<div class="stat"><span>本轮机制测试</span><strong>{len(tested)}</strong></div>',
        f'<div class="stat"><span>沪深股票样本</span><strong>{code_n}</strong></div>',
        f'<div class="stat"><span>统一年度滚动</span><strong>2022–26</strong></div>',
    ])
    paper_table = table(papers, [
        ("priority", "#"), ("year", "年份"), ("title", "论文/方向"),
        ("source", "来源"), ("implementation_status", "复现状态"),
        ("tested_methods", "本轮方法"), ("data_requirement", "数据需求"),
        ("next_step", "下一步"), ("key_caveat", "关键限制")])
    result_table = table(summary, [
        ("method", "方法"), ("total_return", "累计收益"), ("sharpe", "Sharpe"),
        ("max_drawdown", "最大回撤"), ("mean_ic", "周均IC"),
        ("top_weekly", "Top组周均"), ("universe_weekly", "股票池周均"),
        ("ret_2022", "2022"), ("ret_2023", "2023"), ("ret_2024", "2024"),
        ("ret_2025", "2025"), ("ret_2026", "2026"), ("n_trades", "成交笔数")])

    text = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A股前沿研究追踪与10篇优先复现</title><style>
:root{{--bg:#f3f1eb;--paper:#fffdf8;--ink:#1b2733;--muted:#667085;--line:#d8d1c4;--teal:#0f766e;--red:#b42318;--amber:#92400e}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}main{{max-width:1440px;margin:auto;padding:40px 24px 70px}}h1{{font-size:34px;margin:8px 0}}h2{{margin-top:40px;border-left:5px solid var(--teal);padding-left:12px}}.muted{{color:var(--muted);font-size:13px}}.warning{{background:#fff7ed;border-left:5px solid var(--amber);padding:15px 20px;margin:22px 0}}.bad{{background:#fef3f2;border-left:5px solid var(--red);padding:15px 20px;margin:22px 0}}.stats{{display:flex;gap:12px;flex-wrap:wrap}}.stat{{background:var(--paper);border:1px solid var(--line);padding:13px 20px;border-radius:8px;min-width:140px}}.stat span{{display:block;color:var(--muted);font-size:12px}}.stat strong{{font-size:25px}}.table-wrap{{overflow:auto;max-height:680px;background:var(--paper);border:1px solid var(--line);margin:12px 0}}table{{border-collapse:collapse;width:100%;min-width:1100px;font-size:12.5px}}th{{position:sticky;top:0;background:var(--ink);color:white;text-align:left;padding:9px;z-index:1}}td{{padding:8px 9px;border-bottom:1px solid var(--line);vertical-align:top;max-width:390px}}.pos{{color:var(--red)}}.neg{{color:var(--teal)}}a{{color:var(--teal)}}footer{{margin-top:40px;border-top:1px solid var(--line);padding-top:16px;color:var(--muted);font-size:13px}}
</style></head><body><main><header><div class="muted">FRONTIER RESEARCH / A-SHARE REPLICATION QUEUE / WALK-FORWARD SCREEN</div>
<h1>A股前沿方法追踪<br>10篇优先研究与统一测试</h1><p>检索覆盖中国A股异象、因子动量、MAX、波动管理、机器学习、图网络、时序路由、漂移适应与公式因子搜索。优先原始论文、DOI、官方代码和可取得的PIT数据。</p></header>
<div class="bad"><b>结论边界：</b>本轮结果是“受论文启发的机制筛查”，不是10篇论文的逐字复现，也不是独立样本外承诺。随机沪深股票样本不是PIT全市场；测试期已被此前多轮实验查看。高收益可能来自微盘、流动性、退市/ST、涨跌停、复权和成交假设，必须继续审计。</div>
<div class="stats">{cards}</div>
<h2>1. 实际机制测试结果</h2><p>统一周频信号、下一交易日开盘执行、最多20只等权、佣金/印花税/过户费/滑点。IC为周度Spearman；Top组为模型最高20只的实际开放到开放收益。所有方法使用同一股票池和标签。</p>
{result_table}
<div class="warning"><b>不要只按Sharpe排名优选论文。</b>Amihud、MAX、低波动等结果还需检查规模、价格、行业、ST、北交所/退市、实际冲击和年度稳定性。动量因子在本样本中方向为负，只能说明该周频多头实现不适用，不能推翻原论文的月频多空结论。</div>
<h2>2. 数据质量与成本压力测试</h2><p>下表来自相同随机沪深股票池，但剔除 <code>000996、300297、688555</code> 三只大额隔夜缺口待审计股票，并对指定方法加倍佣金、最低佣金、印花税、过户费和滑点。若对照结果变化很大，说明原结果不能稳健归因于论文因子。</p>
{table(stress, [('method','方法'),('total_return','累计收益'),('sharpe','Sharpe'),('max_drawdown','最大回撤'),('ret_2025','2025'),('ret_2026','2026'),('total_fees','费用')]) if not stress.empty else '<p>压力测试尚未生成。</p>'}
<h2>3. 十篇优先研究与复现路线</h2><p>前六项已有本轮简化机制测试；TRA、DDG-DA、MASTER和AlphaGen需要专门的训练环境与更严格的数据切分，当前状态是“已核实并建档”，不是“已运行”。论文标题均可在 <code>catalog/priority_papers_2026.csv</code> 中通过URL/DOI追溯。</p>
{paper_table}
<h2>4. 已排除或暂缓的热门方向</h2><ul><li><b>HIST / 概念图：</b>需要历史概念与主营业务关系；当前行业面板从2018Q1开始，不能用当前题材快照回填。</li><li><b>LSR-IGRU / 动态股票关系图：</b>关系定义和股票池规模要求较高，先完成TRA/DDG-DA等统一时序基线。</li><li><b>深度强化学习组合：</b>原文使用5分钟数据，当前日线无法复现环境；小样本RL容易过拟合。</li><li><b>LLM情感与RD-Agent：</b>缺完整合法历史文本与发布时间；多轮测试集反馈会产生严重过拟合，不允许用其反复调参。</li></ul>
<h2>5. 下一轮必须完成的验证</h2><ol><li>扩展为全沪深A股的PIT股票池，包含退市、ST、历史涨跌停和停牌；剔除伪复权与异常价格。</li><li>对Amihud/MAX/低波动做规模、行业、价格和流动性中性化，检查高收益是否只是微盘与困境股暴露。</li><li>在同一基准组合上实现波动管理overlay，明确杠杆、仓位上限和换手成本。</li><li>用真实异象因子月频多空收益替换因子动量的周频IC代理。</li><li>建立Qlib独立环境，按TRA → DDG-DA → MASTER顺序复现；冻结训练/验证/测试，不用测试集反复反馈。</li><li>若运行AlphaGen，只允许在训练窗口搜索，并在下一年度冻结验证。</li></ol>
<footer>数据来源与论文链接见上方队列表及 <code>catalog/priority_papers_2026.csv</code>；实际结果来自 <code>{html.escape(str(summary_path))}</code>。历史回测不构成投资建议。</footer>
</main></body></html>"""
    target = OUT / "paper_research_report.html"
    target.write_text(text, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
