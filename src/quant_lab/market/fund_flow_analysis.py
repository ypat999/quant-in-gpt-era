"""资金面分析模块

提供个股/行业ETF决策所需的资金面信号：
1. 行业资金流向 TOP（指导买哪个行业ETF）
2. 概念资金流向 TOP（发现热点主线）
3. 个股主力资金流向排名（全市场 TOP + 持仓股近5日趋势）
4. 两融余额趋势（杠杆情绪，温度计替代北向资金）

数据源：akshare（东财资金流向接口）
注意：资金面数据仅交易日盘后更新，盘中为实时估算。
"""

import time
from datetime import datetime, timedelta

try:
    import requests
except ImportError:
    requests = None

from .stage_timer import stage

from .market_symbols import strip_prefix, normalize

try:
    import akshare as ak
    AKSHARE_AVAILABLE = True
except ImportError:
    AKSHARE_AVAILABLE = False


def _safe_num(v, default=0.0):
    """安全转 float，None/nan/异常返回 default"""
    if v is None:
        return default
    try:
        f = float(v)
        import math
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


def get_sector_fund_flow(top_n=8, flow_type="行业资金流"):
    """获取行业/概念资金流向 TOP

    Args:
        top_n: 返回前/后各 top_n 条
        flow_type: "行业资金流" 或 "概念资金流"

    Returns:
        dict: {inflow_top: [...], outflow_top: [...]}
    """
    if not AKSHARE_AVAILABLE:
        return None
    try:
        df = ak.stock_sector_fund_flow_rank(indicator="今日", sector_type=flow_type)
        if df is None or df.empty:
            return None

        col_net = "今日主力净流入-净额"
        col_pct = "今日主力净流入-净占比"
        col_chg = "今日涨跌幅"
        col_top = "今日主力净流入最大股"

        inflow = df.head(top_n)
        outflow = df.tail(top_n).iloc[::-1]

        def _fmt(row):
            return {
                "name": str(row.get("名称", "")),
                "change_pct": _safe_num(row.get(col_chg)),
                "net_inflow": _safe_num(row.get(col_net)),
                "net_pct": _safe_num(row.get(col_pct)),
                "top_stock": str(row.get(col_top, "")),
            }

        return {
            "inflow_top": [_fmt(r) for _, r in inflow.iterrows()],
            "outflow_top": [_fmt(r) for _, r in outflow.iterrows()],
        }
    except Exception as e:
        print(f"获取{flow_type}资金流向失败: {e}")
        return None


def get_individual_fund_flow_rank(top_n=10, direction="inflow"):
    """获取个股主力资金流向排名

    Args:
        top_n: 返回条数
        direction: "inflow" 流入TOP / "outflow" 流出TOP
    """
    if not AKSHARE_AVAILABLE:
        return None
    import pandas as pd
    for attempt in range(2):
        try:
            df = ak.stock_individual_fund_flow_rank(indicator="今日")
            if df is None or df.empty:
                return None

            col_net = "今日主力净流入-净额"
            col_pct = "今日主力净流入-净占比"
            col_chg = "今日涨跌幅"

            # 东财偶发返回 '-' 字符串，强制转 numeric 再排序
            for c in (col_net, col_pct, col_chg, "最新价"):
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df.dropna(subset=[col_net])

            if direction == "outflow":
                df = df.sort_values(col_net, ascending=True).head(top_n)
            else:
                df = df.sort_values(col_net, ascending=False).head(top_n)

            items = []
            for _, row in df.iterrows():
                items.append({
                    "code": str(row.get("代码", "")),
                    "name": str(row.get("名称", "")),
                    "price": _safe_num(row.get("最新价")),
                    "change_pct": _safe_num(row.get(col_chg)),
                    "net_inflow": _safe_num(row.get(col_net)),
                    "net_pct": _safe_num(row.get(col_pct)),
                })
            return items
        except Exception as e:
            if attempt < 1:
                time.sleep(2)
                continue
            print(f"获取个股资金流排名失败: {e}")
            return None


def get_sina_stock_fund_flow(code, days=5):
    """获取新浪个股资金流向历史（真实交易日 + 净流入额/占比）。

    注意：该接口 netamount 与 r0_net 是新浪自己的资金口径，不能与东财
    “主力净流入”混为一谈或跨源拼接成同一条连续序列。
    盘中是否更新由数据源决定，必须逐条展示 opendate，不得把最新一条称成“今日”。
    """
    if requests is None:
        return {"items": [], "error": "缺少 requests", "source": "sina"}
    symbol = normalize(code, "stock") or str(code or "")
    code6 = strip_prefix(symbol)
    if not code6 or code6 == "000000" or len(code6) != 6 or not code6.isdigit():
        return {"items": [], "error": "无效股票代码", "source": "sina"}

    url = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs"
    last_error = None
    for attempt in range(2):
        try:
            resp = requests.get(
                url,
                params={"page": 1, "num": max(days, 5), "sort": "opendate", "asc": 0,
                        "daima": symbol},
                headers={
                    "Referer": "https://finance.sina.com.cn",
                    "User-Agent": "Mozilla/5.0",
                },
                timeout=10,
            )
            resp.raise_for_status()
            rows = resp.json() or []
            items = []
            for row in rows[:days]:
                items.append({
                    "date": str(row.get("opendate", ""))[:10],
                    "close": _safe_num(row.get("trade")),
                    "change_pct": _safe_num(row.get("changeratio")) * 100,
                    # turnover 在该接口为换手率相关字段，单位以源站展示为准，暂不据此推断量比。
                    "net_amount": _safe_num(row.get("netamount")),
                    "net_ratio_pct": _safe_num(row.get("ratioamount")) * 100,
                    "r0_net": _safe_num(row.get("r0_net")),
                    "r0_ratio_pct": _safe_num(row.get("r0_ratio")) * 100,
                })
            items.sort(key=lambda x: x["date"])
            return {"items": items, "error": None, "source": "sina_moneyflow"}
        except Exception as e:
            last_error = str(e)
            if attempt == 0:
                time.sleep(1)
    return {"items": [], "error": last_error or "数据为空", "source": "sina_moneyflow"}


def format_stock_fund_flow_summary(code, name="", days=5):
    """供对话按需调用的单股资金面摘要；失败也返回可注入模型的明确状态。"""
    result = get_sina_stock_fund_flow(code, days=days)
    label = f"{name}({code})" if name else str(code)
    items = result.get("items") or []
    if not items:
        return f"{label}｜新浪资金流：未验证（{result.get('error') or '无数据'}）；不得据此声称主力持续流入或流出。"

    total = sum(x["net_amount"] for x in items) / 1e8
    positive_days = sum(1 for x in items if x["net_amount"] > 0)
    rows = []
    for x in items:
        rows.append(
            f"{x['date']} 涨跌{x['change_pct']:+.2f}% / "
            f"净流入{x['net_amount'] / 1e8:+.2f}亿（占比{x['net_ratio_pct']:+.2f}%）"
        )
    scope = f"近{len(items)}个有数据交易日"
    return (
        f"{label}｜新浪资金口径（非东财主力口径，{scope}，截至{items[-1]['date']}）：\n"
        + "\n".join(f"  - {r}" for r in rows)
        + f"\n  区间合计{total:+.2f}亿，{positive_days}/{len(items)}日为净流入。"
        "连续性只按上述真实日期判断；净流入不等于股价必涨，也不能单独证明趋势反转。"
    )


def get_position_stock_fund_flow(positions, days=5):
    """获取持仓股最近N天的主力资金流向趋势

    Args:
        positions: load_positions() 返回的字典
        days: 回看天数
    """
    stocks = positions.get("stocks", []) if positions else []
    if not stocks:
        return None

    results = []
    for stock in stocks:
        code = stock.get("code", "")
        name = stock.get("name", "")
        if not code:
            continue
        # 跳过现金条目和非标准股票代码（如 000000 现金、02050 录入错误）
        # 持仓 code 为规范代码（sh/sz 前缀），先剥前缀再作 6 位校验
        code6 = strip_prefix(code) or code
        if code6 == "000000" or "现金" in name or len(code6) != 6 or not code6.isdigit():
            continue
        # 按项目数据源约束，个股资金流使用新浪；netamount 不称作东财“主力净流入”。
        sina = get_sina_stock_fund_flow(code, days=days)
        items = sina.get("items") or []
        if items:
            daily_nets = [x["net_amount"] for x in items]
            tail3 = daily_nets[-3:]
            trend = "unknown"
            if len(tail3) == 3:
                if all(tail3[i] > tail3[i - 1] for i in range(1, 3)):
                    trend = "rising"
                elif all(tail3[i] < tail3[i - 1] for i in range(1, 3)):
                    trend = "declining"
            results.append({
                "code": code,
                "name": name,
                "dates": [x["date"] for x in items],
                "daily_nets": daily_nets,
                "total_net": sum(daily_nets),
                "trend": trend,
                "latest_net": daily_nets[-1],
                "latest_date": items[-1]["date"],
                "source": "sina_netamount",
            })
        else:
            print(f"  获取{name}({code})新浪资金流失败: {sina.get('error')}")
            results.append({
                "code": code,
                "name": name,
                "dates": [],
                "daily_nets": [],
                "total_net": None,
                "trend": "unavailable",
                "latest_net": None,
                "latest_date": None,
                "source": "unavailable",
                "error": sina.get("error") or "无数据",
            })
        time.sleep(0.3)  # 限流

    return results


def get_margin_balance(days=5):
    """获取两融余额最近N天趋势（融资余额反映杠杆看多情绪）

    Returns:
        dict: 含 dates/rq_balance/latest_total/trend
    """
    if not AKSHARE_AVAILABLE:
        return None
    try:
        df = ak.stock_margin_account_info()
        if df is None or df.empty:
            return None

        recent = df.tail(days)
        rq_col = "融资余额"

        rq_vals = [_safe_num(v) for v in recent[rq_col].tolist()] if rq_col in recent.columns else []
        total_balance = rq_vals[-1] if rq_vals else 0

        # 趋势：连升/连降
        trend = "stable"
        if len(rq_vals) >= 3:
            if all(rq_vals[i] > rq_vals[i - 1] for i in range(1, len(rq_vals))):
                trend = "rising"
            elif all(rq_vals[i] < rq_vals[i - 1] for i in range(1, len(rq_vals))):
                trend = "declining"

        return {
            "dates": [str(d)[:10] for d in recent["日期"].tolist()] if "日期" in recent.columns else [],
            "rq_balance": rq_vals,
            "latest_total": total_balance,
            "trend": trend,
        }
    except Exception as e:
        print(f"获取两融余额失败: {e}")
        return None


def run_fund_flow_analysis(positions=None):
    """运行资金面分析，返回格式化报告

    Args:
        positions: load_positions() 返回的字典，用于持仓股资金流分析

    Returns:
        str: 格式化的资金面报告
    """
    print("开始资金面分析...")

    with stage("资金面-行业资金流"):
        sector_flow = get_sector_fund_flow(top_n=8, flow_type="行业资金流")
    with stage("资金面-概念资金流"):
        concept_flow = get_sector_fund_flow(top_n=8, flow_type="概念资金流")
    with stage("资金面-个股流入榜"):
        inflow_rank = get_individual_fund_flow_rank(top_n=10, direction="inflow")
    with stage("资金面-个股流出榜"):
        outflow_rank = get_individual_fund_flow_rank(top_n=10, direction="outflow")
    with stage("资金面-持仓股资金流"):
        position_flow = get_position_stock_fund_flow(positions) if positions else None
    with stage("资金面-两融余额"):
        margin = get_margin_balance(days=5)

    lines = []
    lines.append("=" * 60)
    lines.append("资金面分析报告")
    lines.append(f"报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("时效说明: 生成时间不等于交易日期。持仓资金流和两融按各自日期；"
                 "行业/概念/个股榜接口仅标注“今日”且未返回独立交易日期，"
                 "盘前、休市或接口异常时必须视为最近可用数据，不得称为当前实时资金。")
    lines.append("=" * 60)

    # 行业资金流（指导行业ETF选择）
    if sector_flow:
        lines.append(f"\n【行业资金流向 TOP8】")
        lines.append(f"  ▲ 流入（可关注相关行业ETF）:")
        for i, s in enumerate(sector_flow["inflow_top"], 1):
            net_yi = s["net_inflow"] / 1e8
            lines.append(
                f"    {i}. {s['name']} | 涨{s['change_pct']:+.2f}% | "
                f"主力净流入{net_yi:+.2f}亿 ({s['net_pct']:+.2f}%) | 龙头:{s['top_stock']}"
            )
        lines.append(f"  ▼ 流出（回避相关行业ETF）:")
        for i, s in enumerate(sector_flow["outflow_top"], 1):
            net_yi = s["net_inflow"] / 1e8
            lines.append(
                f"    {i}. {s['name']} | 涨{s['change_pct']:+.2f}% | "
                f"主力净流出{net_yi:-.2f}亿 ({s['net_pct']:+.2f}%) | 龙头:{s['top_stock']}"
            )
    else:
        lines.append(f"\n【行业资金流向】数据获取失败")

    # 概念资金流（发现热点主线）
    if concept_flow:
        lines.append(f"\n【概念资金流向 TOP8（热点主线）】")
        lines.append(f"  ▲ 流入:")
        for i, s in enumerate(concept_flow["inflow_top"], 1):
            net_yi = s["net_inflow"] / 1e8
            lines.append(
                f"    {i}. {s['name']} | 涨{s['change_pct']:+.2f}% | "
                f"主力净流入{net_yi:+.2f}亿 ({s['net_pct']:+.2f}%) | 龙头:{s['top_stock']}"
            )
    else:
        lines.append(f"\n【概念资金流向】数据获取失败")

    # 个股资金流排名
    if inflow_rank:
        lines.append(f"\n【个股主力资金流入 TOP10】")
        for i, s in enumerate(inflow_rank, 1):
            net_yi = s["net_inflow"] / 1e8
            lines.append(
                f"    {i}. {s['name']}({s['code']}) | 价{s['price']} | "
                f"涨{s['change_pct']:+.2f}% | 净流入{net_yi:+.2f}亿 ({s['net_pct']:+.2f}%)"
            )

    if outflow_rank:
        lines.append(f"\n【个股主力资金流出 TOP10（回避）】")
        for i, s in enumerate(outflow_rank, 1):
            net_yi = s["net_inflow"] / 1e8
            lines.append(
                f"    {i}. {s['name']}({s['code']}) | 价{s['price']} | "
                f"涨{s['change_pct']:+.2f}% | 净流出{net_yi:-.2f}亿 ({s['net_pct']:+.2f}%)"
            )

    # 持仓股资金流
    if position_flow:
        lines.append(f"\n【持仓股资金动向（按真实日期，禁止把最新一条默认称为今日）】")
        trend_label = {
            "rising": "近3日净流入额递增（不等于连续净流入）",
            "declining": "近3日净流入额递减（不等于连续净流出）",
            "unknown": "趋势不明",
            "unavailable": "未验证",
        }
        source_label = {
            "eastmoney_main": "东财主力口径",
            "sina_netamount": "新浪netamount口径（非东财主力）",
            "unavailable": "获取失败",
        }
        for s in position_flow:
            source = source_label.get(s.get("source"), s.get("source", "未知口径"))
            if s.get("trend") == "unavailable" or s.get("latest_net") is None:
                lines.append(
                    f"    {s['name']}({s['code']}) | 资金流未验证"
                    f"（{s.get('error') or '无数据'}）；不得据此判断主力吸筹或出逃"
                )
                continue
            total_yi = s["total_net"] / 1e8
            latest_yi = s["latest_net"] / 1e8
            latest_date = s.get("latest_date") or "日期未知"
            dates = s.get("dates") or []
            date_scope = f"{dates[0]}~{dates[-1]}" if dates else f"截至{latest_date}"
            daily_text = "，".join(
                f"{d}:{v / 1e8:+.2f}亿" for d, v in zip(dates, s.get("daily_nets", []))
            )
            lines.append(
                f"    {s['name']}({s['code']}) | {source} | {date_scope}合计{total_yi:+.2f}亿 | "
                f"最新交易日{latest_date} {latest_yi:+.2f}亿 | {trend_label.get(s['trend'], s['trend'])}"
            )
            if daily_text:
                lines.append(f"      逐日: {daily_text}")
    else:
        lines.append(f"\n【持仓股资金动向】无股票持仓或未提供持仓；不代表资金面中性")

    # 两融余额（杠杆情绪，替代失效的北向资金）
    if margin:
        trend_label = {
            "rising": "连升（杠杆情绪升温，看多）",
            "declining": "连降（去杠杆，谨慎）",
            "stable": "平稳",
        }
        lines.append(f"\n【两融余额（近5日，杠杆情绪）】")
        lines.append(
            f"    最新融资余额: {margin['latest_total']:.2f}亿元 | "
            f"趋势: {trend_label.get(margin['trend'], margin['trend'])}"
        )
        for i, d in enumerate(margin["dates"]):
            rq = margin["rq_balance"][i]
            lines.append(f"      {d}: {rq:.2f}亿")
    else:
        lines.append(f"\n【两融余额】数据获取失败")

    lines.append("\n" + "=" * 60)
    print("资金面分析完成")
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        from position_manager import load_positions
        positions = load_positions()
    except ImportError:
        positions = None
    report = run_fund_flow_analysis(positions)
    print(report)
