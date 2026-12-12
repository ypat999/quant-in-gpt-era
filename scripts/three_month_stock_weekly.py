"""9/10及后续周五信号的A股周频轮动复核。

依赖 three_month_stock_scan.py 的常量、腾讯缓存和执行近似。本地未复权数据只用于
截至信号日的排名；腾讯 qfq/raw 用于开盘可成交性与持有期收益计量。
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import three_month_stock_scan as base

WEEKLY_FACTORS = ("mom20", "rev5", "max21", "downside_vol60", "amihud20")
WEEKLY_NS = (1, 3, 5, 20)
LOCAL_HIST_START = "2026-03-01"


def signal_schedule(calendar: list[str]) -> list[dict[str, str]]:
    dates = [d for d in calendar if base.SIGNAL_DATE <= d <= base.END_DATE]
    idx = {d: i for i, d in enumerate(dates)}
    signals = [base.SIGNAL_DATE]
    # 每个ISO周取该周最后一个实际交易日（周五休市则提前），且必须有下一交易日。
    weeks: dict[tuple[int, int], list[str]] = {}
    for d in dates:
        ts = pd.Timestamp(d)
        if d < base.SIGNAL_DATE or d >= base.END_DATE:
            continue
        weeks.setdefault(ts.isocalendar()[:2], []).append(d)
    for days in weeks.values():
        d = days[-1]
        if d > signals[-1] and d in idx and idx[d] + 1 < len(dates):
            signals.append(d)
    rows = []
    for d in signals:
        i = idx[d]
        if i + 1 < len(dates):
            rows.append({"signal_date": d, "entry_date": dates[i + 1]})
    return rows


def build_weekly_local(
    scan: pd.DataFrame, schedule: list[dict[str, str]], workers: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str, str], list[str]]]:
    del workers  # 本地CSV为CPU/IO解析，保持顺序即可，避免额外内存峰值。
    signal_dates = [x["signal_date"] for x in schedule]
    calendar = set(base.trading_calendar(base.load_cache()))
    scan_idx = scan.set_index("code", drop=False)
    records: list[dict[str, Any]] = []
    files = sorted(base.DATA.glob("daily_*.csv"))
    selected = [p for p in files if (c := base.code_of(p)) and c.startswith(("00", "30", "60", "68"))]
    for num, path in enumerate(selected, 1):
        code = base.code_of(path)
        try:
            df = pd.read_csv(
                path,
                usecols=lambda c: c in {"date", "open", "high", "low", "close", "volume", "amount"},
                encoding="utf-8-sig",
            )
            df["date"] = df["date"].astype(str).str.slice(0, 10)
            df = df.drop_duplicates("date", keep="last").sort_values("date")
            df["dt"] = pd.to_datetime(df["date"], errors="coerce")
            df = df[df["dt"].dt.weekday < 5]
            # 9/10后的本地周末重复行/非交易日不参与因子。
            df = df[(df["date"] < base.SIGNAL_DATE) | (df["date"].isin(calendar))]
            df = df[(df["date"] >= LOCAL_HIST_START) & (df["date"] <= base.END_DATE)]
            for col in ("open", "high", "low", "close", "volume", "amount"):
                if col not in df:
                    df[col] = np.nan
                df[col] = pd.to_numeric(df[col], errors="coerce")
            if df.empty or code not in scan_idx.index:
                continue
            srow = scan_idx.loc[code]
            if isinstance(srow, pd.DataFrame):
                srow = srow.iloc[0]
            dates = df["date"].to_numpy()
            base_bars = int(srow.get("bars_on_0910", 0)) if np.isfinite(srow.get("bars_on_0910", np.nan)) else 0
            for signal_date in signal_dates:
                pos = int(np.searchsorted(dates, signal_date))
                if pos >= len(dates) or dates[pos] != signal_date:
                    continue
                hist = df.iloc[max(0, pos - 129): pos + 1]
                row = hist.iloc[-1]
                close = float(row["close"])
                amount20 = float(hist.tail(20)["amount"].mean())
                traded = bool(
                    np.isfinite(row["volume"]) and row["volume"] > 0
                    and (not np.isfinite(row["amount"]) or row["amount"] > 0)
                )
                post_count = int(((dates > base.SIGNAL_DATE) & (dates <= signal_date)).sum())
                bars = base_bars + (post_count if signal_date > base.SIGNAL_DATE else 0)
                eligible = bool(
                    traded and close >= 1 and np.isfinite(amount20)
                    and amount20 >= 20_000_000 and bars >= 120
                )
                rec: dict[str, Any] = {
                    "signal_date": signal_date, "code": code,
                    "name_current_not_pit": srow.get("name_current_not_pit", ""),
                    "close_signal_raw": close, "amount20": amount20,
                    "bars_through_signal": bars, "traded_signal": traded,
                    "eligible": eligible,
                }
                if eligible:
                    rec.update(base.factor_values(hist))
                    h = hist.tail(61)
                    prev = h["close"].shift(1)
                    gaps = (h["open"] / prev - 1).abs()
                    rec["raw_max_abs_gap60"] = float(gaps.max()) if len(gaps) else np.nan
                    rec["raw_gap60_flag"] = bool((gaps > 0.35).any())
                records.append(rec)
        except Exception as exc:
            records.append({
                "signal_date": "READ_ERROR", "code": code, "eligible": False,
                "error": f"{type(exc).__name__}: {exc}"[:300],
            })
        if num % 1000 == 0:
            print(f"weekly local parse {num}/{len(selected)}", flush=True)
    values = pd.DataFrame(records)
    base.write_csv("stock_weekly_factor_values.csv", values)
    eligible = values[values["eligible"]].copy()
    candidates: list[pd.DataFrame] = []
    selections: dict[tuple[str, str, str], list[str]] = {}
    for signal_date in signal_dates:
        one_date = eligible[eligible["signal_date"] == signal_date]
        for factor in WEEKLY_FACTORS:
            for direction, ascending in (("high", False), ("low", True)):
                valid = one_date[np.isfinite(one_date[factor])].sort_values(
                    [factor, "code"], ascending=[ascending, True]
                )
                ranked = valid.head(20).copy()
                selections[(signal_date, factor, direction)] = ranked["code"].tolist()
                ranked["rank"] = np.arange(1, len(ranked) + 1)
                ranked["factor"] = factor
                ranked["direction"] = direction
                ranked["factor_value"] = ranked[factor]
                candidates.append(ranked[[
                    "signal_date", "factor", "direction", "rank", "code",
                    "name_current_not_pit", "factor_value", "close_signal_raw",
                    "amount20", "bars_through_signal", "raw_max_abs_gap60", "raw_gap60_flag",
                ]])
    cand = pd.concat(candidates, ignore_index=True) if candidates else pd.DataFrame()
    entry_map = {x["signal_date"]: x["entry_date"] for x in schedule}
    if not cand.empty:
        cand["entry_date"] = cand["signal_date"].map(entry_map)
    base.write_csv("stock_weekly_candidates.csv", cand)
    return values, cand, selections


def row(df: pd.DataFrame, date: str) -> pd.Series | None:
    return base.row_on(df, date)


def execution_for(
    code: str, name: str, signal_date: str, date: str,
    qfq: pd.DataFrame, raw: pd.DataFrame,
) -> dict[str, Any]:
    return base.execution_status_at(code, name, qfq, raw, signal_date, date)


def sell_check(
    code: str, name: str, signal_date: str, date: str,
    qfq: pd.DataFrame, raw: pd.DataFrame,
) -> tuple[bool, str, float, dict[str, Any]]:
    ex = execution_for(code, name, signal_date, date, qfq, raw)
    if not np.isfinite(ex["entry_open_qfq"]):
        return False, "no_bar_cannot_sell", np.nan, ex
    if ex["entry_volume_lots"] <= 0:
        return False, "zero_volume_cannot_sell", ex["entry_open_qfq"], ex
    if ex["open_at_limit_down"]:
        return False, "open_limit_down_cannot_sell", ex["entry_open_qfq"], ex
    return True, "sellable_open", ex["entry_open_qfq"], ex


def simulate_slot(
    rank_in_top: int,
    budget: float,
    factor: str,
    direction: str,
    n: int,
    schedule: list[dict[str, str]],
    selections: dict[tuple[str, str, str], list[str]],
    cache: dict[str, Any],
    names: dict[str, str],
    use_costs: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    cash = budget
    shares = 0.0
    holding_code = ""
    holding_entry_date = ""
    holding_signal_date = ""
    holding_entry_price = np.nan
    holding_buy_notional = 0.0
    qfq: dict[str, pd.DataFrame] = {}
    raw: dict[str, pd.DataFrame] = {}
    trades: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    blocked_buys = 0
    failed_sells = 0
    sells = 0
    final_open_position = False
    stale_final = False

    def frames(code: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        if code not in qfq:
            qfq[code] = base.cache_frame(cache, code, "qfq")
            raw[code] = base.cache_frame(cache, code, "raw")
        return qfq[code], raw[code]

    def rates() -> tuple[float, float, float, float]:
        if use_costs:
            return (
                base.COMMISSION_RATE, base.MIN_COMMISSION,
                base.TRANSFER_RATE, base.SLIPPAGE_RATE,
            )
        return 0.0, 0.0, 0.0, 0.0

    for period, item in enumerate(schedule):
        signal_date = item["signal_date"]
        date = item["entry_date"]
        # 先尝试在本周执行日开盘卖出上周遗留仓位；跌停/停牌则继续持有。
        if holding_code:
            q, r = frames(holding_code)
            ok, reason, open_q, ex = sell_check(
                holding_code, names.get(holding_code, ""), holding_signal_date, date, q, r
            )
            if ok:
                comm_rate, min_comm, transfer_rate, slip = rates()
                fill = open_q * (1 - slip)
                notional = shares * fill
                commission = max(min_comm, notional * comm_rate)
                stamp = notional * base.STAMP_DUTY_RATE if use_costs else 0.0
                transfer = notional * transfer_rate
                fees = commission + stamp + transfer
                cash += notional - fees
                gross_ret = open_q / holding_entry_price - 1
                trades.append({
                    "factor": factor, "direction": direction, "top_n": n,
                    "slot": rank_in_top, "side": "SELL", "code": holding_code,
                    "signal_date": holding_signal_date, "entry_date": holding_entry_date,
                    "exit_date": date, "qfq_open": open_q, "fill_qfq": fill,
                    "shares_qfq_approx": shares, "notional": notional, "fees": fees,
                    "cash_after": cash, "gross_price_ret": gross_ret,
                    "sell_reason": reason, "costs_enabled": use_costs,
                })
                sells += 1
                shares = 0.0
                holding_code = ""
            else:
                failed_sells += 1
                events.append({
                    "factor": factor, "direction": direction, "top_n": n,
                    "slot": rank_in_top, "event": "SELL_BLOCKED", "date": date,
                    "signal_date": signal_date, "code": holding_code, "reason": reason,
                })

        if not holding_code:
            ranked = selections.get((signal_date, factor, direction), [])
            code = ranked[rank_in_top] if rank_in_top < len(ranked) else ""
            if code:
                q, r = frames(code)
                ex = execution_for(code, names.get(code, ""), signal_date, date, q, r)
                if ex["buyable"]:
                    comm_rate, min_comm, transfer_rate, slip = rates()
                    fill = ex["entry_open_qfq"] * (1 + slip)
                    notional = cash / (1 + comm_rate + transfer_rate)
                    commission = max(min_comm, notional * comm_rate)
                    if notional + commission + notional * transfer_rate > cash + 1e-8:
                        notional = max(0.0, (cash - min_comm) / (1 + transfer_rate))
                        commission = min_comm
                    transfer = notional * transfer_rate
                    total = notional + commission + transfer
                    if total <= cash + 1e-6 and notional > 0:
                        cash -= total
                        shares = notional / fill
                        holding_code = code
                        holding_entry_date = date
                        holding_signal_date = signal_date
                        holding_entry_price = ex["entry_open_qfq"]
                        holding_buy_notional = notional
                        trades.append({
                            "factor": factor, "direction": direction, "top_n": n,
                            "slot": rank_in_top, "side": "BUY", "code": code,
                            "signal_date": signal_date, "entry_date": date,
                            "exit_date": "", "qfq_open": ex["entry_open_qfq"],
                            "fill_qfq": fill, "shares_qfq_approx": shares,
                            "notional": notional, "fees": commission + transfer,
                            "cash_after": cash, "gross_price_ret": np.nan,
                            "sell_reason": "", "costs_enabled": use_costs,
                        })
                else:
                    blocked_buys += 1
                    events.append({
                        "factor": factor, "direction": direction, "top_n": n,
                        "slot": rank_in_top, "event": "BUY_BLOCKED", "date": date,
                        "signal_date": signal_date, "code": code,
                        "reason": ex["execution_status"],
                    })

    # 期末12/10收盘。无bar则按最后可得收盘估值且不收卖出费用。
    if holding_code:
        q, r = frames(holding_code)
        end_row = row(q, base.END_DATE)
        can_close = False
        final_price = np.nan
        final_date = base.END_DATE
        reason = "no_final_bar_mark_last"
        if end_row is not None and end_row["volume_lots"] > 0:
            raw_end = row(r, base.END_DATE)
            one_word_down = False
            if raw_end is not None:
                prev = r[r["date"] < base.END_DATE]
                prev_close = float(prev.iloc[-1]["close"]) if len(prev) else np.nan
                down_limit = base.limit_price(prev_close, -base.st_limit_pct(holding_code, names.get(holding_code, ""))) if np.isfinite(prev_close) else np.nan
                one_word_down = bool(
                    np.isfinite(down_limit) and raw_end["open"] <= down_limit + .001
                    and abs(raw_end["high"] - raw_end["open"]) < .001
                    and abs(raw_end["low"] - raw_end["open"]) < .001
                    and abs(raw_end["close"] - raw_end["open"]) < .001
                )
            if not one_word_down:
                can_close = True
                final_price = float(end_row["close"])
                reason = "final_close_sold"
            else:
                reason = "final_one_word_limit_down_mark_close_unsold"
        if can_close:
            comm_rate, min_comm, transfer_rate, slip = rates()
            fill = final_price * (1 - slip)
            notional = shares * fill
            commission = max(min_comm, notional * comm_rate)
            stamp = notional * base.STAMP_DUTY_RATE if use_costs else 0.0
            transfer = notional * transfer_rate
            fees = commission + stamp + transfer
            cash += notional - fees
            sells += 1
            trades.append({
                "factor": factor, "direction": direction, "top_n": n,
                "slot": rank_in_top, "side": "SELL", "code": holding_code,
                "signal_date": holding_signal_date, "entry_date": holding_entry_date,
                "exit_date": base.END_DATE, "qfq_open": np.nan, "qfq_close": final_price,
                "fill_qfq": fill, "shares_qfq_approx": shares, "notional": notional,
                "fees": fees, "cash_after": cash,
                "gross_price_ret": final_price / holding_entry_price - 1,
                "sell_reason": reason, "costs_enabled": use_costs,
            })
            shares = 0.0
            holding_code = ""
        else:
            last = base.last_row_on_or_before(q, base.END_DATE)
            if last is not None:
                final_price = float(last["close"])
                final_date = str(last["date"])
                stale_final = final_date < base.END_DATE
            else:
                final_price = holding_entry_price
                final_date = holding_entry_date
                stale_final = True
            cash += shares * final_price
            final_open_position = True
            events.append({
                "factor": factor, "direction": direction, "top_n": n,
                "slot": rank_in_top, "event": "FINAL_UNSOLD", "date": final_date,
                "signal_date": holding_signal_date, "code": holding_code, "reason": reason,
            })
            shares = 0.0

    value = cash
    result = {
        "factor": factor, "direction": direction, "top_n": n, "slot": rank_in_top,
        "costs_enabled": use_costs, "initial_budget": budget, "ending_value": value,
        "net_ret": value / budget - 1, "sell_count": sells,
        "blocked_buy_count": blocked_buys, "failed_sell_count": failed_sells,
        "final_open_position": final_open_position, "stale_final_mark": stale_final,
    }
    return result, trades, events


def run(cache: dict[str, Any], selections: dict[tuple[str, str, str], list[str]],
        schedule: list[dict[str, str]], names: dict[str, str]) -> None:
    summary_rows = []
    all_trades = []
    all_events = []
    for factor in WEEKLY_FACTORS:
        for direction in ("high", "low"):
            for n in WEEKLY_NS:
                for use_costs in (False, True):
                    budget = base.CAPITAL / n
                    values = []
                    for slot in range(n):
                        res, trades, events = simulate_slot(
                            slot, budget, factor, direction, n, schedule, selections,
                            cache, names, use_costs,
                        )
                        values.append(res)
                        if use_costs:
                            all_trades.extend(trades)
                            all_events.extend(events)
                    ending = float(sum(x["ending_value"] for x in values))
                    summary_rows.append({
                        "factor": factor, "direction": direction, "top_n": n,
                        "costs_enabled": use_costs, "initial_capital": base.CAPITAL,
                        "ending_value": ending, "return": ending / base.CAPITAL - 1,
                        "doubled": ending / base.CAPITAL - 1 >= 1,
                        "sell_count": int(sum(x["sell_count"] for x in values)),
                        "blocked_buy_count": int(sum(x["blocked_buy_count"] for x in values)),
                        "failed_sell_count": int(sum(x["failed_sell_count"] for x in values)),
                        "final_open_slots": int(sum(x["final_open_position"] for x in values)),
                        "stale_final_slots": int(sum(x["stale_final_mark"] for x in values)),
                        "weighting": "equal initial independent sleeves; no weekly equal-capital rebalance",
                        "price_basis": "Tencent qfq fractional shares for costs; raw/qfq approximate limit checks",
                    })
        print(f"weekly simulated {factor} {direction}", flush=True)
    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values("return", ascending=False).reset_index(drop=True)
    summary["rank"] = np.arange(1, len(summary) + 1)
    base.write_csv("stock_weekly_rotation_summary.csv", summary)
    base.write_csv("stock_weekly_trades.csv", pd.DataFrame(all_trades))
    base.write_csv("stock_weekly_execution_events.csv", pd.DataFrame(all_events))
    best_gross = summary[~summary["costs_enabled"]].head(1)
    best_net = summary[summary["costs_enabled"]].head(1)
    key = {
        "schedule": schedule,
        "signal_count": len(schedule),
        "strategies": len(summary),
        "best_gross": best_gross.iloc[0].to_dict() if len(best_gross) else {},
        "best_net": best_net.iloc[0].to_dict() if len(best_net) else {},
        "any_doubled": bool(summary["doubled"].any()),
        "limitations": [
            "本地未复权信号可能受除权除息影响；>35% raw形成期缺口仅标记，未逐只公告核验",
            "周频净收益使用qfq分数份额和比例费用，非100股整手；最低5元佣金按每笔收取",
            "初始等额独立槽位，不是每周把全部组合重新等权平衡",
            "停牌/无开盘bar/开盘跌停不能卖出时保留至下一信号日再试；期末无bar按最后价估值",
            "涨跌停与历史ST为近似，缺少PIT ST、逐笔成交和排队信息",
            "同一区间对多个因子/方向/N选最优，存在明显样本内选择偏差",
        ],
    }
    base.write_json("stock_weekly_key_results.json", key)
    print("WEEKLY_KEY " + base.json.dumps(base.to_jsonable(key), ensure_ascii=False)[:5000], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-panel", action="store_true")
    args = parser.parse_args()
    scan = base.read_csv_code("stock_local_scan.csv")
    cache = base.load_cache()
    calendar = base.trading_calendar(cache)
    schedule = signal_schedule(calendar)
    panel_path = base.OUT / "stock_weekly_factor_values.csv"
    if args.reuse_panel and panel_path.exists():
        values = pd.read_csv(panel_path, dtype={"code": str})
        cand = base.read_csv_code("stock_weekly_candidates.csv")
        selections = {}
        for key, group in cand.groupby(["signal_date", "factor", "direction"]):
            selections[key] = group.sort_values("rank")["code"].tolist()
    else:
        values, cand, selections = build_weekly_local(scan, schedule, args.workers)
    codes = set(cand["code"]) if not cand.empty else set()
    # 保留此前事后/事前核验池的请求状态与缓存。
    verified_path = base.OUT / "stock_top_verified.csv"
    previous = set(base.read_csv_code("stock_top_verified.csv")["code"]) if verified_path.exists() else set()
    if codes:
        base.fetch_market_data(codes | previous, args.workers)
    cache = base.load_cache()
    names = dict(zip(scan["code"], scan["name_current_not_pit"]))
    run(cache, selections, schedule, names)


if __name__ == "__main__":
    main()
