"""Execution-aligned comparison of publishable factor mechanisms.

The runner supports the fixed ETF theme universe and a reproducible random
sample of local stock files.  It is a screening experiment, not a complete PIT
CRSP/CSRC universe replication.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_lab.backtest import compute_metrics  # noqa: E402
from quant_lab.etf_model import (  # noqa: E402
    adjust_fund_events, execution_aligned_labels, risk_exposure, weekly_signal_dates,
)
from quant_lab.research_methods import (  # noqa: E402
    build_research_features, cs_rank, trailing_factor_weights, combine_factor_momentum,
)
from etf_walk_forward import load_etf_panels, run_backtest, annual_returns  # noqa: E402
from theme_factor_backtest import ETF_CODES, realized_trade_stats  # noqa: E402

PAPERS = [
    {
        "paper_id": "P01", "year": 2024,
        "title": "Can factor momentum beat momentum factor? Evidence from China",
        "authors": "Ouyang, Zhang, Zhang & Zhu",
        "source": "Finance Research Letters 62(PA), 105021",
        "url": "https://doi.org/10.1016/j.frl.2024.105021",
        "method": "因子动量：用过去12周因子多空/IC表现动态调整当前因子权重",
        "implementation": "mechanism_proxy",
        "data": "日频OHLCV；无需新增财务或文本",
        "limits": "原文基于中国股票异象与月度因子；本测试改为周频可交易因子池，并非逐组合复制原文43个异象。",
    },
    {
        "paper_id": "P02", "year": 2019,
        "title": "Residual momentum and the cross-section of stock returns: Chinese evidence",
        "authors": "Chinese evidence study",
        "source": "Finance Research Letters 29, 206–215",
        "url": "https://ideas.repec.org/a/eee/finlet/v29y2019icp206-215.html",
        "method": "残差动量：剔除市场beta后的累积残差收益，跳过近1个月",
        "implementation": "simplified_replication",
        "data": "日频收益与沪深300；严格历史滚动beta",
        "limits": "原文风险模型和月频形成期更完整；这里只剔除单一市场因子，不是Fama-French多因子残差。",
    },
    {
        "paper_id": "P02b", "year": 2021,
        "title": "Loss from the chasing of MAX stocks: Evidence from China",
        "authors": "Gao, Han & Xiong",
        "source": "North American Journal of Economics and Finance 58, 101475",
        "url": "https://doi.org/10.1016/j.najef.2021.101475",
        "method": "上月最大日收益（MAX）与彩票型股票高估；低MAX相对高MAX占优",
        "implementation": "simplified_replication",
        "data": "仅需日频收益；按可交易性、规模和波动控制",
        "limits": "本测试为周频Top-N多头，无法复刻原文多空组合、组合加权和融券约束。",
    },
    {
        "paper_id": "P02c", "year": 2024,
        "title": "Volatility-managed portfolios in the Chinese equity market",
        "authors": "Wang & Li",
        "source": "Pacific-Basin Finance Journal 88, 102574",
        "url": "https://doi.org/10.1016/j.pacfin.2024.102574",
        "method": "按已实现方差倒数缩放风险组合；与低波动/下行波动筛选联动检验",
        "implementation": "risk_overlay_proxy",
        "data": "日频收益与市场/组合已实现方差",
        "limits": "原文管理因子组合；这里先检验低下行波动选股，尚未完成同一基准组合的方差倒数杠杆overlay。",
    },
    {
        "paper_id": "P02d", "year": 2024,
        "title": "Factor momentum in the Chinese stock market",
        "authors": "Ma, Liao & Jiang",
        "source": "Journal of Empirical Finance 75, 101458 (2024 issue)",
        "url": "https://doi.org/10.1016/j.jempfin.2023.101458",
        "method": "按因子过去12个月收益状态进行因子择时",
        "implementation": "mechanism_proxy",
        "data": "原文10个非动量因子多空收益；本测试用价量特征IC替代",
        "limits": "不是原文因子集合与月频多空组合；周频IC噪声和换手明显更大。",
    },
    {
        "paper_id": "P03", "year": 2025,
        "title": "Innovative Alpha Strategies for the Chinese A-Share Market: Stable Turnover Momentum Enhanced by Idiosyncratic Volatility",
        "authors": "Zhang, Chen & Xu",
        "source": "Journal of Economics and Statistics / EWA Publishing",
        "url": "https://ace.ewapub.com/article/view/22458.pdf",
        "method": "20日动量 × 价格路径R²/换手稳定性，辅以特质波动信息",
        "implementation": "mechanism_proxy",
        "data": "OHLCV、成交额、换手率；特质波动用市场残差近似",
        "limits": "未逐式复现全部公式，未复制其收盘前5分钟成交和多空中性组合；期刊质量与代码需另行核验。",
    },
    {
        "paper_id": "P04", "year": 2020,
        "title": "Empirical Asset Pricing via Machine Learning",
        "authors": "Gu, Kelly & Xiu",
        "source": "Review of Financial Studies 33(5), 2223–2273",
        "url": "https://academic.oup.com/rfs/article/33/5/2223/5758276",
        "method": "梯度提升树学习非线性量价交互；训练/验证/测试按时间切分",
        "implementation": "simplified_replication",
        "data": "统一周频截面rank特征；HistGradientBoosting，无需额外依赖",
        "limits": "仅使用少量价量特征，不含原文94个公司特征、宏观交互和完整组合优化；不是原文收益复现。",
    },
    {
        "paper_id": "P05", "year": 2024,
        "title": "MASTER: Market-Guided Stock Transformer for Stock Price Forecasting",
        "authors": "Li et al.; AAAI 2024",
        "source": "AAAI 2024 / arXiv:2312.15235",
        "url": "https://arxiv.org/abs/2312.15235",
        "code": "https://github.com/SJTU-Quant/MASTER",
        "method": "市场状态引导特征选择 + 股票间/时间Transformer",
        "implementation": "cataloged_not_run",
        "data": "Qlib日频特征、市场状态序列；深度模型训练",
        "limits": "当前环境无PyTorch；需要完整股票池和Qlib数据。禁止用线性模型冒充MASTER，后续单独复现。",
    },
    {
        "paper_id": "P06", "year": 2021,
        "title": "HIST: A Graph-based Framework for Stock Trend Forecasting via Mining Concept-Oriented Shared Information",
        "authors": "Xu et al.; WWW 2022",
        "source": "arXiv:2110.13716",
        "url": "https://arxiv.org/abs/2110.13716",
        "code": "https://github.com/Wentao-Xu/HIST",
        "method": "预定义概念 + 隐藏概念图，分离共同与特质信息",
        "implementation": "blocked_missing_concept_pit",
        "data": "PIT概念/行业成分、股票时序；隐藏概念可学习",
        "limits": "当前只有粗粒度行业且从2018Q1开始，不能代表历史题材概念；不使用当前概念快照回填。",
    },
    {
        "paper_id": "P07", "year": 2024,
        "title": "LSR-IGRU: Stock Trend Prediction Based on Long Short-Term Relationships and Improved GRU",
        "authors": "CIKM 2024",
        "source": "DOI 10.1145/3627673.3680012",
        "url": "https://arxiv.org/html/2409.08282v3",
        "method": "长短期股票关系图 + 改进GRU",
        "implementation": "cataloged_not_run",
        "data": "股票关系图、分钟/日线特征与深度学习环境",
        "limits": "关系定义和数据覆盖需先审计；小股票池无法可靠估计股票间图关系。",
    },
    {
        "paper_id": "P08", "year": 2023,
        "title": "Generating Synergistic Formulaic Alpha Collections via Reinforcement Learning",
        "authors": "AlphaGen; KDD 2023",
        "source": "KDD 2023 / arXiv:2306.12964",
        "url": "https://arxiv.org/html/2306.12964",
        "method": "强化学习生成公式因子，并以因子集合的组合表现作为奖励",
        "implementation": "cataloged_not_run",
        "data": "OHLCV、公式算子库、训练/验证时间切分和防过拟合奖励",
        "limits": "本轮未运行RL搜索，避免在已经多轮查看的测试集上大量挖因子；可作为下一阶段独立训练期研究。",
    },
    {
        "paper_id": "P09", "year": 2024,
        "title": "Reinforcement learning for deep portfolio optimization",
        "authors": "deep portfolio optimization study",
        "source": "Electronic Research Archive 32(9), 2024",
        "url": "https://www.aimspress.com/aimspress-data/era/2024/9/PDF/era-32-09-239.pdf",
        "method": "不确定环境下的深度组合优化与交易成本反馈",
        "implementation": "cataloged_not_run",
        "data": "原文使用A股5分钟数据；需要严格环境 walk-forward 和成本模型",
        "limits": "当前只有日线，无法复现分钟环境；强化学习在小样本上容易过拟合，不优先于简单树基线。",
    },
    {
        "paper_id": "P10", "year": 2024,
        "title": "Can factor momentum beat momentum factor? — 风险与交易成本稳健性延伸",
        "authors": "本轮统一检验方案",
        "source": "研究设计，非独立论文",
        "url": "https://doi.org/10.1016/j.frl.2024.105021",
        "method": "波动/下行波动、MAX、Amihud流动性与动量交互；双倍成本和分年度检验",
        "implementation": "risk_interaction_suite",
        "data": "日频OHLCV与成交额",
        "limits": "这是把多个经典风险调节假设放在同一框架中筛查，不声称每一项来自同一篇2024论文。",
    },
]


def load_stock_sample(data_dir: Path, size: int, end: str, seed: int,
                     exclude_bj: bool = True):
    files = sorted(data_dir.glob("daily_*.csv"))
    if exclude_bj:
        files = [path for path in files
                 if path.stem.replace("daily_", "").startswith(("00", "30", "60", "68"))]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(files), size=min(size, len(files)), replace=False)
    codes = [files[i].stem.replace("daily_", "") for i in sorted(chosen)]
    histories = {}
    from quant_lab.data.panels import load_local_history
    for code in codes:
        frame = load_local_history(data_dir, code, start="2010-01-01", end=end,
                                   prefix="daily_")
        # Keep stopped/delisted histories: requiring a recent update would
        # reintroduce an active-survivor filter.  Very thin shells are skipped.
        if len(frame) >= 250:
            histories[code] = frame
    panels = {}
    calendar = None
    for field in ("open", "high", "low", "close", "volume", "amount", "turnover"):
        series = {code: frame[field] for code, frame in histories.items() if field in frame}
        panels[field] = pd.DataFrame(series).sort_index()
    return panels


def make_xy(features, labels, dates, eligible):
    x_rows, y_rows, groups = [], [], []
    names = list(features)
    for date in dates:
        if date not in labels.forward.index:
            continue
        mask = eligible.loc[date].fillna(False) & labels.forward.loc[date].notna()
        if mask.sum() < 10:
            continue
        matrix = np.column_stack([features[n].loc[date].to_numpy() for n in names])
        y = labels.forward.loc[date].to_numpy()
        mask &= np.isfinite(y)
        observed = np.isfinite(matrix).sum(axis=1)
        mask &= observed >= max(3, len(names) // 2)
        if mask.sum() < 10:
            continue
        x_rows.append(matrix[mask])
        y_rows.append(y[mask] - np.nanmean(y[mask]))
        groups.extend([date] * int(mask.sum()))
    if not x_rows:
        return np.empty((0, len(names))), np.array([]), []
    return np.vstack(x_rows), np.concatenate(y_rows), groups


def impute_train_test(x_train, x_test):
    """Median imputation fitted only on the training window."""
    valid_columns = np.isfinite(x_train).any(axis=0)
    x_train = x_train[:, valid_columns]
    x_test = x_test[:, valid_columns]
    medians = np.nanmedian(x_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    train = np.where(np.isfinite(x_train), x_train, medians)
    test = np.where(np.isfinite(x_test), x_test, medians)
    return train, test, valid_columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", choices=["etf", "stock"], default="etf")
    parser.add_argument("--stock-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--end", default="2026-12-04")
    parser.add_argument("--output-dir", default="artifacts/paper_methods")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--exclude-event-codes", action="store_true",
                        help="Exclude all codes in data_events.csv as a data-quality stress test")

    args = parser.parse_args()
    out = ROOT / args.output_dir / args.universe
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(PAPERS).to_csv(ROOT / "catalog" / "paper_research_queue.csv",
                                index=False, encoding="utf-8-sig", lineterminator="\n")

    index_frame = pd.read_csv(ROOT / "artifacts/theme_factor_backtest/external/market_index.csv",
                              parse_dates=["date"]).set_index("date").sort_index()
    calendar = pd.DatetimeIndex(index_frame.loc["2010-01-01":args.end].index)
    if args.universe == "etf":
        data = load_etf_panels(Path(r"D:\work\quant\stock_data\csv"), ETF_CODES,
                               calendar, args.end)
        adjusted, events = adjust_fund_events(data["open"], data["high"], data["low"], data["close"])
        data.update(adjusted)
        events.to_csv(out / "data_events.csv", index=False, encoding="utf-8-sig")
    else:
        data = load_stock_sample(Path(r"D:\work\quant\stock_data\csv"), args.stock_size,
                                 args.end, args.seed)
        calendar = calendar.intersection(data["close"].index)
        data = {key: frame.reindex(calendar) for key, frame in data.items()}
        adjusted, events = adjust_fund_events(data["open"], data["high"], data["low"],
                                              data["close"], gap_threshold=0.35)
        data.update(adjusted)
        events.to_csv(out / "data_events.csv", index=False, encoding="utf-8-sig")
    if args.exclude_event_codes and not events.empty:
        blocked = set(events.code.astype(str))
        for field in ("open", "high", "low", "close", "volume", "amount", "turnover"):
            if field in data:
                data[field] = data[field].drop(columns=[c for c in blocked if c in data[field].columns])
        print(f"excluding event codes: {sorted(blocked)}", flush=True)
    market = index_frame["close"].pct_change(fill_method=None).reindex(calendar)
    features = build_research_features(data, market)
    slots = weekly_signal_dates(calendar)
    labels = execution_aligned_labels(data["open"], calendar, slots)
    close = data["close"]
    amount20 = data["amount"].rolling(20, min_periods=15).mean()
    eligible = ((close.notna()) & (data["open"] > 0) &
               (amount20 >= (5_000_000 if args.universe == "etf" else 20_000_000)) &
               (close >= (1.0 if args.universe == "stock" else 0.1)) &
               close.notna().rolling(120, min_periods=60).sum().ge(60))
    train_end = pd.Timestamp(args.train_end)
    start = pd.Timestamp("2018-01-01")
    test_dates = calendar[(calendar > train_end) & (calendar <= args.end)]
    test_slots = slots.intersection(test_dates)
    exposure, risk_features, risk_rules = risk_exposure(index_frame["close"], calendar,
                                                        args.train_end)

    # Factor return history for factor timing: cross-sectional IC of each
    # signed feature against the next executable open-to-open return.
    ic_history = {}
    from quant_lab.evaluation import daily_ic
    for name, panel in features.items():
        ic_history[name] = daily_ic(panel, labels.forward, min_samples=5)
    ic_frame = pd.DataFrame(ic_history)
    variants = {name: panel for name, panel in features.items()}

    # Factor momentum uses only trailing IC history available at each signal.
    fm_panel = pd.DataFrame(np.nan, index=calendar, columns=close.columns)
    for date in test_slots:
        prior = ic_frame.loc[ic_frame.index < date].tail(80)
        weights = trailing_factor_weights(prior, lookback=12).iloc[-1] if len(prior) >= 12 else pd.Series(0, index=ic_frame.columns)
        combined = combine_factor_momentum(features, weights)
        if date in combined.index:
            fm_panel.loc[date] = combined.loc[date]
    variants["factor_momentum12"] = fm_panel

    # Annual nonlinear tree fit using only completed labels before test year.
    from sklearn.ensemble import HistGradientBoostingRegressor
    tree_panel = pd.DataFrame(np.nan, index=calendar, columns=close.columns)
    tree_features = [n for n in features if n not in {"stable_mom", "stable_turnover_mom"}]
    for year in range(2022, calendar[-1].year + 1):
        year_slots = test_slots[test_slots.year == year]
        cutoff = pd.Timestamp(f"{year}-01-01")
        train_slots = slots[(slots >= start) &
                            ((slots <= train_end) | (slots.year < year))]
        train_slots = train_slots[labels.exit_dates.reindex(train_slots) < cutoff]
        x, y, _ = make_xy({n: features[n] for n in tree_features}, labels, train_slots, eligible)
        if len(y) < 1000:
            continue
        # Impute only for the tree model; the linear factor portfolios retain
        # NaN and normalize by the number of genuinely available signals.
        x_fit, _, valid_columns = impute_train_test(x, x[:1])
        model = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.05,
                                              max_leaf_nodes=15, l2_regularization=10,
                                              min_samples_leaf=40, random_state=42)
        model.fit(x_fit, y)
        for date in year_slots:
            mask = eligible.loc[date].fillna(False)
            matrix = np.column_stack([features[n].loc[date].to_numpy() for n in tree_features])
            observed = np.isfinite(matrix).sum(axis=1)
            valid = mask.to_numpy() & (observed >= max(3, len(tree_features) // 2))
            if valid.sum() < 5:
                continue
            values = np.full(matrix.shape[0], np.nan)
            x_pred = matrix[valid][:, valid_columns]
            medians = np.nanmedian(x_fit, axis=0)
            # x_fit is already imputed, so its column medians are conservative
            # neutral values; apply the same valid-column projection.
            x_pred = np.where(np.isfinite(x_pred), x_pred, medians)
            values[valid] = model.predict(x_pred)
            tree_panel.loc[date] = values
    variants["gbrt_gu2020"] = tree_panel

    rows, predictions = [], []
    for name, signal in variants.items():
        for cost_multiplier, suffix in ((1.0, ""), (2.0, "_cost2")):
            if cost_multiplier == 2.0 and name not in {"amihud20", "max21", "downside_vol60", "gbrt_gu2020"}:
                continue
            # Use rank-normalized ensemble scores and leave missing as NaN.
            result = run_backtest(signal, data, calendar[(calendar >= start)], test_slots,
                                  5 if args.universe == "etf" else 20, cost_multiplier, None)
            eq = result["equity"].loc[test_dates]
            stats = compute_metrics(eq)
            rows.append({"method": name + suffix, **stats, **realized_trade_stats(result["trades"]),
                         "n_trades": len(result["trades"]),
                         **{f"ret_{k}": v for k, v in annual_returns(eq).items()}})
            result["trades"].to_csv(out / f"trades_{name}{suffix}.csv", index=False, encoding="utf-8-sig")
            eq.to_csv(out / f"equity_{name}{suffix}.csv", encoding="utf-8-sig")
        for date in test_slots:
            scores = signal.loc[date].dropna() if date in signal.index else pd.Series(dtype=float)
            if scores.empty:
                continue
            actual = labels.forward.loc[date]
            ic = scores.corr(actual, method="spearman")
            top_n = 5 if args.universe == "etf" else 20
            top = scores.nlargest(min(top_n, len(scores))).index
            predictions.append({"method": name, "date": date, "ic": ic,
                                 "top_return": actual.reindex(top).mean(),
                                 "universe_return": actual.mean(),
                                 "n": len(scores)})
    summary = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    summary.to_csv(out / "method_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(predictions).to_csv(out / "prediction_audit.csv", index=False, encoding="utf-8-sig")
    metadata = {"universe": args.universe, "stock_size_requested": args.stock_size,
                "stock_seed": args.seed, "stock_codes": list(close.columns),
                "n_codes": len(close.columns), "label": "next open to next weekly signal next open",
                "warnings": "Random local Shanghai/Shenzhen ordinary-share sample, not PIT full universe; stopped histories retained if >=250 bars; approximate >35% overnight corporate-action adjustment; price>=1 and 20m average amount eligibility; ST/limit/delisting/impact rules incomplete. ETF fixed theme universe has survivorship bias.",
                "costs": "existing commission/min fee/stamp/transfer/slippage; ETF stamp duty approximation remains",
                "risk_rules": risk_rules}
    (out / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary[["method", "total_return", "sharpe", "max_drawdown", "n_trades"]].to_string(index=False))
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
