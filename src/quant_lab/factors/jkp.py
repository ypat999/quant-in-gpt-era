from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import MissingInputsError

SOURCE_URL = "https://github.com/bkelly-lab/jkp-data"
DIRECTIONS_URL = f"{SOURCE_URL}/blob/main/src/jkp/data/resources/themes/superseded_themes/v0/factor_directions.csv"
CLUSTERS_URL = f"{SOURCE_URL}/blob/main/src/jkp/data/resources/themes/superseded_themes/v0/cluster_labels.csv"
TEMP_SOURCE = Path(__file__).resolve().parents[3] / "catalog" / "source_jkp_v0_directions.csv"
TEMP_CLUSTERS = Path(__file__).resolve().parents[3] / "catalog" / "source_jkp_v0_clusters.csv"
DEPENDENCY_PATH = Path(__file__).resolve().parents[3] / "catalog" / "jkp_dependency_map.csv"
DEPENDENCY_MAP = ({r["name"]: r for r in pd.read_csv(DEPENDENCY_PATH, encoding="utf-8-sig").to_dict("records")}
                  if DEPENDENCY_PATH.exists() else {})

LOCAL_REFERENCE = {"age", "market_equity"}
CAPM_RISK = {
    "rskew_21d", "iskew_capm_21d", "ivol_capm_21d", "ivol_capm_252d",
    "betadown_252d", "beta_dimson_21d", "coskew_21d", "corr_1260d",
    "betabab_1260d", "beta_60m",
}
HIGHLOW_SPREAD = {"bidaskhl_21d"}
SEASONALITY = {f"seas_{a}_{b}{kind}" for a, b in ((1, 1), (2, 5), (6, 10), (11, 15), (16, 20))
               for kind in ("an", "na")}
IMPLEMENTED_EXTENDED = CAPM_RISK | HIGHLOW_SPREAD | SEASONALITY
LOCAL_PRICE_VOLUME = {
    "ret_1_0", "ret_12_1", "ret_12_7", "ret_3_1", "ret_6_1", "ret_60_12", "ret_9_1",
    "prc", "prc_highprc_252d", "rvol_21d", "rmax1_21d", "rmax5_21d", "rmax5_rvol_21d",
    "ami_126d", "dolvol_126d", "dolvol_var_126d", "turnover_126d", "turnover_var_126d",
    "zero_trades_21d", "zero_trades_126d", "zero_trades_252d",
}
FUNDAMENTAL_FORMULAS = {
    "be_me": ("book_equity", "market_equity", "book_equity / market_equity"),
    "at_me": ("assets", "market_equity", "assets / market_equity"),
    "sale_me": ("sales", "market_equity", "sales / market_equity"),
    "ni_be": ("net_income", "book_equity", "net_income / book_equity"),
    "ocf_at": ("operating_cash_flow", "assets", "operating_cash_flow / assets"),
    "gp_at": ("gross_profit", "assets", "gross_profit / assets"),
    # total_debt must be interest-bearing debt (dltt+dlc), not total liabilities.
    "debt_me": ("interest_bearing_debt", "market_equity", "interest-bearing debt / market_equity"),
    "cash_at": ("cash_and_equivalents", "assets", "cash / assets"),
    # cop_at requires EBITDA, R&D and accruals; do not substitute gross profit.
    "ebit_sale": ("ebit", "sales", "EBIT / sales"),
    "ni_me": ("net_income_ttm", "market_equity", "TTM net income / market_equity (A-share snapshot approximation)"),
    "ocf_me": ("operating_cash_flow_ttm", "market_equity", "TTM operating cash flow / market_equity"),
    "at_be": ("assets", "book_equity", "assets / book_equity"),
}


def _load_source(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    raise FileNotFoundError(f"missing fixed JKP source table: {path}")


def _compact_dependency_inputs(dependency: dict, fallback: tuple[str, ...]) -> str:
    exact = str(dependency.get("exact_inputs", ""))
    first = exact.split("PIT:", 1)[0]
    fields = []
    for token in first.replace(" and ", ",").split(","):
        value = token.strip()
        if value and len(value) < 80 and " " not in value:
            fields.append(value)
    return ",".join(dict.fromkeys(fields)) if fields else ",".join(fallback)


def _required_input(name: str) -> tuple[str, ...]:
    if name in LOCAL_PRICE_VOLUME:
        if name.startswith("turnover"):
            return ("close", "volume", "amount", "turnover_or_outstanding_shares")
        if name.startswith(("ami", "dolvol")):
            return ("close", "volume", "amount")
        return ("close", "high", "volume")
    if name in FUNDAMENTAL_FORMULAS:
        numerator, denominator, _ = FUNDAMENTAL_FORMULAS[name]
        return (numerator, denominator, "point_in_time_flag")
    if any(token in name for token in ("analyst", "niq_su", "saleq_su", "earnings_variability", "ni_ar1", "ni_inc8q")):
        return ("compustat_quarterly_or_ibes", "point_in_time_flag")
    if any(token in name for token in ("beta", "ivol", "iskew", "rskew", "coskew", "corr_", "resff3")):
        return ("close", "market_factor_and_risk_factors")
    if any(token in name for token in ("seas_",)):
        return ("month_end_close_history_5y",)
    if name == "market_equity":
        return ("close", "shares_outstanding")
    if name == "age":
        return ("first_trading_date",)
    if name == "prc_highprc_252d":
        return ("close", "high")
    return ("jkp_wrds_characteristics_table", "point_in_time_flag")


def jkp_catalog() -> pd.DataFrame:
    directions = _load_source(TEMP_SOURCE)
    clusters = _load_source(TEMP_CLUSTERS)
    frame = directions.merge(clusters, on="characteristic", how="left", validate="one_to_one")
    if len(frame) != 153 or frame["characteristic"].nunique() != 153:
        raise ValueError(f"expected 153 JKP v0 characteristics, got {len(frame)}")
    rows = []
    for _, row in frame.iterrows():
        name = row["characteristic"]
        required = _required_input(name)
        if name in LOCAL_PRICE_VOLUME or name in LOCAL_REFERENCE or name in IMPLEMENTED_EXTENDED:
            status = "implemented_daily_approximation"
            extra_note = ("Listing age is an A-share proxy, not JKP CRSP/Compustat first-observation age." if name == "age"
                          else "Total market equity requires unadjusted close and publication-dated total shares." if name == "market_equity"
                          else "CAPM/local-index approximation; requires an external market_return panel and uses daily research windows." if name in CAPM_RISK
                          else "JKP source-code lag convention (annual first lag=12a-1); documentation conflict retained in dependency map" if name in SEASONALITY else "")
            notes = "Daily pandas research approximation; official JKP uses monthly equity universe and exact lag conventions."
            if extra_note:
                notes += " " + extra_note
            missing = ("market_return (date-indexed MARKET column or Series)" if name in CAPM_RISK
                       else "high,low" if name in HIGHLOW_SPREAD else "")
        elif name in FUNDAMENTAL_FORMULAS:
            status = "adapter_ready"
            notes = "Input adapter implemented; announcement-date/PIT flag and licensed fundamentals required"
            missing = ",".join(required)
        elif name in DEPENDENCY_MAP:
            status = "blocked_data"
            dependency = DEPENDENCY_MAP[name]
            notes = dependency.get("notes", "")
            missing = _compact_dependency_inputs(dependency, required)
        else:
            status = "blocked_data"
            dependency = DEPENDENCY_MAP.get(name, {})
            notes = dependency.get("notes") or "Requires licensed WRDS/Compustat/IBES or additional risk/industry inputs; no proxy value fabricated"
            exact_inputs = dependency.get("exact_inputs")
            if exact_inputs:
                # Keep machine input contracts separate from long PIT notes.
                first_clause = str(exact_inputs).split("PIT:", 1)[0]
                fields = []
                for part in first_clause.replace(" and ", ",").split(","):
                    field = part.strip()
                    if field and len(field) < 100 and " " not in field:
                        fields.append(field)
                if fields:
                    required = tuple(fields)
            missing = ",".join(required)
        rows.append({
            "name": name, "theme": row.get("cluster", ""), "subtheme": "",
            "factor_sign": int(row["direction"]), "source": "JKP v0 / Jensen-Kelly-Pedersen",
            "formula": (FUNDAMENTAL_FORMULAS.get(name, ("", "", ""))[2]
                        or DEPENDENCY_MAP.get(name, {}).get("formula", "")),
            "required_inputs": ",".join(required), "frequency": "daily_or_monthly",
            "direction": int(row["direction"]), "status": status,
            "definition_url": DEPENDENCY_MAP.get(name, {}).get("formula_source", DIRECTIONS_URL),
            "missing_inputs": missing, "notes": notes,
        })
    return pd.DataFrame(rows)


def _returns(data):
    return data["close"].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def _capm_window_stats(ret: pd.DataFrame, market: pd.Series, window: int,
                       min_periods: int) -> dict[str, pd.DataFrame]:
    """Trailing CAPM residual standard deviation and unbiased skew per date."""
    from scipy.stats import skew as unbiased_skew
    x = market.reindex(ret.index).to_numpy(dtype=float)
    rt = ret.to_numpy(dtype=float)
    ivol = np.full_like(rt, np.nan)
    iskew = np.full_like(rt, np.nan)
    for i in range(window - 1, len(ret)):
        xs = x[i - window + 1:i + 1]
        for j in range(rt.shape[1]):
            ys = rt[i - window + 1:i + 1, j]
            valid = np.isfinite(xs) & np.isfinite(ys)
            if valid.sum() < min_periods:
                continue
            xv, yv = xs[valid], ys[valid]
            dx = xv - xv.mean()
            var = np.dot(dx, dx)
            if var <= 0:
                continue
            beta = np.dot(dx, yv - yv.mean()) / var
            alpha = yv.mean() - beta * xv.mean()
            residual = yv - alpha - beta * xv
            if len(residual) > 2 and np.std(residual, ddof=1) > 0:
                ivol[i, j] = np.std(residual, ddof=1)
                iskew[i, j] = unbiased_skew(residual, bias=False)
    return {
        "ivol": pd.DataFrame(ivol, index=ret.index, columns=ret.columns),
        "iskew": pd.DataFrame(iskew, index=ret.index, columns=ret.columns),
    }


def _market_series(data: dict[str, pd.DataFrame], name: str) -> pd.Series:
    market = data.get("market_return", data.get("mktrf"))
    if market is None:
        raise MissingInputsError(name, ["market_return or mktrf"])
    if isinstance(market, pd.DataFrame):
        if "MARKET" in market:
            market = market["MARKET"]
        elif market.shape[1] == 1:
            market = market.iloc[:, 0]
        else:
            raise MissingInputsError(name, ["market_return must be a MARKET column or one series"])
    return pd.to_numeric(pd.Series(market), errors="coerce")


def _rolling_beta_down(ret: pd.DataFrame, market: pd.Series, window: int = 252) -> pd.DataFrame:
    x = market.reindex(ret.index).to_numpy(dtype=float)
    values = ret.to_numpy(dtype=float)
    out = np.full_like(values, np.nan)
    for i in range(window - 1, len(ret)):
        xs = x[i - window + 1:i + 1]
        down = xs < 0
        if down.sum() < 60:
            continue
        for j in range(values.shape[1]):
            ys = values[i - window + 1:i + 1, j]
            valid = down & np.isfinite(xs) & np.isfinite(ys)
            count = valid.sum()
            if count < 60:
                continue
            xv, yv = xs[valid], ys[valid]
            xm, ym = xv.mean(), yv.mean()
            dx, dy = xv - xm, yv - ym
            var = np.dot(dx, dx)
            if var > 0:
                out[i, j] = np.dot(dx, dy) / var
    return pd.DataFrame(out, index=ret.index, columns=ret.columns)


def _dimson_beta(ret: pd.DataFrame, market: pd.Series, window: int = 21) -> pd.DataFrame:
    x = market.reindex(ret.index).to_numpy(dtype=float)
    xm1 = pd.Series(x).shift(1).to_numpy()
    xp1 = pd.Series(x).shift(-1).to_numpy()
    values = ret.to_numpy(dtype=float)
    out = np.full_like(values, np.nan)
    for i in range(window - 1, len(ret) - 1):
        a, b = i - window + 1, i + 1
        xs = np.column_stack([xm1[a:b], x[a:b], xp1[a:b]])
        for j in range(values.shape[1]):
            ys = values[a:b, j]
            valid = np.isfinite(xs).all(axis=1) & np.isfinite(ys)
            if valid.sum() < 15:
                continue
            xv, yv = xs[valid], ys[valid]
            # Centering removes the intercept and makes the 3x3 solve cheap.
            xc = xv - xv.mean(axis=0)
            yc = yv - yv.mean()
            gram = xc.T @ xc
            if np.linalg.matrix_rank(gram) < 3:
                continue
            slopes = np.linalg.solve(gram, xc.T @ yc)
            # Regression ending at i uses lead m[i+1], published at i+1.
            out[i + 1, j] = slopes.sum()
    return pd.DataFrame(out, index=ret.index, columns=ret.columns)


def _overlapping_3d(returns: pd.DataFrame) -> pd.DataFrame:
    return returns + returns.shift(1) + returns.shift(2)


def _corr_1260d(ret: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    stock3 = _overlapping_3d(ret)
    market3 = _overlapping_3d(market.to_frame("MARKET"))["MARKET"]
    return stock3.rolling(1260, min_periods=750).corr(market3)


def _coskew_21d(ret: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    x = market.reindex(ret.index)
    out = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    for i in range(20, len(ret)):
        xs = x.to_numpy(dtype=float)[i - 20:i + 1]
        xcs = xs - np.nanmean(xs)
        den_x2 = np.nanmean(xcs * xcs)
        for j, code in enumerate(ret.columns):
            ys = ret[code].to_numpy(dtype=float)[i - 20:i + 1]
            valid = np.isfinite(xs) & np.isfinite(ys)
            if valid.sum() < 15 or den_x2 <= 0:
                continue
            xv, yv = xs[valid], ys[valid]
            dx = xv - xv.mean()
            beta = np.dot(dx, yv - yv.mean()) / np.dot(dx, dx)
            residual = yv - yv.mean() - beta * dx
            den_e2 = np.mean(residual * residual)
            if den_e2 > 0:
                out.iloc[i, j] = np.mean(residual * xcs[valid] ** 2) / (np.sqrt(den_e2) * den_x2)
    return out


def _high_low_spread(high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    h, l = high.clip(lower=1e-8), low.clip(lower=1e-8)
    log_hl2 = np.log(h / l) ** 2
    beta = log_hl2 + log_hl2.shift(1)
    two_high = h.rolling(2).max()
    two_low = l.rolling(2).min()
    gamma = np.log(two_high / two_low) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2) - 1) * np.sqrt(beta.clip(lower=0)) / k - np.sqrt(gamma.clip(lower=0) / k)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return spread.clip(lower=0).rolling(21, min_periods=10).mean()


def _monthly_returns(ret: pd.DataFrame) -> pd.DataFrame:
    # Missing daily returns remain missing.  A month with no valid observation
    # stays NaN; partial-month compounding is only a research approximation.
    gross = 1 + ret.where(ret.notna(), np.nan)
    return gross.resample("ME").apply(lambda x: np.prod(x[np.isfinite(x)]) - 1
                                      if np.isfinite(x).any() else np.nan)


def _beta_60m(ret: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    monthly = _monthly_returns(ret)
    x = _monthly_returns(market.to_frame("MARKET"))["MARKET"]
    out = pd.DataFrame(np.nan, index=monthly.index, columns=monthly.columns)
    xv = x.to_numpy(dtype=float)
    yv = monthly.to_numpy(dtype=float)
    for i in range(35, len(monthly)):
        start = max(0, i - 59)
        xs = xv[start:i + 1]
        for j in range(yv.shape[1]):
            ys = yv[start:i + 1, j]
            valid = np.isfinite(xs) & np.isfinite(ys)
            if valid.sum() < 36:
                continue
            xx, yy = xs[valid], ys[valid]
            dx = xx - xx.mean()
            var = np.dot(dx, dx)
            if var > 0:
                out.iloc[i, j] = np.dot(dx, yy - yy.mean()) / var
    # Expand monthly values to the first trading session strictly after each
    # month-end, avoiding same-month look-ahead in the daily signal panel.
    dates = ret.index
    daily = pd.DataFrame(np.nan, index=dates, columns=ret.columns)
    for date, row in out.iterrows():
        positions = np.flatnonzero(dates > date)
        if len(positions):
            daily.iloc[positions[0]] = row.to_numpy()
    return daily.ffill()


def _seasonality(ret: pd.DataFrame, name: str) -> pd.DataFrame:
    import re
    match = re.fullmatch(r"seas_(\d+)_(\d+)(an|na)", name)
    if not match:
        raise NotImplementedError(name)
    a, b, kind = int(match.group(1)), int(match.group(2)), match.group(3)
    monthly = _monthly_returns(ret)
    annual_lags = [12 * year - 1 for year in range(a, b + 1)]
    all_lags = list(range(12 * (a - 1), 12 * b))
    annual = sum(monthly.shift(lag) for lag in annual_lags) / len(annual_lags)
    if kind == "an":
        result = annual
    else:
        nonannual = [lag for lag in all_lags if lag not in annual_lags]
        result = sum(monthly.shift(lag) for lag in nonannual) / len(nonannual)
    # Monthly result is known only after month-end and becomes tradable next
    # session; forward-fill between monthly publications.
    dates = ret.index
    daily = pd.DataFrame(np.nan, index=dates, columns=ret.columns)
    for date, row in result.iterrows():
        positions = np.flatnonzero(dates > date)
        if len(positions):
            daily.iloc[positions[0]] = row.to_numpy()
    return daily.ffill()


def compute_jkp_local(data: dict[str, pd.DataFrame], names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    selected = names or sorted(LOCAL_PRICE_VOLUME)
    missing_fields = [field for field in ("close", "high", "volume", "amount") if field in {"close", "high", "volume", "amount"} and field not in data]
    if missing_fields:
        raise MissingInputsError("jkp", missing_fields)
    close, high, volume = data["close"], data["high"], data["volume"]
    amount = data.get("amount", close * volume)
    ret = _returns(data)
    capm_cache: dict[tuple[int, int], dict[str, pd.DataFrame]] = {}
    result = {}
    for name in selected:
        if name in FUNDAMENTAL_FORMULAS:
            inputs = dict(data)
            if "market_equity" not in inputs and "market_cap" in inputs:
                inputs["market_equity"] = inputs["market_cap"]
            result[name] = compute_fundamental_adapter(name, inputs).replace([np.inf, -np.inf], np.nan)
            continue
        if name not in LOCAL_PRICE_VOLUME and name not in LOCAL_REFERENCE and name not in IMPLEMENTED_EXTENDED:
            raise NotImplementedError(f"{name} is not a local OHLCV/reference feature")
        if name == "corr_1260d":
            value = _corr_1260d(ret, _market_series(data, name))
        elif name == "betabab_1260d":
            market = _market_series(data, name)
            correlation = _corr_1260d(ret, market)
            stock_vol = ret.rolling(252, min_periods=120).std()
            market_vol = market.rolling(252, min_periods=120).std()
            value = correlation * stock_vol.div(market_vol.replace(0, np.nan), axis=0)
        elif name == "coskew_21d":
            value = _coskew_21d(ret, _market_series(data, name))
        elif name == "bidaskhl_21d":
            value = _high_low_spread(high, data.get("low", high))
        elif name == "beta_60m":
            value = _beta_60m(ret, _market_series(data, name))
        elif name in SEASONALITY:
            value = _seasonality(ret, name)
        elif name in {"ivol_capm_21d", "iskew_capm_21d"}:
            key = (21, 15)
            if key not in capm_cache:
                capm_cache[key] = _capm_window_stats(ret, _market_series(data, name), 21, 15)
            value = capm_cache[key]["ivol" if name.startswith("ivol") else "iskew"]
        elif name == "ivol_capm_252d":
            key = (252, 120)
            if key not in capm_cache:
                capm_cache[key] = _capm_window_stats(ret, _market_series(data, name), 252, 120)
            value = capm_cache[key]["ivol"]
        elif name == "rskew_21d":
            from scipy.stats import skew as unbiased_skew
            value = ret.rolling(21, min_periods=15).apply(
                lambda x: unbiased_skew(x[np.isfinite(x)], bias=False)
                if np.isfinite(x).sum() >= 15 else np.nan, raw=True)
        elif name == "betadown_252d":
            value = _rolling_beta_down(ret, _market_series(data, name))
        elif name == "beta_dimson_21d":
            value = _dimson_beta(ret, _market_series(data, name))
        elif name == "age":
            if "listing_age_days" not in data:
                raise MissingInputsError(name, ["listing_age_days or first_trading_date"])
            value = data["listing_age_days"] / 30.4375
        elif name == "market_equity":
            if "market_cap" in data:
                value = data["market_cap"]
            elif "market_equity" in data:
                value = data["market_equity"]
            else:
                if "total_share" not in data:
                    raise MissingInputsError(name, ["market_cap or unadjusted_close+total_share"])
                price = data.get("unadjusted_close", close)
                value = price * data["total_share"]
        elif name == "ret_1_0": value = close.pct_change(21, fill_method=None)
        elif name == "ret_12_1": value = close.shift(21) / close.shift(252) - 1
        elif name == "ret_12_7": value = close.shift(147) / close.shift(252) - 1
        elif name == "ret_6_1": value = close.shift(21) / close.shift(126) - 1
        elif name == "ret_3_1": value = close.shift(21) / close.shift(63) - 1
        elif name == "ret_9_1": value = close.shift(21) / close.shift(189) - 1
        elif name == "ret_60_12": value = close.shift(252) / close.shift(1260) - 1
        elif name == "prc": value = close
        elif name == "prc_highprc_252d": value = close / high.rolling(252, min_periods=126).max()
        elif name == "rvol_21d": value = ret.rolling(21, min_periods=15).std()
        elif name == "rmax1_21d": value = ret.rolling(21, min_periods=15).max()
        elif name == "rmax5_21d":
            value = ret.rolling(21, min_periods=15).apply(lambda x: np.sort(x[np.isfinite(x)])[-5:].mean() if np.isfinite(x).sum() >= 5 else np.nan, raw=True)
        elif name == "rmax5_rvol_21d":
            rmax5 = ret.rolling(21, min_periods=15).apply(lambda x: np.sort(x[np.isfinite(x)])[-5:].mean() if np.isfinite(x).sum() >= 5 else np.nan, raw=True)
            value = rmax5 / ret.rolling(252, min_periods=126).std()
        elif name == "ami_126d": value = (ret.abs() / amount.replace(0, np.nan)).rolling(126, min_periods=80).mean()
        elif name == "dolvol_126d": value = np.log(amount.replace(0, np.nan)).rolling(126, min_periods=80).mean()
        elif name == "dolvol_var_126d": value = np.log(amount.replace(0, np.nan)).rolling(126, min_periods=80).std()
        elif name == "turnover_126d":
            turnover = data.get("turnover")
            if turnover is None:
                if "outstanding_share" not in data:
                    raise MissingInputsError(name, ["turnover_or_outstanding_share"])
                turnover = volume / data["outstanding_share"].replace(0, np.nan)
            value = turnover.rolling(126, min_periods=80).mean()
        elif name == "turnover_var_126d":
            turnover = data.get("turnover")
            if turnover is None:
                if "outstanding_share" not in data:
                    raise MissingInputsError(name, ["turnover_or_outstanding_share"])
                turnover = volume / data["outstanding_share"].replace(0, np.nan)
            value = turnover.rolling(126, min_periods=80).std()
        elif name.startswith("zero_trades_"):
            window = int(name.split("_")[-1][:-1])
            value = volume.eq(0).rolling(window, min_periods=max(20, window // 2)).mean()
        else:
            raise NotImplementedError(name)
        result[name] = value.replace([np.inf, -np.inf], np.nan)
    return result


def compute_fundamental_adapter(name: str, inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if name not in FUNDAMENTAL_FORMULAS:
        raise NotImplementedError(f"no fundamental adapter for {name}")
    numerator, denominator, _ = FUNDAMENTAL_FORMULAS[name]
    missing = [field for field in (numerator, denominator) if field not in inputs]
    if missing:
        raise MissingInputsError(name, missing)
    if "point_in_time_flag" not in inputs:
        raise MissingInputsError(name, ["point_in_time_flag (explicit announcement-date validation required)"])
    pit = inputs["point_in_time_flag"].reindex_like(inputs[numerator]).fillna(False).astype(bool)
    # Market equity is observable market data; only statement-derived fields
    # require the explicit PIT flag.
    statement_denominator = denominator not in {"market_equity", "market_cap"}
    has_value = inputs[numerator].notna()
    if statement_denominator:
        has_value = has_value | inputs[denominator].notna()
    if (has_value & ~pit).any().any():
        raise ValueError("fundamental values exist at rows without validated point-in-time availability")
    return inputs[numerator] / inputs[denominator].replace(0, np.nan)


def write_catalog(path: str | Path | None = None) -> Path:
    target = Path(path) if path else Path(__file__).resolve().parents[3] / "catalog" / "jkp_153.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = jkp_catalog()
    frame.to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target
