# 通用因子回测指南

本文说明如何使用仓库中的通用因子研究与回测组件。旧的零散策略脚本仍保留在 `strategies/`，新的因子研究建议统一使用 `quant_lab`。

## 1. 适用范围

当前引擎主要面向：

- A 股、股票列表或 ETF 的日线数据；
- `date × code` 形式的因子面板；
- 截面 IC/ICIR 评估；
- 训练期 IC 加权或 Ridge 合成；
- 多头 Top-N、等权目标组合；
- 下一交易日开盘或收盘执行；
- 100 股整数手、现金约束、费用、滑点和停牌挂单结转。

它不是期货/期权撮合器，也不是 Backtrader 的通用替代品。行业中性化、多空分组、组合优化、涨跌停排队和市场冲击模型仍需另行扩展。

## 2. 最快入口：CLI 一键研究

在仓库根目录执行：

```powershell
$env:PYTHONPATH = "src"
python -m quant_lab.cli research `
  --stock-list hs300_stocks.txt `
  --limit 30 `
  --start 2024-01-01 `
  --end 2025-12-31 `
  --alpha101 alpha006,alpha012,alpha041,alpha054 `
  --n-stocks 5 `
  --rebalance 10 `
  --horizon 5 `
  --output-dir artifacts/my_factor_run
```

参数说明：

| 参数 | 含义 |
|---|---|
| `--codes 600519 000001` | 直接指定股票代码 |
| `--stock-list PATH` | 从文本或 CSV 读取代码，每行一个；也兼容逗号/制表符分隔 |
| `--limit N` | 最多使用前 N 个代码 |
| `--start/--end` | 本地数据区间，不会触发全市场更新 |
| `--horizon N` | 未来 N 个交易日的收益标签 |
| `--n-stocks N` | 每期最多持有 N 只股票 |
| `--rebalance N` | 每隔 N 个信号交易日选取一次目标组合 |
| `--alpha101 names` | 逗号分隔的 Alpha101 名称，覆盖 `--max-alpha101` |
| `--max-alpha101 N` | 使用排序后的前 N 个可执行 Alpha101；默认 20，0 表示关闭 |
| `--output-dir PATH` | 结果目录；默认 `artifacts/latest_research` |
| `--data-dir PATH` | 临时覆盖本地 CSV 数据目录 |

不指定 `--codes`、`--stock-list` 时，默认读取根目录的 `hs300_stocks.txt`。

### 当前 CLI 的因子范围

`run_research()` 目前会：

1. 按 `--alpha101` / `--max-alpha101` 计算 Alpha101；
2. 逐项尝试可由本地 OHLCV/成交额支持的 JKP 量价因子；
3. 计算固定的 14 个 Alpha158 代表项：`KMID`、`KLEN`、`ROC5`、`ROC20`、`MA5`、`MA20`、`STD20`、`RSV20`、`CORR20`、`CORD20`、`CNTP20`、`SUMP20`、`VMA20`、`VSTD20`。

因此，CLI 还不是任意 YAML 因子清单执行器。需要自由组合全部 Alpha158、JKP 或自定义因子时，使用下面的 Python API。

## 3. 输入数据约定

### 3.1 本地 CSV

默认数据目录为：

```text
D:/work/quant/stock_data/csv
```

可通过环境变量覆盖：

```powershell
$env:QUANT_LAB_DATA_DIR = "D:\your\csv_directory"
```

单只股票文件命名为 `daily_600519.csv`。必需列为：

```text
date, open, high, low, close, volume
```

建议同时提供：

```text
amount, turnover, outstanding_share
```

`load_panel()` 会将每只股票转换为按日期排序、去重后的时间序列，再把字段拼接为：

```text
DataFrame index   = 交易日期
DataFrame columns = 股票代码
DataFrame values  = 价格/成交量/因子值
```

### 3.2 自定义数据

如果数据已经是上述面板格式，可以直接传给评估和回测组件，不必写入 CSV。关键约束是：

- 行索引必须能转换为 DatetimeIndex，并按时间升序排列；
- 列名是股票代码，同一列在 open/close/factor 中必须一致；
- 缺失值使用 `NaN`，不要用 0 代替缺失价格；
- 因子值越大通常代表排名越靠前；反向因子可先乘以 `-1`。

## 4. 通用 Python API

### 4.1 自定义因子的完整最小示例

```python
from quant_lab.config import Settings
from quant_lab.data.panels import load_panel
from quant_lab.evaluation import forward_returns, evaluate_factors
from quant_lab.backtest import LongOnlyBacktest, compute_metrics

settings = Settings.load()
codes = ["600519", "000001", "600036", "000858", "601318"]

data = load_panel(
    settings.data.dir,
    codes,
    start="2022-01-01",
    end="2025-12-31",
)
close = data["close"]

# 示例：20 日动量。换成你的 date × code 因子即可。
factor = close.pct_change(20, fill_method=None)

future = forward_returns(close, horizon=5)
ic_summary, ic_daily = evaluate_factors(
    {"momentum20": factor},
    future,
    min_samples=3,
)
print(ic_summary)

backtest = LongOnlyBacktest(
    settings.backtest,
    n_stocks=3,
    rebalance_period=10,
    min_names=2,
)
result = backtest.run(
    factor,
    data["open"],
    close,
)

metrics = compute_metrics(result["equity"])
equity = result["equity"]
trades = result["trades"]
holdings = result["holdings"]

print(metrics)
print(trades.tail())
```

### 4.2 分别使用评估组件

```python
from quant_lab.evaluation import daily_ic, evaluate_factors

# 单个因子的逐日 Spearman 秩相关
ic = daily_ic(factor, future, min_samples=10)

# 多个因子的汇总与每日 IC
summary, ic_details = evaluate_factors(
    {
        "momentum20": factor,
        "reversal5": -close.pct_change(5, fill_method=None),
    },
    future,
    min_samples=10,
)
```

`ic_summary.csv` 中主要字段：

| 字段 | 含义 |
|---|---|
| `ic_mean` | 平均截面 Rank IC |
| `ic_std` | IC 标准差 |
| `icir` | `ic_mean / ic_std` |
| `positive_ratio` | 正 IC 日期占比 |
| `ic_days` | 满足最小样本数的日期数 |

IC 只是预测相关性指标，不等同于扣费后组合收益。

### 4.3 使用内置因子库

```python
from quant_lab.factors.alpha101 import compute_alpha101
from quant_lab.factors.alpha158 import compute_alpha158
from quant_lab.factors.jkp import compute_jkp_local

factors = {}

factors.update(
    compute_alpha101(data, names=["alpha006", "alpha012", "alpha041"])
)

factors.update(
    compute_alpha158(data, names=["KMID", "ROC20", "STD20", "CORR20"])
)

factors.update(
    compute_jkp_local(data, names=["rvol_21d", "ami_126d", "dolvol_126d"])
)

summary, details = evaluate_factors(factors, future, min_samples=3)
```

计算全部已验证 Alpha101：

```python
all_alpha101 = compute_alpha101(data)  # 当前为 82 个有上游表达式的项目
```

计算全部默认 Alpha158：

```python
all_alpha158 = compute_alpha158(data)  # 当前固定配置为 174 项
```

JKP 财务适配器需要显式的 point-in-time 标志，缺字段时会抛出 `MissingInputsError`，不会生成伪值。

### 4.4 训练/测试切分

```python
from quant_lab.evaluation import time_split
from quant_lab.training import make_dataset, fit_linear_ridge

dates = close.index
train_dates, test_dates = time_split(dates, train_ratio=0.7)

# 防止训练集末尾的 forward return 跨越切分日
horizon = 5
train_dates = train_dates[:-horizon]

x_train, y_train = make_dataset(factors, future, train_dates)
x_test, y_test = make_dataset(factors, future, test_dates)

model = fit_linear_ridge(x_train, y_train, alpha=1.0)
predictions = model.predict(x_test)
```

`make_dataset()` 会在每个交易日内对因子做截面标准化，并删除缺少目标或因子的样本；不会把缺失因子填成 0。

如果安装了 `scikit-learn`，`run_research()` 在样本足够时会使用 Ridge；否则使用训练期 IC 为正的因子加权合成。

## 5. 回测执行语义

### 5.1 信号与成交时间

默认流程：

```text
T 日收盘后计算信号
→ T+1 交易日读取执行价
→ 按目标组合交易
→ 按当日收盘价估值
```

默认 `execution_price: open`，即 T+1 开盘成交。也可以在 `configs/default.yaml` 改为 `close`，表示下一交易日收盘成交。

不要把 T 日收盘价同时当作信号计算价和成交价；当前回测不会这样成交。

### 5.2 目标仓位与停牌

- 每个调仓信号产生完整目标列表；
- 目标股数在该股票首次可交易时按当时价格和费用估算并固定；
- 停牌或缺少执行价的订单保留，不会把其资金自动转配给其他股票；
- 已达到目标数量的持仓不会因其他股票继续停牌而被误卖；
- 新的调仓信号会重置目标数量和卖出复核状态；
- 不在新目标中的旧持仓会卖出，A 股允许一次性卖出剩余零股。

该模型仍不判断涨跌停是否可成交，也不模拟订单排队和市场冲击。

### 5.3 费用配置

见 `configs/default.yaml`：

```yaml
backtest:
  initial_cash: 1000000
  commission_rate: 0.0003
  min_commission: 5.0
  stamp_tax_rate: 0.0005
  transfer_fee_rate: 0.00001
  slippage_bps: 5.0
  lot_size: 100
  execution_price: open
  t_plus_one: true
```

当前 `t_plus_one` 是配置约定；模型在调仓和目标配额框架下运行，不支持日内回转交易。

## 6. 输出文件

一次完整 `run_research()` 会生成：

| 文件 | 内容 |
|---|---|
| `ic_summary.csv` | 全样本因子 IC 汇总 |
| `ic_daily.csv` | 每个因子逐日 IC |
| `factor_coverage.csv` | 非空观测数、覆盖比例、IC 天数、真实数据状态 |
| `equity.csv` | 日期、NAV、收益、现金、市值、暴露、换手、费用、持仓数 |
| `holdings.csv` | 每日持股数量、收盘价和市值 |
| `trades.csv` | 日期、代码、买卖方向、股数、成交价、金额、费用 |
| `run_metadata.json` | 数据区间、训练/测试区间、标签边界、参数、指标、来源版本 |

`metrics` 的主要指标：

- `total_return`：区间累计收益；
- `annual_return`：年化收益；
- `annual_volatility`：年化波动；
- `sharpe`：年化收益 / 年化波动；
- `max_drawdown`：最大回撤；
- `win_rate`：盈利交易日比例；
- `days`：有效收益天数。

CLI 研究报告中的主 `metrics` 默认使用具有完整 forward label 的测试信号区间；`metrics_full_period` 同时保留完整净值区间的指标。二者不要混用。

## 7. 运行旧多因子系统

旧入口仍保留：

```powershell
python multi_factor_strategy.py --help
```

其实现已移至 `strategies/legacy/multi_factor_strategy.py`。它包含早期 XGBoost/基本面逻辑，但与本文的新面板回测不是同一套收益口径。新的对比研究优先使用 `run_research()` 或上述通用组件，避免两套回测结果无法直接比较。

## 8. 验证与排错

运行离线测试：

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q
python scripts/check_repository.py
```

常见问题：

| 现象 | 检查方向 |
|---|---|
| `not enough local data` | 数据目录、文件命名、请求区间内是否至少有 80 个交易日 |
| 大量因子为空 | 检查 `amount/turnover/outstanding_share` 是否缺失，以及股票历史长度 |
| `MissingInputsError` | 按异常中的字段名补齐数据，不要用 0 或全行业默认值替代 |
| IC 天数很少 | 截面股票数是否过少；`min_samples` 是否高于实际有效股票数 |
| 没有持仓 | 训练期没有正 IC 因子、Ridge 样本不足，或信号日期已没有完整 forward label |
| 停牌后长期未成交 | 检查 open/close 是否缺失；恢复交易后订单会继续等待 |
| 结果存在幸存者偏差 | 当前 HS300 清单是现有成分快照，不是历史 point-in-time 成分 |

## 9. 后续建议

若需要频繁做批量因子实验，下一步可增加统一 YAML 配置，将因子名称、参数、方向、预处理、训练窗口、调仓周期和费用集中声明，并支持多组参数的批量运行与结果索引。当前先通过 Python API 或 `run_research()` 组合即可。

历史回测结果仅用于研究，不构成投资建议。
