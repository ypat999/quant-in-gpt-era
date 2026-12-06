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

它不是期货/期权撮合器，也不是 Backtrader 的通用替代品。多空分组、组合优化、涨跌停排队和市场冲击模型仍需另行扩展；`portfolio_research` 另提供规模与行业/规模中性化研究，但不等同于通用 CLI 已支持任意行业因子。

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
| `--factor-set SETS` | `legacy`、`a_share50`、`a_share50_dedup095`、`a_share50_dedup090` 或 `all`，逗号分隔；默认 `legacy` |
| `--a-share50` | 在默认因子集上追加首批 50 个 A 股研究候选因子 |
| `--output-dir PATH` | 结果目录；默认 `artifacts/latest_research` |
| `--data-dir PATH` | 临时覆盖本地 CSV 数据目录 |

不指定 `--codes`、`--stock-list` 时，默认读取根目录的 `hs300_stocks.txt`。

### 当前 CLI 的因子范围

默认 `--factor-set legacy` 会：

1. 按 `--alpha101` / `--max-alpha101` 计算 Alpha101；
2. 逐项尝试可由本地 OHLCV/成交额支持的 JKP 量价因子；
3. 计算固定的 14 个 Alpha158 代表项：`KMID`、`KLEN`、`ROC5`、`ROC20`、`MA5`、`MA20`、`STD20`、`RSV20`、`CORR20`、`CORD20`、`CNTP20`、`SUMP20`、`VMA20`、`VSTD20`。

使用 `--factor-set a_share50` 可只计算首批 50 个 A 股研究候选，使用 `--factor-set all` 可同时运行旧因子和新因子。50 项的完整名称、公式、来源和研究依据见 [a_share_50.csv](../catalog/a_share_50.csv) 与 [a_share_sources.json](../catalog/a_share_sources.json)。这些是**待检验候选**，不是已保证适用于当前市场的有效因子；其中 6 个非流动性/成交额集中度/资金流因子需要 `amount`。

因此，CLI 还不是任意 YAML 因子清单执行器。需要自由组合全部 Alpha158、JKP 或自定义因子时，使用下面的 Python API。

#### 高相关去冗余池

原始 50 项不删除，另提供两个显式研究池：

| 因子集 | 新因子 | 额外旧代表 | 说明 |
|---|---:|---|---|
| `a_share50_dedup095` | 46 | `CORD20`、`rmax5_21d` | 处理 4 组 `mean_abs_spearman>=0.95` 的近重复关系；合计 48 个计算面板 |
| `a_share50_dedup090` | 44 | `CORD20`、`rmax1_21d`、`rvol_21d`、`ami_126d` | 额外合并 0.90 以上的波动、非流动性连锁簇；合计 48 个计算面板 |

```powershell
$env:PYTHONPATH = "src"
python -m quant_lab.cli research --stock-list hs300_stocks.txt --limit 30 `
  --factor-set a_share50_dedup095 --max-alpha101 0 `
  --start 2018-01-01 --output-dir artifacts/dedup095_research
```

被移除的只是该池中的重复入口。新旧混合簇保留一个旧因子作为规范代表，旧候选之间按开发期 `|HAC t|`、`|IC|`、覆盖率和结构优先级选择；new-new 簇使用同一开发期规则。**2025 年后的 OOS 表现和分级不参与代表选择。** 具体成员、相关边和选择原因见 [a_share_dedup_summary.json](../catalog/a_share_dedup_summary.json)、[095 池](../catalog/a_share_dedup_095.csv) 和 [090 池](../catalog/a_share_dedup_090.csv)。

去冗余基于 200 只股票、108 个月末截面的平均绝对 Spearman（覆盖至 2026-12，含 OOS 期），不是全市场逐日相关，也不等于正交化。它只降低信息重叠，不保证增量收益；0.90 池尤其可能损失仍有细微差异的信息。旧因子相关对照只覆盖固定的 53 个可运行面板，未覆盖的旧因子不能视为已证明无关。

从已有实证结果重建池：

```powershell
python -m quant_lab.cli dedup `
  --from-artifacts artifacts/a_share50_full_20261205_v2
```

旧代表的开发期统计保存在 [a_share_legacy_dev_stats.csv](../catalog/a_share_legacy_dev_stats.csv)。

#### 严格开发期池（strict095/strict090）

full 池用于保留此前研究口径；严格池的**因子值、相关簇、IC 信号日和覆盖率**只使用 **2024-12-23 及以前**的数据。为完成最后几个 T+6 开发标签，open 价格可延续到 **2024-12-31**，但绝不读取 2025 年价格；2025 年后的表现和分级不参与排序：

```powershell
$env:PYTHONPATH = "src"
python -m quant_lab.strict_dedup `
  --output-dir artifacts/strict_dedup_dev --catalog-dir catalog
# 已有上述开发期审计文件时，只重建目录：
python -m quant_lab.cli dedup --pool-mode strict `
  --from-artifacts artifacts/strict_dedup_dev
```

产物为 [a_share_strict_dedup_095.csv](../catalog/a_share_strict_dedup_095.csv)、[a_share_strict_dedup_090.csv](../catalog/a_share_strict_dedup_090.csv) 和 [严格池摘要](../catalog/a_share_strict_dedup_summary.json)。`artifacts/strict_dedup_dev/` 中的 `correlation_pairs_dev.csv`、`development_new_stats.csv`、`development_legacy_stats.csv`、`development_factor_coverage.csv` 与 `correlation_metadata.json` 是排序审计依据，不提交 Git。严格池仍只覆盖 200 只等距抽样股票和月末截面，不等于全市场正交化，也不保证 OOS 有效。

### 规模/行业中性化与扣费组合对比

`quant_lab.portfolio_research` 对 095/090 池统一比较原始/规模中性、IC/Ridge 和 Top20/Top50。规模使用可审计的近似口径：

```text
估算流通市值 = (amount / volume) * outstanding_share
log_float_mcap = log(估算流通市值)
```

这里使用 `amount/volume` 的未复权成交均价，避免把前复权收盘价与未复权成交额混用。`outstanding_share` 可能由成交量/换手率反推，因此它不是精确自由流通市值。

行业数据使用 BaoStock 0.9.4 的历史证监会（CSRC）分类季度快照，原始文件只放在 `artifacts/industry/`，不提交 Git。下载器是可选依赖，离线回测本身不需要 BaoStock：

```powershell
python -m pip install "baostock==0.9.4"
$env:PYTHONPATH = "src"
python scripts/fetch_industry_history.py `
  --start-year 2018 --end-date 2026-12-04 `
  --output-dir artifacts/industry
```

`updateDate=D` 的行业记录在 **D 之后的第一个交易日**才生效，D 当日不可用；季度之间向前填充，缺失行业进入显式 `UNKNOWN` 组，不使用当前行业回填历史。`industry_size` 在行业固定效应基础上估计一个共同的 log 市值 beta，再取残差。证监会门类/大类不等于申万行业，且 `updateDate` 是数据更新日期而非公司公告日；季度快照不能还原每行首次公开可见时间，若供应商后续修订同一 `updateDate` 的标签，仍可能产生修订回填，因此它不是完整意义上的公告级 PIT 数据库。

full 池的规模研究命令：

```powershell
python -m quant_lab.portfolio_research `
  --pool-mode full --thresholds 0.95 0.90 `
  --variants raw size --methods ic ridge --top-n 20 50 `
  --start 2018-01-01 --end 2026-12-04 `
  --min-samples 30 `
  --output-dir artifacts/portfolio_size_research
```

strict 池的 raw/size/industry_size 研究命令：

```powershell
python -m quant_lab.portfolio_research `
  --pool-mode strict --thresholds 0.95 0.90 `
  --variants raw size industry_size --methods ic ridge --top-n 20 50 `
  --start 2018-01-01 --end 2026-12-04 `
  --min-samples 30 `
  --industry-file artifacts/industry/industry_history_normalized.csv `
  --output-dir artifacts/portfolio_strict_industry_research
```

研究约束：

- 原始和中性变体使用相同的有效因子、log 市值和正成交量股票域；
- `size` 逐日以 `alpha + beta * log_float_mcap` 回归取残差；`industry_size` 使用行业固定效应加共同 log 市值 beta。两者随后都做 MAD winsorize 和截面 zscore；
- IC 权重和 Ridge 只使用截至 **2024-12-23（含当日信号）**的开发样本，T+1 至 T+6 开盘标签最晚可在 2024-12-31 完成；2025 年以来只用于样本外评价，不重新训练或调参；
- IC 权重为开发期 ICIR 归一化，Ridge 使用固定 L2=1.0 和完整案例，不根据 OOS 调参；
- 所有场景统一 5 日调仓、T+1 开盘、佣金/印花税/过户费和 5bps 滑点；
- 全可用股票基准为上一交易日有收盘价且成交量为正的股票等权 close-to-close 收益，范围宽于策略的因子/市值公共域，不是官方沪深 300 全收益指数；`annual_excess_all_tradable_equal_weight` 和 `information_ratio_vs_all_tradable` 均按 2025 年以来窗口计算；
- 同域基准逐日使用**上一交易日**有有限合成信号、log 市值和正成交量的股票集合，当日 close-to-close 等权，空域收益记 0；对应 `annual_excess_same_domain_equal_weight` 与 `information_ratio_same_domain`。它减少了股票域差异，但不是扣费、T+1 开盘成交的可复制组合，也不是官方指数；
- 输出 `portfolio_summary.csv`、`training_summary.csv`、逐场景 `equity_*.csv`/`trades_*.csv`、`benchmark_same_domain_*.csv`、`data_audit.json` 和 `run_metadata.json`。

此前 full 池的 16 场景为 2 阈值 × 2 处理 × 2 模型 × 2 持仓数；strict 行业轮为 2 阈值 × 3 处理 × 2 模型 × 2 持仓数，共 24 场景。2026-12-06 全市场运行（5,976 只有效股票）的 24 个场景全部完成，Ridge 训练观测均为 6,434,118，最小平均持仓 19.87；行业有效股票日覆盖率为 **94.56%**，其余进入 `UNKNOWN`。同域基准 2025 年以来年化约 9.35%–9.38%。所有场景都会保留，不根据 OOS 收益事后只展示最优组合。结果仍未消除 ST、退市、生存者偏差和涨跌停排队/冲击成本限制；行业中性也不等于消除所有风格暴露。

**full 池的样本信息限制**：full 095/090 池的相关估计使用了截至 2026-12 的月末截面，包含 OOS 期的无监督相关信息；IC/Ridge 权重虽只在开发期训练，但“保留哪个因子”并非严格只用开发期决定。strict095/strict090 已改用开发期相关、IC/HAC 和覆盖率，但仍是在同一研究数据集上做过因子挖掘后的选择，不能把 2025 年后的表现视为完全独立、从未参与研究的实盘证据。

### 独立的 50 因子实证入口

`research` 子命令面向训练合成与多头回测；若需要逐因子的开发/近期样本外 IC、HAC 显著性、BH 多重检验、分层和冗余报告，使用：

```powershell
$env:PYTHONPATH = "src"
python -m quant_lab.a_share_research `
  --start 2018-01-01 `
  --min-samples 30 `
  --corr-codes 200 `
  --output-dir artifacts/a_share50_research
```

该命令默认扫描本地全部符合股票代码规则的 `daily_*.csv`，只读行情、不更新数据；也可用 `--stock-list PATH` 或 `--codes 600519 000001` 限定范围。`--limit N` 只用于小样本调试，不能把前 N 只股票的结果称为全市场结论。

统计口径：

- 标签为 **T+1 开盘至 T+1+h 开盘**，`h=1/5/20`；缺少入场/出场开盘价或对应成交量为 0 时不假设成交；涨跌停排队与冲击成本仍未建模；
- 开发区间截至 **2024-12-31**，近期样本外从 **2025-01-01** 开始；开发期末端跨期标签按 horizon 剔除；
- 方向只取开发区间、主 horizon=5 的 IC 符号，样本外不重新选号；开发区间 `|HAC t|<1` 标为 `direction_unstable`；
- HAC 使用 Bartlett/Newey-West 权重，lag 等于 horizon；BH 在每个 `horizon × period` 家族内对 50 个因子校正；
- 五组收益是每 5 个信号日抽样的**毛收益诊断**，未扣费用；Q5-Q1 多空收益不等于可融券收益，多头超额也不等于已完成行业/市值中性化。涨跌停次数、零收益比例等大量并列/离散因子若出现空组，会标记 `quantile_applicable=false`，其 Q5-Q1 为 `NaN`，不能当作已通过分层单调性检验；
- 相关性在 `--corr-codes` 指定的等距抽样股票和月末截面上计算，`high_redundancy` 比较全部新旧候选，`high_old_redundancy` 和 `nearest_old_*` 只比较抽样的旧因子子集；`abs(平均 Spearman rho)>=0.95` 标为高冗余。高相关意味着同源或信息重叠，**不能把 50 个候选视为 50 个独立 Alpha**；
- 结果分级为 `pass_oos`、`dev_only`、`failed`、`direction_unstable`、`oos_reversal` 或 `insufficient_data`，数量合计为 50。

输出包括 `data_audit.json`、`factor_catalog.csv`、`ic_summary.csv`、`ic_daily.csv`、`subperiod_summary.csv`、`quantile_returns.csv`、`quantile_daily.csv`、`factor_coverage.csv`、`factor_grades.csv`、`correlation_redundancy.csv`、`factor_correlation_pairs.csv` 和 `run_metadata.json`。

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
from quant_lab.factors.a_share import compute_a_share_50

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

factors.update(
    compute_a_share_50(data, names=[
        "ash_overnight_reversal_5d", "ash_amihud_change20", "ash_beta60"
    ])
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

计算全部 50 个 A 股候选：

```python
from quant_lab.factors.a_share import compute_a_share_50, iter_a_share_factors

all_new = compute_a_share_50(data, strict=True)
# 大面板建议逐因子迭代，避免同时驻留 50 个 DataFrame：
for name, panel in iter_a_share_factors(data):
    ...
```

`strict=False` 时缺字段或单因子异常会跳过并发出警告；传入 `errors={}` 可收集逐因子错误。`strict=True` 会抛出异常。市场联动因子使用当前面板的等权平均收益作为基准，不是官方指数。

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
