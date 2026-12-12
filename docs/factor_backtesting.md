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
| `--factor-set SETS` | `legacy`、`a_share50`、`unusual50`、`a_share50_dedup095`、`a_share50_dedup090` 或 `all`，逗号分隔；默认 `legacy` |
| `--factors NAMES` | 跨 Alpha101/Alpha158/JKP/A 股50/unusual50 的显式名称，逗号分隔；指定后默认不再追加 legacy |
| `--external-data-dir PATH` | 已按交易日对齐的外部面板目录；加载 `panels/*.csv`、`manifest.json`、行业历史和业绩事件 |
| `--strict-pit` | 缺输入或阻断项直接失败；普通模式逐项记录原因并计算其余因子 |
| `--random-seed N` | 从本地 `daily_*.csv` 总体均匀抽取 `--limit` 只真实股票；不能与 `--codes/--stock-list` 同用 |
| `--a-share50` | 在默认因子集上追加首批 50 个 A 股研究候选因子 |
| `--output-dir PATH` | 结果目录；默认 `artifacts/latest_research` |
| `--data-dir PATH` | 临时覆盖本地 CSV 数据目录；这是全局参数，须放在 `research` 前 |

不指定 `--codes`、`--stock-list` 时，默认读取根目录的 `hs300_stocks.txt`。

### 当前 CLI 的因子范围

默认 `--factor-set legacy` 会：

1. 按 `--alpha101` / `--max-alpha101` 计算 Alpha101；
2. 逐项尝试可由本地 OHLCV/成交额支持的 JKP 量价因子；
3. 计算固定的 14 个 Alpha158 代表项：`KMID`、`KLEN`、`ROC5`、`ROC20`、`MA5`、`MA20`、`STD20`、`RSV20`、`CORR20`、`CORD20`、`CNTP20`、`SUMP20`、`VMA20`、`VSTD20`。

使用 `--factor-set a_share50` 可只计算首批 50 个 A 股研究候选，使用 `--factor-set all` 可同时运行旧因子和新因子。50 项的完整名称、公式、来源和研究依据见 [a_share_50.csv](../catalog/a_share_50.csv) 与 [a_share_sources.json](../catalog/a_share_sources.json)。这些是**待检验候选**，不是已保证适用于当前市场的有效因子；其中 6 个非流动性/成交额集中度/资金流因子需要 `amount`。

`--factors` 已支持跨族按名选择，但不是任意 YAML 因子执行器。Alpha101 现有 101 项运行时实现；其中 19 项额外需要行业或总市值，缺输入时会在 `factor_coverage.csv` 记录具体原因。JKP 目录中的 `implemented_daily_approximation` 是日线/本地市场代理，`adapter_ready` 仅表示公式适配器存在，仍需 PIT 财务字段，不能理解为真实数据已覆盖。`blocked_data` 保留展开后的字段级缺口。

`unusual50` 的 50 个名称都有计算分支，但分为纯行情、涨跌停/ST/上市参考、分钟/逐笔、股东/龙虎榜/大宗/内部人/两融/北向、PIT 财务、题材、公告、监管、期指和宏观等不同数据契约。只有输入面板实际存在时才计算；无事件导致分母为零、窗口不足或全 NaN 是正确语义，不会填 0。目录状态 `formula_implemented_data_dependent` 只表示公式已实现，不表示真实数据覆盖。

### 外部/PIT 面板构建

`quant_lab.data.build_external` 可为有界股票样本生成真实参考数据、公告日财务、指数收益和业绩预告/快报事件：

```powershell
$env:PYTHONPATH = "src"
python -m quant_lab.data.build_external `
  --codes 000001 600519 300750 `
  --start 2021-01-01 --end 2025-12-31 `
  --output-dir artifacts/external_sample `
  --reference --financials --announcements --market
```

- `--reference`：BaoStock 未复权日线、`isST`、换手率、上市年龄及按板块/ST 规则推断的涨跌停价。推断价只是研究近似，不是交易所公布的历史涨跌停板；IPO 初期、板块制度变更和四舍五入仍需独立审计。
- `--financials`：读取本地 `finance_<code>.csv` 摘要，以 BaoStock `query_profit_data` 的 `pubDate` 对齐，并从同一公告日股本生成 `total_share/market_cap` 与 `liqa_share/float_mcap`。原始日历缓存在 `raw/profit_calendar/`，相同年份范围可复用。**财务摘要数值可能是后续修订快照，pubDate 不等于完整原始公告版本；这不是严格 vintage PIT 数据库。**
- `--announcements`：仅业绩预告和业绩快报，不是完整重大公告库，也没有精确发布时刻。日期型事件按当日收盘后可用处理，在严格晚于日期的首个交易日之后计算事件特征。
- `--market`：默认下载沪深 300 价格指数收益作为本地 CAPM 市场代理，不是 JKP 的全市场市值加权超额收益，也不含股息和无风险利率。
- 面板在公告日/更新日之后的首个交易日生效；`point_in_time_flag` 仅对有公告日财务值的位置为 True。法定截止日模式 `--availability statutory_lag_approx` 只用于明确接受该近似的研究，严格 vintage 场景不应使用。

行业历史文件可复制到外部目录的 `industry_history_normalized.csv`，加载器按 `updateDate` 严格下一交易日对齐；它仍是 CSRC 粗粒度代理，不是 Alpha101 原始 GICS/BICS 层级。

完整字段依赖见 [factor_dependency_matrix.csv](../catalog/factor_dependency_matrix.csv) 与 [jkp_dependency_map.csv](../catalog/jkp_dependency_map.csv)。WRDS/Compustat/IBES、完整资产负债表/现金流量表、员工与研发、Level-2 逐笔、完整历史龙虎榜/席位网络、股东户数、内部人/大宗/解禁、两融与北向明细、监管事件原文、期指期限结构、宏观原始发布版本和政策文本，未取得合法历史面板前均保持阻断，不用随机事件或虚构财务值填充。`strategies_151.csv` 中 127 个期权、债券、外汇、商品、海外和跨资产策略不在股票多头引擎范围内。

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

#### 固定种子真实股票冒烟复现

`scripts/random_real_smoke.py` 从本地真实 `daily_*.csv` 总体中均匀抽样，不用随机行情填充因子。下列命令使用 24 只股票、2021–2025 年，覆盖本轮 19 个新增 Alpha101、23 个新增 JKP 参考/风险/季节项、12 个财务适配器及 `unusual50`：

```powershell
$env:PYTHONPATH = "src"
python scripts/random_real_smoke.py `
  --seeds 20261206 20261207 --n-stocks 24 `
  --start 2021-01-01 --end 2025-12-31 `
  --run-root artifacts/random_real_smoke
```

每个种子的代码列表、总体大小和区间写入 `run_metadata.json` 与 `summary_<tag>.json`；外部数据逐股审计写入 `external_seed<seed>/`。已有完整指标的种子在重跑时自动跳过，因此可用相同命令补跑失败样本。需要复用参考行情、公告和指数缓存、仅按最新 PIT 规则重建财务时，可加 `--rebuild-financial-only`；`--run-tag v3` 会输出到独立的 `research_v3_seed*` 和 `summary_v3.json`，避免覆盖旧证据。`factor_coverage.csv` 的 `observations > 0` 才表示该样本有真实非空值；没有 `skip_reason` 但 `observations = 0` 通常是历史窗口不足或事件过稀，不能计为“真实数据已覆盖”。

2026-12-06 审查修复后的最终代码以 `--run-tag v3 --rebuild-financial-only` 重跑两个固定种子，均完成端到端验证：每种子 24 只请求股票、本地面板实际载入分别为 24/23 列，区间 2021-01-04 至 2025-12-31，测试信号 358 日、有效指标 357 日。两个样本均返回 59 个因子面板（含全空窗口）、45 个字段级阻断，均有 52 个因子存在真实非空观测、46 个产生至少一个有效 IC、45 个 IC 日不少于 20。交易/持仓为 501/427 笔、最多 5 只，现金非负、权益无 NaN、交易股数均为 100 股整数倍，六项核心指标均有限。结果在 `artifacts/random_real_smoke/research_v3_seed20261206/` 与 `research_v3_seed20261207/`，汇总为 `summary_v3.json`、`coverage_summary_v3_both.json` 和 `data_coverage_summary.json`。

每种子有 22 只取得 BaoStock 未复权参考数据；北交所 `920*` 查询被接口以“未标识 sh 或 sz”拒绝，`002220` 无未复权行，错误保留在参考/公告审计中，本地真实日线仍可使用，但外部参考字段不能视为已覆盖。首/次样本分别下载 153/174 条业绩预告或快报事件，21 只股票有事件；两个公告前因子分别有 97/127 和 89/117 个观测，因截面过稀没有有效 IC 日。

这些运行只验证下载、PIT 合并、因子、IC、训练、T+1 开盘、费用和输出链路。样本很小且包含上市较晚的股票，最终两个样本的 `beta_60m` 分别有 8,662/8,657 个观测；2–20 年官方滞后的季节项在两个五年样本中均因历史不足为空，属于验收约定的“历史窗口不足可如实为空”，不是因子计算失败。不得据此比较因子优劣、调整 strict095/090，或把收益和 Sharpe（最终首/次测试期约 1.79/1.70）解释为 alpha 有效性。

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

### 主题组合与长周期实验

`scripts/theme_factor_backtest.py` 对 11 个流行主题、43 个固定代表标的分别运行 ETF/股票因子池；`scripts/long_cycle_factor_backtest.py` 使用同一标的池，将区间改为 2018–2021 训练、2022–2026 测试，并增加训练标签净化、日频/5 日频、双倍成本、年度收益和 MA200 状态检查。

```powershell
$env:PYTHONPATH = "src"
python scripts/theme_factor_backtest.py
python scripts/build_theme_report.py
python scripts/long_cycle_factor_backtest.py --output-dir artifacts/theme_factor_4y
python scripts/build_long_cycle_report.py
```

长周期实验中，ETF/股票分别有 318/380 个因子存在覆盖，309/365 个满足训练 IC 天数门槛；训练 IC 正负各取 30 个进入组合模拟，再按训练收益选 Top10 与前五等权组合。结果保存在 `artifacts/theme_factor_4y/long_cycle_summary.csv`、`annual_returns.csv`、`latest_watchlist.csv` 和 `report/long_cycle_report.html`。

主要观察：训练高收益主要集中于 2019–2021 牛市，未在 2022–2026 普遍延续；每日调仓和双倍成本显著降低收益。ETF 正榜五因子组合在 MA200 过滤后测试表现改善，但这只是单一预设规则的历史检验，不是最优参数或样本外保证。测试期事后筛选出的 `CNTN10` 等候选必须在下一独立区间或 walk-forward 中继续验证，不能倒填为训练期已选因子。

固定代表标的不是历史完整 PIT 主题成分；部分 ETF 在 2018 年后才上市，早期行业/财务覆盖不完整。最新观察清单按各资产自身最后有效交易日生成，ETF 与股票日期可能不同；有效因子票数不足时不得把排名视为强信号。

市场状态切换实验使用 `scripts/regime_switch_backtest.py`：以沪深300的MA200、20日收益、20日波动和60日回撤定义 risk_on/range/risk_off，波动阈值只取训练期 q70；每个状态下的候选组合也只按训练期表现映射，2022–2026 冻结测试。结果保存在 `artifacts/regime_switch/regime_summary.csv`、`regime_mapping.json`、`latest_regime.csv` 和 `regime_report.html`。ETF 状态切换在测试期优于固定组合且双倍成本后仍为正；股票状态切换未改善。状态分组训练收益是选择评分，不是独立扣费组合净值，候选单因子搜索也有多重比较偏差，不能据此直接实盘。

### ETF 滚动多因子预测基线

为避免继续从数百个因子中按训练/测试收益挑选组合，`quant_lab.etf_model` 固定使用 20/60/120 日动量、跳过最近 5 日的 5–20 日动量、20 日均线偏离、20 日波动、20 日振幅和成交额变化 8 个特征，在每个截面上转为百分位，并用 Ridge 预测相对同池 ETF 的下一期收益。`scripts/etf_walk_forward.py` 按年度扩展窗口滚动训练，2022–2026 依次样本外预测；训练标签必须在验证年度开始前结束，避免跨年持有期泄漏。

```powershell
$env:PYTHONPATH = "src"
python scripts/etf_walk_forward.py --end 2026-12-04
python scripts/build_etf_model_report.py
```

信号为每周最后一个实际交易日收盘，下一交易日开盘执行；标签为本次信号后首个开盘到下一信号后首个开盘的收益，节假日不会破坏持有期定义。风险状态只在信号日收盘确定，仓位在次日开盘执行；`risk_on/range/risk_off` 的预设总仓位为 100%/60%/30%，不是指数次日涨跌预测，也不是测试期优化出的比例。`LongOnlyBacktest.run()` 现在支持显式 `signal_dates` 和信号日 `exposure`，并修复了零仓位目标被误判为未完成订单的问题。

2022–2026 基线结果：周频 Rank IC 均值约 0.003、ICIR 约 0.009，Top5 每周相对ETF池平均超额约 0.024%；满仓账户累计 −6.7%、Sharpe −0.06、最大回撤 43.7%，风险控仓账户累计 +5.9%、Sharpe 0.07、最大回撤 32.1%，双倍成本满仓账户为 −24.8%（最低佣金也同步加倍）。因此该版本**未达到可靠预测或实盘门槛**，不能因风险控仓降低回撤就宣称 alpha 有效。年度 IC 与收益、模型系数、逐周预测和交易明细均保存在 `artifacts/etf_walk_forward/`，HTML 报告为 `etf_model_report.html`，最新观察名单为 `latest_targets.csv`。

本地基金历史存在大量重复行和未复权份额折算缺口；加载时按日期去重，模型另将开盘/前收偏离超过 25% 的事件近似视为份额事件并调整此前 OHLC，事件写入 `data_event_audit.csv`。该比率不是官方复权因子，也不含完整分红再投资收益；正式使用前必须核对基金公告。当前 25 只 ETF/LOF 仍是固定主题代表而非历史 PIT 全市场池，存在主题选择、上市时间和幸存者偏差。ETF/LOF 费用、涨跌停与溢价约束也仍需按品种细化。不得根据本轮测试结果再次回头调整特征或风险比例并称为独立样本外验证。

### 全因子百科与扩大组合实验

`catalog/factor_encyclopedia.csv` 覆盖注册表全部 **528 个唯一因子**，保留公式、来源、输入、主题和目录状态，并逐项追加：`scenario`（适用场景）、`suitable_regimes`（适合的市场状态）、`profit_logic`（潜在收益与亏损机制）、`failure_modes`（失效环境）、`recommended_use`（研究用法）、`etf_prior`（ETF 适用性）、`information_source`、`data_moat`（信息/数据壁垒）和 `novelty_note`（新颖性与同质化提示）。这些是研究假设，不是已验证盈亏或目标收益率。`scripts/build_factor_encyclopedia.py` 生成可按关键词、因子族、主题、用途、ETF 适用性和运行状态筛选的 `factor_encyclopedia.html`；本次 ETF 实测覆盖与 IC 在 `artifacts/etf_full_factors/factor_encyclopedia.csv`。

```powershell
$env:PYTHONPATH = "src"
python scripts/etf_full_factor_research.py --end 2026-12-04
python scripts/build_factor_encyclopedia.py
python scripts/build_etf_full_factor_report.py
```

全量实验尝试 431 个有计算入口的因子，最终 **353 个产出面板、78 个因缺少输入而失败**；另有 97 个 JKP 注册项处于 `blocked_data`，不会伪造。78 个运行错误在表达式引擎修复后全部为 `MissingInputsError`，主要缺行业/市值、PIT 财务、涨跌停参考、公告、股东或高频数据。按分析区间覆盖≥2%、至少40个有效横截面日的宽松门槛，345 个因子可进入后续统计；这不等于有效或低相关。

年度组合在每个训练窗口内按周频 Rank IC 的方向和 `|IC|×√周数` 评分，至少40个有效周且 |IC|≥0.005；单族最多20个，训练周截面 rank 相关绝对值≥0.95 去重，最多60个。`ensemble` 使用前30个等权方向集成，`ridge60` 使用最多60个 Ridge；缺失 rank 只在至少1/3因子有效时以中性0处理。2022–2026 完整修复版结果：30因子集成满仓累计 **+12.3%**、Sharpe 0.11、最大回撤35.0%，风险控仓 **+16.8%**、Sharpe 0.21、回撤28.9%，双倍成本 **−9.0%**；60因子 Ridge **+2.9%**、Sharpe 0.03。2022/2023/2024/2025/2026 集成满仓收益约 −1.4%/−13.6%/−6.0%/+31.2%/+6.9%，2025年贡献突出且年度 IC 不稳。

**关键警示：**首次运行因17个 Alpha101 表达式类型/除零错误未修复，候选集不同，曾得到较好的累计收益；修复后这些因子进入训练排序，最终结果明显回落。这说明从数百个因子中按训练 IC 选60个仍有显著选择不稳定和多重比较风险，不能将任一版本的较好结果当成稳健 alpha。测试期描述 IC 仅用于百科的本次数据审计，不参与年度选择；但历史测试区间已被多轮实验查看，也不是全新独立样本。下一步应冻结当前规则、扩大历史 PIT ETF 池并做前瞻纸面跟踪，而不是继续根据同一段测试结果调整因子数量、阈值或权重。

表达式引擎同步修复了可空 `pd.NA`/object 面板的数值规范化、布尔条件和除零行为，并增加回归测试；不改变公式含义或因子方向。`scripts/merge_etf_factor_cache.py` 仅用于将修复后重算的 Alpha101 合并到现有 NPZ 缓存，避免重复全量计算。

### 前沿论文追踪与机制测试

`catalog/priority_papers_2026.csv` 维护 10 项优先研究：A 股机器学习（Leippold/Wang/Zhou, JFE 2022）、A 股 MAX（Gao/Han/Xiong 2021）、波动管理（Wang/Li 2024）、因子动量（Ma/Liao/Jiang 2024）、A 股异常与残差动量（Jansen/Swinkels/Zhou 2021）、稳定换手动量（Zhang/Chen/Xu 2025）、TRA（KDD 2021）、DDG-DA（AAAI 2022）、MASTER（AAAI 2024）和 AlphaGen（KDD 2023）。每项含 DOI/原文、官方代码、数据需求、复现状态和限制。`scripts/paper_methods_backtest.py` 中的 `PAPERS` 另保留筛选队列，二者不应混为“已复现论文数量”。

```powershell
$env:PYTHONPATH = "src"
python scripts/paper_methods_backtest.py --universe etf
python scripts/paper_methods_backtest.py --universe stock --stock-size 500 --output-dir artifacts/paper_methods_hs
python scripts/build_paper_research_report.py
```

统一测试为周频信号、下一交易日开盘执行、ETF/股票分别最多5/20只、同一开盘到开盘标签和费用模型。股票样本是固定种子抽取的沪深普通股票（00/30/60/68开头），不是 PIT 全市场；保留至少250根历史记录且不要求最近更新，以避免主动删除停止更新的股票。仍缺少完整 ST、历史涨跌停、退市、行业/规模中性化和精确冲击成本。

首轮混合北交所/新三板及低价股的结果出现很高的 Amihud/MAX 收益；限定沪深普通股票、价格与成交额过滤并做近似缺口调整后显著回落。以修正版为准：Amihud 累计 +39.6%、Sharpe 0.33、最大回撤39.8%，低下行波动 +20.8%、Sharpe 0.25，MAX +11.7%、Sharpe 0.14，GBRT −11.6%；多数动量、残差动量和路径稳定性周频多头为负。MAX、GBRT 的周均 IC 仍为正，但 Top20 扣费组合兑现较差，不能把 IC 直接转换成可交易收益。

事件股剔除与双倍成本压力测试进一步显示：剔除三只待审计事件股后，Amihud 累计 +51.4%、Sharpe 0.41，并未依赖这三只股票；Amihud/低波动/MAX/GBRT 双倍成本累计分别约 +41.6%/+9.9%/−9.2%/−21.0%。因此 MAX 与 GBRT 的周频组合对成本敏感，低波动和非流动性更值得继续做容量、规模、行业与价格暴露检验；Amihud 的高收益仍不能直接解释为可捕获 alpha。

上述结果只是受论文启发的机制筛查，不是逐字复现，也不是独立样本外证据。论文原有的月频多空、风险模型、财务特征、收盘前成交、中性化和组合优化大多未复制；2022–2026 已被此前多轮实验查看。TRA、DDG-DA、MASTER 和 AlphaGen 尚未训练，HIST/LSR-IGRU/文本情感/分钟 RL 因 PIT 概念、文本、关系或分钟数据未就绪而暂缓。下一步先做事件股剔除、双倍成本、规模/行业/流动性中性化和同一基准的波动管理 overlay，再进入 Qlib 深度模型复现；禁止用测试集反复选择论文、因子或参数。

## 9. 后续建议

若需要频繁做批量因子实验，下一步可增加统一 YAML 配置，将因子名称、参数、方向、预处理、训练窗口、调仓周期和费用集中声明，并支持多组参数的批量运行与结果索引。当前先通过 Python API 或 `run_research()` 组合即可。

历史回测结果仅用于研究，不构成投资建议。
