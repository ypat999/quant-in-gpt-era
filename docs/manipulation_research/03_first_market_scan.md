# 阶段三：首轮全市场日线行为扫描（v1）

## 用户目标

不把已处罚庄股和普通热门股、题材股完全切割，因为未被处罚不代表没有类似行为。要求根据已提取特征扫描本地 A 股，判断阶段，并优先展示可能将要大幅拉升的标的。

## 扫描截面与股票池

- 数据截止：2026-12-11 收盘。
- 本地行情：`D:\work\quant\stock_data\csv\daily_*.csv`。
- 匹配 5,490 只沪深主板、创业板、科创板股票；不含北交所、B 股、基金和可转债。
- 4,852 只通过数据、流动性和历史长度门槛；4,768 只进入非 ST 主排名。
- 门槛包括至少 120 个有效交易日、20 日成交额中位数不低于 2,000 万元、股价不低于 1.5 元、行情未长期停滞等。

本地价格为未复权数据；重点候选另用 BaoStock 前复权行情核验。名称和行业来自 2026-12-04 附近快照，历史 ST 状态未完整重建。

## 评分与阶段

### 行为分数

- `activity`：相对此前 60 日的 20 日/5 日成交额和换手放大为主，绝对换手仅占小权重。
- `markup`：20 日超额、最大涨幅、收盘位置、大涨天数、上涨日占比和 MA20 斜率。
- `churn`：高成交但净推进小、停滞日、反转日和低路径效率；不是对倒识别。
- `support`：下跌日收盘位置、下影线、整体收盘位置、波动/量能收敛；不是吸筹证明。
- `distribution`：波动、上影线、近 5 日弱收盘、下跌日成交占比、放量和放量下跌。
- `trace_score`：45% markup + 35% activity + 20% churn。

### 阶段

- A：启动前蓄势观察；
- B：初段启动观察；
- C：趋势中段/强势延续；
- H：短线加速/过热；
- D：高位分歧/派发风险；
- E：退潮/破位；
- F：无清晰阶段；
- X：未纳入排名。

“即将大幅拉升”被改写成更可检验的观察条件：放量、转强、未过度延伸、能守住 MA20/平台/支撑，而不是预测必然上涨。

## v1 结果

主排名阶段数量：

| 阶段 | 数量 |
|---|---:|
| A 蓄势 | 318 |
| B 初段 | 216 |
| C 中段 | 31 |
| H 加速/过热 | 197 |
| D 高位分歧 | 125 |
| E 退潮/破位 | 906 |
| F 无清晰特征 | 2,975 |

另有 638 只未纳入主排名或存在数据/ST 等限制。

- 高弹性观察池 73 只；
- 核心观察池 41 只，其中 B 初段 31 只、A 蓄势 10 只；
- 历史组合条件在全市场命中 240 只，非 ST 主样本 232 只，说明该形态并不稀缺。

v1 展示的初段代表包括联合动力、美亚光电、洽洽食品、森麒麟、巴比食品、德尔玛、华帝股份、马应龙、海容冷链等；蓄势再点火包括永兴股份、今天国际、常友科技、好想你等。

这些只是**固定规则下的研究复核顺序**，不是买入建议或上涨概率排名。

## 重要数据教训

1. 初版绝对成交额权重过高，导致贵州茅台、银行等大市值公司因成交规模得到高分；随后改为相对自身放量为主。
2. 本地数据存在周末重复行。例如 301618 的 2026-11-28 行与 11-27 完全重复，且缺少股本字段，会虚增交易日。
3. 仅用“倒数第 20 行”计算收益会受缺行、停牌和重复行影响。改为按沪深 300 实际交易日历定位 5/20/60 日基准，并记录目标基准日和实际基准日。
4. 一次 `--rescore` 误用了日历修正前的 `scan_all.csv`，导致旧窗口特征被重新评分。之后新增 `features_raw.csv`，但在修改清洗逻辑后仍必须完整重算，不能盲目复用旧特征。
5. 688801 是 2026 年 9 月上市新股，只有 61 行，曾因缺少 `vol60` 触发异常；已改为明确标记“历史不足”，最终 5,490 行全部保留在审计结果中。
6. 无网络重导曾遗漏合并前复权列；随后令脚本自动读取已有 `candidate_qfq_verification.csv`，保证离线重导也保留复权收益。

最终断言包括：5,490 个代码唯一、核心池均为 A/B 且非 ST、收益和回撤满足核心规则、无严重复权冲突、41 只核心股票均有前复权收益。

## 产物

- `artifacts/manipulation_recent_scan/scan_all.csv`
- `artifacts/manipulation_recent_scan/stage_watchlist.csv`
- `artifacts/manipulation_recent_scan/elastic_watchlist.csv`
- `artifacts/manipulation_recent_scan/core_watchlist.csv`
- `artifacts/manipulation_recent_scan/review_top.csv`
- `artifacts/manipulation_recent_scan/scan_summary.json`
- `artifacts/manipulation_recent_scan/features_raw.csv`
- `artifacts/manipulation_recent_scan/candidate_qfq_verification.csv`
- v1 归档：`artifacts/manipulation_recent_scan/v1_20261211/`
- 当前脚本：`scripts/manipulation_recent_scan.py`

## 复现

```powershell
$python='C:\Users\ypat\AppData\Local\Temp\quant-lab-venv\Scripts\python.exe'
& $python scripts/manipulation_recent_scan.py --verify --verify-limit 600
```

已有可信 `features_raw.csv` 且清洗逻辑未变时，可用 `--from-features` 重建评分和输出；修改行情清洗或窗口定义后不得复用旧特征。
