# 操纵行为与近期扫描研究复盘

本目录按对话推进顺序记录研究成果，便于后续区分样本、方法、数据口径和结论边界。

1. [阶段一：传统量价、财务与多源因子研究](01_factor_research.md)
2. [阶段二：近五年操纵处罚案例量化](02_enforcement_case_study.md)
3. [阶段三：首轮全市场日线行为扫描 v1](03_first_market_scan.md)
4. [阶段四：拉升启动条件与消息背景核查](04_launch_conditions.md)
5. [阶段五：市场—行业—事件风险扫描 v2](05_context_aware_scan_v2.md)

## 一句话主线

传统因子能提供风险状态信息，但不能稳定识别翻倍股；处罚案例显示操纵没有统一的消息启动条件，资金/筹码、股价诉求、市场窗口、信息配合和交易点火需要分开；近期扫描因此从单纯量价评分升级为“交易阶段＋市场行业共振＋公告新鲜度＋资本运作/风险背景”，但仍不能据此认定操纵或预测拉升。

## 最重要的共同约束

- 处罚日、官方操纵期、公告发布时间和实时可观察时点必须分开。
- 官方操纵起点和后续调查结论不能作为当时已知特征。
- 对照股不等于未被操纵，未命中公告关键词不等于没有消息。
- 日线相似性不能证明对倒、合谋、内幕或操纵。
- 全市场评分不是上涨概率；病例—对照结果不能换算 Precision 或误报率。
- 修改行情清洗或窗口定义后必须重算特征，不能复用旧快照。
- 所有候选只用于研究复核，不构成投资建议。

## 当前有效版本

截至 2026-12-11 收盘，使用 **v2 市场—行业—事件风险版**：

- 结果：`artifacts/manipulation_recent_scan/review_top.csv`
- 全量：`artifacts/manipulation_recent_scan/scan_all.csv`
- 差异：`artifacts/manipulation_recent_scan/v1_v2_changes.csv`
- 摘要：`artifacts/manipulation_recent_scan/scan_summary.json`

v1 的脚本、核心名单和全市场快照归档于：

`artifacts/manipulation_recent_scan/v1_20261211/`
