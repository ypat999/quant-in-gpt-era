"""Chinese research metadata for the factor catalog.

The descriptions are hypotheses about data and return mechanisms, not evidence
that a factor has predictive power.  No network or catalog file is read here.
"""
from __future__ import annotations

import pandas as pd

DOC_FIELDS = [
    "scenario", "suitable_regimes", "profit_logic", "failure_modes",
    "recommended_use", "etf_prior", "information_source", "data_moat",
    "novelty_note",
]

_ETF = {
    "price": "优先尝试：流动性好的 ETF 通常具备日频 OHLCV，可先检验数据适配与横截面区分度；申赎、跟踪误差和成分调整会改变股票因子含义，不代表信号已有效。",
    "cautious": "谨慎尝试：ETF 可计算相应价量或状态指标，但基金份额、申赎、折溢价、跟踪误差和交易制度可能使股票结论改变，须用 ETF 自身数据重验。",
    "none": "不适用（缺数据）：ETF 本身没有适用的上市公司财务、股东或内部人记录；除非有合法的成分股映射与聚合数据，否则只用于股票研究。",
    "stock": "仅股票事件研究：该信号依赖股票事件、股东或龙虎榜席位，ETF 本身没有这些记录；若有合法成分股映射，可另构造成分事件暴露，不能直接套到 ETF 代码。",
    "micro": "不适用（缺数据）：普通 ETF 行情不含股票级逐笔、封单或龙虎榜分类，且 ETF 没有股票连板语义；即使有 ETF 自身盘口，也需重新定义。",
    "macro": "谨慎尝试：仅作为 ETF 的市场状态、择时或风险预算条件，不是天然的 ETF 个体截面因子；映射到行业或主题 ETF 需要合法指数成分与暴露数据。",
    "price_only": "不适用（缺数据）：ETF 的名义价格、上市年龄或基金规模不等同于上市公司股价、上市年限和市值；除非有合法成分股映射，否则不要套用股票解释。",
}

_SOURCE = {
    "public": "公开 OHLCV、成交额及可由其回溯计算的统计；只能使用信号时点已经完成的行情。",
    "academic": "公开学术特征或研究公式（如 JKP/Qlib/A 股研究目录）；须核对原始定义、窗口、方向和滞后约定。",
    "pit": "PIT 财务、股本、公告或事件数据库；必须保留实际公开时间、原始口径、修订记录和股票生存信息。",
    "event": "交易所公告、龙虎榜、股东、增减持或监管事件数据；需逐条保留首次公开时间与事件类型。",
    "alt": "合法历史分钟、逐笔、订单簿或订单分类数据；需核对时间戳、主动方规则、订单规模分桶及历史供应商口径。",
    "macro": "官方宏观、货币、信用、期货或政策数据；需使用当时已公布的 vintage、发布时间和合约/规则版本。",
    "reference": "交易所规则、历史涨跌停、停复牌、上市日期、指数或题材成分等 as-of 参考数据。",
}

_MOAT = {
    "public": "公开价量公式（低壁垒）",
    "academic": "学术公开特征（低至中）",
    "pit": "PIT财务或事件数据（中至高）",
    "event": "PIT财务或事件数据（中至高）",
    "alt": "另类与订单簿数据（高，若有合法历史）",
    "macro": "PIT财务或事件数据（中至高；宏观/政策 vintage 与发布时间需单独维护）",
    "reference": "PIT财务或事件数据（中至高；as-of 交易规则、成分和事件日历需单独维护）",
}


def _p(scenario, regimes, edge, loss, failure, use, etf="cautious", data="academic"):
    return {
        "scenario": scenario,
        "suitable_regimes": regimes,
        "profit_logic": f"研究中的收益来源是{edge}；可能亏损路径包括{loss}。",
        "failure_modes": failure,
        "recommended_use": use,
        "etf_prior": _ETF[etf],
        "_data": data,
    }


_PROFILES = {
    "momentum": _p(
        "趋势延续与相对强弱研究，涵盖多窗口收益、跳过近期月份的动量及残差动量。",
        "趋势较连续、信息逐步扩散、成交正常的环境；板块快速轮动时需降低信任。",
        "反应不足、信息扩散滞后和趋势跟随带来的延续",
        "趋势末端反转、动量崩盘、风格切换及高换手成本",
        "震荡或 V 型反转、政策与流动性冲击、连续涨跌停、停牌和退市样本缺失；长窗口还受行业风格与复权口径影响。",
        "先做市值、行业和波动控制，比较不同形成期与持有期，并测试跳过最近一周/一月、分批调仓和交易成本；残差动量须明确风险模型。",
    ),
    "reversal": _p(
        "短期超涨超跌后的修正，通常用于日、周或月度横截面反转研究。",
        "震荡市、流动性平稳且缺少重大公开消息的环境；应按波动和成交状态分层。",
        "过度反应修正以及向流动性提供者支付的反转补偿",
        "消息驱动的价格继续沿原方向运动、接下跌中的风险资产、反弹未能覆盖交易成本",
        "单边趋势、重大公告、政策冲击、连续涨跌停、流动性枯竭和退市风险；收盘价信号常无法按假设价格成交。",
        "区分收益反转与隔夜/日内结构，剔除不可交易样本，检查 T+1、涨跌停和次日开盘滑点，并与波动、流动性及规模因子去重。",
    ),
    "overnight": _p(
        "隔夜跳空、隔夜收益及其与日内收益的背离，研究开盘定价和隔夜风险补偿。",
        "隔夜信息较分散、外盘与政策事件平稳的时期；财报和宏观发布日应单独分组。",
        "隔夜信息消化、开盘流动性不足和情绪修正",
        "跳空由新信息直接重估并继续延续，或开盘竞价滑点吞噬预期价差",
        "除权除息处理错误、停牌、涨跌停、集合竞价不可成交、财报/政策密集发布及内外盘联动结构变化。",
        "统一开盘价、前收盘和复权口径，严格核对信号完成时点与最早成交时点；分别测试隔夜、日内及二者交互，不把隔夜收益当作可直接捕获的收益。",
    ),
    "volume": _p(
        "成交量/额变化、异常放量、量价相关、能量潮效率和买卖盘活跃程度。",
        "信息交易活跃、趋势需要成交确认的环境；指数调仓和季末窗口需单独识别。",
        "关注度、交易需求和信息融入速度变化，以及量价确认",
        "放量后价格反转、缩量趋势无法持续、量价关系被被动资金或份额变化扭曲",
        "停牌、零成交、涨跌停、拆股与送转、成交额单位不一致，以及 ETF 申赎和成分调整造成的放量。",
        "同时使用成交量与成交额并做截面标准化，剔除零成交和公司行动异常；与流动性、波动和动量做增量检验，避免把放量直接解释为资金流入。",
        data="public",
    ),
    "illiquidity": _p(
        "Amihud 非流动性、Kyle lambda、零成交、高低价价差、金额集中度和换手稳定性。",
        "股票间流动性分化或市场承压阶段；既用于预期收益研究，也用于执行成本与容量估计。",
        "流动性溢价、做市和价格冲击补偿",
        "压力时期流动性溢价转化为持续折价、无法平仓或冲击成本超过纸面信号",
        "流动性枯竭、停牌、涨跌停、零成交额、分母接近零和异常报价；ETF 的二级市场流动性还受做市与申赎影响。",
        "将信号同时用作 alpha、交易成本和可交易性过滤；检查缺失与零值区别，做滞后成交、冲击成本、容量和极端行情敏感性分析。",
    ),
    "volatility": _p(
        "已实现波动、下行/上行半方差、偏度、峰度、极端日收益、MAX 和真实波幅。",
        "按高低波动、牛熊和风险偏好分层研究；可用于风险控制、彩票偏好与尾部定价。",
        "风险补偿、尾部风险定价或对彩票型收益的过度偏好",
        "高波动继续单边运行、低波动股票出现尾部事故、极端收益反转或方向假设与实际排序相反",
        "极端事件、连续涨跌停、短窗样本不足、微盘股噪声、复权错误和收益厚尾；偏度/峰度在小样本中尤其不稳定。",
        "区分总波动、特质波动、下行风险和彩票型 MAX，先做行业/市值控制；不要把高波动直接等同于高预期收益，并进行 winsorize 与窗口敏感性检验。",
    ),
    "market": _p(
        "市场 beta、下行 beta、Dimson beta、协偏度、残差波动和指数相关性。",
        "市场趋势、下跌压力和风险偏好切换阶段；适合做状态依赖暴露与风险归因。",
        "系统性风险和下行风险暴露的补偿",
        "beta 估计误差、风格切换和危机中相关性趋同导致组合损失",
        "市场基准或无风险利率错误、短窗噪声、停牌与异步交易、结构突变；不同行业和 ETF 的 beta 会随成分变化。",
        "明确市场基准、收益频率和估计窗口，检查滞后项、最小样本和共线性；分别估计上涨/下跌状态，并用于中性化和风险预算而非孤立排序。",
    ),
    "path": _p(
        "趋势斜率、拟合优度、路径效率、回撤、距高低点、价格位置、创新高时间和方差比。",
        "单边趋势或平稳修复阶段；震荡市和频繁轮动时假突破较多。",
        "趋势延续、锚定效应、处置效应和价格位置引发的交易反馈",
        "假突破、趋势末端反转、V 型反转以及高换手造成的持续损耗",
        "震荡市、跳空、政策冲击、窗口不足和复权错误；最高价/最低价时间等参数可能对微调非常敏感。",
        "与动量、波动和流动性去重，测试多窗口、滞后一日成交和不同止损规则；将图形描述视为路径统计，不赋予未经验证的支撑/阻力因果。",
    ),
    "friction": _p(
        "收盘位置、涨跌停次数、零收益、真实波幅和按收益符号聚合的成交方向等交易摩擦代理。",
        "情绪活跃、板块轮动和流动性正常的阶段；制度变更与极端行情需分段。",
        "收盘供需、交易约束和短期订单失衡后的价格修正或延续",
        "封板后无法买入或卖出、次日跳空消化信号、把制度性约束误判为超额收益",
        "涨跌停、停牌、流动性枯竭、ST/板块规则变化、收盘价异常和指数调仓；日线无法恢复封单与成交队列。",
        "优先作为可交易性和风险过滤，其次才研究预测信息；使用未复权价格、历史板块与 ST 规则，核对实际可成交数量和 T+1 约束。",
        etf="none", data="reference",
    ),
    "limit_board": _p(
        "连板高度、炸板率、一字板、历史晋级率等 A 股涨跌停事件研究。",
        "短线风险偏好较高、题材扩散和成交活跃阶段；监管与交易制度变化期需分开。",
        "交易约束、注意力和题材情绪造成的短期价格反馈",
        "高位接力失败、连续跌停、流动性消失以及无法在假设价格成交",
        "封口/开板时点不可由日线识别、涨跌停规则与 ST 状态变化、事件样本稀疏、隔夜政策冲击和退市风险。",
        "使用官方涨跌停价和历史规则，区分收盘封板与盘中触及；把可成交性、排队和次日溢价纳入事件研究，缺失的未上榜/未涨停状态不要混为零。",
        etf="stock", data="reference",
    ),
    "orderbook": _p(
        "首次封板时间、开板次数、收盘封单、尾市成交和大小单失衡等高频交易行为。",
        "成交连续、盘口覆盖完整且短线情绪活跃的交易日；集合竞价和指数调仓日需单列。",
        "订单流不平衡、流动性供给和注意力交易的短期冲击及随后修正",
        "大单拆分、虚假挂单撤回、尾盘被动资金和反向交易使信号失真，冲击与滑点抵消理论价差",
        "历史逐笔/盘口缺失、时间戳和主动方规则变化、供应商回溯分类、涨跌停无成交以及收盘竞价口径不一致。",
        "固定订单规模分桶和主动侧算法，只使用 t 时点可见快照；分别研究尾盘、连续竞价和集合竞价，并评估撤单、成交概率与容量。",
        etf="micro", data="alt",
    ),
    "attention": _p(
        "搜索指数、论坛发帖、讨论热度和散户关注度等另类情绪代理。",
        "信息扩散快、题材活跃和散户参与度高的阶段；重大新闻日需剥离事件效应。",
        "注意力驱动的买入压力和短期错误定价，随后可能修正",
        "热度见顶后的反转、平台样本选择和关键词映射偏差",
        "搜索/讨论数据缺失、平台反爬与覆盖变化、发布时间不明、热点关键词事后选择以及机器人和机构参与。",
        "使用 archiving/首次可见时间而非抓取时间，固定关键词与股票映射；与收益、成交、新闻事件联合检验，避免把关注度直接等同散户净买入。",
        etf="stock", data="alt",
    ),
    "size": _p(
        "总/流通市值、规模排名和小盘/壳价值暴露。",
        "流动性较宽松、小盘风险偏好上升的阶段；监管收紧和信用压力时期需单独观察。",
        "规模与流动性溢价、投资者偏好以及部分时期的壳/重组期权价值",
        "小盘风格回撤、流动性危机、退市和监管冲击，以及微盘股无法按收盘价成交",
        "壳价值制度变化、幸存者偏差、PIT 股本和复权错误、微盘股流动性不足；ETF 份额规模不是同类公司规模。",
        "将规模同时作为因子和风险控制变量，包含退市股票并核对公告日股本；与流动性、价格、ST 和退市风险联合分析，报告容量与成本。",
        etf="price_only", data="pit",
    ),
    "value": _p(
        "账面市值比、盈利/现金流收益率、销售/企业价值、股息率和股权久期等估值特征。",
        "盈利和资产质量较可评估、利率与风险溢价相对稳定的环境；价值与成长风格切换时需分层。",
        "价格相对基本面偏低后的修复、预期差以及部分价值股的风险补偿",
        "价值陷阱、资产减值、周期股盈利顶点、利率上行和成长风格占优",
        "负盈利或负权益、金融行业口径不可比、PIT 财报错位、净债务/少数股东权益口径差异和股本公司行动错误。",
        "优先行业内比较，对负值和极端比率单独设缺失/状态标记；结合质量、盈利趋势和杠杆，核对公告日、TTM、财年及企业价值口径。",
        data="pit",
    ),
    "quality": _p(
        "毛利/资产、经营利润/资产、资产周转、QMJ、F-score 和综合质量评分。",
        "经济增长温和、盈利持续性受重视或风险偏好下降的阶段；行业间商业模式差异必须控制。",
        "优质企业的盈利持续性、经营效率和质量不确定性折价",
        "质量交易拥挤、高估值回落、会计盈余失真以及质量因子在风格切换中回撤",
        "财务造假或盈余管理、行业口径差异、缺失字段被当作零、PIT 错位和历史财报重述。",
        "拆解盈利、现金流、效率和安全分项，做行业内排序与估值控制；严格复现评分条件及缺失值处理，检验扣除估值后的增量信息。",
        data="pit",
    ),
    "profitability": _p(
        "ROE、ROA、ROIC、利润率、现金盈利和盈利稳定性等盈利能力特征。",
        "需求与价格体系稳定、盈利可持续性可比较的环境；周期和初创行业需分开。",
        "高且可持续的资本回报、现金创造能力以及盈利预期修正",
        "均值回归、周期顶部利润、高杠杆放大的 ROE 以及盈利下修",
        "负权益、资产分母失真、一次性收益、TTM 与年度口径混用、金融和地产行业不可比，以及公告日前视偏差。",
        "区分利润水平、变化和波动，结合现金流与应计项目；使用 PIT 财报和行业中性处理，避免将单期高 ROE 直接外推。",
        data="pit",
    ),
    "growth": _p(
        "资产、销售、利润、现金流、人均效率的同比/环比变化，以及盈余惊喜和连续改善。",
        "需求扩张、盈利上修和信息逐步扩散的阶段；高基数与周期拐点需单独处理。",
        "基本面改善、超预期盈利和分析师/投资者反应不足带来的重估",
        "增长已被价格计入、周期回落、并购或低基数造成虚高，以及财报后反向跳空",
        "PIT 公告日错位、使用修订后财务数据、季节性和低基数、并购重组、样本稀疏及分析师覆盖不足。",
        "区分增长水平、加速度与预期差，统一同比/TTM 口径；保留首次公布值，剔除重大并购和基数异常，观察公告后漂移而非假设公告前可交易。",
        data="pit",
    ),
    "investment": _p(
        "资本开支、存货、固定资产、净资产和营运资本扩张，以及就业增长和异常投资。",
        "行业资本开支周期、政策驱动扩张和需求复苏阶段；不同所有制与行业需分组。",
        "过度投资、边际资本回报下降和投资者对增长外推的修正",
        "投资形成未来产能与竞争力、复苏期盈利上行，或政策支持使高投资继续被定价",
        "并购与资产重估、周期行业资本开支、分母为负、年度/季度口径混用及研发和租赁分类变化。",
        "将资产增长拆为资本开支、存货、应收和并购等来源，结合产能利用率、盈利质量与杠杆；不要把所有扩张都解释为负面。",
        data="pit",
    ),
    "leverage": _p(
        "资产负债率、有息债务、净债务、现金持有、账面杠杆和融资约束。",
        "信用周期、利率变化和风险偏好收缩阶段；金融与非金融企业必须分开。",
        "财务风险补偿、现金与财务弹性价值，以及低杠杆企业的防御属性",
        "再融资困难、利息上升、信用收缩和高杠杆企业的困境回撤；繁荣期低杠杆也可能跑输",
        "金融行业负债不可比、表外或有负债、债务期限与现金口径不清、PIT 财报滞后以及负权益。",
        "区分有息债务、经营性负债和现金，结合利息覆盖、期限结构与行业；用于风险分层和压力测试，而非单一方向排序。",
        data="pit",
    ),
    "accruals": _p(
        "总/经营性应计、净经营资产和营运资本变化相对利润、资产的比例。",
        "盈余质量受关注、财报披露密集且应计项目可比较的环境。",
        "应计利润的持续性通常弱于现金流，市场可能高估盈余持续性",
        "应计增长来自真实业务扩张、并购或周期营运资本需求，机械做空会产生回撤与成本",
        "现金流量表缺失、会计准则变化、季度与 TTM 错位、极端分母、应收账款/存货季节波动和退市样本缺失。",
        "同时比较利润与经营现金流，拆分应收、存货和应付；做行业与规模控制，严格复现原始公式并检查缺失值是否被错误填零。",
        data="pit",
    ),
    "debt_issuance": _p(
        "债务增长、净债务发行、外部融资和相关负债科目的扩张。",
        "信贷宽松/收紧、企业扩表和再融资窗口变化阶段。",
        "外部融资信号、过度投资或资本结构变化后的风险重估",
        "融资用于高回报项目、流动性压力缓解或政策信贷支持，反而改善价值",
        "债务发行与偿还净额混淆、有息债务和经营负债混用、公告与财报时点错位、金融行业口径特殊。",
        "优先使用现金流表净发行数据并区分长短期债务，与投资、利息覆盖和现金余额联合分析；核对原始科目而不是以总负债替代。",
        data="pit",
    ),
    "equity_issuance": _p(
        "股本变化、股权净发行、回购、分红和净股东回报。",
        "增发/回购制度活跃、估值分化和股东回报政策变化阶段。",
        "企业融资择时、股票供给变化以及回购/分红的信号和需求效应",
        "增发项目创造价值、回购仅用于股权激励或未实施、高股息不可持续，以及股本调整错误",
        "送转、拆股和配股造成假股本变化；回购预案与实施混淆、公告日错位、特殊分红和退市样本缺失。",
        "使用经公司行动调整的股本和实际发行/回购金额，区分预案、实施与注销；结合估值、现金流和大股东行为，不把所有发行或回购同向解读。",
        data="pit",
    ),
    "seasonality": _p(
        "月份、节假日、财报季和历史同期收益等日历特征，包括 JKP 的年度滞后季节收益。",
        "固定日历窗口、资金流和披露节奏较稳定的环境；需跨多个年份和制度阶段验证。",
        "季节性资金配置、假期效应、财报披露节奏和习惯性风险偏好",
        "日历效应消失或反向、春节与交易日错位、少数异常年份主导以及多重检验后的伪规律",
        "交易日对齐错误、使用同年未来收益、成分股和制度变化、样本年份过少、分红除权与数据挖掘。",
        "按交易日而非自然日对齐，使用滚动样本外和多重检验控制；只作为辅助状态变量，报告不同子时期、行业和市值下的稳定性。",
        etf="macro", data="academic",
    ),
    "analyst": _p(
        "分析师盈利预测、评级、目标价、覆盖变化和预期修正。",
        "信息覆盖充分、财报与指引密集、预期修正逐步扩散的阶段。",
        "分析师信息生产和修正后的反应不足，以及预期差带来的重估",
        "乐观偏差、预期已被价格计入、集中下调或覆盖消失导致信号失效",
        "PIT 预测版本和发布时间缺失、回溯修订、覆盖稀疏、分析师选择性退出、并购后代码变更和一致预期口径不一致。",
        "使用每次预测的首次可见版本，区分上调、下调、覆盖人数和预测期限；与已实现盈余惊喜和公告事件结合，稀疏覆盖保留缺失而非中性零值。",
        etf="stock", data="pit",
    ),
    "event": _p(
        "重大公告、业绩、公司行动和其他离散事件后的反应与漂移研究。",
        "事件信息含量高、市场情绪稳定且有足够可比样本的环境。",
        "事件信息逐步融入价格、不确定性下降或事件后漂移",
        "利好兑现、事件结果低于预期、连续涨跌停和事件后反向修正",
        "事件稀疏、重复公告、首次公开时间不清、事件前信息泄漏、样本选择偏差和多重事件混杂。",
        "建立事件类型、首次公开时间和可交易时间字段，采用事件研究与衰减加权；未发生事件与未覆盖必须区分，不能把未来事件日历回填到事件前。",
        etf="stock", data="event",
    ),
    "lhb": _p(
        "龙虎榜净买入、机构席位、席位数量、买一集中度和席位历史联动。",
        "短线交易活跃、上榜股票集中于题材和高换手阶段；需按上榜原因分层。",
        "公开席位信息后的关注、资金跟随和短期订单流延续",
        "席位次日反向卖出、买一集中导致承接脆弱、游资身份变化和上榜样本选择偏差",
        "只有达到披露阈值的股票才上榜，未上榜不是零净买入；席位标签变化、重复上榜原因、盘后披露和历史战绩幸存者偏差。",
        "按股票-日期去重上榜原因，盘后信息最早 T+1 使用；分开买卖席位与机构标签，将上榜选择模型、成交可行性和席位历史样本量纳入检验。",
        etf="stock", data="event",
    ),
    "holders": _p(
        "股东户数、人均持股、机构持股和筹码集中/分散变化。",
        "定期报告披露后、筹码结构变化较平滑的阶段；适合中长期股票事件研究。",
        "筹码集中、机构信息优势或股东结构变化带来的定价与流动性影响",
        "户数下降并不必然代表主力吸筹，机构持仓可能已滞后，披露后价格已反映或反向扩散",
        "季度披露滞后且不完整、互动平台与定期报告口径混用、前十大股东不等于全部机构、PIT 股本和复权错误。",
        "以实际公开时间向前填充，保留报告期和可用日期；区分股东户数、基金/QFII/保险等类别，控制披露频率、流通股本和覆盖率。",
        etf="stock", data="event",
    ),
    "northbound": _p(
        "北向资金或香港中央结算持股变化，需区分历史日频与 2024 年后季度披露制度。",
        "跨境资金流动顺畅、披露口径稳定且外部风险偏好变化的阶段。",
        "跨境投资者的信息、配置需求和流动性冲击",
        "托管席位包含多类投资者、资金流反转、披露降频后无法识别短期变化以及制度切换造成伪信号",
        "把季度数据插值成日频、使用当前历史序列、忽略 2024-05 前后披露规则变化、将托管变化等同单一外资机构买卖。",
        "按披露制度分段并只在公开后使用，季度变化不做日频填充；与行业、汇率和全球风险偏好联合分析，不宣称其为每日“聪明钱”指标。",
        etf="stock", data="event",
    ),
    "margin": _p(
        "融资余额变化、融资余额/成交额、融券余额和杠杆拥挤度。",
        "风险偏好上升、杠杆资金活跃或去杠杆压力阶段；需按标的资格和市场制度分段。",
        "杠杆资金的需求与趋势反馈、空头约束以及拥挤后的反转/风险补偿",
        "追涨后去杠杆、强制平仓放大下跌、融券供给不足和余额变化方向解释错误",
        "标的资格调整、披露滞后、缺失与零余额混淆、融券券源稀疏、转融通规则变化和极端行情流动性枯竭。",
        "使用公布后的余额并保留资格历史，结合价格趋势、成交和波动衡量拥挤；分别研究融资与融券，不把余额增加简单视为看多或看空。",
        etf="stock", data="event",
    ),
    "lockup": _p(
        "限售股解禁、内部人增减持、公告前供给预期和实际减持事件。",
        "解禁与减持计划集中、市场流动性较弱或治理风险受关注的阶段。",
        "潜在股票供给、内部人信息和流动性折价的重新定价",
        "解禁后并未减持、减持计划终止或利空出尽，以及回购/增持对冲供给",
        "解禁计划版本和股本使用错误、预案与实施混淆、公告时间错位、事件稀疏、股东类型差异和退市样本缺失。",
        "只使用 t 时点已知的未来解禁日历与计划版本，区分首次公告、实施和到期；按股东类型、解禁规模和实际成交能力分组，不把解禁直接等同卖出。",
        etf="stock", data="event",
    ),
    "regulation": _p(
        "立案、处罚、问询、异动澄清、ST 与退市风险警示等监管事件。",
        "监管趋严、题材炒作降温或财报风险暴露阶段；事件类型必须分开。",
        "监管风险、信息不确定性和退市概率的重新定价",
        "处罚已被预期、澄清后题材继续、ST 摘帽或重组预期反向主导，以及事件后流动性恶化",
        "只有被发现和查处的样本、执法选择偏差、首次公开时间不清、案件类型混杂、历史名称和交易规则变化。",
        "优先作为风险过滤和事件研究，按立案/处罚/问询/澄清及严重程度分类；使用首次披露时点并包含退市股票，不将异常上涨直接认定为违法或操纵。",
        etf="stock", data="event",
    ),
    "policy": _p(
        "官方政策发布后的主题受益/受损暴露、政策强度和事件窗口反应。",
        "政策密集发布、产业预期变化和主题资金扩散阶段。",
        "政策改变未来现金流、融资条件或风险偏好后产生的重新定价与板块扩散",
        "政策力度低于预期、利好兑现、实施和资金落地滞后，以及错误主题映射导致反向暴露",
        "政策文本和发布时间不准、当前热门概念回填历史、主题重叠、事件稀疏、同期宏观与市场因素混杂。",
        "使用官方原文和 as-of 主题/行业映射，人工核验相关性并区分预期、发布与实施；做事件研究和暴露交互，不把文本提及直接当成实际盈利。",
        data="macro",
    ),
    "macro": _p(
        "货币、信用、社融、M1-M2、增长和通胀等宏观状态或意外。",
        "宏观周期和政策预期主导市场、流动性环境发生变化的阶段。",
        "增长、流动性、贴现率和风险偏好变化对整体市场或风格的影响",
        "数据修正、政策预期已定价、宽货币未转化为股市资金以及宏观信号与行业盈利背离",
        "使用报告期而非首次发布日、忽视 vintage 和修订、月度数据稀疏、季节性调整变化，以及单一宏观值缺少股票横截面差异。",
        "构建按发布日对齐的原始值和意外分量，主要用于市场状态、择时和因子交互；避免用宏观时间序列直接做个股横截面排序。",
        etf="macro", data="macro",
    ),
    "futures_basis": _p(
        "股指期货基差、年化期限结构和交易制度状态，用于对冲需求与市场风险偏好研究。",
        "交割月、分红预期变化、对冲需求上升和期货流动性变化阶段；不同合约需分开。",
        "对冲压力、资金成本、分红预期和流动性造成的期货定价偏离及风险溢价",
        "基差由分红、交割和限仓制度驱动而非看空情绪，期限结构回归路径不确定，展期与资金占用成本造成亏损",
        "现货/期货时间不同步、合约拼接和展期错误、使用未来已实现分红、忽略交易限制和合约乘数；单一市场值没有股票横截面。",
        "使用同步报价、到期日历和当时可得的分红预测，分期限与品种计算；作为 ETF/指数状态或与 beta、成分暴露交互，不直接作为所有股票的做空信号。",
        etf="macro", data="macro",
    ),
    "theme": _p(
        "题材内涨停广度、成交占比、拥挤度和板块联动，而非单只股票的独立量价信号。",
        "主题资金扩散、龙头带动和成交活跃阶段；拥挤高位需重点观察反转。",
        "注意力和资金在主题内扩散、龙头与补涨联动，以及拥挤后的流动性反馈",
        "主题退潮、高位股亏钱效应、重叠题材重复暴露和拥挤交易集中平仓",
        "使用当前概念成分回填历史、题材分类主观且重叠、成分调整和涨停不可成交；行业分类只是粗糙代理。",
        "建立 PIT 题材映射并等权/按流通市值稳健聚合，同时保留主题热度、广度和成员位置；控制市场与行业效应，检验拥挤度与后续波动/反转的非线性关系。",
        data="reference",
    ),
    "block": _p(
        "大宗交易折价、成交额占比和买卖方类型，研究场外协商流动性与潜在供给。",
        "大宗交易活跃、股东减持和机构调仓较多的阶段；需按折价/溢价分开。",
        "大额交易的流动性折价、卖方急迫程度和接盘方信息",
        "折价只是协商补偿而非看空信号，接盘方长期持有或随后卖出的行为不同，高成交占比也可能是正常调仓",
        "事件稀疏、披露和成交统计口径变化、同日收盘价误用、大宗与竞价成交额重复或遗漏，以及股东身份不可推断。",
        "按金额加权折价、成交占比和买方类别分别研究，只使用公开后的信息；结合减持计划、锁定期和后续公告，不把每笔大宗交易都解释为大股东出货。",
        etf="stock", data="event",
    ),
    "distress": _p(
        "Altman Z/O、亏损、高 PB、小市值、ST 与退市风险等困境或壳价值组合。",
        "信用风险上升、退市监管加强或重组预期活跃的分化阶段。",
        "困境风险补偿、重组/壳期权和错误定价；不同机制不能混为一个质量因子",
        "退市、违约、价值陷阱和流动性枯竭，或重组/摘帽预期推动价格与基本面继续背离",
        "退市股票被剔除造成严重幸存者偏差、负权益和缺失财务值、ST 历史状态错误、重组事件不可预测及连续跌停无法退出。",
        "优先作为风险过滤和单独事件研究，保留退市样本与历史风险警示；分别检验亏损、高杠杆、低 Z 值和小市值，不将困境股简单作为多头组合。",
        etf="stock", data="pit",
    ),
    "rd": _p(
        "研发投入/市值、研发/销售和多年加权研发资产等创新与无形资产特征。",
        "技术投入密集、专利和产品周期较长的行业；需按会计准则与行业分组。",
        "研发带来的长期增长期权、信息不对称和市场对无形资产定价不足",
        "研发失败、费用化压低当期利润、商业化不及预期或研发拥挤后的估值回落",
        "研发缺失被误填为零、资本化与费用化口径变化、PIT 财务错位、行业差异和并购带来的研发重估。",
        "区分缺失与真实零投入，统一费用化/资本化口径并做行业内比较；结合收入增长、专利或产品事件，检验长期窗口和估值控制后的增量。",
        data="pit",
    ),
    "asset_liquidity": _p(
        "现金、应收、存货和固定资产折算的资产流动性、可抵押性与有形资产比例。",
        "信用收缩、融资约束和资产质量受关注阶段；行业间资产结构差异很大。",
        "财务弹性、抵押能力和清算价值带来的风险补偿或防御",
        "应收和存货难以按账面值变现、资产减值、现金受限以及高流动资产并不代表强竞争力",
        "金融行业报表不可比、资产科目分类变化、坏账和存货跌价估计、PIT 错位及通胀/重估影响。",
        "按行业使用并拆分现金、应收、存货和固定资产，结合负债期限与减值；不要把公司资产流动性与股票二级市场流动性混为一谈。",
        data="pit",
    ),
    "financing_constraint": _p(
        "KZ 指数等融资约束综合指标及企业对外部资金的依赖。",
        "信贷条件变化、投资支出与内部现金流缺口扩大的阶段。",
        "融资约束带来的风险补偿、投资抑制或政策信贷敏感",
        "综合指数中的内生财务变量与收益相互影响，宽松政策缓解约束后原排序失效",
        "指数构造样本和系数不能直接移植、财务缺失、行业差异、PIT 错位以及把约束与困境或杠杆完全等同。",
        "记录指数每一项原始定义和符号，分别检验规模、年龄、现金、分红和杠杆等组成；做行业与时期敏感性，避免把美国样本系数当作普适结构。",
        data="pit",
    ),
    "composite": _p(
        "由发行、应计、投资、质量、动量等多个公开特征合成的错误定价或质量评分。",
        "多个基础信号方向一致、截面离散度较大的环境；风格切换时需观察分项贡献。",
        "多信号聚合降低单一指标噪声，并捕捉错误定价或质量差异",
        "成分高度相关、重复计分和共同暴露导致组合在风格反转时一起回撤",
        "缺失值排名规则、最少股票数、国家/行业分位数和方向符号错误；底层字段 PIT 错位会同时污染多个分项。",
        "先复现每个分项及方向，再检查相关性、缺失排名和分项贡献；与简单质量/价值/动量基线比较，只有在样本外和成本后有增量时才保留。",
        data="pit",
    ),
    "price_level": _p(
        "名义股价、低价与极端日收益交互等彩票偏好和名义价格错觉研究。",
        "散户参与度高、投机情绪强和低价股活跃的阶段；需与 ST 和退市风险同时分层。",
        "低价偏好、彩票型收益追求和关注度带来的短期溢价",
        "低价反映基本面或退市风险、高送转造成价格假象、投机退潮后连续下跌",
        "复权/未复权价格混用、拆股送转、面值退市规则变化、ST 状态缺失以及高 MAX 与规模、波动高度共线。",
        "使用一致的公司行动口径，将名义价格与估值、市值分开；控制 MAX、波动、ST 和流动性，检验交互项是否提供独立信息。",
        etf="price_only", data="public",
    ),
    "listing_age": _p(
        "上市年龄、次新股状态和 IPO 后异常换手。",
        "新股发行节奏较快、次新炒作活跃或解禁临近阶段；不同上市初期交易制度需分段。",
        "新股信息不确定性、流通盘较小和关注度带来的流动性与投机溢价",
        "IPO 热度退潮、解禁供给、业绩下修和交易制度变化导致持续回撤",
        "缺少退市和历史上市日期、使用当前股票池、IPO 前无涨跌停规则变化、股本与解禁数据错误。",
        "使用 as-of 上市日期、板块规则和流通股本，单独处理上市初期无涨跌幅阶段；与解禁、换手和基本面结合，避免把年龄效应完全解释为炒作。",
        etf="price_only", data="reference",
    ),
    "tax": _p(
        "税费、税前/税后利润关系或应交税费变化等税务与盈余质量特征。",
        "税制调整、年报所得税清算和盈利质量受关注阶段。",
        "税负差异、税务信息和会计利润持续性所包含的定价信息",
        "税收优惠和行业税会差异使比率失真，税费变化也可能只是业务扩张或缴纳时点变化",
        "税前利润或净利润为负、有效税率异常、科目定义不一致、税收优惠到期和 PIT 财报错位。",
        "核对具体税种和公式，剔除分母非正及极端税率，按行业与产权性质分组；与现金流和应计项目联合分析，不将税费变化直接视为盈余操纵。",
        data="pit",
    ),
    "unknown": _p(
        "尚未由名称、family、theme 和输入声明唯一确定的研究假设；先核对原始公式再确定经济机制。",
        "当前无法可靠指定适用状态；应在趋势/震荡、高低波动和流动性分层中做探索性检验。",
        "可能来自价量、基本面、事件或另类数据，但在定义未核实前不能指定收益来源",
        "错误解释公式、数据挖掘、风格暴露、交易成本和样本外失效均可能导致亏损",
        "公式含义不清、输入缺失、PIT 错位、样本不足、极端行情和不可交易样本；未知名称尤其要防止张冠李戴。",
        "先阅读原始定义、核对字段与方向并补充主题，再进行 IC、分层组合、相关性和成本后检验；当前文本只是兜底分类，不是具体经济解释。",
        etf="cautious", data="unknown",
    ),
}

_PROFILES["candle"] = _p(
    "单根 K 线的实体、上下影线和收盘位置，用于描述日内多空博弈与短期价格压力。",
    "成交连续、波动适中且没有重大公告或涨跌停的交易日；需按板块与市场状态分层。",
    "日内订单失衡、收盘定位和短期情绪延续或反转",
    "影线与实体可能由开盘/收盘竞价、指数调仓或偶然成交形成，随后价格反向运行。",
    "涨跌停、停牌、异常报价、复权错误、极窄振幅导致分母不稳定，以及日线无法识别盘中路径。",
    "将不同 K 线形状联合使用并做截面标准化，控制波动和近期收益；检查次日可成交价格与成本，不把单一形态当成确定反转信号。",
    etf="price", data="public",
)
_PROFILES["breadth"] = _p(
    "上涨/下跌天数、涨跌幅度占比以及成交量增减广度，衡量短期方向一致性。",
    "趋势较连续或超买超卖修正阶段；震荡市中方向广度可能快速翻转。",
    "市场参与广度、短期动量或过度反应后的均值回复",
    "少数大涨幅或放量日主导比例、趋势末端广度背离，以及信号频繁反转带来的成本。",
    "停牌和零收益日处理不一致、涨跌停、窗口过短、复权错误和成交量单位变化。",
    "统一零收益与缺失日规则，与 RSI、动量和波动因子去重；测试不同窗口及非线性极端值，避免将广度直接解释为资金净流入。",
    etf="price", data="public",
)
_PROFILES["a158"] = _p(
    "Alpha158 的公开 K 线、价格、成交量及滚动统计特征；具体含义需按名称前缀和窗口核对。",
    "取决于具体统计量和窗口，应在趋势/震荡、高低波动与流动性分层中分别验证。",
    "可能来自趋势、反转、波动、量价关系或价格位置，但单个派生特征不必然对应独立经济机制",
    "窗口高度相关、信号翻转、异常值、风格暴露和换手成本可能导致亏损。",
    "数据缺失、停牌、涨跌停、复权与成交量口径变化，以及短窗估计噪声；未知自定义 Alpha158 名称还需先核对公式。",
    "按前缀、窗口和相关性分组去重，核对原始公式及方向后再做样本外、中性化和成本后检验。",
    etf="price", data="public",
)
_PROFILES["price_lag"] = _PROFILES["path"]
_PROFILES["volume_lag"] = _PROFILES["volume"]

_PIT_CATEGORIES = {
    "size", "value", "quality", "profitability", "growth", "investment",
    "leverage", "accruals", "debt_issuance", "equity_issuance", "analyst",
    "rd", "tax", "asset_liquidity", "financing_constraint", "composite",
    "distress",
}
_PUBLIC_CATEGORIES = {
    "momentum", "reversal", "overnight", "volume", "illiquidity",
    "volatility", "market", "path", "price_level",
}
_ETF_BY_CATEGORY = {
    **{key: "price" for key in _PUBLIC_CATEGORIES - {"price_level"}},
    **{key: "none" for key in _PIT_CATEGORIES},
    **{key: "stock" for key in ("event", "lhb", "holders", "northbound", "margin", "lockup", "regulation", "block", "analyst", "distress")},
    "limit_board": "stock", "orderbook": "micro", "attention": "stock",
    "size": "price_only", "listing_age": "price_only", "price_level": "price_only",
    "seasonality": "macro", "macro": "macro", "policy": "macro",
    "futures_basis": "macro",
}

# Name patterns are checked before theme labels: several JKP theme assignments
# are intentionally broad or inconsistent with the actual formula.
_NAME_RULES = [
    ("lhb", ("lhb_", "dragon_tiger")),
    ("orderbook", ("first_seal", "reopen_count", "close_seal", "small_order", "large_order", "order_size_split", "tail_return", "tail_amount", "orderbook", "order_book")),
    ("attention", ("attention", "search", "forum")),
    ("holders", ("holder_count", "avg_float_per_holder", "inst_ownership", "ownership_change")),
    ("northbound", ("northbound", "hkcc")),
    ("margin", ("margin_", "short_balance", "financing_balance")),
    ("lockup", ("lockup", "insider_", "reduce_plan", "shareholder")),
    ("block", ("block_discount", "block_value")),
    ("regulation", ("penalty", "investigation", "inquiry_letter", "risk_clarification", "st_risk")),
    ("policy", ("policy_theme",)),
    ("futures_basis", ("futures_basis", "futures_term", "futures_restriction")),
    ("macro", ("monetary_policy", "credit_impulse", "macro_")),
    ("theme", ("theme_limit", "theme_crowding", "concept_")),
    ("limit_board", ("limit_run", "limit_touch", "one_word_limit", "board_promotion", "limit_up", "limit_down")),
    ("event", ("pre_notice", "announcement", "earnings_event")),
    ("rd", ("rd_me", "rd_sale", "rd5_at", "r_and_d")),
    ("financing_constraint", ("kz_index",)),
    ("distress", ("z_score", "o_score", "loss_small", "distress", "delisting")),
    ("composite", ("mispricing_", "qmj", "f_score")),
    ("asset_liquidity", ("aliq_", "tangibility")),
    ("tax", ("pi_nix", "tax_gr")),
    ("seasonality", ("seas_", "seasonal")),
    ("analyst", ("analyst", "forecast_revision", "earnings_surprise", "niq_su", "saleq_su")),
    ("equity_issuance", ("chcsho", "eqnetis", "eqnpo", "eqpo", "share_issuance", "buyback", "payout", "div12m")),
    ("debt_issuance", ("debt_gr", "dbnetis", "fnl_gr", "nfna_gr", "debt_issuance")),
    ("accruals", ("accrual", "noa_at", "cowc_gr")),
    ("investment", ("at_gr1", "capx", "capex", "inv_gr", "invt_gr", "ppeinv", "noa_gr", "ncoa", "nncoa", "lnoa", "coa_gr", "col_gr", "ncol_gr", "emp_gr1", "lti_gr", "sti_gr", "investment")),
    ("growth", ("profit_growth", "niq_at_chg", "niq_be_chg", "ocf_at_chg", "sale_gr", "saleq_gr", "dsale_", "dgp_dsale", "sale_emp_gr", "ni_inc8q", "ni_ar1")),
    ("profitability", ("ni_be", "niq_be", "ocf_at", "ebit_sale", "ebit_bev", "ope_", "opex_at", "profitab", "roe", "roa")),
    ("quality", ("gp_at", "op_at", "cop_at", "at_turnover", "sale_bev", "niq_at", "quality")),
    ("leverage", ("at_be", "cash_at", "netdebt", "debt_at", "debt_assets", "leverage", "low_leverage")),
    ("value", ("be_me", "at_me", "sale_me", "ni_me", "ocf_me", "debt_me", "fcf_me", "ebitda_mev", "bev_mev", "ival_me", "eq_dur", "value")),
    ("market", ("beta", "betadown", "betabab", "coskew", "corr_1260", "resff3", "market_linkage", "residual_vol")),
    ("volatility", ("ivol", "rvol", "rmax", "rskew", "iskew", "volatility", "semivariance", "realized_skew", "realized_kurt", "parkinson", "garman", "quantile05", "jump_asymmetry", "overnight_vol", "max_intraday_return", "std")),
    ("illiquidity", ("ami_", "amihud", "dolvol", "zero_trades", "bidask", "kyle", "lambda", "illiquidity", "turnover_126", "turnover_var", "amount_concentration")),
    ("size", ("market_equity", "small_float", "size")),
    ("listing_age", ("age", "new_stock", "listing_age")),
    ("price_level", ("prc", "low_price", "price_lottery")),
    ("path", ("prc_highprc", "highprc", "path_", "trend_", "drawdown", "distance_from_low", "autocorr", "variance_ratio", "rsv", "rank", "imax", "imin", "imxd", "roc", "ma", "max", "min", "qtl", "position")),
    ("overnight", ("overnight", "intraday_reversal", "on_id", "gap_")),
    ("reversal", ("reversal", "ret_1_0", "rmax5_rvol")),
    ("momentum", ("momentum", "ret_12", "ret_6", "ret_3_1", "ret_9_1", "ret_60_12", "residual_momentum")),
    ("friction", ("close_location", "signed_amount", "true_range", "zero_return", "trading_friction")),
    ("volume", ("volume", "vol_", "obv", "amount", "vma", "vstd", "wvma", "vp_corr", "cord")),
]

_THEME_RULES = [
    ("analyst", ("analyst", "分析师")),
    ("event", ("event", "announcement", "事件")),
    ("lhb", ("dragon", "龙虎榜", "institutional_behavior")),
    ("holders", ("ownership", "holder", "股东")),
    ("northbound", ("northbound", "北向")),
    ("margin", ("leverage_northbound", "margin", "两融", "融资")),
    ("lockup", ("lockup", "insider", "解禁", "增减持")),
    ("regulation", ("regulation", "监管", "处罚")),
    ("policy", ("policy", "政策")),
    ("macro", ("macro", "宏观", "monetary", "credit")),
    ("futures_basis", ("futures", "期货")),
    ("theme", ("speculation_theme", "theme", "题材", "概念")),
    ("orderbook", ("microstructure", "orderbook", "minute", "盘口", "微观")),
    ("attention", ("retail_ownership", "attention", "散户")),
    ("block", ("block_trade", "大宗")),
    ("distress", ("distress", " distress", "困境", "退市")),
    ("seasonality", ("seasonality", "季节")),
    ("accruals", ("accrual", "应计")),
    ("debt_issuance", ("debt issuance", "债务发行")),
    ("equity_issuance", ("equity issuance", "股权发行", "payout")),
    ("investment", ("investment", "投资")),
    ("growth", ("profit growth", "增长")),
    ("profitability", ("profitability", "盈利")),
    ("quality", ("quality", "质量")),
    ("leverage", ("low leverage", "leverage", "杠杆")),
    ("value", ("value", "价值")),
    ("size", ("size", "规模")),
    ("illiquidity", ("illiquidity", "流动性")),
    ("volatility", ("low risk", "volatility", "波动", "尾部")),
    ("market", ("market linkage", "市场联动")),
    ("path", ("path trend", "momentum", "路径", "趋势", "动量")),
    ("reversal", ("short-term reversal", "reversal", "反转")),
    ("overnight", ("overnight_intraday", "隔夜")),
    ("volume", ("volume dynamics", "成交量")),
    ("friction", ("trading_frictions", "交易摩擦")),
]

_A158 = {
    "KMID": ("candle", "K 线实体相对开盘价及振幅的位置"),
    "KLEN": ("candle", "K 线全长相对开盘价的振幅"),
    "KUP": ("candle", "上影线长度及其占比"),
    "KLOW": ("candle", "下影线长度及其占比"),
    "KSFT": ("candle", "收盘相对开盘的位置与振幅"),
    "OPEN": ("price_lag", "历史开盘价除以当前收盘价"),
    "HIGH": ("price_lag", "历史最高价除以当前收盘价"),
    "LOW": ("price_lag", "历史最低价除以当前收盘价"),
    "VOLUME": ("volume_lag", "历史成交量相对当前成交量的比值"),
    "ROC": ("momentum", "滞后收盘价与当前收盘价之比，属于价格变化/动量类"),
    "MA": ("path", "移动平均价相对当前收盘价，衡量价格偏离均线"),
    "STD": ("volatility", "收盘价滚动标准差相对当前收盘价"),
    "BETA": ("path", "收盘价对时间的回归斜率；这是趋势斜率，不是 CAPM beta"),
    "RSQR": ("path", "收盘价时间回归的 R²，衡量趋势线性程度"),
    "RESI": ("path", "收盘价时间回归残差相对当前收盘价"),
    "MAX": ("path", "窗口最高价相对当前收盘价"),
    "MIN": ("path", "窗口最低价相对当前收盘价"),
    "QTLU": ("path", "窗口收盘价 80% 分位数相对当前收盘价"),
    "QTLD": ("path", "窗口收盘价 20% 分位数相对当前收盘价"),
    "RANK": ("path", "当前收盘价在过去窗口中的时序分位"),
    "RSV": ("path", "当前收盘在窗口最高/最低区间中的位置"),
    "IMAX": ("path", "距窗口最高价出现时点的天数"),
    "IMIN": ("path", "距窗口最低价出现时点的天数"),
    "IMXD": ("path", "最高价与最低价出现时点之差"),
    "CORR": ("volume", "收盘价与对数成交量的滚动相关"),
    "CORD": ("volume", "价格变化与成交量变化的滚动相关"),
    "CNTP": ("breadth", "窗口内上涨天数占比"),
    "CNTN": ("breadth", "窗口内下跌天数占比"),
    "CNTD": ("breadth", "上涨与下跌天数占比之差"),
    "SUMP": ("breadth", "上涨幅度占绝对涨跌总和的比例，类似 RSI 分量"),
    "SUMN": ("breadth", "下跌幅度占绝对涨跌总和的比例"),
    "SUMD": ("breadth", "上涨与下跌幅度占比之差"),
    "VMA": ("volume", "成交量滚动均值相对当前成交量"),
    "VSTD": ("volume", "成交量滚动标准差相对当前成交量"),
    "WVMA": ("volume", "成交量加权绝对收益的波动/均值"),
    "VSUMP": ("breadth", "成交量增加量占绝对量变总和的比例"),
    "VSUMN": ("breadth", "成交量减少量占绝对量变总和的比例"),
    "VSUMD": ("breadth", "成交量增加与减少幅度占比之差"),
}

# The JKP v0 cluster labels contain known anomalies; these names follow their
# formulas instead.  Values are profile ids or (profile id, clarification).
_JKP_SPECIAL = {
    "age": "listing_age", "market_equity": "size", "prc": "price_level",
    "prc_highprc_252d": "path", "ami_126d": "illiquidity",
    "dolvol_126d": "illiquidity", "dolvol_var_126d": "illiquidity",
    "turnover_126d": "illiquidity", "turnover_var_126d": "illiquidity",
    "zero_trades_21d": "illiquidity", "zero_trades_126d": "illiquidity",
    "zero_trades_252d": "illiquidity", "bidaskhl_21d": "illiquidity",
    "ret_1_0": "reversal", "rmax1_21d": "volatility", "rmax5_21d": "volatility",
    "rmax5_rvol_21d": "reversal", "rskew_21d": "volatility",
    "iskew_capm_21d": "volatility", "iskew_ff3_21d": "volatility",
    "iskew_hxz4_21d": "volatility", "rvol_21d": "volatility",
    "ivol_capm_21d": "market", "ivol_capm_252d": "market",
    "ivol_ff3_21d": "market", "ivol_hxz4_21d": "market",
    "beta_60m": "market", "beta_dimson_21d": "market",
    "betabab_1260d": "market", "betadown_252d": "market",
    "corr_1260d": "market", "coskew_21d": "market",
    "resff3_12_1": "momentum", "resff3_6_1": "momentum",
    "ret_12_1": "momentum", "ret_12_7": "momentum", "ret_3_1": "momentum",
    "ret_6_1": "momentum", "ret_9_1": "momentum", "ret_60_12": "momentum",
    "be_me": "value", "at_me": "value", "sale_me": "value", "ni_me": "value",
    "ocf_me": "value", "debt_me": "value", "fcf_me": "value",
    "ebitda_mev": "value", "bev_mev": "value", "ival_me": "value",
    "div12m_me": "equity_issuance", "eqpo_me": "equity_issuance",
    "eqnpo_me": "equity_issuance", "eqnpo_12m": "equity_issuance",
    "eqnetis_at": "equity_issuance", "chcsho_12m": "equity_issuance",
    "eq_dur": "value", "netdebt_me": "leverage", "at_be": "leverage",
    "cash_at": "leverage", "z_score": "distress", "o_score": "distress",
    "kz_index": "financing_constraint", "aliq_at": "asset_liquidity",
    "aliq_mat": "asset_liquidity", "tangibility": "asset_liquidity",
    "at_turnover": "quality", "sale_bev": "quality", "gp_at": "quality",
    "gp_atl1": "quality", "op_at": "quality", "op_atl1": "quality",
    "cop_at": "quality", "cop_atl1": "quality", "niq_at": "quality",
    "qmj": "composite", "qmj_growth": "composite", "qmj_prof": "composite",
    "qmj_safety": "composite", "f_score": "composite",
    "mispricing_mgmt": "composite", "mispricing_perf": "composite",
    "ni_be": "profitability", "niq_be": "profitability", "ocf_at": "profitability",
    "ebit_sale": "profitability", "ebit_bev": "profitability",
    "ope_be": "profitability", "ope_bel1": "profitability", "opex_at": "profitability",
    "niq_at_chg1": "growth", "niq_be_chg1": "growth", "ocf_at_chg1": "growth",
    "sale_gr1": "growth", "sale_gr3": "growth", "saleq_gr1": "growth",
    "sale_emp_gr1": "growth", "ni_inc8q": "growth",
    "niq_su": "analyst", "saleq_su": "analyst",
    "ni_ar1": "profitability", "earnings_variability": "profitability",
    "ni_ivol": "profitability", "ocfq_saleq_std": "profitability",
    "dgp_dsale": "growth", "dsale_dinv": "growth", "dsale_drec": "growth",
    "dsale_dsga": "growth", "tax_gr1a": "tax", "pi_nix": "tax",
    "rd_me": "rd", "rd_sale": "rd", "rd5_at": "rd",
    "at_gr1": "investment", "capx_abn": "investment", "capx_gr1": "investment",
    "capx_gr2": "investment", "capx_gr3": "investment", "inv_gr1": "investment",
    "inv_gr1a": "investment", "ppeinv_gr1a": "investment", "noa_gr1a": "investment",
    "lnoa_gr1a": "investment", "coa_gr1a": "investment", "ncoa_gr1a": "investment",
    "nncoa_gr1a": "investment", "cowc_gr1a": "accruals", "noa_at": "accruals",
    "oaccruals_at": "accruals", "oaccruals_ni": "accruals",
    "taccruals_at": "accruals", "taccruals_ni": "accruals",
    "debt_gr3": "debt_issuance", "dbnetis_at": "debt_issuance",
    "fnl_gr1a": "debt_issuance", "nfna_gr1a": "investment",
    "ncol_gr1a": "investment", "netis_at": "equity_issuance",
    "be_gr1a": "investment", "emp_gr1": "investment",
    "lti_gr1a": "investment", "sti_gr1a": "investment",
}

_A158_PREFIXES = tuple(_A158)


def _text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _match(rules, text: str):
    for category, tokens in rules:
        if any(token in text for token in tokens):
            return category
    return None


def _a158_prefix(name: str):
    for prefix in _A158_PREFIXES:
        if name.startswith(prefix) and (len(name) == len(prefix) or name[len(prefix):].isdigit()):
            return prefix
    return None


def _classify(name: str, family: str, theme: str):
    n, f, t = name.lower(), family.lower(), theme.lower()
    if "alpha101" in f or (n.startswith("alpha") and n[5:].isdigit()):
        return "alpha101"
    prefix = _a158_prefix(name.upper())
    if "alpha158" in f or prefix:
        return ("a158", prefix or "")
    if n in _JKP_SPECIAL:
        return _JKP_SPECIAL[n]
    if "jkp" in f:
        found = _match(_NAME_RULES, n) or _match(_THEME_RULES, t)
        return found or "unknown"
    found = _match(_NAME_RULES, n)
    if found:
        return found
    return _match(_THEME_RULES, t) or "unknown"


def _data_kind(category: str, required: str, status: str, family: str, theme: str,
               fallback: str = "academic"):
    text = f"{required} {status} {theme}".lower()
    if category in {"orderbook", "attention"}:
        return "alt"
    if category in {"lhb", "holders", "northbound", "margin", "lockup", "regulation", "block", "event"}:
        return "event"
    if category in {"policy", "macro", "futures_basis"}:
        return "macro"
    if category == "alpha101":
        return "public"
    if category in {"limit_board", "theme", "listing_age"}:
        return "reference"
    if category in _PIT_CATEGORIES:
        return "pit"
    if any(token in text for token in ("order book", "level-2", "tick", "minute", "逐笔", "盘口", "分时")):
        return "alt"
    if any(token in text for token in ("announcement", "dragon", "shareholder", "insider", "event", "公告", "龙虎榜")):
        return "event"
    if any(token in text for token in ("compustat", "ibes", "fundamental", "point_in_time", "book_equity", "net_income", "assets", "financial", "pit", "财报")):
        return "pit"
    if any(token in text for token in ("first_trading_date", "limit price", "membership", "listing", "reference", "concept")):
        return "reference"
    if "jkp" in family.lower():
        return fallback
    if category == "unknown":
        return "unknown"
    return fallback


def describe_factor(name: str, family: str, theme: str = "", formula: str = "",
                    required_inputs: str = "", status: str = "") -> dict[str, str]:
    """Return nine Chinese research-documentation fields for one factor.

    Unknown names never raise.  ``formula`` is used only as supporting evidence
    for special data requirements; the original formula remains in the catalog.
    """
    name, family = _text(name), _text(family)
    theme, formula = _text(theme), _text(formula)
    required, status = _text(required_inputs), _text(status)
    result = _classify(name, family, theme)
    a158_prefix = result[1] if isinstance(result, tuple) else ""
    category = result[0] if isinstance(result, tuple) else result

    if category == "alpha101":
        profile = {
            "scenario": "WorldQuant Alpha101 的日频公式型价量假设；用于短周期排序、量价状态或多因子研究，通常不能对应单一可识别的经济事件。",
            "suitable_regimes": "取决于具体算子、回溯窗口和横截面标准化；必须按趋势/震荡、波动、流动性和市场状态分组检验，不能先验指定统一适用环境。",
            "profit_logic": "可能利用量价相关、反转/延续、波动、流动性或横截面相对定价，但嵌套公式使收益来源难以唯一归因；可能亏损路径包括信号方向翻转、风格暴露、过拟合、冲击成本和换手损耗。",
            "failure_modes": "震荡与趋势反转、高波动、流动性枯竭、停牌/涨跌停、窗口缺失、行业或市值中性化口径不一致；复杂公式还可能对异常值、数据精度和未来函数敏感。",
            "recommended_use": "先核对本地表达式和实际可计算性，再做方向、覆盖度、相关性、样本外和成本后检验；与规模、波动、流动性及已知短期反转因子比较增量，不因公式来自公开论文就视为已验证。",
            "etf_prior": _ETF["cautious"],
            "_data": "public",
        }
    else:
        profile = _PROFILES.get(category, _PROFILES["unknown"]).copy()

    scenario = profile["scenario"]
    if a158_prefix:
        meaning = _A158[a158_prefix][1]
        scenario = f"Alpha158/{a158_prefix}：{meaning}。{scenario}"
    if category == "unknown" and theme:
        scenario = f"目录主题为“{theme}”，但名称关键词尚未匹配到更细机制；{scenario}"
    if name == "alpha056" or "market_cap or cap" in required.lower():
        scenario += " 该实现还涉及市值/公司规模输入，不能按纯 OHLCV 因子处理。"
    if "indneutralize" in formula.lower() or "industry" in required.lower():
        scenario += " 公式或输入涉及行业中性化，行业分类的 as-of 口径会影响结果。"

    use = profile["recommended_use"]
    status_lower = status.lower()
    if status_lower == "blocked_definition":
        use += " 目录状态显示本地定义尚未核实：在取得并验证公式前，不应计算或宣称该因子可实施。"
    elif status_lower == "blocked_data":
        use += " 目录状态为数据受阻：先补齐原始字段、PIT 时间戳和覆盖范围，缺失保留 NaN，不填零或用无关科目替代。"
    elif status_lower == "adapter_ready":
        use += " 目录状态为适配器就绪但仍需合法 PIT 数据；上线研究前核对公告日、单位、财年和缺失值。"
    elif status_lower.startswith("needs_") or status_lower == "market_state_data_required":
        use += " 目录状态提示外部数据尚未齐备：先验证历史覆盖、发布时间和幸存者偏差，再评估信号；缺失状态不要当作零值。"
    elif status_lower == "implemented_daily_approximation":
        use += " 当前目录标注为日频近似，不能把计算结果直接等同于原研究的月频或精确滞后口径。"
    elif status_lower == "pilot_existing_panel":
        use += " 当前仅适合用现有面板做代理试点，代理变量与原假设之间的差异必须单独披露。"
    if "point_in_time" in required.lower() and category not in {"event", "lhb", "holders", "northbound", "margin", "lockup", "regulation", "block"}:
        use += " 所有财务字段按实际公告/可用日期进入面板，避免按报告期提前填充。"
    if "turnover_or_outstanding_shares" in required.lower():
        use += " 换手率还需核对流通/总股本口径及 PIT 股本，不能用当前股本回溯历史。"

    etf_key = _ETF_BY_CATEGORY.get(category)
    if etf_key:
        etf_text = _ETF[etf_key]
        if etf_key in {"none", "stock"}:
            etf_text += " 若有合法的成分股 PIT 映射，可先聚合为指数/ETF 组合特征，再检验跟踪与交易可行性。"
    else:
        etf_text = profile["etf_prior"]

    data_kind = _data_kind(
        category, required, status, family, theme,
        fallback="public" if category == "a158" else "academic",
    )
    if data_kind == "unknown":
        source = "未知：需依据原始公式、required_inputs 和数据供应商确认，不能仅凭名称断言数据来源。"
        moat = "待核验：若仅公开价量则为低壁垒；若依赖 PIT 财务/事件或合法订单簿历史，壁垒相应提高。"
    else:
        source = _SOURCE[data_kind]
        moat = _MOAT[data_kind]
    if required:
        source += f" 输入声明：{required[:220]}。"
    if status:
        source += f" 目录状态：{status}。"

    if category == "alpha101":
        novelty = "公开公式，新颖性低；其中大量复杂公式型价量假设，经济含义不直接。研究价值只能来自可复现实现、严格时点、增量信息和样本外/成本后检验。"
    elif "alpha158" in family.lower() or a158_prefix:
        novelty = "Qlib/KunQuant 公开特征，新颖性低至中；同组窗口及派生指标高度相关，应去重并检验增量，不能把特征数量视为独立 alpha 数量。"
    elif family.lower() in {"a_share50", "ashare50", "a_share_50"} or name.startswith("ash_"):
        novelty = "A 股公开价量与研究假设的组合，单项公式新颖性有限；差异主要在交易制度、隔夜/日内和流动性细分，需证明相对既有因子的增量。"
    elif "unusual" in family.lower() or name.startswith("anu_"):
        novelty = "题材、事件或高频代理可能有一定数据差异，但公开关注不等于信息优势；该变量只是行为/风险代理，不能据此推断操纵、账户身份或未来收益。"
    elif "jkp" in family.lower() or name in _JKP_SPECIAL:
        novelty = "JKP 学术公开特征，新颖性低至中；主要门槛是 A 股 PIT 财务、股本、行业及原始滞后约定的忠实复现。部分目录主题标签与公式不一致，应优先按公式核对。"
    else:
        novelty = "基于 family、theme 和名称生成的研究分类，具体新颖性需对照原始定义与已有文献；所有描述均为待检验假设，不是已验证结论或收益预测。"

    return {
        "scenario": scenario,
        "suitable_regimes": profile["suitable_regimes"],
        "profit_logic": profile["profit_logic"],
        "failure_modes": profile["failure_modes"],
        "recommended_use": use,
        "etf_prior": etf_text,
        "information_source": source,
        "data_moat": moat,
        "novelty_note": novelty,
    }


def build_documentation(frame: pd.DataFrame) -> pd.DataFrame:
    """Preserve all input columns and append the nine documentation fields."""
    out = frame.copy()
    get = lambda row, key: row.get(key, "")  # noqa: E731 - compact row adapter
    docs = [
        describe_factor(
            get(row, "name"), get(row, "family"), get(row, "theme"),
            get(row, "formula"), get(row, "required_inputs"), get(row, "status"),
        )
        for row in out.to_dict("records")
    ]
    for field in DOC_FIELDS:
        out[field] = [doc[field] for doc in docs]
    return out
