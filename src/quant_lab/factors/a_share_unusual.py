"""Traceable reserve of unusual A-share research hypotheses.

These are candidate specifications, not implemented or validated alpha.  The
word "unusual" describes the information set and trading folklore; it never
turns a public-market proxy into evidence of manipulation or investor identity.
Every formula must be evaluated only with information publicly available at the
signal timestamp.  Event features become available only after the corresponding
public disclosure, and known future calendars (for example lockup expiries) must
be frozen as of the signal date.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CATALOG_PATH = ROOT / "catalog" / "a_share_unusual_candidates.csv"
SOURCE_PATH = ROOT / "catalog" / "a_share_unusual_sources.json"

# name, theme, proxy_for, formula, required_inputs, data_status, signal_type,
# frequency, priority, source_ids, evidence_level, existing_overlap,
# pit_guard, research_caveat
_DEFS: list[tuple[str, ...]] = [
    (
        "anu_limit_run_height", "limit_board", "连板高度/市场情绪",
        "L_t = max{k: U_d=1 for d=t-k+1..t}; U_d=1 means unadjusted close at the official upper-limit price; L_t=0 otherwise",
        "unadjusted OHLC, official daily limit price, historical board/ST rules, listing dates",
        "needs_reference_data", "stock_event", "daily", "P0", "U01,U03,U04",
        "official_rule_or_enforcement", "ash_limit_up_count20 counts events; this measures the current consecutive run",
        "Use only rules and risk-warning names effective at t; compute after t close and require T+1 tradability",
        "A high board is not evidence of manipulation; closed-limit boards may be impossible to buy at T+1",
    ),
    (
        "anu_limit_touch_failure20", "limit_board", "冲板失败/炸板",
        "count(H_d>=U_d-eps and C_d<U_d-eps,20) / count(H_d>=U_d-eps,20); denominator zero -> NaN",
        "unadjusted high/close, official upper-limit price, historical board/ST rules",
        "needs_reference_data", "stock_daily", "daily", "P0", "U03,U04",
        "peer_reviewed_mechanism", "ash_limit_up_count20 uses close-limit counts, not intraday touches that failed",
        "No future day is used; only completed daily bars through t",
        "Daily H cannot identify when the board opened, order cancellations or executable queue position",
    ),
    (
        "anu_one_word_limit_ratio20", "limit_board", "一字板/筹码锁定假象",
        "count(U_d=1 and L_d>=U_d-eps,20) / count(U_d=1,20); denominator zero -> NaN",
        "unadjusted low/close, official upper-limit price, board/ST history",
        "needs_reference_data", "stock_daily", "daily", "P1", "U03,U04",
        "official_rule_or_enforcement", "Distinct from limit-up frequency; measures no continuous trading below the limit",
        "Use contemporaneous price limits and after-close data only",
        "One-word boards are often unbuyable; a backtest must not assume fills at the close or next open",
    ),
    (
        "anu_board_promotion_rate120", "limit_board", "个股历史晋级率/打板反馈",
        "mean(U_{d+1}=1 for completed close-limit events d in [t-120,t-1]); require >=10 completed events",
        "unadjusted close, official limit prices, board/ST history",
        "needs_reference_data", "stock_event", "daily", "P1", "U03,U05",
        "peer_reviewed_mechanism", "Uses the conditional next-board outcome of past events, not the raw number of limit-ups",
        "Exclude today's event until its next-day outcome is known; all outcomes used are observable by t",
        "Sparse and regime-dependent; shrink rates toward the market/board mean and stratify by board and ST status",
    ),
    (
        "anu_first_seal_time", "microstructure", "首次封板时间",
        "minutes from session open to first trade/order-book event at U_t, divided by 240; no seal -> NaN or a separately defined failure state",
        "timestamped minute/tick trades or order book, official limit price, trading calendar",
        "needs_minute_or_orderbook", "stock_event", "event", "P1", "U04,U19",
        "community_hypothesis_with_official_cases", "Not observable from daily OHLC and not the same as H_t=U_t",
        "Use only observations by the signal timestamp; if used for T+1 execution, finalize after close",
        "Vendor timestamps and call auctions must be normalized; early sealing can coexist with later opening",
    ),
    (
        "anu_limit_reopen_count", "microstructure", "开板次数/封板稳定性",
        "number of transitions from at-limit to below-limit after the first seal through t close",
        "minute/tick trades or order book, official limit price",
        "needs_minute_or_orderbook", "stock_event", "event", "P0", "U04,U19",
        "official_rule_or_enforcement", "Daily high/low cannot recover intraday reopenings",
        "Only transitions observed by t; never use the final closing state to impute earlier paths",
        "Repeated opens may reflect liquidity, profit taking or manipulation; the variable alone cannot distinguish them",
    ),
    (
        "anu_close_seal_amount_ratio", "microstructure", "收盘封单/排队买盘",
        "closing limit-price pending buy order amount / same-day total traded amount",
        "level-2 order book, order cancellations, closing auction data, traded amount",
        "needs_minute_or_orderbook", "stock_event", "event", "P1", "U04,U19",
        "official_rule_or_enforcement", "No existing daily proxy measures pending orders",
        "Snapshot must be the actual final visible order book after the closing auction, not a later vendor reconstruction",
        "Seal orders can be cancelled and are not executable volume; historical level-2 coverage and Survivorship bias need audit",
    ),
    (
        "anu_tail_return_deviation20", "microstructure", "尾市拉升/尾盘价格偏离",
        "r_tail,t = log(C_t/P_{14:45,t}); factor = r_tail,t - mean(r_tail,20), with market/board-adjusted variant tested separately",
        "minute prices at 14:45 and close, daily corporate-action adjustment, market index",
        "needs_minute_or_orderbook", "stock_daily", "daily", "P0", "U19,U27",
        "peer_reviewed_mechanism", "ash_close_location20 uses daily H/L/C and cannot identify the last 15 minutes",
        "Both prices must be observed by t close; use the same closing-auction convention throughout",
        "A tail rise is not proof of closing manipulation; month-end, index rebalancing and ETF flows are alternative explanations",
    ),
    (
        "anu_tail_amount_share20", "microstructure", "尾盘成交占比/对倒或抢筹代理",
        "A_tail,t/A_day,t - mean(A_tail/A_day,20); optionally normalize by same-weekday baseline",
        "minute amounts, auction classification, full-day amount",
        "needs_minute_or_orderbook", "stock_daily", "daily", "P1", "U19,U27",
        "independent_hypothesis", "Distinct from daily amount concentration and signed-amount proxies",
        "Use completed sessions only; no future full-day amount in an intraday signal",
        "Higher tail volume can be passive/index trading; separate auction and continuous trading where possible",
    ),
    (
        "anu_pump_volume_upper_shadow5", "microstructure", "拉高出货风险组合代理",
        "max(C_t/C_{t-5}-1,0) * (mean(amount,5)/mean(amount,60)) * mean((H-max(O,C))/(H-L),5)",
        "OHLCV and amount; cross-sectional winsorization/rank normalization required",
        "pilot_existing_panel", "stock_daily", "daily", "P0", "U01,U26,U27",
        "independent_hypothesis", "Combines run-up, abnormal activity and upper shadows; highly correlated with existing momentum/volume/shadow factors",
        "All rolling windows end at t; no post-event reversal term is allowed in the signal",
        "This is a susceptibility score, not a dump detector; test incremental IC over its components and size/industry controls",
    ),
    (
        "anu_small_order_imbalance20", "retail_ownership", "小单买卖失衡/散户情绪代理",
        "sum(B_small-S_small,20)/sum(B_small+S_small,20), where B/S are active buyer/seller-initiated amounts in the chosen size bucket",
        "tick or classified order-flow history, vendor order-size bucket definition, active-side rule",
        "needs_minute_or_orderbook", "stock_daily", "daily", "P1", "U06,U07",
        "peer_reviewed_mechanism", "ash_signed_amount_flow20 uses sign(return)*amount and has no investor/order-size classification",
        "Use data available after session close and freeze the vendor's historical bucket methodology",
        "Fixed small orders do not identify retail accounts; institutions split orders, so test small and large buckets jointly",
    ),
    (
        "anu_large_order_imbalance20", "retail_ownership", "大单/超大单净流入代理",
        "sum(B_large-S_large,20)/sum(B_large+S_large,20), using a predeclared absolute or float-relative size threshold",
        "tick/order-flow classification, amount, threshold history",
        "needs_minute_or_orderbook", "stock_daily", "daily", "P1", "U06,U07,U26",
        "peer_reviewed_mechanism", "Different from return-signed total amount, but may still correlate strongly with it",
        "Thresholds and active-side classification must be known at t; no current-vendor retroactive labels",
        "Large orders can be retail aggregates or institution splits; compare absolute and relative thresholds",
    ),
    (
        "anu_order_size_split_skew20", "retail_ownership", "拆单/订单规模结构",
        "small_order_amount_share_t - mean(small_order_amount_share,60), with large-minus-small active imbalance as a second diagnostic",
        "classified order-size buckets and amounts",
        "needs_minute_or_orderbook", "stock_daily", "daily", "P2", "U07",
        "peer_reviewed_mechanism", "Uses the distribution of order sizes rather than net flow alone",
        "Only trailing observations; do not use future bucket reclassifications",
        "The research evidence suggests small trades may reflect institution splitting, not necessarily retail sentiment",
    ),
    (
        "anu_retail_attention_abnormal20", "retail_ownership", "散户搜索/讨论热度",
        "log(1+attention_t) - median(log(1+attention),60), divided by trailing MAD; attention can be Baidu index or archived forum-post count",
        "PIT search index or forum posts, keyword mapping, retrieval/publication timestamps",
        "needs_external_pit_data", "stock_daily", "daily", "P1", "U16",
        "peer_reviewed_mechanism", "No existing attention/search/news factor",
        "Use the index value actually published/visible at t and only keywords mapped before the signal; archive crawling time is not publication time",
        "Search volume may reflect institutional research or news; platform coverage and anti-bot access create selection bias",
    ),
    (
        "anu_holder_count_change", "retail_ownership", "股东户数变化/筹码集中",
        "N_latest_visible/N_previous_visible-1; negative values indicate fewer shareholders; effective at public disclosure time, not report period end",
        "holder count, announcement/availability timestamp, report date, restatement history",
        "needs_external_pit_data", "stock_event", "quarterly_or_irregular", "P0", "U10,U11",
        "broker_or_community_hypothesis", "No ownership-breadth factor in the current library",
        "Forward-fill only after the actual public availability timestamp; never align by quarter-end or use later interactive replies",
        "Fewer holders can reflect buybacks, delisting risk or data selection; quarterly and voluntary IR disclosures have different populations",
    ),
    (
        "anu_holder_count_decline_streak", "retail_ownership", "户数连续下降/连续集中",
        "number of consecutive latest-visible disclosures with N_j<N_{j-1}, capped at 8; reset after an increase",
        "holder-count history with disclosure timestamps",
        "needs_external_pit_data", "stock_event", "quarterly_or_irregular", "P1", "U10,U11",
        "broker_or_community_hypothesis", "Adds persistence rather than another one-period change",
        "Only disclosures visible by t; do not sort quarter-end records and then backfill the whole quarter",
        "Stale or irregular disclosures can manufacture long streaks; require minimum coverage and elapsed-time controls",
    ),
    (
        "anu_avg_float_per_holder_change", "retail_ownership", "人均持股/筹码集中",
        "log(float_shares_latest/N_latest_visible) - log(float_shares_previous/N_previous_visible)",
        "holder count, float shares as known at each disclosure, PIT corporate actions",
        "needs_external_pit_data", "stock_event", "quarterly_or_irregular", "P1", "U10",
        "broker_research_hypothesis", "Uses shares per holder rather than holder count alone",
        "Use the share count publicly known at the same disclosure date and adjust splits/bonus issues consistently",
        "Float-share definitions change; this is not institutional ownership or proof that a 'main force' accumulated shares",
    ),
    (
        "anu_lhb_net_buy_ratio5", "institutional_behavior", "龙虎榜席位净买入",
        "sum(top5_buy-top5_sell, events in last 5 trading days)/sum(stock total amount over same days); deduplicate stock-day listing reasons",
        "exchange Dragon-Tiger list, seat buy/sell amounts, publication timestamp, total amount",
        "needs_external_pit_data", "stock_event", "daily_event_decay", "P0", "U02,U08,U09",
        "peer_reviewed_mechanism", "No existing seat-level or event-window flow factor",
        "The list is published after close; first usable execution is T+1. Do not aggregate duplicate listing reasons",
        "Only threshold-selected stocks are observed; absence from the list is not zero net buying. Model selection into listing separately",
    ),
    (
        "anu_lhb_inst_net_buy_ratio5", "institutional_behavior", "机构专用席位净买入",
        "sum(institution_seat_buy-sell,5d)/sum(total amount,5d), with missing/no-list kept distinct from zero",
        "Dragon-Tiger list seat labels and amounts",
        "needs_external_pit_data", "stock_event", "daily_event_decay", "P0", "U08,U09",
        "peer_reviewed_mechanism", "Returns-signed amount cannot identify exchange-defined institution seats",
        "Use the seat label published for that day; available after close",
        "Institution-dedicated seats are not all institutions and may include channel/other vehicles; no full holdings inference",
    ),
    (
        "anu_lhb_inst_seat_count5", "institutional_behavior", "机构席位数量/关注度",
        "count(distinct institution seats on buy and sell sides across events in 5d), separated into buy_count and sell_count for testing",
        "Dragon-Tiger list seat-level records",
        "needs_external_pit_data", "stock_event", "daily_event_decay", "P1", "U08,U09",
        "peer_reviewed_mechanism", "Captures breadth of institutional participation, not net amount",
        "Count only publicly listed seats after publication; deduplicate repeated listings",
        "More seats can mean disagreement or liquidity provision; buy and sell counts should not be forced into one sign",
    ),
    (
        "anu_lhb_buy1_concentration", "institutional_behavior", "买一独大/接力脆弱性",
        "largest buy-seat amount / sum(top5 buy-seat amounts) on the latest visible listing; NaN if no qualifying list",
        "Dragon-Tiger list ranked buy seats",
        "needs_external_pit_data", "stock_event", "event", "P1", "U09,U26",
        "community_hypothesis", "Existing volume concentration is across days, not across seats",
        "Event feature only after evening publication; do not set unlisted stocks to zero",
        "The 'one dominant buyer next sells' claim is community folklore until tested with completed seat histories",
    ),
    (
        "anu_lhb_seat_historical_car5", "institutional_behavior", "游资席位历史战绩",
        "for each current buy seat, weighted mean of its prior completed 5-day abnormal returns after past listings; only events whose outcome ended by t",
        "seat identity/history, past listing events, adjusted returns and benchmark, publication timestamps",
        "needs_external_pit_data", "stock_event", "event", "P1", "U08,U09,U26",
        "community_hypothesis", "Uses a seat-specific trailing track record rather than today's net buy alone",
        "No current event's future five-day return may enter its own score; require minimum completed events and shrink toward zero",
        "Seat identity can be shared by many accounts and changes over time; survivorship and successful-seat selection are severe",
    ),
    (
        "anu_block_discount20", "institutional_behavior", "大宗交易折价/急售",
        "sum(block_amount_j*(block_price_j/event_close_j-1), last20d)/sum(block_amount_j,last20d)",
        "exchange block-trade price/amount, same-day close, publication time",
        "needs_external_pit_data", "stock_event", "daily_event_decay", "P0", "U13",
        "peer_reviewed_mechanism", "No block-market price/quantity factor exists in daily auction OHLCV",
        "Use only published block trades; event_close is same-day known close and no future return enters the discount",
        "Discount reflects liquidity, seller urgency and counterparty bargaining; block trades are excluded from some intraday statistics",
    ),
    (
        "anu_block_value_ratio20", "institutional_behavior", "大宗成交冲击/减持供给",
        "sum(block_amount,20)/sum(auction_amount,20), optionally separated into premium/discount and buyer-type buckets",
        "block and auction turnover, share adjustments",
        "needs_external_pit_data", "stock_daily", "daily_event_decay", "P1", "U13",
        "peer_reviewed_mechanism", "Existing amount factors use only the consolidated daily amount and no block venue",
        "Respect exchange publication timing and historical inclusion rules in total volume",
        "A high ratio may anticipate supply or simply reflect negotiated liquidity; do not equate every block seller with a controlling shareholder",
    ),
    (
        "anu_insider_net_buy_ratio60", "institutional_behavior", "董监高/内部人增减持",
        "sum(insider_buy_amount-sell_amount,60)/float_market_cap_t; separate purchase, sale and planned-versus-executed fields",
        "director/supervisor/senior-management trades, announcement time, float market cap, corporate actions",
        "needs_external_pit_data", "stock_event", "daily_event_decay", "P0", "U14,U17",
        "peer_reviewed_mechanism", "No insider-transaction factor in the current library",
        "Align to first public announcement/availability, not transaction date; preplanned plans must not be treated as executed trades",
        "Sales can be liquidity/diversification rather than negative information; enforcement and disclosure rules changed over time",
    ),
    (
        "anu_lockup_pressure60", "institutional_behavior", "解禁/潜在减持供给",
        "scheduled shares unlocking in (t,t+60] as known at t / current float shares; separate IPO, private-placement and controlling-shareholder unlocks",
        "PIT lockup schedule, announcement revisions, share capital and corporate actions",
        "needs_external_pit_data", "stock_event", "daily", "P1", "U13",
        "peer_reviewed_mechanism", "No future share-supply calendar factor; price drawdown and volume factors do not represent scheduled supply",
        "Future unlock dates are known calendars, not future prices; use only schedule versions and share counts available at t",
        "Unlock does not mean actual selling; investor type, pledge status and subsequent reduction plans matter",
    ),
    (
        "anu_inst_ownership_change", "institutional_behavior", "机构持股变化",
        "latest publicly visible aggregate institution shares/float shares minus previous visible ratio, by fund/QFII/insurance/broker category",
        "PIT institutional holdings, report and announcement dates, share class/float definitions",
        "needs_external_pit_data", "stock_event", "quarterly", "P1", "U27",
        "peer_reviewed_mechanism", "Dragon-Tiger seats cover only listed events; this covers periodic holdings",
        "Effective at disclosure/availability, not quarter-end; do not combine categories with different disclosure frequencies without a panel-availability flag",
        "Quarterly holdings are stale and incomplete; fund reports and top-ten holders are not the full institutional universe",
    ),
    (
        "anu_lhb_seat_network_centrality", "institutional_behavior", "游资网络/席位联动",
        "for current buyer seats, amount-weighted trailing 60-day seat co-listing network centrality; graph edges use only listings published before t",
        "history of Dragon-Tiger seats and stock-day listings",
        "needs_external_pit_data", "stock_event", "event", "P2", "U26",
        "exchange_research_hypothesis", "Uses cross-stock seat relationships, not a single stock's net buy",
        "Rebuild graph with an as-of cutoff and exclude current/future co-listings from centrality used on that same event",
        "Central seats may be large brokerage branches rather than coordinated groups; centrality is not evidence of collusion",
    ),
    (
        "anu_margin_balance_change20", "leverage_northbound", "融资盘追涨/去杠杆",
        "(financing_balance_t-financing_balance_{t-20})/float_market_cap_t; publication lag applied",
        "exchange stock-level financing balance, float market cap, eligibility history",
        "needs_external_pit_data", "stock_daily", "daily", "P1", "U12",
        "peer_reviewed_mechanism", "No margin-financing input in existing price/volume factors",
        "Use the balance only after its exchange publication timestamp; eligibility changes and missing days are not zero balances",
        "Research often finds weak cross-sectional financing predictability; test as crowding/reversal and leverage-risk interaction",
    ),
    (
        "anu_margin_repayment_days20", "leverage_northbound", "融资回补/成交消化天数",
        "financing_balance_t / mean(daily traded amount,20), equivalently financing ratio divided by average turnover under a consistent float denominator",
        "financing balance, daily amount, eligibility history",
        "needs_external_pit_data", "stock_daily", "daily", "P1", "U12",
        "peer_reviewed_mechanism", "Not the same as amount-based Amihud or volume ratios; numerator is outstanding leverage stock",
        "Use published balances and trailing 20-day amount only; zero/NaN amounts produce missing values",
        "Called a repayment-days proxy but actual repayment behavior is unobserved; verify units and exchange definitions",
    ),
    (
        "anu_short_balance_ratio20", "leverage_northbound", "融券/空头拥挤",
        "mean(securities_lending_balance/float_market_cap,20); also test 5-day change in balance/ADV20",
        "securities lending balance and shares, float market cap, eligibility and suspension rules",
        "needs_external_pit_data", "stock_daily", "daily", "P1", "U12",
        "peer_reviewed_mechanism", "No short-interest variable in the current library",
        "Apply publication lag and preserve missing due to non-eligible or no-data, rather than filling zero",
        "Series are sparse and affected by securities supply, T+0 rules and strategic reporting; not a pure bearish sentiment measure",
    ),
    (
        "anu_northbound_quarter_holding_change", "leverage_northbound", "北向持股变化",
        "latest published quarterly northbound aggregate holding shares minus prior quarter, divided by float shares; no daily interpolation",
        "post-2024 quarterly HKCC holdings, publication date, historical pre-2024 daily series separately flagged",
        "needs_external_pit_data", "stock_event", "quarterly", "P2", "U15",
        "official_rule_change", "Existing catalog has no northbound factor; old daily formulas are invalid after disclosure changes",
        "Use each quarterly observation only after its scheduled public release; segment pre/post 2024-05-13 disclosure regimes",
        "Northbound holdings include custody for many investors; quarterly data cannot support daily 'smart money' flow claims",
    ),
    (
        "anu_small_float_size", "speculation_theme", "炒小/壳偏好基准",
        "-log(estimated_float_market_cap_t), with the existing amount/volume*outstanding_share estimate or an audited float-share input",
        "close or VWAP, outstanding shares, amount/volume for the current approximation",
        "pilot_existing_panel", "stock_daily", "daily", "P0", "U01",
        "official_enforcement_mechanism", "Size is already used in neutralization but is not a separate alpha candidate; must be compared with the size baseline",
        "Shares must be known at t and corporate-action consistent; no current share count backfill",
        "A raw small-cap premium may be a liquidity/size beta and is not evidence that any stock is manipulated",
    ),
    (
        "anu_low_price_lottery_interaction20", "speculation_theme", "低价+彩票偏好/炒差",
        "mean of cross-sectional percentile ranks(-log(close), max(C/C_prev-1,20)); alternatively residualize MAX against size before interaction",
        "unadjusted or consistently adjusted close, daily returns, listing/board status",
        "pilot_existing_panel", "stock_daily", "daily", "P2", "U06,U30",
        "peer_reviewed_mechanism", "JKP prc/rmax and ash_max_intraday_return20 already cover components; only the interaction is new",
        "Use t-close information and no future returns; compute ranks within a predefined tradable universe",
        "Expected incremental value may vanish after size, price and MAX controls; do not double count it as a wholly new anomaly",
    ),
    (
        "anu_loss_small_high_pb", "speculation_theme", "炒亏/炒差/壳价值",
        "mean of percentile ranks(-log(float_mcap), PB, 1[net_income_ttm<0]); test loss flag and PB separately before using the composite",
        "PIT earnings, book equity, market cap, announcement dates, ST/delisting-risk status",
        "needs_external_pit_data", "stock_daily", "daily_with_pit_fundamentals", "P1", "U01",
        "official_enforcement_mechanism", "Existing JKP fundamental adapters require PIT data; this explicitly targets poor-quality speculative stocks",
        "Use original announced financials available by t, not report-period values or later restatements",
        "Loss/PB can reflect early-stage firms or financial distress; delisting and survival bias make long-only tests especially dangerous",
    ),
    (
        "anu_st_risk_flag", "speculation_theme", "ST/*ST/退市风险警示",
        "1 if the stock carries ST/*ST or another exchange-defined delisting-risk warning at t, else 0; separate warning type and recency",
        "exchange name/risk-warning history, announcement effective dates, delisting/listing status",
        "needs_event_and_text_data", "stock_daily", "daily", "P0", "U01",
        "official_rule_or_enforcement", "Existing code only approximates different limit thresholds and has no risk-status history",
        "Apply status on its effective trading date, not the report period or a downloaded current name; include delisted stocks",
        "Primarily a risk filter/event variable; ST/摘帽 strategies require exact limit rules, liquidity and delisting treatment",
    ),
    (
        "anu_new_stock_speculation60", "speculation_theme", "次新/炒新",
        "1[listing_age<=60] * mean(turnover,20), or separately listing-age dummy and post-IPO abnormal turnover",
        "first listing date, daily turnover/float shares, IPO and corporate-action history",
        "needs_reference_data", "stock_daily", "daily", "P1", "U01",
        "official_enforcement_mechanism", "JKP age is blocked and existing factors do not explicitly identify the post-IPO speculative regime",
        "Listing age and shares known at t; no current listing universe that excludes later-delisted stocks",
        "Initial no-limit days and board rules vary by era; raw returns and turnover need regime-specific treatment",
    ),
    (
        "anu_theme_limit_up_breadth", "speculation_theme", "题材涨停潮/板块龙头",
        "count(U=1 among PIT theme members at t)/count(valid theme members); stock receives its theme value, with leader rank tested separately",
        "PIT concept/theme membership or existing CSRC industry panel, official limit prices",
        "needs_concept_membership_pit", "theme_daily", "daily", "P1", "U01,U04,U28",
        "broker_or_community_hypothesis", "ash_beta60 uses the whole market; this measures speculative breadth within a peer group",
        "Use only memberships and theme mappings publicly available at t; do not assign today's hot concept retroactively",
        "CSRC industry is a coarse proxy for speculative concepts; equal weighting and theme overlap must be handled",
    ),
    (
        "anu_theme_crowding_percentile", "speculation_theme", "题材拥挤/热度",
        "percentile over 250 days of theme_share_t = sum(amount of theme members)/market_amount_t; optionally combine with theme return and breadth",
        "PIT theme membership, member amount, market amount, trading calendar",
        "needs_concept_membership_pit", "theme_daily", "daily", "P1", "U28,U29",
        "broker_research_hypothesis", "Existing amount concentration is stock-level; this is shared theme-level crowding",
        "Membership and historical theme index constituents must be as-of t; avoid using a current hot-theme list for all history",
        "High crowding can signal either continuation or reversal; test interaction with limit breadth and subsequent turnover",
    ),
    (
        "anu_pre_notice_runup20", "regulation_event", "公告前异动/疑似信息泄漏",
        "at the first public announcement t0, CAR[-20,-1] relative to a predeclared market/industry model; assigned to the stock only after t0 public availability",
        "major announcements and precise publication timestamps, adjusted prices, benchmark/industry data",
        "needs_event_and_text_data", "stock_event", "event_post_publication", "P0", "U17,U19",
        "peer_reviewed_mechanism", "Not a generic trailing return: the event-aligned window is known only when the announcement becomes public",
        "Never backfill t0-window values to dates before t0; no future announcement calendar may be used to select pre-event dates",
        "Run-up is not evidence of insider trading and may reflect public leaks, anticipation or sector movement; use as post-event feature/risk label",
    ),
    (
        "anu_pre_notice_abnormal_volume20", "regulation_event", "公告前异常成交",
        "sum(amount[-20,-1])/mean(amount[-120,-21]) or abnormal turnover over the same pre-announcement window; visible only after announcement",
        "announcement timestamps, amount/turnover, benchmark or normal-volume model",
        "needs_event_and_text_data", "stock_event", "event_post_publication", "P1", "U17,U19",
        "peer_reviewed_mechanism", "Event alignment differs from ordinary abnormal-volume factors and must not be backfilled",
        "Compute after the announcement is public; if the announcement is after close, earliest trading use is T+1",
        "Public rumors, block trades and index events can cause volume; only investigated/adjudicated cases can support enforcement labels",
    ),
    (
        "anu_penalty_investigation_event", "regulation_event", "证监会立案/处罚风险",
        "days since first public investigation/penalty announcement, with event type and severity categories; optionally count events in trailing 3 years",
        "CSRC/exchange announcements, stock code, publication date, case type and current status",
        "needs_event_and_text_data", "stock_event", "event", "P0", "U01,U19",
        "official_rule_or_enforcement", "No regulatory event database in the repository",
        "First public disclosure timestamp, not the later penalty decision or offense period; never use final case outcomes as ex-ante features",
        "Only detected/enforced cases are observed;处罚不能代表所有违规，且样本存在执法选择偏差",
    ),
    (
        "anu_inquiry_letter_event", "regulation_event", "交易所问询/监管关注",
        "1 when an inquiry/attention letter is public at t, plus days since receipt/reply and topic-count features parsed from the publicly available text",
        "exchange inquiry letters, receipt/reply announcement times, structured topics",
        "needs_event_and_text_data", "stock_event", "event", "P1", "U18",
        "peer_reviewed_mechanism", "No exchange-letter event or text factor in the current library",
        "Separate letter receipt, company reply and subsequent regulatory decision; each enters only when public",
        "Merger inquiries can differ sharply from financial-report inquiries; category and content matter more than a generic count",
    ),
    (
        "anu_risk_clarification_event", "regulation_event", "异动澄清/蹭热点风险",
        "public abnormal-fluctuation, risk-warning or concept-clarification event indicator and days since event; distinguish confirmation, denial and vague response",
        "company/exchange announcements, publication timestamps, event category and text",
        "needs_event_and_text_data", "stock_event", "event", "P1", "U01,U30",
        "official_media_and_enforcement", "Different from price-based limit counts; uses the issuer's public response",
        "Only the actual public release time; do not infer the event from later media coverage",
        "A clarification may cool a theme or be ignored; text classification requires manual audit and language-version control",
    ),
    (
        "anu_futures_basis_adjusted", "macro_policy", "股指期货升贴水/对冲需求",
        "(F_t-S_t+expected_dividend_points_t)/S_t * 365/days_to_expiry for the predeclared IF/IH/IC/IM contract; report each tenor separately",
        "index futures quotes/settlement, spot index, expiry calendar, PIT dividend forecast, contract roll rules",
        "market_state_data_required", "market_state", "daily", "P0", "U21,U22",
        "peer_reviewed_mechanism", "No futures basis or index-linked hedging factor in the stock library",
        "Use synchronized futures/index values and dividend expectations available at t; no future realized dividends as an ex-ante input",
        "One market-wide value has no stock cross-section; map through PIT index membership/beta or interact with stock characteristics",
    ),
    (
        "anu_futures_basis_term_slope", "macro_policy", "期指期限结构/远期对冲压力",
        "annualized basis of next-quarter contract minus near-month basis, after dividend and expiry adjustments; optionally compute across IF/IC/IM",
        "multiple futures tenors, spot indices, dividend forecasts and roll calendar",
        "market_state_data_required", "market_state", "daily", "P1", "U21",
        "peer_reviewed_mechanism", "Adds term structure rather than another level of the same basis",
        "Use only contracts and quotes observable at t; avoid stitching main contracts without a roll adjustment",
        "Term slope can reflect funding, dividends and liquidity as well as risk appetite; not a direct short signal for every stock",
    ),
    (
        "anu_futures_restriction_regime", "macro_policy", "期指管制/交易制度状态",
        "official effective-date index of margin ratio, intraday position limits and close-today fee for non-hedging accounts; segment easing/tightening regimes",
        "CFFEX notices and effective dates, account/hedging category, contract-specific rules",
        "official_policy_timeline_required", "market_state", "event_regime", "P1", "U20,U22",
        "official_rule_and_peer_reviewed_research", "No policy-regime variable in the current factor set",
        "Apply each rule on its effective trading date; do not use the retrospective compilation date",
        "The 2015 restrictions coincided with a crisis and other policies; regime dummy cannot identify a single causal effect",
    ),
    (
        "anu_monetary_policy_surprise", "macro_policy", "央行沟通/未预期货币政策",
        "announcement value minus pre-announcement consensus or a high-frequency identified surprise; raw rate change and announcement dummy are separate baselines",
        "PIT central-bank announcement calendar/text, consensus or high-frequency rates, release timestamps",
        "market_state_data_required", "market_state", "event", "P2", "U23,U24",
        "peer_reviewed_mechanism", "No monetary surprise factor; a generic '央行宽松' tag would not measure unexpected information",
        "Consensus and market prices must predate the release; use actual release timestamp and no later revised text",
        "Most values are market-wide and sparse; use for timing or interactions, not as a standalone cross-sectional stock rank",
    ),
    (
        "anu_credit_impulse_vintage", "macro_policy", "信用周期/M1-M2/社融脉冲",
        "M1同比-M2同比 or 12-month change in social-financing flow/GDP, calculated from the original vintage actually published at t",
        "PIT macro release database with publication dates and original values, revisions and seasonal adjustments",
        "needs_external_pit_data", "market_state", "monthly", "P2", "U31",
        "broker_research_hypothesis", "No macro liquidity state in the current stock factor library",
        "Align to publication date and preserve original vintages; quarter/month-end values are not available at period end",
        "Revisions and seasonality can dominate; 'wide money' need not imply equity inflows and there is no direct stock cross-section",
    ),
    (
        "anu_policy_theme_exposure_event", "macro_policy", "政策主题受益/受损暴露",
        "after a policy release, sum predeclared thematic relevance scores for each stock (or its PIT industry/concept exposure) times the event's unexpected intensity",
        "official policy text, release time, PIT theme membership, human/validated relevance mapping, event-intensity measure",
        "needs_concept_membership_pit", "policy_interaction", "event", "P1", "U25,U28",
        "official_policy_and_broker_hypothesis", "Existing industry neutralization is not a policy-event exposure signal",
        "Mapping may use only documents and memberships public by t; never assign firms to a policy theme using later performance or current concepts",
        "Announcement is not implementation or actual funding; textual relevance is subjective and requires out-of-sample audit",
    ),
]

_ALLOWED_DATA_STATUS = {
    "pilot_existing_panel",
    "needs_reference_data",
    "needs_minute_or_orderbook",
    "needs_external_pit_data",
    "needs_event_and_text_data",
    "needs_concept_membership_pit",
    "market_state_data_required",
    "official_policy_timeline_required",
}
_ALLOWED_SIGNAL_TYPE = {
    "stock_daily", "stock_event", "theme_daily", "market_state", "policy_interaction",
}
_ALLOWED_PRIORITY = {"P0", "P1", "P2"}

COLUMNS = (
    "name", "theme", "proxy_for", "formula", "required_inputs", "data_status",
    "signal_type", "frequency", "priority", "source_ids", "evidence_level",
    "existing_overlap", "pit_guard", "research_caveat",
)
CANDIDATE_NAMES = [row[0] for row in _DEFS]


def _source_ids() -> set[str]:
    payload = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    return {source["id"] for source in payload["sources"]}


def validate_definitions() -> None:
    if len(_DEFS) != 50 or len(set(CANDIDATE_NAMES)) != 50:
        raise ValueError(f"expected exactly 50 unique unusual candidates, got {len(_DEFS)}")
    known_sources = _source_ids()
    for row in _DEFS:
        if len(row) != len(COLUMNS):
            raise ValueError(f"bad field count for {row[0]}")
        record = dict(zip(COLUMNS, row))
        if not record["name"].startswith("anu_"):
            raise ValueError(f"unexpected factor prefix: {record['name']}")
        for field in ("formula", "required_inputs", "pit_guard", "research_caveat"):
            if not record[field]:
                raise ValueError(f"missing {field} for {record['name']}")
        if record["data_status"] not in _ALLOWED_DATA_STATUS:
            raise ValueError(f"invalid data status for {record['name']}: {record['data_status']}")
        if record["signal_type"] not in _ALLOWED_SIGNAL_TYPE:
            raise ValueError(f"invalid signal type for {record['name']}: {record['signal_type']}")
        if record["priority"] not in _ALLOWED_PRIORITY:
            raise ValueError(f"invalid priority for {record['name']}: {record['priority']}")
        used = set(record["source_ids"].split(","))
        if not used or not used <= known_sources:
            raise ValueError(f"unknown source ids for {record['name']}: {used - known_sources}")


def unusual_candidates_catalog() -> pd.DataFrame:
    validate_definitions()
    rows = []
    for values in _DEFS:
        record = dict(zip(COLUMNS, values))
        source_ids = record["source_ids"].split(",")
        row = {
            "name": record["name"],
            "source": "A-share unusual factor research reserve",
            "formula": record["formula"],
            "required_inputs": record["required_inputs"],
            "frequency": record["frequency"],
            "direction": 0,
            "status": record["data_status"],
            "theme": record["theme"],
            "definition_url": f"catalog/a_share_unusual_sources.json#{source_ids[0]}",
            "notes": ("Formula exists in a_share_unusual_engine.py; real-data coverage depends on the listed inputs and is "
                      "reported per run. Unvalidated, not in strict095/090 and not an assertion of illegal activity"),
            "implementation_status": "formula_implemented_data_dependent",
            "research_basis": record["evidence_level"],
            "source_ids": record["source_ids"],
            "proxy_for": record["proxy_for"],
            "signal_type": record["signal_type"],
            "priority": record["priority"],
            "existing_overlap": record["existing_overlap"],
            "pit_guard": record["pit_guard"],
            "research_caveat": record["research_caveat"],
        }
        rows.append(row)
    return pd.DataFrame(rows)


def write_catalog(path: str | Path | None = None) -> Path:
    target = Path(path) if path else CATALOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    unusual_candidates_catalog().to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
    return target
