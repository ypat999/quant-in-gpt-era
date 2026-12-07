"""Build a searchable local HTML encyclopedia for all registered factors."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts" / "etf_full_factors"


def clean(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def main() -> None:
    path = SOURCE / "factor_encyclopedia.csv"
    if not path.exists():
        path = ROOT / "catalog" / "factor_encyclopedia.csv"
    frame = pd.read_csv(path, dtype=str).fillna("")
    numeric = ["coverage", "ic_mean_test_descriptive", "icir_test_descriptive",
               "ic_mean_train_initial", "observations", "active_dates"]
    for col in numeric:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    cards = {
        "total": len(frame),
        "computed_entry": int(frame.get("computable_entry", "").astype(str).eq("True").sum()),
        "computed_run": int(frame.get("computed", "").astype(str).eq("True").sum()),
        "usable": int(frame.get("etf_model_usable", "").astype(str).eq("True").sum()),
        "blocked": int((~frame.get("computable_entry", "").astype(str).eq("True")).sum()),
    }
    records = []
    for _, row in frame.iterrows():
        record = {key: clean(row.get(key, "")) for key in frame.columns}
        for key in numeric:
            if key in row and pd.notna(row[key]):
                record[key] = float(row[key])
        records.append(record)
    data_json = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")
    themes = sorted({clean(x) for x in frame.get("theme", []) if clean(x)})
    template = r"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>全因子适用场景与收益机制百科</title>
<style>
:root{--bg:#f3f1eb;--paper:#fffdf8;--ink:#1b2733;--muted:#667085;--line:#d8d1c4;--teal:#0f766e;--red:#b42318;--amber:#92400e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1500px;margin:auto;padding:34px 22px 70px}h1{font-size:31px;margin:8px 0}h2{margin-top:34px;border-left:5px solid var(--teal);padding-left:11px}
.muted{color:var(--muted);font-size:13px}.warning{background:#fff7ed;border-left:4px solid var(--amber);padding:13px 17px;margin:18px 0}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}.stat{background:var(--paper);border:1px solid var(--line);border-radius:8px;padding:12px 20px;min-width:130px}.stat b{display:block;font-size:25px}.stat span{color:var(--muted);font-size:12px}
.filters{position:sticky;top:0;z-index:5;background:var(--bg);padding:12px 0;border-bottom:1px solid var(--line);display:grid;grid-template-columns:2fr repeat(5,1fr);gap:9px}
input,select{width:100%;padding:10px;border:1px solid var(--line);border-radius:6px;background:var(--paper);color:var(--ink);font:inherit}
.summary{margin:12px 0;color:var(--muted)}.table-wrap{overflow:auto;background:var(--paper);border:1px solid var(--line);max-height:72vh}
table{border-collapse:collapse;width:100%;min-width:1400px;font-size:12.5px}th{position:sticky;top:0;background:var(--ink);color:#fff;text-align:left;padding:9px;z-index:2;white-space:nowrap}
td{padding:9px;border-bottom:1px solid var(--line);vertical-align:top;min-width:100px;max-width:330px}.name{font-weight:700;color:var(--teal);white-space:nowrap}.formula{font-family:Consolas,monospace;font-size:11.5px;min-width:260px;max-width:430px}.small{font-size:12px;color:var(--muted)}
.tag{display:inline-block;padding:1px 7px;border-radius:10px;background:#e7f5f2;color:var(--teal);white-space:nowrap}.tag.no{background:#fef3f2;color:var(--red)}.tag.warn{background:#fff7ed;color:var(--amber)}
.pos{color:var(--red)}.neg{color:var(--teal)}a{color:var(--teal)}footer{margin-top:32px;color:var(--muted);border-top:1px solid var(--line);padding-top:16px}
@media(max-width:900px){.filters{grid-template-columns:1fr 1fr}main{padding:20px 10px}h1{font-size:25px}}
</style></head><body><main>
<header><div class="muted">FACTOR ATLAS / 528 REGISTERED CANDIDATES</div><h1>全因子适用场景、收益机制与数据门槛</h1>
<p>覆盖 Alpha101、Alpha158、原A股50、 unusual50、JKP153。收益机制是待验证假设，不是收益承诺；实测IC仅对应本次25只ETF/LOF、周度开盘到开盘标签，不能外推到股票或未来。</p></header>
<div class="warning"><b>不要把“公式复杂”当成信息壁垒。</b>公开OHLCV因子容易同质化；真正的差异更可能来自合法PIT财务、行业成分、资金流、事件原文、订单簿等数据。标为阻断的因子没有用0或虚构值补齐。测试期描述统计不能用于再次挑选“测试期最强因子”。</div>
<div class="stats" id="stats"></div>
<div class="filters"><input id="q" placeholder="搜索因子名、公式、场景、盈亏机制、失效原因…">
<select id="family"><option value="">全部因子族</option></select>
<select id="theme"><option value="">全部主题</option></select>
<select id="scene"><option value="">全部用途</option><option value="动量">趋势/动量</option><option value="反转">反转/修正</option><option value="隔夜">隔夜/日内</option><option value="波动">波动/尾部</option><option value="流动性">流动性/冲击</option><option value="成交量">量能/换手</option><option value="价值">估值/价值</option><option value="质量">质量/盈利</option><option value="增长">成长/投资</option><option value="杠杆">杠杆/财务风险</option><option value="事件">公告/事件</option><option value="龙虎榜">龙虎榜/席位</option><option value="股东">股东/机构</option><option value="宏观">宏观/政策/期货</option><option value="季节">日历/季节性</option></select>
<select id="etf"><option value="">全部ETF建议</option><option value="优先尝试">优先尝试</option><option value="谨慎尝试">谨慎尝试</option><option value="仅股票">仅股票/事件研究</option><option value="不适用">不适用/缺数据</option></select>
<select id="status"><option value="">全部运行状态</option><option value="usable">本次ETF可用</option><option value="computed">已计算但稀疏</option><option value="error">计算失败/缺输入</option><option value="blocked">注册表阻断</option></select></div>
<div class="summary" id="summary"></div>
<div class="table-wrap"><table><thead><tr><th>因子 / 族 / 主题</th><th>公式与数据依赖</th><th>适用场景</th><th>潜在收益与亏损机制</th><th>失效环境 / 注意事项</th><th>推荐用法 / ETF优先级</th><th>信息来源与数据壁垒</th><th>本次ETF实测</th></tr></thead><tbody id="rows"></tbody></table></div>
<footer>静态目录：catalog/factor_encyclopedia.csv · 运行审计：artifacts/etf_full_factors/factor_run_audit.csv。历史回测不构成投资建议。</footer>
</main><script>
const DATA=__DATA__;
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=(x,d=2)=>Number.isFinite(+x)?(+x*100).toFixed(d)+'%':'—';
const num=(x,d=3)=>Number.isFinite(+x)?(+x).toFixed(d):'—';
$('stats').innerHTML=[['total','注册因子'],['computed_entry','计算入口'],['computed_run','本次产出'],['usable','本次ETF可用'],['blocked','数据阻断']].map(([k,l])=>`<div class="stat"><b>${__CARDS__[k]}</b><span>${l}</span></div>`).join('');
const families=[...new Set(DATA.map(x=>x.family).filter(Boolean))].sort();
$('family').innerHTML+=families.map(x=>`<option value="${esc(x)}">${esc(x)}</option>`).join('');
const themes=[...new Set(DATA.map(x=>x.theme).filter(Boolean))].sort();
$('theme').innerHTML+=themes.map(x=>`<option value="${esc(x)}">${esc(x)}</option>`).join('');
function status(x){if(x.etf_model_usable==='True')return'usable';if(x.computed==='True')return'computed';if(x.attempted==='True')return'error';return'blocked'}
function row(x){const st=status(x);const err=x.error?`<div class="small">${esc(x.error).slice(0,260)}</div>`:'';
const ic=Number(x.ic_mean_test_descriptive);const icl=Number.isFinite(ic)?(ic>0?'pos':'neg'):'';
return `<tr><td><div class="name">${esc(x.name)}</div><span class="tag">${esc(x.family)}</span><div class="small">${esc(x.theme)}</div></td>
<td><div class="formula">${esc(x.formula||'公式见定义链接')}</div><div class="small">依赖：${esc(x.required_inputs||x.missing_inputs)} ${x.definition_url?`<a href="${esc(x.definition_url)}" target="_blank" rel="noreferrer">来源</a>`:''}</div></td>
<td>${esc(x.scenario)}<div class="small"><b>适合状态：</b>${esc(x.suitable_regimes)}</div></td>
<td>${esc(x.profit_logic)}</td><td>${esc(x.failure_modes)}<div class="small">${esc(x.novelty_note)}</div></td>
<td>${esc(x.recommended_use)}<br><span class="tag ${x.etf_prior.includes('不适用')||x.etf_prior.includes('仅股票')?'no':x.etf_prior.includes('谨慎')?'warn':''}">${esc(x.etf_prior)}</span><div class="small">${esc(x.data_moat)}</div></td>
<td>${esc(x.information_source)}<div class="small">${esc(x.pit_guard||x.notes)}</div></td>
<td><span class="tag ${st==='usable'?'':st==='error'||st==='blocked'?'no':'warn'}">${{usable:'ETF可用',computed:'稀疏/有限',error:'计算失败',blocked:'注册阻断'}[st]}</span>
<div class="small">覆盖 ${pct(x.coverage)} · 活跃日 ${esc(x.active_dates||'0')}</div><div>测试期IC <b class="${icl}">${num(ic)}</b></div><div class="small">ICIR ${num(x.icir_test_descriptive)} · ${esc(x.ic_weeks_test_descriptive||'0')}周</div>${err}</td></tr>`}
function render(){const q=$('q').value.trim().toLowerCase(),f=$('family').value,t=$('theme').value,sc=$('scene').value,e=$('etf').value,s=$('status').value;
const filtered=DATA.filter(x=>(!q||JSON.stringify(x).toLowerCase().includes(q))&&(!f||x.family===f)&&(!t||x.theme===t)&&(!sc||(x.scenario+x.profit_logic+x.theme).includes(sc))&&(!e||x.etf_prior.includes(e))&&(!s||status(x)===s));
$('summary').textContent=`显示 ${filtered.length} / ${DATA.length} 个因子。IC为测试期描述统计，仅用于了解本次数据覆盖，不代表训练期选择或未来收益。`;
$('rows').innerHTML=filtered.slice(0,1200).map(row).join('')+(filtered.length>1200?'<tr><td colspan="8">结果超过1200行，请用关键词或筛选器缩小范围。</td></tr>':'');}
['q','family','theme','scene','etf','status'].forEach(id=>$(id).addEventListener(id==='q'?'input':'change',render));render();
</script></body></html>"""
    text = template.replace("__DATA__", data_json).replace("__CARDS__", json.dumps(cards))
    target = SOURCE / "factor_encyclopedia.html"
    target.write_text(text, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
