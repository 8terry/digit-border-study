"""生成可离线查看的配对结果。数据完全来自给定的预测表和 load_digits。"""
import json
from pathlib import Path
import argparse
import pandas as pd
from sklearn.datasets import load_digits
from experiment import ROOT

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>手写数字识别 · 配对样本复核</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f7f8;color:#162d40;font:16px/1.6 "Microsoft YaHei","PingFang SC",sans-serif}
main{max-width:840px;margin:32px auto;padding:0 24px}
h1{font-size:clamp(22px,4vw,32px);margin:0 0 8px;letter-spacing:.02em}
small{color:#056960;font-size:14px;font-weight:700}
p{margin:2px 0 18px;color:#526474}button, input,select{font:inherit;background:white;color:#18384d;border:1px solid #c2d1d8;padding:6px 11px;border-radius:6px;min-height:40px}
button{cursor:pointer}button:hover{border-color:#06756e;background:#e9f7f4}button:disabled{opacity:.5;cursor:auto}
nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0}label{white-space:nowrap}
input{width:94px}article{border:1px solid #d9e2e6;background:white;border-radius:12px;padding:20px 26px;margin-top:18px}
header{display:flex;align-items:center;justify-content:space-between;color:#495e72;font-size:15px}
#truth{font-size:20px;color:#172f40}
table{border-collapse:collapse;width:100%;table-layout:fixed;text-align:center;margin:16px 0 12px}
td,th{padding:10px 4px}tbody tr{border-top:1px solid #d9e5ea}tbody th{text-align:left}
th{font-weight:500;font-size:15px}canvas{display:block;width:min(100%,145px);margin:0 auto 6px;image-rendering:pixelated}
b{font-size:21px}td span{display:inline-block;font-variant-numeric:tabular-nums;margin-left:6px;font-size:14px}
.ok{color:#057265}.bad{color:#a74320}.review{background:#e8f3f2;padding:12px 14px;color:#185851;border-radius:6px;font-size:15px}
footer{margin:20px 0;font-size:13px;color:#536578}a{color:#066b65}
@media(max-width:560px){main{margin:14px 0;padding:0 12px}body{font-size:14px}article{padding:15px 10px}
td span{display:block;margin:0}header,th{font-size:13px}td{padding:7px 0}nav{gap:5px}button,select{padding:5px 8px}
#truth{font-size:17px}canvas{width:95%}}
</style>
<main><small>深度学习课程设计　配对实验</small><h1>同一个数字，边线换边会改判吗？</h1>
<p>左、右版本的中心笔画完全相同。选择样本和训练种子，对照两种模型的折外预测。</p>
<nav><label>样本编号 <input id="id" type="number" min="0" max="1796" value="12"></label>
<button id="prev">上一张</button><button id="next">下一张</button>
<label>训练种子 <select id="seed"></select></label></nav>
<nav><button id="success">图 1 样本 12</button><button id="fail">稳定错例 5</button>
<button id="changed">下一个基线改判样本</button></nav>
<article aria-live="polite"><header><strong id="truth"></strong><span id="info"></span></header>
<table><thead><tr><th>模型与输入</th>
<th><canvas id="left" width="10" height="8" aria-label="左边线数字"></canvas>左边线</th>
<th><canvas id="right" width="10" height="8" aria-label="右边线数字"></canvas>右边线</th></tr></thead>
<tbody id="rows"></tbody></table>
<div class="review" id="note"></div></article>
<footer>数字旁的百分比为模型赋给所选类别的概率。绿色表示命中，棕色表示错误。数据来自已保存的配对预测，不会在浏览器内重新训练。样本编号为 0 至 1796。<br>
原始数字来自 E. Alpaydin 与 C. Kaynak 的 <a href="https://doi.org/10.24432/C50P49">UCI 手写数字数据集</a>（1998，<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>），通过 scikit-learn 读取并合成左右边线。</footer></main>
<script>
const data=__DATA__, q=id=>document.getElementById(id);
const seeds=Object.keys(data.models);
seeds.forEach(s=>q('seed').add(new Option(s,s)));
let index=12;
function image(side){
 const ctx=q(side?'right':'left').getContext('2d'), raster=data.x[index];
 for(let r=0;r<8;r++)for(let c=0;c<10;c++){
 const t=(c===0||c===9)?Number(c===9*side):raster[r*8+c-1]/16;
 const v=[242,245,247].map((e,i)=>Math.round(e*(1-t)+[24,46,64][i]*t));
 ctx.fillStyle='rgb('+v.join(',')+')';ctx.fillRect(c,r,1,1);
 }}
function show(n){
 index=Math.max(0,Math.min(1796,Math.round(Number(n))||0));
 const y=data.y[index], seed=q('seed').value, both=data.models[seed];
 q('id').value=index;q('prev').disabled=!index;q('next').disabled=index===1796;
 q('info').textContent='样本 '+index+'　测试折 '+data.fold[index];q('truth').textContent='真实数字 '+y;
 image(0);image(1);
 q('rows').innerHTML=both.map((a,k)=>{
 const x=a[index], td=s=>'<td class="'+(x[s]===y?'ok':'bad')+'"><b>'+x[s]+'</b><span>'+x[2+s].toFixed(1)+'%</span></td>';
 return '<tr><th>'+['固定偏置','逐轮随机'][k]+'</th>'+td(y%2)+td(1-y%2)+'</tr>';
 }).join('');
 q('note').textContent=both.map((a,k)=>{
 const x=a[index];return ['固定偏置组','逐轮随机组'][k]+(x[0]!==x[1]?'换边后改判':x[0]===y?'两侧都识别正确':'两侧都识别成了 '+x[0])+'。'
 }).join(' ');
}
q('prev').onclick=()=>show(index-1);q('next').onclick=()=>show(index+1);
q('id').onchange=e=>show(e.target.value);q('seed').onchange=()=>show(index);
q('id').onkeydown=e=>{if(e.key==='Enter')show(e.target.value)};
function example(i){q('seed').value='7';show(i)}
q('success').onclick=()=>example(12); q('fail').onclick=()=>example(5);
q('changed').onclick=()=>{const rows=data.models[q('seed').value][0];
 for(let j=1;j<=rows.length;j++){const i=(index+j)%rows.length; if(rows[i][0]!==rows[i][1]){show(i);break}}};
show(index);
</script></html>"""


def build(folder):
    df = pd.read_csv(folder / "predictions.csv")
    ds = load_digits()
    records = {}
    for seed in sorted(df.seed.unique()):
        rows = []
        for mode in ["fixed98", "resample"]:
            d = df[(df["mode"]==mode) & (df.seed==seed)].sort_values("sample")
            assert d["sample"].tolist() == list(range(1797))
            rows.append([[r.pred_m, r.pred_r, round(100*r.confidence_m,5),
                          round(100*r.confidence_r,5)] for r in d.itertuples(index=False)])
        records[str(seed)] = rows
    data = dict(x=ds.data.astype(int).tolist(), y=ds.target.tolist(), fold=d.fold.tolist(), models=records)
    html = PAGE.replace("__DATA__",json.dumps(data,separators=(",",":")))
    (folder/"samples.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    build(parser.parse_args().out)
