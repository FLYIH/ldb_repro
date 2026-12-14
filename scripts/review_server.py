"""Local review / labelling page for all result CSVs (Table 1, RQ1, tune grids).

  python scripts/review_server.py [--port 8765]
  then open http://localhost:8765  (VS Code Remote forwards the port automatically; or ssh -L 8765:localhost:8765)

Shows source | edited image (mask outline toggle), instruction, prompts, metrics and judge verdicts, with filters.
Labels (成功 / 失敗 / 不確定) are appended to results/human_labels.csv (last label per reviewer and row wins).
Blind mode hides every automatic score, for the Cohen's kappa calibration of the VLM judge.
Binds to 127.0.0.1 only; serves image files from results/ only.  Data stays on this machine (PIE-Bench licence)."""
import argparse, csv, glob, io, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np, pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from ldb.pie_bench import mask_decode  # noqa: E402

RES = os.path.join(ROOT, "results")
LABELS = os.path.join(RES, "human_labels.csv")
PIE = os.path.join(ROOT, "data/PIE-Bench/mapping_file.json")
mapping = json.load(open(PIE)) if os.path.exists(PIE) else {}
lock = threading.Lock()
mask_cache = {}

SHOW = ["id", "method", "group", "type", "n", "alpha", "CS", "CS_L", "CS_D", "LPIPS_bg", "PSNR_bg", "sec",
        "p_vlm", "p_vlm_v1", "p_art", "dmask", "success", "success_vlm", "success_strict", "src_prompt", "tgt_prompt"]


def experiments():
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, "*", "rows.csv")) + glob.glob(os.path.join(RES, "*", "grid.csv"))):
        out[os.path.basename(os.path.dirname(f))] = f
    return out


def load_exp(name):
    f = experiments()[name]
    df = pd.read_csv(f, dtype={"id": str})
    if "id" in df: df["id"] = df["id"].str.zfill(12)
    rows = []
    for _, r in df.iterrows():
        img = r["img"]
        src = r["src_img"] if "src_img" in df and isinstance(r.get("src_img"), str) else os.path.join(os.path.dirname(img), "source.png")
        e = mapping.get(r.get("id"), {})
        d = {k: (None if pd.isna(r[k]) else (r[k].item() if hasattr(r[k], "item") else r[k])) for k in SHOW if k in df}
        for k in ["success", "success_vlm", "success_strict"]:
            if k in d and d[k] is not None: d[k] = str(d[k]).lower() == "true"
        d.update(key=img, img=img, src=src, instruction=e.get("editing_instruction", ""),
                 type_id=e.get("editing_type_id", ""), has_mask=bool(e))
        rows.append(d)
    return rows


def read_labels():
    if not os.path.exists(LABELS): return []
    with open(LABELS, newline="") as fh: return list(csv.DictReader(fh))


PAGE = r"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>LDB 結果人工審核</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e2e2e0;--ok:#1b7f4b;--bad:#b3261e;--unk:#8a6d00;--acc:#2f5bd3}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Noto Sans TC",sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
header h1{font-size:16px;margin:0 12px 0 0}
label.f{display:flex;flex-direction:column;font-size:11px;color:var(--mute)}
select,input[type=text],input[type=number]{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:#fff;min-width:90px}
button{font:inherit;padding:5px 10px;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer}
button:hover{border-color:#bbb}button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
#stats{padding:8px 16px;background:#fff;border-bottom:1px solid var(--line);font-size:13px;color:var(--mute)}
#stats b{color:var(--ink)}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px;padding:14px 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;outline:none}
.card.sel{box-shadow:0 0 0 3px var(--acc)}
.card.lab-S{border-left:6px solid var(--ok)}.card.lab-F{border-left:6px solid var(--bad)}.card.lab-U{border-left:6px solid var(--unk)}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:2px;background:#000;position:relative}
.imgs figure{margin:0;position:relative}.imgs img{width:100%;display:block;aspect-ratio:1/1;object-fit:cover}
.imgs figcaption{position:absolute;left:4px;top:4px;background:#000a;color:#fff;font-size:11px;padding:1px 5px;border-radius:4px}
.mask{position:absolute;inset:0;pointer-events:none;mix-blend-mode:normal;opacity:.55;display:none}
body.showmask .mask{display:block}
.body{padding:8px 10px}
.instr{font-weight:600;margin-bottom:2px}.prompts{color:var(--mute);font-size:12px}
.meta{display:flex;flex-wrap:wrap;gap:4px 10px;margin-top:6px;font-size:12px;font-variant-numeric:tabular-nums}
.meta span{color:var(--mute)}.meta b{color:var(--ink);font-weight:600}
.verd{display:flex;gap:6px;margin-top:6px;flex-wrap:wrap}
.pill{font-size:11px;padding:1px 7px;border-radius:999px;border:1px solid}
.pill.t{color:var(--ok);border-color:var(--ok)}.pill.f{color:var(--bad);border-color:var(--bad)}
.lab{display:flex;gap:6px;margin-top:8px;align-items:center}
.lab button.S.on{background:var(--ok);border-color:var(--ok)}.lab button.F.on{background:var(--bad);border-color:var(--bad)}.lab button.U.on{background:var(--unk);border-color:var(--unk)}
.lab input{flex:1;min-width:0}
body.blind .score{display:none}
#pager{display:flex;gap:8px;align-items:center;justify-content:center;padding:10px 0 30px}
.help{font-size:11px;color:var(--mute)}
</style></head><body>
<header>
 <h1>LDB 結果人工審核</h1>
 <label class="f">實驗<select id="exp"></select></label>
 <label class="f">方法<select id="f_method"></select></label>
 <label class="f">任務群組<select id="f_group"></select></label>
 <label class="f">n<select id="f_n"></select></label>
 <label class="f">α<select id="f_alpha"></select></label>
 <label class="f">VLM 判定<select id="f_vlm"><option value="">全部</option><option value="1">成功</option><option value="0">失敗</option></select></label>
 <label class="f">strict 判定<select id="f_strict"><option value="">全部</option><option value="1">成功</option><option value="0">失敗</option></select></label>
 <label class="f">我的標註<select id="f_lab"><option value="">全部</option><option value="none">未標</option><option value="S">成功</option><option value="F">失敗</option><option value="U">不確定</option></select></label>
 <label class="f">搜尋（id／指令）<input type="text" id="f_q" size="14"></label>
 <label class="f">排序<select id="sort"><option value="">原順序</option><option value="p_vlm">p_vlm 高→低</option><option value="p_vlm_asc">p_vlm 低→高</option><option value="dmask">dmask 低→高</option><option value="random">隨機（固定種子）</option></select></label>
 <label class="f">審核者<input type="text" id="reviewer" size="8" placeholder="名字"></label>
 <button id="b_mask">遮罩</button>
 <button id="b_blind" title="隱藏所有自動分數，用於校準">盲審</button>
 <label class="f">抽樣張數<input type="number" id="sample_n" value="0" min="0" style="width:70px" title="0 = 全部；>0 = 依目前篩選隨機抽 N 張（固定種子）"></label>
 <span class="help">快捷鍵：點選卡片後 1＝成功 2＝失敗 3＝不確定，J/K 下一張／上一張</span>
</header>
<div id="stats"></div>
<main id="grid"></main>
<div id="pager"><button id="prev">上一頁</button><span id="pinfo"></span><button id="next">下一頁</button>
 <label class="f" style="flex-direction:row;gap:6px;align-items:center">每頁<select id="per"><option>12</option><option selected>24</option><option>48</option><option>96</option></select></label></div>
<script>
const $=s=>document.querySelector(s);let ROWS=[],VIEW=[],LABELS={},page=0,sel=-1;
const LS=localStorage;$('#reviewer').value=LS.getItem('reviewer')||'';
$('#reviewer').onchange=e=>{LS.setItem('reviewer',e.target.value.trim());loadLabels()};
const lname={S:'成功',F:'失敗',U:'不確定'};
function fmt(v,d=3){return v==null?'–':(typeof v=='number'?(Math.abs(v)>=100?v.toFixed(1):v.toFixed(d)):v)}
function rng(seed){return()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
async function init(){const m=await (await fetch('api/meta')).json();
 $('#exp').innerHTML=m.experiments.map(e=>`<option>${e}</option>`).join('');
 const last=LS.getItem('exp');if(last&&m.experiments.includes(last))$('#exp').value=last;await loadExp()}
async function loadExp(){LS.setItem('exp',$('#exp').value);ROWS=await (await fetch('api/rows?exp='+encodeURIComponent($('#exp').value))).json();
 for(const [k,id] of [['method','#f_method'],['group','#f_group'],['n','#f_n'],['alpha','#f_alpha']]){
  const vals=[...new Set(ROWS.map(r=>r[k]??r[k==='group'?'type':k]).filter(v=>v!=null&&v!==''))].sort((a,b)=>a>b?1:-1);
  $(id).innerHTML='<option value="">全部</option>'+vals.map(v=>`<option>${v}</option>`).join('');$(id).disabled=!vals.length}
 await loadLabels()}
async function loadLabels(){const L=await (await fetch('api/labels')).json();LABELS={};const me=$('#reviewer').value.trim();
 for(const l of L){if(l.exp!==$('#exp').value)continue;if(me&&l.reviewer!==me)continue;LABELS[l.key]=l}page=0;apply()}
function apply(){const q=$('#f_q').value.trim().toLowerCase();const g=r=>r.group??r.type;
 let v=ROWS.filter(r=>(!$('#f_method').value||String(r.method)===$('#f_method').value)&&(!$('#f_group').value||String(g(r))===$('#f_group').value)
  &&(!$('#f_n').value||String(r.n)===$('#f_n').value)&&(!$('#f_alpha').value||String(r.alpha)===$('#f_alpha').value)
  &&(!$('#f_vlm').value||(r.success_vlm===($('#f_vlm').value==='1')))&&(!$('#f_strict').value||(r.success_strict===($('#f_strict').value==='1')))
  &&(!q||String(r.id).includes(q)||(r.instruction||'').toLowerCase().includes(q))
  &&(!$('#f_lab').value||($('#f_lab').value==='none'?!LABELS[r.key]:(LABELS[r.key]&&LABELS[r.key].label===$('#f_lab').value))));
 const s=$('#sort').value,N=+$('#sample_n').value||0;
 if(s==='random'||N>0){const R=rng(12345);v=v.map(r=>[R(),r]).sort((a,b)=>a[0]-b[0]).map(x=>x[1]);if(N>0)v=v.slice(0,N)}
 if(s==='p_vlm')v.sort((a,b)=>(b.p_vlm??-1)-(a.p_vlm??-1));if(s==='p_vlm_asc')v.sort((a,b)=>(a.p_vlm??9)-(b.p_vlm??9));if(s==='dmask')v.sort((a,b)=>(a.dmask??9)-(b.dmask??9));
 VIEW=v;render();stats()}
function card(r,i){const L=LABELS[r.key],lab=L?L.label:'';const g=r.group??r.type??'';
 const pill=(k,t)=>r[k]==null?'':`<span class="pill score ${r[k]?'t':'f'}">${t}：${r[k]?'成功':'失敗'}</span>`;
 const met=[['方法',r.method],['群組',g],['n',r.n],['α',r.alpha]].filter(x=>x[1]!=null&&x[1]!=='').map(x=>`<span>${x[0]} <b>${x[1]}</b></span>`).join('');
 const sc=[['p_vlm',r.p_vlm],['p_art',r.p_art],['dmask',r.dmask],['CS_D',r.CS_D],['LPIPS',r.LPIPS_bg],['p_vlm_v1',r.p_vlm_v1]].filter(x=>x[1]!=null).map(x=>`<span class="score">${x[0]} <b>${fmt(x[1])}</b></span>`).join('');
 return `<div class="card ${lab?'lab-'+lab:''} ${i===sel?'sel':''}" tabindex="0" data-i="${i}">
 <div class="imgs"><figure><img loading="lazy" src="img?p=${encodeURIComponent(r.src)}"><figcaption>原圖</figcaption>${r.has_mask?`<img class="mask" loading="lazy" src="mask?id=${r.id}">`:''}</figure>
 <figure><img loading="lazy" src="img?p=${encodeURIComponent(r.img)}"><figcaption>編輯後</figcaption>${r.has_mask?`<img class="mask" loading="lazy" src="mask?id=${r.id}">`:''}</figure></div>
 <div class="body"><div class="instr">${r.instruction||'(無指令)'}</div>
 <div class="prompts">${r.src_prompt??''} → ${r.tgt_prompt??''}</div>
 <div class="meta"><span>id <b>${r.id??''}</b></span>${met}${sc}</div>
 <div class="verd">${pill('success_vlm','VLM')}${pill('success_strict','strict')}${pill('success','CLIP')}</div>
 <div class="lab"><button class="S ${lab==='S'?'on':''}" data-l="S">1 成功</button><button class="F ${lab==='F'?'on':''}" data-l="F">2 失敗</button><button class="U ${lab==='U'?'on':''}" data-l="U">3 不確定</button>
 <input type="text" placeholder="備註（可空白）" value="${L&&L.note?L.note.replace(/"/g,'&quot;'):''}"></div></div></div>`}
function render(){const per=+$('#per').value,np=Math.max(1,Math.ceil(VIEW.length/per));page=Math.min(page,np-1);
 const sl=VIEW.slice(page*per,(page+1)*per);$('#grid').innerHTML=sl.map((r,j)=>card(r,page*per+j)).join('');
 $('#pinfo').textContent=`第 ${page+1} / ${np} 頁（共 ${VIEW.length} 筆）`;
 document.querySelectorAll('.card').forEach(c=>{const i=+c.dataset.i;c.onclick=e=>{if(e.target.tagName==='INPUT')return;sel=i;mark()};
  c.querySelectorAll('.lab button').forEach(b=>b.onclick=e=>{e.stopPropagation();setLabel(i,b.dataset.l)});
  c.querySelector('.lab input').onchange=e=>{const L=LABELS[VIEW[i].key];if(L)setLabel(i,L.label,e.target.value)}})}
function mark(){document.querySelectorAll('.card').forEach(c=>c.classList.toggle('sel',+c.dataset.i===sel));
 const c=document.querySelector(`.card[data-i="${sel}"]`);if(c){c.focus({preventScroll:true});c.scrollIntoView({block:'nearest'})}}
async function setLabel(i,l,note){const me=$('#reviewer').value.trim();if(!me){alert('請先在右上角填審核者名字');$('#reviewer').focus();return}
 const r=VIEW[i];const c=document.querySelector(`.card[data-i="${i}"]`);if(note===undefined)note=c?c.querySelector('.lab input').value:'';
 const rec={exp:$('#exp').value,key:r.key,id:r.id??'',label:l,note,reviewer:me,blind:document.body.classList.contains('blind')?1:0};
 await fetch('api/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(rec)});
 LABELS[r.key]=rec;if(c){c.className=`card lab-${l} sel`;c.querySelectorAll('.lab button').forEach(b=>b.classList.toggle('on',b.dataset.l===l))}stats()}
function kappa(a,b){const n=a.length;if(!n)return null;let po=0,pa=0,pb=0;for(let i=0;i<n;i++){po+=a[i]===b[i];pa+=a[i];pb+=b[i]}po/=n;pa/=n;pb/=n;const pe=pa*pb+(1-pa)*(1-pb);return pe===1?null:(po-pe)/(1-pe)}
function stats(){const lab=VIEW.filter(r=>LABELS[r.key]&&LABELS[r.key].label!=='U');const y=lab.map(r=>LABELS[r.key].label==='S'?1:0);
 let s=`目前篩選 <b>${VIEW.length}</b> 筆，已標 <b>${VIEW.filter(r=>LABELS[r.key]).length}</b>（成功 ${y.filter(x=>x).length}、失敗 ${y.filter(x=>!x).length}、不確定 ${VIEW.filter(r=>LABELS[r.key]&&LABELS[r.key].label==='U').length}）`;
 for(const [k,t] of [['success_vlm','VLM'],['success_strict','strict'],['success','CLIP']]){const P=lab.filter(r=>r[k]!=null);if(!P.length)continue;
  const yy=P.map(r=>LABELS[r.key].label==='S'?1:0),pp=P.map(r=>r[k]?1:0);const acc=yy.filter((v,i)=>v===pp[i]).length/yy.length;
  const tp=yy.filter((v,i)=>v&&pp[i]).length,fp=yy.filter((v,i)=>!v&&pp[i]).length,fn=yy.filter((v,i)=>v&&!pp[i]).length;const kp=kappa(yy,pp);
  s+=` ｜ <span class="score">${t}：一致率 <b>${acc.toFixed(2)}</b>，κ <b>${kp==null?'–':kp.toFixed(2)}</b>，precision ${(tp/Math.max(tp+fp,1)).toFixed(2)}，recall ${(tp/Math.max(tp+fn,1)).toFixed(2)}（n=${yy.length}）</span>`}
 $('#stats').innerHTML=s}
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'||e.target.tagName==='SELECT')return;
 if(e.key==='j'||e.key==='k'){const per=+$('#per').value;sel=Math.max(0,Math.min(VIEW.length-1,sel+(e.key==='j'?1:-1)));const p=Math.floor(sel/per);if(p!==page){page=p;render()}mark()}
 if(sel>=0&&['1','2','3'].includes(e.key)){setLabel(sel,{1:'S',2:'F',3:'U'}[e.key]);if(sel<VIEW.length-1){const per=+$('#per').value;sel++;const p=Math.floor(sel/per);if(p!==page){page=p;render()}mark()}}});
for(const id of ['#f_method','#f_group','#f_n','#f_alpha','#f_vlm','#f_strict','#f_lab','#sort','#sample_n'])$(id).onchange=()=>{page=0;sel=-1;apply()};
$('#f_q').oninput=()=>{page=0;apply()};$('#exp').onchange=()=>{sel=-1;loadExp()};$('#per').onchange=()=>{page=0;render()};
$('#prev').onclick=()=>{page=Math.max(0,page-1);render();scrollTo(0,0)};$('#next').onclick=()=>{page++;render();scrollTo(0,0)};
$('#b_mask').onclick=e=>{document.body.classList.toggle('showmask');e.target.classList.toggle('on')};
$('#b_blind').onclick=e=>{document.body.classList.toggle('blind');e.target.classList.toggle('on');$('#f_vlm').disabled=$('#f_strict').disabled=document.body.classList.contains('blind');if(document.body.classList.contains('blind')){$('#f_vlm').value=$('#f_strict').value='';if($('#sort').value.startsWith('p_vlm')||$('#sort').value==='dmask')$('#sort').value='random';apply()}};
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "max-age=3600"); self.end_headers()
        self.wfile.write(body)

    def js(self, obj): self.send(200, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            if u.path == "/": return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/api/meta": return self.js(dict(experiments=list(experiments())))
            if u.path == "/api/rows": return self.js(load_exp(q["exp"][0]))
            if u.path == "/api/labels":
                with lock: return self.js(read_labels())
            if u.path == "/img":
                p = os.path.realpath(os.path.join(ROOT, q["p"][0]))
                if not p.startswith(RES + os.sep) or not os.path.isfile(p): return self.send(404, b"not found", "text/plain")
                return self.send(200, open(p, "rb").read(), "image/png" if p.endswith(".png") else "image/jpeg")
            if u.path == "/mask":
                k = q["id"][0]
                if k not in mapping: return self.send(404, b"no mask", "text/plain")
                if k not in mask_cache:
                    m = mask_decode(mapping[k]["mask"]) > 0
                    a = np.zeros((512, 512, 4), np.uint8); a[m] = (255, 40, 120, 150)
                    b = io.BytesIO(); Image.fromarray(a, "RGBA").save(b, "PNG"); mask_cache[k] = b.getvalue()
                return self.send(200, mask_cache[k], "image/png")
            self.send(404, b"not found", "text/plain")
        except Exception as e:
            self.send(500, str(e).encode(), "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/label": return self.send(404, b"", "text/plain")
        rec = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cols = ["time", "reviewer", "exp", "key", "id", "label", "note", "blind"]
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if rec.get("label") not in ("S", "F", "U") or not str(rec.get("reviewer", "")).strip():
            return self.send(400, b"bad label", "text/plain")
        with lock:
            new = not os.path.exists(LABELS)
            with open(LABELS, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
                if new: w.writeheader()
                w.writerow(rec)
        self.js(dict(ok=True))


def latest_labels(path=LABELS):
    """Last label per (reviewer, exp, key) - for analysis scripts."""
    df = pd.read_csv(path, dtype=str)
    return df.drop_duplicates(["reviewer", "exp", "key"], keep="last")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); a = ap.parse_args()
    print(f"review page: http://localhost:{a.port}  (labels -> {os.path.relpath(LABELS, ROOT)})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
