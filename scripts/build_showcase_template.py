"""HTML/CSS/JS template for scripts/build_showcase.py.

The marker  /*__DATA__*/null  inside the <script> is replaced with a JSON blob
of the REAL project data (read from results/summary.json + the figures). Kept in
its own module so the data-gathering code stays readable.
"""

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Federated Learning on MNIST with MPI — Results</title>
<style>
  :root{
    --bg:#f4f6fb; --panel:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0;
    --accent:#2563eb; --accent2:#ea580c; --ok:#16a34a; --okbg:#dcfce7;
    --code-bg:#0f172a; --code-ink:#e2e8f0; --chip:#eef2ff; --chip-ink:#3730a3;
    --shadow:0 1px 2px rgba(15,23,42,.06),0 8px 24px rgba(15,23,42,.06);
  }
  @media (prefers-color-scheme:dark){
    :root{
      --bg:#0b1020; --panel:#121a2e; --ink:#e6edf7; --muted:#93a1bd; --line:#24314d;
      --accent:#60a5fa; --accent2:#fb923c; --ok:#4ade80; --okbg:#14321f;
      --code-bg:#0a0f1e; --code-ink:#d7e3f4; --chip:#1b2744; --chip-ink:#a9bdf0;
      --shadow:0 1px 2px rgba(0,0,0,.4),0 10px 28px rgba(0,0,0,.35);
    }
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
    font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;-webkit-font-smoothing:antialiased}
  .wrap{max-width:960px;margin:0 auto;padding:28px 16px 80px}
  code,pre,.mono{font-family:"SF Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}

  header.hero{background:linear-gradient(135deg,#14306b,#2563eb);color:#fff;border-radius:18px;
    padding:30px 26px;box-shadow:var(--shadow);overflow:hidden}
  header.hero h1{margin:0 0 6px;font-size:26px;letter-spacing:-.02em}
  header.hero p.sub{margin:0;opacity:.92;font-size:15px}
  .meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
  .meta .pill{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.25);color:#fff;
    border-radius:999px;padding:4px 11px;font-size:12.5px}

  .summary{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0 10px}
  .stat{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 15px;box-shadow:var(--shadow)}
  .stat .k{font-size:12px;color:var(--muted);margin-bottom:4px}
  .stat .v{font-size:22px;font-weight:700;letter-spacing:-.02em}
  .stat .v small{font-size:12px;font-weight:600;color:var(--muted)}
  @media(max-width:720px){.summary{grid-template-columns:repeat(2,1fr)}}

  .lead{color:var(--muted);margin:18px 2px 10px;font-size:14.5px}
  .lead b{color:var(--ink)}

  section.cmd{background:var(--panel);border:1px solid var(--line);border-radius:14px;margin:12px 0;box-shadow:var(--shadow);overflow:hidden}
  .cmd-head{all:unset;display:flex;align-items:center;gap:12px;width:100%;cursor:pointer;padding:15px 18px;box-sizing:border-box}
  .cmd-head:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .cmd-head:hover{background:color-mix(in srgb,var(--accent) 6%,transparent)}
  .num{flex:0 0 auto;width:28px;height:28px;border-radius:8px;background:var(--accent);color:#fff;display:grid;place-items:center;font-weight:700;font-size:14px}
  .cmd-head .tt{flex:1 1 auto;min-width:0}
  .cmd-head .tt .t{font-weight:650;letter-spacing:-.01em}
  .cmd-head .tag{flex:0 0 auto;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:var(--chip-ink);background:var(--chip);padding:3px 9px;border-radius:999px}
  .chev{flex:0 0 auto;color:var(--muted);transition:transform .2s;font-size:13px}
  section.cmd.open .chev{transform:rotate(90deg)}

  .cmd-body{display:none;padding:0 18px 18px;border-top:1px solid var(--line)}
  section.cmd.open .cmd-body{display:block}
  .what{color:var(--muted);font-size:14px;margin:14px 0 2px}

  .codebox{position:relative;background:var(--code-bg);border-radius:10px;margin:14px 0 0}
  .codebox pre{margin:0;padding:24px 44px 13px 14px;color:var(--code-ink);font-size:12.5px;overflow-x:auto;white-space:pre}
  .codebox .lbl{position:absolute;top:8px;left:14px;font-size:10px;letter-spacing:.08em;color:#64748b;text-transform:uppercase}
  .copy{position:absolute;top:8px;right:8px;border:1px solid #334155;background:#1e293b;color:#cbd5e1;border-radius:7px;padding:4px 9px;font-size:12px;cursor:pointer}
  .copy:hover{background:#334155}.copy.done{color:#86efac;border-color:#166534}

  .result{margin-top:14px}
  .badge{display:inline-flex;flex-direction:column;gap:2px;background:var(--okbg);border:1px solid color-mix(in srgb,var(--ok) 40%,transparent);border-radius:12px;padding:12px 18px}
  .badge .bk{font-size:12px;color:var(--muted)}
  .badge .bv{font-size:25px;font-weight:800;color:var(--ok);letter-spacing:-.02em}
  .badge .bs{font-size:12.5px;color:var(--muted);font-weight:600}

  figure.fig{margin:14px 0 0}
  figure.fig img{width:100%;height:auto;border:1px solid var(--line);border-radius:12px;background:#fff}
  figure.fig figcaption{color:var(--muted);font-size:12.5px;margin-top:7px;text-align:center}

  table.tbl{width:100%;border-collapse:collapse;margin-top:8px;font-size:14px}
  table.tbl th,table.tbl td{padding:9px 12px;text-align:right;border-bottom:1px solid var(--line)}
  table.tbl th:first-child,table.tbl td:first-child{text-align:left}
  table.tbl thead th{color:var(--muted);font-weight:600;font-size:12.5px;text-transform:uppercase;letter-spacing:.03em}
  table.tbl tbody tr:hover{background:color-mix(in srgb,var(--accent) 5%,transparent)}
  .bar-cell{position:relative}.bar-cell .fill{position:absolute;left:0;top:0;bottom:0;background:color-mix(in srgb,var(--accent) 16%,transparent);border-radius:0 6px 6px 0;z-index:0}
  .bar-cell span{position:relative;z-index:1}

  .legend{display:flex;gap:16px;flex-wrap:wrap;margin:14px 2px 8px;font-size:13px;color:var(--muted)}
  .legend b{color:var(--ink)}.legend .sw{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
  .chartbox{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 8px 4px}
  .chartbox svg{display:block;width:100%;height:auto}
  .tooltip{position:absolute;pointer-events:none;background:var(--code-bg);color:var(--code-ink);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:var(--shadow);opacity:0;transition:opacity .1s;white-space:nowrap}
  .tooltip .r{color:#94a3b8;margin-bottom:3px}.tooltip b.a{color:var(--accent)}.tooltip b.p{color:var(--accent2)}

  .note{background:color-mix(in srgb,var(--accent2) 10%,transparent);border:1px solid color-mix(in srgb,var(--accent2) 35%,transparent);border-radius:10px;padding:11px 14px;font-size:13.5px;margin-top:12px;color:var(--ink)}
  .note.key{background:color-mix(in srgb,var(--accent) 10%,transparent);border-color:color-mix(in srgb,var(--accent) 35%,transparent)}
  footer{color:var(--muted);font-size:12.5px;text-align:center;margin-top:28px}
  footer code{background:var(--chip);color:var(--chip-ink);padding:2px 6px;border-radius:5px}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1 id="title"></h1>
    <p class="sub" id="subtitle"></p>
    <div class="meta" id="meta"></div>
  </header>

  <div class="summary" id="summary"></div>

  <p class="lead">Every command we ran is a card below. <b>Click a command</b> to see what it does, the exact
  reproducible command, and the real result it produced. All numbers come from the actual runs in
  <code style="font-family:inherit">results/</code> (fixed seed, so they reproduce exactly).</p>

  <div id="cards"></div>

  <footer>Built from the real artifacts in <code>results/</code> &nbsp;·&nbsp; regenerate with <code>python scripts/build_showcase.py</code></footer>
</div>

<script>
const DATA = /*__DATA__*/null;
function el(t,c,x){const e=document.createElement(t); if(c)e.className=c; if(x!=null)e.textContent=x; return e;}

function renderHeader(){
  const m=DATA.meta;
  document.getElementById('title').textContent=m.title;
  document.getElementById('subtitle').textContent=m.subtitle;
  const meta=document.getElementById('meta');
  m.pills.forEach(p=>meta.appendChild(el('span','pill',p)));
}
function stat(k,v,sub){
  const d=el('div','stat'); d.appendChild(el('div','k',k));
  const vv=el('div','v'); vv.textContent=v; if(sub){vv.appendChild(el('small',null,' '+sub));} d.appendChild(vv); return d;
}
function renderSummary(){
  const s=DATA.summary, box=document.getElementById('summary');
  box.appendChild(stat('Centralized baseline', s.centralized+'%'));
  box.appendChild(stat('FedAvg (last-10 mean)', s.fedavg+'%', 'final '+s.fedavg_final+'%'));
  box.appendChild(stat('FedProx μ='+DATA.meta.mu+' (last-10)', s.fedprox+'%', 'final '+s.fedprox_final+'%'));
  box.appendChild(stat('Speedup 2→6 procs', s.speedup+'×'));
}

function codeBlock(cmd){
  const box=el('div','codebox'); box.appendChild(el('span','lbl', cmd.indexOf('\n')>=0?'commands':'command'));
  const pre=el('pre','mono'); pre.textContent=cmd; box.appendChild(pre);
  const btn=el('button','copy','Copy');
  btn.addEventListener('click',()=>{navigator.clipboard.writeText(cmd).then(()=>{btn.textContent='Copied';btn.classList.add('done');setTimeout(()=>{btn.textContent='Copy';btn.classList.remove('done');},1200);});});
  box.appendChild(btn); return box;
}
function badge(r){
  const w=el('div','result'); const b=el('div','badge');
  b.appendChild(el('div','bk',r.label)); b.appendChild(el('div','bv',r.value));
  if(r.sub)b.appendChild(el('div','bs',r.sub)); w.appendChild(b); return w;
}
function figure(r){
  const w=el('div','result'); const f=document.createElement('figure'); f.className='fig';
  const img=document.createElement('img'); img.src=r.img; img.alt=r.caption||''; f.appendChild(img);
  if(r.caption)f.appendChild(Object.assign(document.createElement('figcaption'),{textContent:r.caption}));
  w.appendChild(f); return w;
}
function muTable(r){
  const w=el('div','result'); const t=el('table','tbl');
  t.innerHTML='<thead><tr><th>μ (proximal)</th><th>Accuracy (last-10)</th><th>Round-to-round std</th></tr></thead>';
  const tb=el('tbody');
  r.rows.forEach(x=>{const tr=el('tr');
    tr.appendChild(el('td',null, x.mu===0?'0 (FedAvg)':String(x.mu)));
    tr.appendChild(el('td',null, x.acc.toFixed(2)+'%'));
    tr.appendChild(el('td',null, x.std.toFixed(2)));
    tb.appendChild(tr);});
  t.appendChild(tb); w.appendChild(t); return w;
}
function timingTable(r){
  const w=el('div','result'); const t=el('table','tbl');
  t.innerHTML='<thead><tr><th>Processes</th><th>Workers</th><th>Wall time (s)</th><th>Speedup</th></tr></thead>';
  const tb=el('tbody'); const mx=Math.max.apply(null,r.rows.map(x=>x.time));
  r.rows.forEach(x=>{const tr=el('tr');
    tr.appendChild(el('td',null,String(x.procs)));
    tr.appendChild(el('td',null,'1 server + '+x.workers));
    const td=el('td','bar-cell'); const fl=el('div','fill'); fl.style.width=(100*x.time/mx)+'%';
    td.appendChild(fl); td.appendChild(el('span',null,x.time.toFixed(1))); tr.appendChild(td);
    tr.appendChild(el('td',null,x.speedup.toFixed(2)+'×'));
    tb.appendChild(tr);});
  t.appendChild(tb); w.appendChild(t); return w;
}

/* interactive accuracy chart from the real histories */
const CH={w:760,h:380,ml:48,mr:16,mt:24,mb:38,ymin:20,ymax:100};
function cx(i){const n=DATA.chart.fedavg.length; return CH.ml+(n<=1?0:(i/(n-1))*(CH.w-CH.ml-CH.mr));}
function cy(v){return CH.mt+(1-(v-CH.ymin)/(CH.ymax-CH.ymin))*(CH.h-CH.mt-CH.mb);}
function pth(a){return a.map((v,i)=>(i?'L':'M')+cx(i).toFixed(1)+' '+cy(v).toFixed(1)).join(' ');}
function buildChart(){
  const c=DATA.chart, ns='http://www.w3.org/2000/svg';
  const svg=document.createElementNS(ns,'svg'); svg.setAttribute('viewBox','0 0 '+CH.w+' '+CH.h);
  const add=(t,a,x)=>{const e=document.createElementNS(ns,t);for(const k in a)e.setAttribute(k,a[k]); if(x!=null)e.textContent=x; svg.appendChild(e); return e;};
  for(let v=30;v<=100;v+=10){add('line',{x1:CH.ml,y1:cy(v),x2:CH.w-CH.mr,y2:cy(v),stroke:'var(--line)','stroke-width':1});
    add('text',{x:CH.ml-8,y:cy(v)+4,'text-anchor':'end','font-size':11,fill:'var(--muted)'},v+'%');}
  const n=c.fedavg.length;
  [1,5,10,15,20].filter(r=>r<=n).forEach(r=>{const x=cx(r-1);
    add('line',{x1:x,y1:CH.mt,x2:x,y2:CH.h-CH.mb,stroke:'var(--line)','stroke-width':1,'stroke-dasharray':'2 4'});
    add('text',{x:x,y:CH.h-CH.mb+16,'text-anchor':'middle','font-size':11,fill:'var(--muted)'},String(r));});
  add('text',{x:(CH.ml+CH.w-CH.mr)/2,y:CH.h-4,'text-anchor':'middle','font-size':12,fill:'var(--muted)'},'Communication round');
  add('line',{x1:CH.ml,y1:cy(c.centralized),x2:CH.w-CH.mr,y2:cy(c.centralized),stroke:'var(--ok)','stroke-width':2,'stroke-dasharray':'6 5'});
  add('path',{d:pth(c.fedprox),fill:'none',stroke:'var(--accent2)','stroke-width':2.2,'stroke-linejoin':'round'});
  add('path',{d:pth(c.fedavg),fill:'none',stroke:'var(--accent)','stroke-width':2.2,'stroke-linejoin':'round'});
  c.fedavg.forEach((v,i)=>add('circle',{cx:cx(i),cy:cy(v),r:2.2,fill:'var(--accent)'}));
  c.fedprox.forEach((v,i)=>add('circle',{cx:cx(i),cy:cy(v),r:2.2,fill:'var(--accent2)'}));
  svg._h={g:add('line',{x1:0,y1:CH.mt,x2:0,y2:CH.h-CH.mb,stroke:'var(--ink)','stroke-width':1,opacity:0}),
          a:add('circle',{r:4,fill:'var(--accent)',stroke:'#fff','stroke-width':1.5,opacity:0}),
          p:add('circle',{r:4,fill:'var(--accent2)',stroke:'#fff','stroke-width':1.5,opacity:0})};
  return svg;
}
function chartResult(){
  const w=el('div','result');
  const leg=el('div','legend');
  leg.innerHTML='<span><span class="sw" style="background:var(--accent)"></span><b>FedAvg</b></span>'
    +'<span><span class="sw" style="background:var(--accent2)"></span><b>FedProx</b> (μ='+DATA.meta.mu+')</span>'
    +'<span><span class="sw" style="background:var(--ok)"></span><b>Centralized</b> baseline</span>';
  w.appendChild(leg);
  const box=el('div','chartbox'); box.appendChild(buildChart());
  const tip=el('div','tooltip'); box.appendChild(tip); w.appendChild(box);
  const svg=box.querySelector('svg'), c=DATA.chart, n=c.fedavg.length, h=svg._h;
  svg.addEventListener('mousemove',ev=>{const r=svg.getBoundingClientRect(); const sx=(ev.clientX-r.left)/r.width*CH.w;
    let i=Math.round((sx-CH.ml)/(CH.w-CH.ml-CH.mr)*(n-1)); i=Math.max(0,Math.min(n-1,i)); const X=cx(i);
    h.g.setAttribute('x1',X);h.g.setAttribute('x2',X);h.g.setAttribute('opacity',.35);
    h.a.setAttribute('cx',X);h.a.setAttribute('cy',cy(c.fedavg[i]));h.a.setAttribute('opacity',1);
    h.p.setAttribute('cx',X);h.p.setAttribute('cy',cy(c.fedprox[i]));h.p.setAttribute('opacity',1);
    tip.innerHTML='<div class="r">Round '+(i+1)+'</div><b class="a">FedAvg '+c.fedavg[i].toFixed(2)+'%</b><br><b class="p">FedProx '+c.fedprox[i].toFixed(2)+'%</b>';
    const px=X/CH.w*r.width; tip.style.opacity=1; tip.style.left=Math.min(Math.max(px+10,6),box.clientWidth-tip.offsetWidth-6)+'px'; tip.style.top='14px';});
  svg.addEventListener('mouseleave',()=>{tip.style.opacity=0;h.g.setAttribute('opacity',0);h.a.setAttribute('opacity',0);h.p.setAttribute('opacity',0);});
  return w;
}

function renderCards(){
  const box=document.getElementById('cards');
  DATA.commands.forEach((c,idx)=>{
    const sec=el('section','cmd'); if(idx===0)sec.classList.add('open');
    const head=el('button','cmd-head'); head.setAttribute('aria-expanded',idx===0?'true':'false');
    head.appendChild(el('div','num',String(idx+1)));
    const tt=el('div','tt'); tt.appendChild(el('div','t',c.title)); head.appendChild(tt);
    head.appendChild(el('span','tag',c.tag)); head.appendChild(el('span','chev','▶'));
    head.addEventListener('click',()=>{const o=sec.classList.toggle('open');head.setAttribute('aria-expanded',o);});
    sec.appendChild(head);
    const body=el('div','cmd-body');
    body.appendChild(el('p','what',c.what));
    if(c.cmd) body.appendChild(codeBlock(c.cmd));
    const r=c.result;
    if(r){ if(r.type==='badge')body.appendChild(badge(r));
      else if(r.type==='figure')body.appendChild(figure(r));
      else if(r.type==='mu')body.appendChild(muTable(r));
      else if(r.type==='timing')body.appendChild(timingTable(r));
      else if(r.type==='chart')body.appendChild(chartResult()); }
    if(c.note){const nn=el('div','note'+(c.noteKey?' key':'')); nn.innerHTML=c.note; body.appendChild(nn);}
    sec.appendChild(body); box.appendChild(sec);
  });
}

renderHeader(); renderSummary(); renderCards();
</script>
</body>
</html>
"""
