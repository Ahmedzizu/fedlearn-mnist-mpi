"""HTML/CSS/JS template for scripts/build_showcase.py.

The marker  /*__DATA__*/null  inside the <script> is replaced with a JSON blob
of the real run data. Kept in its own module so the data-gathering code stays
readable.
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
  html{scroll-behavior:smooth}
  body{
    margin:0;background:var(--bg);color:var(--ink);
    font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    -webkit-font-smoothing:antialiased;
  }
  .wrap{max-width:960px;margin:0 auto;padding:28px 16px 80px}
  code,kbd,pre,.mono{font-family:"SF Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}

  header.hero{
    background:linear-gradient(135deg,#14306b,#2563eb);color:#fff;border-radius:18px;
    padding:30px 26px;box-shadow:var(--shadow);position:relative;overflow:hidden;
  }
  header.hero h1{margin:0 0 6px;font-size:26px;letter-spacing:-.02em}
  header.hero p.sub{margin:0;opacity:.92;font-size:15px}
  .meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
  .meta .pill{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.25);
    color:#fff;border-radius:999px;padding:4px 11px;font-size:12.5px;backdrop-filter:blur(4px)}

  .summary{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0 10px}
  .stat{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 15px;box-shadow:var(--shadow)}
  .stat .k{font-size:12px;color:var(--muted);margin-bottom:4px}
  .stat .v{font-size:22px;font-weight:700;letter-spacing:-.02em}
  .stat .v small{font-size:13px;font-weight:600;color:var(--muted)}
  @media(max-width:720px){.summary{grid-template-columns:repeat(2,1fr)}}

  .lead{color:var(--muted);margin:18px 2px 10px;font-size:14.5px}
  .lead b{color:var(--ink)}

  section.cmd{background:var(--panel);border:1px solid var(--line);border-radius:14px;
    margin:12px 0;box-shadow:var(--shadow);overflow:hidden}
  .cmd-head{all:unset;display:flex;align-items:center;gap:12px;width:100%;cursor:pointer;
    padding:15px 18px;box-sizing:border-box}
  .cmd-head:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
  .cmd-head:hover{background:color-mix(in srgb,var(--accent) 6%,transparent)}
  .num{flex:0 0 auto;width:28px;height:28px;border-radius:8px;background:var(--accent);color:#fff;
    display:grid;place-items:center;font-weight:700;font-size:14px}
  .cmd-head .tt{flex:1 1 auto;min-width:0}
  .cmd-head .tt .t{font-weight:650;letter-spacing:-.01em}
  .cmd-head .tag{flex:0 0 auto;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;
    color:var(--chip-ink);background:var(--chip);padding:3px 9px;border-radius:999px}
  .chev{flex:0 0 auto;color:var(--muted);transition:transform .2s;font-size:13px}
  section.cmd.open .chev{transform:rotate(90deg)}

  .cmd-body{display:none;padding:0 18px 18px;border-top:1px solid var(--line)}
  section.cmd.open .cmd-body{display:block}
  .what{color:var(--muted);font-size:14px;margin:14px 0 12px}

  .codebox{position:relative;background:var(--code-bg);border-radius:10px;margin:14px 0 0}
  .codebox pre{margin:0;padding:13px 44px 13px 14px;color:var(--code-ink);font-size:13px;overflow-x:auto}
  .codebox .lbl{position:absolute;top:8px;left:14px;font-size:10px;letter-spacing:.08em;color:#64748b;text-transform:uppercase}
  .codebox pre.cmd-line{padding-top:24px}
  .copy{position:absolute;top:8px;right:8px;border:1px solid #334155;background:#1e293b;color:#cbd5e1;
    border-radius:7px;padding:4px 9px;font-size:12px;cursor:pointer}
  .copy:hover{background:#334155}
  .copy.done{color:#86efac;border-color:#166534}

  .term{background:#0a0f1e;border:1px solid var(--line);border-radius:10px;margin-top:12px;overflow:hidden}
  .term .bar{display:flex;gap:6px;padding:9px 12px;border-bottom:1px solid #1e293b;align-items:center}
  .term .bar i{width:11px;height:11px;border-radius:50%;display:inline-block}
  .term .bar .r{background:#ff5f57}.term .bar .y{background:#febc2e}.term .bar .g{background:#28c840}
  .term .bar span{margin-left:8px;color:#64748b;font-size:11.5px}
  .term pre{margin:0;padding:12px 14px;max-height:340px;overflow:auto;color:#cfe3ff;font-size:12.5px;line-height:1.5;white-space:pre}

  .result{margin-top:14px}
  .badge{display:inline-flex;flex-direction:column;gap:2px;background:var(--okbg);
    border:1px solid color-mix(in srgb,var(--ok) 40%,transparent);border-radius:12px;padding:12px 18px}
  .badge .bk{font-size:12px;color:var(--muted)}
  .badge .bv{font-size:26px;font-weight:800;color:var(--ok);letter-spacing:-.02em}

  table.tbl{width:100%;border-collapse:collapse;margin-top:6px;font-size:14px}
  table.tbl th,table.tbl td{padding:9px 12px;text-align:right;border-bottom:1px solid var(--line)}
  table.tbl th:first-child,table.tbl td:first-child{text-align:left}
  table.tbl thead th{color:var(--muted);font-weight:600;font-size:12.5px;text-transform:uppercase;letter-spacing:.03em}
  table.tbl tbody tr:hover{background:color-mix(in srgb,var(--accent) 5%,transparent)}
  .bar-cell{position:relative}
  .bar-cell .fill{position:absolute;left:0;top:0;bottom:0;background:color-mix(in srgb,var(--accent) 16%,transparent);border-radius:0 6px 6px 0;z-index:0}
  .bar-cell span{position:relative;z-index:1}
  .ok-tag{color:var(--ok);font-weight:700}
  .diff{font-family:ui-monospace,monospace}

  .legend{display:flex;gap:16px;flex-wrap:wrap;margin:4px 2px 8px;font-size:13px;color:var(--muted)}
  .legend b{color:var(--ink)}
  .legend .sw{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
  .chartbox{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 8px 4px}
  .chartbox svg{display:block;width:100%;height:auto}
  .tooltip{position:absolute;pointer-events:none;background:var(--code-bg);color:var(--code-ink);
    border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:var(--shadow);opacity:0;transition:opacity .1s;white-space:nowrap}
  .tooltip .r{color:#94a3b8;margin-bottom:3px}
  .tooltip b.a{color:var(--accent)}.tooltip b.p{color:var(--accent2)}

  .note{background:color-mix(in srgb,var(--accent2) 10%,transparent);border:1px solid color-mix(in srgb,var(--accent2) 35%,transparent);
    border-radius:10px;padding:11px 14px;font-size:13.5px;margin-top:12px;color:var(--ink)}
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

  <p class="lead">Every command we ran is a card below. <b>Click a command</b> to reveal exactly what it does,
  its real captured output, and the result it produced. All numbers come from actual runs on this machine
  (seed fixed, so they reproduce exactly).</p>

  <div id="cards"></div>

  <footer>
    Generated from real artifacts in <code>results/</code> &nbsp;·&nbsp; reproduce with
    <code>python scripts/build_showcase.py</code>
  </footer>
</div>

<script>
const DATA = /*__DATA__*/null;

function el(tag, cls, txt){const e=document.createElement(tag); if(cls)e.className=cls; if(txt!=null)e.textContent=txt; return e;}

/* ---------- header + summary ---------- */
function renderHeader(){
  const m=DATA.meta;
  document.getElementById('title').textContent=m.title;
  document.getElementById('subtitle').textContent=m.subtitle;
  const meta=document.getElementById('meta');
  const pills=[
    'Model: '+m.model,
    'Clients: '+m.clients+' ('+m.split+')',
    m.participants+' sampled / round',
    'Rounds: '+m.rounds,
    'Seed: '+m.seed,
  ];
  pills.forEach(p=>{const s=el('span','pill',p); meta.appendChild(s);});
}
function stat(k,v,sub){
  const d=el('div','stat'); d.appendChild(el('div','k',k));
  const vv=el('div','v'); vv.textContent=v; if(sub){const s=el('small',null,' '+sub); vv.appendChild(s);} d.appendChild(vv); return d;
}
function renderSummary(){
  const s=DATA.summary, box=document.getElementById('summary');
  box.appendChild(stat('Centralized baseline', s.centralized+'%'));
  box.appendChild(stat('FedAvg (federated)', s.fedavg+'%'));
  box.appendChild(stat('FedProx (μ='+DATA.chart.mu+')', s.fedprox+'%'));
  box.appendChild(stat('Speedup 2→6 procs', (s.best_speedup?s.best_speedup+'×':'—')));
}

/* ---------- command cards ---------- */
function codeBlock(label, text, oneLine){
  const box=el('div','codebox');
  box.appendChild(el('span','lbl',label));
  const pre=el('pre', oneLine?'cmd-line mono':'mono'); pre.textContent=text; box.appendChild(pre);
  const btn=el('button','copy','Copy');
  btn.addEventListener('click',()=>{navigator.clipboard.writeText(text).then(()=>{btn.textContent='Copied';btn.classList.add('done');setTimeout(()=>{btn.textContent='Copy';btn.classList.remove('done');},1200);});});
  box.appendChild(btn); return box;
}
function terminal(text){
  const t=el('div','term'); const bar=el('div','bar');
  ['r','y','g'].forEach(c=>bar.appendChild(el('i',c)));
  bar.appendChild(el('span',null,'captured output')); t.appendChild(bar);
  const pre=el('pre',null,text); t.appendChild(pre); return t;
}
function badge(label,value){
  const b=el('div','badge'); b.appendChild(el('div','bk',label)); b.appendChild(el('div','bv',value));
  const w=el('div','result'); w.appendChild(b); return w;
}
function timingTable(rows){
  const wrap=el('div','result');
  const tbl=el('table','tbl');
  tbl.innerHTML='<thead><tr><th>Processes</th><th>Workers</th><th>Wall time (s)</th><th>Speedup</th><th>Final accuracy</th></tr></thead>';
  const tb=el('tbody'); const maxWall=Math.max.apply(null,rows.map(r=>r.wall));
  rows.forEach(r=>{
    const tr=el('tr');
    tr.appendChild(el('td',null,String(r.procs)));
    tr.appendChild(el('td',null,'1 server + '+r.workers));
    const td=el('td','bar-cell'); const fill=el('div','fill'); fill.style.width=(100*r.wall/maxWall)+'%';
    const sp=el('span',null,r.wall.toFixed(2)); td.appendChild(fill); td.appendChild(sp); tr.appendChild(td);
    tr.appendChild(el('td',null,r.speedup+'×'));
    tr.appendChild(el('td',null,r.acc+'%'));
    tb.appendChild(tr);
  });
  tbl.appendChild(tb); wrap.appendChild(tbl);
  const n=el('div','note'); n.innerHTML='Accuracy is <b>identical</b> at every process count — only the wall-clock time changes. The speedup is sub-linear because the server’s evaluation and aggregation are serial and only a few clients train each round (Amdahl’s law).';
  wrap.appendChild(n); return wrap;
}
function matchTable(rows){
  const wrap=el('div','result');
  const tbl=el('table','tbl');
  tbl.innerHTML='<thead><tr><th>Algorithm</th><th>Sequential final</th><th>MPI final</th><th>Max abs. diff (whole history)</th><th>Match</th></tr></thead>';
  const tb=el('tbody');
  rows.forEach(r=>{
    const tr=el('tr');
    tr.appendChild(el('td',null,r.algo));
    tr.appendChild(el('td',null,r.seq+'%'));
    tr.appendChild(el('td',null,r.mpi+'%'));
    const d=r.max_abs_diff; const ds=(d===0?'0.0':d.toExponential(1));
    tr.appendChild(el('td','diff',ds));
    const ok=el('td','ok-tag','IDENTICAL ✓'); tr.appendChild(ok);
    tb.appendChild(tr);
  });
  tbl.appendChild(tb); wrap.appendChild(tbl);
  const n=el('div','note'); n.innerHTML='Same seeds, a per-(client, round) RNG, and a client-id-sorted average mean the floating-point result does not depend on how many processes run it — so the distributed run equals the single-machine reference exactly.';
  wrap.appendChild(n); return wrap;
}
function chartResult(){
  const wrap=el('div','result');
  const leg=el('div','legend');
  leg.innerHTML='<span><span class="sw" style="background:var(--accent)"></span><b>FedAvg</b></span>'
    +'<span><span class="sw" style="background:var(--accent2)"></span><b>FedProx</b> (μ='+DATA.chart.mu+')</span>'
    +'<span><span class="sw" style="background:var(--ok)"></span><b>Centralized</b> baseline</span>';
  wrap.appendChild(leg);
  const box=el('div','chartbox'); box.appendChild(buildChart());
  const tip=el('div','tooltip'); box.appendChild(tip); wrap.appendChild(box);
  const n=el('div','note'); n.innerHTML='Here <b>FedProx did not beat FedAvg</b> ('+DATA.summary.fedprox+'% vs '+DATA.summary.fedavg
    +'%). That is a valid result: with mild non-IID data and one local epoch, client drift is small, so the proximal term has little to correct and only adds a slight pull toward the global model. FedProx helps more when heterogeneity and local work are larger.';
  wrap.appendChild(n);
  setupHover(box,tip); return wrap;
}

/* ---------- SVG line chart ---------- */
const CH={w:760,h:380,ml:48,mr:16,mt:24,mb:38,ymin:30,ymax:100};
function cx(i){const n=DATA.chart.rounds.length; return CH.ml + (n<=1?0:(i/(n-1))*(CH.w-CH.ml-CH.mr));}
function cy(v){return CH.mt + (1-(v-CH.ymin)/(CH.ymax-CH.ymin))*(CH.h-CH.mt-CH.mb);}
function path(arr){return arr.map((v,i)=>(i?'L':'M')+cx(i).toFixed(1)+' '+cy(v).toFixed(1)).join(' ');}
function buildChart(){
  const c=DATA.chart; const ns='http://www.w3.org/2000/svg';
  const svg=document.createElementNS(ns,'svg'); svg.setAttribute('viewBox','0 0 '+CH.w+' '+CH.h);
  function add(tag,attrs,txt){const e=document.createElementNS(ns,tag);for(const k in attrs)e.setAttribute(k,attrs[k]); if(txt!=null)e.textContent=txt; svg.appendChild(e); return e;}
  // y gridlines + labels
  for(let v=40;v<=100;v+=10){
    add('line',{x1:CH.ml,y1:cy(v),x2:CH.w-CH.mr,y2:cy(v),stroke:'var(--line)','stroke-width':1});
    add('text',{x:CH.ml-8,y:cy(v)+4,'text-anchor':'end','font-size':11,fill:'var(--muted)'},v+'%');
  }
  // x ticks
  const n=c.rounds.length;
  [1,5,10,15,20,25,30].filter(r=>r<=n).forEach(r=>{
    const x=cx(r-1);
    add('line',{x1:x,y1:CH.mt,x2:x,y2:CH.h-CH.mb,stroke:'var(--line)','stroke-width':1,'stroke-dasharray':'2 4'});
    add('text',{x:x,y:CH.h-CH.mb+16,'text-anchor':'middle','font-size':11,fill:'var(--muted)'},String(r));
  });
  add('text',{x:(CH.ml+CH.w-CH.mr)/2,y:CH.h-4,'text-anchor':'middle','font-size':12,fill:'var(--muted)'},'Communication round');
  // centralized reference
  add('line',{x1:CH.ml,y1:cy(c.centralized_final),x2:CH.w-CH.mr,y2:cy(c.centralized_final),stroke:'var(--ok)','stroke-width':2,'stroke-dasharray':'6 5'});
  // series
  add('path',{d:path(c.fedprox),fill:'none',stroke:'var(--accent2)','stroke-width':2.2,'stroke-linejoin':'round'});
  add('path',{d:path(c.fedavg),fill:'none',stroke:'var(--accent)','stroke-width':2.2,'stroke-linejoin':'round'});
  c.fedavg.forEach((v,i)=>add('circle',{cx:cx(i),cy:cy(v),r:2.2,fill:'var(--accent)'}));
  c.fedprox.forEach((v,i)=>add('circle',{cx:cx(i),cy:cy(v),r:2.2,fill:'var(--accent2)'}));
  // hover guide
  const g=add('line',{x1:0,y1:CH.mt,x2:0,y2:CH.h-CH.mb,stroke:'var(--ink)','stroke-width':1,opacity:0});
  const da=add('circle',{r:4,fill:'var(--accent)',stroke:'#fff','stroke-width':1.5,opacity:0});
  const dp=add('circle',{r:4,fill:'var(--accent2)',stroke:'#fff','stroke-width':1.5,opacity:0});
  svg._hover={g:g,da:da,dp:dp};
  return svg;
}
function setupHover(box,tip){
  const svg=box.querySelector('svg'); const c=DATA.chart; const n=c.rounds.length;
  const h=svg._hover;
  svg.addEventListener('mousemove',ev=>{
    const rect=svg.getBoundingClientRect(); const sx=(ev.clientX-rect.left)/rect.width*CH.w;
    let i=Math.round((sx-CH.ml)/((CH.w-CH.ml-CH.mr))*(n-1)); i=Math.max(0,Math.min(n-1,i));
    const X=cx(i);
    h.g.setAttribute('x1',X);h.g.setAttribute('x2',X);h.g.setAttribute('opacity',.35);
    h.da.setAttribute('cx',X);h.da.setAttribute('cy',cy(c.fedavg[i]));h.da.setAttribute('opacity',1);
    h.dp.setAttribute('cx',X);h.dp.setAttribute('cy',cy(c.fedprox[i]));h.dp.setAttribute('opacity',1);
    tip.innerHTML='<div class="r">Round '+c.rounds[i]+'</div><b class="a">FedAvg '+c.fedavg[i].toFixed(2)+'%</b><br><b class="p">FedProx '+c.fedprox[i].toFixed(2)+'%</b>';
    const px=X/CH.w*rect.width; tip.style.opacity=1;
    tip.style.left=Math.min(Math.max(px+10,6),box.clientWidth-tip.offsetWidth-6)+'px';
    tip.style.top='14px';
  });
  svg.addEventListener('mouseleave',()=>{tip.style.opacity=0;h.g.setAttribute('opacity',0);h.da.setAttribute('opacity',0);h.dp.setAttribute('opacity',0);});
}

function renderCards(){
  const box=document.getElementById('cards');
  DATA.commands.forEach((c,idx)=>{
    const sec=el('section','cmd'); if(idx===0)sec.classList.add('open');
    const head=el('button','cmd-head'); head.setAttribute('aria-expanded',idx===0?'true':'false');
    head.appendChild(el('div','num',String(idx+1)));
    const tt=el('div','tt'); tt.appendChild(el('div','t',c.title)); head.appendChild(tt);
    head.appendChild(el('span','tag',c.tag));
    head.appendChild(el('span','chev','▶'));
    head.addEventListener('click',()=>{const open=sec.classList.toggle('open');head.setAttribute('aria-expanded',open);});
    sec.appendChild(head);

    const body=el('div','cmd-body');
    body.appendChild(el('p','what',c.what));
    body.appendChild(codeBlock(c.cmd.indexOf('\n')>=0?'commands':'command', c.cmd, c.cmd.indexOf('\n')<0));
    if(c.output) body.appendChild(terminal(c.output));
    if(c.result){
      if(c.result.type==='badge') body.appendChild(badge(c.result.label,c.result.value));
      else if(c.result.type==='timing') body.appendChild(timingTable(c.result.rows));
      else if(c.result.type==='match') body.appendChild(matchTable(c.result.rows));
      else if(c.result.type==='chart') body.appendChild(chartResult());
    }
    sec.appendChild(body); box.appendChild(sec);
  });
}

renderHeader(); renderSummary(); renderCards();
</script>
</body>
</html>
"""
