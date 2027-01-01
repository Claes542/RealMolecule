"""Build the one-page figure of the valence-shell cell geometries n = 1..8 from cell_figure_data.json.

Emits a self-contained HTML page: one rotatable sphere per n, walls drawn as exact great-circle arcs
coloured by length class, with the partner (free) walls of one chosen perfect matching shown dashed.

usage: python3 cell_figure_page.py [data=cell_figure_data.json] [out=cell_shells.html] [seg=25]
"""
import sys, json, itertools

o = dict(a.split('=') for a in sys.argv[1:])
DATA = o.get('data', 'cell_figure_data.json')
OUT = o.get('out', 'cell_shells.html')
SEG = int(o.get('seg', 25))

d = json.load(open(DATA))

# thin the polylines and round, to keep the page small
for p in d:
    for w in p['walls']:
        pts = w['pts']
        if len(pts) > SEG:
            step = (len(pts) - 1) / (SEG - 1)
            pts = [pts[min(len(pts) - 1, round(i * step))] for i in range(SEG)]
        w['pts'] = [[round(c, 4) for c in q] for q in pts]
        w['length'] = round(w['length'], 4)
    p['gen'] = [[round(c, 4) for c in q] for q in p['gen']]
    # pick ONE perfect matching to display as the partner set: the first in lexicographic order,
    # and for the two shells where the choice is real, also the cheapest and dearest by total length
    edges = [tuple(w['cells']) for w in p['walls']]
    wl = {tuple(w['cells']): w['length'] for w in p['walls']}
    k = p['partners']
    ms = [c for c in itertools.combinations(edges, k)
          if len({x for e in c for x in e}) == 2 * k] if k else []
    if ms:
        ms.sort(key=lambda c: sum(wl[e] for e in c))
        p['match_min'] = [list(e) for e in ms[0]]
        p['match_max'] = [list(e) for e in ms[-1]]
    else:
        p['match_min'] = p['match_max'] = []

PANELS = json.dumps(d, separators=(',', ':'))

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Valence shells as one-electron cells</title>
<meta name="claude:search" content="Eight rotatable spheres showing how a valence shell of n = 1 to 8 electrons divides into one-electron cells, from a whole sphere through two hemispheres, three lunes, a tetrahedron, a trigonal bipyramid, an octahedron, a pentagonal bipyramid and a cube. Each sphere draws the exact great-circle walls between cells, coloured by length class, with the free partner walls marked. Drag a sphere to rotate them all. A reference figure for the RealQM octet shell model.">
<style>
  :root{
    --surface:#fbfaf8; --panel:#ffffff; --ink:#1c1917; --muted:#6b6560; --line:#e4e0da;
    --wallA:#1f6feb; --wallB:#d97706; --gen:#1c1917; --back:#c9c4bd;
  }
  @media (prefers-color-scheme: dark){
    :root{ --surface:#14120f; --panel:#1c1a17; --ink:#f3efe9; --muted:#a39d95; --line:#302c27;
           --wallA:#6ea8fe; --wallB:#f0a63c; --gen:#f3efe9; --back:#4a4540; }
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--surface);color:var(--ink);
       font:16px/1.55 ui-serif,Georgia,"Times New Roman",serif;-webkit-font-smoothing:antialiased}
  .wrap{max-width:1140px;margin:0 auto;padding:40px 24px 72px}
  h1{font-size:30px;line-height:1.2;margin:0 0 6px;font-weight:600;letter-spacing:-0.01em}
  .sub{color:var(--muted);margin:0 0 28px;font-size:16px}
  .intro{border-left:2px solid var(--line);padding:2px 0 2px 18px;margin:0 0 30px;max-width:72ch}
  .intro p{margin:0 0 10px}
  .intro p:last-child{margin:0}
  .controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:0 0 22px}
  button{font:inherit;font-size:14px;padding:7px 14px;border:1px solid var(--line);
         background:var(--panel);color:var(--ink);border-radius:7px;cursor:pointer}
  button[aria-pressed="true"]{background:var(--ink);color:var(--surface);border-color:var(--ink)}
  .key{display:flex;flex-wrap:wrap;gap:18px;font-size:13.5px;color:var(--muted);margin:0 0 24px}
  .key span{display:flex;align-items:center;gap:7px}
  .sw{width:22px;height:0;border-top-width:2.5px;border-top-style:solid;display:inline-block}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:20px}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 16px 14px}
  .card h2{font-size:17px;margin:0;font-weight:600}
  .card .el{font-size:13px;color:var(--muted);margin:1px 0 8px}
  svg{display:block;width:100%;height:auto;touch-action:none;cursor:grab}
  svg:active{cursor:grabbing}
  .facts{font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted);margin-top:10px}
  .facts b{color:var(--ink);font-weight:600}
  .verdict{display:inline-block;font:12px/1 ui-sans-serif,system-ui,sans-serif;letter-spacing:.04em;
           text-transform:uppercase;padding:4px 8px;border-radius:5px;margin-top:9px}
  .real{background:color-mix(in oklab,var(--wallB) 18%,transparent);color:var(--wallB)}
  .vac{background:color-mix(in oklab,var(--muted) 14%,transparent);color:var(--muted)}
  table{border-collapse:collapse;width:100%;margin:34px 0 0;font-size:14.5px}
  caption{text-align:left;font-weight:600;padding:0 0 8px;font-size:16px}
  th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--line)}
  th:first-child,td:first-child{text-align:left}
  thead th{font-weight:600;font-size:13px;color:var(--muted)}
  tr.hl td{background:color-mix(in oklab,var(--wallB) 9%,transparent)}
  .note{color:var(--muted);font-size:14px;margin-top:14px;max-width:74ch}
</style>
</head>
<body>
<div class="wrap">
  <h1>Valence shells as one-electron cells</h1>
  <p class="sub">n = 1 to 8, with the exact walls between cells &mdash; and which of them are free</p>

  <div class="intro">
    <p>A shell of <i>n</i> electrons is represented as <i>n</i> one-electron cells at one radius: the
    spherical Voronoi regions of <i>n</i> directions. Each boundary between two neighbouring cells is a
    <b>wall</b>, an arc of the great circle equidistant from their two centres.</p>
    <p>Every wall is charged a Pauli cost &radic;(&minus;2&epsilon;) <em>except</em> &lfloor;n/2&rfloor;
    <b>partner walls</b>, which are free. A partner is the other electron of the same pair &mdash; the
    one it would share a domain with if the pair had not been cut in two &mdash; so nothing excludes the
    two and the cut is not charged. The partner walls must therefore pair up all the cells.</p>
    <p>The model stores only <em>how many</em> walls are free, never <em>which</em>. These pictures show
    when that silence is harmless: if all a shell's walls are the same length, every way of choosing the
    partners removes the same total, and the length-weighted &beta; cannot tell them apart.</p>
  </div>

  <div class="controls">
    <button id="bspin" aria-pressed="true">Rotation: on</button>
    <button id="bpart" aria-pressed="true">Partner walls: shown</button>
    <button id="bmax">Dearest choice</button>
    <button id="breset">Reset view</button>
  </div>

  <div class="key">
    <span><i class="sw" style="border-color:var(--wallA)"></i> longest wall class</span>
    <span><i class="sw" style="border-color:var(--wallB)"></i> shorter wall class</span>
    <span><i class="sw" style="border-color:var(--ink);border-top-style:dashed"></i> free (partner) wall</span>
    <span><i class="sw" style="border-color:var(--back)"></i> wall on the far side</span>
    <span>&bull; cell centre</span>
  </div>

  <div class="grid" id="grid"></div>

  <table id="tbl">
    <caption>Exact wall lengths, as great-circle arcs on the unit sphere</caption>
    <thead><tr><th>n</th><th>shape</th><th>walls</th><th>total L</th><th>class lengths</th>
      <th>partners</th><th>matchings</th><th>partner length</th><th>choice</th></tr></thead>
    <tbody></tbody>
  </table>
  <p class="note">The two shells with more than one wall class are the only ones where the undecided
  partner assignment can change anything. Under the octet configuration rule (Z &le; 10 giving a core
  pair and Z &minus; 2 valence electrons) those are <b>nitrogen</b> and <b>fluorine</b>.</p>
</div>

<script>
const PANELS = __DATA__;
let yaw = 0.6, pitch = -0.35, spin = true, showPart = true, useMax = false, drag = null;

function rot(p){
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x = p[0]*cy + p[2]*sy, z = -p[0]*sy + p[2]*cy;
  const y = p[1]*cp - z*sp,    w =  p[1]*sp + z*cp;
  return [x, y, w];
}
const R = 86, C = 100;
const sx = v => C + R*v[0], sy_ = v => C - R*v[1];

function keyOf(cells){ return cells[0]+'-'+cells[1]; }

function build(){
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  for (const p of PANELS){
    const card = document.createElement('div');
    card.className = 'card';
    const cls = p.nclass > 1 ? 'real' : 'vac';
    const verdict = p.real ? 'choice is real' : 'choice is vacuous';
    card.innerHTML = `<h2>n = ${p.n} &middot; ${p.name}</h2>
      <div class="el">${p.elem}</div>
      <svg viewBox="0 0 200 200" data-n="${p.n}" role="img"
           aria-label="${p.name}: ${p.walls.length} walls"></svg>
      <div class="facts"><b>${p.walls.length}</b> walls &middot; L <b>${p.L.toFixed(4)}</b> &middot;
        ${p.nclass || 0} class${p.nclass === 1 ? '' : 'es'} &middot;
        <b>${p.partners}</b> free</div>
      <span class="verdict ${cls}">${verdict}</span>`;
    grid.appendChild(card);
  }
  const tb = document.querySelector('#tbl tbody');
  tb.innerHTML = PANELS.map(p => `<tr class="${p.real ? 'hl' : ''}">
      <td>${p.n}</td><td>${p.name}</td><td>${p.walls.length}</td>
      <td>${p.L.toFixed(4)}</td>
      <td>${p.reps.length ? p.reps.map(r => r.toFixed(4)).join(' / ') : '&mdash;'}</td>
      <td>${p.partners}</td><td>${p.nmatch}</td>
      <td>${p.nmatch ? p.tmin.toFixed(4) + (p.real ? '&ndash;' + p.tmax.toFixed(4) : '') : '&mdash;'}</td>
      <td>${p.nmatch ? (p.real ? 'real' : 'vacuous') : '&mdash;'}</td></tr>`).join('');
}

function draw(){
  for (const p of PANELS){
    const svg = document.querySelector(`svg[data-n="${p.n}"]`);
    if (!svg) continue;
    const part = new Set((useMax ? p.match_max : p.match_min).map(keyOf));
    let s = `<circle cx="${C}" cy="${C}" r="${R}" fill="none" stroke="var(--line)" stroke-width="1"/>`;
    const back = [], front = [];
    for (const w of p.walls){
      const pr = w.pts.map(rot);
      const isPart = showPart && part.has(keyOf(w.cells));
      const col = w.cls === 0 ? 'var(--wallA)' : 'var(--wallB)';
      // split the polyline where it crosses the silhouette
      let run = [], side = null;
      const flush = () => {
        if (run.length > 1){
          const dpath = 'M' + run.map(v => `${sx(v).toFixed(1)},${sy_(v).toFixed(1)}`).join('L');
          const target = side ? front : back;
          target.push(`<path d="${dpath}" fill="none" stroke="${side ? col : 'var(--back)'}"
            stroke-width="${side ? (isPart ? 3 : 2) : 1.4}"
            ${isPart ? 'stroke-dasharray="5 3.5"' : ''} stroke-linecap="round"/>`);
        }
        run = [];
      };
      for (const v of pr){
        const f = v[2] >= 0;
        if (side === null) side = f;
        if (f !== side){ flush(); side = f; }
        run.push(v);
      }
      flush();
    }
    s += back.join('') + front.join('');
    for (const g of p.gen){
      const v = rot(g);
      if (v[2] >= 0) s += `<circle cx="${sx(v).toFixed(1)}" cy="${sy_(v).toFixed(1)}" r="3.2"
          fill="var(--gen)"/>`;
      else s += `<circle cx="${sx(v).toFixed(1)}" cy="${sy_(v).toFixed(1)}" r="2.4"
          fill="none" stroke="var(--back)" stroke-width="1.2"/>`;
    }
    svg.innerHTML = s;
  }
}

function tick(){
  if (spin && !drag){ yaw += 0.0045; draw(); }
  requestAnimationFrame(tick);
}

function bind(){
  document.getElementById('grid').addEventListener('pointerdown', e => {
    const svg = e.target.closest('svg');
    if (!svg) return;
    drag = {x:e.clientX, y:e.clientY, yaw, pitch};
    svg.setPointerCapture(e.pointerId);
  });
  addEventListener('pointermove', e => {
    if (!drag) return;
    yaw = drag.yaw + (e.clientX - drag.x) * 0.009;
    pitch = Math.max(-1.45, Math.min(1.45, drag.pitch - (e.clientY - drag.y) * 0.009));
    draw();
  });
  addEventListener('pointerup', () => { drag = null; });
  const bs = document.getElementById('bspin');
  bs.onclick = () => { spin = !spin; bs.setAttribute('aria-pressed', spin);
                       bs.textContent = 'Rotation: ' + (spin ? 'on' : 'off'); };
  const bp = document.getElementById('bpart');
  bp.onclick = () => { showPart = !showPart; bp.setAttribute('aria-pressed', showPart);
                       bp.textContent = 'Partner walls: ' + (showPart ? 'shown' : 'hidden'); draw(); };
  const bm = document.getElementById('bmax');
  bm.onclick = () => { useMax = !useMax; bm.setAttribute('aria-pressed', useMax);
                       bm.textContent = useMax ? 'Cheapest choice' : 'Dearest choice'; draw(); };
  document.getElementById('breset').onclick = () => { yaw = 0.6; pitch = -0.35; draw(); };
}

build(); bind(); draw(); tick();
</script>
</body>
</html>
"""

open(OUT, 'w').write(HTML.replace('__DATA__', PANELS))
print(f'wrote {OUT}  ({len(HTML) + len(PANELS)} bytes)', flush=True)
