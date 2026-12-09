"""
GAD65 / GAD67 active-site models in the CURRENT construction (2026-12-09): molecule files for h2_beta mode=gen.
Geometry: the crystal-derived site of gad65_site_atoms.js (PDB 2OKK) / gad67_site_atoms.js (2OKJ), Angstrom, Ca origin:
PLP ring core + C2' methyl + O3-H + C4'-H + imine N7 + substrate Ca(H)-Cb(H3). Added here: H on C5 (in place of the
CH2-phosphate, 1.09 A away from C4/C6), and for the protonated branches one H at 1.09 A on the free face of Ca (+up, the
side the CO2 left from) or of C4' (-up), as the old probe faces. Nuclei clamped; same frame for all states.
States (Lewis structures, same heavy atoms):
  quin : quinonoid intermediate, neutral. Ring N1(H)-C2=C3-C4(=C4')-C5=C6-N1, C4'-N7=Ca.
  ald  : external aldimine, +1 (proton at Ca). Pyridinium N1(+)=C2, C3=C4, C5=C6; C4-C4'=N7-Ca(H2).
  ket  : ketimine, +1 (proton at C4'). Same ring; C4-C4'(H2)-N7=Ca(H).
  ald and ket have IDENTICAL atoms: the branch comparison is within one composition.
Model A = site alone; model B = + Asp364 as acetate ANION (OD2 accepting the N1-H bond; the old file's OD1-H dropped).
usage: python3 gad_build.py  -> molecules/gad/<iso>_<state>_<model>.json
"""
import os, re, json, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
VAL = {'C': 4, 'N': 5, 'O': 6, 'H': 1}

def read_js(fn):
    s = open(fn).read()
    arr = lambda name: [(m[0], np.array([float(m[1]), float(m[2]), float(m[3])]))
                        for m in re.findall(r"\['([A-Z])',\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\]", s.split('var ' + name)[1].split('];')[0])]
    up = np.array([float(x) for x in re.search(r'var SITE_UP = \[([^\]]+)\]', s).group(1).split(',')])
    return arr('SITE_FIXED_A'), arr('SITE_ASP_B'), up / np.linalg.norm(up)

def build(fixed, asp, up, state, model):
    at = [list(a) for a in fixed]                     # 0 N1 1 C2 2 C3 3 C4 4 C5 5 C6 6 O3 7 C2' 8 C4' 9 N1H 10 C6H 11-13 C2'H 14 O3H 15 C4'H 16 N7 17 Ca 18 CaH 19 Cb 20-22 CbH
    X = lambda i: at[i][1]
    d5 = X(4) - 0.5 * (X(3) + X(5)); at.append(['H', X(4) + 1.09 * d5 / np.linalg.norm(d5)])   # 23 C5-H
    def face(c, nbrs, sgn):
        P = np.array([X(j) for j in nbrs]) - X(c); n = np.cross(P[1] - P[0], P[2] - P[0]); n /= np.linalg.norm(n)
        n *= np.sign(n @ up) * sgn; return X(c) + 1.09 * n
    if state == 'ald': at.append(['H', face(17, [16, 18, 19], +1)])     # 24 new H on Ca, +up
    if state == 'ket': at.append(['H', face(8, [3, 15, 16], -1)])       # 24 new H on C4', -up
    b = [(0, 9, 1), (5, 10, 1), (7, 11, 1), (7, 12, 1), (7, 13, 1), (6, 14, 1), (8, 15, 1), (17, 18, 1), (17, 19, 1),
         (19, 20, 1), (19, 21, 1), (19, 22, 1), (4, 23, 1), (1, 7, 1), (2, 6, 1), (3, 8, None), (8, 16, None), (16, 17, None)]
    if state == 'quin':
        ring = [(0, 1, 1), (1, 2, 2), (2, 3, 1), (3, 4, 1), (4, 5, 2), (5, 0, 1)]; ex = {(3, 8): 2, (8, 16): 1, (16, 17): 2}; chg0 = 0
    else:
        ring = [(0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1)]; chg0 = 1
        ex = {(3, 8): 1, (8, 16): 2, (16, 17): 1} if state == 'ald' else {(3, 8): 1, (8, 16): 1, (16, 17): 2}
    bonds = ring + [(i, j, o if o else ex[(i, j)]) for i, j, o in b]
    if state == 'ald': bonds.append((17, 24, 1))
    if state == 'ket': bonds.append((8, 24, 1))
    charges = [0] * len(at); charges[0] = chg0
    if model == 'B':
        k = len(at)
        for e, p in asp[:7]: at.append([e, p])           # CG OD1 OD2 CB H H H (the old OD1-H left out: anion)
        bonds += [(k, k + 1, 1), (k, k + 2, 2), (k, k + 3, 1), (k + 3, k + 4, 1), (k + 3, k + 5, 1), (k + 3, k + 6, 1)]
        charges += [0, -1, 0, 0, 0, 0, 0]
    # valence check: lone electrons = valence - bond orders - formal charge must be even and >= 0, H exactly one bond
    so = [0] * len(at)
    for i, j, o in bonds: so[i] += o; so[j] += o
    for i, (e, p) in enumerate(at):
        L2 = VAL[e] - so[i] - charges[i]
        assert (e == 'H' and so[i] == 1) or (e != 'H' and L2 >= 0 and L2 % 2 == 0 and so[i] + L2 // 2 <= 4), (state, model, i, e, so[i], L2)
    return at, [list(x) for x in bonds], charges

out = os.path.join(ROOT, 'molecules', 'gad'); os.makedirs(out, exist_ok=True)
for iso, fn in (('gad65', 'gad65_site_atoms.js'), ('gad67', 'gad67_site_atoms.js')):
    fixed, asp, up = read_js(os.path.join(ROOT, fn))
    for state in ('quin', 'ald', 'ket'):
        for model in ('A', 'B'):
            at, bonds, ch = build(fixed, asp, up, state, model); name = f'{iso}_{state}_{model}'
            json.dump({'name': name, 'units': 'angstrom', 'center': True, 'net_charge': int(sum(ch)),
                       'source': f'generated 2026-12-09 by runs_cc/gad_build.py from {fn} (PDB {"2OKK" if iso == "gad65" else "2OKJ"}); state {state}, model {model}',
                       'atoms': [{'el': e, 'xyz': [round(float(v), 4) for v in p]} for e, p in at], 'bonds': bonds, 'charges': ch},
                      open(f'{out}/{name}.json', 'w'))
            hn = 24 if state != "quin" else None
            extra = ''
            if hn is not None:
                host = 17 if state == 'ald' else 8; P = np.array([p for _, p in at])
                near = sorted(np.linalg.norm(P - P[hn], axis=1))[1:3]
                extra = f'  new H: {np.linalg.norm(P[hn] - P[host]):.2f} A from host, next nearest {near[1]:.2f} A'
            print(f'{name:16s} {len(at):2d} atoms  charge {sum(ch):+d}{extra}')
