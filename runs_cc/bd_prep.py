"""Input for bd_pair.c and protein_pair_bd.html (2026-12-26): crystal pose of barnase-barstar (1BRS B:E) and its polar contact pairs.
Writes protein_esp/barnase_barstar_pose.json and scratch-free text input runs_cc/bd/<set>.txt for the charge sets rq, ref (HF), amber, net, none.
Bodies centred on the mean of all atoms, as in the page. Native pairs: N/O of barnase to N/O of barstar within 5.5 A in the crystal pose."""
import os, numpy as np, json
src = open('/Users/cgjoh/Development/H2O/runs_cc/bb_native_pose.py').read(); src = src[:src.index("D = np.linalg.norm(XA[hv")].replace('return (M @ X.T).T + t, d', 'return X, M, t, d'); src = src.replace("XA, dA = body('barnase', 'B'); XB, dB = body('barstar', 'E')", "(xa, Ma, ta, dA), (xb, Mb, tb, dB) = body('barnase', 'B'), body('barstar', 'E')")
exec(src); ca_, cb_ = xa.mean(0), xb.mean(0); xa, xb = xa - ca_, xb - cb_
Rr = Ma.T @ Mb; off = Ma.T @ ((Mb @ cb_ + tb) - (Ma @ ca_ + ta)); w = (Rr @ xb.T).T + off
el = [np.array([a[0] for a in d['atoms']]) for d in (dA, dB)]; pol = [np.where((e == 'N') | (e == 'O'))[0] for e in el]
d = np.linalg.norm(xa[pol[0]][:, None] - w[pol[1]][None], axis=2); P = [(int(pol[0][i]), int(pol[1][j]), round(float(d[i, j]), 2)) for i, j in np.argwhere(d < 5.5)]
nm = [json.load(open(f'{R}/molecules/{p}.json'))['atoms'] for p in ('barnase', 'barstar')]; lab = lambda a: f"{a['res']}{a['resi']}-{a['name']}"
print(f'centre distance {np.linalg.norm(off):.2f} A; {len(P)} polar pairs < 5.5 A; closest:', [f'{lab(nm[0][i])}:{lab(nm[1][j])} {x}' for i, j, x in sorted(P, key=lambda p: p[2])[:12]])
json.dump({'A': 'barnase_mfcc_q', 'B': 'barstar_mfcc_q', 'R': [round(float(v), 6) for v in Rr.ravel()], 'c': [round(float(v), 3) for v in off], 'pairs': P}, open(f'{R}/protein_esp/barnase_barstar_pose.json', 'w'))
os.makedirs(f'{R}/runs_cc/bd', exist_ok=True)
def dif(x):   # as the page: Stokes-Einstein, sphere of the same Rg plus 1.5 A
    rg = np.sqrt((x**2).sum(1).mean()); RH = np.sqrt(5 / 3) * rg + 1.5; kt = 1.380649e-23 * 298.15; return RH, kt / (6 * np.pi * 8.9e-4 * RH * 1e-10) * 1e8, kt / (8 * np.pi * 8.9e-4 * (RH * 1e-10)**3) * 1e-12
for s in ('rq', 'ref', 'amber', 'net', 'none'):
    with open(f'{R}/runs_cc/bd/{s}.txt', 'w') as f:
        for x, dd, e in ((xa, dA, el[0]), (xb, dB, el[1])):
            q = np.zeros(len(x)) if s in ('net', 'none') else np.array(dd['q_' + s]); Q = round(sum(dd['q_amber'])); X = x
            if s == 'net': X = np.vstack([x, [0, 0, 0]]); q = np.append(q, Q); e = np.append(e, 'X')
            RH, Dt, Dr = dif(x); f.write(f'{len(X)} {0 if s == "none" else Q} {Dt:.6e} {Dr:.6e}\n')
            for (a, b, c), qq, k in zip(X, q, e): f.write(f'{a:.4f} {b:.4f} {c:.4f} {qq:.5f} {int(k not in "HX")}\n')
        f.write(f'{len(P)}\n' + ''.join(f'{i} {j}\n' for i, j, _ in P) + ' '.join(f'{v:.6f}' for v in Rr.ravel()) + '\n' + ' '.join(f'{v:.4f}' for v in off) + '\n')
print('RH, Dt, Dr', dif(xa), dif(xb))
