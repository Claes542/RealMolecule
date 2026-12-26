"""Electrostatic pull between barnase and barstar in the crystal complex (1BRS B:E), for each charge set (2026-12-26). Barstar was computed as
chain F (complete chain); it is superposed on chain E by C-alpha. Energies as protein_pair_bd.html: screened Coulomb, eps 78.5, no desolvation, no
low-dielectric interior. At the crystal distance and pulled apart along the line of centres; also averaged over random turns of barstar at +15 A."""
import json, numpy as np
R = '/Users/cgjoh/Development/H2O'; Bo = 0.529177; AU2D = 2.541746
def ca(ch): return {int(l[22:26]): np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]) for l in open(R + '/molecules/pdb/dl_1brs/1BRS.pdb') if l.startswith('ATOM') and l[12:16].strip() == 'CA' and l[21] == ch and l[16] in ' A'}
def fit(P, Q):
    a, b = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - a).T @ (Q - b)); d = np.sign(np.linalg.det(U @ Vt)); M = (U @ np.diag([1, 1, d]) @ Vt).T; return M, b - M @ a, np.sqrt((((M @ P.T).T + b - M @ a - Q)**2).sum(1).mean())
def body(p, ch):
    d = json.load(open(f'{R}/protein_esp/{p}_mfcc_q.json')); X = np.array([a[1:] for a in d['atoms']]) * Bo; A = json.load(open(f'{R}/molecules/{p}.json'))['atoms']
    c = ca(ch); m = [np.array(a['xyz']) for a in A if a['name'] == 'CA']; 
    best = None                                            # residue numbering offset: smallest rmsd
    for off in range(-5, 8):
        k = [i for i in range(len(m)) if i + off in c]
        if len(k) < 60: continue
        t = fit(np.array([m[i] for i in k]), np.array([c[i + off] for i in k]))
        if best is None or t[2] < best[2]: best = (*t, off, len(k))
    M, t, rms, off, n = best; print(f'{p} -> chain {ch}: {n} CA, rmsd {rms:.2f} A'); return (M @ X.T).T + t, d
XA, dA = body('barnase', 'B'); XB, dB = body('barstar', 'E'); hv = lambda d: np.array([a[0] != 'H' for a in d['atoms']])
D = np.linalg.norm(XA[hv(dA)][:, None] - XB[hv(dB)][None], axis=2); print(f'heavy-atom contacts < 4.5 A: {(D < 4.5).sum()}, closest {D.min():.2f} A')
kap = np.sqrt(0.15) / 3.04; ax = XB.mean(0) - XA.mean(0); print(f'centre distance {np.linalg.norm(ax):.1f} A'); ax /= np.linalg.norm(ax)
def E(qa, qb, X, k=kap): r = np.linalg.norm(XA[:, None] - X[None], axis=2); return 332.0637 / 78.5 * (qa[:, None] * qb[None] * np.exp(-k * r) / r).sum()
from numpy.random import default_rng
def rrot(g): q = g.normal(size=4); q /= np.linalg.norm(q); w, x, y, z = q; return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
print('energy (kcal/mol), 0.15 M salt, barstar pulled out by      0 A     5 A    10 A    15 A | random turns at +15 A: mean, spread | dipole of barnase, barstar charges (D)')
for s, n in (('rq', 'RealQM'), ('ref', 'HF'), ('amber', 'AMBER')):
    qa, qb = np.array(dA['q_' + s]), np.array(dB['q_' + s]); e = [E(qa, qb, XB + x * ax) for x in (0, 5, 10, 15)]; g = default_rng(0); c = XB.mean(0)
    w = [E(qa, qb, (rrot(g) @ (XB - c).T).T + c + 15 * ax) for _ in range(30)]; mu = [np.linalg.norm((q[:, None] * (X - X.mean(0))).sum(0)) / Bo * AU2D for q, X in ((qa, XA), (qb, XB))]
    print(f'  {n:50s}' + ''.join(f'{v:8.2f}' for v in e) + f' | {np.mean(w):7.2f} {np.std(w):6.2f} | {mu[0]:6.1f} {mu[1]:6.1f}')
print(f'  {"net charge only":50s}' + ''.join(f'{332.0637/78.5*(-12)*np.exp(-kap*r)/r:8.2f}' for r in np.linalg.norm(XB.mean(0) - XA.mean(0)) + np.array([0, 5, 10, 15])))
