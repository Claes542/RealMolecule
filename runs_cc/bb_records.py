"""Records of barnase and barstar for protein_simulator.html (surface potential) and protein_pair_bd.html (charges) (2026-12-26).
Potentials: computed from the densities at 3000 surface points (ref_chig/<prot>_vs_amber.npz; HF = sum of the pieces in ref_bb).
Charges: one per atom, fitted to those points with the net charge fixed (as esp_fit_charges.py), restraint toward 0 chosen by five-fold
cross-validation; the held-out error is what the charges get wrong at points they have not seen. AMBER: its own charges, no fit.
Surface: superposition-of-atoms rho = 0.001 (as sad_surf_fast.py) on a 0.8 bohr grid, surface nets; its COLOURS come from the fitted charges.
Writes protein_esp/<prot>_mfcc.json and protein_esp/<prot>_mfcc_q.json. usage: python3 bb_records.py barnase barstar"""
import sys, json, numpy as np
from scipy.spatial import cKDTree
R = '/Users/cgjoh/Development/H2O/runs_cc'; B = 1.8897259886
def solve(D, y, Q, lam):
    n = D.shape[1]; M = np.zeros((n + 1, n + 1)); M[:n, :n] = D.T @ D + lam * len(y) * 1e-3 * np.eye(n); M[:n, n] = M[n, :n] = 1
    return np.linalg.solve(M, np.concatenate([D.T @ y, [Q]]))[:n]
def surface(X, el, g=0.8, RC=14.0):
    src = open(R + '/sad_surf_fast.py').read(); ns = {'np': np}
    exec('from pyscf import gto, dft, scf', ns); ns.update(el=el, X=X, RC=RC, g=g, rt=np.linspace(0, RC, 14001), tab={})
    exec(src[src.index('for e in sorted(set(el)):'):src.index('f = rho - 0.001')], ns); f = ns['rho'] - 0.001; lo = ns['lo']
    ins = f > 0; c = np.zeros(np.array(f.shape) - 1, int); P = np.zeros(c.shape + (3,)); N = np.zeros(c.shape)
    I = np.stack(np.meshgrid(*[np.arange(n) for n in f.shape], indexing='ij'), -1).astype(float); quads = []
    for a in range(3):   # surface nets: one vertex per cell at the mean of its edge crossings, one quad per crossed edge
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[a] = slice(0, -1); s1[a] = slice(1, None); f0, f1 = f[tuple(s0)], f[tuple(s1)]
        E = np.argwhere((f0 > 0) != (f1 > 0)); t = f0[tuple(E.T)] / (f0[tuple(E.T)] - f1[tuple(E.T)]); p = E.astype(float); p[:, a] += t
        b, d = (a + 1) % 3, (a + 2) % 3; four = []
        for ob, od in ((0, 0), (1, 0), (1, 1), (0, 1)):
            k = E.copy(); k[:, b] -= ob; k[:, d] -= od; np.add.at(P, tuple(k.T), p); np.add.at(N, tuple(k.T), 1); four.append(k)
        q = np.stack(four, 1); fl = f0[tuple(E.T)] < 0; q[fl] = q[fl][:, ::-1]; quads.append(q)
    q = np.concatenate(quads); used = N > 0; idx = -np.ones(N.shape, int); idx[used] = np.arange(used.sum()); V = lo + g * P[used] / N[used][:, None]
    F = idx[q[..., 0], q[..., 1], q[..., 2]]; F = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components   # outer sheet only
    n, l = connected_components(coo_matrix((np.ones(len(F) * 2), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), shape=(len(V),) * 2), False)
    k = np.bincount(l).argmax(); keep = l == k; new = np.cumsum(keep) - 1; print(f'  surface {keep.sum()} vertices ({n - 1} inner pockets dropped)'); return V[keep], new[F[keep[F[:, 0]]]]
if __name__ == '__main__':
  for prot in sys.argv[1:]:
    J = json.load(open(f'{R}/../molecules/{prot}.json')); man = json.load(open(f'{R}/../molecules/frag_{prot}/manifest.json'))['pieces']
    X = np.array([a['xyz'] for a in J['atoms']]) * B; el = np.array([a['el'] for a in J['atoms']]); Q = J['net_charge']
    r = np.load(f'{R}/ref_chig/{prot}_vs_amber.npz'); S = r['surf']; hf = sum(s * np.load(f'{R}/ref_bb/{prot}_{n}.npz')['V_big'] for n, s in man)
    pq = [l for l in open(f'{R}/../molecules/pdb/1BRS_{"B" if prot == "barnase" else "F"}_amber.pqr') if l.startswith('ATOM')]
    Xp = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in pq]) * B; d, j = cKDTree(Xp).query(X); assert d.max() < 1e-2 and len(set(j)) == len(X)
    qs = {'amber': np.array([float(l.split()[-2]) for l in pq])[j]}
    D = 1 / np.linalg.norm(S[:, None] - X[None], axis=2); fold = np.random.default_rng(1).integers(0, 5, len(S)); print(f'{prot}: {len(X)} atoms, Q {Q:+d}'); info = {}
    for k, y in (('rq', r['V_rq']), ('ref', hf)):
        best = None
        for lam in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
            e = np.concatenate([D[fold == i] @ solve(D[fold != i], y[fold != i], Q, lam) - y[fold == i] for i in range(5)]); rm = np.sqrt((e**2).mean())
            if best is None or rm < best[0]: best = (rm, lam)
        q = qs[k] = solve(D, y, Q, best[1]); f = D @ q
        info[k] = dict(Q=Q, lam=best[1], rms_Ha=round(float(np.sqrt(((f - y)**2).mean())), 5), heldout_rms_Ha=round(float(best[0]), 5), corr=round(float(np.corrcoef(f, y)[0, 1]), 4), max_abs_q=round(float(abs(q).max()), 3)); print(' ', k, info[k])
    ya = D @ qs['amber']; print('  amber charges against V_amber: max diff', abs(ya - r['V_amber']).max())
    at = [[e, *map(lambda v: round(float(v), 3), x)] for e, x in zip(el, X)]
    json.dump({'name': prot + '_mfcc_q', 'atoms': at, 'units': 'bohr, e', **{'q_' + k: [round(float(v), 5) for v in q] for k, q in qs.items()}, **{'fit_' + k: v for k, v in info.items()}}, open(f'{R}/../protein_esp/{prot}_mfcc_q.json', 'w'))
    V, F = surface(X, el); pot = {k: np.concatenate([(1 / np.linalg.norm(V[i:i + 2000, None] - X[None], axis=2)) @ q for i in range(0, len(V), 2000)]) for k, q in qs.items()}
    a, b = r['V_rq'], hf
    json.dump({'name': prot + ' MFCC', 'g': 0.8, 'corr': round(float(np.corrcoef(a, b)[0, 1]), 3), 'slope': round(float(np.polyfit(b - b.mean(), a - a.mean(), 1)[0]), 2), 'atoms': at, 'bonds': [[int(x) for x in bb[:3]] for bb in J['bonds']],
               'V': [round(float(v), 2) for v in V.ravel()], 'F': [int(i) for i in F.ravel()], **{k: [round(float(v), 4) for v in pot[k]] for k in ('ref', 'rq', 'amber')}}, open(f'{R}/../protein_esp/{prot}_mfcc.json', 'w'))
