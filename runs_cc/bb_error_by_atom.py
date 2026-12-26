"""Where on the protein surface is the potential wrong? RealQM (and AMBER) minus HF/6-31G* pieces, averaged over the surface points
nearest to each kind of atom (2026-12-26). Input as bb_compare.py. usage: python3 bb_error_by_atom.py <prot>"""
import sys, json, numpy as np
from scipy.spatial import cKDTree
R = '/Users/cgjoh/Development/H2O/runs_cc'; prot = sys.argv[1]; B = 1.8897259886
man = json.load(open(f'{R}/../molecules/frag_{prot}/manifest.json'))['pieces']; A = json.load(open(f'{R}/../molecules/{prot}.json'))['atoms']
el = np.array([a['el'] for a in A]); X = np.array([a['xyz'] for a in A]) * B
L = [(s, np.load(f'{R}/ref_bb/{prot}_{n}.npz')) for n, s in man]; r = np.load(f'{R}/ref_chig/{prot}_vs_amber.npz')
surf = np.load(f'{R}/ref_chig/{prot}_sad_surf.npz')['surf']; hf = sum(s * d['V_big'] for s, d in L)
T = cKDTree(X); d, near = T.query(surf); print(f'{prot}: point-to-nearest-atom distance {d.min():.2f}-{d.max():.2f} bohr (frame check)')
par = {}
for i in np.where(el == 'H')[0]: q = T.query(X[i], k=2)[1]; par[i] = q[1] if q[0] == i else q[0]
nH = {}
for i, p in par.items(): nH[p] = nH.get(p, 0) + 1
heavy = np.where(el != 'H')[0]; TH = cKDTree(X[heavy]); nb = {i: [heavy[j] for j in TH.query_ball_point(X[i], 1.95 * B) if heavy[j] != i and (el[heavy[j]] == 'S' or el[i] == 'S' or np.linalg.norm(X[heavy[j]] - X[i]) < 1.7 * B)] for i in heavy}
def kind(i):
    if el[i] == 'H':
        p = par[i]
        if el[p] == 'N': return 'H on N, charged group' if (nH[p] == 3 or (len(nb[p]) == 1 and any(sum(el[k] == 'N' for k in nb[c]) == 3 for c in nb[p]) ) or any(sum(el[k] == 'N' for k in nb[c]) == 3 for c in nb[p])) else 'H on N, neutral'
        return {'C': 'H on C', 'O': 'H on O', 'S': 'H on S'}[el[p]]
    if el[i] == 'O': return 'O, carboxylate' if nH.get(i, 0) == 0 and sum(el[k] == 'O' for k in nb[nb[i][0]]) == 2 else ('O, hydroxyl' if nH.get(i, 0) else 'O, C=O')
    return el[i]
K = np.array([kind(i) for i in near]); e, ea = r['V_rq'] - hf, r['V_amber'] - hf
print(f'  mean error RealQM {e.mean():+.4f} AMBER {ea.mean():+.4f} Ha\n  nearest atom              points   share of RealQM offset   mean error RealQM   AMBER   RMS RealQM   AMBER   mean V_HF')
for k in sorted(set(K), key=lambda k: -(K == k).sum()):
    m = K == k; print(f'  {k:24s} {m.sum():6d} {e[m].sum()/len(e):+16.4f} {e[m].mean():+20.4f} {ea[m].mean():+10.4f} {np.sqrt((e[m]**2).mean()):9.4f} {np.sqrt((ea[m]**2).mean()):9.4f} {hf[m].mean():+10.4f}')
