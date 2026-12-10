"""
WALL-SHIFT SEED WITH NOTHING IMPORTED (2026-12-10): move a converged RealQM partition's walls by a chosen shift and write a
seed for h2_beta ?seed= (&fixed=1 holds the walls there), to scan E against wall position. Unlike runs_cc/wall_shift_vs_ref.py
(shifts fitted to a CCSD density), the shift is the scan variable and no reference density enters: a relabelled cell keeps
its own |psi| (the density stays continuous), and each domain is rescaled to its electron count.
Domains are classed BOND (the cell of a proton lies in it) or OTHER (lone pairs; the pseudo-core is not a domain). Each domain
d gets a signed distance field sd_d (bohr, negative inside) from the dump's labels; the moved partition assigns each cell to
argmin_d (sd_d - t_d), with t_d = +T for bonds and -T * n_bond / n_other for the others (mean shift zero): T > 0 grows the
bond domains by about T all round and shrinks the lone pairs.
usage: python3 tools/wall_shift_seed.py DUMPDIR NAME T OUTPATH      (OUTPATH without extension, e.g. runs_cc/seeds/ws_water_p0.1)
"""
import sys, json, numpy as np
from scipy.ndimage import distance_transform_edt as edt
D, name, T, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
m = json.load(open(f'{D}/{name}.meta')); h = m['h']; S = m['NN'] + 1; A = m['atoms']
psi = np.fromfile(f'{D}/{name}.psi', '<f4')[:S**3].astype(np.float64).reshape(S, S, S)
lab = np.fromfile(f'{D}/{name}.lab', '<u4')[:S**3].reshape(S, S, S)
pos = lambda a: np.array([a['i'], a['j'], a['k']], float)
nuc = np.array([pos(a) for a in A if a['Znuc'] > 0]) * h
lo = np.maximum(np.floor(nuc.min(0) / h - 7 / h).astype(int), 0); hi = np.minimum(np.ceil(nuc.max(0) / h + 7 / h).astype(int) + 1, S)
sl = tuple(slice(lo[c], hi[c]) for c in range(3)); L = lab[sl]; q = psi[sl] ** 2
doms = [l for l in sorted(set(np.unique(L).tolist())) if l < len(A) and q[L == l].sum() * h**3 > 0.5]
protons = [pos(a) for a in A if a['el'].startswith('H') and a['Znuc'] > 0]
pl = {int(lab[tuple(np.round(p).astype(int))]) for p in protons}
bond = np.array([l in pl for l in doms]); nb, no = bond.sum(), (~bond).sum()
t = np.where(bond, T, -T * nb / max(no, 1))
SD = np.stack([(edt(L != l) - edt(L == l)) * h for l in doms]).astype(np.float32)
new = np.array(doms, np.uint32)[np.argmin(SD - t[:, None, None, None].astype(np.float32), axis=0)]
keep = ~np.isin(L, doms)                                   # cells outside the counted domains (if any) keep their label
new = np.where(keep, L, new)
labn = lab.copy(); labn[sl] = new; ps = np.abs(psi)
w = h ** 3
for l in doms:
    Z = A[l]['Z']; qq = (ps[labn == l] ** 2).sum() * w; ps[labn == l] *= np.sqrt(Z / qq)
moved = (new != L).sum()
print(f'== {name} T {T:+.3f}: {len(doms)} domains ({nb} bond, {no} other), shifts bond {T:+.3f} other {-T * nb / max(no, 1):+.3f} bohr; '
      f'cells relabelled {moved} holding {(psi[sl][new != L] ** 2).sum() * w:.3f} e')
json.dump(m, open(out + '.meta', 'w')); labn.astype('<u4').tofile(out + '.lab'); ps.astype('<f4').tofile(out + '.psi')
print('   wrote', out)
