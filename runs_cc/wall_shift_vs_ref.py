"""WALL-SHIFT CHECK (2026-12-08). Can RealQM's partition, with its WALLS MOVED, hold the CCSD valence density at exactly
2 electrons per domain -- and how far must each wall move? Each domain d gets a signed distance field sd_d (bohr,
negative inside, positive outside, from RealQM's own labels); the moved partition assigns each cell to argmin_d
(sd_d - t_d), so t_d > 0 grows domain d by about t_d all round, t_d < 0 shrinks it; t = 0 is RealQM's partition.
The t_d are iterated until every domain holds 2.000 reference electrons (mean t fixed at 0). Reports t_d, the
electrons moved, and per domain the charge centre: RealQM vs reference in the MOVED domain (what walls cannot fix).
usage: python3 wall_shift_vs_ref.py DUMPDIR NAME [basis=aug-cc-pvtz] [SEEDOUT]
With SEEDOUT: writes SEEDOUT.{meta,lab,psi} for h2_beta ?seed= (moved labels, psi = RealQM psi rescaled per moved domain, kernels untouched).
"""
import sys, json, numpy as np
from pyscf import gto, scf, cc, dft
from scipy.ndimage import distance_transform_edt as edt
D, name = sys.argv[1:3]; basis = sys.argv[3] if len(sys.argv) > 3 else 'aug-cc-pvtz'; seedout = sys.argv[4] if len(sys.argv) > 4 else None
m = json.load(open(f'{D}/{name}.meta')); h = m['h']; S = m['NN'] + 1; A = m['atoms']
psi = np.fromfile(f'{D}/{name}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S)
lab = np.fromfile(f'{D}/{name}.lab', '<u4')[:S**3].reshape(S, S, S)
pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
HV = {}
for a in A:
    if a['el'] and not a['el'].startswith('H') and a['Znuc'] > 0: HV.setdefault(tuple(np.round(pos(a), 6)), a['el'][0])
Hs = [pos(a) for a in A if a['el'].startswith('H')]
mol = gto.M(atom=[(e, np.array(k)) for k, e in HV.items()] + [('H', p) for p in Hs], unit='bohr', basis=basis, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-10); nc = sum(5 if e == 'S' else 1 for e in HV.values())
mc = cc.CCSD(mf); mc.frozen = nc; mc.kernel(); dm = mf.mo_coeff @ mc.make_rdm1() @ mf.mo_coeff.T
Cc = mf.mo_coeff[:, :nc]; dmv = dm - 2 * Cc @ Cc.T
# work on the sub-box around the molecule (7 bohr margin)
R = mol.atom_coords(); lo = np.maximum(np.floor((R.min(0) - 7) / h).astype(int), 0); hi = np.minimum(np.ceil((R.max(0) + 7) / h).astype(int) + 1, S)
sl = tuple(slice(lo[c], hi[c]) for c in range(3)); L = lab[sl]; rq = psi[sl]**2
doms = [l for l in sorted(set(np.unique(L).tolist())) if l < len(A) and rq[L == l].sum() * h**3 > 0.5]
idx = np.argwhere(np.ones(L.shape, bool)); P = (idx + lo) * h
rf = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, P[i:i + 40000]), dmv) for i in range(0, len(P), 40000)]).reshape(L.shape)
w = h**3
SD = np.stack([(edt(L != l) - edt(L == l)) * h for l in doms]).astype(np.float32)
t = np.zeros(len(doms)); best = (9, None, None); SDf = SD
for it in range(1500):
    new = np.argmin(SDf - t[:, None, None, None].astype(np.float32), axis=0)
    N = np.array([rf[new == k].sum() * w for k in range(len(doms))]); err = np.abs(N - 2).max()
    if err < best[0]: best = (err, t.copy(), new)
    if err < 2e-3: break
    t += (0.15 if it < 300 else 0.04) * (2 - N); t -= t.mean()
err, t, new = best; N = np.array([rf[new == k].sum() * w for k in range(len(doms))])
N0 = np.array([rf[L == l].sum() * w for l in doms])
moved = (new != np.searchsorted(doms, np.where(np.isin(L, doms), L, doms[0])))
print(f'== {name}: {len(doms)} domains, {it} iterations, max |N-2| {np.abs(N - 2).max():.4f}; cells relabelled {moved.mean() * 100:.1f}% holding {rf[moved].sum() * w:.3f} ref e')
print('   domain    N_ref(RealQM walls)  wall shift t (bohr)   centre RealQM vs ref-in-moved-domain (bohr)')
G = P.reshape(*L.shape, 3)
for k, l in enumerate(doms):
    s0 = L == l; s1 = new == k
    c_rq = (G[s0] * rq[s0][:, None]).sum(0) / rq[s0].sum(); c_rf = (G[s1] * rf[s1][:, None]).sum(0) / rf[s1].sum()
    print(f'   {A[l]["el"]:<8s} {N0[k]:8.3f}            {t[k]:+7.3f}             {np.linalg.norm(c_rq - c_rf):.3f}  (d = {np.round(c_rq - c_rf, 3)})')
if seedout:
    labn = lab.copy(); labn[sl] = np.array(doms, np.uint32)[new]
    # psi: |RealQM psi| where the cell kept its label; sqrt(ref valence) on relabelled cells; each moved domain rescaled to 2 e
    ps = np.abs(psi).copy(); sub = ps[sl]; Lold = L; chg = (np.array(doms)[new] != Lold); sub[chg] = np.sqrt(rf[chg]); ps[sl] = sub
    for l in doms:
        q = (ps[labn == l]**2).sum() * w; ps[labn == l] *= np.sqrt(2.0 / q)
    json.dump(m, open(seedout + '.meta', 'w')); labn.astype('<u4').tofile(seedout + '.lab'); ps.astype('<f4').tofile(seedout + '.psi')
    print('   wrote seed', seedout, '(relabelled cells', int(chg.sum()), ')')
