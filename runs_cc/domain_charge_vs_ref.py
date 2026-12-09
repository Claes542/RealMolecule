"""WHERE IS THE C-N/O POLARITY EXCESS? (2026-12-08) A RealQM gen dump against the CCSD (frozen-core) VALENCE density
on RealQM's OWN domains: each grid cell is assigned to the domain RealQM put it in; the reference valence density
(total minus the frozen 1s cores) is integrated per domain. Reports per domain: electrons RealQM / reference, and
the domain's first moment -int rho r (its dipole contribution, origin = nuclear centroid), RealQM minus reference.
Reference valence density inside the kernels (no RealQM cell) is reported separately.
usage: python3 domain_charge_vs_ref.py DUMPDIR NAME [basis=aug-cc-pvtz] [method=ccsd|hf]
"""
import sys, json, numpy as np
from pyscf import gto, scf, cc, dft
D, name = sys.argv[1:3]; basis = sys.argv[3] if len(sys.argv) > 3 else 'aug-cc-pvtz'; meth = sys.argv[4] if len(sys.argv) > 4 else 'ccsd'
m = json.load(open(f'{D}/{name}.meta')); h = m['h']; S = m['NN'] + 1; A = m['atoms']
psi = np.fromfile(f'{D}/{name}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S)
lab = np.fromfile(f'{D}/{name}.lab', '<u4')[:S**3].reshape(S, S, S)
pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
HV = {}
for a in A:
    if a['el'] and not a['el'].startswith('H') and a['Znuc'] > 0: HV.setdefault(tuple(np.round(pos(a), 6)), a['el'][0])
Hs = [pos(a) for a in A if a['el'].startswith('H')]
mol = gto.M(atom=[(e, np.array(k)) for k, e in HV.items()] + [('H', p) for p in Hs], unit='bohr', basis=basis, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-10); nc = sum(5 if e == 'S' else 1 for e in HV.values())   # frozen core = inside the RealQM kernel (S: 1s2s2p)
if meth == 'ccsd':
    mc = cc.CCSD(mf); mc.frozen = nc; mc.kernel(); dm = mf.mo_coeff @ mc.make_rdm1() @ mf.mo_coeff.T
else: dm = mf.make_rdm1()
Cc = mf.mo_coeff[:, :nc]; dmv = dm - 2 * Cc @ Cc.T          # valence density matrix (cores frozen at HF)
R0 = mol.atom_coords().mean(0); Zv = sum(mol.atom_charge(k) for k in range(mol.natm)) - 2 * nc
# cells near the molecule
idx = np.argwhere(np.ones((S, S, S), bool)); P = idx * h
near = np.min([np.linalg.norm(P - mol.atom_coord(k), axis=1) for k in range(mol.natm)], axis=0) < 7.0
idx, P = idx[near], P[near]; L = lab[tuple(idx.T)]; rq = psi[tuple(idx.T)]**2
rf = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, P[i:i + 40000]), dmv) for i in range(0, len(P), 40000)])
w = h**3; inside = L >= len(A)
print(f'== {name}: {meth}/{basis}  valence electrons ref {rf.sum() * w:.3f} (of {Zv}), RealQM {rq.sum() * w:.3f}; ref valence on cells with NO RealQM domain (kernels) {rf[inside].sum() * w:.3f}')
mu = lambda r, x: -(r[:, None] * (x - R0)).sum(0) * w
tot_rq = np.zeros(3); tot_rf = np.zeros(3)
print('   domain(s)                      N RealQM  N ref   dmu RealQM-ref (au, x y z)        |dmu|')
for l in sorted(set(L[~inside].tolist())):
    s = L == l; d = mu(rq[s], P[s]) - mu(rf[s], P[s]); tot_rq += mu(rq[s], P[s]); tot_rf += mu(rf[s], P[s])
    print(f'   {l:3d} {A[l]["el"]:<8s} Z{A[l]["Z"]}          {rq[s].sum() * w:7.3f} {rf[s].sum() * w:7.3f}   {d[0]:+7.3f} {d[1]:+7.3f} {d[2]:+7.3f}   {np.linalg.norm(d):.3f}')
ncore = {e: (10 if e == 'S' else 2) for e in 'CNOS'}
nuc = sum((mol.atom_charge(k) - ncore.get(mol.atom_symbol(k), 0)) * (mol.atom_coord(k) - R0) for k in range(mol.natm))
murq = nuc + tot_rq; muref = nuc + tot_rf + mu(rf[inside], P[inside])
print(f'   dipole valence+kernels: RealQM {murq.round(3)} |{np.linalg.norm(murq) * 2.541746:.2f} D|  ref {muref.round(3)} |{np.linalg.norm(muref) * 2.541746:.2f} D|  (ref includes its in-kernel valence)')
