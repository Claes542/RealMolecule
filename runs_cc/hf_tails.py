"""
WHERE HF's PAULI KINETIC ENERGY SITS (2026-12-10, for realqm_vs_hf.tex). Closed-shell RHF density, occupied orbitals
rotated to Pipek-Mezey localised form (the rotation changes no density or energy). On the PySCF integration grid:
    tau(r)  = sum_i |grad phi_i|^2            (orbital kinetic energy density, 2 electrons per orbital, x 1/2)
    t_vW(r) = |grad rho|^2 / (8 rho)          (von Weizsacker: the one-electron form, what free-wall RealQM has)
    t_P(r)  = tau - t_vW >= 0                 (Pauli kinetic energy density)
Each point is classed by the share of the density carried by its dominant localised orbital, w = max_i 2 phi_i^2 / rho:
w near 1 = inside one orbital's region (a RealQM domain), w small = where orbitals overlap (a RealQM wall).
Points within RC bohr of a heavy nucleus are counted separately (CORE: RealQM's pseudo-core region).
Prints T_s = Tr(D T) as a check on the grid sum, T_vW, T_P, and the share of electrons, volume-weighted and T_P per class.
usage: python3 hf_tails.py MOLECULE.json BASIS [CHKFILE]    (CHKFILE: reuse a converged RHF, e.g. ref_chig/chig_hf631gs.chk)
"""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
from pyscf import gto, scf, dft, lo, lib
mj, basis = sys.argv[1], sys.argv[2]; chk = sys.argv[3] if len(sys.argv) > 3 else None
RC, BLK = 0.7, 4000
d = json.load(open(mj))
mol = gto.M(atom=[(a['el'], a['xyz']) for a in d['atoms']], charge=d.get('net_charge', 0), basis=basis,
            unit=d.get('units', 'angstrom'), verbose=0, max_memory=12000)
t0 = time.time()
if chk:
    C = lib.chkfile.load(chk, 'scf/mo_coeff'); occ = lib.chkfile.load(chk, 'scf/mo_occ')
else:
    mf = scf.RHF(mol); mf.conv_tol = 1e-10; mf.kernel(); C, occ = mf.mo_coeff, mf.mo_occ
Co = C[:, occ > 0]; nocc = Co.shape[1]
L = lo.PM(mol, Co).kernel()
D = 2 * Co @ Co.T
Ts = float(np.einsum('ij,ji', mol.intor('int1e_kin'), D))
g = dft.gen_grid.Grids(mol); g.level = 3; g.build()
heavy = np.array([mol.atom_coord(i) for i in range(mol.natm) if mol.atom_charge(i) > 1])
edges = [0.0, 0.5, 0.7, 0.9, 1.01]
acc = {k: np.zeros(4) for k in ['core'] + [f'{a:.1f}-{b:.1f}' for a, b in zip(edges[:-1], edges[1:])]}   # electrons, vol(rho>1e-3), T_P, T_vW
tot = np.zeros(3)
for s in range(0, g.weights.size, BLK):
    x, w = g.coords[s:s + BLK], g.weights[s:s + BLK]
    ao = dft.numint.eval_ao(mol, x, deriv=1)
    phi = ao[0] @ L; gphi = np.stack([ao[k] @ L for k in (1, 2, 3)])
    rho = 2 * np.sum(phi ** 2, 1); grho = 4 * np.einsum('xpi,pi->xp', gphi, phi)
    tau = np.sum(gphi ** 2, axis=(0, 2))
    ok = rho > 1e-12
    tvw = np.where(ok, np.sum(grho ** 2, 0) / (8 * np.where(ok, rho, 1)), 0.0)
    tp = tau - tvw
    tot += [np.sum(w * tau), np.sum(w * tvw), np.sum(w * rho)]
    share = np.where(ok, 2 * np.max(phi ** 2, 1) / np.where(ok, rho, 1), 1.0)
    core = (np.min(np.linalg.norm(x[:, None] - heavy[None], axis=2), 1) < RC) if len(heavy) else np.zeros(len(w), bool)
    sig = rho > 1e-3
    for k, (a, b) in zip(list(acc)[1:], zip(edges[:-1], edges[1:])):
        m = (~core) & (share >= a) & (share < b)
        acc[k] += [np.sum(w[m] * rho[m]), np.sum(w[m & sig]), np.sum(w[m] * tp[m]), np.sum(w[m] * tvw[m])]
    acc['core'] += [np.sum(w[core] * rho[core]), np.sum(w[core & sig]), np.sum(w[core] * tp[core]), np.sum(w[core] * tvw[core])]
Tg, Tvw, Ne = tot; TP = Tg - Tvw
print(f'== {d.get("name", mj)} {basis}: {mol.natm} atoms, {mol.nelectron} electrons, {mol.nao} basis functions, {nocc} occupied, '
      f'grid {g.weights.size} points, {time.time() - t0:.0f} s')
print(f'   T_s = Tr(DT) {Ts:.4f}  grid {Tg:.4f} (diff {Tg - Ts:+.4f})  electrons on grid {Ne:.3f}')
print(f'   T_vW {Tvw:.4f}  T_P = T_s - T_vW {TP:.4f} Ha  ({TP / Tg * 100:.1f}% of T_s)')
print(f'   {"class (dominant share w)":26s} {"electrons %":>11s} {"volume % (rho>1e-3)":>20s} {"T_P %":>7s} {"T_P Ha":>8s} {"T_P per electron":>17s}')
V = sum(v[1] for v in acc.values())
for k, (ne, vol, tpk, tvk) in acc.items():
    print(f'   {k:26s} {ne / Ne * 100:11.1f} {vol / V * 100:20.1f} {tpk / TP * 100:7.1f} {tpk:8.4f} {tpk / max(ne, 1e-12):17.4f}')
