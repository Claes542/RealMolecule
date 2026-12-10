# runs_cc/valence_mesh.py (2026-12-10, for realqm_vs_hf.tex). usage: python3 valence_mesh.py MOLECULE.json R_C HALF_BOX [R_H]
"""Mesh resolution needed by the VALENCE: HF/cc-pVTZ valence density (total minus the Pipek-Mezey 1s pair), sampled on a
cubic mesh of spacing h, outside the pseudo-core radius r_c around the heavy atom. Per h:
  T_h  = 1/2 sum over mesh edges with both ends outside r_c of ((s_i - s_j)/h)^2 h^3,  s = sqrt(rho_val)   [vW of the valence]
  N_h  = sum rho_val h^3 outside r_c;   mu_h = dipole of (valence outside r_c + nuclei - core charge at the heavy nucleus)
Mesh points are offset by a random sub-cell shift (fixed seed), so atoms do not sit on mesh points."""
import sys, json, numpy as np
from pyscf import gto, scf, dft, lo
f, rc, L = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); rH = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
d = json.load(open(f)); mol = gto.M(atom=[(a['el'], a['xyz']) for a in d['atoms']], unit=d['units'], basis='cc-pvtz', verbose=0)
mf = scf.RHF(mol).run(); Co = mf.mo_coeff[:, mf.mo_occ > 0]; Lm = lo.PM(mol, Co).kernel()
X0 = mol.atom_coord(0)
g = dft.gen_grid.Grids(mol); g.level = 4; g.build()
ph = dft.numint.eval_ao(mol, g.coords) @ Lm
core = int(np.argmax([np.sum(g.weights * ph[:, i] ** 2 * (np.linalg.norm(g.coords - X0, axis=1) < 0.3)) for i in range(Lm.shape[1])]))
V = Lm[:, [i for i in range(Lm.shape[1]) if i != core]]
Zc = mol.atom_charges().astype(float); Zc[0] -= 2                      # nuclei with the core pair's charge removed at the heavy atom
mu_nuc = Zc @ mol.atom_coords()
rng = np.random.default_rng(1); off = rng.uniform(-0.5, 0.5, 3)
print(f'== {d["name"]}: H spheres {rH} excluded; r_c {rc} bohr around {mol.atom_pure_symbol(0)}, box {2*L} bohr, valence electrons {2*V.shape[1]}')
for h in (0.4, 0.3, 0.2, 0.15, 0.1, 0.075):
    n = int(2 * L / h); ax = (np.arange(n) - n / 2 + 0.5 + off[None, :].T) * h      # 3 x n, per-axis offset
    s = np.empty((n, n, n)); out = np.empty((n, n, n), bool)
    for i in range(n):
        P = np.stack(np.meshgrid([ax[0, i]], ax[1], ax[2], indexing='ij'), -1).reshape(-1, 3) + X0
        rho = 2 * np.sum((dft.numint.eval_ao(mol, P) @ V) ** 2, 1)
        s[i] = np.sqrt(np.maximum(rho, 0)).reshape(n, n); out[i] = ((np.linalg.norm(P - X0, axis=1) >= rc) & np.all(np.linalg.norm(P[:, None] - mol.atom_coords()[None, 1:], axis=2) >= rH, axis=1)).reshape(n, n)
    T = 0.0
    for a in range(3):
        sl1 = [slice(None)] * 3; sl2 = [slice(None)] * 3; sl1[a] = slice(1, None); sl2[a] = slice(None, -1)
        m = out[tuple(sl1)] & out[tuple(sl2)]
        T += 0.5 * np.sum(((s[tuple(sl1)] - s[tuple(sl2)])[m] / h) ** 2) * h ** 3
    rho = s ** 2 * out; Nv = rho.sum() * h ** 3
    G = np.stack(np.meshgrid(ax[0], ax[1], ax[2], indexing='ij'), -1) + X0
    mu = mu_nuc - np.einsum('ijk,ijkx->x', rho, G) * h ** 3
    print(f'  h {h:5.3f} ({n}^3): T_vW(valence, r>r_c) {T:8.4f}  electrons outside r_c {Nv:6.4f}  |mu| {np.linalg.norm(mu) * 2.541746:6.4f} D', flush=True)
