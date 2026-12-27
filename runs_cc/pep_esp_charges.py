"""HF/6-31G* ESP charges for a whole small molecule given as a PQR/PDB file (2026-12-26), for the SH2 peptide in its two
forms. Same recipe as tools/fit_residue_pqr.py (Merz-Kollman shells 1.4-2.0 x vdW, ~6 points/A^2, weak restraint toward 0,
total charge constrained), but for the molecule as a whole instead of a residue with caps. Density fitting for the SCF.
Writes <out>.json: elements, xyz (A), q. usage: python3 runs_cc/pep_esp_charges.py <in.pqr> <Q> <out.json>"""
import sys, json, numpy as np
from pyscf import gto, scf
fin, Q, fout = sys.argv[1], int(sys.argv[2]), sys.argv[3]
A2B = 1.8897259886; VDW = {'H': 1.2, 'C': 1.5, 'N': 1.5, 'O': 1.4, 'P': 1.8, 'S': 1.75}
L = [l for l in open(fin) if l.startswith(('ATOM', 'HETATM'))]
el = [l[12:16].strip()[0] if l[12:16].strip()[0].isalpha() else l[12:16].strip()[1] for l in L]
X = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in L]); n = len(L)
print(f'{fin}: {n} atoms, charge {Q:+d}, elements ' + ''.join(f'{e}{el.count(e)} ' for e in sorted(set(el))), flush=True)
mol = gto.M(atom=[(e, x) for e, x in zip(el, X)], charge=Q, basis='6-31g*', unit='angstrom', verbose=0)
mf = scf.RHF(mol).density_fit(); mf.conv_tol = 1e-8; mf.max_cycle = 150; E = mf.kernel(); dm = mf.make_rdm1()
print(f'HF/6-31G* (density fitted) E {E:.6f} Ha, converged {mf.converged}, {mol.nao} basis functions', flush=True)
assert mf.converged
R = np.array([VDW[e] for e in el]); pts = []; gold = np.pi * (3 - np.sqrt(5))
for s in (1.4, 1.6, 1.8, 2.0):
    for i in range(n):
        r = s * R[i]; m = max(8, int(6 * 4 * np.pi * r * r)); k = np.arange(m) + 0.5
        z = 1 - 2 * k / m; t = gold * k; u = np.stack([np.sqrt(1 - z * z) * np.cos(t), np.sqrt(1 - z * z) * np.sin(t), z], 1)
        p = X[i] + r * u; d = np.linalg.norm(p[:, None, :] - X[None, :, :], axis=2)
        pts.append(p[(d >= s * R[None, :] - 1e-6).all(1)])
P = np.concatenate(pts) * A2B
V = np.concatenate([-np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=P[i:i + 200]), dm) for i in range(0, len(P), 200)])
V += sum(mol.atom_charge(k) / np.linalg.norm(P - mol.atom_coord(k), axis=1) for k in range(n))
D = 1.0 / np.linalg.norm(P[:, None, :] - mol.atom_coords()[None, :, :], axis=2)
lam = 1e-3; M = np.zeros((n + 1, n + 1)); M[:n, :n] = D.T @ D + lam * np.eye(n); M[:n, n] = M[n, :n] = 1
q = np.linalg.solve(M, np.concatenate([D.T @ V, [Q]]))[:n]
print(f'{len(P)} ESP points, relative RMS {np.sqrt(((D @ q - V)**2).mean() / (V**2).mean()):.4f}, sum {q.sum():+.4f}', flush=True)
for i in range(n):
    if el[i] in 'PS' or (el[i] == 'O' and abs(q[i]) > 0.7): print(f'   {L[i][12:16].strip():4s} {el[i]} {q[i]:+.4f}')
json.dump({'file': fin, 'Q': Q, 'E_hf': E, 'el': el, 'name': [l[12:16].strip() for l in L], 'resi': [int(l[22:26]) for l in L],
           'xyz': X.round(4).tolist(), 'q': q.round(5).tolist()}, open(fout, 'w'))
print('wrote', fout)
