"""Surface test of a RealQM dump of a LARGE molecule against a saved reference density (2026-12-04).
dist_test.py finds the rho = 0.001 surface along rays from one centre, which fails for a protein (not star-shaped) and
needs CCSD. Here: the reference AO density matrix comes from ref_protein.py (HF/6-31G*, saved in the molecule-JSON frame);
the reference surface rho_ref = 0.001 is found on a 0.4-bohr grid (sign changes between neighbours, linear interpolation),
thinned to ~NPTS points; ESP of both at those points; the frame shift JSON -> dump is fitted from the nuclear positions
(no rotation: the driver only centres). RealQM cells are summed in 2x2x2 blocks for the ESP (points lie >= 2 bohr out).
usage: python3 dist_protein.py <dumpdir> <name> <molecule.json> <ref_prefix> [basis]
"""
import sys, json, numpy as np
from pyscf import gto, dft
D, name, mj, ref = sys.argv[1:5]; basis = sys.argv[5] if len(sys.argv) > 5 else '6-31g*'
AU2D, BOHR, NPTS = 2.541746, 1.8897259886, 3000
d = json.load(open(mj))
mol = gto.M(atom=[(a['el'], a['xyz']) for a in d['atoms']], charge=d.get('net_charge', 0), basis=basis, unit='angstrom', verbose=0)
dm = np.load(ref + '_dm.npy')
meta = json.load(open(f'{D}/{name}.meta')); NN, h = meta['NN'], meta['h']; S = NN + 1; A = meta['atoms']
psi = np.fromfile(f'{D}/{name}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S)
lab = np.fromfile(f'{D}/{name}.lab', '<u4')[:S**3].reshape(S, S, S)
pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
# frame: dump nuclei (unique positions with Znuc > 0) vs JSON nuclei (bohr)
R_d = np.unique(np.round(np.array([pos(a) for a in A if a['Znuc'] > 0]), 5), axis=0)
R_j = mol.atom_coords()
shift = R_d.mean(0) - R_j.mean(0)
from scipy.spatial import cKDTree
dist, _ = cKDTree(R_d).query(R_j + shift)
print(f'== {name}: {mol.natm} atoms, {len(R_d)} distinct kernel/proton positions in dump; frame shift {np.round(shift, 4)} bohr, '
      f'max nucleus mismatch after shift {dist.max():.4f} bohr', flush=True)
# reference surface on a grid (JSON frame)
lo, hi = R_j.min(0) - 6.0, R_j.max(0) + 6.0; g = 0.4
ax = [np.arange(lo[c], hi[c], g) for c in range(3)]
G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
rho = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, G[i:i + 20000]), dm) for i in range(0, len(G), 20000)])
rho = rho.reshape(len(ax[0]), len(ax[1]), len(ax[2])); f = rho - 0.001
pts = []
for c in range(3):
    sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3; sl0[c] = slice(0, -1); sl1[c] = slice(1, None)
    a0, a1 = f[tuple(sl0)], f[tuple(sl1)]; idx = np.argwhere(a0 * a1 < 0)
    t = a0[tuple(idx.T)] / (a0[tuple(idx.T)] - a1[tuple(idx.T)])
    p = np.stack([ax[k][idx[:, k]] for k in range(3)], 1); p[:, c] += t * g; pts.append(p)
pts = np.concatenate(pts)
# keep the OUTER surface only (exclude internal cavities): a point is outer if a ray outward from the centroid meets no
# rho > 0.001 beyond it -- approximated by keeping points whose distance from the nearest nucleus exceeds 1.5 bohr
dn, _ = cKDTree(R_j).query(pts); pts = pts[dn > 1.5]
rng = np.random.default_rng(0); surf = pts[rng.choice(len(pts), min(NPTS, len(pts)), replace=False)]
Vref = np.concatenate([-np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=surf[i:i + 50]), dm) for i in range(0, len(surf), 50)])
Vref += sum(mol.atom_charge(k) / np.linalg.norm(surf - R_j[k], axis=1) for k in range(mol.natm))
# RealQM: electrons on cells (2x2x2 blocks), kernels/protons as point charges, in the dump frame
m = (lab < len(A)) & (psi**2 > 1e-9); q = np.where(m, psi**2, 0.0) * h**3
S2 = (S // 2) * 2; qb = q[:S2, :S2, :S2].reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2)
idx = np.stack(np.meshgrid(*[np.arange(S2)] * 3, indexing='ij'), -1)[:S2, :S2, :S2] * h
cb = idx.reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2, 3)
Q = qb.sum((1, 3, 5)); C = (cb * qb[..., None]).sum((1, 3, 5)) / np.maximum(Q, 1e-30)[..., None]
keep = Q > 1e-12; Q, C = Q[keep], C[keep]
nucR = np.array([pos(a) for a in A if a['Znuc'] > 0]); nucQ = np.array([a['Znuc'] for a in A if a['Znuc'] > 0], float)
sd = surf + shift
Vrq = np.array([-(Q / np.sqrt(((C - p)**2).sum(1) + 1e-6)).sum() + (nucQ / np.linalg.norm(nucR - p, axis=1)).sum() for p in sd])
r_int = mol.intor('int1e_r'); mu_ref = -np.einsum('xij,ji->x', r_int, dm) + (mol.atom_charges()[:, None] * R_j).sum(0)
cells = np.argwhere(m) * h; qe = psi[m]**2 * h**3
mu_rq = -(qe[:, None] * (cells - shift)).sum(0) + (nucQ[:, None] * (nucR - shift)).sum(0)
print(f'   electrons RealQM {qe.sum():.3f}  reference {mol.nelectron} | dipole (JSON frame origin) RealQM {np.linalg.norm(mu_rq)*AU2D:.2f} D  '
      f'reference {np.linalg.norm(mu_ref)*AU2D:.2f} D  angle {np.degrees(np.arccos(mu_rq@mu_ref/np.linalg.norm(mu_rq)/np.linalg.norm(mu_ref))):.1f} deg')
print(f'   ESP on rho_ref=0.001 surface ({len(surf)} pts, Ha): RealQM min {Vrq.min():+.4f} max {Vrq.max():+.4f} mean {Vrq.mean():+.4f} | '
      f'reference min {Vref.min():+.4f} max {Vref.max():+.4f} mean {Vref.mean():+.4f} | RMS diff {np.sqrt(((Vrq - Vref)**2).mean()):.4f}')
dv, dr = Vrq - Vrq.mean(), Vref - Vref.mean()
print(f'   pattern (mean removed): corr {np.corrcoef(Vrq, Vref)[0, 1]:.3f}  slope {np.polyfit(dr, dv, 1)[0]:.2f}  '
      f'| sign agreement {(np.sign(Vrq) == np.sign(Vref)).mean():.2f}', flush=True)
np.savez(f'{D}/{name}_surfesp.npz', surf=surf, Vrq=Vrq, Vref=Vref, shift=shift)
