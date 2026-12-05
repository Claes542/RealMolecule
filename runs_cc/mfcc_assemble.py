"""Assemble the surface potential of a protein from MFCC fragment dumps (2026-12-05) and compare with the reference
(HF/6-31G* density from ref_protein.py) on the same rho_ref = 0.001 surface as dist_protein.py (same grid, same thinning,
same seed), and with the whole-protein RealQM run when its <whole>_surfesp.npz exists.
  V(p) = sum_pieces sign * V_piece(p),  mu = sum sign * mu_piece   (manifest from tools/mfcc_frag.py)
Each piece's dump frame is matched to the parent frame by its nuclei (no rotation: the driver only centres).
usage: python3 mfcc_assemble.py <dumpdir> <prefix> <manifest.json> <parent.json> <ref_prefix> [whole_dump_name]
"""
import sys, json, os, numpy as np
from pyscf import gto, dft
from scipy.spatial import cKDTree
D, pre, man, mj, ref = sys.argv[1:6]; whole = sys.argv[6] if len(sys.argv) > 6 else None
AU2D, NPTS = 2.541746, 3000
P = json.load(open(mj)); fdir = os.path.dirname(man); pieces = json.load(open(man))['pieces']
mol = gto.M(atom=[(a['el'], a['xyz']) for a in P['atoms']], charge=P.get('net_charge', 0), basis='6-31g*', unit='angstrom', verbose=0)
dm = np.load(ref + '_dm.npy'); R_j = mol.atom_coords()
# reference surface: identical construction to dist_protein.py
lo, hi = R_j.min(0) - 6.0, R_j.max(0) + 6.0; g = 0.4
ax = [np.arange(lo[c], hi[c], g) for c in range(3)]
G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
rho = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, G[i:i + 20000]), dm) for i in range(0, len(G), 20000)])
f = rho.reshape(len(ax[0]), len(ax[1]), len(ax[2])) - 0.001; pts = []
for c in range(3):
    s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[c] = slice(0, -1); s1[c] = slice(1, None)
    a0, a1 = f[tuple(s0)], f[tuple(s1)]; idx = np.argwhere(a0 * a1 < 0); t = a0[tuple(idx.T)] / (a0[tuple(idx.T)] - a1[tuple(idx.T)])
    p = np.stack([ax[k][idx[:, k]] for k in range(3)], 1); p[:, c] += t * g; pts.append(p)
pts = np.concatenate(pts); dn, _ = cKDTree(R_j).query(pts); pts = pts[dn > 1.5]
surf = pts[np.random.default_rng(0).choice(len(pts), min(NPTS, len(pts)), replace=False)]
Vref = np.concatenate([-np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=surf[i:i + 50]), dm) for i in range(0, len(surf), 50)])
Vref += sum(mol.atom_charge(k) / np.linalg.norm(surf - R_j[k], axis=1) for k in range(mol.natm))
mu_ref = -np.einsum('xij,ji->x', mol.intor('int1e_r'), dm) + (mol.atom_charges()[:, None] * R_j).sum(0)
V = np.zeros(len(surf)); mu = np.zeros(3); ne = 0.0
for name, sgn in pieces:
    pj = json.load(open(f'{fdir}/{name}.json')); Rp = np.array([a['xyz'] for a in pj['atoms']]) * 1.8897259886
    meta = json.load(open(f'{D}/{pre}{name}.meta')); NN, h = meta['NN'], meta['h']; S = NN + 1; A = meta['atoms']
    psi = np.fromfile(f'{D}/{pre}{name}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S)
    lab = np.fromfile(f'{D}/{pre}{name}.lab', '<u4')[:S**3].reshape(S, S, S)
    pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
    R_d = np.unique(np.round(np.array([pos(a) for a in A if a['Znuc'] > 0]), 5), axis=0)
    shift = R_d.mean(0) - Rp.mean(0); mis = cKDTree(R_d).query(Rp + shift)[0].max()
    m = (lab < len(A)) & (psi**2 > 1e-9); q = np.where(m, psi**2, 0.0) * h**3
    S2 = (S // 2) * 2; qb = q[:S2, :S2, :S2].reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2)
    cb = (np.stack(np.meshgrid(*[np.arange(S2)] * 3, indexing='ij'), -1) * h).reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2, 3)
    Q = qb.sum((1, 3, 5)); C = (cb * qb[..., None]).sum((1, 3, 5)) / np.maximum(Q, 1e-30)[..., None]; k = Q > 1e-12; Q, C = Q[k], C[k]
    nucR = np.array([pos(a) for a in A if a['Znuc'] > 0]); nucQ = np.array([a['Znuc'] for a in A if a['Znuc'] > 0], float)
    sd = surf + shift
    Vp = np.array([-(Q / np.sqrt(((C - p)**2).sum(1) + 1e-6)).sum() + (nucQ / np.linalg.norm(nucR - p, axis=1)).sum() for p in sd])
    cells = np.argwhere(m) * h; qe = psi[m]**2 * h**3
    mup = -(qe[:, None] * (cells - shift)).sum(0) + (nucQ[:, None] * (nucR - shift)).sum(0)
    V += sgn * Vp; mu += sgn * mup; ne += sgn * qe.sum()
    print(f'   {sgn:+d} {name:12s} electrons {qe.sum():7.3f}  nuclei matched to {mis:.4f} bohr  |mu| {np.linalg.norm(mup)*AU2D:6.2f} D', flush=True)
print(f'== MFCC {P.get("name")}: {len(pieces)} pieces, valence electrons {ne:.3f} | dipole (JSON origin) MFCC {np.linalg.norm(mu)*AU2D:.2f} D  '
      f'reference {np.linalg.norm(mu_ref)*AU2D:.2f} D  angle {np.degrees(np.arccos(mu@mu_ref/np.linalg.norm(mu)/np.linalg.norm(mu_ref))):.1f} deg')
dv, dr = V - V.mean(), Vref - Vref.mean()
print(f'   ESP vs reference ({len(surf)} pts): corr {np.corrcoef(V, Vref)[0, 1]:.3f}  slope {np.polyfit(dr, dv, 1)[0]:.2f}  RMS diff {np.sqrt(((V - Vref)**2).mean()):.4f}  '
      f'sign agreement {(np.sign(V) == np.sign(Vref)).mean():.2f}')
if whole and os.path.exists(f'{D}/{whole}_surfesp.npz'):
    W = np.load(f'{D}/{whole}_surfesp.npz')
    if W['surf'].shape == surf.shape and np.allclose(W['surf'], surf):
        Vw = W['Vrq']; print(f'   ESP vs whole-protein RealQM ({whole}): corr {np.corrcoef(V, Vw)[0, 1]:.3f}  slope {np.polyfit(Vw - Vw.mean(), dv, 1)[0]:.2f}  '
                             f'RMS diff {np.sqrt(((V - Vw)**2).mean()):.4f}  (whole vs reference: corr {np.corrcoef(Vw, Vref)[0, 1]:.3f})')
    else: print('   whole-protein surface points differ: no direct comparison')
np.savez(f'{D}/{pre}mfcc_surfesp.npz', surf=surf, V=V, Vref=Vref)
