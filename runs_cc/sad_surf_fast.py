"""rho = 0.001 surface from the superposition of atomic densities, for proteins too large for the dense density matrix of
protein_vs_amber.py (2026-12-25; barstar 1432 atoms). Same density (PySCF minao guess, 6-31G*, block-diagonal by atom, spherical),
summed from one radial table per element; same 0.4 bohr grid, > 1.5 bohr from nuclei, 3000 points, seed 0.
Writes runs_cc/ref_chig/<tag>_sad_surf.npz, which protein_vs_amber.py then uses. --check compares with an existing file instead.
usage: python3 sad_surf_fast.py <parent.json> <tag> [--check]
"""
import sys, json, os, numpy as np
from pyscf import gto, dft, scf
from scipy.spatial import cKDTree
PJ, tag = sys.argv[1:3]; check = '--check' in sys.argv; B, g, RC = 1.8897259886, 0.4, 14.0
A = json.load(open(PJ))['atoms']; el = np.array([a['el'] for a in A])
X = gto.M(atom=[(a['el'], a['xyz']) for a in A], charge=0, spin=None, basis='sto-3g', unit='angstrom', verbose=0).atom_coords()
rt = np.linspace(0, RC, 14001); tab = {}
for e in sorted(set(el)):
    m = gto.M(atom=[(e, (0, 0, 0))], basis='6-31g*', spin=None, verbose=0); dm = scf.hf.init_guess_by_minao(m)
    if np.ndim(dm) == 3: dm = dm[0] + dm[1]
    d = [np.array(v, float) / np.linalg.norm(v) for v in ((1, 0, 0), (1, 1, 1), (1, 2, -1))]
    r = [dft.numint.eval_rho(m, dft.numint.eval_ao(m, rt[:, None] * v), dm) for v in d]
    print(f'{e}: electrons {np.trapezoid(4*np.pi*rt**2*r[0], rt):.3f}, anisotropy {max(abs(r[0]-r[1]).max(), abs(r[0]-r[2]).max()):.1e}'); tab[e] = r[0]
lo, hi = X.min(0) - 6.0, X.max(0) + 6.0; ax = [np.arange(lo[c], hi[c], g) for c in range(3)]
rho = np.zeros([len(a) for a in ax])
for e, x in zip(el, X):
    s = [slice(np.searchsorted(ax[c], x[c] - RC), np.searchsorted(ax[c], x[c] + RC)) for c in range(3)]
    d2 = [(ax[c][s[c]] - x[c])**2 for c in range(3)]
    r = np.sqrt(d2[0][:, None, None] + d2[1][None, :, None] + d2[2][None, None, :])
    rho[tuple(s)] += np.interp(r.ravel(), rt, tab[e], right=0.0).reshape(r.shape)
f = rho - 0.001; pts = []
for c in range(3):
    s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[c] = slice(0, -1); s1[c] = slice(1, None)
    a0, a1 = f[tuple(s0)], f[tuple(s1)]; idx = np.argwhere(a0 * a1 < 0); t = a0[tuple(idx.T)] / (a0[tuple(idx.T)] - a1[tuple(idx.T)])
    p = np.stack([ax[k][idx[:, k]] for k in range(3)], 1); p[:, c] += t * g; pts.append(p)
pts = np.concatenate(pts); dn, _ = cKDTree(X).query(pts); pts = pts[dn > 1.5]
surf = pts[np.random.default_rng(0).choice(len(pts), min(3000, len(pts)), replace=False)]
fn = os.path.dirname(os.path.abspath(__file__)) + f'/ref_chig/{tag}_sad_surf.npz'
print(f'{len(A)} atoms, grid {rho.shape}, {len(pts)} surface crossings, {len(surf)} kept')
if check:
    o = np.load(fn)['surf']; print('same count', o.shape == surf.shape, '| max point difference (bohr)', abs(o - surf).max() if o.shape == surf.shape else None,
        '| max distance of a new point to the full old set', cKDTree(o).query(surf)[0].max())
elif os.path.exists(fn): print('exists, not overwritten:', fn)
else: np.savez(fn, surf=surf); print('wrote', fn)
