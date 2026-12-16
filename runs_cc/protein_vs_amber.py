"""RealQM pieces (MFCC, assembled) against AMBER point charges for a protein WITHOUT a quantum-chemistry reference
(2026-12-16; villin HP36, with chignolin as the control). Same measures as chig_compare.py: surface potential on 3000
points of a rho = 0.001 surface (0.4 bohr grid, > 1.5 bohr from nuclei, seed 0) and the dipole about the JSON origin.
The surface is built from the SUPERPOSITION OF ATOMIC DENSITIES (PySCF minao guess, 6-31G*), since there is no HF
density for villin; run on chignolin, where the HF surface exists, to see what the surface choice changes.
usage: python3 protein_vs_amber.py <parent.json> <amber.pqr> <frag_dir> <dumpdir> <prefix> <tag>
"""
import sys, json, os, gzip, numpy as np
from pyscf import gto, dft, scf
from scipy.spatial import cKDTree
AU2D, B, NPTS = 2.541746, 1.8897259886, 3000
PJ, PQR, FD, D, pre, tag = sys.argv[1:7]
P = json.load(open(PJ))
mol = gto.M(atom=[(a['el'], a['xyz']) for a in P['atoms']], charge=P.get('net_charge', 0), basis='6-31g*', unit='angstrom', verbose=0)
R_j = mol.atom_coords(); Zc = mol.atom_charges().astype(float)
cache = f'/Users/cgjoh/Development/H2O/runs_cc/ref_chig/{tag}_sad_surf.npz'
if os.path.exists(cache):
    surf = np.load(cache)['surf']
else:
    dm = scf.hf.init_guess_by_minao(mol)
    lo, hi = R_j.min(0) - 6.0, R_j.max(0) + 6.0; g = 0.4
    ax = [np.arange(lo[c], hi[c], g) for c in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    rho = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, G[i:i + 4000]), dm) for i in range(0, len(G), 4000)])
    f = rho.reshape(len(ax[0]), len(ax[1]), len(ax[2])) - 0.001; pts = []
    for c in range(3):
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[c] = slice(0, -1); s1[c] = slice(1, None)
        a0, a1 = f[tuple(s0)], f[tuple(s1)]; idx = np.argwhere(a0 * a1 < 0); t = a0[tuple(idx.T)] / (a0[tuple(idx.T)] - a1[tuple(idx.T)])
        p = np.stack([ax[k][idx[:, k]] for k in range(3)], 1); p[:, c] += t * g; pts.append(p)
    pts = np.concatenate(pts); dn, _ = cKDTree(R_j).query(pts); pts = pts[dn > 1.5]
    surf = pts[np.random.default_rng(0).choice(len(pts), min(NPTS, len(pts)), replace=False)]
    np.savez(cache, surf=surf)

def from_pqr(fn):
    L = [l for l in open(fn) if l.startswith('ATOM')]
    X = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in L]) * B; q = np.array([float(l.split()[-2]) for l in L])
    dd = cKDTree(R_j).query(X)[0]; print(f'amber: {len(q)} charges, total {q.sum():+.3f}, atoms off the JSON frame by >1e-3 bohr: {(dd > 1e-3).sum()}')
    return np.array([(q / np.linalg.norm(X - p, axis=1)).sum() for p in surf]), (q[:, None] * X).sum(0)

def load(path):
    if os.path.exists(path): return open(path, 'rb').read()
    return gzip.open(path + '.gz', 'rb').read()

def from_dump(name, Rp):   # as chig_compare.py, lab may be gzipped
    meta = json.load(open(f'{D}/{name}.meta')); NN, h = meta['NN'], meta['h']; S = NN + 1; A = meta['atoms']
    psi = np.frombuffer(load(f'{D}/{name}.psi'), '<f4')[:S**3].astype(float).reshape(S, S, S)
    lab = np.frombuffer(load(f'{D}/{name}.lab'), '<u4')[:S**3].reshape(S, S, S)
    pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
    R_d = np.unique(np.round(np.array([pos(a) for a in A if a['Znuc'] > 0]), 5), axis=0)
    shift = R_d.mean(0) - Rp.mean(0); mis = cKDTree(R_d).query(Rp + shift)[0].max()
    m = (lab < len(A)) & (psi**2 > 1e-9); q = np.where(m, psi**2, 0.0) * h**3
    S2 = (S // 2) * 2; qb = q[:S2, :S2, :S2].reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2)
    cb = (np.stack(np.meshgrid(*[np.arange(S2)] * 3, indexing='ij'), -1) * h).reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2, 3)
    Q = qb.sum((1, 3, 5)); C = (cb * qb[..., None]).sum((1, 3, 5)) / np.maximum(Q, 1e-30)[..., None]; k = Q > 1e-12; Q, C = Q[k], C[k]
    nucR = np.array([pos(a) for a in A if a['Znuc'] > 0]); nucQ = np.array([a['Znuc'] for a in A if a['Znuc'] > 0], float)
    V = np.array([-(Q / np.sqrt(((C - p)**2).sum(1) + 1e-6)).sum() + (nucQ / np.linalg.norm(nucR - p, axis=1)).sum() for p in surf + shift])
    cells = np.argwhere(m) * h; qe = psi[m]**2 * h**3
    return V, -(qe[:, None] * (cells - shift)).sum(0) + (nucQ[:, None] * (nucR - shift)).sum(0), qe.sum(), mis

Va, ma = from_pqr(PQR)
man = json.load(open(FD + '/manifest.json'))['pieces']
V = np.zeros(len(surf)); mu = np.zeros(3); ne = 0.0; worst = 0.0
for n, s in man:
    Rp = np.array([a['xyz'] for a in json.load(open(f'{FD}/{n}.json'))['atoms']]) * B
    Vp, mup, nep, mis = from_dump(pre + n, Rp); V += s * Vp; mu += s * mup; ne += s * nep; worst = max(worst, mis)
print(f'rq_mfcc {pre}*: {len(man)} pieces, valence electrons {ne:.3f}, nuclei matched to {worst:.4f} bohr')
ang = np.degrees(np.arccos(np.clip(mu @ ma / np.linalg.norm(mu) / np.linalg.norm(ma), -1, 1)))
print(f'== {tag}: RealQM pieces against AMBER, {len(surf)} points on the superposition-of-atoms rho=0.001 surface')
print(f'   |mu| RealQM {np.linalg.norm(mu)*AU2D:.2f} D, AMBER {np.linalg.norm(ma)*AU2D:.2f} D, ratio {np.linalg.norm(mu)/np.linalg.norm(ma):.3f}, angle {ang:.1f} deg')
print(f'   ESP corr {np.corrcoef(V, Va)[0, 1]:.3f}, slope {np.polyfit(Va - Va.mean(), V - V.mean(), 1)[0]:.3f}, RMS {np.sqrt(((V - Va)**2).mean()):.4f} Ha')
np.savez(f'/Users/cgjoh/Development/H2O/runs_cc/ref_chig/{tag}_vs_amber.npz', surf=surf, V_rq=V, V_amber=Va, mu_rq=mu, mu_amber=ma)
