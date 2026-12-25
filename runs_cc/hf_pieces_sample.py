"""HF/6-31G* CHECK OF SINGLE MFCC PIECES (2026-12-25, barstar/barnase): each piece in the SAME AMBER embedding as the RealQM run
(as hf_pieces_chig.py), compared one by one on the piece's OWN HF rho = 0.001 surface (0.4 bohr grid, > 1.5 bohr from nuclei,
1500 points, seed 0). Dipole about the piece's centre of nuclear charge (so charged pieces compare on a fixed origin).
AMBER cannot be a row here: the capped pieces have no AMBER charges of their own. Also stores V_HF on the whole-protein surface
(ref_chig/<prot>_sad_surf.npz), so that a full set can be assembled later without redoing HF.
usage: OMP_NUM_THREADS=3 python3 hf_pieces_sample.py <prot> <piece> [piece ...]   -> ref_bb/<prot>_<piece>.npz, one line each
"""
import sys, json, os, gzip, time, numpy as np
from pyscf import gto, scf, qmmm, dft
from scipy.spatial import cKDTree
H = '/Users/cgjoh/Development/H2O'; R = H + '/runs_cc'; D = R + '/dumps'; AU2D, B = 2.541746, 1.8897259886
prot = sys.argv[1]; FD = f'{H}/molecules/frag_{prot}'; pre = f'bb_{prot}_'; os.makedirs(R + '/ref_bb', exist_ok=True)
src = open(R + '/protein_vs_amber.py').read(); exec(src[src.index('def load('):src.index('Va, ma =')])   # load, from_dump (uses global surf)
big = np.load(f'{R}/ref_chig/{prot}_sad_surf.npz')['surf']
for nm in sys.argv[2:]:
    fn = f'{R}/ref_bb/{prot}_{nm}.npz'; J = json.load(open(f'{FD}/{nm}.json')); t0 = time.time()
    mol = gto.M(atom=[(a['el'], a['xyz']) for a in J['atoms']], charge=J.get('net_charge', 0) or 0, basis='6-31g*', unit='angstrom', verbose=0, max_memory=4000)
    X = mol.atom_coords(); Z = mol.atom_charges().astype(float); c0 = Z @ X / Z.sum()
    if not os.path.exists(fn):
        E = json.load(open(f'{FD}/{nm}_envamb.json'))['charges']
        mf = qmmm.mm_charge(scf.RHF(mol), [c[:3] for c in E], [c[3] for c in E], unit='angstrom').density_fit()
        mf.conv_tol = 1e-8; mf.max_cycle = 200; mf.kernel(); dm = mf.make_rdm1(); g = 0.4
        ax = [np.arange(X[:, c].min() - 6, X[:, c].max() + 6, g) for c in range(3)]; G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
        rho = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, G[i:i + 20000]), dm) for i in range(0, len(G), 20000)])
        f = rho.reshape([len(a) for a in ax]) - 0.001; pts = []
        for c in range(3):
            s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[c] = slice(0, -1); s1[c] = slice(1, None)
            a0, a1 = f[tuple(s0)], f[tuple(s1)]; idx = np.argwhere(a0 * a1 < 0); t = a0[tuple(idx.T)] / (a0[tuple(idx.T)] - a1[tuple(idx.T)])
            p = np.stack([ax[k][idx[:, k]] for k in range(3)], 1); p[:, c] += t * g; pts.append(p)
        pts = np.concatenate(pts); pts = pts[cKDTree(X).query(pts)[0] > 1.5]
        sf = pts[np.random.default_rng(0).choice(len(pts), min(1500, len(pts)), replace=False)]
        def esp(P): return np.concatenate([-np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=P[i:i + 100]), dm) for i in range(0, len(P), 100)]) + sum(Z[k] / np.linalg.norm(P - X[k], axis=1) for k in range(mol.natm))
        np.savez(fn, surf=sf, V=esp(sf), V_big=esp(big), mu=-np.einsum('xij,ji->x', mol.intor('int1e_r'), dm) + (Z[:, None] * X).sum(0), conv=mf.converged, e=mf.e_tot)
    d = np.load(fn); surf = d['surf']; Vh = d['V']; q = mol.charge
    Vq, mq, ne, mis = from_dump(pre + nm, X); mh = d['mu'] - q * c0; mq = mq - q * c0
    ang = np.degrees(np.arccos(np.clip(mq @ mh / np.linalg.norm(mq) / np.linalg.norm(mh), -1, 1)))
    nv = sum({'H': 1, 'C': 4, 'N': 5, 'O': 6, 'S': 6}[a['el']] for a in J['atoms']) - q
    print(f'{prot} {nm:11s} {mol.natm:3d} atoms q {q:+d} conv {bool(d["conv"])} | el {ne:.2f}/{nv} mis {mis:.3f} | |mu| HF {np.linalg.norm(mh)*AU2D:6.2f} RQ {np.linalg.norm(mq)*AU2D:6.2f} D ratio '
          f'{np.linalg.norm(mq)/np.linalg.norm(mh):5.2f} angle {ang:5.1f} | ESP corr {np.corrcoef(Vq, Vh)[0,1]:.3f} slope {np.polyfit(Vh - Vh.mean(), Vq - Vq.mean(), 1)[0]:.2f} RMS {np.sqrt(((Vq-Vh)**2).mean()):.4f} meandiff {(Vq-Vh).mean():+.4f} | {time.time()-t0:.0f} s', flush=True)
