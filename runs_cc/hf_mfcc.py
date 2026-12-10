"""
MFCC ASSEMBLY ERROR, MEASURED IN HF (2026-12-10). The RealQM chignolin is assembled from 19 pieces (molecules/frag_chig,
manifest +1 fragments, -1 caps) and compared with WHOLE-molecule HF/6-31G*; how much of the difference is the piecing?
Here HF/6-31G* itself is computed piece by piece and assembled the same way (V = sum sign V_piece, mu = sum sign mu_piece,
E = sum sign E_piece), then compared with whole HF on the identical rho_ref = 0.001 surface (construction of
runs_cc/mfcc_assemble.py / dist_protein.py: 0.4 bohr grid, >1.5 bohr from nuclei, 3000 points, seed 0).
Two variants, as the RealQM runs: bare pieces (like fc2_) and pieces in the AMBER point charges of the rest of the
protein (<piece>_envamb.json, like fa_; pyscf qmmm). The ESP/dipole of an embedded piece are its own (charges excluded).
usage: OMP_NUM_THREADS=4 python3 hf_mfcc.py   -> runs_cc/hf_mfcc.out
"""
import os, json, time, numpy as np
from pyscf import gto, scf, dft, qmmm
from scipy.spatial import cKDTree
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); A2B = 1.8897259886; AU2D = 2.541746
FD = os.path.join(ROOT, 'molecules', 'frag_chig'); REF = os.path.join(ROOT, 'runs_cc', 'ref_chig', 'chig_hf631gs')
P = json.load(open(os.path.join(ROOT, 'molecules', 'chignolin.json'))); pieces = json.load(open(f'{FD}/manifest.json'))['pieces']
mol = gto.M(atom=[(a['el'], a['xyz']) for a in P['atoms']], charge=P.get('net_charge', 0), basis='6-31g*', unit='angstrom', verbose=0)
dm = np.load(REF + '_dm.npy'); R_j = mol.atom_coords()
E_whole = float([l for l in open(REF + '.pyscf.log') if 'converged SCF energy' in l][-1].split('=')[1])
# reference surface (identical construction)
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
surf = pts[np.random.default_rng(0).choice(len(pts), min(3000, len(pts)), replace=False)]
def esp(m, d, pts):
    V = np.concatenate([-np.einsum('pij,ji->p', m.intor('int1e_grids', grids=pts[i:i + 50]), d) for i in range(0, len(pts), 50)])
    return V + sum(m.atom_charge(k) / np.linalg.norm(pts - m.atom_coord(k), axis=1) for k in range(m.natm))
def dip(m, d): return -np.einsum('xij,ji->x', m.intor('int1e_r'), d) + (m.atom_charges()[:, None] * m.atom_coords()).sum(0)
Vref = esp(mol, dm, surf); mu_ref = dip(mol, dm)
lines = [f'whole chignolin HF/6-31G*: E {E_whole:.6f}  |mu| {np.linalg.norm(mu_ref) * AU2D:.2f} D  ({len(surf)} surface points)']
print(lines[0], flush=True)
for variant in ('bare', 'embedded'):
    V = np.zeros(len(surf)); mu = np.zeros(3); E = 0.0; t0 = time.time()
    for name, sgn in pieces:
        pj = json.load(open(f'{FD}/{name}.json'))
        m = gto.M(atom=[(a['el'], a['xyz']) for a in pj['atoms']], charge=pj.get('net_charge', 0), basis='6-31g*', unit='angstrom', verbose=0)
        mf = scf.RHF(m)
        if variant == 'embedded':
            ch = np.array(json.load(open(f'{FD}/{name}_envamb.json'))['charges'], float)
            mf = qmmm.mm_charge(mf, ch[:, :3] * A2B, ch[:, 3], unit='Bohr')
        mf.conv_tol = 1e-8; mf.max_cycle = 100; mf.kernel()
        d = mf.make_rdm1(); Vp = esp(m, d, surf); mup = dip(m, d)
        V += sgn * Vp; mu += sgn * mup; E += sgn * mf.e_tot
        print(f'   {variant:8s} {sgn:+d} {name:11s} {m.natm:3d} atoms charge {m.charge:+d} conv {mf.converged}  E {mf.e_tot:.6f}  |mu| {np.linalg.norm(mup) * AU2D:6.2f} D', flush=True)
    dv, dr = V - V.mean(), Vref - Vref.mean()
    ang = np.degrees(np.arccos(mu @ mu_ref / np.linalg.norm(mu) / np.linalg.norm(mu_ref)))
    l = (f'== HF-MFCC {variant}: dipole {np.linalg.norm(mu) * AU2D:.2f} D vs whole {np.linalg.norm(mu_ref) * AU2D:.2f} D '
         f'({(np.linalg.norm(mu) / np.linalg.norm(mu_ref) - 1) * 100:+.1f}%), angle {ang:.1f} deg | ESP corr {np.corrcoef(V, Vref)[0, 1]:.4f} '
         f'slope {np.polyfit(dr, dv, 1)[0]:.3f} RMS {np.sqrt(((V - Vref) ** 2).mean()):.4f}'
         + (f' | E_MFCC - E_whole {(E - E_whole) * 627.5095:+.1f} kcal/mol' if variant == 'bare' else '') + f'  ({time.time() - t0:.0f} s)')
    print(l, flush=True); lines.append(l)
open(os.path.join(ROOT, 'runs_cc', 'hf_mfcc.out'), 'w').write('\n'.join(lines) + '\n')
