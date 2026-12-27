"""RealQM charges for the SH2 peptide (2026-12-27): potential of the 11 assembled MFCC pieces on the SAME Merz-Kollman points as
runs_cc/pep_esp_charges.py, and the SAME fit, so RealQM and HF charges differ only by the potential they reproduce.
Reference: whole-molecule HF/6-31G* (density matrix kept in ref_sh2/) and HF on the same pieces and embedding (piecing error).
Writes molecules/pdb/dl_1sps/pep_<k>_rq.json (format of pep_<k>_hf.json), ref_sh2/<k>_V.npz.
usage: OMP_NUM_THREADS=3 python3 -W ignore runs_cc/pep_rq_charges.py ptr|tyr [--check PIECE]"""
import sys, json, os, numpy as np
from pyscf import gto, scf, qmmm
from scipy.spatial import cKDTree
k = sys.argv[1]; H = '/Users/cgjoh/Development/H2O'; R = H + '/runs_cc'; D = R + '/dumps'; B, AU2D = 1.8897259886, 2.541746
fr, pre = {'ptr': ('frag_pyeei', 'sp_'), 'tyr': ('frag_yeei', 'sy_')}[k]; FD = f'{H}/molecules/{fr}'; os.makedirs(R + '/ref_sh2', exist_ok=True)
ref = json.load(open(f'{H}/molecules/pdb/dl_1sps/pep_{k}_hf.json')); el, X, Q = ref['el'], np.array(ref['xyz']), ref['Q']; n = len(el)
# points: copied from pep_esp_charges.py
src = open(R + '/pep_esp_charges.py').read(); VDW = {'H': 1.2, 'C': 1.5, 'N': 1.5, 'O': 1.4, 'P': 1.8, 'S': 1.75}
rad = np.array([VDW[e] for e in el]); pts = []; gold = np.pi * (3 - np.sqrt(5))
for s in (1.4, 1.6, 1.8, 2.0):
    for i in range(n):
        r = s * rad[i]; m = max(8, int(6 * 4 * np.pi * r * r)); j = np.arange(m) + 0.5
        z = 1 - 2 * j / m; t = gold * j; u = np.stack([np.sqrt(1 - z * z) * np.cos(t), np.sqrt(1 - z * z) * np.sin(t), z], 1)
        p = X[i] + r * u; d = np.linalg.norm(p[:, None, :] - X[None, :, :], axis=2); pts.append(p[(d >= s * rad[None, :] - 1e-6).all(1)])
P = np.concatenate(pts) * B
def hf(atoms, q, fn, env=None):   # V on P and dipole about the origin
    if os.path.exists(fn): d = np.load(fn); return d['V'], d['mu']
    mol = gto.M(atom=atoms, charge=q, basis='6-31g*', unit='angstrom', verbose=0, max_memory=4000); mf = scf.RHF(mol)
    if env is not None: mf = qmmm.mm_charge(mf, [c[:3] for c in env], [c[3] for c in env], unit='angstrom')
    mf = mf.density_fit(); mf.conv_tol = 1e-8; mf.max_cycle = 200; mf.kernel(); assert mf.converged, fn; dm = mf.make_rdm1()
    Z, C = mol.atom_charges(), mol.atom_coords()
    V = np.concatenate([-np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=P[i:i + 200]), dm) for i in range(0, len(P), 200)]) + sum(Z[a] / np.linalg.norm(P - C[a], axis=1) for a in range(mol.natm))
    mu = -np.einsum('xij,ji->x', mol.intor('int1e_r'), dm) + Z @ C; np.savez(fn, V=V, mu=mu, e=mf.e_tot); return V, mu
def rq(nm, piece, M):   # RealQM dump: V on P, dipole; M turns the peptide frame into the piece's frame. Sum as chig_compare.py
    meta = json.load(open(f'{D}/{nm}.meta')); h = meta['h']; S = meta['NN'] + 1; A = meta['atoms']
    psi = np.fromfile(f'{D}/{nm}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S); lab = np.fromfile(f'{D}/{nm}.lab', '<u4')[:S**3].reshape(S, S, S)
    pos = np.array([[a['i'], a['j'], a['k']] for a in A if a['Znuc'] > 0], float) * h; nq = np.array([a['Znuc'] for a in A if a['Znuc'] > 0], float)
    Rd = np.unique(np.round(pos, 5), axis=0); Rp = np.array([a['xyz'] for a in piece['atoms']]) * B; sh = Rd.mean(0) - Rp.mean(0)
    mis = cKDTree(Rd).query(Rp + sh)[0].max(); q = np.where((lab < len(A)) & (psi**2 > 1e-9), psi**2, 0.0) * h**3
    S2 = (S // 2) * 2; T = (S2 // 2, 2) * 3; qb = q[:S2, :S2, :S2].reshape(T); cb = (np.stack(np.meshgrid(*[np.arange(S2)] * 3, indexing='ij'), -1) * h).reshape(T + (3,))
    W = qb.sum((1, 3, 5)); C = (cb * qb[..., None]).sum((1, 3, 5)) / np.maximum(W, 1e-30)[..., None]; g = W > 1e-12; W, C = W[g], C[g]
    Y = P @ M.T + sh
    V = np.array([(nq / np.linalg.norm(pos - p, axis=1)).sum() - (W / np.sqrt(((C - p)**2).sum(1) + 1e-6)).sum() for p in Y])
    mu = ((nq[:, None] * (pos - sh)).sum(0) - (W[:, None] * (C - sh)).sum(0)) @ M; return V, mu, W.sum(), mis
def line(t, V, m, Vr, mr, q, c):
    a, b = m - q * c, mr - q * c; print(f'{t:26s} |mu| {np.linalg.norm(a)*AU2D:7.2f} D ratio {np.linalg.norm(a)/np.linalg.norm(b):.3f} angle {np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))):5.1f} | '
        f'V corr {np.corrcoef(V, Vr)[0,1]:.3f} slope {np.polyfit(Vr-Vr.mean(), V-V.mean(), 1)[0]:.2f} RMS {np.sqrt(((V-Vr)**2).mean()):.4f} meandiff {(V-Vr).mean():+.4f} Ha', flush=True)
Zn = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'P': 15}; cen = lambda els, x: np.array([Zn[e] for e in els]) @ x / sum(Zn[e] for e in els) * B
only = sys.argv[sys.argv.index('--check') + 1] if '--check' in sys.argv else None
Vq = Vh = 0; mq = mh = 0; ne = 0
for p, s in json.load(open(FD + '/manifest.json'))['pieces']:
    if only and p != only: continue
    rot = os.path.exists(f'{D}/{pre}{p}R.meta'); M = np.array(json.load(open(f'{FD}/{p}R_rot.json'))) if rot else np.eye(3)
    J0 = json.load(open(f'{FD}/{p}.json')); J = json.load(open(f'{FD}/{p}R.json')) if rot else J0
    v, m, e, mis = rq(pre + p + ('R' if rot else ''), J, M); assert mis < 1e-3, (p, mis)
    vh, mhp = hf([(a['el'], a['xyz']) for a in J0['atoms']], J0['net_charge'], f'{R}/ref_sh2/{k}_{p}.npz', json.load(open(f'{FD}/{p}_envamb.json'))['charges'])
    line(f'{k} {p}{" turned" if rot else ""} el {e:.2f}', v, m, vh, mhp, J0['net_charge'], cen([a['el'] for a in J0['atoms']], np.array([a['xyz'] for a in J0['atoms']])))
    Vq, Vh, mq, mh, ne = Vq + s * v, Vh + s * vh, mq + s * m, mh + s * mhp, ne + s * e
if only: sys.exit()
V0, m0 = hf([(e, x) for e, x in zip(el, X)], Q, f'{R}/ref_sh2/{k}_whole.npz'); c = cen(el, X); print(f'== whole {k}: {ne:.3f} valence electrons, {len(P)} points; against whole-molecule HF')
line('HF by the same pieces', Vh, mh, V0, m0, Q, c); line('RealQM pieces', Vq, mq, V0, m0, Q, c)
D1 = 1 / np.linalg.norm(P[:, None, :] - X[None] * B, axis=2); K = np.zeros((n + 1, n + 1)); K[:n, :n] = D1.T @ D1 + 1e-3 * np.eye(n); K[:n, n] = K[n, :n] = 1
for t, V in (('hf', V0), ('rq', Vq)):
    q = np.linalg.solve(K, np.concatenate([D1.T @ V, [Q]]))[:n]; print(f'fit {t}: relative RMS {np.sqrt(((D1 @ q - V)**2).mean() / (V**2).mean()):.4f}, sum {q.sum():+.4f}, largest |q| {abs(q).max():.2f}, mean residual {(D1 @ q - V).mean():+.4f}')
    if t == 'hf': print(f'   largest difference from pep_{k}_hf.json {abs(q - np.array(ref["q"])).max():.1e}')
    else: json.dump({**ref, 'q': q.round(5).tolist(), 'E_hf': None, 'source': 'RealQM MFCC pieces (runs_cc/pep_rq_charges.py)'}, open(f'{H}/molecules/pdb/dl_1sps/pep_{k}_rq.json', 'w'))
    if k == 'ptr': print('   phosphate ' + ' '.join(f'{a} {x:+.2f}' for a, x, r in zip(ref['name'], q, ref['resi']) if r == 2 and a in ('OH', 'P', 'O1P', 'O2P', 'O3P')))
np.savez(f'{R}/ref_sh2/{k}_V.npz', P=P, V_hf=V0, V_hfp=Vh, V_rq=Vq, mu_hf=m0, mu_hfp=mh, mu_rq=mq)
