"""ESP on the rho_ref = 0.001 surface as a triangle MESH, for a 3D view (2026-12-07).
Surface nets on a g-bohr grid of the reference density (no scikit-image here): one vertex per grid cube that the
surface crosses (mean of its edge crossings), one quad (two triangles) per crossed grid edge. Both potentials are
evaluated at the vertices exactly as in dist_protein.py: reference from its AO density matrix, RealQM from the dumped
cells (2x2x2 blocks) plus kernels/protons as point charges, frames matched by the nuclei.
usage: python3 esp_surface_mesh.py <dumpdir> <dumpname | MFCC:prefix,manifest.json> <molecule.json> <ref_dm.npy> <basis> <out.json> [g=0.3]
"""
import sys, os, json, numpy as np
from pyscf import gto, dft
from scipy.spatial import cKDTree
D, name, mj, dmf, basis, out = sys.argv[1:7]; g = float(sys.argv[7]) if len(sys.argv) > 7 else 0.3
d = json.load(open(mj))
MFCC = name[5:].split(',') if name.startswith('MFCC:') else None   # name = MFCC:<dump prefix>,<manifest.json>
mol = gto.M(atom=[(a['el'], a['xyz']) for a in d['atoms']], charge=d.get('net_charge', 0), basis=basis, unit='angstrom', verbose=0)
dm = np.load(dmf); R_j = mol.atom_coords()
# reference density on the grid
lo = R_j.min(0) - 6.0; n = np.ceil((R_j.max(0) + 6.0 - lo) / g).astype(int) + 1
ax = [lo[c] + g * np.arange(n[c]) for c in range(3)]
G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
rho = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, G[i:i + 20000]), dm) for i in range(0, len(G), 20000)])
f = rho.reshape(*n) - 0.001
# --- surface nets
inside = f > 0
cube = np.zeros(n - 1, bool); acc = np.zeros(tuple(n - 1) + (3,)); cnt = np.zeros(n - 1)
corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
for c in range(3):                                  # crossings on edges along axis c, credited to the cubes sharing them
    s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[c] = slice(0, -1); s1[c] = slice(1, None)
    a0, a1 = f[tuple(s0)], f[tuple(s1)]; cr = (a0 > 0) != (a1 > 0)
    t = np.where(cr, a0 / np.where(cr, a0 - a1, 1.0), 0.0)
    for e1 in (0, 1):
        for e2 in (0, 1):
            o = [e1, e2]; sl = []; k = 0
            for ax_ in range(3):
                if ax_ == c: sl.append(slice(0, n[c] - 1))
                else: sl.append(slice(o[k], o[k] + n[ax_] - 1)); k += 1
            crs = cr[tuple(sl)]; ts = t[tuple(sl)]
            base = np.stack(np.meshgrid(*[np.arange(n[q] - 1) for q in range(3)], indexing='ij'), -1).astype(float)
            off = np.zeros(3); k = 0
            for ax_ in range(3):
                if ax_ != c: off[ax_] = o[k]; k += 1
            p = base + off; p[..., c] += ts
            acc += np.where(crs[..., None], p, 0.0); cnt += crs
vid = -np.ones(n - 1, int); has = cnt > 0; vid[has] = np.arange(has.sum())
V = (acc[has] / cnt[has][:, None]) * g + lo
F = []
for c in range(3):                                  # one quad per crossed interior edge, from the 4 cubes around it
    s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[c] = slice(0, -1); s1[c] = slice(1, None)
    cr = (f[tuple(s0)] > 0) != (f[tuple(s1)] > 0); flip = f[tuple(s0)] > 0
    o1, o2 = [q for q in range(3) if q != c]
    for e in np.argwhere(cr):
        if e[o1] == 0 or e[o2] == 0 or e[o1] >= n[o1] - 1 or e[o2] >= n[o2] - 1: continue
        def cb(d1, d2):
            x = list(e); x[o1] -= d1; x[o2] -= d2; return vid[tuple(x)]
        q = [cb(0, 0), cb(1, 0), cb(1, 1), cb(0, 1)]
        if min(q) < 0: continue
        if flip[tuple(e)] != (c == 1): q = q[::-1]   # (o1, o2) = (0, 2) is anti-cyclic for c = 1
        F += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
F = np.array(F)
print(f'{name}: grid {tuple(n)} g={g}, mesh {len(V)} vertices, {len(F)} triangles', flush=True)
# --- potentials at the vertices
Vref = np.concatenate([-np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=V[i:i + 50]), dm) for i in range(0, len(V), 50)])
Vref += sum(mol.atom_charge(k) / np.linalg.norm(V - R_j[k], axis=1) for k in range(mol.natm))
def realqm_V(D, name, Rp, pts):
    """RealQM potential at pts (parent frame, bohr) from dump NAME whose nuclei are Rp (bohr): cells in 2x2x2 blocks + kernels."""
    meta = json.load(open(f'{D}/{name}.meta')); h = meta['h']; S = meta['NN'] + 1; A = meta['atoms']
    psi = np.fromfile(f'{D}/{name}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S)
    lab = np.fromfile(f'{D}/{name}.lab', '<u4')[:S**3].reshape(S, S, S)
    pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
    R_d = np.unique(np.round(np.array([pos(a) for a in A if a['Znuc'] > 0]), 5), axis=0)
    shift = R_d.mean(0) - Rp.mean(0); mis = cKDTree(R_d).query(Rp + shift)[0].max()
    m = (lab < len(A)) & (psi**2 > 1e-9); q = np.where(m, psi**2, 0.0) * h**3
    S2 = (S // 2) * 2; qb = q[:S2, :S2, :S2].reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2)
    cb_ = (np.stack(np.meshgrid(*[np.arange(S2)] * 3, indexing='ij'), -1) * h).reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2, 3)
    Q = qb.sum((1, 3, 5)); C = (cb_ * qb[..., None]).sum((1, 3, 5)) / np.maximum(Q, 1e-30)[..., None]
    keep = Q > 1e-12; Q, C = Q[keep], C[keep]
    nucR = np.array([pos(a) for a in A if a['Znuc'] > 0]); nucQ = np.array([a['Znuc'] for a in A if a['Znuc'] > 0], float)
    return np.array([-(Q / np.sqrt(((C - p)**2).sum(1) + 1e-6)).sum() + (nucQ / np.linalg.norm(nucR - p, axis=1)).sum() for p in pts + shift]), mis
if MFCC:   # 2026-12-09: sum of MFCC pieces, sign from the manifest (tools/mfcc_frag.py), each matched to the parent by its nuclei
    Vrq = np.zeros(len(V)); fdir = os.path.dirname(MFCC[1])
    for pn, sgn in json.load(open(MFCC[1]))['pieces']:
        Rp = np.array([a['xyz'] for a in json.load(open(f'{fdir}/{pn}.json'))['atoms']]) * 1.8897259886
        Vp, mp = realqm_V(D, MFCC[0] + pn, Rp, V); Vrq += sgn * Vp; print(f'   {sgn:+d} {pn} nuclei matched to {mp:.4f} bohr', flush=True)
else:
    Vrq, mis = realqm_V(D, name, R_j, V); print(f'   nucleus mismatch {mis:.4f} bohr')
dr, dv = Vref - Vref.mean(), Vrq - Vrq.mean()
corr = float(np.corrcoef(Vrq, Vref)[0, 1]); slope = float(np.polyfit(dr, dv, 1)[0])
print(f'   ESP (Ha): RealQM {Vrq.min():+.4f}..{Vrq.max():+.4f} | ref {Vref.min():+.4f}..{Vref.max():+.4f} | corr {corr:.3f} slope {slope:.2f}')
cen = R_j.mean(0)
json.dump({'name': ('MFCC ' + MFCC[0]) if MFCC else name, 'g': g, 'corr': round(corr, 3), 'slope': round(slope, 2),
           'atoms': [[a['el']] + [round(float(x), 3) for x in (R_j[i] - cen)] for i, a in enumerate(d['atoms'])],
           'bonds': d.get('bonds', []),
           'V': np.round(V - cen, 3).ravel().tolist(), 'F': F.ravel().tolist(),
           'ref': np.round(Vref, 4).tolist(), 'rq': np.round(Vrq, 4).tolist()}, open(out, 'w'))
print('   wrote', out)
