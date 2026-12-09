"""
Point-charge EMBEDDING for MFCC pieces with charges FROM REALQM ITSELF (2026-12-09), nothing imported.
1. For every piece of the manifest: atomic charges fitted (least squares, total = the piece's net charge, weak
   restraint to 0; a fragment's own residue summing to its formal
   charge) to the piece's own RealQM potential (dump PREFIX+piece) on shells at 1.4/1.6/1.8/2.0 x vdW radius.
2. Every parent atom takes the charge fitted in the FRAGMENT of its own residue (frag_rNN).
3. For every piece: <piece>_envrq.json = charges of all parent atoms NOT in the piece, leaving out the atoms its cap
   hydrogens replace (a parent atom within 0.8 A of a piece atom that is not that atom) and their hydrogens.
   Format as tools/mfcc_pocket.py (h2_beta ?extq=), same frame as the piece files.
RealQM's own charges carry its polarity overshoot (x1.2-1.9 on the surface potential), so the embedding field is
correspondingly too strong; say so with any result.
usage: python3 tools/mfcc_embed_realqm.py <dumpdir> <prefix> <manifest.json> <parent.json>
"""
import sys, os, json, numpy as np
from scipy.spatial import cKDTree
D, pre, man, mj = sys.argv[1:5]
fdir = os.path.dirname(man); pieces = json.load(open(man))['pieces']; P = json.load(open(mj))
ANG = 1.8897259886
XP = np.array([a['xyz'] for a in P['atoms']], float); nP = len(XP)
VDW = {'H': 1.2, 'C': 1.7, 'N': 1.55, 'O': 1.52, 'S': 1.8}

def realqm_V(name, Rp, pts):
    """RealQM potential at pts (piece frame, bohr): cells in 2x2x2 blocks + kernels (as runs_cc/esp_surface_mesh.py)"""
    meta = json.load(open(f'{D}/{name}.meta')); h = meta['h']; S = meta['NN'] + 1; A = meta['atoms']
    psi = np.fromfile(f'{D}/{name}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S)
    lab = np.fromfile(f'{D}/{name}.lab', '<u4')[:S**3].reshape(S, S, S)
    pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
    R_d = np.unique(np.round(np.array([pos(a) for a in A if a['Znuc'] > 0]), 5), axis=0)
    shift = R_d.mean(0) - Rp.mean(0); mis = cKDTree(R_d).query(Rp + shift)[0].max()
    m = (lab < len(A)) & (psi**2 > 1e-9); q = np.where(m, psi**2, 0.0) * h**3
    S2 = (S // 2) * 2; qb = q[:S2, :S2, :S2].reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2)
    cb = (np.stack(np.meshgrid(*[np.arange(S2)] * 3, indexing='ij'), -1) * h).reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2, 3)
    Q = qb.sum((1, 3, 5)); C = (cb * qb[..., None]).sum((1, 3, 5)) / np.maximum(Q, 1e-30)[..., None]
    k = Q > 1e-12; Q, C = Q[k], C[k]
    nucR = np.array([pos(a) for a in A if a['Znuc'] > 0]); nucQ = np.array([a['Znuc'] for a in A if a['Znuc'] > 0], float)
    V = np.array([-(Q / np.sqrt(((C - p)**2).sum(1) + 1e-6)).sum() + (nucQ / np.linalg.norm(nucR - p, axis=1)).sum() for p in pts + shift])
    return V, mis

def sphere(n):
    i = np.arange(n) + 0.5; t = np.arccos(1 - 2 * i / n); f = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)], 1)

fit = {}
for name, sgn in pieces:
    pj = json.load(open(f'{fdir}/{name}.json')); el = [a['el'] for a in pj['atoms']]
    X = np.array([a['xyz'] for a in pj['atoms']]) * ANG; r = np.array([VDW[e] for e in el]) * ANG
    pts = []
    for s in (1.4, 1.6, 1.8, 2.0):
        for a in range(len(X)):
            p = X[a] + s * r[a] * sphere(40)
            d = np.linalg.norm(p[:, None] - X[None], axis=2) / (s * r[None] * 0.999)
            pts.append(p[(d >= 1).all(1)])
    pts = np.concatenate(pts)
    V, mis = realqm_V(pre + name, X, pts)
    Amat = 1.0 / np.linalg.norm(pts[:, None] - X[None], axis=2); n = len(X); lam = 1e-3
    # constraints: total = the piece's net charge; for a fragment also the atoms of ITS residue (matched to the parent)
    # sum to that residue's formal charge, so parent charges are whole numbers per residue (as force-field charges are)
    C = [np.ones(n)]; t = [pj['net_charge']]
    if name.startswith('frag_r'):
        rr = int(name[6:]); Xa = np.array([a['xyz'] for a in pj['atoms']])
        dP = np.linalg.norm(Xa[:, None] - XP[None], axis=2); j = dP.argmin(1)
        inres = (dP.min(1) < 1e-3) & np.array([P['atoms'][k]['resi'] == rr for k in j])
        C.append(inres.astype(float)); t.append(sum(P['charges'][k] for k in range(nP) if P['atoms'][k]['resi'] == rr))
    nc = len(C); M = np.zeros((n + nc, n + nc)); M[:n, :n] = Amat.T @ Amat + lam * np.eye(n)
    for c, v in enumerate(C): M[:n, n + c] = M[n + c, :n] = v
    rhs = np.concatenate([Amat.T @ V, t]); q = np.linalg.solve(M, rhs)[:n]
    rms = np.sqrt(((Amat @ q - V) ** 2).mean()) / np.sqrt((V ** 2).mean())
    fit[name] = (np.array([a['xyz'] for a in pj['atoms']]), q)
    print(f'{name:12s} {n:3d} atoms  {len(pts):5d} pts  net {pj["net_charge"]:+d}  fit rel RMS {rms:.3f}  nuclei matched {mis:.4f} bohr', flush=True)

# parent charges from the fragment of each atom's own residue
qP = np.full(nP, np.nan)
for i, a in enumerate(P['atoms']):
    fx, q = fit['frag_r%02d' % a['resi']]; d = np.linalg.norm(fx - XP[i], axis=1); j = int(d.argmin())
    if d[j] < 1e-3: qP[i] = q[j]
assert not np.isnan(qP).any(), 'parent atoms without a fragment charge: %s' % np.where(np.isnan(qP))[0]
print(f'parent: {nP} atoms, RealQM-fitted charges total {qP.sum():+.3f} (formal {P.get("net_charge")})')
bonded = {i: [] for i in range(nP)}
for b in P['bonds']: bonded[b[0]].append(b[1]); bonded[b[1]].append(b[0])
for name, sgn in pieces:
    pj = json.load(open(f'{fdir}/{name}.json')); X = np.array([a['xyz'] for a in pj['atoms']])
    d = np.linalg.norm(XP[:, None] - X[None], axis=2)
    own = d.min(1) < 1e-3; repl = (d.min(1) < 0.8) & ~own
    for i in np.where(repl)[0]:
        for j in bonded[i]:
            if P['atoms'][j]['el'] == 'H' and not own[j]: repl[j] = True
    env = np.where(~own & ~repl)[0]
    # NO monopole shift (standard EE-MFCC; a uniform shift spreads a cap-replaced charged group over the protein, rejected 2026-12-09)
    qe = qP[env]; corr = 0.0
    json.dump({'units': 'angstrom', 'source': 'RealQM-fitted charges (tools/mfcc_embed_realqm.py, dumps %s*)' % pre,
               'charges': [[*map(lambda v: round(float(v), 4), XP[i]), round(float(c), 5)] for i, c in zip(env, qe)]},
              open(f'{fdir}/{name}_envrq.json', 'w'))
    print(f'  {name:12s} env {len(env):3d} charges, total {qe.sum():+.3f}  (own {own.sum()}, replaced {repl.sum()})')
