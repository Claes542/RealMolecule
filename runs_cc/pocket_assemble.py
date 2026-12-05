"""Potential on the ligand surface of a protein pocket (2026-12-05): MFCC pieces (tools/mfcc_pocket.py) + environment
AMBER charges, for each available method, compared with the DFT reference (wB97X/def2-TZVP pieces, same embedding).
  V(p) = sum_pieces sign * V_piece(p) + V_env(p)
Methods: AMBER (all atoms as point charges, the force-field picture), HF/6-31G* pieces, RealQM pieces (dumps <pre><piece>,
when all are present). RealQM piece potential: electrons on cells (2x2x2 blocks) + kernels and protons as point charges,
frame matched by the piece's nuclei.
usage: python3 pocket_assemble.py molecules/pocket_stp [dumpdir prefix]
"""
import sys, json, os, numpy as np
from scipy.spatial import cKDTree
d = sys.argv[1]; D = sys.argv[2] if len(sys.argv) > 2 else None; pre = sys.argv[3] if len(sys.argv) > 3 else 'fp_'
man = json.load(open(f'{d}/manifest.json')); B = 1.8897259886; PT = np.array(man['points']) * B
pqr = json.load(open(f'{d}/assembly_env.json'))['charges']
Venv = sum(c[3] / np.linalg.norm(PT - np.array(c[:3]) * B, axis=1) for c in pqr)
M = json.load(open(man['parent'] if os.path.exists(man['parent']) else os.path.join(os.path.dirname(d), os.path.basename(man['parent']))))
# AMBER-only picture: every protein atom as its PQR charge
P = [l for l in open('molecules/pdb/1STP_tetramer.pqr') if l.startswith('ATOM')]
QA = np.array([float(l.split()[9]) for l in P]); XA = np.array([[float(v) for v in l.split()[6:9]] for l in P]) * B
Vamb = np.array([(QA / np.linalg.norm(XA - p, axis=1)).sum() for p in PT])
res = {}
for meth in ('wb97xd', 'hf631'):
    fs = [f'{d}/ref_{meth}_{nm}.npz' for nm, s in man['pieces']]
    if all(os.path.exists(f) for f in fs):
        res[meth] = sum(s * np.load(f)['V'] for (nm, s), f in zip(man['pieces'], fs)) + Venv
def rq_piece(nm):
    pj = json.load(open(f'{d}/{nm}.json')); Rp = np.array([a['xyz'] for a in pj['atoms']]) * B
    meta = json.load(open(f'{D}/{pre}{nm}.meta')); NN, h = meta['NN'], meta['h']; S = NN + 1; A = meta['atoms']
    psi = np.fromfile(f'{D}/{pre}{nm}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S); lab = np.fromfile(f'{D}/{pre}{nm}.lab', '<u4')[:S**3].reshape(S, S, S)
    pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
    R_d = np.unique(np.round(np.array([pos(a) for a in A if a['Znuc'] > 0]), 5), axis=0); shift = R_d.mean(0) - Rp.mean(0)
    mis = cKDTree(R_d).query(Rp + shift)[0].max(); assert mis < 0.05, (nm, 'nuclei mismatch', mis)
    m = (lab < len(A)) & (psi**2 > 1e-9); q = np.where(m, psi**2, 0.0) * h**3; S2 = (S // 2) * 2
    qb = q[:S2, :S2, :S2].reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2)
    cb = (np.stack(np.meshgrid(*[np.arange(S2)] * 3, indexing='ij'), -1) * h).reshape(S2 // 2, 2, S2 // 2, 2, S2 // 2, 2, 3)
    Q = qb.sum((1, 3, 5)); C = (cb * qb[..., None]).sum((1, 3, 5)) / np.maximum(Q, 1e-30)[..., None]; k = Q > 1e-12; Q, C = Q[k], C[k]
    nucR = np.array([pos(a) for a in A if a['Znuc'] > 0]); nucQ = np.array([a['Znuc'] for a in A if a['Znuc'] > 0], float)
    return np.array([-(Q / np.sqrt(((C - p)**2).sum(1) + 1e-6)).sum() + (nucQ / np.linalg.norm(nucR - p, axis=1)).sum() for p in PT + shift])
if D and all(os.path.exists(f'{D}/{pre}{nm}.meta') for nm, s in man['pieces']):
    res['realqm'] = sum(s * rq_piece(nm) for nm, s in man['pieces']) + Venv
res['amber'] = Vamb
ref = res.get('wb97xd'); print(f'== pocket {d}: {len(PT)} ligand-surface points, {len(man["pieces"])} pieces; environment part alone: mean {Venv.mean():+.4f} Ha')
for k, V in res.items():
    line = f'   {k:7s} mean {V.mean():+.4f}  min {V.min():+.4f}  max {V.max():+.4f} Ha'
    if ref is not None and k != 'wb97xd':
        dv, dr = V - V.mean(), ref - ref.mean()
        line += f' | vs wB97X: corr {np.corrcoef(V, ref)[0, 1]:.3f}  slope {np.polyfit(dr, dv, 1)[0]:.2f}  RMS diff {np.sqrt(((V - ref)**2).mean()):.4f}'
    print(line)
np.savez(f'{d}/assembled.npz', points=PT, **res)
