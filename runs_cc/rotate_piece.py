"""Turn an MFCC piece (and its embedding charges) so that it fits the smallest cube (2026-12-27): a long thin piece along the
cube diagonal needs a much smaller box. The SAME rotation is used for both forms of the SH2 peptide, chosen on their atoms
about the generator's origin (mean of the heavy atoms). Writes <piece>R.json, <piece>R_envamb.json and <piece>R_rot.json (M: x -> M x).
usage: python3 runs_cc/rotate_piece.py <piece> <fragdir> [fragdir ...]"""
import sys, json, numpy as np
from scipy.spatial.transform import Rotation as Ro
p, dirs = sys.argv[1], sys.argv[2:]; H = '/Users/cgjoh/Development/H2O/molecules/'; B = 1.8897259886
J = [json.load(open(f'{H}{d}/{p}.json')) for d in dirs]; C = []
for j in J:
    x = np.array([a['xyz'] for a in j['atoms']]); C.append((x - x[[a['el'] != 'H' for a in j['atoms']]].mean(0)) * B)
f = lambda M: max(np.abs(x @ M.T).max() for x in C)
M = min(Ro.random(100000, random_state=0).as_matrix(), key=f)
for k in range(4000):   # local refinement
    N = Ro.from_rotvec(np.random.default_rng(k).normal(0, 0.03, 3)).as_matrix() @ M
    if f(N) < f(M): M = N
print(f'largest |coordinate| from the box centre: {max(np.abs(x).max() for x in C):.2f} -> {f(M):.2f} bohr; det {np.linalg.det(M):.6f}')
for d, j in zip(dirs, J):
    for a in j['atoms']: a['xyz'] = [round(float(v), 5) for v in M @ np.array(a['xyz'])]
    j['name'] = p + 'R'; json.dump(j, open(f'{H}{d}/{p}R.json', 'w'), indent=1)
    e = json.load(open(f'{H}{d}/{p}_envamb.json'))
    e['charges'] = [[round(float(v), 5) for v in M @ np.array(c[:3])] + [c[3]] for c in e['charges']]; json.dump(e, open(f'{H}{d}/{p}R_envamb.json', 'w'))
    json.dump(M.tolist(), open(f'{H}{d}/{p}R_rot.json', 'w'))
