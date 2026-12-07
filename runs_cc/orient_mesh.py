"""Orient every triangle of an esp_surface_mesh.py JSON outward (normal toward LOWER reference density), 2026-12-07.
usage: python3 orient_mesh.py <mesh.json> <molecule.json> <ref_dm.npy> <basis>"""
import sys, json, numpy as np
from pyscf import gto, dft
mf, mj, dmf, basis = sys.argv[1:5]
M = json.load(open(mf)); d = json.load(open(mj))
mol = gto.M(atom=[(a['el'], a['xyz']) for a in d['atoms']], basis=basis, unit='angstrom', verbose=0); dm = np.load(dmf)
cen = mol.atom_coords().mean(0)
V = np.array(M['V']).reshape(-1, 3) + cen; F = np.array(M['F']).reshape(-1, 3)
a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; n = np.cross(b - a, c - a)
n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]; m = (a + b + c) / 3
P = np.concatenate([m + 0.15 * n, m - 0.15 * n])
rho = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, P[i:i + 20000]), dm) for i in range(0, len(P), 20000)])
out_hi = rho[:len(F)] > rho[len(F):]          # density higher on the +n side: normal points inward -> flip
F[out_hi] = F[out_hi][:, ::-1]
M['F'] = F.ravel().tolist(); json.dump(M, open(mf, 'w'))
print(f'{mf}: flipped {out_hi.sum()} of {len(F)} triangles')
