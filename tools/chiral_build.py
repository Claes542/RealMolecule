"""
CHIRALITY TEST GEOMETRIES (2026-12-09, queue79) -> molecules/chiral/*.json (bohr, mode=gen files with bonds).
1. CH4 along the D2d flattening path, C-H fixed at ch4_exp's 2.054 bohr: H1,H2 at polar angle theta from +z (phi 0, 180),
   H3,H4 at theta from -z (phi 90, 270). theta 54.7356 = regular tetrahedron (Td), 90 = square planar (D4h, ACHIRAL).
   The top is taken at 89.5, not 90: at exactly 90 (and exactly planar NH3) pairrule_gen.js meets a zero vector (trans pair
   axis, lone pair = -sum of bonds) and throws; 0.5 deg off the symmetric top changes the energy only at second order,
   and the reference is computed at the same geometry.
   Points 54.74 / 62 / 70 / 80 / 89.5, and ch4_rel at 66.74 (12 deg past Td) as the start of the release test.
2. NH3 pyramid (nh3_exp: N-H 1.9124 bohr, HNH 106.7) and near-planar (H 89.5 deg from the axis) at the same N-H: the umbrella inversion that
   racemises amines. Fixed N-H (not relaxed), so the reference is computed at the same geometries.
3. 1-aminoethanol CH3-CH(NH2)-OH, the smallest C/N/O/H stereocentre with four different substituents, built from
   standard bond lengths and tetrahedral directions (NOT an optimised structure: it only has to be a chiral molecule),
   and its mirror image (x -> -x). Equal energies by symmetry: the difference measures grid bias only.
usage: python3 tools/chiral_build.py
"""
import os, json, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'molecules', 'chiral'); os.makedirs(OUT, exist_ok=True)
A2B = 1.8897259886

def save(name, atoms, bonds, src):
    json.dump({'name': name, 'source': 'generated 2026-12-09 (tools/chiral_build.py): ' + src, 'units': 'bohr', 'center': True,
               'net_charge': 0, 'atoms': [{'el': e, 'xyz': [round(float(v), 6) for v in p]} for e, p in atoms],
               'bonds': bonds, 'charges': [0] * len(atoms)}, open(f'{OUT}/{name}.json', 'w'), indent=1)
    X = np.array([p for _, p in atoms]); d = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(len(X)) * 99
    bset = {tuple(sorted(b[:2])) for b in bonds}
    nb = min(d[i, j] for i in range(len(X)) for j in range(i) if (j, i) not in bset)
    print(f'{name:14s} {len(atoms)} atoms, shortest non-bonded distance {nb:.3f} bohr')

# 1. CH4 path
RCH = 2.054
for th in (54.7356, 62.0, 70.0, 80.0, 89.5, 66.7356):
    t = np.radians(th); s, c = np.sin(t), np.cos(t)
    H = [(s, 0, c), (-s, 0, c), (0, s, -c), (0, -s, -c)]
    name = 'ch4_rel' if abs(th - 66.7356) < 1e-6 else f'ch4_th{th:.2f}'
    save(name, [('C', np.zeros(3))] + [('H', RCH * np.array(h)) for h in H], [[0, k, 1] for k in range(1, 5)],
         f'CH4 D2d flattening path, C-H {RCH} bohr (ch4_exp), polar angle {th} deg (54.7356 Td, 90 D4h)')

# 2. NH3 pyramid / planar
RNH, HNH = 1.9124, np.radians(106.7)
ct = (np.cos(HNH) - 0.0) / 1.0
# pyramid: H at polar angle a from -z with H-N-H = 106.7: cos(HNH) = cos^2 a + sin^2 a cos(120)
a = np.arccos(np.sqrt((np.cos(HNH) + 0.5) / 1.5))
for name, al in (('nh3_pyr', a), ('nh3_pla', np.radians(89.5))):
    H = [RNH * np.array([np.sin(al) * np.cos(p), np.sin(al) * np.sin(p), -np.cos(al)]) for p in np.radians([0, 120, 240])]
    save(name, [('N', np.zeros(3))] + [('H', h) for h in H], [[0, k, 1] for k in range(1, 4)],
         f'NH3 N-H {RNH} bohr, ' + ('pyramid HNH 106.7 (nh3_exp)' if name == 'nh3_pyr' else 'near-planar, H 89.5 deg from the C3 axis, same N-H'))

# 3. 1-aminoethanol, both mirror images
tet = [np.array(v) / np.sqrt(3) for v in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
def around(axis, n, phi0, L):
    """n directions at the tetrahedral angle to -axis (i.e. 70.53 deg from axis), rotated by phi0, length L"""
    e1 = np.cross(axis, [0, 0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    th = np.radians(180 - 109.4712)
    return [L * (np.cos(th) * axis + np.sin(th) * (np.cos(p) * e1 + np.sin(p) * e2)) for p in phi0 + np.radians([0, 120, 240])[:n]]
C1 = np.zeros(3)
at = [('C', C1), ('H', 1.09 * A2B * tet[0])]
C2 = 1.53 * A2B * tet[1]; N = 1.47 * A2B * tet[2]; O = 1.42 * A2B * tet[3]
at += [('C', C2), ('N', N), ('O', O)]
at += [('H', C2 + v) for v in around(tet[1], 3, np.radians(60), 1.09 * A2B)]
at += [('H', N + v) for v in around(tet[2], 2, np.radians(60), 1.01 * A2B)]
at += [('H', O + v) for v in around(tet[3], 1, np.radians(60), 0.96 * A2B)]
bonds = [[0, 1, 1], [0, 2, 1], [0, 3, 1], [0, 4, 1], [2, 5, 1], [2, 6, 1], [2, 7, 1], [3, 8, 1], [3, 9, 1], [4, 10, 1]]
src = '1-aminoethanol CH3-CH(NH2)-OH from standard bond lengths (C-H 1.09, C-C 1.53, C-N 1.47, C-O 1.42, N-H 1.01, O-H 0.96 A), tetrahedral directions; not optimised'
save('aeth_a', at, bonds, src + '; enantiomer a')
save('aeth_b', [(e, p * np.array([-1, 1, 1])) for e, p in at], bonds, src + '; enantiomer b = a mirrored x -> -x')
