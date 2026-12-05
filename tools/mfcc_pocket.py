"""Pocket region of a protein as MFCC fragments with electrostatic embedding (2026-12-05).
Region = residues within CUT angstrom of a ligand (chain-aware). Each region residue r becomes a fragment
(residue + left cap from r-1 + right cap from r+1, the caps of tools/mfcc_frag.py); consecutive region residues get an
overlap piece (concap). Every piece is embedded in point charges (AMBER, from the PQR of PDB2PQR) of all other atoms of
the protein, leaving out the piece's own atoms and the atoms its cap hydrogens replace (with their hydrogens).
Assembly: V(p) = sum_pieces sign * V_piece(p) + V_env(p), env = every atom not represented by the pieces' sum.
Evaluation points: the ligand's van der Waals surface (heavy atoms, Bondi radii), the potential the ligand sees.

usage: python3 tools/mfcc_pocket.py molecules/streptavidin.json <pqr> <ligand.pdb> molecules/pocket_stp [cut=4.0]
"""
import sys, json, os, numpy as np
mj, pqr, ligf, out = sys.argv[1:5]; CUT = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0
M = json.load(open(mj)); A = M['atoms']; n = len(A); X = np.array([a['xyz'] for a in A], float)
chg = M.get('charges') or [0] * n
# AMBER charges, same atom order as the molecule file (written from the PQR): check names and positions
P = [l for l in open(pqr) if l.startswith('ATOM')]
assert len(P) == n, ('PQR atoms', len(P), 'molecule atoms', n)
QA = np.array([float(l.split()[9]) for l in P]); XP = np.array([[float(v) for v in l.split()[6:9]] for l in P])   # ATOM serial name res chain resi x y z q r
assert np.abs(XP - X).max() < 2e-3, 'PQR and molecule positions differ'
nb = {i: [] for i in range(n)}; order = {}
for b in M['bonds']:
    i, j, o = b[0], b[1], (b[2] if len(b) > 2 else 1); nb[i].append(j); nb[j].append(i); order[(min(i, j), max(i, j))] = o
key = lambda i: (A[i]['chain'], A[i]['resi'])
byres = {}
for i in range(n): byres.setdefault(key(i), []).append(i)
def find(k, name):
    m = [i for i in byres.get(k, []) if A[i]['name'] == name]; return m[0] if m else None
H = lambda i: [j for j in nb[i] if A[j]['el'] == 'H']
def left_cap(k):
    C, O, CA = find(k, 'C'), find(k, 'O'), find(k, 'CA')
    return {C, O, CA} | set(H(CA)), [(CA, j) for j in nb[CA] if A[j]['el'] != 'H' and j != C]
def right_cap(k):
    N = find(k, 'N'); Cp = find((k[0], k[1] - 1), 'C'); keep = {N} | set(H(N)); cut = []
    for c in nb[N]:
        if c == Cp or A[c]['el'] != 'C': continue
        keep |= {c} | set(H(c)); cut += [(c, j) for j in nb[c] if A[j]['el'] != 'H' and j != N]
    return keep, cut
L = [l for l in open(ligf) if l.startswith(('ATOM', 'HETATM'))]
XL = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in L]); EL = [l[76:78].strip() or l[12:16].strip()[0] for l in L]
dmin = np.array([np.min(np.linalg.norm(XL - X[i], axis=1)) for i in range(n)])
region = sorted({key(i) for i in range(n) if dmin[i] < CUT and A[i]['el'] != 'H'})
print('region (%d residues within %.1f A of the ligand): %s' % (len(region), CUT, ' '.join('%s%s%d' % (A[byres[k][0]]['res'], k[0], k[1]) for k in region)))

def build(keep, cut, name):
    keep = sorted(keep); idx = {a: q for q, a in enumerate(keep)}
    atoms = [{'el': A[a]['el'], 'xyz': [round(v, 4) for v in X[a]], 'name': A[a]['name'], 'res': A[a]['res'], 'resi': A[a]['resi'], 'chain': A[a]['chain']} for a in keep]
    bonds = [[idx[i], idx[j], o] for (i, j), o in order.items() if i in idx and j in idx]; charges = [chg[a] for a in keep]; repl = set()
    for (c, j) in cut:
        if j in idx: continue
        u = (X[j] - X[c]) / np.linalg.norm(X[j] - X[c])
        atoms.append({'el': 'H', 'xyz': [round(v, 4) for v in X[c] + 1.09 * u], 'name': 'HCAP', 'res': 'CAP', 'resi': 0, 'chain': ''})
        bonds.append([idx[c], len(atoms) - 1, 1]); charges.append(0); repl |= {j} | set(H(j))
    d = {'name': name, 'source': 'MFCC pocket piece of %s (tools/mfcc_pocket.py)' % M.get('name', mj), 'units': 'angstrom', 'center': True,
         'net_charge': int(sum(charges)), 'atoms': atoms, 'bonds': bonds, 'charges': charges}
    return d, set(keep), repl

os.makedirs(out, exist_ok=True); man = []; covered = set()
def emit(name, sign, keep, cut):
    d, real, repl = build(keep, cut, name)
    excl = real | repl; env = [i for i in range(n) if i not in excl]
    json.dump(d, open(f'{out}/{name}.json', 'w'), indent=None)
    json.dump({'units': 'angstrom', 'charges': [[*map(lambda v: round(v, 4), X[i]), round(float(QA[i]), 5)] for i in env]}, open(f'{out}/{name}_env.json', 'w'))
    man.append([name, sign]); print('%-22s %+d  %3d atoms  charge %+d  | embedding: %d charges, total %+.3f (left out: %d own + %d replaced, %+.3f)' % (
        name, sign, len(d['atoms']), d['net_charge'], len(env), QA[env].sum(), len(real), len(repl - real), QA[list(excl)].sum()))
    return real
for k in region:
    keep, cut = set(byres[k]), []
    pk, nk = (k[0], k[1] - 1), (k[0], k[1] + 1)
    if pk in byres: kp, cp = left_cap(pk); keep |= kp; cut += cp
    if nk in byres and find(nk, 'N') is not None: kp, cp = right_cap(nk); keep |= kp; cut += cp
    real = emit('frag_%s%d' % k, +1, keep, cut); covered |= real
for k in region:
    nk = (k[0], k[1] + 1)
    if nk in region:
        kl, cl = left_cap(k); kr, cr = right_cap(nk); emit('cap_%s%d_%d' % (k[0], k[1], nk[1]), -1, kl | kr, cl + cr)
env = [i for i in range(n) if i not in covered]
json.dump({'units': 'angstrom', 'charges': [[*map(lambda v: round(v, 4), X[i]), round(float(QA[i]), 5)] for i in env]}, open(f'{out}/assembly_env.json', 'w'))
# ligand vdW surface points (Bondi radii), points inside another ligand sphere dropped
R = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80}; pts = []
g = np.pi * (3 - np.sqrt(5)); m = 120; zz = 1 - 2 * (np.arange(m) + 0.5) / m; rr = np.sqrt(1 - zz**2); th = g * np.arange(m)
U = np.stack([rr * np.cos(th), rr * np.sin(th), zz], 1)
for a in range(len(XL)):
    for p in XL[a] + R.get(EL[a], 1.7) * U:
        if all(np.linalg.norm(p - XL[b]) >= R.get(EL[b], 1.7) - 1e-6 for b in range(len(XL)) if b != a): pts.append(p)
pts = np.array(pts)
json.dump({'parent': mj, 'ligand': ligf, 'cut': CUT, 'region': ['%s%d' % k for k in region], 'pieces': man,
           'assembly_env': 'assembly_env.json', 'points': pts.round(4).tolist()}, open(f'{out}/manifest.json', 'w'))
print('assembly environment: %d charges, total %+.3f | pieces %d | ligand surface points %d' % (len(env), QA[env].sum(), len(man), len(pts)))
qreg = sum(json.load(open(f'{out}/{nm}.json'))['net_charge'] * s for nm, s in man)
print('charge check: region (MFCC sum of formal charges) %+d, environment %+.3f, protein %+d' % (qreg, QA[env].sum(), M.get('net_charge', 0)))
