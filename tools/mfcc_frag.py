"""MFCC fragments of a protein molecule JSON (2026-12-05): molecular fractionation with conjugate caps.
Fragment r = residue r + left cap from residue r-1 + right cap from residue r+1; overlap piece (concap) r|r+1 = left cap
of r + right cap of r+1 (a methylated peptide unit, N-methylacetamide-shaped). Property P of the protein (density,
surface potential, dipole) = sum over fragments - sum over concaps; the cap hydrogens cancel exactly.

  left cap  of r : C(r), O(r), CA(r) + CA's hydrogens; CA's other heavy neighbours (N, CB) -> cap H
  right cap of r : N(r) + its H + every carbon bonded to N(r) except C(r-1) (CA, and CD of Pro), each with its
                   hydrogens; their other heavy neighbours -> cap H
  cap H          : on the cut bond, 1.09 A from the kept carbon. Caps carry no formal charge.

usage: python3 tools/mfcc_frag.py molecules/chignolin.json molecules/frag_chig
writes <out>/frag_rNN.json, <out>/cap_rNN_NN.json and <out>/manifest.json ([[file, sign], ...]).
"""
import sys, json, os, numpy as np
src, out = sys.argv[1], sys.argv[2]
M = json.load(open(src)); A = M['atoms']; n = len(A)
X = np.array([a['xyz'] for a in A], float)
chg = M.get('charges') or [0] * n
nb = {i: [] for i in range(n)}; order = {}
for b in M['bonds']:
    i, j, o = b[0], b[1], (b[2] if len(b) > 2 else 1)
    nb[i].append(j); nb[j].append(i); order[(min(i, j), max(i, j))] = o
res = sorted({a['resi'] for a in A})
def find(r, name):
    m = [i for i, a in enumerate(A) if a['resi'] == r and a['name'] == name]
    return m[0] if m else None
H = lambda i: [j for j in nb[i] if A[j]['el'] == 'H']

def left_cap(r):
    C, O, CA = find(r, 'C'), find(r, 'O'), find(r, 'CA')
    keep = {C, O, CA} | set(H(CA))
    cut = [(CA, j) for j in nb[CA] if A[j]['el'] != 'H' and j != C]
    return keep, cut

def right_cap(r):
    N = find(r, 'N'); Cprev = find(r - 1, 'C')
    keep = {N} | set(H(N)); cut = []
    for c in nb[N]:
        if c == Cprev or A[c]['el'] != 'C': continue
        keep |= {c} | set(H(c))
        cut += [(c, j) for j in nb[c] if A[j]['el'] != 'H' and j != N]
    return keep, cut

def build(keep, cut, name):
    keep = sorted(keep); idx = {a: k for k, a in enumerate(keep)}
    atoms = [{'el': A[a]['el'], 'xyz': [round(v, 4) for v in X[a]], 'name': A[a]['name'], 'res': A[a]['res'], 'resi': A[a]['resi']} for a in keep]
    bonds = [[idx[i], idx[j], o] for (i, j), o in order.items() if i in idx and j in idx]
    charges = [chg[a] for a in keep]
    for (c, j) in cut:
        if j in idx: continue                       # the neighbour is itself in the fragment: not a cut
        u = (X[j] - X[c]) / np.linalg.norm(X[j] - X[c])
        atoms.append({'el': 'H', 'xyz': [round(v, 4) for v in X[c] + 1.09 * u], 'name': 'HCAP', 'res': 'CAP', 'resi': 0})
        bonds.append([idx[c], len(atoms) - 1, 1]); charges.append(0)
    q = int(sum(charges))
    return {'name': name, 'source': 'MFCC fragment of ' + M.get('name', src) + ' (tools/mfcc_frag.py)', 'units': 'angstrom',
            'center': True, 'net_charge': q, 'atoms': atoms, 'bonds': bonds, 'charges': charges}

os.makedirs(out, exist_ok=True); manifest = []
for k, r in enumerate(res):
    keep = {i for i, a in enumerate(A) if a['resi'] == r}; cut = []
    if k > 0: kp, cp = left_cap(res[k - 1]); keep |= kp; cut += cp
    if k < len(res) - 1: kp, cp = right_cap(res[k + 1]); keep |= kp; cut += cp
    f = 'frag_r%02d' % r; d = build(keep, cut, f); json.dump(d, open(f'{out}/{f}.json', 'w'), indent=1)
    manifest.append([f, +1]); print(f, A[next(i for i in keep)]['res'] if False else '', len(d['atoms']), 'atoms, charge', d['net_charge'])
for k in range(len(res) - 1):
    kl, cl = left_cap(res[k]); kr, cr = right_cap(res[k + 1])
    f = 'cap_r%02d_%02d' % (res[k], res[k + 1]); d = build(kl | kr, cl + cr, f); json.dump(d, open(f'{out}/{f}.json', 'w'), indent=1)
    manifest.append([f, -1]); print(f, len(d['atoms']), 'atoms, charge', d['net_charge'])
json.dump({'parent': src, 'pieces': manifest}, open(f'{out}/manifest.json', 'w'), indent=1)
# checks: atom and charge balance (cap H cancel)
real = lambda d: sum(1 for a in d['atoms'] if a['name'] != 'HCAP')
tot = sum(s * real(json.load(open(f'{out}/{f}.json'))) for f, s in manifest)
qt = sum(s * json.load(open(f'{out}/{f}.json'))['net_charge'] for f, s in manifest)
capH = sum(s * (len(json.load(open(f'{out}/{f}.json'))['atoms']) - real(json.load(open(f'{out}/{f}.json')))) for f, s in manifest)
print('balance: real atoms %d (protein %d), cap H %d (must be 0), charge %d (protein %d)' % (tot, n, capH, qt, M.get('net_charge', sum(chg))))
