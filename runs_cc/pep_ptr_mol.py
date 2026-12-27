"""Phosphotyrosine peptide QpYEEIP (1SPS chain F) as a generator molecule (2026-12-27): the tyrosine form without HH from
tools/pdb_to_mol.py, plus the four phosphate atoms at their CRYSTAL positions, bonded in the octet form of
tools/phosphorylate.py (P+ with four single bonds, three O-; nothing built or relaxed). The atom order is that of
pep_ptr_h.pdb, so the HF charges (pep_ptr_hf.json) match atom by atom.
usage: python3 runs_cc/pep_ptr_mol.py <noP.json> <pep_ptr_h.pdb> <out.json>   (noP = pep_ptr_h.pdb without P, O1P-O3P)"""
import sys, json, math
M = json.load(open(sys.argv[1])); L = [l for l in open(sys.argv[2]) if l.startswith(('ATOM', 'HETATM'))]
new = ('P', 'O1P', 'O2P', 'O3P'); nm = [l[12:16].strip() for l in L]; xyz = [[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in L]
old = [i for i, n in enumerate(nm) if n not in new]; assert len(old) == len(M['atoms']) == len(L) - 4
A = [None] * len(L); q = [None] * len(L); fq = dict(P=1, O1P=-1, O2P=-1, O3P=-1)
for k, i in enumerate(old):
    A[i] = M['atoms'][k]; q[i] = M['charges'][k]; assert A[i]['name'] == nm[i] and math.dist(A[i]['xyz'], xyz[i]) < 1e-6
for i, n in enumerate(nm):
    if n in new: A[i] = dict(el=n[0], xyz=xyz[i], name=n, res='TYR', resi=2, chain='F'); q[i] = fq[n]
ix = {n: nm.index(n) for n in new}; oh = nm.index('OH'); assert q[oh] == -1; q[oh] = 0
B = [[old[b[0]], old[b[1]], b[2]] for b in M['bonds']] + [[oh, ix['P'], 1]] + [[ix['P'], ix[o], 1] for o in new[1:]]
M.update(atoms=A, charges=q, bonds=B, net_charge=sum(q), name='pep_pyeei', source='1SPS chain F residues -1..4, crystal phosphate in octet form (runs_cc/pep_ptr_mol.py)')
d = lambda i, j: math.dist(xyz[i], xyz[j])
print(f'{len(A)} atoms, charge {sum(q):+d}; OH-P {d(oh, ix["P"]):.3f}, P-O ' + ' '.join(f'{d(ix["P"], ix[o]):.3f}' for o in new[1:]) + ' A')
json.dump(M, open(sys.argv[3], 'w'))
