"""AlphaFold models of barnase (P00648) and barstar (P11540) against the crystal 1BRS chains B and F: sequence match, C-alpha and
all-heavy-atom rmsd after superposition, confidence, and the charged groups that move most (2026-12-26)."""
import numpy as np
R = '/Users/cgjoh/Development/H2O/molecules/pdb/'; T = dict(ALA='A',ARG='R',ASN='N',ASP='D',CYS='C',GLN='Q',GLU='E',GLY='G',HIS='H',ILE='I',LEU='L',LYS='K',MET='M',PHE='F',PRO='P',SER='S',THR='T',TRP='W',TYR='Y',VAL='V')
def rd(f, ch=None):
    o = {}
    for l in open(R + f):
        if l.startswith('ATOM') and (ch is None or l[21] == ch) and l[16] in ' A' and not l[12:16].strip().startswith('H') and l[17:20] in T:
            o.setdefault(int(l[22:26]), [l[17:20], {}, float(l[60:66])])[1][l[12:16].strip()] = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return o
def fit(P, Q):
    a, b = P.mean(0), Q.mean(0); U, _, V = np.linalg.svd((P - a).T @ (Q - b)); d = np.sign(np.linalg.det(U @ V)); M = (U @ np.diag([1, 1, d]) @ V).T; return lambda X: (X - a) @ M.T + b
for nm, u, ch in (('barnase', 'P00648', 'B'), ('barstar', 'P11540', 'F')):
    X, A = rd('dl_1brs/1BRS.pdb', ch), rd(f'dl_af_1brs/AF_{u}.pdb'); best = max(range(-10, 120), key=lambda s: sum(i + s in A and A[i + s][0] == X[i][0] for i in X))
    K = [i for i in X if i + best in A]; mm = [f'{T[X[i][0]]}{i}{T[A[i+best][0]]}' for i in K if X[i][0] != A[i + best][0]]
    ca = lambda S, o: np.array([S[i + o][1]['CA'] for i in K]); f = fit(ca(A, best), ca(X, 0)); dc = np.linalg.norm(f(ca(A, best)) - ca(X, 0), axis=1)
    dev = {i: np.sqrt(np.mean([((f(A[i + best][1][a]) - X[i][1][a])**2).sum() for a in X[i][1] if a in A[i + best][1]])) for i in K}
    print(f'{nm}: {len(X)} crystal residues ({min(X)}-{max(X)}), AF {len(A)}, numbering shift {best}, differences {mm}; CA rmsd {np.sqrt((dc**2).mean()):.2f} A (max {dc.max():.1f} at {K[dc.argmax()]}), heavy atoms {np.sqrt(np.mean([v*v for v in dev.values()])):.2f} A, mean pLDDT {np.mean([A[i+best][2] for i in K]):.1f}')
    C = sorted(((np.linalg.norm(f(np.mean([A[i+best][1][a] for a in t], 0)) - np.mean([X[i][1][a] for a in t], 0)), f'{X[i][0]}{i}') for i in K for t in [dict(ARG=['CZ'], LYS=['NZ'], ASP=['OD1', 'OD2'], GLU=['OE1', 'OE2']).get(X[i][0])] if t and X[i][0] == A[i+best][0] and all(a in X[i][1] for a in t)), reverse=True)
    print('   charged groups moved (A):', ', '.join(f'{n} {d:.1f}' for d, n in C[:8]), f'| median {np.median([c[0] for c in C]):.1f} of {len(C)}'); I = dict(barnase=(27, 59, 83, 87, 60), barstar=(35, 39, 76, 80))[nm]; print('   at the interface:', ', '.join(f'{n} {d:.1f}' for d, n in C if int(n[3:]) in I))
