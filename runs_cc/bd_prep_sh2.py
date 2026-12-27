"""Input for bd_pair.c: Src SH2 domain (1SPS chain C) and its phosphotyrosine peptide (chain F, residues -1..4 = QpYEEIP,
renumbered 1..6), with and without the phosphate (2026-12-26). SH2: AMBER charges (PDB2PQR/PROPKA pH 7). Peptide: HF/6-31G*
ESP charges for both forms (runs_cc/pep_esp_charges.py), since PDB2PQR's AMBER set has no phosphotyrosine.
The ENCOUNTER CRITERION IS THE SAME for both forms: native polar pairs on peptide atoms that exist in both forms, so that
only the charges differ. Writes runs_cc/bd/sh2_{ptr,tyr}_{hf,none,rq}.txt. usage: python3 runs_cc/bd_prep_sh2.py"""
import json, os, numpy as np
H = '/Users/cgjoh/Development/H2O'; D = H + '/molecules/pdb/dl_1sps/'
src = open(H + '/runs_cc/bd_prep.py').read()
exec(src[src.index('def dif(x)'):src.index("for s in ('rq'")])          # Stokes-Einstein, as the barnase-barstar input

S = [l for l in open(D + 'sh2_C_amber.pqr') if l.startswith('ATOM')]
XA = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in S])
qA = np.array([float(l.split()[-2]) for l in S])
nmA = [l[12:16].strip() for l in S]
F = {k: json.load(open(D + 'pep_' + k + '_hf.json')) for k in ('ptr', 'tyr')}
key = lambda f: [(i, n) for i, n in zip(f['resi'], f['name'])]          # names repeat per residue, so key on both
common = set(key(F['ptr'])) & set(key(F['tyr']))                        # all but HH and the four phosphate atoms

cA = XA.mean(0); XP = np.array(F['ptr']['xyz']); cB = XP.mean(0)
pa = [i for i, n in enumerate(nmA) if n[0] in 'NO']
allp = [j for j, e in enumerate(F['ptr']['el']) if e in 'NO']
kp = key(F['ptr']); pb = [j for j in allp if kp[j] in common]
d = np.linalg.norm(XA[pa][:, None] - XP[pb][None], axis=2)
pairs = [(pa[i], kp[pb[j]]) for i, j in np.argwhere(d < 5.5)]           # peptide side by (residue, name), common to both
dall = np.linalg.norm(XA[pa][:, None] - XP[allp][None], axis=2)
print('SH2 %d atoms %+.1f; peptide atoms common to both forms %d' % (len(S), qA.sum(), len(common)))
print('native polar pairs < 5.5 A: %d used (%d if the phosphate oxygens are counted too)' % (len(pairs), (dall < 5.5).sum()))

RH, DtA, DrA = dif(XA - cA)
for k in ('ptr', 'tyr'):
    f = F[k]; X = np.array(f['xyz']) - cB; q = np.array(f['q'])
    ix = {n: j for j, n in enumerate(key(f))}; P = [(a, ix[b]) for a, b in pairs]
    _, Dt, Dr = dif(X); Q = int(round(q.sum()))
    print('  %s: %d atoms, charge %+d, radius %.1f A' % (k, len(X), Q, np.linalg.norm(X, axis=1).max()))
    rqf = D + 'pep_' + k + '_rq.json'                                   # RealQM charges (pep_rq_charges.py, 2026-12-27)
    for s in ('hf', 'none') + (('rq',) if os.path.exists(rqf) else ()):
        if s == 'rq':
            fr = json.load(open(rqf)); assert key(fr) == key(f); q = np.array(fr['q'])
        o = open(H + '/runs_cc/bd/sh2_' + k + '_' + s + '.txt', 'w')
        for Y, c, el, QQ, dt, dr in ((XA - cA, qA, nmA, int(round(qA.sum())), DtA, DrA), (X, q, f['el'], Q, Dt, Dr)):
            z = 0 * c if s == 'none' else c
            o.write('%d %d %.6e %.6e\n' % (len(Y), 0 if s == 'none' else QQ, dt, dr))
            for x, w, t in zip(Y, z, el):
                o.write('%.4f %.4f %.4f %.5f %d\n' % (x[0], x[1], x[2], w, int(str(t)[0] != 'H')))
        o.write('%d\n' % len(P))
        for i, j in P:
            o.write('%d %d\n' % (i, j))
        o.write('1 0 0 0 1 0 0 0 1\n')
        o.write('%.4f %.4f %.4f\n' % tuple(cB - cA))
        o.close()
print('wrote runs_cc/bd/sh2_*.txt')
