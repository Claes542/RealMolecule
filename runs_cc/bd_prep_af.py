"""AlphaFold barnase/barstar as input for bd_pair.c (2026-12-26): signal and pro-segment removed, barstar C40A/C82A as in the crystal, hydrogens and
AMBER charges by PDB2PQR/PROPKA pH 7 (as 1BRS), superposed on the crystal chains by C-alpha. Same binding criterion: the crystal's polar pairs, found by
residue and atom name. Writes bd/af_amber.txt and bd/af_none.txt."""
import json, subprocess, numpy as np
H = '/Users/cgjoh/Development/H2O'; src = open(H + '/runs_cc/af_compare.py').read(); exec(src[:src.index('for nm, u, ch in')])
src = open(H + '/runs_cc/bd_prep.py').read(); exec(src[src.index('def dif(x)'):src.index("for s in ('rq'")])
pose = json.load(open(H + '/protein_esp/barnase_barstar_pose.json')); Rr = np.array(pose['R']).reshape(3, 3); off = np.array(pose['c']); S = []
for nm, u, sh, n in (('barnase', 'P00648', 47, 110), ('barstar', 'P11540', 1, 89)):
    J = json.load(open(f'{H}/molecules/{nm}.json')); ref = {(a['resi'], a['name']): i for i, a in enumerate(J['atoms'])}; XJ = np.array([a['xyz'] for a in J['atoms']]); seq = {a['resi']: a['res'] for a in J['atoms']}
    out = f'{H}/molecules/pdb/AF_{nm}.pdb'; L = []
    for l in open(f'{H}/molecules/pdb/dl_af_1brs/AF_{u}.pdb'):
        if not l.startswith('ATOM'): continue
        r = int(l[22:26]) - sh
        if not 1 <= r <= n: continue
        rn = l[17:20]
        if rn == 'CYS' and seq[r] == 'ALA':
            if l[12:16].strip() == 'SG': continue
            rn = 'ALA'
        assert rn == seq[r][:3] or seq[r] in ('HID', 'HIE', 'HIP'), (rn, seq[r]); L.append(l[:17] + rn + l[20:22] + f'{r:4d}' + l[26:])
    open(out, 'w').writelines(L + ['END\n'])
    p = subprocess.run(['/Users/cgjoh/Library/Python/3.9/bin/pdb2pqr30', '--ff=AMBER', '--with-ph=7', '--titration-state-method=propka', '--keep-chain', out, out[:-4] + '_amber.pqr'], capture_output=True, text=True); assert p.returncode == 0, p.stderr[-800:]
    P = [l for l in open(out[:-4] + '_amber.pqr') if l.startswith('ATOM')]; key = [(int(l[22:26]), l[12:16].strip()) for l in P]; X = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in P]); q = np.array([float(l.split()[-2]) for l in P])
    d = {k: i for i, k in enumerate(key)}; K = range(1, n + 1); f = fit(np.array([X[d[r, 'CA']] for r in K]), np.array([XJ[ref[r, 'CA']] for r in K])); X = f(X) - XJ.mean(0)
    miss = [k for k in ref if k not in d and not k[1].startswith('H')]; print(f'{nm}: {len(X)} atoms (crystal {len(XJ)}), charge {q.sum():+.3f} (crystal {J["net_charge"]:+d}), heavy atoms missing {miss}'); S.append((X, q, key, d, J['atoms']))
pairs = []
for i, j, _ in pose['pairs']:
    a, b = S[0][4][i], S[1][4][j]; k, m = S[0][3].get((a['resi'], a['name'])), S[1][3].get((b['resi'], b['name']))
    if k is None or m is None: print('pair lost', a['resi'], a['name'], b['resi'], b['name']); continue
    pairs.append((k, m))
w = (Rr @ S[1][0].T).T + off; dd = np.array([np.linalg.norm(S[0][0][i] - w[j]) for i, j in pairs]); print(f'{len(pairs)} of {len(pose["pairs"])} pairs; in the crystal pose with AlphaFold side chains {(dd < 5.5).sum()} are < 5.5 A, median {np.median(dd):.2f}')
for s in ('amber', 'none'):
    with open(f'{H}/runs_cc/bd/af_{s}.txt', 'w') as f:
        for (X, q, key, *_), cry in zip(S, ('barnase', 'barstar')):
            XJ = np.array([a['xyz'] for a in json.load(open(f'{H}/molecules/{cry}.json'))['atoms']]); _, Dt, Dr = dif(XJ - XJ.mean(0)); q = q if s == 'amber' else 0 * q   # diffusion as the crystal body
            f.write(f'{len(X)} {round(q.sum())} {Dt:.6e} {Dr:.6e}\n' + ''.join(f'{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} {c:.5f} {int(k[1][0] not in "H0123456789")}\n' for x, c, k in zip(X, q, key)))
        f.write(f'{len(pairs)}\n' + ''.join(f'{i} {j}\n' for i, j in pairs) + ' '.join(f'{v:.6f}' for v in Rr.ravel()) + '\n' + ' '.join(f'{v:.4f}' for v in off) + '\n')
