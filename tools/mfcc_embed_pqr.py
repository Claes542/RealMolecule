"""
Point-charge EMBEDDING for MFCC pieces with charges from a PQR file (2026-12-09), e.g. AMBER via PDB2PQR: an IMPORTED
ingredient, a declared test (the RealQM-only version is tools/mfcc_embed_realqm.py).
Parent atoms are matched to the PQR: heavy atoms by position (< 0.01 A); hydrogens per parent heavy atom by nearest
position (PDB2PQR rebuilds hydrogens, so the PQR H sit slightly differently from the molecule file's).
Exclusion as mfcc_embed_realqm.py: the piece's own atoms, the atoms its cap hydrogens replace (within 0.8 A of a piece
atom) and their hydrogens. NO monopole correction (standard EE-MFCC): a cap that replaces a charged group (e.g. the
N-terminal NH3+) removes that charge from the piece's environment; the assembly restores it through the fragment that holds
the real group. (A uniform shift was tried first and rejected: it spreads a neighbouring group's charge over the protein.)
usage: python3 tools/mfcc_embed_pqr.py <file.pqr> <manifest.json> <parent.json> <suffix>   -> <piece>_<suffix>.json
"""
import sys, os, json, numpy as np
pqr, man, mj, suf = sys.argv[1:5]
fdir = os.path.dirname(man); pieces = json.load(open(man))['pieces']; P = json.load(open(mj))
XP = np.array([a['xyz'] for a in P['atoms']], float); nP = len(XP); EL = [a['el'] for a in P['atoms']]
L = [l for l in open(pqr) if l.startswith(('ATOM', 'HETATM'))]
XQ = np.array([[float(v) for v in l[30:54].split()] if len(l[30:54].split()) == 3 else [float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in L])
QQ = np.array([float(l.split()[-2]) for l in L]); NQ = [l[12:16].strip() for l in L]
isH = lambda nm: nm.startswith('H') or (nm[:1].isdigit() and nm[1:2] == 'H')
qP = np.full(nP, np.nan)
heavyQ = [k for k in range(len(L)) if not isH(NQ[k])]
for i in range(nP):
    if EL[i] == 'H': continue
    d = np.linalg.norm(XQ[heavyQ] - XP[i], axis=1); k = heavyQ[int(d.argmin())]
    assert d.min() < 0.01, f'heavy atom {i} not in PQR (nearest {d.min():.3f} A)'
    qP[i] = QQ[k]
bonded = {i: [] for i in range(nP)}
for b in P['bonds']: bonded[b[0]].append(b[1]); bonded[b[1]].append(b[0])
HQ = [k for k in range(len(L)) if isH(NQ[k])]
for i in range(nP):
    if EL[i] == 'H': continue
    hs = [j for j in bonded[i] if EL[j] == 'H']
    if not hs: continue
    hq = [k for k in HQ if np.linalg.norm(XQ[k] - XQ[heavyQ[int(np.linalg.norm(XQ[heavyQ] - XP[i], axis=1).argmin())]]) < 1.25]
    assert len(hq) == len(hs), f'atom {i}: {len(hs)} H in the molecule, {len(hq)} in the PQR'
    used = set()
    for j in hs:
        k = min((k for k in hq if k not in used), key=lambda k: np.linalg.norm(XQ[k] - XP[j])); used.add(k); qP[j] = QQ[k]
assert not np.isnan(qP).any()
print(f'parent {nP} atoms matched; PQR charges total {qP.sum():+.3f} (formal {P.get("net_charge")}); max|q| {np.abs(qP).max():.2f}, rms {np.sqrt((qP**2).mean()):.2f}')
for name, sgn in pieces:
    pj = json.load(open(f'{fdir}/{name}.json')); X = np.array([a['xyz'] for a in pj['atoms']])
    d = np.linalg.norm(XP[:, None] - X[None], axis=2)
    own = d.min(1) < 1e-3; repl = (d.min(1) < 0.8) & ~own
    for i in np.where(repl)[0]:
        for j in bonded[i]:
            if EL[j] == 'H' and not own[j]: repl[j] = True
    env = np.where(~own & ~repl)[0]
    qe = qP[env]
    json.dump({'units': 'angstrom', 'source': f'PQR charges ({os.path.basename(pqr)}), tools/mfcc_embed_pqr.py',
               'charges': [[*map(lambda v: round(float(v), 4), XP[i]), round(float(c), 5)] for i, c in zip(env, qe)]},
              open(f'{fdir}/{name}_{suf}.json', 'w'))
    print(f'  {name:12s} env {len(env):3d} charges, total {qe.sum():+.3f}  (protein - piece formal: {P.get("net_charge", 0) - pj["net_charge"]:+d})')
