"""queue134 pieces: which domains still have a POSITIVE energy (so wall parameter beta = 0) when the walls are frozen (phase 1, last
BETASC report at or before the freeze) and at the end of phase 2? And do those pieces compare worse with HF? (2026-12-26)"""
import re, glob, gzip, os, statistics as st
R = '/Users/cgjoh/Development/H2O/runs_cc'; hf = {}
for p in ('barstar', 'barnase'):
    for l in open(f'{R}/hf_pieces_{p}_all.out'):
        m = re.search(r'^(\S+) (\S+) .* q ([+-]?\d+) .*?ratio\s+(\S+) angle\s+(\S+).*corr (\S+) slope (\S+) RMS (\S+)', l)
        if m: hf[f'{m[1]}_{m[2]}'] = [float(x) for x in m.groups()[2:]]
def pos(f, upto=1e9):
    r = [(int(a), dict((int(i), float(e)) for i, e in re.findall(r'(\d+):(-?[\d.]+(?:e[+-]?\d+)?)', b))) for a, b in re.findall(r'BETASC step (\d+) eps (.*?) beta', open(f, errors='ignore').read())]
    r = [x for x in r if x[0] <= upto]; return (r[-1][0], {i: e for i, e in r[-1][1].items() if e > 0}) if r else None
n = 0; miss = []; rows = {}
for k in hf:
    a, b = f'{R}/logs134/bb1_{k}.log', f'{R}/logs134/bb_{k}.log'
    if not (os.path.exists(a) and os.path.exists(b)): miss.append(k); continue
    x, y = pos(a, 250), pos(b)
    if x is None or y is None: miss.append(k); continue
    rows[k] = (x, y)
print(f'{len(rows)} pieces read, {len(miss)} without log: {miss[:5]}')
for t in ('cap', 'frag'):
    K = [k for k in rows if f'_{t}_' in k]; A = [k for k in K if rows[k][0][1]]; E = [k for k in K if rows[k][1][1]]; O = [k for k in K if k not in A]
    print(f'{t}: {len(K)} pieces; unbound domain at the freeze {len(A)}, at the end {len(E)}')
    from collections import Counter
    print('   which domain at the freeze:', Counter(i for k in A for i in rows[k][0][1]).most_common(8), '| at the end:', Counter(i for k in E for i in rows[k][1][1]).most_common(5))
    for nm, S in (('unbound at freeze', A), ('all bound', O)):
        if S: v = [hf[k] for k in S]; print(f'   {nm:18s} n {len(S):3d} median dipole ratio {st.median(x[1] for x in v):.2f} angle {st.median(x[2] for x in v):.1f} corr {st.median(x[3] for x in v):.3f} RMS {st.median(x[5] for x in v):.4f}')
