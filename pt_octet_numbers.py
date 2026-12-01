"""pt_octet_numbers.py (2026-11-30): every number of realqm_pt_octet.tex, computed from the run logs in pt_octet_data/
and written to pt_octet_numbers.tex (LaTeX macros and table rows). Nothing in the article is typed by hand.

Logs (all from atom_simulator.html headless hooks or PySCF, copied from the session scratchpad):
  oct36_16k.log      octet model He-Kr, N=16000 (default model: partner walls Neumann, d in the third shell)
  oct36_b0.log       same at N=4000 with the d electrons as a shell of their own (Z<=20 identical to the default)
  oct_merge.log      default model Z=21..36 at N=4000
  oct36_bh2.log      partner walls at the H2 constant, N=4000
  shot2.log          'Octet vs basic' comparison (CMP lines), N=4000, both models on the direct solver
  oct36_rad0.log     walls between shells Neumann (test), N=4000
  ion_16000.log      inner-shell ions of Ar, Zn, Kr (octet model), N=16000
  ion_hf.log         PySCF Hartree-Fock for the same ions (even-tempered basis near the HF limit)
  ionL_r{0,1}_16000.log  Kr 2+1, 2+2, 2+8 with the walls between shells Neumann (r0) or sqrt(-2 eps) (r1)
  aufbau_test.log    competing configurations, octet model, N=4000
  dscf_4000.log      E(atom), E(cation) and the difference, N=4000
  geom4k.log         shell walls, thickness d, mid-radius r and the count 2r/d per shell, N=4000
  geom16k.log        the same at N=16000 (used; counts differ from N=4000 by at most 0.02)
  psi4k.log          the same at N=4000 with the psi ~ 1/r measures per shell (PoverZ2, Pcv, slope)
  ref_hf_19_36.out   PySCF HF for K..Kr (check of the reference energies)
Error convention: err = (E - ref)/ref * 100, positive = over-bound (ref < 0)."""
import re, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pt_octet_data')
EL = 'X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr'.split()
HA_EV = 27.211386


def rd(fn):
    d = {}
    for m in re.finditer(r'OCT Z=(\d+) cfg=(\S+) E=(\S+) ref=(\S+) err=\S+ IE=(\S+) exp=(\S+) conv=(\w+)', open(os.path.join(D, fn)).read()):
        d[int(m[1])] = dict(cfg=m[2], E=float(m[3]), ref=float(m[4]), IE=float(m[5]), exp=float(m[6]), conv=m[7] == 'true')
    return d


HFref = {int(m[1]): float(m[2]) for m in re.finditer(r'HF Z=(\d+) \S+ spin \d+ E=(\S+) conv=True', open(os.path.join(D, 'ref_hf_19_36.out')).read())}
A = rd('oct36_16k.log'); assert sorted(A) == list(range(2, 37))
REFNOTE = {}
# K: the simulator's reference -599.230 is neither the HF limit nor an exact estimate; use PySCF HF
if 19 in HFref:
    REFNOTE[19] = (A[19]['ref'], HFref[19]); A[19]['ref'] = HFref[19]
err = lambda r: (r['E'] - r['ref']) / r['ref'] * 100
for z in A: A[z]['err'] = err(A[z])
mean = lambda v: sum(v) / len(v)
B4 = rd('oct36_b0.log'); M4 = rd('oct_merge.log'); H4 = rd('oct36_bh2.log'); R0 = rd('oct36_rad0.log')
for d in (B4, M4, H4, R0):
    if 19 in d: d[19]['ref'] = A[19]['ref']
D4 = {z: (M4[z] if z >= 21 else B4[z]) for z in range(2, 37)}          # default model at N=4000
CMP = {}
for m in re.finditer(r'CMP Z=(\d+) \S+ (octet|basic) \S+ E=(\S+) ref=(\S+) err=(\S+)% IE=(\S+)', open(os.path.join(D, 'shot2.log')).read()):
    CMP[(int(m[1]), m[2])] = dict(E=float(m[3]), IE=float(m[6]))
def cmperr(z, k):
    return (CMP[(z, k)]['E'] - A[z]['ref']) / A[z]['ref'] * 100
ION = {(int(m[1]), m[2]): float(m[3]) for m in re.finditer(r'ION Z=(\d+) cfg=(\S+) E=(\S+) conv', open(os.path.join(D, 'ion_16000.log')).read())}
HFI = {(int(m[1]), int(m[2])): float(m[3]) for m in re.finditer(r'HF Z=(\d+) N=(\d+) E=(\S+) conv=True', open(os.path.join(D, 'ion_hf.log')).read())}
L0 = {m[1]: float(m[2]) for m in re.finditer(r'ION Z=36 cfg=(\S+) E=(\S+) conv', open(os.path.join(D, 'ionL_r0_16000.log')).read())}
L1 = {m[1]: float(m[2]) for m in re.finditer(r'ION Z=36 cfg=(\S+) E=(\S+) conv', open(os.path.join(D, 'ionL_r1_16000.log')).read())}
AUF = {}
for m in re.finditer(r'ION Z=(\d+) cfg=(\S+) E=(\S+) conv', open(os.path.join(D, 'aufbau_test.log')).read()):
    AUF.setdefault(int(m[1]), {})[m[2]] = float(m[3])
DS = {int(m[1]): dict(E=float(m[2]), Ec=float(m[3]), IE=float(m[4]), exp=float(m[5])) for m in
      re.finditer(r'DSCF Z=(\d+) cfg=\S+ E=(\S+) Ecat=(\S+) IE=(\S+) exp=(\S+)', open(os.path.join(D, 'dscf_4000.log')).read())}

out = []
def mac(name, val): out.append('\\newcommand{\\%s}{%s}' % (name, val))
def p(x, d=1): return '%.*f\\%%' % (d, x)
def ps(x, d=1): return '%+.*f\\%%' % (d, x)
rng = lambda lo, hi: [A[z]['err'] for z in range(lo, hi + 1)]
mac('meanHeKr', p(mean([abs(x) for x in rng(2, 36)])))
mac('meanHeCa', p(mean([abs(x) for x in rng(2, 20)])))
mac('meanScKr', p(mean([abs(x) for x in rng(21, 36)])))
zlo = min(range(2, 37), key=lambda z: A[z]['err']); zhi = max(range(2, 37), key=lambda z: A[z]['err'])
mac('errLo', ps(A[zlo]['err'])); mac('errLoEl', EL[zlo]); mac('errHi', ps(A[zhi]['err'])); mac('errHiEl', EL[zhi])
mac('errMax', p(max(abs(A[zlo]['err']), A[zhi]['err'])))
mac('ieMean', p(mean([abs(A[z]['IE'] - A[z]['exp']) / A[z]['exp'] * 100 for z in range(2, 37)]), 0))
mac('nonConv', ', '.join(EL[z] for z in range(2, 37) if not A[z]['conv']))
mac('meanFour', p(mean([abs(err(D4[z])) for z in range(2, 37)])))
for z in (11, 30, 36): mac('mesh' + EL[z], '%+.2f' % (A[z]['E'] - D4[z]['E']))
mac('basMean', p(mean([abs(cmperr(z, 'basic')) for z in range(2, 37)])))
mac('octMean', p(mean([abs(cmperr(z, 'octet')) for z in range(2, 37)])))
mac('basF', ps(cmperr(9, 'basic'))); mac('basKr', ps(cmperr(36, 'basic')))
mac('basIE', p(mean([abs(CMP[(z, 'basic')]['IE'] - A[z]['exp']) / A[z]['exp'] * 100 for z in range(2, 37)]), 0))
mac('octIEfour', p(mean([abs(CMP[(z, 'octet')]['IE'] - A[z]['exp']) / A[z]['exp'] * 100 for z in range(2, 37)]), 0))
mac('hConstHeCa', p(mean([abs(err(H4[z])) for z in range(2, 21)])))
mac('neuHeCa', p(mean([abs(err(B4[z])) for z in range(2, 21)])))
mac('sepScKr', p(mean([abs(err(B4[z])) for z in range(21, 37)])))
mac('sepKr', ps(err(B4[36])))
mac('radNe', ps(err(R0[10]))); mac('radKr', ps(err(R0[36])))
mac('kRefOld', '%.3f' % REFNOTE[19][0]); mac('kRefHF', '%.6f' % REFNOTE[19][1])
# Kr L-shell tests
for cfg, n, tag in (('2+1', 3, 'A'), ('2+2', 4, 'B'), ('2+8', 10, 'C')):
    ref = HFI[(36, n)]
    mac('krL' + tag + 'neu', ps((L0[cfg] - ref) / ref * 100)); mac('krL' + tag + 'pau', ps((L1[cfg] - ref) / ref * 100))
# DSCF: first Z where |E error| exceeds the experimental IE
first = next(z for z in sorted(DS) if abs(DS[z]['E'] - A[z]['ref']) > DS[z]['exp'] / HA_EV)
mac('dscfFirst', EL[first]); mac('dscfC', '%.2f' % abs(DS[6]['E'] - A[6]['ref'])); mac('dscfCie', '%.2f' % (DS[6]['exp'] / HA_EV))
# results table
rows = []
for z in range(2, 37):
    r = A[z]; star = '' if r['conv'] else '$^*$'; dag = '$^\\dagger$' if z in REFNOTE else ''
    rows.append('%d & %s & $%s$ & $%.3f$ & $%.3f$%s & $%+.1f\\%%$%s & $%.1f$ & $%.2f$ \\\\' % (
        z, EL[z], r['cfg'].replace('+', '{+}'), r['E'], r['ref'], dag, r['err'], star, r['IE'], r['exp']))
out.append('\\newcommand{\\ResultRows}{' + '\n'.join(rows) + '}')
# shell stripping table
srows = []
for z, cfgs in ((18, [('2', 2), ('2+8', 10), ('2+8+8', 18)]), (30, [('2', 2), ('2+8', 10), ('2+8+18', 28), ('2+8+18+2', 30)]), (36, [('2', 2), ('2+8', 10), ('2+8+18', 28), ('2+8+18+8', 36)])):
    for cfg, n in cfgs:
        e, ref = ION[(z, cfg)], HFI[(z, n)]
        srows.append('%s & $%s$ & %d & $%.3f$ & $%.3f$ & $%+.1f\\%%$ \\\\' % (EL[z], cfg.replace('+', '{+}'), n, e, ref, (e - ref) / ref * 100))
out.append('\\newcommand{\\StripRows}{' + '\n'.join(srows) + '}')
# Aufbau table
OBS = {3: '2+1', 11: '2+8+1', 12: '2+8+2', 13: '2+8+3', 19: '2+8+8+1', 20: '2+8+8+2', 21: '2+8+9+2', 30: '2+8+18+2', 31: '2+8+18+3'}
arows = []
for z in sorted(AUF):
    o = AUF[z][OBS[z]]; best = min(AUF[z], key=AUF[z].get)
    alts = '; '.join('$%s$: $%+.2f$' % (c.replace('+', '{+}'), AUF[z][c] - o) for c in AUF[z] if c != OBS[z])
    arows.append('%s & $%s$ & $%s$ & %s & %s \\\\' % (EL[z], OBS[z].replace('+', '{+}'), best.replace('+', '{+}'), 'yes' if best == OBS[z] else 'no', alts))
out.append('\\newcommand{\\AufRows}{' + '\n'.join(arows) + '}')
mac('aufLi', '%.2f' % (AUF[3]['3'] - AUF[3]['2+1'])); mac('aufSc', '%.2f' % (AUF[21]['2+8+8+3'] - AUF[21]['2+8+9+2']))
# shell geometry (geom16k.log, converged mesh): linear count 2r/d per shell (idealised value n)
G = {}
for m in re.finditer(r'GEOM Z=(\d+) s=(\d+) occ=\d+ .*?count=(\S+)( OUTER)?', open(os.path.join(D, 'geom16k.log')).read()):
    G[(int(m[1]), int(m[2]))] = (float(m[3]), bool(m[4]))
for sh in (2, 3, 4):
    v = [c for (z, s), (c, o) in G.items() if s == sh]
    mac('cnt%sMin' % 'xxBCD'[sh], '%.2f' % min(v)); mac('cnt%sMax' % 'xxBCD'[sh], '%.2f' % max(v))
# covering test: the count of a full octet shell when outermost and after one or two electrons are put outside it
for z, sh, nm in ((10, 2, 'NeTwo'), (11, 2, 'NaTwo'), (12, 2, 'MgTwo'), (36, 2, 'KrTwo'), (19, 3, 'KThree'), (20, 3, 'CaThree')):
    mac('cnt' + nm, '%.2f' % G[(z, sh)][0])
GW = {}
for m in re.finditer(r'GEOM Z=(\d+) s=(\d+) occ=\d+ a=\S+ b=(\S+)(?: r99=(\S+))?', open(os.path.join(D, 'geom16k.log')).read()):
    GW[(int(m[1]), int(m[2]))] = (float(m[3]), m[4] and float(m[4]))
# effective scaling of the octet of shell 2 (fixed occupancy 8, buried from Na on): d*Zeff and r*Zeff, Zeff = Z - 2
GD = {}
for m in re.finditer(r'GEOM Z=(\d+) s=2 occ=8 a=\S+ b=\S+ d=(\S+) r=(\S+)', open(os.path.join(D, 'geom16k.log')).read()):
    GD[int(m[1])] = (float(m[2]), float(m[3]))
for z, nm in ((11, 'Na'), (36, 'Kr')):
    mac('dZe' + nm, '%.1f' % (GD[z][0] * (z - 2))); mac('rZe' + nm, '%.1f' % (GD[z][1] * (z - 2)))
import math
zs = sorted(GD); lx = [math.log(z - 2) for z in zs]
def slope(ly): mx, my = sum(lx) / len(lx), sum(ly) / len(ly); return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
mac('expD', '%.1f' % slope([math.log(GD[z][0]) for z in zs])); mac('expR', '%.1f' % slope([math.log(GD[z][1]) for z in zs]))
mac('expC', '%.1f' % slope([math.log(2 * GD[z][1] / GD[z][0]) for z in zs]))
mac('rArOuter', '%.2f' % GW[(18, 3)][1]); mac('bKThree', '%.2f' % GW[(19, 3)][0])
mac('cntArThree', '%.2f' % G[(18, 3)][0]); mac('cntZnThree', '%.2f' % G[(30, 3)][0]); mac('cntKrThree', '%.2f' % G[(36, 3)][0])
# psi ~ 1/r test (psi4k.log): over the interior 80% of each shell, P = charge per unit radius = psi^2 r^2 (spherical
# average), PoverZ2 = mean P/(Z/2), slope = least-squares d log psi / d log r (the law psi ~ 1/r: PoverZ2 = 1, slope = -1)
PS = []
for m in re.finditer(r'GEOM Z=(\d+) s=(\d+) occ=\d+ .*?PoverZ2=(\S+) Pcv=(\S+) slope=(\S+)( OUTER)?', open(os.path.join(D, 'psi4k.log')).read()):
    PS.append(dict(z=int(m[1]), s=int(m[2]), P=float(m[3]), cv=float(m[4]), sl=float(m[5]), outer=bool(m[6])))
f1 = [q for q in PS if q['s'] == 1 and q['z'] >= 10]
mac('psiOneSlLo', '%.2f' % min(q['sl'] for q in f1)); mac('psiOneSlHi', '%.2f' % max(q['sl'] for q in f1))
mac('psiOnePLo', '%.1f' % min(q['P'] for q in f1)); mac('psiOnePHi', '%.1f' % max(q['P'] for q in f1))
inn = [q for q in PS if not q['outer'] and q['s'] > 1]
mac('psiInN', '%d' % len(inn)); mac('psiInSl', '%.1f' % mean([q['sl'] for q in inn]))
mac('psiInSlLo', '%.1f' % min(q['sl'] for q in inn)); mac('psiInSlHi', '%.1f' % max(q['sl'] for q in inn))
mac('psiInPLo', '%.1f' % min(q['P'] for q in inn)); mac('psiInPHi', '%.1f' % max(q['P'] for q in inn))
mac('psiOutSl', '%.1f' % mean([q['sl'] for q in PS if q['outer'] and q['z'] > 2]))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pt_octet_numbers.tex'), 'w').write('% GENERATED by pt_octet_numbers.py -- do not edit\n' + '\n'.join(out) + '\n')
print('\n'.join(l for l in out if not l.startswith('\\newcommand{\\ResultRows') and not l.startswith('\\newcommand{\\StripRows') and not l.startswith('\\newcommand{\\AufRows')))
