"""Generate the paper's LaTeX tables FROM the scorer's own output, so no number is ever transcribed by hand.
Reads score_cc.txt / score_hf.txt / score_qz.txt (ROW and FIT lines emitted by x2_levels.py) and writes
../tables/*.tex.  Molecules whose pipeline failed are placed in a separate quarantine table with the reason.
usage: python3 make_tables.py"""
import os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tables')
os.makedirs(D, exist_ok=True)

def load(tag):
    rows, fit = {}, {}
    fn = 'score_%s.txt' % tag
    if not os.path.exists(fn): return rows, fit
    for ln in open(fn):
        f = ln.split()
        if not f: continue
        if f[0] == 'ROW': rows.setdefault(f[1], {})[f[2]] = (float(f[3]), float(f[4]), float(f[5]))
        elif f[0] == 'FIT': fit[f[1]] = tuple(map(float, f[2:6]))
    return rows, fit

CC, FITCC = load('cc'); HFc, _ = load('hf'); QZ, _ = load('qz')
QZL, _ = load('qz_light'); QZ.update(QZL)      # the ten-molecule aug-cc-pVQZ ladder, merged into the three homonuclear ones
WI, FITWI = load('wide'); HFw, _ = load('hf_wide'); FR, _ = load('frozen')
CC.update(WI); FITCC.update(FITWI); HFc.update(HFw)      # one dict: the wider set is scored identically
T1 = {}                      # the diagnostic is emitted by the curve drivers, not by the scorer
for fn in ('x2_curves.out', 'x2_extend.out', 'xy_curves.out', 'wide_curves.out', 'hf_wide.out'):
    if not os.path.exists(fn): continue
    for ln in open(fn):
        f = ln.split()
        if f and f[0] == 'T1DIAG' and len(f) > 2:
            try: T1[f[1]] = float(f[2])
            except ValueError: pass
        elif f and f[0] == 'MINIDX' and 'T1' in f:          # wide_curves prints it inline
            try: T1[f[1]] = float(f[f.index('T1') + 1])
            except (ValueError, IndexError): pass
NEL = dict(H2=2, Li2=6, Be2=8, B2=10, C2=12, N2=14, O2=16, F2=18, Na2=22, Si2=28, P2=30, S2=32, Cl2=34,
           LiH=4, BH=6, CH=7, NH=8, OH=9, HF=10, HCl=18, CO=14, NO=15, CN=13, SiO=22, CS=22,
           BeH=5, AlH=14, SiH=15, PH=16, NaH=12, MgH=13, BO=13, BF=14, CF=15, NF=16, AlF=22, ClF=26,
           LiF=12, LiCl=20, NaF=20, NaCl=28, MgO=20, AlCl=30, PN=22, SO=24, CP=21, PO=23, SiN=21)
TEX = dict(H2='H$_2$', Li2='Li$_2$', B2='B$_2$', C2='C$_2$', N2='N$_2$', O2='O$_2$', F2='F$_2$', Na2='Na$_2$',
           Si2='Si$_2$', P2='P$_2$', S2='S$_2$', Cl2='Cl$_2$', LiH='LiH', BH='BH', CH='CH', NH='NH', OH='OH',
           HF='HF', HCl='HCl', CO='CO', NO='NO', CN='CN', SiO='SiO', CS='CS',
           BeH='BeH', AlH='AlH', SiH='SiH', PH='PH', NaH='NaH', MgH='MgH', BO='BO', BF='BF', CF='CF',
           NF='NF', AlF='AlF', ClF='ClF', LiF='LiF', LiCl='LiCl', NaF='NaF', NaCl='NaCl', MgO='MgO',
           AlCl='AlCl', PN='PN', SO='SO', CP='CP', PO='PO', SiN='SiN')
# Quarantined by an explicit, stated test -- not by having a large error.
# NOTE: an overtone below twice the fundamental is the NORMAL case -- it equals $-2\\omega_ex_e$ for any
# anharmonic well -- so it is not a test of anything.  An earlier draft used it as one; that was wrong.
QUAR = {'Si2': 'computed anharmonicity $227.8$~cm$^{-1}$ against a reference $4.04$, i.e.\\ half the computed '
               'fundamental itself: the fitted curve is not a bound anharmonic well at this resolution',
        'B2':  'curve turns downhill after turning uphill: unrestricted solution jumped state',
        'Na2': 'fundamental 158~cm$^{-1}$ on a 0.0496~Ha well; fit residual 1.5\\,\\% of the depth'}
# Quarantined on the REFERENCE side: the computed curve is fine, the compilation is not.
QUAR_REF = {
  'SiS': 'the compilation carries no constants at all: the page reads ``No reference data available\'\'',
  'SF':  'no $\\omega_e$, no $\\omega_ex_e$, no $\\alpha_e$ on either spin--orbit line; only $B_e$, bracketed',
  'NS':  'the lowest-lying row carries no vibrational constants; they belong to the row at $T_e=221.5$',
  'OF':  '$\\omega_e$ bracketed, from a matrix infrared measurement whose own footnote suggests $1050$ in the '
         'gas phase, and $\\omega_ex_e$, $B_e$, $r_e$ footnoted ``Theoretical calculations\'\'',
  'SH':  '$\\omega_e$, $\\omega_ex_e$, $\\alpha_e$ taken from SD, the deuteride, by an isotope relation that '
         'assumes the very curve under test'}
WIDE = ['BeH','AlH','SiH','PH','NaH','MgH','BO','BF','CF','NF','AlF','ClF','LiF','LiCl','NaF','NaCl',
        'MgO','AlCl','PN','SO','CP','PO','SiN']
ORD = ['H2','LiH','Li2','BH','CH','NH','OH','HF','C2','CN','CO','N2','NO','O2','HCl','F2','SiO','CS','P2','S2','Cl2']

def pct(v): return ('$%+.2f$' % v) if v is not None else '---'
L = []
L.append(r'\begin{tabular}{lrrrrrr}')
L.append(r'\toprule')
L.append(r' & & & \multicolumn{2}{c}{fundamental (\%)} & \multicolumn{2}{c}{$B_0$ (\%)} \\')
L.append(r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}')
L.append(r'molecule & $e^-$ & $T_1$ & CCSD(T) & HF & CCSD(T) & HF \\')
L.append(r'\midrule')
for m in ORD:
    if m not in CC: continue
    c, h = CC.get(m, {}), HFc.get(m, {})
    t = T1.get(m)
    L.append('%s & %d & %s & %s & %s & %s & %s \\\\' % (
        TEX.get(m, m), NEL.get(m, 0), ('%.4f' % t) if t == t and t is not None else '---',
        pct(c['fundamental'][2]), pct(h['fundamental'][2]) if h else None,
        pct(c['B_0'][2]),         pct(h['B_0'][2]) if h else None))
L.append(r'\bottomrule')
L.append(r'\end{tabular}')
open(os.path.join(D, 'results_main.tex'), 'w').write('\n'.join(L) + '\n')

Q = [r'\begin{tabular}{lp{10.4cm}}', r'\toprule', r'molecule & reason the row is not reported as a result \\', r'\midrule']
for m, why in QUAR.items(): Q.append('%s & %s \\\\' % (TEX.get(m, m), why))
Q.append('Be$_2$ & no reference constants exist: the compilation prints a 1967 prediction of no bound state \\\\')
Q += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(D, 'quarantine.tex'), 'w').write('\n'.join(Q) + '\n')

if QZ:
    Z = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
         r' & \multicolumn{3}{c}{fundamental (\%)} & \multicolumn{3}{c}{$B_0$ (\%)} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'molecule & TZ & QZ & shift & TZ & QZ & shift \\', r'\midrule']
    for m in ('H2', 'LiH', 'BH', 'CH', 'NH', 'OH', 'HF', 'CO', 'CN', 'N2', 'Li2', 'C2', 'F2'):
        if m not in QZ: continue
        a, b = CC[m], QZ[m]
        Z.append('%s & %s & %s & $%+.2f$ & %s & %s & $%+.2f$ \\\\' % (
            TEX[m], pct(a['fundamental'][2]), pct(b['fundamental'][2]),
            b['fundamental'][2]-a['fundamental'][2],
            pct(a['B_0'][2]), pct(b['B_0'][2]), b['B_0'][2]-a['B_0'][2]))
    Z += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(D, 'ladder.tex'), 'w').write('\n'.join(Z) + '\n')

F = [r'\begin{tabular}{lrrrr}', r'\toprule',
     r'molecule & $D_e$ (Ha) & $a$ (bohr$^{-1}$) & $R_e$ (bohr) & residual (Ha) \\', r'\midrule']
for m in ORD:
    if m in FITCC: F.append('%s & %.5f & %.4f & %.4f & %.6f \\\\' % ((TEX.get(m, m),) + FITCC[m]))
F += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(D, 'fits.tex'), 'w').write('\n'.join(F) + '\n')
print('wrote results_main, quarantine, fits%s' % (', ladder' if QZ else ' (ladder pending)'))
print('scored molecules: CCSD(T) %d, HF %d, QZ %d' % (len(CC), len(HFc), len(QZ)))

# ---------------------------------------------------------------- the wider set, same pipeline
W = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
     r' & & & \multicolumn{2}{c}{fundamental (\%)} & \multicolumn{2}{c}{$B_0$ (\%)} \\',
     r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
     r'molecule & $e^-$ & $T_1$ & CCSD(T) & HF & CCSD(T) & HF \\', r'\midrule']
for m in WIDE:
    if m not in CC: continue
    c, h, t = CC[m], HFc.get(m, {}), T1.get(m)
    W.append('%s & %d & %s & %s & %s & %s & %s \\\\' % (
        TEX.get(m, m), NEL.get(m, 0), ('%.4f' % t) if t == t and t is not None else '---',
        pct(c['fundamental'][2]), pct(h['fundamental'][2]) if h else None,
        pct(c['B_0'][2]),         pct(h['B_0'][2]) if h else None))
W += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(D, 'results_wide.tex'), 'w').write('\n'.join(W) + '\n')

# ---------------------------------------------------------------- quarantined on the reference side
R = [r'\begin{tabular}{lp{10.4cm}}', r'\toprule',
     r'molecule & what the compilation does not supply \\', r'\midrule']
for m, why in QUAR_REF.items(): R.append('%s & %s \\\\' % (TEX.get(m, m), why))
R += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(D, 'quarantine_ref.tex'), 'w').write('\n'.join(R) + '\n')

# ---------------------------------------------------------------- frozen-core apparatus ladder
if FR:
    K = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
         r' & \multicolumn{3}{c}{fundamental (\%)} & \multicolumn{3}{c}{$B_0$ (\%)} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'molecule & all-electron & frozen core & shift & all-electron & frozen core & shift \\', r'\midrule']
    for m in ('P2', 'S2', 'Cl2', 'HCl', 'SiO', 'CS'):
        if m not in FR: continue
        a, b = CC[m], FR[m]
        K.append('%s & %s & %s & $%+.2f$ & %s & %s & $%+.2f$ \\\\' % (
            TEX[m], pct(a['fundamental'][2]), pct(b['fundamental'][2]), b['fundamental'][2]-a['fundamental'][2],
            pct(a['B_0'][2]), pct(b['B_0'][2]), b['B_0'][2]-a['B_0'][2]))
    K += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(D, 'frozen.tex'), 'w').write('\n'.join(K) + '\n')

# ---------------------------------------------------------------- atoms: first ionization energies
AT = []
if os.path.exists('score_atoms.txt'):
    cur, dat = None, {}
    for ln in open('score_atoms.txt'):
        if ln.startswith('==='): cur = ln.split()[1]
        f = ln.split()
        if len(f) >= 6 and f[0][0].isupper() and cur:
            try: dat.setdefault(f[0], {})[cur] = (float(f[1]), float(f[3]), float(f[5]), 'theory' in ln)
            except ValueError: pass
    AT = [r'\begin{tabular}{lrrrrr}', r'\toprule',
          r' & measured & \multicolumn{2}{c}{CCSD(T) (\%)} & \multicolumn{2}{c}{HF (\%)} \\',
          r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
          r'atom & IE (eV) & TZ & QZ & TZ & QZ \\', r'\midrule']
    order = ['H','He','Li','Be','B','C','N','O','F','Ne','Na','Mg','Al','Si','P','S','Cl','Ar']
    for a in order:
        if a not in dat or len(dat[a]) < 2: continue
        tz, qz = dat[a]['aug-cc-pvtz'], dat[a]['aug-cc-pvqz']
        AT.append('%s%s & %.6f & $%+.2f$ & $%+.2f$ & $%+.2f$ & $%+.2f$ \\\\' % (
            a, r'$^{\dagger}$' if tz[3] else '', tz[0], tz[1], qz[1], tz[2], qz[2]))
    AT += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(D, 'atoms.tex'), 'w').write('\n'.join(AT) + '\n')

# ---------------------------------------------------------------- summary statistics, both columns
def stats(d, q, keys):
    v = [d[m][q][2] for m in keys if m in d and q in d[m]]
    n = len(v); mx = max(v, key=abs)
    who = [m for m in keys if m in d and q in d[m] and d[m][q][2] == mx][0]
    return (n, sum(v)/n, sum(abs(x) for x in v)/n, mx, who,
            sum(1 for x in v if abs(x) < 0.5), sum(1 for x in v if abs(x) < 1),
            sum(1 for x in v if abs(x) < 2), sum(1 for x in v if abs(x) < 5))
# H2 is the control row; C2 is reported but NOT counted, being multireference and so a diagnostic of the
# single-reference treatment rather than a test of it.  Both exclusions are stated, not silent.
KEYS = [m for m in ORD + WIDE if m not in ('H2', 'C2') and m in CC and m not in QUAR]
S = [r'\begin{tabular}{llrrrlrrrr}', r'\toprule',
     r'column & quantity & $n$ & signed & MAE & max (molecule) & $<0.5$ & $<1$ & $<2$ & $<5$ \\', r'\midrule']
for lab, d in (('CCSD(T)', CC), ('HF', HFc)):
    for q, qn in (('fundamental', 'fundamental'), ('B_0', '$B_0$')):
        n, sm, mae, mx, who, a, b, c, e = stats(d, q, KEYS)
        S.append('%s & %s & %d & $%+.2f$ & $%.2f$ & $%+.2f$ (%s) & %d & %d & %d & %d \\\\'
                 % (lab, qn, n, sm, mae, mx, TEX.get(who, who), a, b, c, e))
S += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(D, 'summary.tex'), 'w').write('\n'.join(S) + '\n')
print('wrote results_wide, quarantine_ref, atoms, summary%s' % (', frozen' if FR else ''))
print('scored in the summary: %d molecules' % len(KEYS))
