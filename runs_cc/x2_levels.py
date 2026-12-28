"""THE X2 SERIES AGAINST MEASUREMENT, not against another calculation.
Scores stdQM (CCSD(T)/aug-cc-pVTZ curves from x2_curves.py) on the SHAPE of the curve -- the fundamental, the
overtone, the anharmonicity and B_0 -- through the same Numerov nuclear solver used for H2 (h2_levels.py, floor
measured at -0.09 % on the RKR curve).  Depths are deliberately NOT scored: a measured D_e does not exist, only a
D_0 plus a computed ZPE.

REFERENCE CONSTANTS: Huber-Herzberg via the NIST WebBook, fetched and quoted verbatim 2026-12-28 (ground X state).
Same two-term Dunham recipe as the H2 work: fundamental = we - 2wexe, overtone = 2we - 6wexe, anharm = 2wexe,
B_0 = Be - ae/2.  These are FITS TO MEASURED LINES -- one remove from an instrument, which is the best available.
PROVENANCE FLAGS from the pages themselves: O2's Be is printed as [1.4376766] and N2's De as [5.76E-6]; in this
compilation a value printed ENCLOSED in brackets is not purely experimental (distinct from the [n] footnote links).  C2 is MULTIREFERENCE, so its single-reference
CCSD(T) curve is unreliable and its row is a diagnostic, not a test.  O2's ground state is a TRIPLET.
usage: python3 x2_levels.py"""
import re, sys, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location('h2l', '/Users/cgjoh/Development/H2O/runs_cc/h2_levels.py')
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
AMU = 1822.888486
#       we        wexe     Be          ae        atomic mass (the isotope the constants are for)
REF = {'H2':  (4401.21,  121.34,  60.853,    3.062,    1.0078250319),
       'Li2': ( 351.43,    2.610,  0.67264,  0.00704,  7.0160034),
       'Na2': ( 159.1245,   0.72547, 0.154707, 0.0008736, 22.9897697),
       'C2':  (1854.71,   13.340,  1.81984,  0.01765, 12.0000000),
       'N2':  (2358.57,   14.324,  1.998241, 0.017318,14.0030740),
       'O2':  (1580.193,  11.981,  1.4376766,0.01593, 15.9949146),
       'F2':  ( 916.64,   11.236,  0.89019,  0.013847,18.9984032),
       'B2':  (1051.3,     9.35,   1.212,    0.014,   11.0093054),
       'Si2': ( 510.98,    2.02,   0.2390,   0.00135, 27.9769265),
       'P2':  ( 780.77,    2.835,  0.30362,  0.00149, 30.9737615),
       'S2':  ( 725.65,    2.844,  0.29547,  0.001570,31.9720707),
       'Cl2': ( 559.72,    2.675,  0.24399,  0.00149, 34.96885268)}
# ---- heteronuclear, Huber & Herzberg via the NIST WebBook (fetched 2026-12-28; URLs in the paper's bibliography).
# Masses are of the isotopologue the page names.  B_e VALUE-BRACKETS, which in this compilation mark a value that is
# not purely experimental, occur for NO only (both of its rows) -- NO's B_0 reference is therefore NOT purely
# experimental and the row is flagged, not quietly scored.
REF.update({
  'LiH': (1405.65,  23.20,   7.5131,   0.2132,   7.0160034,  1.0078250319),   # 7LiH
  'BH':  (2366.90,  49.395, 12.021,    0.412,   11.0093054,  1.0078250319),   # 11B1H
  'CH':  (2858.5,   63.02,  14.457,    0.534,   12.0,        1.0078250319),   # 12C1H, 2Pi_r
  'NH':  (3282.27,  78.35,  16.6993,   0.6490,  14.0030740,  1.0078250319),   # 14NH, 3Sigma-
  'OH':  (3737.761, 84.8813,18.9108,   0.7242,  15.9949146,  1.0078250319),   # 16O1H, 2Pi_i
  'HF':  (4138.32,  89.88,  20.9557,   0.798,   18.9984032,  1.0078250319),   # H19F
  'HCl': (2990.9463,52.8186,10.593416, 0.307181,34.96885268, 1.0078250319),   # H35Cl
  'CO':  (2169.81358,13.28831,1.93128087,0.01750441, 12.0,   15.9949146), # 12C16O
  'NO':  (1904.204, 14.075,  1.67195,  0.0171,  14.0030740,  15.9949146), # 14N16O, Te=0 row; Be BRACKETED
  'CN':  (2068.59,  13.087,  1.89974,  0.017369,12.0,        14.0030740), # 12C14N, 2Sigma+
  'SiO': (1241.557,  5.966,  0.7267512,0.0050377,27.9769265, 15.9949146), # 28Si16O
  'CS':  (1285.08,   6.46,   0.8200462,0.0059224,12.0,       31.9720707)})# 12C32S

# Be2 has NO constants in the compilation: its X row reads 'Theoretical calculations give no evidence for a
# bound ground state' (Bender & Davidson 1967, data cutoff April 1976).  The molecule IS bound and was measured
# in 2009.  So there is no reference to score against, and the entry is a THEORY claim experiment overturned.
NOTE = {'C2': 'MULTIREFERENCE -- diagnostic only', 'O2': 'triplet; Be is bracketed in the source',
        'N2': 'De bracketed in the source', 'H2': 'CONTROL ROW ONLY', 'Li2': '', 'Na2': '', 'F2': '',
        'B2': 'triplet', 'Si2': 'triplet', 'P2': '', 'S2': 'triplet; De bracketed in source',
        'Cl2': 'we carries two footnotes; Dunham Y10 = 559.7507'}
NOTE.update({
  'LiH': '', 'BH': '', 'HF': '', 'HCl': 'footnote gives alternative we 2991.0904, Be 10.593553',
  'CO': '', 'SiO': '', 'CS': 'Be cell carries an undefined printed token "$I"',
  'CH': 'open shell 2Pi_r; single-reference treatment approximate',
  'NH': 'open shell 3Sigma-', 'OH': 'open shell 2Pi_i; constants not split by spin-orbit component',
  'CN': 'open shell 2Sigma+; source gamma_e noted on the page as a probable misprint',
  'NO': 'open shell 2Pi_r, SPIN-ORBIT SPLIT (two rows, Te 0 and 119.82); Be and De PRINTED IN BRACKETS'})

# ---- THE WIDER SET: 28 more diatomics, Huber & Herzberg via the NIST WebBook, fetched verbatim 2026-12-28.
# Masses are taken from pyscf's COMMON_ISOTOPE_MASSES, which are the isotopes the WebBook pages name
# (9Be, 11B, 12C, 14N, 16O, 19F, 23Na, 24Mg, 27Al, 28Si, 31P, 32S, 35Cl, 1H) -- not retyped here.
# FOUR of the 28 are NOT entered, each for a stated reason, and are listed in QUAR_WIDE below.
from pyscf.data.elements import COMMON_ISOTOPE_MASSES as _CIM, NUC as _NUC
M = {s: _CIM[_NUC[s]] for s in ('H','Li','Be','B','C','N','O','F','Na','Mg','Al','Si','P','S','Cl')}
REF.update({
  'BeH': (2060.78,  36.31,   10.3164,    0.3030,     M['Be'], M['H']),
  'AlH': (1682.56,  29.09,    6.3907,    0.1858,     M['Al'], M['H']),
  'SiH': (2041.80,  35.51,    7.4996,    0.2190,     M['Si'], M['H']),
  'PH':  (2365.2,   44.5,     8.5371,    0.2514,     M['P'],  M['H']),
  'NaH': (1172.2,   19.72,    4.9012,    0.1353,     M['Na'], M['H']),
  'MgH': (1495.20,  31.889,   5.8257,    0.1859,     M['Mg'], M['H']),
  'BO':  (1885.69,  11.81,    1.7820,    0.0166,     M['B'],  M['O']),
  'BF':  (1402.13,  11.84,    1.507235,  0.0198,     M['B'],  M['F']),
  'CF':  (1308.1,   11.10,    1.4172,    0.01840,    M['C'],  M['F']),
  'NF':  (1141.37,   8.99,    1.20568,   0.01492,    M['N'],  M['F']),
  'AlF': ( 802.26,   4.77,    0.5524798, 0.0049841,  M['Al'], M['F']),
  'ClF': ( 786.15,   6.161,   0.5164788, 0.0043577,  M['Cl'], M['F']),
  'LiF': ( 910.34,   7.929,   1.3452576, 0.0202868,  M['Li'], M['F']),
  'LiCl':( 643.31,   4.501,   0.70652224,0.00800961, M['Li'], M['Cl']),
  'NaF': ( 536.0,    3.4,     0.43690127,0.00455869, M['Na'], M['F']),
  'NaCl':( 366.0,    2.05,    0.21806309,0.00162482, M['Na'], M['Cl']),
  'MgO': ( 785.06,   5.18,    0.5743,    0.0050,     M['Mg'], M['O']),
  'AlCl':( 481.3,    1.95,    0.24393012,0.00161113, M['Al'], M['Cl']),
  'PN':  (1337.24,   6.983,   0.7864854, 0.0055364,  M['P'],  M['N']),
  'SO':  (1149.22,   5.63,    0.7208171, 0.0057367,  M['S'],  M['O']),
  'CP':  (1239.67,   6.86,    0.7986,    0.00597,    M['C'],  M['P']),
  'PO':  (1233.34,   6.56,    0.7337,    0.0055,     M['P'],  M['O']),
  'SiN': (1151.36,   6.47,    0.7311,    0.00565,    M['Si'], M['N'])})
NOTE.update({
  'BeH': 'we derived from pure vibronic energy separations on a convention the footnote says differs from the '
         'table\'s own; r_e from ESR in an Ar matrix at 4 K',
  'AlH': '', 'SiH': 'open shell 2Pi_r; we and Be recalculated from v=0,1,2',
  'PH':  'open shell 3Sigma-; we and wexe DEDUCED FROM ISOTOPE RELATIONS, not measured for this isotopologue',
  'NaH': '', 'MgH': 'open shell 2Sigma+; r_e from ESR in an Ar matrix at 4 K',
  'BO':  'open shell 2Sigma+; footnote records slightly different constants in a second source',
  'BF':  'Be PRINTED IN BRACKETS [1.507235], no footnote: not purely experimental',
  'CF':  'open shell 2Pi_r', 'NF': '',
  'AlF': '', 'ClF': 'we and wexe recalculated (1975) from 1951 infrared data',
  'LiF': 'we, wexe from the infrared; footnote gives 910.25 / 8.10 from the microwave instead',
  'LiCl':'we, wexe obtained FROM THE ROTATIONAL CONSTANTS by Dunham theory; isotopic IR gives 641.1 / 4.2',
  'NaF': 'we, wexe from the infrared spectrum',
  'NaCl':'wexe printed as (2.05); the footnote gives 364.60 / 1.76 from Dunham on the microwave data, i.e. the '
         'reference anharmonicity is uncertain by 17 per cent',
  'MgO': '', 'AlCl': 'Be corrected in a footnote to 0.24394229',
  'PN':  '', 'SO': 'open shell 3Sigma-; we from one source, Ar-matrix IR fundamental 1136.7',
  'CP':  'open shell 2Sigma+', 'PO': 'open shell 2Pi_r', 'SiN': 'open shell 2Sigma+'})
# NOT ENTERED -- no row is scored for these, and the reason is the result:
QUAR_WIDE = {
  'SiS': 'the compilation carries NO constants for it: the page reads "No reference data available"',
  'SF':  'no we, no wexe, no alpha_e on either spin-orbit line; only Be, and that printed in brackets',
  'NS':  'the lowest-lying row carries no vibrational constants at all; they belong to the row at Te = 221.5',
  'SH':  'we, wexe and alpha_e are taken FROM SD, the deuteride, by an isotope relation that presupposes the '
         'very Born-Oppenheimer curve under test: scoring it would be circular',
  'OF':  'we printed in brackets [1028.7] from a MATRIX infrared measurement whose own footnote suggests 1050 '
         'in the gas phase, and wexe, Be and r_e footnoted "Theoretical calculations"'}

curves = {}
import os
lines = []
import sys
_files = sys.argv[1:] or ['x2_curves.out', 'x2_extend.out']
for fn in _files:
    if os.path.exists(fn): lines += open(fn).readlines()
T1 = {}
for ln in lines:
    if ln.startswith('T1DIAG '): T1[ln.split()[1]] = float(ln.split()[2])
for ln in lines:
    if ln.startswith('CURVE '):
        p = ln.split(); nm = p[1]
        d = np.array([[float(x) for x in t.split(',')] for t in p[2:]])
        curves[nm] = (d[:, 0], d[:, 1])
print('%-5s %-14s %12s %12s %9s   %s' % ('mol', 'quantity', 'stdQM', 'measured', 'error', 'note'))
for nm, (Rs, E) in curves.items():
    if nm not in REF: continue
    e = REF[nm]; we, wx, Be, ae = e[:4]
    m1 = e[4]; m2 = e[5] if len(e) > 5 else e[4]      # homonuclear: m2 = m1, so mu = m/2 as before
    mu = m1*m2/(m1+m2) * AMU
    ref = dict(fundamental=we-2*wx, overtone=2*we-6*wx, anharmonicity=2*wx, B_0=Be-ae/2)
    # Morse fitted to THIS molecule's own points -- hard-coding H2's a=1.04 voided the first run (H2 control
    # came out -6.7 % where the proper curve gives +0.12 %).  De, a, Re all come from the curve itself.
    from scipy.optimize import curve_fit
    V0 = E - E.min()
    f = lambda R, De, a, Re: De*(1-np.exp(-a*(R-Re)))**2
    Re0 = float(Rs[np.argmin(E)])
    (De_f, a_f, Re_f), _ = curve_fit(f, Rs, V0, p0=[float(V0.max()), 1.0, Re0], maxfev=40000)
    rms = float(np.sqrt(np.mean((f(Rs, De_f, a_f, Re_f)-V0)**2)))
    Rp, Vp = L.pad_curve(Rs, V0, pin=0.20, pout=1.00, a=a_f, De=De_f, Re=Re_f)
    print('   [Morse fit: De %.5f Ha  a %.4f  Re %.4f bohr  rms %.6f Ha]' % (De_f, a_f, Re_f, rms))
    g = L.levels(Rp, Vp, nmax=2, mu=mu) * L.CM; b0 = L.Bv(Rp, Vp, mu=mu)
    got = dict(fundamental=g[1]-g[0], overtone=g[2]-g[0],
               anharmonicity=(g[1]-g[0])-(g[2]-g[1]), B_0=b0)
    print('FIT %s %.6f %.6f %.6f %.8f' % (nm, De_f, a_f, Re_f, rms))
    for q in ('fundamental', 'overtone', 'anharmonicity', 'B_0'):
        print('ROW %s %s %.6f %.6f %.4f' % (nm, q, got[q], ref[q], 100*(got[q]/ref[q]-1)))
    for i, q in enumerate(('fundamental', 'overtone', 'anharmonicity', 'B_0')):
        print('%-5s %-14s %12.3f %12.3f %+8.2f %%   %s'
              % (nm if i == 0 else '', q, got[q], ref[q], 100*(got[q]/ref[q]-1),
                 (NOTE.get(nm,'') + ('  T1 %.4f' % T1[nm] if nm in T1 else '')) if i == 0 else ''))
    print()
