"""BASIS LADDER, second rung: aug-cc-pVQZ on the ten LIGHT diatomics, so the TZ->QZ shift is measured on more
than the three molecules of x2_curves_qz.py.  Grids, R_e guesses and spins are copied VERBATIM from the TZ drivers
(xy_curves.py for the hydrides and CO/CN, x2_curves.py for Li2 and C2) so the only difference from the scored TZ
curves is the basis.  Second-row molecules are not here: at QZ they reach ~180 basis functions and belong to an
overnight run, not this one.
C2 is multireference and is carried only because its TZ row is; its shift is a diagnostic, not a test.
usage: python3 qz_light.py"""
import numpy as np
from pyscf import gto, scf, cc
B = 'aug-cc-pvqz'
#        atoms             R_e guess (bohr)  mol-spin     -- copied from the TZ drivers
SYS = [('LiH', 'Li','H', 3.015, 0), ('BH',  'B', 'H', 2.329, 0), ('CH',  'C','H', 2.116, 1),
       ('NH',  'N', 'H', 1.958, 2), ('OH',  'O', 'H', 1.832, 1), ('HF',  'F','H', 1.733, 0),
       ('CO',  'C', 'O', 2.132, 0), ('CN',  'C', 'N', 2.214, 1),
       ('Li2', 'Li','Li',5.051, 0), ('C2',  'C', 'C', 2.348, 0)]
for name, a1, a2, re0, sm in SYS:
    try:
        Rs = np.linspace(0.72*re0, 1.55*re0, 15); out = []; t1s = []
        for R in Rs:
            mm = gto.M(atom='%s 0 0 0; %s 0 0 %.6f' % (a1, a2, R), unit='Bohr', basis=B, spin=sm, verbose=0)
            mf = (scf.UHF(mm) if sm else scf.RHF(mm)).run()
            c = (cc.UCCSD(mf) if sm else cc.CCSD(mf)).run()
            e = c.e_tot + c.ccsd_t()
            try:                                     # UCCSD returns t1 as (t1a, t1b): norm over both spins
                tt = c.t1 if isinstance(c.t1, (tuple, list)) else (c.t1,)
                t1 = float(np.sqrt(sum(float(np.sum(x*x)) for x in tt) / sum(mm.nelec)))
            except Exception: t1 = float('nan')
            out.append((R, e)); t1s.append(t1)
            print('%-4s R %8.4f  E %14.8f  nbf %d' % (name, R, e, mm.nao), flush=True)
        i = int(np.argmin([o[1] for o in out]))
        print('MINIDX %s %d of %d  T1 %.4f  kinks %d' % (name, i, len(out), t1s[i],
              int(sum(1 for k in range(1, len(out)-1)
                      if out[k][1] < out[k-1][1] and out[k-1][1] > out[k-2][1]))), flush=True)
        print('CURVE %s %s' % (name, ' '.join('%.6f,%.8f' % t for t in out)), flush=True)
    except Exception as ex:
        print('%-4s FAILED %s: %s' % (name, type(ex).__name__, str(ex)[:150]), flush=True)
