"""HETERONUCLEAR diatomics, to widen the sample across bond types.
SUBJECT: computable stdQM (CCSD(T)/aug-cc-pVTZ, minutes per molecule) scored against MEASUREMENT.
No atomic limits are computed: only the SHAPE of the curve is scored (fundamental, overtone, anharmonicity, B_0),
because no measured D_e exists for any of these -- only D_0 plus a computed ZPE.
FLAG: CH, OH, NO and CN have orbitally degenerate or open-shell ground states (2Pi / 2Sigma+); an unrestricted
single-reference treatment of those is approximate and their rows are reported with that flag, not as clean tests.
usage: python3 xy_curves.py"""
import numpy as np
from pyscf import gto, scf, cc
B = 'aug-cc-pvtz'
#        atoms          R_e guess (bohr)  mol-spin
SYS = [('LiH', 'Li','H', 3.015, 0), ('BH',  'B', 'H', 2.329, 0), ('CH',  'C','H', 2.116, 1),
       ('NH',  'N', 'H', 1.958, 2), ('OH',  'O', 'H', 1.832, 1), ('HF',  'F','H', 1.733, 0),
       ('HCl', 'Cl','H', 2.409, 0), ('CO',  'C', 'O', 2.132, 0), ('NO',  'N','O', 2.175, 1),
       ('CN',  'C', 'N', 2.214, 1), ('SiO', 'Si','O', 2.853, 0), ('CS',  'C','S', 2.900, 0)]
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
            print('%-4s R %8.4f  E %14.8f  T1 %.4f' % (name, R, e, t1), flush=True)
        i = int(np.argmin([o[1] for o in out]))
        print('T1DIAG %s %.4f  (at the computed minimum, R %.4f)' % (name, t1s[i], out[i][0]), flush=True)
        print('CURVE %s %s' % (name, ' '.join('%.6f,%.8f' % t for t in out)), flush=True)
    except Exception as ex:
        print('%-4s FAILED %s: %s' % (name, type(ex).__name__, str(ex)[:150]), flush=True)
