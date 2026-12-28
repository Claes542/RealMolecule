"""stdQM curves for the X2 series, wide and dense enough for the NUCLEAR equation -- so the series can be scored
against MEASUREMENT (line-derived constants) instead of against another calculation.
CCSD(T)/aug-cc-pVTZ, nothing fitted.  C2 is multireference: its single-reference CCSD(T) curve is UNRELIABLE and is
computed only so the failure is visible.  O2 is a triplet -> unrestricted reference.
Writes R (bohr) and E (Ha) per molecule; scoring is a separate step (x2_levels.py) once the measured constants are in.
usage: python3 x2_curves.py"""
import numpy as np
from pyscf import gto, scf, cc
B = 'aug-cc-pvtz'
#         atom  R_e guess (bohr)  atom-spin  mol-spin
SYS = [('H2','H',1.401,1,0), ('Li2','Li',5.051,1,0), ('Na2','Na',5.818,1,0),
       ('C2','C',2.348,2,0), ('N2','N',2.074,3,0), ('O2','O',2.282,2,2), ('F2','F',2.668,1,0)]
for name, at, re0, sa, sm in SYS:
    try:
        Rs = np.linspace(0.72*re0, 1.55*re0, 15)
        out = []
        for R in Rs:
            mm = gto.M(atom='%s 0 0 0; %s 0 0 %.6f' % (at, at, R), unit='Bohr', basis=B, spin=sm, verbose=0)
            mf = (scf.UHF(mm) if sm else scf.RHF(mm)).run()
            c = (cc.UCCSD(mf) if sm else cc.CCSD(mf)).run()
            e = c.e_tot + c.ccsd_t(); out.append((R, e))
            print('%-4s R %8.4f  E %14.8f' % (name, R, e), flush=True)
        print('CURVE %s %s' % (name, ' '.join('%.6f,%.8f' % t for t in out)), flush=True)
    except Exception as ex:
        print('%-4s FAILED %s: %s' % (name, type(ex).__name__, str(ex)[:150]), flush=True)
