"""Extend the X2 series, and record the method's OWN warning flag alongside each curve.
The ~1 % found for Li2..F2 is METHOD error, not a test of the equation (no exact solution and no bound exists past
~3 electrons; CCSD(T) is not even variational).  So the question worth answering is what that error CORRELATES with.
Single-reference coupled cluster carries the T1 diagnostic: T1 > ~0.02 conventionally flags multireference character.
HYPOTHESIS STATED IN ADVANCE (2026-12-28): the error in the fundamental tracks T1, so Be2 and B2 (strongly
multireference) fail and Cl2/P2 (closed-shell, single-reference) land near 1 %.  If the error does NOT track T1, then
the method's own diagnostic does not bound its error -- which would be the more interesting result.
NOT ATTEMPTED and why: K2/Rb2 need ECPs and relativity; Mg2/Ca2 are van der Waals and need counterpoise; the
noble-gas dimers are dispersion-bound (He2 has exactly one bound state) and belong to a separate test.
Be2 PROVENANCE WARNING: its bond was measured in 2009, THIRTY YEARS after Huber-Herzberg, so that compilation's
entry must not be used as the reference without checking.
usage: python3 x2_extend.py"""
import numpy as np
from pyscf import gto, scf, cc
B = 'aug-cc-pvtz'
#         atom  R_e guess (bohr)  atom-spin  mol-spin
SYS = [('Be2','Be',4.63,0,0), ('B2','B',3.01,1,2), ('Si2','Si',4.24,2,2),
       ('P2','P',3.58,3,0), ('S2','S',3.57,2,2), ('Cl2','Cl',3.76,1,0)]
for name, at, re0, sa, sm in SYS:
    try:
        Rs = np.linspace(0.72*re0, 1.55*re0, 15); out = []; t1s = []
        for R in Rs:
            mm = gto.M(atom='%s 0 0 0; %s 0 0 %.6f' % (at, at, R), unit='Bohr', basis=B, spin=sm, verbose=0)
            mf = (scf.UHF(mm) if sm else scf.RHF(mm)).run()
            c = (cc.UCCSD(mf) if sm else cc.CCSD(mf)).run()
            e = c.e_tot + c.ccsd_t()
            try: t1 = float(np.linalg.norm(c.t1) / np.sqrt(2*sum(mm.nelec)))
            except Exception: t1 = float('nan')
            out.append((R, e)); t1s.append(t1)
            print('%-4s R %8.4f  E %14.8f  T1 %.4f' % (name, R, e, t1), flush=True)
        i = int(np.argmin([o[1] for o in out]))
        print('T1DIAG %s %.4f  (at the computed minimum, R %.4f)' % (name, t1s[i], out[i][0]), flush=True)
        print('CURVE %s %s' % (name, ' '.join('%.6f,%.8f' % t for t in out)), flush=True)
    except Exception as ex:
        print('%-4s FAILED %s: %s' % (name, type(ex).__name__, str(ex)[:150]), flush=True)
