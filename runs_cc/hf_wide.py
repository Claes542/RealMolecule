"""HARTREE-FOCK on the WIDER diatomic set: the same 28 systems, the same grids, the same spins and the
same orbital-guess chaining as wide_curves.py, with the CCSD(T) step removed.  The SYS table and the grid
construction below are copied verbatim from wide_curves.py so that the HF and CCSD(T) columns differ in
exactly one respect: whether correlation is treated.  hf_curves.py already does this for the original 25
molecules; this file is its counterpart for the 28 added ones.
usage: python3 hf_wide.py"""
import numpy as np
from pyscf import gto, scf
B = 'aug-cc-pvtz'
SYS = [('BeH','Be','H',2.54,1), ('AlH','Al','H',3.11,0), ('SiH','Si','H',2.87,1), ('PH','P','H',2.71,2),
       ('SH','S','H',2.55,1),   ('NaH','Na','H',3.57,0), ('MgH','Mg','H',3.27,1),
       ('BO','B','O',2.28,1),   ('BF','B','F',2.39,0),   ('CF','C','F',2.40,1),  ('NF','N','F',2.49,2),
       ('OF','O','F',2.58,1),   ('AlF','Al','F',3.11,0), ('ClF','Cl','F',3.08,0),('SF','S','F',3.06,1),
       ('LiF','Li','F',2.96,0), ('LiCl','Li','Cl',3.82,0),('NaF','Na','F',3.64,0),('NaCl','Na','Cl',4.46,0),
       ('MgO','Mg','O',3.31,0), ('AlCl','Al','Cl',4.03,0),('SiS','Si','S',3.69,0),
       ('PN','P','N',2.84,0),   ('SO','S','O',2.80,2),   ('CP','C','P',2.98,1),  ('NS','N','S',2.99,1),
       ('PO','P','O',2.78,1),   ('SiN','Si','N',2.95,1)]
for name, a1, a2, re0, sm in SYS:
    try:
        Rs = np.linspace(0.70*re0, 1.60*re0, 19); out = []; t1s = []; dm = None
        for R in Rs:
            mm = gto.M(atom='%s 0 0 0; %s 0 0 %.6f' % (a1, a2, R), unit='Bohr', basis=B, spin=sm, verbose=0)
            mf = scf.UHF(mm) if sm else scf.RHF(mm)
            mf.max_cycle = 200
            mf.run(dm) if dm is not None else mf.run()        # chained guess: previous point's density
            dm = mf.make_rdm1()
            e = mf.e_tot                                      # HF only: no correlation step
            out.append((R, e)); t1s.append(float('nan'))
        i = int(np.argmin([o[1] for o in out]))
        d = np.diff([o[1] for o in out])
        kink = int(sum(1 for k in range(1, len(d)) if d[k-1] > 0 and d[k] < 0))   # downhill AFTER uphill = state jump
        print('MINIDX %s %d of %d  T1 %.4f  kinks %d' % (name, i, len(out), t1s[i], kink), flush=True)
        print('CURVE %s %s' % (name, ' '.join('%.6f,%.8f' % t for t in out)), flush=True)
    except Exception as ex:
        print('%-5s FAILED %s: %s' % (name, type(ex).__name__, str(ex)[:140]), flush=True)
