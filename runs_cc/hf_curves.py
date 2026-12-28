"""HARTREE-FOCK on the SAME grids as the CCSD(T) curves, so HF enters the table as a third parameter-free column.
Purpose: HF is the reference class for RealQM (2hom == RHF exactly for a two-electron singlet; past two electrons
neither 2hom nor 2split equals HF, since HF's orbitals delocalise while RealQM's pairs sit on disjoint domains).
Grids and spins copied verbatim from x2_curves.py, x2_extend.py and xy_curves.py so the comparison is like-for-like.
usage: python3 hf_curves.py"""
import numpy as np
from pyscf import gto, scf
B = 'aug-cc-pvtz'
HOMO = [('H2','H',1.401,0), ('Li2','Li',5.051,0), ('Na2','Na',5.818,0), ('C2','C',2.348,0),
        ('N2','N',2.074,0), ('O2','O',2.282,2), ('F2','F',2.668,0), ('Be2','Be',4.63,0),
        ('B2','B',3.01,2), ('Si2','Si',4.24,2), ('P2','P',3.58,0), ('S2','S',3.57,2), ('Cl2','Cl',3.76,0)]
HET  = [('LiH','Li','H',3.015,0), ('BH','B','H',2.329,0), ('CH','C','H',2.116,1), ('NH','N','H',1.958,2),
        ('OH','O','H',1.832,1), ('HF','F','H',1.733,0), ('HCl','Cl','H',2.409,0), ('CO','C','O',2.132,0),
        ('NO','N','O',2.175,1), ('CN','C','N',2.214,1), ('SiO','Si','O',2.853,0), ('CS','C','S',2.900,0)]
SYS = [(n, a, a, r, s) for n, a, r, s in HOMO] + [(n, a1, a2, r, s) for n, a1, a2, r, s in HET]
for name, a1, a2, re0, sm in SYS:
    try:
        Rs = np.linspace(0.72*re0, 1.55*re0, 15); out = []
        for R in Rs:
            mm = gto.M(atom='%s 0 0 0; %s 0 0 %.6f' % (a1, a2, R), unit='Bohr', basis=B, spin=sm, verbose=0)
            mf = (scf.UHF(mm) if sm else scf.RHF(mm)).run()
            out.append((R, float(mf.e_tot)))
        print('CURVE %s %s' % (name, ' '.join('%.6f,%.8f' % t for t in out)), flush=True)
    except Exception as ex:
        print('%-4s FAILED %s: %s' % (name, type(ex).__name__, str(ex)[:140]), flush=True)
