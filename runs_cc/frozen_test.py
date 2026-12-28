"""FROZEN-CORE CONTROL.  The production runs correlate ALL electrons in aug-cc-pVTZ, which is a valence-correlation
basis with no tight core-correlating functions: core correlation is then recovered partially and unevenly.  The two
consistent choices are (a) freeze the core in this basis, or (b) correlate all electrons in a core-valence basis.
This script does (a) on the molecules with the largest cores, so the size of the inconsistency is measured rather
than assumed.  Frozen counts are the 1s2s2p sets: 5 orbitals per third-row atom, 1 per second-row atom.
usage: python3 frozen_test.py"""
import numpy as np
from pyscf import gto, scf, cc
B = 'aug-cc-pvtz'
SYS = [('Cl2','Cl','Cl',3.76,0,10), ('P2','P','P',3.58,0,10), ('S2','S','S',3.57,2,10),
       ('HCl','Cl','H',2.409,0,5), ('SiO','Si','O',2.853,0,6), ('CS','C','S',2.900,0,6)]
for name, a1, a2, re0, sm, nfz in SYS:
    try:
        Rs = np.linspace(0.72*re0, 1.55*re0, 15); out = []
        for R in Rs:
            mm = gto.M(atom='%s 0 0 0; %s 0 0 %.6f' % (a1, a2, R), unit='Bohr', basis=B, spin=sm, verbose=0)
            mf = (scf.UHF(mm) if sm else scf.RHF(mm)).run()
            c = (cc.UCCSD(mf, frozen=nfz) if sm else cc.CCSD(mf, frozen=nfz)).run()
            out.append((R, c.e_tot + c.ccsd_t()))
        print('CURVE %s %s' % (name, ' '.join('%.6f,%.8f' % t for t in out)), flush=True)
    except Exception as ex:
        print('%-5s FAILED %s: %s' % (name, type(ex).__name__, str(ex)[:140]), flush=True)
