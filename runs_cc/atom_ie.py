"""First ionization energies of the neutral atoms H..Ar by the SAME stdQM pipeline as the
diatomic curves: UHF (RHF for closed shells) and UCCSD(T), all electrons correlated,
aug-cc-pVTZ and aug-cc-pVQZ.  IE = E(cation) - E(neutral), both computed in the same basis,
so the basis-set error partly cancels.  Nothing fitted.

Unlike helium, CCSD(T) is NOT exact here beyond two electrons, so this IS a test of the
correlation treatment and not only of the basis.

CAVEAT recorded in advance: for the p^2 and p^4 ground terms (C, O, Si, S) an unrestricted
atomic solution need not be spherically symmetric, and PySCF's occupation choice fixes which
component of the 3P term is obtained.  The ground term is not imposed here.
usage: python3 atom_ie.py [basis ...]
"""
import sys
from pyscf import gto, scf, cc
HA = 27.211386245988
# element: (Z, spin_neutral=2S, spin_cation)
AT = [('H',1,None),('He',0,1),('Li',1,0),('Be',0,1),('B',1,0),('C',2,1),('N',3,2),('O',2,3),
      ('F',1,2),('Ne',0,1),('Na',1,0),('Mg',0,1),('Al',1,0),('Si',2,1),('P',3,2),('S',2,3),
      ('Cl',1,2),('Ar',0,1)]
def solve(sym, charge, spin, B):
    m = gto.M(atom='%s 0 0 0' % sym, basis=B, charge=charge, spin=spin, verbose=0)
    mf = (scf.UHF(m) if spin else scf.RHF(m)); mf.conv_tol = 1e-11; mf.kernel()
    if m.nelectron == 1:
        return mf.e_tot, mf.e_tot                      # one electron: no correlation to add
    c = (cc.UCCSD(mf) if spin else cc.CCSD(mf)); c.conv_tol = 1e-9; c.kernel()
    return mf.e_tot, c.e_tot + c.ccsd_t()
for B in (sys.argv[1:] or ['aug-cc-pvtz']):
    print('### basis %s' % B, flush=True)
    for sym, s0, s1 in AT:
        hf0, cc0 = solve(sym, 0, s0, B)
        if s1 is None:
            hf1 = cc1 = 0.0                            # H+ is a bare proton
        else:
            hf1, cc1 = solve(sym, 1, s1, B)
        print('ATOM %-3s %s  E_HF %.8f  E_CC %.8f  Ep_HF %.8f  Ep_CC %.8f  IE_HF %.6f  IE_CC %.6f'
              % (sym, B, hf0, cc0, hf1, cc1, (hf1-hf0)*HA, (cc1-cc0)*HA), flush=True)
