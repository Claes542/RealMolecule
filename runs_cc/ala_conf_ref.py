"""Reference energies of the four alanine-dipeptide backbone conformers (2026-12-06), molecules/ala_conf/ala_*.json.
The conformers are RIGID rotations of phi/psi in the PubChem geometry (same bond lengths and angles), so the energies are
single points at given geometry: the test is the RANKING at fixed geometry, not relaxed conformational energies.
stdQM = proxy/diagnostic. Methods: HF/6-31G*, wB97X/def2-TZVP (no dispersion term in PySCF), DF-MP2/aug-cc-pVTZ,
CCSD(T)/cc-pVDZ.  usage: OMP_NUM_THREADS=4 python3 ala_conf_ref.py > ala_conf_ref.out
"""
import json, time
from pyscf import gto, scf, dft, cc, mp
CONF = ['c7eq', 'c5', 'c7ax', 'alphaR']
HK = 627.5095
res = {}
for c in CONF:
    J = json.load(open(f'/Users/cgjoh/Development/H2O/molecules/ala_conf/ala_{c}.json'))
    at = [(a['el'], a['xyz']) for a in J['atoms']]
    r = {}
    for lab, basis in [('HF/6-31G*', '6-31g*'), ('wB97X/def2-TZVP', 'def2-tzvp'), ('DF-MP2/aug-cc-pVTZ', 'aug-cc-pvtz'),
                       ('CCSD(T)/cc-pVDZ', 'cc-pvdz')]:
        t0 = time.time()
        mol = gto.M(atom=at, basis=basis, unit='angstrom', verbose=0, max_memory=12000)
        if lab.startswith('wB97X'):
            mf = dft.RKS(mol, xc='wb97x').density_fit(); r[lab] = mf.kernel()
        elif lab.startswith('HF'):
            r[lab] = scf.RHF(mol).kernel()
        elif lab.startswith('DF-MP2'):
            mf = scf.RHF(mol).density_fit(); mf.kernel(); pt = mp.dfmp2.DFMP2(mf); pt.kernel(); r[lab] = mf.e_tot + pt.e_corr
        else:
            mf = scf.RHF(mol); mf.kernel(); m = cc.CCSD(mf); m.kernel(); r[lab] = m.e_tot + m.ccsd_t()
        print(f'{c:7s} {lab:22s} E = {r[lab]:.6f}  ({time.time()-t0:.0f} s)', flush=True)
    res[c] = r
print('\nrelative to c7eq (kcal/mol):')
for lab in res['c7eq']:
    print(f'{lab:22s} ' + '  '.join(f'{c} {HK*(res[c][lab]-res["c7eq"][lab]):+6.2f}' for c in CONF))
json.dump(res, open('/Users/cgjoh/Development/H2O/runs_cc/ala_conf_ref.json', 'w'), indent=1)
