"""
CHIRALITY REFERENCE (2026-12-09, queue79): CCSD(T)/aug-cc-pVTZ, frozen core, single points at the molecules/chiral/
geometries (tools/chiral_build.py): CH4 along the Td -> D4h flattening path at fixed C-H. Barriers in kcal/mol relative
to the tetrahedral point. (NH3 inversion left out: pairrule_gen's D2d sector frame fits the pyramid to 3.1 deg but the
near-planar form only to 20.3 deg, so the two RealQM points would be built unlike; needs a C3v/D3h frame first.) HF and MP2 printed alongside.
usage: python3 chiral_ref.py   -> runs_cc/ref_chiral/chiral_ref.out
"""
import os, json
from pyscf import gto, scf, mp, cc
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'runs_cc', 'ref_chiral'); os.makedirs(OUT, exist_ok=True)
HA = 627.509474
def run(name):
    d = json.load(open(os.path.join(ROOT, 'molecules', 'chiral', name + '.json')))
    mol = gto.M(atom=[(a['el'], a['xyz']) for a in d['atoms']], unit='bohr', basis='aug-cc-pvtz', verbose=0, max_memory=12000)
    mf = scf.RHF(mol); mf.conv_tol = 1e-10; mf.kernel()
    e2 = mp.MP2(mf, frozen=1).kernel()[0]
    c = cc.CCSD(mf, frozen=1); c.conv_tol = 1e-9; c.kernel(); et = c.ccsd_t()
    r = {'HF': mf.e_tot, 'MP2': mf.e_tot + e2, 'CCSD(T)': mf.e_tot + c.e_corr + et}
    print(name, {k: round(v, 8) for k, v in r.items()}, flush=True); return r
lines = []
for group, names in (('CH4', ['ch4_th54.74', 'ch4_th62.00', 'ch4_th70.00', 'ch4_th80.00', 'ch4_th89.50']),):
    R = {n: run(n) for n in names}; ref = R[names[0]]
    for n in names:
        lines.append(f'{group} {n:12s} ' + '  '.join(f'{k} {R[n][k]:.8f} ({(R[n][k] - ref[k]) * HA:+7.2f} kcal/mol)' for k in R[n]))
open(os.path.join(OUT, 'chiral_ref.out'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
