"""Reference AO density matrices of the four alanine-dipeptide conformers (2026-12-07), aug-cc-pVTZ, for dist_protein.py
(grid-found rho=0.001 surface; dist_test.py's rays from one centre fail on C5). Methods: HF, wB97X, DF-MP2 (unrelaxed,
frozen 1s). stdQM = proxy/diagnostic. usage: OMP_NUM_THREADS=4 python3 ala_ref_dm.py OUTDIR
"""
import sys, json, numpy as np
from pyscf import gto, scf, dft
from pyscf.mp import dfmp2
out = sys.argv[1]; AU2D = 2.541746
for c in ['c7eq', 'c5', 'c7ax', 'alphaR']:
    d = json.load(open(f'/Users/cgjoh/Development/H2O/molecules/ala_conf/ala_{c}.json'))
    mol = gto.M(atom=[(a['el'], a['xyz']) for a in d['atoms']], basis='aug-cc-pvtz', unit='angstrom', verbose=0, max_memory=12000)
    hf = scf.RHF(mol).density_fit().run(conv_tol=1e-10)
    ks = dft.RKS(mol, xc='wb97x').density_fit().run(conv_tol=1e-10)
    pt = dfmp2.DFMP2(hf); pt.frozen = sum(1 for a in d['atoms'] if a['el'] != 'H'); pt.kernel()
    dms = {'hf': hf.make_rdm1(), 'wb97x': ks.make_rdm1(), 'mp2': hf.mo_coeff @ pt.make_rdm1() @ hf.mo_coeff.T}
    r = mol.intor('int1e_r'); nuc = (mol.atom_charges()[:, None] * mol.atom_coords()).sum(0)
    for k, dm in dms.items():
        np.save(f'{out}/ala_{c}_{k}_dm.npy', dm)
        print(f'{c:7s} {k:6s} |mu| {np.linalg.norm(nuc - np.einsum("xij,ji->x", r, dm)) * AU2D:.3f} D', flush=True)
