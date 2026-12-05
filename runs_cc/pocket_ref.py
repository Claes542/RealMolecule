"""Reference potential of each MFCC pocket piece (tools/mfcc_pocket.py) in the SAME AMBER point charges as the RealQM run
(2026-12-05): PySCF, density fitted, electrostatic embedding (pyscf.qmmm). Saves, per piece, the potential of the
piece's own nuclei + electrons at the ligand-surface points, and its dipole. stdQM = proxy/diagnostic.
usage: OMP_NUM_THREADS=4 python3 pocket_ref.py molecules/pocket_stp <method: wb97xd|hf631> [piece ...]
"""
import sys, json, time, numpy as np
from pyscf import gto, scf, dft, qmmm
d, meth = sys.argv[1], sys.argv[2]; man = json.load(open(f'{d}/manifest.json'))
names = sys.argv[3:] or [p for p, s in man['pieces']]
PT = np.array(man['points']) * 1.8897259886
basis = {'wb97xd': 'def2-tzvp', 'hf631': '6-31g*'}[meth]
for nm in names:
    t0 = time.time(); J = json.load(open(f'{d}/{nm}.json')); E = json.load(open(f'{d}/{nm}_env.json'))['charges']
    mol = gto.M(atom=[(a['el'], a['xyz']) for a in J['atoms']], charge=J['net_charge'], basis=basis, unit='angstrom', verbose=0, max_memory=6000)
    mf = scf.RHF(mol) if meth == 'hf631' else dft.RKS(mol, xc='wb97x')   # wB97X-D minus its dispersion term, which adds energy only and leaves the density unchanged
    mf = qmmm.mm_charge(mf, [c[:3] for c in E], [c[3] for c in E], unit='angstrom').density_fit()
    mf.conv_tol = 1e-8; mf.max_cycle = 100; e = mf.kernel(); dm = mf.make_rdm1()
    V = np.concatenate([-np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=PT[i:i + 100]), dm) for i in range(0, len(PT), 100)])
    V += sum(mol.atom_charge(k) / np.linalg.norm(PT - mol.atom_coord(k), axis=1) for k in range(mol.natm))
    mu = -np.einsum('xij,ji->x', mol.intor('int1e_r'), dm) + (mol.atom_charges()[:, None] * mol.atom_coords()).sum(0)
    np.savez(f'{d}/ref_{meth}_{nm}.npz', V=V, mu=mu, E=e)
    print('%s %s: nao %d, %d embedding charges, converged %s, E %.6f, |mu| %.2f D (parent-frame origin), %.0f s' % (
        meth, nm, mol.nao, len(E), mf.converged, e, np.linalg.norm(mu) * 2.541746, time.time() - t0), flush=True)
