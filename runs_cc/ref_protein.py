"""Reference density for a protein at its PDB geometry (2026-12-04): HF/6-31G* (the level behind AMBER's RESP charges,
which are fitted to this ESP), direct SCF (no 3-index tensors: chignolin has 1200 basis functions). Saves the chkfile
and the AO density matrix, in the molecule-JSON frame (angstrom, centred as given). stdQM = proxy/diagnostic.
usage: OMP_NUM_THREADS=4 python3 ref_protein.py molecules/chignolin.json out_prefix [basis] [xc]
(2026-12-09: optional xc, e.g. wb97x -> RKS with that functional instead of RHF)
"""
import sys, json, time, numpy as np
from pyscf import gto, scf, dft, lib
d = json.load(open(sys.argv[1])); out = sys.argv[2]; basis = sys.argv[3] if len(sys.argv) > 3 else '6-31g*'; XC = sys.argv[4] if len(sys.argv) > 4 else None
mol = gto.M(atom=[(a['el'], a['xyz']) for a in d['atoms']], charge=d.get('net_charge', 0), basis=basis, unit='angstrom',
            verbose=4, max_memory=4000, output=out + '.pyscf.log')
t0 = time.time()
mf = scf.RHF(mol) if not XC else dft.RKS(mol, xc=XC); mf.direct_scf = True; mf.chkfile = out + '.chk'; mf.conv_tol = 1e-7; mf.max_cycle = 80
mf.init_guess = 'minao'
E = mf.kernel()
np.save(out + '_dm.npy', mf.make_rdm1())
print('%s %s%s nao %d nelec %d converged %s E %.6f  %.0f s' % (d.get('name'), basis, ('/' + XC) if XC else '', mol.nao, mol.nelectron, mf.converged, E, time.time() - t0), flush=True)
