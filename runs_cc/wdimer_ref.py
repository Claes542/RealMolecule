"""
WATER DIMER POLARISATION REFERENCE (2026-12-09, for queue78): CCSD(T)/aug-cc-pVTZ, frozen core, dipole by finite field
(central difference, F = +-0.002 au along x and y; z = 0 by the Cs mirror plane xy). Systems at the geometry of
molecules/wgen/: the dimer (wg_dimer), and each monomer IN PLACE with the partner's basis as ghost functions (counterpoise),
so mu_ind = mu(dimer) - mu(donor) - mu(acc) carries no basis-set superposition. Also the isolated monomer (no ghosts).
HF dipoles printed from the same runs (analytic, field-free) as a side line.
usage: python3 wdimer_ref.py   -> runs_cc/ref_wdimer/wdimer_ref.out
"""
import os, json, numpy as np
from pyscf import gto, scf, cc
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'runs_cc', 'ref_wdimer'); os.makedirs(OUT, exist_ok=True)
AU2D, F, BASIS = 2.541746, 0.002, 'aug-cc-pvtz'
X = [(a['el'], a['xyz']) for a in json.load(open(os.path.join(ROOT, 'molecules/wgen/wg_dimer.json')))['atoms']]  # bohr

def build(real, ghost):
    atoms = [(X[i][0], X[i][1]) for i in real] + [('X-' + X[i][0], X[i][1]) for i in ghost]
    return gto.M(atom=atoms, unit='bohr', basis=BASIS, verbose=0, max_memory=12000)

def energy(mol, f):
    mf = scf.RHF(mol); mf.conv_tol = 1e-11
    h = mf.get_hcore()
    if np.any(f): h = h + np.einsum('x,xij->ij', f, mol.intor('int1e_r'))   # electron charge -1: V = +F.r
    mf.get_hcore = lambda *a: h
    mf.kernel()
    nO = sum(1 for i in range(mol.natm) if mol.atom_pure_symbol(i) == 'O' and mol.atom_charge(i) > 0)
    c = cc.CCSD(mf, frozen=nO); c.conv_tol = 1e-9; c.kernel(); et = c.ccsd_t()
    return mf, mf.e_tot + c.e_corr + et

def dipole(name, real, ghost):
    mol = build(real, ghost)
    mf0, e0 = energy(mol, np.zeros(3))
    mu_hf = mf0.dip_moment(unit='au', verbose=0)
    mu = np.zeros(3)
    for c in (0, 1):
        f = np.zeros(3); f[c] = F; ep = energy(mol, f)[1]; em = energy(mol, -f)[1]
        mu[c] = -(ep - em) / (2 * F)
    mu += mol.atom_charges() @ mol.atom_coords()     # the field couples to electrons only: add the nuclear dipole (ghosts 0)
    line = (f'{name:10s} E_CCSD(T) {e0:.8f}  mu_CCSD(T) au {np.round(mu, 5)} |mu| {np.linalg.norm(mu) * AU2D:.4f} D'
            f'   mu_HF au {np.round(mu_hf, 5)} |mu| {np.linalg.norm(mu_hf) * AU2D:.4f} D')
    print(line, flush=True); return mu, line

lines, res = [], {}
for name, real, ghost in [('dimer', [0, 1, 2, 3, 4, 5], []), ('donor_ip', [0, 1, 2], [3, 4, 5]),
                          ('acc_ip', [3, 4, 5], [0, 1, 2]), ('monomer', [0, 1, 2], [])]:
    res[name], l = dipole(name, real, ghost); lines.append(l)
ind = res['dimer'] - res['donor_ip'] - res['acc_ip']
lines.append(f'induced (dimer - donor_ip - acc_ip) au {np.round(ind, 5)} |mu_ind| {np.linalg.norm(ind) * AU2D:.4f} D')
lines.append(f'ghost effect on monomer |mu| (donor_ip - monomer) {(np.linalg.norm(res["donor_ip"]) - np.linalg.norm(res["monomer"])) * AU2D:+.4f} D')
open(os.path.join(OUT, 'wdimer_ref.out'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines[-2:]))
