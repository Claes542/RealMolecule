"""THREE WAYS FOR A BOND PAIR TO BREAK (2026-12-27): H2 (check) and LiH (test; not used in choosing the rule).
 2hom   one shared density (RHF)
 own    two electrons with their own, overlapping densities, as different as energy wants (UHF from a broken start)
 mixed  shared and separated pair added as amplitudes, density adjusting (one wall: CASSCF(2,2) = GVB)
 exact  the bond pair exactly, Li core pair kept from Hartree-Fock (full CI of two electrons in the basis)
SET IN ADVANCE for LiH: D_e within 0.010 Ha of exact, R_e within 3 %, dipole within 0.3 D for R <= 5 bohr, and separation into neutral
atoms (energy within 0.002 Ha of Li + H and |dipole| < 0.2 D at the largest R). Proxy calculations in Gaussian bases, not RealQM runs."""
import numpy as np
from pyscf import gto, scf, mcscf, fci
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
def dip(m, d): return (m.atom_charges()@m.atom_coords()[:, 2]-np.einsum('ij,ji', m.intor('int1e_r')[2], d))*2.541746
for nm, A, B, Rs in (('H2', 'H', 'H', [1.0, 1.2, 1.4, 1.6, 1.8, 2.2, 2.6, 3, 4, 5, 6, 8, 10]), ('LiH', 'Li', 'H', [2.2, 2.5, 2.8, 3.0, 3.2, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10, 12, 15])):
    bs = {'H': 'aug-cc-pvtz', 'Li': 'cc-pvtz'}; at = sum(scf.ROHF(gto.M(atom=x, basis=bs, spin=1, verbose=0)).run(conv_tol=1e-11).e_tot for x in (A, B)); nc = nm == 'LiH'
    G = {}
    M = [gto.M(atom=f'{A} 0 0 0; {B} 0 0 {R}', basis=bs, unit='bohr', verbose=0) for R in Rs]
    rhf = []
    for m in M: mf = scf.RHF(m).newton(); mf.conv_tol = 1e-11; mf.kernel(); rhf.append(mf)
    G['2hom'] = [(f.e_tot, dip(m, f.make_rdm1())) for m, f in zip(M, rhf)]
    G['own'] = [None]*len(M); G['mixed'] = [None]*len(M); G['exact'] = []
    # own densities: continued inwards from separated atoms
    da = [scf.UHF(gto.M(atom=x, basis=bs, spin=1, verbose=0)).run(conv_tol=1e-11).make_rdm1() for x in (A, B)]; na = da[0].shape[1]; n = M[0].nao; d0 = np.zeros((2, n, n))
    d0[:, :na, :na] = da[0]; d0[:, na:, na:] = da[1][::-1]
    for i in reversed(range(len(M))):
        u = scf.UHF(M[i]); u.conv_tol = 1e-11; u.max_cycle = 300; u.kernel(d0); u2 = u.newton(); u2.conv_tol = 1e-11; u2.kernel(u.mo_coeff, u.mo_occ); d0 = u2.make_rdm1(); G['own'][i] = (u2.e_tot, dip(M[i], d0[0]+d0[1]))
    # mixed: continued inwards and outwards, lower one kept
    for order in (range(len(M)), reversed(range(len(M)))):
        C = None
        for i in order:
            best = None
            for st in ([C] if C is not None else [])+[rhf[i].mo_coeff]:
                mc = mcscf.CASSCF(rhf[i], 2, 2); mc.fix_spin_(ss=0); mc.conv_tol = 1e-9; mc.max_cycle_macro = 300; mc.natorb = True
                e = mc.kernel(mcscf.project_init_guess(mc, st, prev_mol=M[i] if st is rhf[i].mo_coeff else Mp) if st is not rhf[i].mo_coeff else st)[0]
                if mc.converged and (best is None or e < best[0]-1e-9): best = (e, dip(M[i], mc.make_rdm1()), mc.mo_coeff)
            C, Mp = best[2], M[i]
            if G['mixed'][i] is None or best[0] < G['mixed'][i][0]: G['mixed'][i] = best[:2]
    for m, f in zip(M, rhf):
        mc = mcscf.CASCI(f, f.mo_coeff.shape[1]-nc, 2); mc.fcisolver = fci.direct_spin0.FCI(m); mc.fcisolver.max_cycle = 300; mc.fcisolver.conv_tol = 1e-10; e = mc.kernel()[0]; G['exact'].append((e, dip(m, mc.make_rdm1())))
    print(f'== {nm}: energy from separated atoms ({at:.5f} Ha), Ha' + ('; dipole (D, H end negative = positive number)' if nc else ''))
    print('    R   ' + ''.join(f'{k:>9s}' for k in G) + ('   |' + ''.join(f'{k:>8s}' for k in G) if nc else ''))
    for i, R in enumerate(Rs): print(f'  {R:5.1f} ' + ''.join(f'{G[k][i][0]-at:+9.4f}' for k in G) + ('   |' + ''.join(f'{-G[k][i][1]:8.2f}' for k in G) if nc else ''))
    for k in G:
        cs = CubicSpline(Rs, [x[0]-at for x in G[k]]); o = minimize_scalar(cs, bounds=(Rs[0], 5), method='bounded'); print(f'   {k:6s} R_e {o.x:.3f}  D_e {-o.fun:.4f} Ha = {-o.fun*627.51:.1f} kcal/mol')
