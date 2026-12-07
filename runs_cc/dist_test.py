# Distribution test of a RealQM water/NH3 dump against CCSD/aug-cc-pVTZ AT THE SAME NUCLEAR POSITIONS (built from the dump):
# (1) electrostatic potential on the reference rho=0.001 surface (min, max, RMS diff); (2) density difference integrated
# outside 1 bohr of the heavy atom (|drho| and its dipole); (3) dipoles. stdQM = proxy/diagnostic, not the yardstick.
import json, os, numpy as np, sys
from pyscf import gto, scf, cc, dft
D, names = sys.argv[1], sys.argv[2:]
AU2D = 2.541746
METHOD = os.environ.get('METHOD', 'ccsd').lower(); REF = {'ccsd': 'CCSD', 'hf': 'HF', 'wb97x': 'wB97X', 'mp2': 'MP2'}[METHOD]
def fib(n):
    i = np.arange(n) + 0.5; ph = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5**0.5) * i
    return np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
for name in names:
    meta = json.load(open(f'{D}/{name}.meta')); NN, h = meta['NN'], meta['h']; S = NN + 1
    psi = np.fromfile(f'{D}/{name}.psi', '<f4')[:S**3].astype(float).reshape(S, S, S)
    lab = np.fromfile(f'{D}/{name}.lab', '<u4')[:S**3].reshape(S, S, S); A = meta['atoms']
    pos = lambda a: np.array([a['i'], a['j'], a['k']], float) * h
    # 2026-12-03: several heavy atoms (mode=gen): kernels grouped by position, element = first letter of the entry label
    HV = {}
    for a in A:
        if a['el'] and not a['el'].startswith('H') and a['Znuc'] > 0: HV.setdefault(tuple(np.round(pos(a), 6)), a['el'][0])
    HX = [np.array(k) for k in HV]; X = HX[0]; heavy = ''.join(HV.values()); Hs = [pos(a) for a in A if a['el'].startswith('H')]
    mol = gto.M(atom=[(e, np.array(k)) for k, e in HV.items()] + [('H', p) for p in Hs], unit='bohr', basis='aug-cc-pvtz', verbose=0)
    # 2026-12-07: METHOD=ccsd (default) | hf | wb97x | mp2 (DF-MP2, unrelaxed density) -- CCSD is out of reach on one
    # core for alanine dipeptide; the HF/DFT/MP2 spread then brackets the reference
    fzc = sum(5 if e == 'S' else 1 for e in HV.values())
    if METHOD == 'wb97x': mf = dft.RKS(mol, xc='wb97x').density_fit().run(conv_tol=1e-10); dm = mf.make_rdm1()
    else: mf = scf.RHF(mol).density_fit().run(conv_tol=1e-10) if METHOD in ('hf', 'mp2') else scf.RHF(mol).run(conv_tol=1e-10)
    if METHOD == 'hf': dm = mf.make_rdm1()
    elif METHOD == 'mp2':
        from pyscf.mp import dfmp2; pt = dfmp2.DFMP2(mf); pt.frozen = fzc; pt.kernel()
        dm = mf.mo_coeff @ pt.make_rdm1() @ mf.mo_coeff.T
    elif METHOD == 'ccsd':
        # 2026-12-03: DF=1 -> density-fitted CCSD (NMA in aug-cc-pVTZ needs >37 GB of outcore integrals; disk filled)
        if os.environ.get('DF') == '1': from pyscf.cc import dfccsd; mc = dfccsd.RCCSD(mf)
        else: mc = cc.CCSD(mf)
        # frozen core: 1s for C/N/O, 1s2s2p (5 orbitals) for S (2026-12-05) -- the electrons inside the RealQM kernel
        mc.frozen = fzc; mc.kernel()
        dm = mf.mo_coeff @ mc.make_rdm1() @ mf.mo_coeff.T
    # RealQM charges: electrons on cells, kernels/protons as point charges
    m = (lab < len(A)) & (psi**2 > 1e-9); cells = np.argwhere(m) * h; qe = psi[m]**2 * h**3
    nucR = np.array([pos(a) for a in A if a['Znuc'] > 0]); nucQ = np.array([a['Znuc'] for a in A if a['Znuc'] > 0], float)
    # reference surface rho_ref = 0.001 along rays from the heavy atom
    U = fib(600); cen = mol.atom_coords().mean(0) if len(HX) > 1 else X; surf = []
    for u in U:
        lo_, hi_ = 1.0, 9.0
        for _ in range(30):
            mid = 0.5 * (lo_ + hi_); r = dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, (cen + mid * u)[None]), dm)[0]
            lo_, hi_ = (mid, hi_) if r > 0.001 else (lo_, mid)
        surf.append(cen + 0.5 * (lo_ + hi_) * u)
    surf = np.array(surf)
    Vref = -np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=surf), dm) + sum(mol.atom_charge(k) / np.linalg.norm(surf - mol.atom_coord(k), axis=1) for k in range(mol.natm))
    Vrq = np.array([-(qe / np.sqrt(((cells - p)**2).sum(1) + 1e-6)).sum() + (nucQ / np.linalg.norm(nucR - p, axis=1)).sum() for p in surf])
    # density difference outside 1 bohr of the heavy atom, on the RealQM cells (plus reference-only cells)
    keep = np.min([np.linalg.norm(cells - x, axis=1) for x in HX], axis=0) > 1.0; P = cells[keep]
    rref = np.concatenate([dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, P[i:i + 50000]), dm) for i in range(0, len(P), 50000)])
    drho = psi[m][keep]**2 - rref; Nout_rq, Nout_ref = (qe[keep]).sum(), (rref * h**3).sum()
    r_int = mol.intor('int1e_r'); mu_ref = -np.einsum('xij,ji->x', r_int, dm) + (mol.atom_charges()[:, None] * mol.atom_coords()).sum(0)
    mu_rq = -(qe[:, None] * cells).sum(0) + (nucQ[:, None] * nucR).sum(0)
    print(f'== {name} ({heavy}, {len(Hs)} H)  |mu| RealQM {np.linalg.norm(mu_rq)*AU2D:.3f} D   {REF} {np.linalg.norm(mu_ref)*AU2D:.3f} D   angle between {np.degrees(np.arccos(mu_rq@mu_ref/np.linalg.norm(mu_rq)/np.linalg.norm(mu_ref))):.1f} deg')
    print(f'   ESP on rho_ref=0.001 surface (Ha): RealQM min {Vrq.min():+.4f} max {Vrq.max():+.4f} | {REF} min {Vref.min():+.4f} max {Vref.max():+.4f} | RMS diff {np.sqrt(((Vrq-Vref)**2).mean()):.4f}  (RMS of {REF} ESP {np.sqrt((Vref**2).mean()):.4f})')
    ang = lambda a, b: np.degrees(np.arccos(np.clip((a - cen) @ (b - cen) / np.linalg.norm(a - cen) / np.linalg.norm(b - cen), -1, 1)))
    print(f'   pattern: corr {np.corrcoef(Vrq, Vref)[0, 1]:.3f}  slope {np.polyfit(Vref, Vrq, 1)[0]:.2f} | RealQM min/max lie {ang(surf[np.argmin(Vrq)], surf[np.argmin(Vref)]):.0f}/{ang(surf[np.argmax(Vrq)], surf[np.argmax(Vref)]):.0f} deg from {REF} min/max | negative area RealQM {(Vrq<0).mean():.2f} {REF} {(Vref<0).mean():.2f}')
    print(f'   electrons outside 1 bohr of {heavy}{" (every heavy atom)" if len(HX) > 1 else ""}: RealQM {Nout_rq:.3f}  {REF} {Nout_ref:.3f}   integral |drho| there {np.abs(drho).sum()*h**3:.3f} e   (on RealQM cells)', flush=True)
