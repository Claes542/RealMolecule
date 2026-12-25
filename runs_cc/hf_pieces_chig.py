"""FRAGMENTATION CONTROL (2026-12-20): HF/6-31G* on the SAME 19 MFCC pieces of chignolin, in the SAME AMBER embedding
(<piece>_envamb.json) as the RealQM runs, assembled with the manifest signs, on the SAME 3000 surface points and dipole origin
as chig_compare.py. Separates the stitching error (hf_mfcc vs whole HF) from RealQM's own error (rq_mfcc vs hf_mfcc).
usage: OMP_NUM_THREADS=4 python3 hf_pieces_chig.py [rq_prefix (default fb_)]
"""
import sys, json, os, time, numpy as np
from pyscf import gto, scf, qmmm
sys.argv = [sys.argv[0], '/Users/cgjoh/Development/H2O/runs_cc/dumps', '-'] + sys.argv[1:2]
H = '/Users/cgjoh/Development/H2O'; R = H + '/runs_cc'; FD = H + '/molecules/frag_chig'; AU2D, B = 2.541746, 1.8897259886
surf = np.load(f'{R}/ref_chig/chig_compare_surf.npz')['surf']
man = json.load(open(FD + '/manifest.json'))['pieces']; out = f'{R}/ref_chig/hfpiece'; os.makedirs(out, exist_ok=True)
V = np.zeros(len(surf)); mu = np.zeros(3)
for nm, s in man:
    fn = f'{out}/{nm}.npz'
    if not os.path.exists(fn):
        t0 = time.time(); J = json.load(open(f'{FD}/{nm}.json')); E = json.load(open(f'{FD}/{nm}_envamb.json'))['charges']
        mol = gto.M(atom=[(a['el'], a['xyz']) for a in J['atoms']], charge=J.get('net_charge', 0) or 0, basis='6-31g*', unit='angstrom', verbose=0, max_memory=6000)
        mf = qmmm.mm_charge(scf.RHF(mol), [c[:3] for c in E], [c[3] for c in E], unit='angstrom').density_fit()
        mf.conv_tol = 1e-8; mf.max_cycle = 200; mf.kernel(); dm = mf.make_rdm1()
        Vp = np.concatenate([-np.einsum('pij,ji->p', mol.intor('int1e_grids', grids=surf[i:i + 100]), dm) for i in range(0, len(surf), 100)])
        Vp += sum(mol.atom_charge(k) / np.linalg.norm(surf - mol.atom_coord(k), axis=1) for k in range(mol.natm))
        mup = -np.einsum('xij,ji->x', mol.intor('int1e_r'), dm) + (mol.atom_charges()[:, None] * mol.atom_coords()).sum(0)
        np.savez(fn, V=Vp, mu=mup, conv=mf.converged)
        print(f'hf {nm} ({s:+d}): {mol.natm} atoms, {len(E)} charges, converged {mf.converged}, {time.time()-t0:.0f} s', flush=True)
    d = np.load(fn); V += s * d['V']; mu += s * d['mu']
# whole HF and RealQM pieces with chig_compare.py's own surface and functions (its lines before "rows = {}": no writes)
src = open(f'{R}/chig_compare.py').read(); exec(src[:src.index('rows = {}')])
pre = sys.argv[3] if len(sys.argv) > 3 else 'fb_'
rows = {'hf': from_dm(DM['hf']), 'hf_mfcc': (V, mu)}
Vq = np.zeros(len(surf)); mq = np.zeros(3)
for n, s in man:
    Rp = np.array([a['xyz'] for a in json.load(open(f'{FD}/{n}.json'))['atoms']]) * B
    a, b, _, _ = from_dump(pre + n, Rp); Vq += s * a; mq += s * b
rows['rq_mfcc'] = (Vq, mq)
np.savez(f'{out}/rows_{pre}.npz', surf=surf, **{k + '_V': v[0] for k, v in rows.items()}, **{k + '_mu': v[1] for k, v in rows.items()})
for ref in ('hf', 'hf_mfcc'):
    Vr, mr = rows[ref]; print(f'\n== against {ref} (|mu| {np.linalg.norm(mr)*AU2D:.2f} D)')
    print(f'   {"method":8s} {"|mu| D":>8s} {"ratio":>6s} {"angle":>6s} {"corr":>6s} {"slope":>6s} {"RMS Ha":>7s}')
    for k, (Vk, mk) in rows.items():
        if k == ref: continue
        ang = np.degrees(np.arccos(np.clip(mk @ mr / np.linalg.norm(mk) / np.linalg.norm(mr), -1, 1)))
        print(f'   {k:8s} {np.linalg.norm(mk)*AU2D:8.2f} {np.linalg.norm(mk)/np.linalg.norm(mr):6.3f} {ang:6.1f} {np.corrcoef(Vk, Vr)[0, 1]:6.3f} '
              f'{np.polyfit(Vr - Vr.mean(), Vk - Vk.mean(), 1)[0]:6.2f} {np.sqrt(((Vk - Vr)**2).mean()):7.4f}')
