"""
ZUNDEL ION H2O-H+-OH2 PROTON-TRANSFER SCAN (2026-12-09): geometries (molecule files for h2_beta mode=gen) and the
CCSD(T)/aug-cc-pVTZ reference (frozen core) at the same geometries.
Frame (fixed, Angstrom): O1 at (-R/2,0,0), O2 at (+R/2,0,0); each water's two outer H at O-H 0.97, H-O-H 107 deg, 115 deg
from the O-O axis (pyramidal), water 2 = water 1 mirrored in x and turned 90 deg about x (staggered). Central proton on
the axis at O1-H = d, d from 0.95 to R/2 in 0.05 steps. Molecule file: proton ASSIGNED TO O1 (bonds O1-H*, O1 formal +1);
the other half of the path is the mirror image (proton on O2), so the transfer path is the lower of the two curves and
the barrier is E(d = R/2) - min E.
usage: python3 zundel_scan.py geom            -> molecules/zundel/z_R<R>_d<d>.json
       python3 zundel_scan.py ref [R ...]     -> ref_zundel/z_R<R>_d<d>.out (HF, MP2, CCSD, CCSD(T))
"""
import sys, os, json, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RS = [2.80, 3.00]

def geom(R, d):
    th, hoh, roh = np.radians(115.0), np.radians(107.0), 0.97
    c2p = (np.cos(hoh) - np.cos(th) ** 2) / np.sin(th) ** 2; psi = 0.5 * np.arccos(c2p)
    u = [np.array([np.cos(th), np.sin(th) * np.cos(psi), s * np.sin(th) * np.sin(psi)]) for s in (1, -1)]  # from O1, +x toward O2
    O1, O2 = np.array([-R / 2, 0, 0]), np.array([R / 2, 0, 0])
    H1 = [O1 + roh * v for v in u]
    H2 = [O2 + roh * np.array([-v[0], v[2], v[1]]) for v in u]          # mirrored in x, turned 90 deg about x
    Hc = O1 + np.array([d, 0, 0])
    return [('O', O1), ('O', O2), ('H', Hc), ('H', H1[0]), ('H', H1[1]), ('H', H2[0]), ('H', H2[1])]

def points(R):
    ds = list(np.round(np.arange(0.95, R / 2 + 1e-9, 0.05), 3))
    if abs(ds[-1] - R / 2) > 1e-6: ds.append(round(R / 2, 3))
    return ds

if sys.argv[1] == 'geom':
    out = os.path.join(ROOT, 'molecules', 'zundel'); os.makedirs(out, exist_ok=True)
    for R in RS:
        for d in points(R):
            at = geom(R, d)
            json.dump({'name': f'z_R{R:.2f}_d{d:.2f}', 'units': 'angstrom', 'center': False, 'net_charge': 1,
                       'source': f'generated 2026-12-09 (runs_cc/zundel_scan.py): Zundel ion, R(O-O) {R} A, central H at O1-H {d} A, assigned to O1',
                       'atoms': [{'el': e, 'xyz': [round(float(v), 5) for v in p]} for e, p in at],
                       'bonds': [[0, 2, 1], [0, 3, 1], [0, 4, 1], [1, 5, 1], [1, 6, 1]], 'charges': [1, 0, 0, 0, 0, 0, 0]},
                      open(f'{out}/z_R{R:.2f}_d{d:.2f}.json', 'w'))
            print(f'z_R{R:.2f}_d{d:.2f}', ' '.join(f'{e}({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})' for e, p in at[:3]))
elif sys.argv[1] == 'ref':
    from pyscf import gto, scf, mp, cc
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref_zundel'); os.makedirs(out, exist_ok=True)
    for R in ([float(x) for x in sys.argv[2:]] or RS):
        for d in points(R):
            fn = f'{out}/z_R{R:.2f}_d{d:.2f}.out'
            if os.path.exists(fn): continue
            m = gto.M(atom=[(e, tuple(p)) for e, p in geom(R, d)], basis='aug-cc-pvtz', charge=1, unit='angstrom', verbose=0)
            mf = scf.RHF(m).run(conv_tol=1e-10); pt = mp.MP2(mf).set(frozen=2).run()
            c = cc.CCSD(mf).set(frozen=2).run(conv_tol=1e-9); et = c.ccsd_t()
            line = f'R {R:.2f} d {d:.2f}  HF {mf.e_tot:.8f}  MP2 {pt.e_tot:.8f}  CCSD {c.e_tot:.8f}  CCSD(T) {c.e_tot + et:.8f}'
            open(fn, 'w').write(line + '\n'); print(line, flush=True)
