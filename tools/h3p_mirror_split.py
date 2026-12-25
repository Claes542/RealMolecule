"""TWO ELECTRONS SPLIT BY A MIRROR PLANE: H3+ (wall in the proton plane, or a vertical mirror plane), H2, He (2026-12-25).
RealQM 2split with a free (Neumann) partner wall lying in a mirror plane: the electrons are mirror images, so with one even
function phi (int phi^2 = 1 over all space) electron +/- has density 2 phi^2 on its own side, density continuity on the wall holds
by symmetry, and with n = phi^2, s = sign(side) phi^2 the two densities are n+s and n-s. Exactly:
   E = 2 T[phi] + 2 <V_nuc> + (n|n) - (s|s) + V_nn        (2hom, both electrons sharing phi: drop (s|s))
The only difference between split and shared pair is the partner repulsion. phi minimises E (Neumann comes out naturally for even phi).
Numerics: phi in a Gaussian basis (discretisation only); V[s] by FFT with free boundary on a uniform mesh h whose cell faces lie on
the wall, interpolated to an atomic quadrature grid. Checks: mesh ladder, basis ladder, He and H2 against tools/axisym_realqm.py.
Only mirror-plane walls: whether a free wall stays there (e.g. tilts out of the proton plane) is NOT tested here.
usage: python3 tools/h3p_mirror_split.py check | scan | iso   (results: runs_cc/h3p_results.txt)
"""
import sys, numpy as np, scipy.fft as sf
from scipy.ndimage import map_coordinates
from pyscf import gto, scf, dft, fci
import pyscf
def fft_kernel(n, h):   # cell-averaged 1/r, free boundary (doubled box)
    N = 2 * n; i = np.minimum(np.arange(N), N - np.arange(N)) * h
    r = np.sqrt(i[:, None, None]**2 + i[None, :, None]**2 + i[None, None, :]**2)
    r[0, 0, 0] = 1; k = 1 / r; k[0, 0, 0] = 2.3800774 / h
    return sf.rfftn(k, workers=3) * h**3
_K = {}
def solve(atoms, normal=None, h=0.15, L=18.0, basis='aug-cc-pvtz', charge=0, dm0=None, verbose=False):
    """atoms [(el,(x,y,z))] bohr; wall = plane through 0 with this unit axis (0,1,2), None = 2hom. Returns E, parts, dm."""
    m = gto.M(atom=atoms, unit='bohr', basis=basis, charge=charge, spin=0, verbose=0); mf = scf.RHF(m); mf.conv_tol = 1e-8
    if normal is not None:
        g = dft.gen_grid.Grids(m); g.level = 4; g.build(); ao = dft.numint.eval_ao(m, g.coords); sg = np.sign(g.coords[:, normal])
        n = 2 * int(round(L / h / 2)); x = (np.arange(n) - n / 2 + 0.5) * h
        if (n, h) not in _K: _K.clear(); _K[(n, h)] = fft_kernel(n, h)
        P = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3); sgu = np.sign(P[:, normal]).reshape(n, n, n)
        info = {}
        def veff(mol=None, dm=None, *a, **k):
            J = scf.hf.get_jk(m, np.asarray(dm))[0] / 2
            ph2 = np.empty(len(P)); D2 = np.asarray(dm) / 2
            for i in range(0, len(P), 200000): ph2[i:i + 200000] = dft.numint.eval_rho(m, dft.numint.eval_ao(m, P[i:i + 200000]), D2)
            s = ph2.reshape(n, n, n) * sgu; V = sf.irfftn(sf.rfftn(s, (2 * n,) * 3, workers=3) * _K[(n, h)], (2 * n,) * 3, workers=3)[:n, :n, :n]
            Vs = map_coordinates(V, (g.coords / h + n / 2 - 0.5).T, order=3, mode='nearest')
            W = ao.T @ (ao * (g.weights * sg * Vs)[:, None]); W = (W + W.T) / 2
            info.update(ss=float(np.einsum('ij,ji', D2, W)), nn=float(np.einsum('ij,ji', D2, J)), norm=float(ph2.sum() * h**3)); return J - W
        mf.get_veff = veff
    E = mf.kernel(dm0=dm0); dm = mf.make_rdm1(); T = float(np.einsum('ij,ji', dm, m.intor('int1e_kin'))); Vn = float(np.einsum('ij,ji', dm, m.intor('int1e_nuc')))
    Vee = E - T - Vn - m.energy_nuc(); r = dict(E=E, T=T, Vn=Vn, Vee=Vee, Vnn=m.energy_nuc(), virial=-(E - T) / T, conv=mf.converged, **(info if normal is not None else {}))
    return r, dm
def tri(R, d=None):    # equilateral side R in the xy plane; proton 1 on x=0 plane. d: isosceles, base R (protons 2,3), legs d
    H_ = np.sqrt((d or R)**2 - R * R / 4); return [('H', (0, 2 * H_ / 3, 0)), ('H', (-R / 2, -H_ / 3, 0)), ('H', (R / 2, -H_ / 3, 0))]
lin = lambda R: [('H', (0, 0, 0)), ('H', (0, 0, -R)), ('H', (0, 0, R))]
h2 = lambda R: [('H', (0, 0, -R / 2)), ('H', (0, 0, R / 2))]
def show(t, r): print(f'{t:44s} E {r["E"]:.5f} T {r["T"]:.4f} Vn {r["Vn"]:.4f} Vee {r["Vee"]:.4f} Vnn {r["Vnn"]:.4f} -V/T {r["virial"]:.4f} conv {r["conv"]}' + (f' (s|s) {r["ss"]:.4f} norm {r["norm"]:.4f}' if 'ss' in r else ''), flush=True)
def fcie(atoms, charge, basis='aug-cc-pvtz'):
    m = gto.M(atom=atoms, unit='bohr', basis=basis, charge=charge, verbose=0); mf = scf.RHF(m).run(); return fci.FCI(mf).kernel()[0]
def scan(name, geo, normal, charge, Rs, **k):
    E = []; dm = None
    for R in Rs: r, dm = solve(geo(R), normal, charge=charge, dm0=dm, **k); E.append(r['E'])
    i = int(np.argmin(E)); j = min(max(i, 1), len(Rs) - 2); c = np.polyfit(Rs[j - 1:j + 2], E[j - 1:j + 2], 2); Rm = -c[1] / 2 / c[0]
    print(f'{name:44s} R_min {Rm:.3f}  E {np.polyval(c, Rm):.5f}  interior {0 < i < len(Rs) - 1}  ' + ' '.join(f'{R:.2f}:{e:.5f}' for R, e in zip(Rs, E)), flush=True); return Rm, np.polyval(c, Rm)
if __name__ == '__main__':
    t = sys.argv[1]
    if t == 'check':
        for hh in (0.2, 0.15, 0.1): show(f'He split h {hh}', solve([('He', (0, 0, 0))], 2, h=hh, L=12)[0])
        for hh in (0.2, 0.15, 0.1): show(f'H2 R1.4 wall across bond h {hh}', solve(h2(1.4), 2, h=hh)[0])
        for hh in (0.2, 0.15, 0.1): show(f'H3+ R1.65 wall in proton plane h {hh}', solve(tri(1.65), 2, charge=1, h=hh)[0])
        for b in ('cc-pvdz', 'aug-cc-pvtz', 'aug-cc-pvqz'): show(f'H3+ R1.65 proton plane {b}', solve(tri(1.65), 2, charge=1, basis=b)[0])
        show('H3+ box 24', solve(tri(1.65), 2, charge=1, L=24)[0])
    if t == 'scan':
        a, b = np.arange(1.2, 1.61, .1), np.arange(1.4, 1.91, .1)
        scan('H2 2hom', h2, None, 0, a); scan('H2 wall across bond', h2, 2, 0, a); scan('H2 wall contains both protons', h2, 0, 0, a)
        scan('H3+ triangle 2hom', tri, None, 1, b); scan('H3+ triangle, wall = proton plane', tri, 2, 1, b)
        scan('H3+ triangle, vertical mirror wall', tri, 0, 1, b)
        scan('H3+ line 2hom', lin, None, 1, b); scan('H3+ line, wall through middle proton', lin, 2, 1, b); scan('H3+ line, wall contains axis', lin, 0, 1, b)
        for n, g, q, Rs in (('H2', h2, 0, a), ('H3+ triangle', tri, 1, b)):
            E = [fcie(g(R), q) for R in Rs]; i = int(np.argmin(E)); c = np.polyfit(Rs[i-1:i+2], E[i-1:i+2], 2); R = -c[1]/2/c[0]; print(f'{n} FCI/aug-cc-pvtz (reference) R {R:.3f} E {np.polyval(c, R):.5f}', flush=True)
    if t == 'iso':   # does the triangle distort? base R, legs d
        for nm, ax in (('wall = proton plane', 2), ('vertical mirror wall', 0)):
            for R in (1.4, 1.6, 1.8, 2.0): print(nm, f'base {R}', ' '.join(f'leg {d}:{solve(tri(R, d), ax, charge=1, h=0.2)[0]["E"]:.5f}' for d in (1.4, 1.5, 1.6, 1.7, 1.8, 2.0)), flush=True)
