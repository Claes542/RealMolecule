"""HOW MUCH OF THE WALL'S AVOIDANCE DO REAL ELECTRONS USE? (2026-12-25) At the exact density rho of a two-electron singlet, a wall in the symmetry
plane (one electron on each side, P = 2 rho_L rho_R symmetrised) lowers V_ee from J/2 to J/2 - (s rho|s rho)/4, s = sign(z): the wall's gain.
lambda = real gain / wall gain. Real gain = J/2 - V_ee and cost = T - T_vW from full CI (tools/avoidance_balance.py). (s rho|s rho) by a Legendre
expansion about the midpoint (odd l); the even-l sum must return J (control). usage: python3 avoidance_wall.py [basis] -> table"""
import sys, numpy as np; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from pyscf import gto, scf, fci, ao2mo, dft
from numpy.polynomial.legendre import leggauss
basis = sys.argv[1] if len(sys.argv) > 1 else 'aug-cc-pvtz'
def state(atom):
    m = gto.M(atom=atom, basis=basis, unit='bohr', verbose=0); mf = scf.RHF(m).run(conv_tol=1e-11); C = mf.mo_coeff; n = C.shape[1]
    s = fci.direct_spin0.FCI(m); s.conv_tol = 1e-11; s.max_cycle = 200; e, v = s.kernel(C.T@mf.get_hcore()@C, ao2mo.kernel(m, C), n, 2); d = C@s.make_rdm1(v, n, 2)@C.T
    T = np.einsum('ij,ji', m.intor('int1e_kin'), d); U = e-T-np.einsum('ij,ji', m.intor('int1e_nuc'), d); J = .5*np.einsum('ij,ji', mf.get_j(m, d), d)
    g = dft.gen_grid.Grids(m); g.atom_grid = (150, 770); g.prune = None; g.build(); Tw = 0
    for i in range(0, len(g.coords), 20000):
        r = dft.numint.eval_rho(m, dft.numint.eval_ao(m, g.coords[i:i+20000], deriv=1), d, xctype='GGA'); ok = r[0] > 1e-13; Tw += (g.weights[i:i+20000][ok]*(r[1:, ok]**2).sum(0)/r[0, ok]/8).sum()
    return m, d, J, U, T-Tw
def halves(m, d, R, L=100):
    ed = [0.]; a = R/2
    if a: ed = list(a*(1-(1-np.linspace(0, 1, 13))**2)); ed += list(a+22*np.linspace(0, 1, 31)[1:]**2)
    else: ed = list(20*np.linspace(0, 1, 40)**2)
    g, w = leggauss(10); r = np.concatenate([(b-c)/2*g+(b+c)/2 for c, b in zip(ed, ed[1:])]); wr = np.concatenate([(b-c)/2*w for c, b in zip(ed, ed[1:])])
    t, wt = leggauss(16); me = 1-np.linspace(0, 1, 14)[::-1]**2; mu = np.concatenate([(b-c)/2*t+(b+c)/2 for c, b in zip(me, me[1:])]); wm = np.concatenate([(b-c)/2*wt for c, b in zip(me, me[1:])])   # mu in (0,1), fine near 1
    P = np.array([[rr*np.sqrt(1-x*x), 0, rr*x] for rr in r for x in mu]); rho = np.concatenate([dft.numint.eval_rho(m, dft.numint.eval_ao(m, P[i:i+20000]), d) for i in range(0, len(P), 20000)]).reshape(len(r), len(mu))
    lo, hi = np.log(np.minimum.outer(r, r)), np.log(np.maximum.outer(r, r)); p0, p1 = np.ones_like(mu), mu; even = odd = 0; tr = []
    for l in range(L+1):
        f = (2*l+1)*(rho*wm*p0).sum(1); q = wr*r*r*f; v = (4*np.pi/(2*l+1))**2*q@np.exp(l*lo-(l+1)*hi)@q
        if l % 2: odd += v
        else: even += v
        if l in (L//2, L//2+1, L-1, L): tr.append(v/4)
        p0, p1 = p1, ((2*l+3)*mu*p1-(l+1)*p0)/(l+2)
    return even, odd/4, max(tr[-2:])
print(f'{basis}. Ha\n system    real gain  cost    | wall gain  lambda=real/wall  cost/gain | J: Legendre/analytic  last l term')
for R in [0, .7, 1., 1.4, 1.8, 2.2, 2.6, 3., 3.5, 4., 5., 6., 8.]:
    m, d, J, U, Tc = state(f'H 0 0 {-R/2}; H 0 0 {R/2}' if R else 'He 0 0 0'); ev, wg, last = halves(m, d, R); ga = J/2-U
    print(f' {"H2 %.1f" % R if R else "He    "}    {ga:.5f}  {Tc:.5f} |  {wg:.5f}   {ga/wg:.3f}            {Tc/ga:.3f}     | {ev/2/J:.5f}  {last:.1e}', flush=True)
