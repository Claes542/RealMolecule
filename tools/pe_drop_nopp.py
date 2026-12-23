"""Proton-electron liquid drop WITHOUT a proton-proton strong interaction (2026-12-23).

Densities: n = all A protons (ONE species, spin 1/2), m = electrons (A-Z), x = m/n. Compact electrons (T_e = 0).
Bulk energy density
    eps(n, m) = tau(n) + n W(u) phi(x),   u = n/n0,   W(u) = a u + b u^s,   phi(x) = x (2 x0 - x) / x0^2,
so phi(0) = 0: with no electrons present the protons have kinetic and Coulomb energy only (no p-p strong force,
attractive or repulsive). Expanded, n W phi = (W/x0^2)(2 x0 m - m^2/n): a short-range p-e attraction and an
electron-crowding repulsion; the u^s part of W is the short-range repulsion that saturates the drop.
W is fitted with the one-species proton kinetic energy to nuclear matter at x = x0 (-16 MeV at n0 = 0.16 fm^-3,
zero pressure, incompressibility 230 MeV). Surface (Cg |grad n|^2), Coulomb and Slater exchange of the net charge
n - m, radial grid and L-BFGS solver: as tools/pe_liquid_drop.py (imported).
x0 and Cg were fitted to the binding energies of O16, Ca40, Ca48, Fe56, Zr90, Sn120, Sn132, Pb208
(Nelder-Mead on the rms): x0 = 0.52362, Cg = 74.04 MeV fm^5.

usage: python3 tools/pe_drop_nopp.py            # bulk numbers, binding energies (vs the p+n drop), stability line
       python3 tools/pe_drop_nopp.py fit        # refit x0 and Cg
"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares, minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pe_liquid_drop as P

n0, tkin = P.n0, P.tkin
EPS_PN = P.epsb                                       # the standard p+n functional, for comparison
X0, CG = 0.52362, 74.04
NUC = P.NUC[1:] + [('Ca48', 20, 28, 415.99), ('Sn132', 50, 82, 1102.85)]
VALLEY = [(56, 26), (90, 40), (120, 50), (208, 82)]
DMNP = 0.782                                          # m_n - m_p - m_e (MeV)

def fitW():
    def EA(n, a, b, s): u = n/n0; return tkin(n)/n + a*u + b*u**s
    def r(q):
        E = EA(n0, *q); h = 1e-4; Pr = (EA(n0+h, *q) - EA(n0-h, *q))/(2*h)
        K = 9*n0**2*(EA(n0+1e-3, *q) - 2*E + EA(n0-1e-3, *q))/1e-6
        return [E + 16, Pr, (K - 230)/10]
    return least_squares(r, [-150, 80, 1.5]).x
a, b, s = fitW()

def use(mode, x0=X0):
    if mode == 'pn': P.epsb = EPS_PN; return
    def epsb(nP, nN):
        nP = np.maximum(nP, 0); m = np.maximum(nN, 0); n = nP + m + 1e-30; u = n/n0; x = m/n
        return tkin(n) + n*(a*u + b*u**s)*x*(2*x0 - x)/x0**2
    P.epsb = epsb

def binding(args):
    mode, x0, Cg, Z, N = args
    use(mode, x0); nP, nN, p, k = P.solve(Z, N, Cg); return -p['E']

def rms_fit(pool, mode, x0, Cg):
    B = pool.map(binding, [(mode, x0, Cg, Z, N) for _, Z, N, _ in NUC])
    d = np.array(B) - np.array([q[3] for q in NUC]); return np.sqrt((d**2).mean()), d

if __name__ == '__main__':
    with Pool(min(8, os.cpu_count())) as pool:
        if len(sys.argv) > 1 and sys.argv[1] == 'fit':
            f = lambda q: rms_fit(pool, 'nopp', *q)[0]
            res = minimize(f, [0.525, 70], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=0.05, maxfev=45))
            print('fit x0 %.5f Cg %.2f rms %.2f' % (*res.x, res.fun)); sys.exit()
        W1 = a + b; Tp = tkin(n0)/n0
        print('bulk at n0, x = x0 = %.4f: W = a u + b u^s with a %.2f b %.2f s %.4f (MeV per nucleon)' % (X0, a, b, s))
        print('  p-e attraction %.1f  short-range repulsion %+.1f  proton kinetic %+.2f  total %.2f' % (a, b, Tp, Tp + W1))
        print('  symmetry energy S = %.1f MeV; matter with x = 1 (one electron per proton): %+.1f MeV per nucleon; '
              'protons only (x = 0): %+.1f' % (-W1/(4*X0**2), Tp + W1*(2*X0 - 1)/X0**2, Tp))
        print('  Coulomb: one pair at n0^(-1/3) = %.2f fm: %.2f MeV' % (n0**(-1/3), P.e2*n0**(1/3)))
        for mode, x0, Cg in [('pn', None, 70.0), ('nopp', X0, CG)]:
            r, d = rms_fit(pool, mode, x0, Cg)
            print('%-4s Cg %.2f  rms %.2f MeV | ' % (mode, Cg, r) + ' '.join('%s %+.1f' % (q[0], v) for q, v in zip(NUC, d)), flush=True)
        for mode, x0, Cg in [('pn', None, 70.0), ('nopp', X0, CG)]:
            jobs = [(mode, x0, Cg, Z, A - Z) for A, Zm in VALLEY for Z in range(Zm - 6, Zm + 7, 3)]
            B = dict(zip([(j[3] + j[4], j[3]) for j in jobs], pool.map(binding, jobs)))
            out = []
            for A, Zm in VALLEY:
                Zs = np.arange(Zm - 6, Zm + 7, 3); M = np.array([-B[(A, Z)] - DMNP*Z for Z in Zs])
                c = np.polyfit(Zs, M, 2); out.append('A %d: Z* %.1f (measured %d)' % (A, -c[1]/(2*c[0]), Zm))
            print('%-4s stability line  ' % mode + '; '.join(out), flush=True)
