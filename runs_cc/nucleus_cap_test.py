"""1D test: replace the omega repulsion by a nucleon-volume cap. Penalty E_cap = K/2 int max(n-n0,0)^2, n = A rho.
K -> inf is the hard cap n <= n0. Attraction: -ga exp(-r/a)/r, a=1.4. Coulomb as before."""
import sys; sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
import nucleus_1d_yukawa as N, numpy as np, warnings
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import least_squares
warnings.filterwarnings('ignore')
r, h, NG, HB2M = N.r, N.h, N.NG, N.HB2M
def solve(A, Z, ga, n0, K, a=1.4, it=30000, tol=1e-7, mix=None):
    mix = mix or min(0.2, 300.0/K)
    c = 1 - 1/A; u = r*np.exp(-r/1.5); u /= np.sqrt(np.sum(u*u)*h); Eold = 0
    for k in range(it):
        rho = (u/r)**2/(4*np.pi); n = A*rho
        Vmf = -(A-1)*ga*N.yuk_pot(rho, a) + (Z*(Z-1)/A)*N.E2*N.coul_pot(rho) + K*np.maximum(n-n0, 0)
        d = c*HB2M*2/h**2 + Vmf; e = -c*HB2M/h**2*np.ones(NG-1)
        w, v = eigh_tridiagonal(d, e, select='i', select_range=(0, 0))
        un = np.abs(v[:, 0]); un /= np.sqrt(np.sum(un*un)*h)
        u = np.sqrt(mix*un**2 + (1-mix)*u**2); u /= np.sqrt(np.sum(u*u)*h)
        rho = (u/r)**2/(4*np.pi); n = A*rho
        du = np.diff(np.concatenate([[0], u, [0]]))/h; T = A*c*HB2M*np.sum(du*du)*h
        VN = -0.5*A*(A-1)*ga*np.sum(rho*N.yuk_pot(rho, a)*4*np.pi*r*r)*h
        VC = 0.5*Z*(Z-1)*N.E2*np.sum(rho*N.coul_pot(rho)*4*np.pi*r*r)*h
        Ecap = 0.5*K*np.sum(np.maximum(n-n0, 0)**2*4*np.pi*r*r)*h
        E = T + VN + VC + Ecap
        if abs(E-Eold) < tol and k > 50: break
        Eold = E
    rm = np.sqrt(c*np.sum(u*u*r*r)*h)
    return dict(E=E, T=T, VN=VN, VC=VC, Ecap=Ecap, rm=rm, nmax=n.max(), it=k)
EXP = dict(d=(-2.2246, 1.97), t=(-8.482, 1.62), h3=(-7.718, 1.79), a=(-28.296, 1.494))
mode = sys.argv[1]
if mode == 'fit':
    for K in [float(x) for x in sys.argv[2:]]:
        def res(p):
            ga, n0 = np.exp(p); s = solve(4, 2, ga, n0, K)
            return [(s['E']-EXP['a'][0])/EXP['a'][0], (s['rm']-EXP['a'][1])/EXP['a'][1]]
        f = least_squares(res, np.log([66.9, 0.159]), max_nfev=80); ga, n0 = np.exp(f.x)
        al = solve(4, 2, ga, n0, K); t = solve(3, 1, ga, n0, K); he = solve(3, 2, ga, n0, K); d = solve(2, 1, ga, n0, K)
        print(f'K={K:g} MeV fm^6: ga={ga:.2f} MeV fm  n0={n0:.4f} fm^-3  resid {np.round(f.fun,4)}')
        for nm, s, ex in [('alpha', al, EXP['a']), ('triton', t, EXP['t']), ('He-3', he, EXP['h3']), ('deut(H)', d, EXP['d'])]:
            print(f'   {nm:8s} E {s["E"]:8.3f} (exp {ex[0]:7.3f})  r {s["rm"]:.3f} ({ex[1]})  nmax {s["nmax"]:.4f}  Ecap {s["Ecap"]:.3f}  it {s["it"]}')
        print(f'   He3-t {he["E"]-t["E"]:.3f} (exp 0.764)', flush=True)
