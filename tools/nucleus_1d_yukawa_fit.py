import nucleus_1d_yukawa as N, numpy as np, warnings
warnings.filterwarnings('ignore')
from scipy.optimize import least_squares
# experiment: binding (MeV), point-nucleon rms (fm) from charge radii (proton 0.8409, neutron r^2 -0.1161)
EXP = dict(d=(-2.2246, 1.97), t=(-8.482, 1.62), h3=(-7.718, 1.79), a=(-28.296, 1.494))
a, out = 1.4, []
for b in [0.3, 0.45, 0.6]:
    def res(p):
        ga, gr = np.exp(p); s = N.solve(4, 2, ga, a, gr, b)
        return [(s['E']-EXP['a'][0])/EXP['a'][0], (s['rm']-EXP['a'][1])/EXP['a'][1]]
    fit = least_squares(res, np.log([150.0, 300.0]), x_scale=1.0, max_nfev=60)
    ga, gr = np.exp(fit.x)
    al = N.solve(4, 2, ga, a, gr, b); t = N.solve(3, 1, ga, a, gr, b); h3 = N.solve(3, 2, ga, a, gr, b)
    Ed, rd = N.exact_d(ga, a, gr, b); dH = N.solve(2, 1, ga, a, gr, b)
    print(f'b={b}: ga={ga:.1f} MeV fm, gr={gr:.1f} MeV fm  (fit resid {np.round(fit.fun,4)})')
    print(f'   alpha  E {al["E"]:8.3f} (exp -28.296)  r {al["rm"]:.3f} (1.494)   [fitted]')
    print(f'   triton E {t["E"]:8.3f} (exp  -8.482)  r {t["rm"]:.3f} (1.62)')
    print(f'   He-3   E {h3["E"]:8.3f} (exp  -7.718)  r {h3["rm"]:.3f} (1.79)   t-He3 diff {h3["E"]-t["E"]:.3f} (exp 0.764)')
    print(f'   deut   E {Ed:8.3f} exact (exp -2.225) r {rd:.3f} (1.97)   [Hartree {dH["E"]:.3f}]', flush=True)

# --- spin dependence (2026-12-18): A=3,4 s-shell pairs are half triplet (S=1,T=0), half singlet (S=0,T=1), so they
# see only the average g = ga fitted above. The deuteron (pure triplet) fixes g_t = ga + delta; singlet g_s = ga - delta.
from scipy.optimize import brentq
b = 0.45
def res(p):
    ga, gr = np.exp(p); s = N.solve(4, 2, ga, a, gr, b)
    return [(s['E']-EXP['a'][0])/EXP['a'][0], (s['rm']-EXP['a'][1])/EXP['a'][1]]
ga, gr = np.exp(least_squares(res, np.log([150.0, 300.0]), max_nfev=60).x)
gt = brentq(lambda g: N.exact_d(g, a, gr, b)[0] - EXP['d'][0], ga, 400); gs = 2*ga - gt
Ed, rd = N.exact_d(gt, a, gr, b)
rr = np.linspace(1e-4, 40, 400001); hh = rr[1]-rr[0]; V = -gs*np.exp(-rr/a)/rr + gr*np.exp(-rr/b)/rr
u = np.zeros_like(rr); u[1] = hh
for i in range(1, len(rr)-1): u[i+1] = 2*u[i] - u[i-1] + hh*hh*V[i]/(2*N.HB2M)*u[i]
i = len(rr)-2; a_s = rr[i] - u[i]/((u[i+1]-u[i-1])/(2*hh))
print(f'spin: g_t {gt:.1f} g_s {gs:.1f} MeV fm | deuteron E {Ed:.4f} r {rd:.3f} (1.97) | singlet a_s {a_s:.1f} fm (nn -18.9)')
