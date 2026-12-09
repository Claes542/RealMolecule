"""
GVB (Coulson-Fischer) SIGMA PAIR for H-F on the axisym grid (2026-12-09). Same model as hf_mix_axisym.py ('hf21'):
pseudo-F +3 (r_c 0.4899), 2e lone-pair domain behind F (z < 0, 2hom, SCF eigen solve), bond pair in z > 0 as
TWO NON-ORTHOGONAL one-electron functions a, b (singlet, spatial part a(1)b(2) + b(1)a(2)):
  E_pair = [h_aa s_b + h_bb s_a + 2 s h_ab + J + K] / (s_a s_b + s^2),   s_a=<a|a>, s_b=<b|b>, s=<a|b>
  h = T + V_ext, V_ext = -K_nuc + 2 P_back ; J = (aa|bb), K = (ab|ab)
  pair density rho = (a^2 s_b + b^2 s_a + 2 s a b) / (s_a s_b + s^2)   (2 electrons)
a = b -> 2hom (= RHF pair); disjoint a, b -> Heitler-London (2split). Between the pairs: classical Coulomb only.
Minimised by L-BFGS with the analytic gradient (checked against finite differences), alternated with the back pair.
stdQM GVB on RealQM's grid: a success says what the pair needs, not that RealQM yields it.
usage: python3 hf_gvb_axisym.py [h=0.1] [rcF=0.4899]
"""
import sys, os, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import axisym_linear as AL
from axisym_realqm import masked_stiffness

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); rcF = float(o.get('rcF', 0.4899)); R = 1.7325; L = float(o.get('L', 12)); AU2D = 2.541746
NUC = [('F', 0.0, 3, rcF), ('H', R, 1, 0)]

# references and starting point: 2hom and 2split (hf21) on the same grid
ho = AL.Linear(NUC, [('Fback', 2), ('bond', 2)], [(0.0, 'fixed')], h=h, L=L, hfix=R, name='hf_hom'); eh = ho.scf()
sp_ = AL.Linear(NUC, [('Fback', 2), ('Fbond', 1), ('H', 1)], [(0.0, 'fixed'), (0.5 * R + 0.5 * rcF, 'free')], h=h, L=L, hfix=R, name='hf_split')
sp_.relax(verbose=False); es = sp_.scf()
g = ho.g; Vc = g.V; zc = ho.zc
def mu_of(rhos): return (sum(n['Z'] * n['z'] for n in ho.nuclei) - sum(float(np.sum(zc * r * Vc)) for r in rhos)) * AU2D
muh = mu_of([d['n'] * u ** 2 for d, u in zip(ho.domains, ho.u)]); mus = mu_of([d['n'] * u ** 2 for d, u in zip(sp_.domains, sp_.u)])
print(f'2hom   E {eh["E"]:.6f}  mu {muh:+.3f} D', flush=True)
print(f'2split E {es["E"]:.6f}  mu {mus:+.3f} D  (plane {sp_.pk[1] * sp_.h:.3f})', flush=True)

Mb = (zc < 0) & ho.ok; Mp = (zc > 0) & ho.ok
Sb = masked_stiffness(g, Mb); Sp = masked_stiffness(g, Mp); kb = np.where(Mb)[0]; kp = np.where(Mp)[0]
solveP, bnd, rrf = ho.solveP, ho.bnd, ho.rrf
def Pf(f, q):
    """potential of the charge density f (per volume) whose total is q"""
    b = 4 * np.pi * f * Vc; b[bnd] = q / rrf[bnd]; return solveP(b)
Sred = Sp[kp][:, kp]; n_p = len(kp)

def pair(x, Vext, grad=True):
    a = np.zeros(g.N); b = np.zeros(g.N); a[kp] = x[:n_p]; b[kp] = x[n_p:]
    sa, sb, s = float(np.sum(a * a * Vc)), float(np.sum(b * b * Vc)), float(np.sum(a * b * Vc))
    Ha = Sp @ a + Vext * Vc * a; Hb = Sp @ b + Vext * Vc * b
    haa, hbb, hab = float(a @ Ha), float(b @ Hb), float(a @ Hb)
    Paa, Pbb, Pab = Pf(a * a, sa), Pf(b * b, sb), Pf(a * b, s)
    J = float(np.sum(a * a * Pbb * Vc)); K = float(np.sum(a * b * Pab * Vc))
    Nn = haa * sb + hbb * sa + 2 * s * hab + J + K; Dn = sa * sb + s * s; E = Nn / Dn
    if not grad: return E, dict(a=a, b=b, sa=sa, sb=sb, s=s, Dn=Dn)
    ga = 2 * (sb * Ha + hbb * Vc * a + hab * Vc * b + s * Hb + Pbb * Vc * a + Pab * Vc * b) - E * 2 * (sb * Vc * a + s * Vc * b)
    gb = 2 * (sa * Hb + haa * Vc * b + hab * Vc * a + s * Ha + Paa * Vc * b + Pab * Vc * a) - E * 2 * (sa * Vc * b + s * Vc * a)
    return E, np.concatenate([ga[kp], gb[kp]]) / Dn

def back_E(ub):
    return 2 * float(ub @ (Sb @ ub)) - 2 * float(np.sum(ho.K * ub * ub * Vc)) + float(np.sum(Pf(ub * ub, 1.0) * ub * ub * Vc))

# --- checks: a = b = the 2hom bond function must give the 2hom energy; gradient vs finite differences
ub = ho.u[0].copy(); Vext = -ho.K + 2 * Pf(ub * ub, 1.0)
x_h = np.concatenate([ho.u[1][kp], ho.u[1][kp]])
Ech = pair(x_h, Vext, grad=False)[0] + back_E(ub) + ho.Vnn
print(f'check a=b=2hom bond: E {Ech:.6f}  vs 2hom {eh["E"]:.6f}  (diff {Ech - eh["E"]:+.2e})', flush=True)
x0 = np.concatenate([(sp_.u[1] + 0.3 * sp_.u[2])[kp], (sp_.u[2] + 0.3 * sp_.u[1])[kp]])
E0, g0 = pair(x0, Vext); rng = np.random.default_rng(1); worst = 0.0
for i in rng.choice(np.where(np.abs(x0) > 1e-3 * np.abs(x0).max())[0], 6, replace=False):
    d = 1e-5 * max(1.0, abs(x0[i])); xp = x0.copy(); xm = x0.copy(); xp[i] += d; xm[i] -= d
    fd = (pair(xp, Vext, False)[0] - pair(xm, Vext, False)[0]) / (2 * d); worst = max(worst, abs(fd - g0[i]) / max(abs(fd), 1e-8))
print(f'gradient check: worst relative error {worst:.1e} over 6 components', flush=True)

# --- alternate: GVB pair (L-BFGS) <-> back pair (eigen solve in the pair density's potential)
x = x0; Eold = None; lam = None
for outer in range(30):
    r = minimize(lambda y: pair(y, Vext), x, jac=True, method='L-BFGS-B', options=dict(maxiter=3000, gtol=1e-9, ftol=1e-14))
    x = r.x; Ep, d = pair(x, Vext, grad=False); a, b = d['a'], d['b']
    rho = (a * a * d['sb'] + b * b * d['sa'] + 2 * d['s'] * a * b) / d['Dn']
    Veff = -ho.K + Pf(ub * ub, 1.0) + Pf(rho, 2.0)
    ub, lam = ho.eig(Sb, Veff, kb, ub, lam)
    Vext = -ho.K + 2 * Pf(ub * ub, 1.0)
    Ep = pair(x, Vext, grad=False)[0]; E = Ep + back_E(ub) + ho.Vnn
    Sn = d['s'] / np.sqrt(d['sa'] * d['sb'])
    print(f'  outer {outer}: E {E:.6f}  S {Sn:.3f}  (L-BFGS {r.nit} it)', flush=True)
    if Eold is not None and abs(E - Eold) < 1e-7: break
    Eold = E
mu = mu_of([2 * ub * ub, rho])
za = float(np.sum(zc * a * a * Vc) / d['sa']); zb = float(np.sum(zc * b * b * Vc) / d['sb'])
print(f'GVB    E {E:.6f}  mu {mu:+.3f} D  overlap S {Sn:.3f}  centroids a {za:.3f}  b {zb:.3f} (F 0, H {R}) | exp mu +1.82 D')
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'hf_gvb_h{h}.npz'), a=a, b=b, ub=ub, rho=rho, E=E, mu=mu, S=Sn)
