"""IS THE PAIR'S DENSITY (a+b)^2 ?  (2026-12-31, Claes: "a pair is two functions sharing a domain and psi = psi_1 + psi_2?")

RealQM's house formulation is ONE scalar field, Psi = sum_i psi_i, with the total density Psi^2.  For DISJOINT
supports ab = 0 and Psi^2 = a^2 + b^2, so the sum form is exact.  For the GVB/overlap pair energy actually used
in realqm_h2_pair.tex the state is the normalised symmetric two-electron product
    Phi(1,2) = [a(1)b(2) + b(1)a(2)] / sqrt(2(s_a s_b + s^2)),
whose one-particle density is
    rho_pair = [a^2 s_b + b^2 s_a + 2 s a b] / (s_a s_b + s^2)       (integrates to 2)
which is NOT (a+b)^2 / norm = [a^2 + b^2 + 2ab] / (s_a + s_b + 2s) unless s = 1.  This measures the difference
on the actual converged solution at R = 1.4.
"""
import sys, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian

import os
h, L, SOFT, R = 0.1, 12.0, 0.0285, float(os.environ.get("RR","1.4"))
g = Grid(L, L, h, zmin=-L); Sst = stiffness(g); Vc = g.V
mir = (np.arange(g.nz)[::-1][:, None]*g.nr + np.arange(g.nr)[None, :]).ravel()
Lap = laplacian(g).tolil(); rr = np.sqrt(g.Z**2+g.R**2).ravel()
bnd = np.zeros(g.N, bool)
bnd[g.idx(0, np.arange(g.nr))] = True; bnd[g.idx(g.nz-1, np.arange(g.nr))] = True
bnd[g.idx(np.arange(g.nz), g.nr-1)] = True
for k in np.where(bnd)[0]: Lap.rows[k] = [k]; Lap.data[k] = [1.0]
LU = splu(Lap.tocsc())
def Pf(d, q):
    b = 4*np.pi*d*Vc; b[bnd] = q/rr[bnd]; return LU.solve(b)
Knuc = kernel_potential(g, [(-R/2, 1.0), (R/2, 1.0)], SOFT)
Hone = (Sst + sp.diags(-Knuc*Vc)).tocsr()

def energy(y, grad=True):
    a = y; b = y[mir]
    sa = float(np.sum(a*a*Vc)); sb = float(np.sum(b*b*Vc)); s = float(np.sum(a*b*Vc))
    Ha = Hone@a; Hb = Hone@b
    haa = float(a@Ha); hbb = float(b@Hb); hab = float(a@Hb)
    Paa = Pf(a*a, sa); Pbb = Pf(b*b, sb); Pab = Pf(a*b, s)
    J = float(np.sum(a*a*Pbb*Vc)); K = float(np.sum(a*b*Pab*Vc))
    Nn = haa*sb + hbb*sa + 2*s*hab + J + K; Dn = sa*sb + s*s
    E = Nn/Dn
    if not np.isfinite(E) or Dn <= 1e-12:
        return (1e6, np.zeros_like(y)) if grad else (1e6, None)
    if not grad: return E, dict(a=a, b=b, sa=sa, sb=sb, s=s, Dn=Dn)
    ga = 2*(sb*Ha + hbb*Vc*a + hab*Vc*b + s*Hb + Pbb*Vc*a + Pab*Vc*b) - E*2*(sb*Vc*a + s*Vc*b)
    gb = 2*(sa*Hb + haa*Vc*b + hab*Vc*a + s*Ha + Paa*Vc*b + Pab*Vc*a) - E*2*(sa*Vc*b + s*Vc*a)
    return E, (ga + gb[mir])/Dn

x0 = np.exp(-np.sqrt((g.Z+R/2)**2 + g.R**2)).ravel(); x0 /= np.sqrt(np.sum(x0*x0*Vc))
r = minimize(lambda y: energy(y), x0, jac=True, method='L-BFGS-B',
             options=dict(maxiter=6000, gtol=1e-11, ftol=1e-16))
E, d = energy(r.x, grad=False)
a, b, sa, sb, s, Dn = d['a'], d['b'], d['sa'], d['sb'], d['s'], d['Dn']
S = s/np.sqrt(sa*sb)
print(f'R={R}  E={E+1/R:+.6f}  S={S:.4f}   (gate: -1.152187 at 1.4, -1.120938 at 2.0, -1.047920 at 3.0)')

rho_pair = (a*a*sb + b*b*sa + 2*s*a*b)/Dn
rho_sum  = 2.0*(a+b)**2/(sa + sb + 2*s)          # Psi = a+b, normalised to 2 electrons
print(f'  INT rho_pair dV = {np.sum(rho_pair*Vc):.6f}   INT rho_sum dV = {np.sum(rho_sum*Vc):.6f}')
l1 = float(np.sum(np.abs(rho_pair - rho_sum)*Vc))
print(f'  L1 difference INT |rho_pair - rho_sum| dV = {l1:.6f} electrons  ({50*l1:.2f} % of the 2 electrons)')
print(f'  max |diff| = {np.max(np.abs(rho_pair-rho_sum)):.5f}   at midplane: '
      f'rho_pair {rho_pair[g.idx(g.nz//2-1, 0)]:.5f} vs rho_sum {rho_sum[g.idx(g.nz//2-1,0)]:.5f}')
# where the cross term differs: coefficient 2s/Dn vs 2/(sa+sb+2s)
print(f'  cross-term coefficient: pair 2s/Dn = {2*s/Dn:.5f},  sum 2/(sa+sb+2s) = {2/(sa+sb+2*s):.5f}')
print(f'  the two coincide only at S=1 (a=b); here S={S:.4f}')

# ---- normalisation: is it fixed, and does the energy care?
print(f'\n  NORMALISATION at the converged solution: s_a = {sa:.8f}  s_b = {sb:.8f}  '
      f'(equal by the mirror constraint b = mirror(a))')
print(f'  raw overlap s = {s:.8f},  normalised S = s/sqrt(s_a s_b) = {S:.6f}')
for lam in (0.5, 1.0, 2.0, 7.3):
    Ei, _ = energy(lam*r.x, grad=False)
    print(f'    a -> {lam}*a (and b with it):  E = {Ei + 1/R:+.10f}')
# independent rescaling of a and b is also a gauge: build it by hand
aa, bb = a.copy(), b.copy()
for la, lb in ((1.0, 1.0), (3.0, 0.2)):
    A, B = la*aa, lb*bb
    sA = float(np.sum(A*A*Vc)); sB = float(np.sum(B*B*Vc)); sx = float(np.sum(A*B*Vc))
    HA = Hone@A; HB = Hone@B
    JJ = float(np.sum(A*A*Pf(B*B, sB)*Vc)); KK = float(np.sum(A*B*Pf(A*B, sx)*Vc))
    Ei = (float(A@HA)*sB + float(B@HB)*sA + 2*sx*float(A@HB) + JJ + KK)/(sA*sB + sx*sx)
    print(f'    a -> {la}*a, b -> {lb}*b INDEPENDENTLY:  E = {Ei + 1/R:+.10f}  '
          f'S = {sx/np.sqrt(sA*sB):.6f}')

# ---- is the denominator the NORM OF THE COMBINATION?  <Phi|Phi> for Phi = [a(1)b(2)+b(1)a(2)]/sqrt(2(s_a s_b+s^2))
# <ab+ba|ab+ba> = s_a s_b + s^2 + s^2 + s_b s_a = 2(s_a s_b + s^2), so the stated normaliser is exactly right.
lhs = 2*(sa*sb + s*s)
print(f'\n  <ab+ba|ab+ba> = s_a s_b + 2 s^2 + s_b s_a = {sa*sb + 2*s*s + sb*sa:.10f}')
print(f'  2 (s_a s_b + s^2)                        = {lhs:.10f}   <- the denominator of eq (1), times 2')
print(f'  so <Phi|Phi> = 1 exactly, by ONE condition on the COMBINATION, not two on a and b.')
print(f'  INT rho dV = {np.sum(rho_pair*Vc):.10f}  (two electrons)')
print(f'  number of normalisation constraints: 1 (on Phi).  Individual norms s_a, s_b: FREE.')
