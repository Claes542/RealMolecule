"""
LINEAR H-O-H with ORTHOGONALITY instead of territorial walls (2027-01-01).

The one-variable companion to h2o_linear_axisym.py.  Same grid, same pseudo-oxygen (O +6 at z=0, the
1s^2 frozen inside r_c, hard exclusion, Neumann on the sphere), same bare protons at z = +-R, same four
2hom domains (two O-H bond pairs, two lone-pair halves).  ONE change: the domains are no longer masked
regions separated by a cone and a midplane.  All four functions live on the whole region outside r_c and
are kept apart by ORTHOGONALITY.

Why it is a test.  In the masked version the cone angle t1 is placed by DENSITY CONTINUITY and comes out
56.2 deg, flat over the whole mesh ladder (57.0 at h=0.1 down to 56.2 at h=0.025) -- the most converged
number that script produces, and oxygen's structural decision.  Orthogonality has no cone, but the bond
and lone-pair densities still cross somewhere, and continuity places its wall exactly where they are
equal.  So the observable carries over unchanged: report the crossing angle and compare with 56.2.

DECLARED BEFORE THE RUN (realqm_basic.tex section 6, commit e7f5578):  linear H-O-H's four non-bonding
electrons form an equatorial belt whose split is azimuthally degenerate -- upper/lower halves here, the
physical p_x^2/p_y^2 lobes being an equally legal split.  That puts it in the UNFORCED class, and the
criterion predicts orthogonality will NOT rescue it: the crossing angle should miss 56.2 deg and R_e
should not move toward the reference.  If instead the angle lands near 56 deg AND R_e improves, the
criterion is wrong and that paragraph should be struck.

Reference marks, PySCF, computed before this run and basis-converged (cc-pVTZ -> cc-pVQZ):
    linear R_e   HF 1.7429 a0,  CCSD(T) 1.7653 a0  (TZ: 1.7435 / 1.7654)
    barrier to linearity 1.415 eV
Masked-model marks, same construction, free walls (hoh_lin_h*_free.out): cone 56.2-57.0 deg; E drifts
-18.0966 (h0.1) -> -17.8181 (h0.025), so the ENERGY is not mesh-converged and only the angle is a mark.

Construction.  Mirror symmetry z -> -z leaves two independent functions: a (bond over the +z proton) and
c (the upper lone-pair half); the other two are their reflections a_m, c_m.  Orthogonality is needed for
<a,a_m> = <c,c_m> = <a,c> = <a,c_m> = 0 (the remaining two pairs are reflections of these).  Writing
a = (g_a + u_a)/sqrt2 and c = (g_c + u_c)/sqrt2 with g symmetric, u antisymmetric and all four
normalised, <a,a_m> = (|g_a|^2 - |u_a|^2)/2 = 0 and <c,c_m> = 0 hold identically, while
    <a,c>   = (<g_a,g_c> + <u_a,u_c>)/2      <a,c_m> = (<g_a,g_c> - <u_a,u_c>)/2
so both vanish iff g_a _|_ g_c AND u_a _|_ u_c.  All four conditions therefore reduce to one
Gram-Schmidt inside each parity sector -- no multipliers, exact to round-off.

Energy (four 2hom domains, n=2 each; classical Coulomb between domains, no exchange):
    E = 4(T_a + V_a) + 4(T_c + V_c) + 2 U_aa + 2 U_cc
        + 4 U_a,am + 4 U_c,cm + 8 U_ac + 8 U_a,cm + V_nn,      U_xy = INT x^2 P[y^2]
the 2's from n(n-1)/2 = 1 pair inside each domain and the 4's and 8's from n_k n_l = 4 per domain pair,
doubled where the mirror makes two pairs equivalent.

Poisson boundary is monopole + dipole as an EXACT LINEAR functional of the density (not a centroid,
which is not linear and so has no exact adjoint); every P inside an energy term is differentiated with
the transposed factorisation.

usage: python3 h2o_linear_orth.py h rc R1,R2,...
       python3 h2o_linear_orth.py gate          -- gates only, h=0.1
"""
import os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_v, '4')
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.optimize import minimize
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, masked_stiffness, laplacian

L = 12.0; ZO = 6.0; RT = np.sqrt(2.0)


class HOHorth:
    def __init__(self, h, rc, R, zo=ZO, nH=2):
        self.h, self.R, self.rc = h, rc, R
        self.g = g = Grid(L, L, h, zmin=-L); N = g.N
        self.Z = g.Z.ravel(); self.r = g.R.ravel(); self.V = np.asarray(g.V).ravel()
        if self.V.size == 1: self.V = np.full(N, float(self.V))
        dO = np.sqrt(self.Z ** 2 + self.r ** 2)
        K = zo / np.maximum(dO, 1e-12)
        if nH: K = K + sum(1 / np.sqrt((self.Z - s * R) ** 2 + self.r ** 2) for s in (1, -1))
        self.K = K
        self.ok = dO > rc if rc > 0 else np.ones(N, bool)
        self.Vnn = (2 * zo / R + 1 / (2 * R)) if nH else 0.0
        self.k = np.where(self.ok)[0]; self.nk = self.k.size
        self.S = masked_stiffness(g, self.ok)
        self.flip = np.arange(N).reshape(g.nz, g.nr)[::-1, :].ravel()
        self._poisson(g)
        self.nH = nH

    # ---- Poisson with an exact adjoint: monopole + dipole, linear in rho -------------------------
    def _poisson(self, g):
        A = laplacian(g).tolil(); N = g.N
        bnd = np.zeros(N, bool)
        bnd[g.idx(0, np.arange(g.nr))] = True
        bnd[g.idx(g.nz - 1, np.arange(g.nr))] = True
        bnd[g.idx(np.arange(g.nz), g.nr - 1)] = True
        for kk in np.where(bnd)[0]:
            A.rows[kk] = [kk]; A.data[kk] = [1.0]
        self.lu = splu(A.tocsc()); self.bnd = bnd
        rb = np.sqrt(self.Z ** 2 + self.r ** 2); rb = np.maximum(rb, 1e-12)
        self.c_mono = np.where(bnd, 1.0 / rb, 0.0)                    # q / r
        self.c_dip = np.where(bnd, self.Z / rb ** 3, 0.0)             # p z / r^3

    def Pf(self, rho):
        """P[rho] with a monopole+dipole boundary that is LINEAR in rho."""
        q = float(np.sum(rho * self.V)); p = float(np.sum(rho * self.Z * self.V))
        b = 4 * np.pi * rho * self.V
        b[self.bnd] = q * self.c_mono[self.bnd] + p * self.c_dip[self.bnd]
        return self.lu.solve(b)

    def dP_adj(self, f):
        """The exact adjoint: for any w, sum f*P[w]*V == sum w*dP_adj(f)."""
        y = self.lu.solve(f * self.V, trans='T')
        out = 4 * np.pi * self.V * y
        out[self.bnd] = 0.0
        out = out + self.V * float(np.sum(y[self.bnd] * self.c_mono[self.bnd])) \
                  + self.V * self.Z * float(np.sum(y[self.bnd] * self.c_dip[self.bnd]))
        return out

    # ---- parametrisation: two orthonormal symmetric + two orthonormal antisymmetric --------------
    def build(self, zv):
        n = self.nk; Y = [np.zeros(self.g.N) for _ in range(4)]
        for j in range(4): Y[j][self.k] = zv[j * n:(j + 1) * n]
        f = self.flip
        gar = 0.5 * (Y[0] + Y[0][f]); uar = 0.5 * (Y[1] - Y[1][f])
        gcr = 0.5 * (Y[2] + Y[2][f]); ucr = 0.5 * (Y[3] - Y[3][f])
        d = {}
        ng = np.sqrt(np.sum(gar * gar * self.V)); ga = gar / ng
        nu = np.sqrt(np.sum(uar * uar * self.V))
        if not (nu > 1e-9 and ng > 1e-9): raise ValueError('parity sector collapsed: ng %.2e nu %.2e' % (ng, nu))
        ua = uar / nu
        pg = float(np.sum(ga * gcr * self.V)); gcp = gcr - pg * ga
        mg = np.sqrt(np.sum(gcp * gcp * self.V)); gc = gcp / mg
        pu = float(np.sum(ua * ucr * self.V)); ucp = ucr - pu * ua
        mu = np.sqrt(np.sum(ucp * ucp * self.V))
        if not (mu > 1e-9 and mg > 1e-9): raise ValueError('Gram-Schmidt collapsed: mg %.2e mu %.2e' % (mg, mu))
        uc = ucp / mu
        d.update(ga=ga, ua=ua, gc=gc, uc=uc, ng=ng, nu=nu, mg=mg, mu=mu, pg=pg, pu=pu, gcr=gcr, ucr=ucr)
        d['a'] = (ga + ua) / RT; d['c'] = (gc + uc) / RT
        return d

    def back(self, d, Ga, Gc):
        """push dE/da, dE/dc back to the four raw vectors"""
        f = self.flip; V = self.V
        Gga = Ga / RT; Gua = Ga / RT; Ggc = Gc / RT; Guc = Gc / RT
        # gc = (gcr - pg ga)/mg
        # gc = gcp/mg,  gcp = gcr - pg ga,  pg = <ga, gcr>_V.  dE/dpg = -B with B = Ggcp . ga, and
        # d pg = sum (dga gcr + ga dgcr) V puts V*gcr on ga and V*ga on gcr -- NOT the same vector.
        Ggcp = Ggc / d['mg'] - V * d['gc'] * float(np.sum(Ggc * d['gc'])) / d['mg']
        B = float(np.sum(Ggcp * d['ga']))
        Ggcr = Ggcp - B * V * d['ga']
        Gga = Gga - d['pg'] * Ggcp - B * V * d['gcr']
        Gucp = Guc / d['mu'] - V * d['uc'] * float(np.sum(Guc * d['uc'])) / d['mu']
        C = float(np.sum(Gucp * d['ua']))
        Gucr = Gucp - C * V * d['ua']
        Gua = Gua - d['pu'] * Gucp - C * V * d['ucr']
        Ggar = Gga / d['ng'] - V * d['ga'] * float(np.sum(Gga * d['ga'])) / d['ng']
        Guar = Gua / d['nu'] - V * d['ua'] * float(np.sum(Gua * d['ua'])) / d['nu']
        G = [0.5 * (Ggar + Ggar[f]), 0.5 * (Guar - Guar[f]),
             0.5 * (Ggcr + Ggcr[f]), 0.5 * (Gucr - Gucr[f])]
        return np.concatenate([x[self.k] for x in G])

    # ---- energy ----------------------------------------------------------------------------------
    def terms(self, a, c):
        V, f = self.V, self.flip
        Ha = self.S @ a - self.K * V * a; Hc = self.S @ c - self.K * V * c
        Ta = float(a @ (self.S @ a)); Tc = float(c @ (self.S @ c))
        Va = -float(np.sum(self.K * a * a * V)); Vcv = -float(np.sum(self.K * c * c * V))
        a2, c2 = a * a, c * c
        Pa, Pc = self.Pf(a2), self.Pf(c2)
        Pam, Pcm = Pa[f], Pc[f]
        U = dict(aa=float(np.sum(a2 * Pa * V)), cc=float(np.sum(c2 * Pc * V)),
                 aam=float(np.sum(a2 * Pam * V)), ccm=float(np.sum(c2 * Pcm * V)),
                 ac=float(np.sum(a2 * Pc * V)), acm=float(np.sum(a2 * Pcm * V)))
        E = (4 * (Ta + Va) + 4 * (Tc + Vcv) + 2 * U['aa'] + 2 * U['cc']
             + 4 * U['aam'] + 4 * U['ccm'] + 8 * U['ac'] + 8 * U['acm'] + self.Vnn)
        return E, dict(Ha=Ha, Hc=Hc, Pa=Pa, Pc=Pc, Pam=Pam, Pcm=Pcm, U=U, T=4 * (Ta + Tc),
                       Ta=Ta, Tc=Tc, Va=Va, Vc=Vcv, a2=a2, c2=c2)

    def grad_ac(self, a, c, t):
        V, f = self.V, self.flip
        dAa = self.dP_adj(t['a2']); dCc = self.dP_adj(t['c2'])
        Ga = 8 * t['Ha'] + 2 * (2 * a * t['Pa'] * V + 2 * a * dAa)
        Gc = 8 * t['Hc'] + 2 * (2 * c * t['Pc'] * V + 2 * c * dCc)
        Ga = Ga + 4 * (2 * a * t['Pam'] * V + 2 * a * dAa[f])
        Gc = Gc + 4 * (2 * c * t['Pcm'] * V + 2 * c * dCc[f])
        Ga = Ga + 8 * (2 * a * t['Pc'] * V); Gc = Gc + 8 * (2 * c * self.dP_adj(t['a2']))
        Ga = Ga + 8 * (2 * a * t['Pcm'] * V); Gc = Gc + 8 * (2 * c * dAa[f])
        return Ga, Gc

    def fun(self, zv, grad=True):
        d = self.build(zv); E, t = self.terms(d['a'], d['c'])
        if not grad: return E, d, t
        Ga, Gc = self.grad_ac(d['a'], d['c'], t)
        return E, self.back(d, Ga, Gc)

    # ---- readout ---------------------------------------------------------------------------------
    def crossing(self, a, c):
        """angle where the bond and lone-pair densities are equal -- the quantity continuity equalises"""
        rr = np.sqrt(self.Z ** 2 + self.r ** 2); th = np.degrees(np.arccos(np.clip(self.Z / np.maximum(rr, 1e-12), -1, 1)))
        tot = 2 * (a * a + c * c)
        shell = (rr > self.rc) & (rr < 4.0)
        rpk = float(np.sum(rr * tot * self.V * shell) / np.sum(tot * self.V * shell))
        out = []
        for r0 in (rpk * 0.8, rpk, rpk * 1.2):
            sel = np.abs(rr - r0) < self.h
            if sel.sum() < 6: continue
            ts = th[sel]; dd = (a[sel] ** 2 - c[sel] ** 2)
            o = np.argsort(ts); ts, dd = ts[o], dd[o]
            sgn = np.where(dd > 0, 1, -1); ch = np.where(np.diff(sgn) != 0)[0]
            if ch.size: 
                i = ch[0]; w = dd[i] / (dd[i] - dd[i + 1]); out.append(ts[i] + w * (ts[i + 1] - ts[i]))
        return (float(np.mean(out)) if out else float('nan')), rpk, out

    def start(self, tilt=0.8):
        """Seeds for the two independent functions, then their parity parts.

        The lone-pair seed MUST be z-localised: a ring depending only on |r| and rho is z-symmetric,
        its antisymmetric part is identically zero, mu = 0 and the parametrisation is singular
        (measured: |grad| = 8e16 at the start, L-BFGS refuses to move).
        """
        rr = np.sqrt(self.Z ** 2 + self.r ** 2)
        bond = np.exp(-0.9 * np.sqrt((self.Z - self.R) ** 2 + self.r ** 2)) + 0.3 * np.exp(-1.3 * rr)
        ring = np.exp(-1.0 * rr) * (0.2 + self.r / (1 + rr)) * (0.5 + 0.5 * np.tanh(self.Z / tilt))
        f = self.flip
        y = [bond + bond[f], bond - bond[f], ring + ring[f], ring - ring[f]]
        return np.concatenate([(x * self.ok)[self.k] for x in y])

    def solve(self, zv=None, maxiter=4000):
        z0 = self.start() if zv is None else zv
        r = minimize(lambda y: self.fun(y), z0, jac=True, method='L-BFGS-B',
                     options=dict(maxiter=maxiter, maxfun=maxiter * 2, gtol=1e-9, ftol=1e-15))
        E, d, t = self.fun(r.x, grad=False)
        return E, d, t, r


# ================================ gates =========================================================
def gates(h=0.1):
    print(f'--- gates, h={h} ---', flush=True)
    # G1  one electron, bare hydrogen on this grid and stiffness: exact -0.5
    m1 = HOHorth(h, 0.0, 2.0, zo=1.0, nH=0)
    A = (m1.S - sp.diags(m1.K * m1.V)).tocsr()
    Bm = sp.diags(m1.V)
    from scipy.sparse.linalg import eigsh
    w = np.sqrt(m1.V); W = sp.diags(1.0 / w)
    val = eigsh((W @ A @ W).tocsr(), k=1, which='SA', tol=1e-11, maxiter=200000)[0][0]
    print(f'G1 one-electron H      {val:.6f}   (exact -0.500000, err {val + 0.5:+.2e})', flush=True)

    m = HOHorth(h, 0.710, 1.700)
    # G2  Poisson adjoint identity
    rng = np.random.default_rng(0)
    f = rng.standard_normal(m.g.N) * m.ok; w2 = rng.standard_normal(m.g.N) * m.ok
    lhs = float(np.sum(f * m.Pf(w2) * m.V)); rhs = float(np.sum(w2 * m.dP_adj(f)))
    print(f'G2 Poisson adjoint     {lhs:.10f} vs {rhs:.10f}   rel {abs(lhs - rhs) / abs(lhs):.2e}', flush=True)

    # G3  orthogonality and norms, by construction
    d = m.build(m.start() + 0.05 * rng.standard_normal(4 * m.nk))
    a, c, fl = d['a'], d['c'], m.flip
    res = dict(na=float(np.sum(a * a * m.V)) - 1, nc=float(np.sum(c * c * m.V)) - 1,
               aam=float(np.sum(a * a[fl] * m.V)), ccm=float(np.sum(c * c[fl] * m.V)),
               ac=float(np.sum(a * c * m.V)), acm=float(np.sum(a * c[fl] * m.V)))
    print('G3 ortho/norm residuals ' + '  '.join(f'{k} {v:+.1e}' for k, v in res.items()), flush=True)

    # G4  energy combinatorics: the mirror-exploiting expression vs an explicit 4-domain pair sum
    E, t = m.terms(a, c)
    psi = [a, a[fl], c, c[fl]]; nel = [2, 2, 2, 2]
    E1 = 0.0
    for x, n in zip(psi, nel):
        E1 += n * (float(x @ (m.S @ x)) - float(np.sum(m.K * x * x * m.V)))
    Pk = [m.Pf(x * x) for x in psi]
    Eee = sum(n * (n - 1) / 2 * float(np.sum(psi[i] ** 2 * Pk[i] * m.V)) for i, n in enumerate(nel))
    for i in range(4):
        for j in range(i + 1, 4):
            Eee += nel[i] * nel[j] * float(np.sum(psi[i] ** 2 * Pk[j] * m.V))
    Ex = E1 + Eee + m.Vnn
    print(f'G4 explicit 4-domain sum {Ex:.9f}  vs expression {E:.9f}   diff {Ex - E:+.2e}', flush=True)

    # G5  analytic gradient vs 4th-order directional FD along the steepest direction
    z0 = m.start() + 0.05 * rng.standard_normal(4 * m.nk)
    E0, g0 = m.fun(z0)
    dvec = g0 / np.linalg.norm(g0)
    def F(s): return m.fun(z0 + s * dvec, grad=False)[0]
    s = 1e-4
    fd = (F(-2 * s) - 8 * F(-s) + 8 * F(s) - F(2 * s)) / (12 * s)
    an = float(g0 @ dvec)
    print(f'G5 directional gradient  analytic {an:.9f}  FD {fd:.9f}   rel {abs(fd - an) / abs(fd):.2e}', flush=True)
    return abs(val + 0.5), abs(lhs - rhs) / abs(lhs), max(abs(v) for v in res.values()), abs(Ex - E), abs(fd - an) / abs(fd)


if __name__ == '__main__':
    if sys.argv[1] == 'gate':
        gates(float(sys.argv[2]) if len(sys.argv) > 2 else 0.1); sys.exit()
    h = float(sys.argv[1]); rc = float(sys.argv[2])
    print('linear H2O, ORTHOGONALITY (no cone, no midplane)  h %.3f  rc %.3f' % (h, rc), flush=True)
    print('  marks: cone 56.2 deg (continuity, mesh-converged) | R_e 1.7653 CCSD(T), 1.7429 HF', flush=True)
    zv = None
    for R in [float(x) for x in sys.argv[3].split(',')]:
        t0 = time.time(); m = HOHorth(h, rc, R)
        E, d, t, r = m.solve(zv)
        zv = r.x if (zv is not None and zv.size == r.x.size) else r.x
        ang, rpk, allang = m.crossing(d['a'], d['c'])
        fl = m.flip
        oo = max(abs(float(np.sum(d['a'] * d['a'][fl] * m.V))), abs(float(np.sum(d['a'] * d['c'] * m.V))),
                 abs(float(np.sum(d['a'] * d['c'][fl] * m.V))), abs(float(np.sum(d['c'] * d['c'][fl] * m.V))))
        print('  R %.3f  E %.6f  T %.4f  cross %.1f deg (r_pk %.2f, %s)  ortho %.1e  |g| %.1e  %d it  (%.0fs)' % (
            R, E, t['T'], ang, rpk, ','.join('%.0f' % x for x in allang), oo,
            np.linalg.norm(r.jac), r.nit, time.time() - t0), flush=True)
