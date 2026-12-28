"""H2 VIBRATIONAL LEVELS FROM RealQM's OWN CURVE, AGAINST MEASURED LINE POSITIONS (2026-12-27).

WHY THIS QUANTITY.  A rovibrational transition frequency is the only H2 observable with no theory in it:
  D_e      a Born-Oppenheimer CALCULATION
  D_0      a cycle containing a computed D_0(H2+) and E_I(H)
  R_e,w_e,k extrapolations to v = -1/2, a point no state occupies
  E(R)     not a state at all
  nu(v,J -> v',J')  READ OFF AN INSTRUMENT
So the model supplies E(R), the nuclear Schroedinger equation is solved on it, and the transition is a
difference of eigenvalues.  Born-Oppenheimer is then OUR assumption on OUR side, not imported into the reference.

METHOD.  Numerov on  -1/(2 mu) u'' + [V(R) + J(J+1)/(2 mu R^2)] u = E u,  mu = m_p/2 = 918.07635 m_e,
node-counting shooting on E.  Two curves go through the IDENTICAL solver, so the only difference is electronic:
  (a) RKR, inverted from the MEASURED constants w_e 4401.21, w_e x_e 121.34, B_e 60.853, alpha_e 3.062 cm^-1
      (Huber-Herzberg), valid v <= 3; identical code to runs_cc/h2_rkr.py.
  (b) RealQM, tools/axisym_hom2.split2 (one electron per half-space, free midplane), commensurate R = 2 m h.

MARKS SET IN ADVANCE (2026-12-27, before any level was computed).  Against the RKR curve run through the same
solver:
  M1  fundamental   G(1)-G(0)        within  5 %
  M2  first overtone G(2)-G(0)       within  5 %
  M3  anharmonicity G(1)-G(0) minus  (G(2)-G(1))  within 25 %
  M4  B_0 = <1/(2 mu R^2)> in v=0    within  5 %
  M5  the solver reproduces the measured fundamental from the RKR curve to 1 % (solver validation; if M5
      fails the other four mean nothing)
Expectation recorded in advance: k is +11.3 % on this curve and w ~ sqrt(k), so the fundamental should come out
about +5.5 %, i.e. M1 marginal and M3 the informative one.

usage: python3 h2_levels.py <h> [Rmin Rmax]
"""
import sys, numpy as np
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')

CM = 219474.63            # Ha -> cm^-1
MU = 918.07635            # m_p/2 in m_e  (reduced mass of H2)
A2B = 1 / 0.529177

# ---------------------------------------------------------------- Numerov
def levels(Rg, Vg, nmax=3, J=0, mu=MU, ngrid=4001):
    """Lowest nmax+1 eigenvalues of the radial nuclear problem on a cubic-spline V, in Hartree."""
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(Rg, Vg)
    R = np.linspace(Rg[0], Rg[-1], ngrid); dR = R[1] - R[0]
    V = cs(R) + J * (J + 1) / (2 * mu * R ** 2)
    def nodes(E):
        f = 2 * mu * (V - E) * dR * dR / 12.0
        u = np.zeros(ngrid); u[1] = 1e-12
        n = 0
        for i in range(1, ngrid - 1):
            u[i + 1] = ((2 + 10 * f[i]) * u[i] - (1 - f[i - 1]) * u[i - 1]) / (1 - f[i + 1])
            if u[i + 1] * u[i] < 0: n += 1
            if abs(u[i + 1]) > 1e100:                       # rescale, keep the node count
                u[:i + 2] /= 1e100
        return n
    out = []
    lo0, hi0 = V.min(), V.max()
    for v in range(nmax + 1):
        lo, hi = lo0, hi0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if nodes(mid) > v: hi = mid
            else: lo = mid
        out.append(0.5 * (lo + hi))
    return np.array(out)

def Bv(Rg, Vg, mu=MU, ngrid=4001):
    """<1/(2 mu R^2)> in v=0, in cm^-1, by solving once and integrating |u|^2."""
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(Rg, Vg)
    R = np.linspace(Rg[0], Rg[-1], ngrid); dR = R[1] - R[0]
    V = cs(R)
    E0 = levels(Rg, Vg, nmax=0, mu=mu)[0]   # BUGFIX 2026-12-28: mu was not threaded -> any non-H2 mass used
                                            # hydrogen's eigenvalue with its own propagation; B_0 came out ~mu^-2.
    f = 2 * mu * (V - E0) * dR * dR / 12.0
    u = np.zeros(ngrid); u[1] = 1e-12
    for i in range(1, ngrid - 1):
        u[i + 1] = ((2 + 10 * f[i]) * u[i] - (1 - f[i - 1]) * u[i - 1]) / (1 - f[i + 1])
        if abs(u[i + 1]) > 1e50: u[:i + 2] /= 1e50
    k = np.argmax(V[ngrid // 2:] > E0) + ngrid // 2        # classical turning point, cut the divergence
    w = u[:k] ** 2; w /= w.sum()
    return float(np.sum(w / (2 * mu * R[:k] ** 2)) * CM)

# ---------------------------------------------------------------- Morse check (analytic)
def morse_check():
    De, a, Re = 0.1745, 1.04, 1.401
    Rg = np.linspace(0.6, 6.0, 600); Vg = De * (1 - np.exp(-a * (Rg - Re))) ** 2
    w = a * np.sqrt(2 * De / MU); wx = a * a / (2 * MU)
    ex = np.array([w * (v + .5) - wx * (v + .5) ** 2 for v in range(4)])
    nu = levels(Rg, Vg, nmax=3)
    print('MORSE CHECK (analytic vs Numerov, cm^-1):')
    for v in range(4):
        print('   v=%d  analytic %10.3f   numerov %10.3f   diff %7.3f' % (v, ex[v]*CM, nu[v]*CM, (nu[v]-ex[v])*CM))
    return max(abs(nu - ex)) * CM

# ---------------------------------------------------------------- RKR from measured constants
we, wexe, Be, ae, muamu, C = 4401.21, 121.34, 60.853, 3.062, 0.50391, 16.857629
G = lambda v: we * (v + 0.5) - wexe * (v + 0.5) ** 2
Bf = lambda v: Be - ae * (v + 0.5)
t, wt = np.polynomial.legendre.leggauss(60); t = 0.5 * (t + 1); wt = 0.5 * wt
def rkr(v):
    s = t * t; vp = v - (v + 0.5) * s; jac = 2 * t * (v + 0.5)
    d = np.sqrt(G(v) - G(vp))
    f = np.sqrt(C / muamu) * np.sum(wt * jac / d); g = np.sqrt(muamu / C) * np.sum(wt * jac * Bf(vp) / d)
    a = np.sqrt(f / g + f * f); return (a - f) * A2B, (a + f) * A2B, G(v) / CM
def rkr_curve():
    vs = np.linspace(-0.4999, 3.0, 40); p = [rkr(v) for v in vs]
    Rin = np.array([x[0] for x in p])[::-1]; Rout = np.array([x[1] for x in p]); V = np.array([x[2] for x in p])
    Rx = np.concatenate([Rin, Rout]); Vx = np.concatenate([V[::-1], V])
    o = np.argsort(Rx); return Rx[o], Vx[o]

def pad_curve(Rg, Vg, pin=0.20, pout=1.00, a=1.04, De=0.17447, Re=1.401):
    """Extend a curve past its turning-point range with a Morse continuation, so the Numerov domain ends do not
    act as walls.  Levels v<=2 are fixed by the region between their own turning points, so the answer must be
    insensitive to the continuation; the spread over a = 0.9..1.2 is reported as the reference's uncertainty."""
    Rl = np.arange(Rg[0] - pin, Rg[0] - 1e-9, 0.02); Rh = np.arange(Rg[-1] + 0.02, Rg[-1] + pout, 0.02)
    f = lambda x: De * (1 - np.exp(-a * (x - Re))) ** 2
    R2 = np.concatenate([Rl, Rg, Rh]); V2 = np.concatenate([f(Rl), Vg, f(Rh)])
    o = np.argsort(R2); R2, V2 = R2[o], V2[o]
    k = np.concatenate([[True], np.diff(R2) > 1e-9]); return R2[k], V2[k]

if __name__ == '__main__':
    print('=== M5: does the pipeline return the MEASURED spacings? ===')
    err = morse_check(); print('   worst Morse error %.4f cm^-1 (analytic check of the Numerov solver)' % err)
    fun_x, ovt_x, ah_x, b0_x = we - 2*wexe, 2*we - 6*wexe, 2*wexe, Be - 0.5*ae
    print('   MEASURED (Huber-Herzberg constants): fundamental %.2f  overtone %.2f  anharm %.2f  B_0 %.3f cm^-1'
          % (fun_x, ovt_x, ah_x, b0_x))
    Rr, Vr = rkr_curve()
    for a in (0.90, 1.04, 1.20):
        Rp, Vp = pad_curve(Rr, Vr, a=a); g = levels(Rp, Vp, nmax=2) * CM
        print('   RKR curve + continuation a=%.2f: fundamental %8.2f (%+.2f %%)  overtone %8.2f  anharm %7.2f  B_0 %7.3f'
              % (a, g[1]-g[0], 100*((g[1]-g[0])/fun_x - 1), g[2]-g[0], (g[1]-g[0])-(g[2]-g[1]), Bv(Rp, Vp)))
    print('   => M5 PASS if the a=1.04 line is within 1 %%\n', flush=True)

    h = float(sys.argv[1]); Rmin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    Rmax = float(sys.argv[3]) if len(sys.argv) > 3 else 3.4
    from axisym_hom2 import split2
    soft = 0.285 * h; Lz = round(12.0 / h) * h
    Rs = np.arange(round(Rmin / (2 * h)), round(Rmax / (2 * h)) + 1) * 2 * h
    E = []
    for R in Rs:
        e, _ = split2([(-R / 2, 1.0), (R / 2, 1.0)], 1.0 / R, Lz, Lz, h, soft)
        E.append(e); print('   split2 h %.3f  R %.3f  E %.6f' % (h, R, e), flush=True)
    E = np.array(E) - min(E)
    gm = levels(Rs, E, nmax=2) * CM; b0_m = Bv(Rs, E)
    fun_m, ovt_m, ah_m = gm[1]-gm[0], gm[2]-gm[0], (gm[1]-gm[0]) - (gm[2]-gm[1])
    print('\n=== RealQM, h %.3f, %d points %.2f-%.2f bohr, nothing fitted ===' % (h, len(Rs), Rs[0], Rs[-1]))
    print('   fundamental %9.2f   overtone %9.2f   anharm %8.2f   B_0 %7.3f cm^-1' % (fun_m, ovt_m, ah_m, b0_m))
    print('\nMARKS SET IN ADVANCE, against MEASURED values (+ = model high)')
    for nm, mod, ref, lim in (('M1 fundamental  ', fun_m, fun_x, .05), ('M2 overtone     ', ovt_m, ovt_x, .05),
                              ('M3 anharmonicity', ah_m, ah_x, .25), ('M4 B_0          ', b0_m, b0_x, .05)):
        d = mod/ref - 1
        print('   %s  model %9.2f  measured %9.2f  %+7.1f %%  limit %3.0f %%  %s'
              % (nm, mod, ref, 100*d, 100*lim, 'PASS' if abs(d) <= lim else 'FAIL'))
