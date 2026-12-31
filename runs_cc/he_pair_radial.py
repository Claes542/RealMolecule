"""
PARAHELIUM: IS THE GROUND PAIR 2hom, OR 1 INNER SHELL + 1 OUTER?  (2026-12-31, Claes)

THE QUESTION.  H2's pair is two functions with the overlap S DETERMINED by the energy, sliding from S=1
(2hom, both electrons in one function) toward S=0 (2split, disjoint) as the nuclei separate.  Apply the SAME
functional to the He atom, where there is one nucleus and hence no mirror constraint, and ask what S it picks.
Claes: "parahelium is 1 inner shell + 1 outer".  The two readings differ and the difference is measurable:

  S = 1  2hom          one function, doubly occupied = RHF.  What the atom model assumes for every closed shell.
  S = 0  1+1 DISJOINT  two one-electron radial shells, no cross term.  REFUTED: on Li's 1s2 core this is the
                       17 % error against 0.17 % for the shared pair (project_flexible_core, 2026-11-01).
  0<S<1  1 INNER + 1 OUTER, OVERLAPPING -- a symmetrised inner/outer pair.  NOT TESTED HERE BEFORE.

Only the third is in question.  If the energy picks S < 1 then the pair interpolates in ATOMS as well as in
molecules, radially (in-out) instead of left-right, and the atom model's closed shells sit at an endpoint by
assumption.  If it stays at S = 1 the atom model is the pair model and nothing changes.

THE FUNCTIONAL IS H2's, UNCHANGED (h2_gvb_levels.py lines 75-93), with no nuclear repulsion and Z = 2:
    E = [ h_aa s_b + h_bb s_a + 2 s h_ab + J + K ] / ( s_a s_b + s^2 )
    J = INT a^2 P[b^2],   K = INT ab P[ab],   P the Coulomb potential of a density.
Both a and b are FREE -- no mirror, no normalisation (the functional is gauge invariant, as measured in
pair_density_check.py), no orthogonality.  Setting b = a recovers 2hom exactly, so 2hom is INSIDE the search
space: the minimiser can only move off it by LOWERING the energy.  That is what makes this a fair test.

SPHERICAL REDUCTION.  With a, b spherically symmetric, write u = r psi sqrt(4 pi), so u(0) = 0 and
    s_ab = INT u_a u_b dr
    h_ab = INT [ u_a' u_b' / 2  -  Z u_a u_b / r ] dr
    P[rho_b](r) = (1/r) INT_0^r u_b^2 ds  +  INT_r^inf (u_b^2 / s) ds        (rho_b = psi_b^2)
    J = INT u_a^2 P[rho_b] dr ,   K = INT u_a u_b P[w] dr with w = psi_a psi_b, P[w] by the same formula
        on u_a u_b in place of u_b^2.
Every integral is one-dimensional; no basis, no grid in 3D.

GATES
  G1  one electron, Z=2, u alone:  must give -2.0 (hydrogenic 1s of He+).
  G2  b = a forced (2hom):  must reproduce the closed-shell He, basis limit -2.861680.
  G3  gauge invariance of the functional under a -> alpha a and b -> beta b INDEPENDENTLY (10 digits).
  G4  analytic gradient vs 4th-order directional finite difference.
  G5  E(pair) <= E(2hom) by construction, with equality iff the minimiser stays at S = 1.
  Reference: exact non-relativistic He = -2.903724 (runs_cc/pair_sc.py, tools/axisym_hom2.py).

usage: python3 he_pair_radial.py [n=4000] [L=25] [Z=2]
"""
import sys
import numpy as np
from scipy.optimize import minimize

o = dict(a.split('=') for a in sys.argv[1:])
n = int(o.get('n', 4000)); L = float(o.get('L', 25.0)); Z = float(o.get('Z', 2.0))
EXACT, RHF_LIM = -2.903724, -2.861680

r = (np.arange(n) + 1.0) * (L / n); dr = L / n
print(f'He pair, radial.  n={n} L={L} dr={dr:.5f} Z={Z}', flush=True)


def dot(f, g):
    return float(np.sum(f * g) * dr)


def kinetic(ua, ub):
    """INT u_a' u_b' / 2 dr with u(0)=0 and u(L)=0 enforced by the one-sided differences at both ends."""
    pa = np.diff(np.concatenate(([0.0], ua, [0.0]))) / dr
    pb = np.diff(np.concatenate(([0.0], ub, [0.0]))) / dr
    return 0.5 * float(np.sum(pa * pb) * dr)


def cumtrap(f):
    """INT_0^r f ds on the node grid, trapezoid, with f(0)=0 implied by u(0)=0."""
    out = np.empty_like(f)
    out[0] = 0.5 * f[0] * dr
    out[1:] = out[0] + np.cumsum(0.5 * (f[1:] + f[:-1])) * dr
    return out


def Pof(q):
    """Coulomb potential of the spherical density whose  rho * 4 pi r^2 = q(r):
         P(r) = (1/r) INT_0^r q ds + INT_r^inf (q/s) ds .
    Trapezoid in both halves: the rectangle rule is first order and costs 0.77 % on J, which showed up
    at once as G2 landing at -2.8398 against the basis limit -2.861680."""
    c = cumtrap(q)
    g = q / r
    t = cumtrap(g)
    return c / r + (t[-1] - t)


def energy(z, grad=True):
    ua, ub = z[:n], z[n:]
    sa = dot(ua, ua); sb = dot(ub, ub); s = dot(ua, ub)
    Dn = sa * sb + s * s
    if not np.isfinite(Dn) or Dn < 1e-14:
        return (1e6, np.zeros_like(z)) if grad else (1e6, None)
    haa = kinetic(ua, ua) - Z * dot(ua, ua / r)
    hbb = kinetic(ub, ub) - Z * dot(ub, ub / r)
    hab = kinetic(ua, ub) - Z * dot(ua, ub / r)
    Pa = Pof(ua * ua); Pb = Pof(ub * ub); Pw = Pof(ua * ub)
    J = dot(ua * ua, Pb)
    K = dot(ua * ub, Pw)
    Nn = haa * sb + hbb * sa + 2 * s * hab + J + K
    E = Nn / Dn
    if not np.isfinite(E):
        return (1e6, np.zeros_like(z)) if grad else (1e6, None)
    if not grad:
        return E, dict(sa=sa, sb=sb, s=s, S=s / np.sqrt(sa * sb), J=J, K=K,
                       haa=haa, hbb=hbb, hab=hab, ua=ua, ub=ub)

    def Hop(u):
        """the one-electron operator applied to u:  -u''/2 - Z u / r  (matching `kinetic` exactly)"""
        e = np.concatenate(([0.0], u, [0.0]))
        return (-0.5 * (e[2:] - 2 * e[1:-1] + e[:-2]) / dr ** 2) - Z * u / r
    Ha = Hop(ua); Hb = Hop(ub)
    # dN/du_a  (the Coulomb forms are symmetric here: Pof is an explicit symmetric kernel, verified by G4)
    dNa = 2 * sb * Ha + 2 * hbb * ua + 2 * s * Hb + 2 * hab * ub + 2 * Pb * ua + 2 * Pw * ub
    dNb = 2 * sa * Hb + 2 * haa * ub + 2 * s * Ha + 2 * hab * ua + 2 * Pa * ub + 2 * Pw * ua
    #   J = INT u_a^2 P[rho_b] has ONE factor of u_a, so dJ/du_a = 2 P_b u_a -- NOT 4, which is the value
    #   for the SAME-function term J_aa in h2_gvb_levels.py.  The 4 here failed G4 at 2.6 relative.
    dDa = 2 * sb * ua + 2 * s * ub
    dDb = 2 * sa * ub + 2 * s * ua
    ga = (dNa - E * dDa) / Dn * dr
    gb = (dNb - E * dDb) / Dn * dr
    return E, np.concatenate([ga, gb])


# ---- G1: one electron ----------------------------------------------------------------------------------
def one_electron():
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]) / (2 * dr ** 2)
    H = (T + sp.diags(-Z / r)).tocsr()
    v, _ = eigsh(H, k=1, which='SA', tol=1e-12, maxiter=200000)
    return float(v[0])


def jcheck(zeta):
    """analytic check on the Coulomb machinery: for psi = (z^3/pi)^(1/2) exp(-z r),  J = 5 z / 8."""
    u = r * np.exp(-zeta * r); u = u / np.sqrt(dot(u, u))
    return dot(u * u, Pof(u * u)), 5 * zeta / 8


e1 = one_electron()
jn, ja = jcheck(1.6875)
print(f'G0  Coulomb check, J for a 1s with zeta=1.6875: {jn:.6f} vs exact 5z/8 = {ja:.6f} '
      f'({100*(jn-ja)/ja:+.4f} %)', flush=True)
print(f'G1  one electron Z={Z}: {e1:+.6f}   (exact {-Z*Z/2:+.1f}, {100*(e1+Z*Z/2)/(Z*Z/2):+.4f} %)', flush=True)

u0 = r * np.exp(-1.6875 * r)      # Slater Z_eff for He
u0 = u0 / np.sqrt(dot(u0, u0))

# ---- G2: b = a forced, i.e. 2hom ----------------------------------------------------------------------
def e2hom(u, grad=True):
    """b tied to a.  The gradient is the SUM of the two blocks -- without it L-BFGS falls back on a
    finite-difference gradient over n variables, which stalled at -2.8487 (0.46 % high) and made the
    2hom reference look worse than it is."""
    z = np.concatenate([u, u])
    if not grad:
        return energy(z, grad=False)[0]
    E, g = energy(z)
    return E, g[:n] + g[n:]


r2 = minimize(lambda u: e2hom(u), u0, jac=True, method='L-BFGS-B',
              options=dict(maxiter=20000, gtol=1e-13, ftol=1e-18))
E2HOM = e2hom(r2.x, grad=False)
print(f'G2  2hom (b = a forced): {E2HOM:+.6f}   (basis-limit RHF {RHF_LIM:+.6f}, '
      f'{100*(E2HOM-RHF_LIM)/abs(RHF_LIM):+.4f} %)', flush=True)

# ---- G3: gauge invariance ------------------------------------------------------------------------------
zt = np.concatenate([r2.x, r2.x * 0.93 + 0.07 * r * np.exp(-0.9 * r)])
E_ref = energy(zt, grad=False)[0]
E_s1 = energy(np.concatenate([3.0 * zt[:n], zt[n:]]), grad=False)[0]
E_s2 = energy(np.concatenate([zt[:n], 0.2 * zt[n:]]), grad=False)[0]
print(f'G3  gauge: E {E_ref:+.10f}  a->3a {E_s1:+.10f}  b->0.2b {E_s2:+.10f}   '
      f'spread {max(abs(E_s1-E_ref), abs(E_s2-E_ref)):.2e}', flush=True)
assert max(abs(E_s1 - E_ref), abs(E_s2 - E_ref)) < 1e-9, 'GAUGE INVARIANCE BROKEN'

# ---- G4: gradient --------------------------------------------------------------------------------------
def dir_check(fn, zv, gan):
    """Directional gradient check.  The STEEPEST direction d = g/|g| is the one to gate on: along a random
    direction the derivative is ~|g|/sqrt(2n), so the round-off floor of a finite difference (~1e-16 * E / e)
    is a LARGE fraction of it and the relative error reads 1e-5 for a gradient that is exact.  Random
    directions are still reported, as a shape check."""
    out = []
    dirs = [('steepest', gan.copy()),
            ('random both', rng.normal(size=len(zv))),
            ('random a', np.concatenate([rng.normal(size=n), np.zeros(n)])),
            ('random b', np.concatenate([np.zeros(n), rng.normal(size=n)]))]
    for nm, d in dirs:
        d = d / np.linalg.norm(d); e = 1e-5
        f = lambda q: fn(zv + q * d)
        d4 = (-f(2 * e) + 8 * f(e) - 8 * f(-e) + f(-2 * e)) / (12 * e)
        out.append((nm, abs(float(gan @ d) - d4) / max(abs(d4), 1e-14)))
    return out


rng = np.random.default_rng(5)
E0, gan = energy(zt)
ck = dir_check(lambda q: energy(q, grad=False)[0], zt, gan)
print('G4  gradient vs 4th-order directional FD: ' +
      '   '.join(f'{nm} {v:.1e}' for nm, v in ck), flush=True)
assert ck[0][1] < 1e-6, f'GRADIENT CHECK FAILED (steepest): {ck[0][1]:.2e}'

# ---- the free pair -------------------------------------------------------------------------------------
print('\nFREE PAIR: a and b both free, no mirror, no orthogonality, 2hom inside the search space.', flush=True)
best = None
for tag, (za, zb) in (('from 2hom + tiny split', (1.90, 1.50)),
                      ('inner/outer, wide', (2.40, 1.05)),
                      ('inner/outer, very wide', (3.00, 0.80)),
                      ('identical (2hom)', (1.6875, 1.6875))):
    ua = r * np.exp(-za * r); ub = r * np.exp(-zb * r)
    ua /= np.sqrt(dot(ua, ua)); ub /= np.sqrt(dot(ub, ub))
    res = minimize(lambda q: energy(q), np.concatenate([ua, ub]), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=20000, gtol=1e-13, ftol=1e-18))
    E, d = energy(res.x, grad=False)
    print(f'  start {tag:24s} ->  E {E:+.6f}   S {d["S"]:.6f}   K {d["K"]:.6f}', flush=True)
    if best is None or E < best[0]:
        best = (E, d)

E, d = best
print(f'\nBEST PAIR   E = {E:+.6f}    S = {d["S"]:.6f}', flush=True)
print(f'  2hom (S=1)            {E2HOM:+.6f}', flush=True)
print(f'  gain over 2hom        {E2HOM - E:+.6f} Ha  ({(E2HOM-E)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  exact He              {EXACT:+.6f}', flush=True)
print(f'  correlation recovered {100*(E2HOM-E)/(E2HOM-EXACT):.1f} % of (2hom - exact)', flush=True)
assert E <= E2HOM + 1e-10, 'G5 BROKEN: the free pair is ABOVE 2hom, which is inside its own search space'

ua, ub = d['ua'], d['ub']
ua = ua / np.sqrt(dot(ua, ua)); ub = ub / np.sqrt(dot(ub, ub))
if abs(dot(ua, ua / r)) < abs(dot(ub, ub / r)):
    ua, ub = ub, ua
ra = dot(ua, ua * r); rb = dot(ub, ub * r)
print(f'\n  mean radius   inner {ra:.4f} a0    outer {rb:.4f} a0    ratio {rb/ra:.3f}', flush=True)
print(f'  <1/r>         inner {dot(ua, ua/r):.4f}        outer {dot(ub, ub/r):.4f}', flush=True)
print(f'  so the two functions are {"DISTINCT (inner + outer)" if rb/ra > 1.02 else "the SAME (2hom)"}',
      flush=True)


# ==========================================================================================================
# ORTHOHELIUM: the SAME two functions, ORTHOGONAL.  (Claes: "orthohelium (basic) should be like H2 with the
# protons approaching", "no proton repulsion".)
#
# Orthohelium (He 1s2s 3S) is the UNITED-ATOM LIMIT of the H2 triplet: bring the two protons together and
# 3Sigma_u+ becomes 1s2s 3S.  The limit is taken on the ELECTRONIC energy alone -- the 1/R proton repulsion
# is NOT part of it, the two protons merging into a single Z=2 nucleus.  So the model here is exactly
# h2_trip_orth.py's functional with the nuclear term removed and Z = 2:
#       E = h_aa + h_bb + J_ab ,    INT a b dr = 0 ,   no exchange (RealQM counts each Coulomb pair once)
# and the same-grid reference is the ROHF triplet, the IDENTICAL expression minus one exchange integral:
#       E_ROHF = h_aa + h_bb + J_ab - K_ab .
# Orthogonality is imposed exactly by Gram-Schmidt (there is no mirror here either), and it is what forces
# the 2s node -- the Pauli cost is PAID, not asserted.
# ==========================================================================================================
print('\n' + '=' * 90, flush=True)
print('ORTHOHELIUM: the orthogonal pair.  E = h_aa + h_bb + J_ab, INT a b = 0, Z = 2, NO nuclear term.',
      flush=True)


def ortho_energy(zv, lam, grad=True):
    x, y = zv[:n], zv[n:]
    na = np.sqrt(dot(x, x))
    if not np.isfinite(na) or na < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    a = x / na
    t = dot(a, y); p = y - a * t
    npc = np.sqrt(dot(p, p))
    if not np.isfinite(npc) or npc < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    b = p / npc

    def Hop(u):
        e = np.concatenate(([0.0], u, [0.0]))
        return (-0.5 * (e[2:] - 2 * e[1:-1] + e[:-2]) / dr ** 2) - Z * u / r
    Ha = Hop(a); Hb = Hop(b)
    haa = dot(a, Ha); hbb = dot(b, Hb)
    Pa = Pof(a * a); Pb = Pof(b * b); Pw = Pof(a * b)
    J = dot(a * a, Pb); K = dot(a * b, Pw)
    E = haa + hbb + J - lam * K
    if not np.isfinite(E):
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    if not grad:
        return E, dict(S=dot(a, b), J=J, K=K, haa=haa, hbb=hbb, a=a, b=b)
    Ga = (2 * Ha + 2 * Pb * a - lam * 2 * Pw * b) * dr
    Gb = (2 * Hb + 2 * Pa * b - lam * 2 * Pw * a) * dr
    gp = (Gb - dr * b * float(Gb @ b)) / npc
    gy = gp - dr * a * float(gp @ a)
    Ga = Ga - t * gp - dr * y * float(gp @ a)
    gx = (Ga - dr * a * float(Ga @ a)) / na
    return E, np.concatenate([gx, gy])


# G6: gauge identities + directional gradient check, as in heh_orth.py
x0 = r * np.exp(-2.0 * r); y0 = r * (1 - r) * np.exp(-0.8 * r)
x0 /= np.sqrt(dot(x0, x0)); y0 /= np.sqrt(dot(y0, y0))
zo = np.concatenate([x0, y0])
for lam in (0.0, 1.0):
    E0, gan = ortho_energy(zo, lam)
    gx, gy = gan[:n], gan[n:]
    gauge = max(abs(float(gx @ x0)), abs(float(gy @ y0)), abs(float(gy @ x0)))
    ck = dir_check(lambda q: ortho_energy(q, lam, grad=False)[0], zo, gan)
    print(f'G6  lam={lam}: gauge {gauge:.2e}   ' +
          '   '.join(f'{nm} {v:.1e}' for nm, v in ck), flush=True)
    assert ck[0][1] < 1e-6, f'ORTHO GRADIENT CHECK FAILED (lam={lam}, steepest): {ck[0][1]:.2e}'

EXACT_ORTHO = float(o.get('exact_ortho', -2.175229))   # He 1s2s 3S, pinned below
res_o = {}
for tag, lam in (('RealQM  (no exchange)', 0.0), ('ROHF    (- K_ab)', 1.0)):
    best = None
    for za, zb in ((2.0, 0.8), (1.9, 0.5), (2.2, 1.2)):
        xx = r * np.exp(-za * r); yy = r * (1 - zb * r) * np.exp(-zb * r)
        xx /= np.sqrt(dot(xx, xx)); yy /= np.sqrt(dot(yy, yy))
        rr_ = minimize(lambda q: ortho_energy(q, lam), np.concatenate([xx, yy]), jac=True,
                       method='L-BFGS-B', options=dict(maxiter=30000, gtol=1e-13, ftol=1e-18))
        E, d = ortho_energy(rr_.x, lam, grad=False)
        if best is None or E < best[0]:
            best = (E, d)
    E, d = best
    assert abs(d['S']) < 1e-9, f'ORTHOGONALITY VIOLATED: S={d["S"]:.2e}'
    res_o[tag] = (E, d)
    print(f'  {tag:24s}  E {E:+.6f}   K_ab {d["K"]:.6f}   S {d["S"]:+.1e}', flush=True)

Em = res_o['RealQM  (no exchange)'][0]; Er = res_o['ROHF    (- K_ab)'][0]
print(f'\n  exact orthohelium (1s2s 3S)   {EXACT_ORTHO:+.6f}', flush=True)
print(f'  RealQM  vs exact              {Em - EXACT_ORTHO:+.6f} Ha  '
      f'({(Em-EXACT_ORTHO)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  ROHF    vs exact              {Er - EXACT_ORTHO:+.6f} Ha  '
      f'({(Er-EXACT_ORTHO)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  the omitted exchange K_ab     {res_o["RealQM  (no exchange)"][1]["K"]:.6f} Ha  '
      f'({res_o["RealQM  (no exchange)"][1]["K"]*627.5095:.2f} kcal/mol)', flush=True)
