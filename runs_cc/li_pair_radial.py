"""
LITHIUM: IS THE 1s^2 CORE A 2hom PAIR, OR AN INNER+OUTER PAIR LIKE PARAHELIUM?  (2027-01-01, Claes)

WHAT HE SETTLED.  he_pair_radial.py applied H2's pair functional to the He atom with both functions free.
The energy LEFT 2hom: E -2.877940 at S 0.8789 against -2.861622 at S = 1, a gain of 10.24 kcal/mol, with
mean radii 0.687 / 1.219 a0 -- an inner shell and an outer shell, overlapping.  So a closed pair in an ATOM
is not at the 2hom endpoint either.

WHAT IS OPEN.  He has nothing outside the pair.  Li does: Z = 3 pulls the core in harder, and a valence
electron sits outside it.  The atom model (atom_simulator.html, oct_shell_1d.py) puts every closed shell at
S = 1 by assumption, so if the Li core ALSO leaves 2hom the assumption is load-bearing in the place where
the atom results actually live.  Three electrons, every one of them s, so the radial reduction below is
EXACT for this configuration -- no angular approximation enters, and the HF comparison is a clean gate.

THE CONSTRUCTION.  Core = the H2 pair functional, two free functions a, b, Z = 3.  Valence = one function c,
ORTHOGONAL to the core (the interface fix adopted for He2 / HeH / orthohelium: orthogonality is what pays
for the 2s node instead of asserting it).  Coulomb pairs counted once:

    E = [ h_aa s_b + h_bb s_a + 2 s h_ab + J_ab + K_ab ] / ( s_a s_b + s^2 )        <- core pair, as in H2
        + h_cc                                                                      <- valence kinetic+nuclear
        + INT rho_pair P[rho_c]                                                      <- core-valence Coulomb
    rho_pair = ( a^2 s_b + b^2 s_a + 2 s a b ) / ( s_a s_b + s^2 ) ,  INT rho_pair = 2

c is orthogonal to the WHOLE core space span{a,b} (both natural orbitals of the pair), imposed exactly by
Gram-Schmidt on q1 = a/|a|, q2 = orth(b), c = orth(z).  a and b are NOT orthogonal to each other -- that is
the overlap S the energy is being asked about.

THE 2hom LIMIT, which is also the HF gate.  Setting b = a collapses the above to
    E = 2 h_aa + h_cc + J_aa + 2 J_ac                      (RealQM: each Coulomb pair once, no exchange)
    E_ROHF = 2 h_aa + h_cc + J_aa + 2 J_ac - K_ac          (the IDENTICAL expression minus one exchange)
and E_ROHF minimised over a, c IS restricted Hartree-Fock for 1s^2 2s.  Its basis-set limit is known, so the
grid is gated against a published number before any model number is quoted.

GATES
  G0  Coulomb machinery: J for a 1s of exponent z must be 5z/8.
  G1  one electron, Z=3: -4.5 exactly.
  G2  Li+ (2hom core alone, no valence): RHF limit -7.236415.
  G3  2hom core + orthogonal valence WITH exchange: the ROHF limit -7.432727.   <-- the real gate
  G4  gauge invariance of the pair functional under a -> alpha a, b -> beta b independently.
  G5  analytic gradient vs 4th-order directional finite difference, all three functions.
  G6  E(free core) <= E(2hom core) by construction: 2hom is INSIDE the search space (b = a), so the
      minimiser can only leave it by lowering the energy.  Equality means the core really is 2hom.
  References: exact Li -7.47806032 (Puchalski-Pachucki, infinite nuclear mass), exact Li+ -7.27991.

usage: python3 li_pair_radial.py [n=4000] [L=30] [Z=3]
"""
import sys
import numpy as np
from scipy.optimize import minimize

o = dict(a.split('=') for a in sys.argv[1:])
n = int(o.get('n', 4000)); L = float(o.get('L', 30.0)); Z = float(o.get('Z', 3.0))
EXACT_LI = -7.47806032      # infinite nuclear mass
ROHF_LIM = -7.432727        # Hartree-Fock limit, 1s^2 2s
EXACT_LIP = -7.27991        # exact Li+
RHF_LIP = -7.236415         # RHF limit Li+

r = (np.arange(n) + 1.0) * (L / n); dr = L / n
print(f'Li, radial.  n={n} L={L} dr={dr:.5f} Z={Z}', flush=True)


def dot(f, g):
    return float(np.sum(f * g) * dr)


def kinetic(ua, ub):
    """INT u_a' u_b' / 2 dr with u(0)=0 and u(L)=0 enforced by one-sided differences at both ends."""
    pa = np.diff(np.concatenate(([0.0], ua, [0.0]))) / dr
    pb = np.diff(np.concatenate(([0.0], ub, [0.0]))) / dr
    return 0.5 * float(np.sum(pa * pb) * dr)


def Hop(u):
    """-u''/2 - Z u / r, the discrete adjoint of `kinetic` plus the nuclear term."""
    e = np.concatenate(([0.0], u, [0.0]))
    return (-0.5 * (e[2:] - 2 * e[1:-1] + e[:-2]) / dr ** 2) - Z * u / r


def cumtrap(f):
    out = np.empty_like(f)
    out[0] = 0.5 * f[0] * dr
    out[1:] = out[0] + np.cumsum(0.5 * (f[1:] + f[:-1])) * dr
    return out


def Pof(q):
    """Coulomb potential of the spherical density whose rho * 4 pi r^2 = q(r).  Trapezoid in both halves:
    the rectangle rule is first order and cost 0.77 % on J in he_pair_radial.py."""
    c = cumtrap(q)
    t = cumtrap(q / r)
    return c / r + (t[-1] - t)


def hof(u):
    return kinetic(u, u) - Z * dot(u, u / r)


# ==========================================================================================================
# (A)  2hom CORE + ORTHOGONAL VALENCE.   lam = 0 RealQM, lam = 1 ROHF.
#      E = 2 h_aa + h_cc + J_aa + 2 J_ac - lam K_ac,  a normalised, c = orth(z vs a) normalised.
# ==========================================================================================================
def e_2hom(zv, lam, grad=True, core_only=False):
    x, y = zv[:n], zv[n:]
    na = np.sqrt(dot(x, x))
    if not np.isfinite(na) or na < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    a = x / na
    t = dot(a, y); p = y - a * t
    npc = np.sqrt(dot(p, p))
    if not np.isfinite(npc) or npc < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    c = p / npc

    Ha = Hop(a); Hc = Hop(c)
    haa = dot(a, Ha); hcc = dot(c, Hc)
    Pa = Pof(a * a); Pc = Pof(c * c); Pw = Pof(a * c)
    Jaa = dot(a * a, Pa); Jac = dot(a * a, Pc); Kac = dot(a * c, Pw)
    if core_only:
        E = 2 * haa + Jaa
    else:
        E = 2 * haa + hcc + Jaa + 2 * Jac - lam * Kac
    if not np.isfinite(E):
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    if not grad:
        return E, dict(S=dot(a, c), Jaa=Jaa, Jac=Jac, Kac=Kac, haa=haa, hcc=hcc, a=a, c=c)

    if core_only:
        Ga = (4 * Ha + 4 * Pa * a) * dr
        Gc = np.zeros(n)
    else:
        Ga = (4 * Ha + 4 * Pa * a + 4 * Pc * a - lam * 2 * Pw * c) * dr
        Gc = (2 * Hc + 4 * Pa * c - lam * 2 * Pw * a) * dr
    # chain rule back through  c = p/|p|,  p = y - a (a.y),  a = x/|x|
    gp = (Gc - dr * c * float(Gc @ c)) / npc
    gy = gp - dr * a * float(gp @ a)
    Ga = Ga - t * gp - dr * y * float(gp @ a)
    gx = (Ga - dr * a * float(Ga @ a)) / na
    return E, np.concatenate([gx, gy])


# ==========================================================================================================
# (B)  FREE CORE PAIR + ORTHOGONAL VALENCE.  a = x, b = y used RAW (the pair functional is gauge invariant);
#      the valence is orthogonalised against span{x, y} through an orthonormal q1, q2 built from them.
# ==========================================================================================================
def e_pair(zv, grad=True, core_only=False):
    x, y, z = zv[:n], zv[n:2 * n], zv[2 * n:]
    sa = dot(x, x); sb = dot(y, y); s = dot(x, y)
    Dn = sa * sb + s * s
    if not np.isfinite(Dn) or Dn < 1e-14 or sa < 1e-14 or sb < 1e-14:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    haa = hof(x); hbb = hof(y)
    hab = kinetic(x, y) - Z * dot(x, y / r)
    Pa = Pof(x * x); Pb = Pof(y * y); Pw = Pof(x * y)
    J = dot(x * x, Pb); K = dot(x * y, Pw)
    Nn = haa * sb + hbb * sa + 2 * s * hab + J + K
    Epair = Nn / Dn
    qp = (x * x * sb + y * y * sa + 2 * s * x * y) / Dn        # 4 pi r^2 rho_pair, INT = 2

    if core_only:
        E = Epair
        if not grad:
            return E, dict(S=s / np.sqrt(sa * sb), Epair=Epair, Jpc=0.0, hcc=0.0,
                           ua=x, ub=y, uc=np.zeros(n), qp=qp)
    # ---- valence: Gram-Schmidt against span{x, y} ----
    n1 = np.sqrt(sa); q1 = x / n1
    c1y = dot(q1, y); w = y - q1 * c1y
    n2 = np.sqrt(dot(w, w))
    if not np.isfinite(n2) or n2 < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    q2 = w / n2
    c1 = dot(q1, z); c2 = dot(q2, z)
    v = z - q1 * c1 - q2 * c2
    n3 = np.sqrt(dot(v, v))
    if not np.isfinite(n3) or n3 < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    c = v / n3

    Hc = Hop(c)
    hcc = dot(c, Hc)
    Pc = Pof(c * c)
    Jpc = dot(qp, Pc)
    E = Epair + hcc + Jpc if not core_only else Epair
    if not np.isfinite(E):
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    if not grad:
        return E, dict(S=s / np.sqrt(sa * sb), Epair=Epair, Jpc=Jpc, hcc=hcc,
                       Score=s / np.sqrt(sa * sb), Sac=dot(q1, c), Sbc=dot(q2, c),
                       ua=x, ub=y, uc=c, qp=qp, J=J, K=K)

    # ---- gradient ----
    Ha = Hop(x); Hb = Hop(y)
    # core pair, exactly as in he_pair_radial.py
    dNa = 2 * sb * Ha + 2 * hbb * x + 2 * s * Hb + 2 * hab * y + 2 * Pb * x + 2 * Pw * y
    dNb = 2 * sa * Hb + 2 * haa * y + 2 * s * Ha + 2 * hab * x + 2 * Pa * y + 2 * Pw * x
    dDa = 2 * sb * x + 2 * s * y
    dDb = 2 * sa * y + 2 * s * x
    if core_only:
        gx = (dNa - Epair * dDa) / Dn * dr
        gy = (dNb - Epair * dDb) / Dn * dr
        return E, np.concatenate([gx, gy, np.zeros(n)])

    #   Jpc = A / Dn  with  A = INT ( x^2 s_b + y^2 s_a + 2 s x y ) P_c
    Axy = dot(x * y, Pc); Ayy = dot(y * y, Pc); Axx = dot(x * x, Pc)
    dAa = 2 * sb * x * Pc + 2 * s * y * Pc + 2 * x * Ayy + 2 * y * Axy
    dAb = 2 * sa * y * Pc + 2 * s * x * Pc + 2 * y * Axx + 2 * x * Axy
    gx = (dNa + dAa - (Epair + Jpc) * dDa) / Dn * dr
    gy = (dNb + dAb - (Epair + Jpc) * dDb) / Dn * dr

    # valence function itself
    Gc = (2 * Hc + 2 * Pof(qp) * c) * dr
    #   c = v/|v|
    Gv = (Gc - dr * c * float(Gc @ c)) / n3
    #   v = z - q1 c1 - q2 c2,  c1 = <q1,z>, c2 = <q2,z>
    gz = Gv - dr * q1 * float(Gv @ q1) - dr * q2 * float(Gv @ q2)
    Gq1 = -c1 * Gv - dr * z * float(Gv @ q1)
    Gq2 = -c2 * Gv - dr * z * float(Gv @ q2)
    #   q2 = w/|w|
    Gw = (Gq2 - dr * q2 * float(Gq2 @ q2)) / n2
    #   w = y - q1 <q1,y>
    gy = gy + Gw - dr * q1 * float(Gw @ q1)
    Gq1 = Gq1 - c1y * Gw - dr * y * float(Gw @ q1)
    #   q1 = x/|x|
    gx = gx + (Gq1 - dr * q1 * float(Gq1 @ q1)) / n1
    return E, np.concatenate([gx, gy, gz])


# ---- G0, G1 ---------------------------------------------------------------------------------------------
def jcheck(zeta):
    u = r * np.exp(-zeta * r); u = u / np.sqrt(dot(u, u))
    return dot(u * u, Pof(u * u)), 5 * zeta / 8


import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]) / (2 * dr ** 2)
e1 = float(eigsh((T + sp.diags(-Z / r)).tocsr(), k=1, which='SA', tol=1e-12, maxiter=200000)[0][0])
jn, ja = jcheck(2.7)
print(f'G0  Coulomb check, J for a 1s with zeta=2.7: {jn:.6f} vs exact 5z/8 = {ja:.6f} '
      f'({100*(jn-ja)/ja:+.4f} %)', flush=True)
print(f'G1  one electron Z={Z}: {e1:+.6f}   (exact {-Z*Z/2:+.1f}, {100*(e1+Z*Z/2)/(Z*Z/2):+.4f} %)', flush=True)

x0 = r * np.exp(-2.69 * r); x0 /= np.sqrt(dot(x0, x0))                 # Slater 1s for Li
y0 = r * (1 - 0.65 * r) * np.exp(-0.65 * r); y0 /= np.sqrt(dot(y0, y0))  # 2s with a node

# ---- G2: Li+, the 2hom core alone ------------------------------------------------------------------------
rp = minimize(lambda q: e_2hom(q, 0.0, core_only=True), np.concatenate([x0, y0]), jac=True,
              method='L-BFGS-B', options=dict(maxiter=20000, gtol=1e-13, ftol=1e-18))
ELIP = e_2hom(rp.x, 0.0, grad=False, core_only=True)[0]
print(f'G2  Li+ (2hom core, no valence): {ELIP:+.6f}   (RHF limit {RHF_LIP:+.6f}, '
      f'{100*(ELIP-RHF_LIP)/abs(RHF_LIP):+.4f} %)', flush=True)

# ---- G4: gauge invariance of the pair functional ---------------------------------------------------------
zt = np.concatenate([x0, 0.93 * x0 + 0.07 * r * np.exp(-1.3 * r), y0])
E_ref = e_pair(zt, grad=False)[0]
E_s1 = e_pair(np.concatenate([3.0 * zt[:n], zt[n:2*n], zt[2*n:]]), grad=False)[0]
E_s2 = e_pair(np.concatenate([zt[:n], 0.2 * zt[n:2*n], zt[2*n:]]), grad=False)[0]
E_s3 = e_pair(np.concatenate([zt[:2*n], 5.0 * zt[2*n:]]), grad=False)[0]
sp_ = max(abs(E_s1 - E_ref), abs(E_s2 - E_ref), abs(E_s3 - E_ref))
print(f'G4  gauge: E {E_ref:+.10f}  a->3a {E_s1:+.10f}  b->0.2b {E_s2:+.10f}  c->5c {E_s3:+.10f}   '
      f'spread {sp_:.2e}', flush=True)
assert sp_ < 1e-9, 'GAUGE INVARIANCE BROKEN'

# ---- G5: gradients ----------------------------------------------------------------------------------------
rng = np.random.default_rng(7)


def dir_check(fn, zv, gan, nb):
    """Gate on the STEEPEST direction: along a random direction the derivative is ~|g|/sqrt(N) and the
    finite-difference round-off floor is a large fraction of it (he_pair_radial.py, heh_orth.py)."""
    out = [('steepest', gan.copy()), ('random all', rng.normal(size=len(zv)))]
    for k in range(nb):
        d = np.zeros(len(zv)); d[k * n:(k + 1) * n] = rng.normal(size=n)
        out.append((f'random {"abc"[k]}', d))
    res = []
    for nm, d in out:
        d = d / np.linalg.norm(d); e = 1e-5
        f = lambda q: fn(zv + q * d)
        d4 = (-f(2 * e) + 8 * f(e) - 8 * f(-e) + f(-2 * e)) / (12 * e)
        res.append((nm, abs(float(gan @ d) - d4) / max(abs(d4), 1e-14)))
    return res


for tag, fn, zv, nb in (
        ('2hom lam=0', lambda q, g=True: e_2hom(q, 0.0, grad=g), np.concatenate([x0, y0]), 2),
        ('2hom lam=1', lambda q, g=True: e_2hom(q, 1.0, grad=g), np.concatenate([x0, y0]), 2),
        ('free pair  ', lambda q, g=True: e_pair(q, grad=g), zt, 3)):
    E0, gan = fn(zv)
    ck = dir_check(lambda q: fn(q, False)[0], zv, gan, nb)
    print(f'G5  {tag}: ' + '   '.join(f'{nm} {v:.1e}' for nm, v in ck), flush=True)
    assert ck[0][1] < 1e-6, f'GRADIENT CHECK FAILED ({tag}, steepest): {ck[0][1]:.2e}'

# ---- G3: ROHF, the published gate --------------------------------------------------------------------------
print('\n' + '=' * 95, flush=True)
res2 = {}
for tag, lam in (('RealQM  2hom core (no exchange)', 0.0), ('ROHF    2hom core (- K_ac)', 1.0)):
    best = None
    for za, zb in ((2.69, 0.65), (2.9, 0.80), (2.5, 0.50)):
        xx = r * np.exp(-za * r); yy = r * (1 - zb * r) * np.exp(-zb * r)
        xx /= np.sqrt(dot(xx, xx)); yy /= np.sqrt(dot(yy, yy))
        rr_ = minimize(lambda q: e_2hom(q, lam), np.concatenate([xx, yy]), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=40000, gtol=1e-13, ftol=1e-18))
        E, d = e_2hom(rr_.x, lam, grad=False)
        if best is None or E < best[0]:
            best = (E, d)
    E, d = best
    assert abs(d['S']) < 1e-9, f'ORTHOGONALITY VIOLATED: S={d["S"]:.2e}'
    res2[tag] = (E, d)
    print(f'  {tag:32s}  E {E:+.6f}   K_ac {d["Kac"]:.6f}   S {d["S"]:+.1e}', flush=True)

E2HOM = res2['RealQM  2hom core (no exchange)'][0]
EROHF = res2['ROHF    2hom core (- K_ac)'][0]
print(f'G3  ROHF vs the Hartree-Fock limit {ROHF_LIM:+.6f}: {EROHF-ROHF_LIM:+.6f} Ha '
      f'({100*(EROHF-ROHF_LIM)/abs(ROHF_LIM):+.4f} %)', flush=True)

# ---- the free core pair ---------------------------------------------------------------------------------
print('\nFREE CORE PAIR: a and b both free, valence orthogonal to span{a,b}; 2hom is inside the search space.',
      flush=True)
best = None
for tag, (za, zb, zc) in (('core 2hom + tiny split', (2.80, 2.55, 0.65)),
                          ('core inner/outer, wide', (3.40, 2.00, 0.65)),
                          ('core inner/outer, v.wide', (4.20, 1.60, 0.70)),
                          # an EXACTLY identical pair makes span{a,b} one-dimensional, so the valence has
                          # nothing to orthogonalise against and the parametrisation is singular; 2.69/2.68
                          # starts as close to 2hom as the construction allows.  The 2hom reference itself
                          # comes from (A), where b = a is exact by construction.
                          ('core nearly identical', (2.69, 2.68, 0.65))):
    xx = r * np.exp(-za * r); yy = r * np.exp(-zb * r)
    zz = r * (1 - zc * r) * np.exp(-zc * r)
    xx /= np.sqrt(dot(xx, xx)); yy /= np.sqrt(dot(yy, yy)); zz /= np.sqrt(dot(zz, zz))
    rr_ = minimize(lambda q: e_pair(q), np.concatenate([xx, yy, zz]), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=40000, gtol=1e-13, ftol=1e-18))
    E, d = e_pair(rr_.x, grad=False)
    print(f'  start {tag:26s} ->  E {E:+.6f}   S_core {d["S"]:.6f}   '
          f'S_ac {d["Sac"]:+.1e}  S_bc {d["Sbc"]:+.1e}', flush=True)
    if best is None or E < best[0]:
        best = (E, d)

E, d = best
print(f'\nBEST   free core pair   E = {E:+.6f}    S_core = {d["S"]:.6f}', flush=True)
print(f'  2hom core (S=1)             {E2HOM:+.6f}', flush=True)
print(f'  gain over the 2hom core     {E2HOM - E:+.6f} Ha  ({(E2HOM-E)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  exact Li                    {EXACT_LI:+.6f}', flush=True)
print(f'  free-core  vs exact         {E - EXACT_LI:+.6f} Ha  ({(E-EXACT_LI)*627.5095:+.2f} kcal/mol)',
      flush=True)
print(f'  2hom-core  vs exact         {E2HOM - EXACT_LI:+.6f} Ha  '
      f'({(E2HOM-EXACT_LI)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  ROHF       vs exact         {EROHF - EXACT_LI:+.6f} Ha  '
      f'({(EROHF-EXACT_LI)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  correlation recovered       {100*(E2HOM-E)/(E2HOM-EXACT_LI):.1f} % of (2hom core - exact)',
      flush=True)
assert E <= E2HOM + 1e-9, 'G6 BROKEN: the free core is ABOVE 2hom, which is inside its own search space'

ua, ub, uc = d['ua'].copy(), d['ub'].copy(), d['uc'].copy()
ua /= np.sqrt(dot(ua, ua)); ub /= np.sqrt(dot(ub, ub))
if abs(dot(ua, ua / r)) < abs(dot(ub, ub / r)):
    ua, ub = ub, ua
ra = dot(ua, ua * r); rb = dot(ub, ub * r); rc = dot(uc, uc * r)
print(f'\n  mean radius   core inner {ra:.4f}   core outer {rb:.4f}   ratio {rb/ra:.3f}   '
      f'valence {rc:.4f} a0', flush=True)
print(f'  <1/r>         core inner {dot(ua, ua/r):.4f}   core outer {dot(ub, ub/r):.4f}   '
      f'valence {dot(uc, uc/r):.4f}', flush=True)
print(f'  the core is {"DISTINCT (inner + outer)" if rb/ra > 1.02 else "2hom (one function, doubly used)"}',
      flush=True)
print(f'\n  He for comparison (he_pair_radial.py, n=6000): S 0.878939, radii 0.6866 / 1.2187, ratio 1.775',
      flush=True)
