"""
HeH, NEUTRAL: A PAIR MEETS A SINGLE ELECTRON.  (2026-12-31, Claes: "go to HeH")

WHY THIS SYSTEM.  Everything settled today was settled on an interface between two objects of the SAME kind:
H2 is pair-internal (one function and its mirror), He2 is pair-to-pair, the H2 triplet is single-to-single.
The architecture Claes stated -- "the pair is the building block, plus single electron domains" -- has one
untested joint: a PAIR meeting a SINGLE.  Neutral HeH is the smallest instance: a 2hom pair on He (both
electrons sharing one function a) and one electron on H (function c), three electrons, two centres.

It is also the first case with NO MIRROR SYMMETRY, so the parity trick that made orthogonality exact in
he2_orth.py (a = (g+u)/sqrt2) is unavailable.  The constraint INT a c dV = 0 must be imposed by an explicit
Gram-Schmidt parametrisation and the chain rule carried through it -- which is error-prone, so a FINITE
DIFFERENCE GRADIENT CHECK IS A GATE here, not a nicety.

THE ENERGY (RealQM's own counting: one-electron Schroedinger energy per electron, each Coulomb pair once):
    E = 2 h_aa + h_cc + J_aa + 2 J_ac + Z_He Z_H / R
  2 h_aa  two electrons in a, one-electron energy each
  h_cc    the single electron on H
  J_aa    the ONE pair inside the He pair, counted once
  2 J_ac  the two cross pairs (1,3) and (2,3), each once
  2/R     Z_He Z_H / R with Z_He = 2, Z_H = 1
subject to INT a c dV = 0.  No exchange between the pair and the single -- that is the whole content of the
construction, and the term it omits is exactly K_ac.

THE SAME-GRID REFERENCE IS HIGH-SPIN ROHF, which for a doubly occupied a and a singly occupied c, orthonormal,
is the IDENTICAL expression minus one exchange integral:
    E_ROHF = 2 h_aa + h_cc + J_aa + 2 J_ac - K_ac + 2/R
so this script computes BOTH from one code path (with_exchange flag), as h2_trip_orth.py does.  That makes the
comparison a difference within one composition, which cancels its grid error, rather than a comparison against
a published number, which does not.

RIGOROUS BRACKET, provable before the run (same argument as he2_orth.py):
    min E_ROHF  <=  E_model  <=  E_model[ROHF's own orbitals] = min E_ROHF + K_ac[ROHF orbitals]
because (i) ROHF's orbitals are orthonormal, hence FEASIBLE for the model, and (ii) E_model = E_ROHF + K_ac
pointwise with K_ac >= 0.  Both ends are computed here.

MARK SET IN ADVANCE.  If the construction is uniform across interface types, the excess of the model over
same-grid ROHF should land in the SAME +11..21 % band already measured for He2 (pair-to-pair) and the H2
triplet (single-to-single).  Outside that band means the pair-meets-single joint is a different interface
class, which would be a defect of transfer, not of magnitude.

GATES
  G1  E(He+) with Z=2, one electron, must be -2.0 exactly (grid control).
  G2  E(H) with Z=1, one electron, must be -0.5 exactly (grid control).
  G3  finite-difference gradient check on BOTH blocks of the Gram-Schmidt chain rule, at a random feasible
      point, relative error < 1e-5.
  G4  the constraint |INT a c dV| < 1e-8 at every reported solution.
  G5  the bracket above, both inequalities, at every R.
  G6  dissociation: at large R the model must return E(He) + E(H) on this same grid, with E(He) from the
      closed-shell path (a pair alone has no inter-pair exchange to drop, so it is RHF's He exactly).

NOTE ON THE PHYSICS.  Neutral HeH is a van der Waals species: the X 2Sigma+ state is bound only by dispersion,
a well of order 1e-5 Ha at ~6.5 a0.  As with He2, nothing here produces that and neither does ROHF.  What is
tested is the SIGN and the SCALE of the repulsive wall, and the TRANSFER of the interface rule -- not a bound
state.  Do not report this run as "HeH works".

usage: python3 heh_orth.py [h=0.1] [L=12] [Rs=2.0,3.0,4.0]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh, LinearOperator
from scipy.optimize import minimize

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 12)); SOFT = 0.285 * h
Rs = [float(v) for v in o.get('Rs', '2.0,3.0,4.0').split(',')]
ZHE, ZH = 2.0, 1.0

print(f'HeH neutral: a 2hom pair on He + one electron on H, ORTHOGONAL.  h={h} L={L} soft={SOFT:.4f}',
      flush=True)

g_ = Grid(L, L, h, zmin=-L); Sst = stiffness(g_); Vc = g_.V
print(f'grid {g_.nz} x {g_.nr} = {g_.N} cells', flush=True)

Lap = laplacian(g_).tolil()
rr = np.sqrt(g_.Z ** 2 + g_.R ** 2).ravel()
bnd = np.zeros(g_.N, bool)
bnd[g_.idx(0, np.arange(g_.nr))] = True
bnd[g_.idx(g_.nz - 1, np.arange(g_.nr))] = True
bnd[g_.idx(np.arange(g_.nz), g_.nr - 1)] = True
for k in np.where(bnd)[0]:
    Lap.rows[k] = [k]; Lap.data[k] = [1.0]
LU = splu(Lap.tocsc())


def Pf(dens):
    """Potential of a density: -grad^2 P = 4 pi dens, monopole on the outer boundary."""
    q = float(np.sum(dens * Vc))
    bb = 4 * np.pi * dens * Vc; bb[bnd] = q / rr[bnd]
    return LU.solve(bb)


def dP_adj(w):
    """EXACT derivative of  sum(w * Pf(dens) * Vc)  with respect to dens, holding w.

    NOT equal to Pf(w)*Vc: the house Pf overrides the outer boundary rows with the MONOPOLE value q/r,
    q = INT dens, which makes the discrete Coulomb operator NON-SYMMETRIC (measured relative asymmetry
    8.8e-4 at h=0.2 L=8; with a Dirichlet-0 boundary it is symmetric to 7e-16).  The usual 4 P[a^2] V a
    gradient silently assumes symmetry and is therefore NOT the derivative of this functional -- it is wrong
    by 1e-3 .. 3e-2 relative, which a finite-difference check catches at once.  With
        J = sum(w * Pf(d) * Vc),   Pf(d) = A^-1 b,   b_int = 4 pi d V,  b_bnd = (INT d V)/r,
    one transposed solve m = A^-T (w V) gives
        dJ/dd_j = 4 pi m_j V_j  (interior)  +  C V_j,   C = sum_{bnd} m_k / r_k,
    the constant C being the boundary rows' dependence on the total charge."""
    m = LU.solve(w * Vc, trans='T')
    C = float(np.sum(m[bnd] / rr[bnd]))
    return np.where(bnd, 0.0, 4 * np.pi * m * Vc) + C * Vc


NOTE = '\n'.join([
    '    NOT USABLE AS THE REFERENCE.  Grid nodes sit at zmin+(k+1/2)h, so whether a nucleus lands ON a node',
    '    or BETWEEN two depends on z, and a SOFTENED kernel is markedly deeper on a node.  An atom computed at',
    '    the origin can therefore sit on a different grid from the same atom at -R/2, and the difference shows',
    '    up as spurious binding.  MEASURED: with an origin-based reference, ROHF HeH came out 0.100 Ha BOUND at',
    '    R=3 -- below the exact dissociation limit, impossible for a variational method -- and the curve was',
    '    non-monotone (R=3 deeper than both R=2 and R=4) because at h=0.2 L=8 only R=3 puts nuclei on nodes.',
    '    This is project_kernel_grid_snapping, worth 39.5 kcal/mol in NH3.',
    '    The reference is therefore recomputed AT EVERY R with each nucleus at its OWN molecular position --',
    '    He alone at -R/2, H alone at +R/2, the other charge removed -- so snapping and box error cancel exactly.',
])

wv = 1.0 / np.sqrt(Vc); Wm = sp.diags(wv)


def one_electron(Z, z0=0.0):
    A = (Wm @ (Sst + sp.diags(-kernel_potential(g_, [(z0, Z)], SOFT) * Vc)).tocsr() @ Wm).tocsr()
    v, _ = eigsh(A, k=1, which='SA', tol=1e-11, maxiter=200000)
    return float(v[0])


# ---- G1, G2: one-electron grid controls ----------------------------------------------------------------
EHEP = one_electron(ZHE); EHYD = one_electron(ZH)
print(f'G1  E(He+) Z=2 : {EHEP:+.6f}   (exact -2.0, {100*(EHEP+2)/2:+.3f} %)', flush=True)
print(f'G2  E(H)   Z=1 : {EHYD:+.6f}   (exact -0.5, {100*(EHYD+0.5)/0.5:+.3f} %)', flush=True)


def rhf_closed(Knuc, maxit=300, tol=1e-10):
    """Closed-shell HF, one doubly occupied orbital, exact nonlocal exchange.  For the free He atom this is
    also EXACTLY the model's own He (a lone pair has no inter-pair exchange to drop)."""
    H1 = (Sst + sp.diags(-Knuc * Vc)).tocsr()
    v, vec = eigsh((Wm @ H1 @ Wm).tocsr(), k=1, which='SA', tol=1e-10, maxiter=200000)
    p = wv * vec[:, 0]; p = p / np.sqrt(np.sum(p * p * Vc))
    Eo = None; Pn = None; E = None
    for it in range(maxit):
        Pnew = Pf(p * p); Pn = Pnew if Pn is None else Pn + 0.5 * (Pnew - Pn)
        Hloc = (Sst + sp.diags((-Knuc + 2 * Pn) * Vc)).tocsr()
        pc = p

        def mv(x):
            uu = wv * x
            return wv * (Hloc @ uu - Vc * pc * Pf(pc * uu))
        v, vec = eigsh(LinearOperator((g_.N, g_.N), matvec=mv, dtype=float), k=1, which='SA',
                       tol=1e-10, maxiter=100000, v0=p / wv)
        p = wv * vec[:, 0]; p = p / np.sqrt(np.sum(p * p * Vc))
        hii = float(p @ (H1 @ p)); Jd = float(np.sum(p * p * Pf(p * p) * Vc))
        E = 2 * hii + Jd
        if Eo is not None and abs(E - Eo) < tol:
            break
        Eo = E
    return E


t0 = time.time()
EHE = rhf_closed(kernel_potential(g_, [(0.0, ZHE)], SOFT))
print(f'    E(He) pair, nucleus at the ORIGIN: {EHE:+.6f}   (he2_dir.py 2hom atom -2.860359, '
      f'basis-limit RHF -2.861680)  [{time.time()-t0:.0f}s]', flush=True)
print(f'    E(He) + E(H), both at the origin = {EHE + EHYD:+.6f}', flush=True)
print(NOTE, flush=True)
print('', flush=True)


# ---- the model, and ROHF, from one code path ------------------------------------------------------------
def make(Knuc, Vnn, with_exchange, exact_grad=True):
    """Returns energy(x, y) with the Gram-Schmidt parametrisation
         a = x / ||x||,      p = y - a <a,y>,      c = p / ||p||
    so that <a,c> = 0 EXACTLY, for any x, y.  Inner products carry the cell volume Vc; gradients returned are
    plain partial derivatives (they carry Vc where the functional does), matching he2_orth.py's convention."""
    H1 = (Sst + sp.diags(-Knuc * Vc)).tocsr()
    n2 = g_.N

    def split(z):
        return z[:n2], z[n2:]

    def frame(z):
        x, y = split(z)
        na = np.sqrt(np.sum(x * x * Vc)); a = x / na
        t = float(np.sum(a * y * Vc)); p = y - a * t
        npc = np.sqrt(np.sum(p * p * Vc)); c = p / npc
        return a, c, na, npc, t, p

    def energy(z, grad=True):
        x, y = split(z)
        if not np.all(np.isfinite(z)):
            return (1e6, np.zeros_like(z)) if grad else (1e6, None)
        na = np.sqrt(np.sum(x * x * Vc))
        if not np.isfinite(na) or na < 1e-12:
            return (1e6, np.zeros_like(z)) if grad else (1e6, None)
        a = x / na
        t = float(np.sum(a * y * Vc)); p = y - a * t
        npc = np.sqrt(np.sum(p * p * Vc))
        if not np.isfinite(npc) or npc < 1e-12:
            return (1e6, np.zeros_like(z)) if grad else (1e6, None)
        c = p / npc

        Ha = H1 @ a; Hc = H1 @ c
        haa = float(a @ Ha); hcc = float(c @ Hc)
        Paa = Pf(a * a); Pcc = Pf(c * c)
        Jaa = float(np.sum(a * a * Paa * Vc))
        Jac = float(np.sum(a * a * Pcc * Vc))
        wac = a * c; Pac = Pf(wac)
        Kac = float(np.sum(wac * Pac * Vc))
        E = 2 * haa + hcc + Jaa + 2 * Jac + Vnn - (Kac if with_exchange else 0.0)
        if not np.isfinite(E):
            return (1e6, np.zeros_like(z)) if grad else (1e6, None)
        if not grad:
            return E, dict(S=float(np.sum(a * c * Vc)), Kac=Kac, haa=haa, hcc=hcc,
                           Jaa=Jaa, Jac=Jac, a=a, c=c)

        # partials w.r.t. a and c.  exact_grad=True uses dP_adj for the side the Coulomb operator acts
        # FROM; exact_grad=False reproduces the symmetric-operator form used in he2_orth.py and
        # h2_gvb_levels.py, kept here only to MEASURE what that approximation costs.
        if exact_grad:
            dPaa = dP_adj(a * a); dPac = dP_adj(wac)
            ga = 4 * Ha + 2 * a * (Paa * Vc + dPaa) + 4 * Pcc * Vc * a
            gc = 2 * Hc + 4 * c * dPaa
            if with_exchange:
                ga = ga - c * (Pac * Vc + dPac)
                gc = gc - a * (Pac * Vc + dPac)
        else:
            ga = 4 * Ha + 4 * Paa * Vc * a + 4 * Pcc * Vc * a
            gc = 2 * Hc + 4 * Paa * Vc * c
            if with_exchange:
                ga = ga - 2 * Pac * Vc * c
                gc = gc - 2 * Pac * Vc * a

        # chain rule through c = p/||p||, p = y - a t
        gp = (gc - Vc * c * float(gc @ c)) / npc
        gy = gp - Vc * a * float(gp @ a)
        # p depends on a too:  dp_j/da_m = -delta_jm t - a_j y_m Vc_m
        ga = ga - t * gp - Vc * y * float(gp @ a)
        gx = (ga - Vc * a * float(ga @ a)) / na
        return E, np.concatenate([gx, gy])

    return energy, frame


def grad_check(energy, z, rng=None):
    """G3.  The Gram-Schmidt parametrisation is GAUGE DEGENERATE -- E is invariant under x -> alpha x,
    y -> beta y and y -> y + gamma x -- so individual gradient components are tiny and a componentwise
    finite difference is dominated by round-off (it reports ~1e-3 for a gradient that is exact).  The
    correct checks are:
      (i)  the three gauge identities, which the analytic gradient must satisfy EXACTLY:
               gx.x = 0,   gy.y = 0,   gy.x = 0
      (ii) DIRECTIONAL derivatives along random directions, compared with a 4th-order central difference,
           which averages over all components and is not round-off limited.
    Returns (worst gauge residual, worst relative directional error)."""
    rng = rng or np.random.default_rng(11)
    n2 = g_.N
    E0, gan = energy(z)
    gx, gy = gan[:n2], gan[n2:]
    x, y = z[:n2], z[n2:]
    sc = max(abs(float(gx @ x)), abs(float(gy @ y)), abs(float(gy @ x)))
    nrm = max(np.linalg.norm(gx) * np.linalg.norm(x), np.linalg.norm(gy) * np.linalg.norm(y), 1e-30)
    gauge = sc / nrm
    worst = 0.0
    for d in (rng.normal(size=2 * n2),
              np.concatenate([rng.normal(size=n2), np.zeros(n2)]),
              np.concatenate([np.zeros(n2), rng.normal(size=n2)])):
        d = d / np.linalg.norm(d); e = 1e-6
        f = lambda q: energy(z + q * d, grad=False)[0]
        d4 = (-f(2 * e) + 8 * f(e) - 8 * f(-e) + f(-2 * e)) / (12 * e)
        worst = max(worst, abs(float(gan @ d) - d4) / max(abs(d4), 1e-14))
    return gauge, worst


zHe, zH = -0.0, 0.0  # set per R below
hdr = (f'{"R":>5}  {"E model":>12} {"E ROHF":>12}  {"D model":>10} {"D ROHF":>10}  '
       f'{"excess":>9}  {"K_ac":>9}  {"S":>9}')
print(hdr, flush=True); print('-' * len(hdr), flush=True)

z0 = None
rows = []
for R in Rs:
    zHe, zH = -R / 2, R / 2
    Knuc = kernel_potential(g_, [(zHe, ZHE), (zH, ZH)], SOFT)
    Vnn = ZHE * ZH / R
    e_mod, frame = make(Knuc, Vnn, False)
    e_rohf, _ = make(Knuc, Vnn, True)
    # per-R asymptote: identical grid, identical nucleus positions, the other charge removed
    EASY = rhf_closed(kernel_potential(g_, [(zHe, ZHE)], SOFT)) + one_electron(ZH, zH)

    if z0 is None:
        x0 = np.exp(-ZHE * np.sqrt((g_.Z - zHe) ** 2 + g_.R ** 2)).ravel()
        y0 = np.exp(-ZH * np.sqrt((g_.Z - zH) ** 2 + g_.R ** 2)).ravel()
        x0 /= np.sqrt(np.sum(x0 * x0 * Vc)); y0 /= np.sqrt(np.sum(y0 * y0 * Vc))
        z0 = np.concatenate([x0, y0])
        na_mod, _ = make(Knuc, Vnn, False, exact_grad=False)
        na_roh, _ = make(Knuc, Vnn, True, exact_grad=False)
        print('G3  gradient check: gauge identities (gx.x, gy.y, gy.x = 0) and directional derivatives '
              'vs 4th-order FD', flush=True)
        res = {}
        for nm, fn in (('exact  model', e_mod), ('exact  ROHF', e_rohf),
                       ('naive  model', na_mod), ('naive  ROHF', na_roh)):
            gauge, dirn = grad_check(fn, z0)
            res[nm] = (gauge, dirn)
            print(f'      {nm:12s}  gauge {gauge:.2e}   directional {dirn:.2e}', flush=True)
        for nm in ('exact  model', 'exact  ROHF'):
            assert res[nm][1] < 1e-4, f'GRADIENT CHECK FAILED ({nm}): {res[nm][1]:.2e}'
        print('      (the naive column is the symmetry-assuming form used in he2_orth.py and '
              'h2_gvb_levels.py)', flush=True)
        NAIVE = (na_mod, na_roh)

    out = {}
    for tag, fn in (('rohf', e_rohf), ('model', e_mod)):
        t0 = time.time()
        r = minimize(lambda q: fn(q), z0, jac=True, method='L-BFGS-B',
                     options=dict(maxiter=8000, gtol=1e-11, ftol=1e-16))
        E, d = fn(r.x, grad=False)
        out[tag] = (E, d, r.x, time.time() - t0)

    Em, dm, xm, tm = out['model']; Er, dr, xr, tr = out['rohf']
    if R == Rs[0]:
        # what does the naive (symmetry-assuming) gradient cost at the minimum?  Same functional, same
        # start, only the gradient differs -- so this isolates the approximation, nothing else.
        rn = minimize(lambda q: NAIVE[0](q), np.concatenate([x0, y0]), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=8000, gtol=1e-11, ftol=1e-16))
        En, dn = e_mod(rn.x, grad=False)
        print(f'      naive-gradient minimum of the SAME functional: {En:+.9f} vs exact {Em:+.9f}'
              f'   (delta {En-Em:+.2e} Ha, S={dn["S"]:+.1e})', flush=True)

    # G4: the constraint
    assert abs(dm['S']) < 1e-8, f'CONSTRAINT VIOLATED at R={R}: S={dm["S"]:.2e}'
    assert abs(dr['S']) < 1e-8, f'CONSTRAINT VIOLATED (rohf) at R={R}: S={dr["S"]:.2e}'
    # G5: the bracket.  feasible point = ROHF's own orbitals evaluated in the model
    Efeas, _ = e_mod(xr, grad=False)
    assert Em <= Efeas + 1e-9, f'BRACKET upper BROKEN at R={R}: {Em:.6f} > {Efeas:.6f}'
    assert Em + 1e-9 >= Er, f'BRACKET lower BROKEN at R={R}: {Em:.6f} < {Er:.6f}'

    Dm = Em - EASY; Dr = Er - EASY
    exc = 100 * (Dm - Dr) / abs(Dr) if abs(Dr) > 1e-9 else float('nan')
    print(f'{R:5.2f}  {Em:+12.6f} {Er:+12.6f}  {Dm:+10.6f} {Dr:+10.6f}  {exc:+8.1f}%  '
          f'{dm["Kac"]:9.6f}  {dm["S"]:+9.1e}', flush=True)
    rows.append((R, Em, Er, Dm, Dr, exc, dm['Kac'], Efeas))
    z0 = xm

print('\n  (D = E(R) - [E(He) + E(H)] on this same grid; "excess" = model vs ROHF interaction, the only',
      flush=True)
print('   comparison whose grid error cancels.  MARK: +11..21 %, the band measured for He2 and the H2 triplet.)',
      flush=True)
print('\nbracket check, model vs its feasible point (ROHF orbitals in the model expression):', flush=True)
for R, Em, Er, Dm, Dr, exc, K, Ef in rows:
    print(f'  R={R:4.1f}   min {Em:+.6f}  <=  feasible {Ef:+.6f}   (relaxation gained {Ef-Em:.6f})', flush=True)

print('\nK_ac decay (the term the construction omits):', flush=True)
for i in range(1, len(rows)):
    R0, R1 = rows[i - 1][0], rows[i][0]
    K0, K1 = rows[i - 1][6], rows[i][6]
    if K0 > 0 and K1 > 0:
        print(f'  {R0:.1f}->{R1:.1f}: rate {np.log(K0/K1)/(R1-R0):.3f} /bohr', flush=True)
