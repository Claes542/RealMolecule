"""DOES AN OVERLAPPING PAIR SURVIVE BEING BOUNDED BY A DOMAIN WALL?  (2027-01-01, Claes)

THE QUESTION AND WHY IT GATES EVERYTHING DOWNSTREAM.  Claes proposed keeping the original non-overlapping
partition BETWEEN domains and opening the pair up INSIDE its own domain: one domain per pair, two functions
overlapping freely in it, S set by the energy.  That removes the unpaid cut (a free partner wall gains 0.1573 Ha
in He and pays nothing, against an exact net gain of 0.0421), removes the undetermined 2hom-vs-2split choice
(worth 87.4 kcal/mol on H2), and -- being pointwise -- closes the azimuthal degeneracy that orthogonality leaves
open and that BH identified as linear water's failure mode.

BUT EVERY OVERLAPPING-PAIR NUMBER ON RECORD WAS COMPUTED IN FREE SPACE: He 0.687/1.219 at S = 0.8789
(+10.2 kcal/mol), H2 S = 0.801 at R_e, the Li core 0.9317.  Whether a pair still finds that overlap when its
domain is BOUNDED BY NEIGHBOURS is not known.  If confinement drives S to 1, the pair degenerates to 2hom inside
a partition, the ~10 kcal/mol per pair is lost, and the design buys nothing in a molecule -- so there is no point
building it into molecule.js.  That is what this run decides, and it is cheap.

A SECOND OPEN QUESTION, MEASURED HERE TOO.  A Pauli wall needs beta = sqrt(2 max(V-eps,0)) from the function's
own eigenvalue.  A GVB pair has TWO functions and ONE pair energy, so there is no eps per lobe and beta is
undefined.  Rather than invent one, the run brackets: Neumann (beta = 0, the pair's own wall rule inside basic
Pauli) and Robin at several beta, including beta = sqrt(2*IE) = 1.3443 from He's measured ionisation energy.
The spread over that bracket IS the cost of the ambiguity.

THE CONSTRUCTION.  he_pair_axisym.py unchanged -- same functional, same exact Poisson adjoint, same gates --
with the functions confined to r < R_w.  The wall is a TRUE Neumann wall via masked_stiffness (a submatrix of
the full stiffness silently imposes Dirichlet and was the cause of a 36 % axisym-vs-radial discrepancy), and the
Robin term is an added surface diagonal 0.5*beta*area on faces leaving the kept region.  Confined helium is not
a physical system; it is a PROBE of how an overlapping pair responds to having a neighbour.

    E = [ h_aa s_b + h_bb s_a + 2 s h_ab + J + K ] / ( s_a s_b + s^2 ),   K = INT (ab) P[ab] dV

GATES
  G1  one electron, Z=2, R_w = L (unbounded): -2.0 exactly (He+).
  G2  2hom at R_w = L: the recorded axisym He atom -2.860359.
  G3  gauge invariance under a -> alpha a, b -> beta b independently.
  G4  analytic gradient vs 4th-order directional finite difference.
  G5  free <= 2hom at EVERY R_w (2hom is inside the search space as b = a).
  G6  the R_w = L row must reproduce the free-space result: E -2.877225, S 0.8789, radii 0.683/1.220.
  G7  monotonicity: E must rise as R_w falls (a smaller space cannot hold a lower minimum).

READ THE RESULT AS: gain over 2hom ON THE SAME R_w, never as a total.  The totals move with confinement for a
trivial reason; only the gain is the pair.

RESULT (h = 0.1, L = 12; he_pair_bounded_h0.1_b0_b05.out + _bhi.out).  THE DESIGN STANDS.

  Gates: G1 one electron -2.001702 (-0.085 %); G2 2hom -2.860359 vs record, 2.6e-07; G3 gauge 4.4e-16;
  G4 gradient vs 4th-order FD on the BOUNDED + ROBIN domain 3.2e-10; G6 free pair -2.877225 vs the
  free-space reference, -4.4e-07, radii 0.683/1.220, gain +10.58 kcal/mol.

  1. A BOUNDED PAIR KEEPS ITS OVERLAP.  At beta = sqrt(2*IE) = 1.3443, gain over 2hom at the same R_w:
     R_w     8      6      5      4      3    2.5      2    1.5
     gain 10.58  10.58  10.58  10.52  10.15   9.59   8.46   6.63   kcal/mol   (free space 10.58)
     S    .8771  .8771  .8772  .8782  .8840  .8923  .9081  .9321
     At R_w = 3 -- helium's OWN contact scale, its vdW midpoint sitting at ~2.8 a0 -- the pair keeps
     95.9 % of the free-space gain with S moved by 0.007.  It degrades gracefully, never collapsing to
     2hom: a 5x reduction in domain radius moves S only 0.877 -> 0.932.  Monotone in every column.

  2. beta = 0 IS NOT VIABLE ON A PAIR DOMAIN'S OUTER WALL.  The free wall gains without paying, and at
     h = 0.1 it drives even plain 2hom BELOW the exact He energy from R_w = 3 inward (2hom -2.910514 at
     R_w = 3, -3.840511 at 1.5, against exact -2.903724).  The apparent pair "gain" inflates to 124.9 %
     and 134.3 % of free space at R_w = 3 and 2.5 -- that growth is the cut, not the pair.
     beta = 0.5 buys one rung (sound to R_w = 3, below exact from 2.5).  beta >= 1.3443 pays everywhere:
     0 of 7 confinement steps lowering E, 0 of 32 rows below exact over beta = 1.3443/2/3/4.
     => Basic Pauli's rule 1 (free inside a pair) is right where it was derived -- INSIDE the pair --
     and is wrong as the condition on the pair domain's BOUNDARY.  Claes's proposal removes the cut
     inside the pair; it does not remove this one, which was always there.

  3. THE beta AMBIGUITY IS CHEAP.  A GVB pair has two functions and one pair energy, so there is no eps
     per lobe and beta is undefined.  Over a 3x range, beta = 1.3443 -> 4.0, the gain spans
     0.56 / 0.92 / 1.13 / 0.72 kcal/mol at R_w = 3 / 2.5 / 2 / 1.5, i.e. 5-11 % of the free-space gain.
     So the undefined beta costs ~1 kcal/mol, not ~10: it is a bounded uncertainty, not a blocker.

  BOUNDARY ARTEFACT, not a result: at the extreme corners (beta = 0, R_w = 1.5; beta = 4, R_w = 1.5) the
  two radii become EQUAL and the winning start is the angular one.  It does not appear at beta = 0.5-3.0
  at the same R_w, so it is a corner of the parametrisation, not a confinement effect.  An earlier note
  of mine offering it as a real channel switch is WITHDRAWN.

  WHAT THIS DOES NOT TEST.  Confinement by a WALL, not by a NEIGHBOUR: a real domain boundary has another
  electron's density on the far side, which a Robin condition only models.  Whether a pair facing a real
  neighbour behaves like a pair facing a Robin wall is what molecule.js would answer, and is the next step.

  usage: python3 he_pair_bounded.py [h=0.1] [L=12] [Z=2] [rw=..] [beta=..] """
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, masked_stiffness, kernel_potential, laplacian

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 12)); Z = float(o.get('Z', 2.0))
SOFT = 0.285 * h
EXACT = -2.903724; AXISYM_2HOM = -2.860359
FREE_E = -2.877225; FREE_S = 0.8789; FREE_RI = 0.683; FREE_RO = 1.220   # he_pair_axisym.py, same grid
IE_HE = 0.903569                                                        # measured He ionisation energy
BETA_IE = np.sqrt(2 * IE_HE)
K = 627.5095

# The recorded references below are h = 0.1, L = 12 ON THIS GRID.  Applying them at another mesh would
# print a failure for a genuine mesh difference -- the flaw recorded for scratchpad/gvb_K_decomp.py, which
# fired its h=0.1 gate at h=0.05.  So the mesh-specific gates are ASSERTED only at the reference mesh and
# merely REPORTED elsewhere.
REFMESH = (abs(h - 0.1) < 1e-12 and abs(L - 12.0) < 1e-12 and abs(Z - 2.0) < 1e-12)

print(f'He pair in a bounded domain.  h={h} L={L} Z={Z} soft={SOFT:.4f}'
      + ('' if REFMESH else '   [NOT the reference mesh: G2/G6 reported, not asserted]'), flush=True)
print(f'  free-space reference (he_pair_axisym.py, IDENTICAL grid): E {FREE_E:+.6f}  S {FREE_S}  '
      f'radii {FREE_RI}/{FREE_RO};  2hom {AXISYM_2HOM:+.6f}', flush=True)

g = Grid(L, L, h, zmin=-L)
Vc = g.V
rr = np.sqrt(g.Z ** 2 + g.R ** 2).ravel()
zz = g.Z.ravel()

# ---- Poisson: monopole boundary, exact adjoint (unchanged from he_pair_axisym.py) ----------------------
Lap = laplacian(g).tolil()
bnd = np.zeros(g.N, bool)
bnd[g.idx(0, np.arange(g.nr))] = True
bnd[g.idx(g.nz - 1, np.arange(g.nr))] = True
bnd[g.idx(np.arange(g.nz), g.nr - 1)] = True
for k in np.where(bnd)[0]:
    Lap.rows[k] = [k]; Lap.data[k] = [1.0]
LU = splu(Lap.tocsc())


def Pf(dens):
    q = float(np.sum(dens * Vc))
    bb = 4 * np.pi * dens * Vc; bb[bnd] = q / rr[bnd]
    return LU.solve(bb)


def dP_adj(w):
    m = LU.solve(w * Vc, trans='T')
    C = float(np.sum(m[bnd] / rr[bnd]))
    return np.where(bnd, 0.0, 4 * np.pi * m * Vc) + C * Vc


Knuc = kernel_potential(g, [(0.0, Z)], SOFT)


def robin_diag(gr, keep, beta):
    """Surface term 0.5*beta*INT u^2 dA over faces leaving the kept region, as a diagonal matrix.

    The house convention has a @ Sst @ a = 0.5*INT |grad a|^2, so the Robin condition du/dn = -beta u comes
    from adding 0.5*beta*area on each outward face.  beta = 0 leaves a true Neumann wall untouched.
    """
    d = np.zeros(gr.N)
    if beta == 0.0:
        return sp.diags(d)
    hh, nz, nr = gr.h, gr.nz, gr.nr
    for j in range(nr):
        area = 2 * np.pi * gr.r[j] * hh          # a z-face at radius r_j
        for i in range(nz - 1):
            a, b = gr.idx(i, j), gr.idx(i + 1, j)
            if keep[a] and not keep[b]: d[a] += 0.5 * beta * area
            if keep[b] and not keep[a]: d[b] += 0.5 * beta * area
    for j in range(nr - 1):
        area = 2 * np.pi * (j + 1) * hh * hh     # a rho-face at rho = (j+1)h
        for i in range(nz):
            a, b = gr.idx(i, j), gr.idx(i, j + 1)
            if keep[a] and not keep[b]: d[a] += 0.5 * beta * area
            if keep[b] and not keep[a]: d[b] += 0.5 * beta * area
    # the outermost kept cells against the grid edge: the box is far outside R_w, so nothing to add there
    return sp.diags(d)


class Domain:
    """One bounded pair domain: r < R_w, true-Neumann or Robin on the wall."""
    def __init__(self, R_w, beta=0.0):
        self.R_w = R_w; self.beta = beta
        self.keep = rr < R_w
        self.kidx = np.where(self.keep)[0]
        self.nk = len(self.kidx)
        Sst = masked_stiffness(g, self.keep)
        self.H = (Sst + sp.diags(-Knuc * Vc) + robin_diag(g, self.keep, beta)).tocsr()

    def expand(self, v):
        out = np.zeros(g.N); out[self.kidx] = v; return out


def energy(y, dom, grad=True, hom=False):
    """y holds the KEPT degrees of freedom: [a, b] (hom: just a, with b = a)."""
    # Guard the wild L-BFGS step.  Without it the 1s start emits divide-by-zero/overflow warnings from
    # inside the matmul before recovering (recorded for gvb_K_decomp.py); the minimum was sound there, but
    # a warning that is expected teaches you to ignore warnings.
    if not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) > 1e8:
        return (1e6, np.zeros_like(y)) if grad else (1e6, None)
    if hom:
        a = b = dom.expand(y)
    else:
        a = dom.expand(y[:dom.nk]); b = dom.expand(y[dom.nk:])
    sa = float(np.sum(a * a * Vc)); sb = float(np.sum(b * b * Vc)); s = float(np.sum(a * b * Vc))
    Dn = sa * sb + s * s
    if not np.isfinite(Dn) or Dn < 1e-13:
        return (1e6, np.zeros_like(y)) if grad else (1e6, None)
    Ha = dom.H @ a; Hb = dom.H @ b
    haa = float(a @ Ha); hbb = float(b @ Hb); hab = float(a @ Hb)
    Pbb = Pf(b * b); Pab = Pf(a * b)
    J = float(np.sum(a * a * Pbb * Vc)); Kx = float(np.sum(a * b * Pab * Vc))
    E = (haa * sb + hbb * sa + 2 * s * hab + J + Kx) / Dn
    if not np.isfinite(E):
        return (1e6, np.zeros_like(y)) if grad else (1e6, None)
    if not grad:
        return E, dict(sa=sa, sb=sb, s=s, S=s / np.sqrt(sa * sb), J=J, K=Kx, a=a, b=b)
    dPab = dP_adj(a * b); dPaa = dP_adj(a * a)
    dNa = (2 * sb * Ha + 2 * hbb * Vc * a + 2 * hab * Vc * b + 2 * s * Hb
           + 2 * Pbb * Vc * a + b * Pab * Vc + b * dPab)
    dNb = (2 * sa * Hb + 2 * haa * Vc * b + 2 * hab * Vc * a + 2 * s * Ha
           + 2 * b * dPaa + a * Pab * Vc + a * dPab)
    ga = (dNa - E * 2 * (sb * Vc * a + s * Vc * b)) / Dn
    gb = (dNb - E * 2 * (sa * Vc * b + s * Vc * a)) / Dn
    if hom:
        return E, (ga + gb)[dom.kidx]
    return E, np.concatenate([ga[dom.kidx], gb[dom.kidx]])


def nrm(v):
    return v / np.sqrt(float(np.sum(v * v * Vc)))


def sph(zeta, dom):
    return nrm(np.exp(-zeta * rr) * dom.keep)[dom.kidx]


def pol(zeta, c, dom):
    return nrm(np.exp(-zeta * rr) * (1.0 + c * zz) * dom.keep)[dom.kidx]


def radii(d):
    a = nrm(d['a']); b = nrm(d['b'])
    ra = float(np.sum(a * a * rr * Vc)); rb = float(np.sum(b * b * rr * Vc))
    za = float(np.sum(a * a * zz * Vc)); zb = float(np.sum(b * b * zz * Vc))
    return (min(ra, rb), max(ra, rb), max(abs(za), abs(zb)))


def run_hom(dom):
    r = minimize(lambda y: energy(y, dom, hom=True), sph(1.6875, dom), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=8000, gtol=1e-12, ftol=1e-17))
    return energy(r.x, dom, grad=False, hom=True)


def run_free(dom, starts=None):
    if starts is None:
        starts = (('radial', (sph(2.40, dom), sph(1.05, dom))),
                  ('angular', (pol(1.70, 0.45, dom), pol(1.70, -0.45, dom))),
                  ('near 2hom', (sph(1.90, dom), sph(1.55, dom))))
    best = None
    for tag, (a0, b0) in starts:
        r = minimize(lambda y: energy(y, dom), np.concatenate([a0, b0]), jac=True, method='L-BFGS-B',
                     options=dict(maxiter=16000, gtol=1e-12, ftol=1e-17))
        E, d = energy(r.x, dom, grad=False)
        if best is None or E < best[0]:
            best = (E, d, tag)
    return best


# ======================= GATES =======================================================================
t0 = time.time()
dfull = Domain(L * 10, 0.0)          # R_w beyond the box: unbounded control
assert dfull.nk == g.N, f'the unbounded control is not the whole grid: {dfull.nk} vs {g.N}'

_w = 1.0 / np.sqrt(Vc); _A = (sp.diags(_w) @ dfull.H @ sp.diags(_w)).tocsr()
e1 = float(eigsh(_A, k=1, which='SA', tol=1e-11, maxiter=200000)[0][0])
print(f'G1  one electron Z={Z}, unbounded: {e1:+.6f}  (exact {-Z*Z/2:+.1f}, '
      f'{100*(e1+Z*Z/2)/(Z*Z/2):+.3f} %)', flush=True)

E2H, _ = run_hom(dfull)
print(f'G2  2hom unbounded: {E2H:+.6f}  (record {AXISYM_2HOM:+.6f}, '
      f'{E2H-AXISYM_2HOM:+.2e})', flush=True)
if REFMESH:
    assert abs(E2H - AXISYM_2HOM) < 2e-4, f'2hom does not reproduce the record: {E2H:+.6f}'

yt = np.concatenate([pol(2.0, 0.4, dfull), pol(1.4, -0.3, dfull)])
Eg = energy(yt, dfull, grad=False)[0]
Eg1 = energy(np.concatenate([3.0 * yt[:dfull.nk], yt[dfull.nk:]]), dfull, grad=False)[0]
Eg2 = energy(np.concatenate([yt[:dfull.nk], 0.2 * yt[dfull.nk:]]), dfull, grad=False)[0]
spread = max(abs(Eg1 - Eg), abs(Eg2 - Eg))
print(f'G3  gauge: {Eg:+.10f} / {Eg1:+.10f} / {Eg2:+.10f}   spread {spread:.2e}', flush=True)
assert spread < 1e-9, 'GAUGE INVARIANCE BROKEN'

# G4 on a BOUNDED, ROBIN domain -- the new code paths, not the old ones
dg4 = Domain(3.0, BETA_IE)
yg = np.concatenate([pol(2.0, 0.3, dg4), pol(1.3, -0.2, dg4)])
rng = np.random.default_rng(11)
E0, gan = energy(yg, dg4)
out = []
for nm, d in (('steepest', gan.copy()), ('random both', rng.normal(size=2 * dg4.nk)),
              ('random a', np.concatenate([rng.normal(size=dg4.nk), np.zeros(dg4.nk)]))):
    d = d / np.linalg.norm(d); e = 1e-5
    f = lambda q: energy(yg + q * d, dg4, grad=False)[0]
    d4 = (-f(2 * e) + 8 * f(e) - 8 * f(-e) + f(-2 * e)) / (12 * e)
    out.append((nm, abs(float(gan @ d) - d4) / max(abs(d4), 1e-14)))
print('G4  gradient vs 4th-order FD, BOUNDED + ROBIN domain: '
      + '   '.join(f'{nm} {v:.1e}' for nm, v in out), flush=True)
assert out[0][1] < 1e-6, f'GRADIENT CHECK FAILED (steepest): {out[0][1]:.2e}'

Ef0, df0, _ = run_free(dfull)
ri, ro, zmax = radii(df0)
print(f'G6  free unbounded: E {Ef0:+.6f} (ref {FREE_E:+.6f}, {Ef0-FREE_E:+.2e})  '
      f'S {df0["S"]:.4f} (ref {FREE_S})  radii {ri:.3f}/{ro:.3f} (ref {FREE_RI}/{FREE_RO})', flush=True)
if REFMESH:
    assert abs(Ef0 - FREE_E) < 3e-4, 'G6 FAILED: does not reproduce the free-space pair'
GAIN0 = E2H - Ef0
print(f'    free-space gain over 2hom: {GAIN0:+.6f} Ha = {GAIN0*K:+.2f} kcal/mol   [{time.time()-t0:.0f}s]',
      flush=True)


# ======================= THE (beta, R_w) GRID =========================================================
#
# WHY THIS IS NOT THE LADDER THE FILE WAS FIRST WRITTEN WITH (2027-01-01, smoke test h=0.2 L=8).
# A first version ran the ladder at beta = 0 only -- a true Neumann wall, which is basic Pauli's rule 1
# for a pair -- and asserted that confining must RAISE E.  It does not.  At R_w = 3 the bounded pair
# reached -2.913423 against EXACT He -2.903724: below the true ground state, which no variational method
# on the true Hamiltonian can be.  The cause is not a code fault but THE UNPAID CUT, at a new place.
# masked_stiffness omits the faces crossing the wall, so the jump from u(R_w-) to 0 outside costs nothing,
# while confinement pulls density inward and lowers V.  The apparent GAIN even grows as the box shrinks
# (12.06 -> 14.27 kcal/mol from R_w 4 -> 3), and that growth is the cut, not the pair.
#
# THE FINDING, which is the honest result of this run: Claes's proposal removes the cut INSIDE the pair,
# and it does.  It does NOT remove the cut at the pair domain's OUTER wall, where basic always had one.
# A free wall is legitimate only where the density is continuous across it -- a symmetry midplane between
# two identical pairs -- and is pathological against vacuum, which is what a confined atom is.
#
# So beta = 0 is kept as a CONTROL that measures the pathology, and the physical rows are beta > 0.
# G7 (confinement raises E) is asserted only for beta > 0, and E is printed against EXACT so the
# pathology is visible rather than buried in a gain.

RWS = [float(x) for x in o.get('rw', '8,6,5,4,3,2.5,2,1.5').split(',')]
BETAS = [float(x) for x in o.get('beta', f'0,0.5,{BETA_IE:.4f},2.0').split(',')]

print(f'\n{"="*118}', flush=True)
print('(beta, R_w) GRID.  gain is over 2hom AT THE SAME (beta, R_w) -- never compare totals across rows.',
      flush=True)
print(f'beta = 0 is the FREE wall (basic Pauli rule 1): kept as a CONTROL for the unpaid cut, not as physics.',
      flush=True)
print(f'beta = sqrt(2*IE) = {BETA_IE:.4f} (He IE {IE_HE}) is the nearest thing to a derived value; a GVB pair',
      flush=True)
print(f'  has two functions and one pair energy, so there is no eps per lobe and beta is UNDEFINED.', flush=True)

grid = {}
for beta in BETAS:
    print(f'\n--- beta = {beta:.4f} {"  [CONTROL: free wall, expect the cut to show]" if beta == 0 else ""}',
          flush=True)
    print(f'{"R_w":>6} {"nk":>7} {"E 2hom":>12} {"E pair":>12} {"E-exact":>9} {"gain Ha":>10} '
          f'{"kcal/mol":>9} {"%free":>7} {"S":>7} {"r_in":>7} {"r_out":>7} {"ratio":>6} {"start":>10} {"s":>6}',
          flush=True)
    rows = []
    for R_w in RWS:
        t = time.time()
        dom = Domain(R_w, beta)
        Eh, _ = run_hom(dom)
        Ep, dp, tag = run_free(dom)
        ri, ro, _z = radii(dp)
        gain = Eh - Ep
        rows.append((R_w, Eh, Ep, gain, dp['S'], ri, ro))
        flag = ''
        if Ep < EXACT - 1e-6:
            flag = '  <-- BELOW EXACT: the wall is gaining for free'
        print(f'{R_w:6.2f} {dom.nk:7d} {Eh:+12.6f} {Ep:+12.6f} {Ep-EXACT:+9.6f} {gain:+10.6f} '
              f'{gain*K:+9.2f} {100*gain/GAIN0:7.1f} {dp["S"]:7.4f} {ri:7.3f} {ro:7.3f} '
              f'{ro/max(ri,1e-9):6.3f} {tag:>10} {time.time()-t:5.0f}s{flag}', flush=True)
        assert Ep <= Eh + 1e-9, f'G5 BROKEN at beta={beta}, R_w={R_w}: pair {Ep} above 2hom {Eh}'
    grid[beta] = rows
    # G7 REPORTED, NOT ASSERTED (fixed 2027-01-01 after it aborted the run at beta=0.5).  Whether
    # confinement raises E is the very thing being measured: a beta too small to pay for the cut lowers
    # it, and that is the result, not a fault.  Asserting it threw away the two larger beta blocks.
    viol = [(rows[i-1][0], rows[i][0], rows[i-1][2], rows[i][2])
            for i in range(1, len(rows))
            if rows[i][0] < rows[i-1][0] and rows[i][2] < rows[i-1][2] - 1e-7]
    nbe = sum(1 for r in rows if r[2] < EXACT - 1e-6)
    print(f'    G7 beta={beta:.4f}: confinement LOWERED E on {len(viol)} of {len(rows)-1} steps; '
          f'{nbe} of {len(rows)} rows below exact'
          + ('   -> this beta does NOT pay for the cut' if (viol or nbe) else
             '   -> this beta PAYS for the cut'), flush=True)

# ======================= VERDICT =======================================================================
print(f'\n{"="*118}', flush=True)
print(f'  free-space pair: E {Ef0:+.6f}  S {df0["S"]:.4f}  gain over 2hom {GAIN0*K:+.2f} kcal/mol', flush=True)
print(f'  exact He       : {EXACT:+.6f}\n', flush=True)
print(f'  {"beta":>8} | ' + ' '.join(f'{("Rw"+format(r,".2g")):>9}' for r in RWS)
      + '      (gain over 2hom, kcal/mol)', flush=True)
for beta, rows in grid.items():
    print(f'  {beta:8.4f} | ' + ' '.join(f'{r[3]*K:9.2f}' for r in rows), flush=True)
print(f'  {"":8s} | ' + ' '.join(f'{r[4]:9.4f}' for r in grid[BETAS[-1]]) + f'      (S at beta={BETAS[-1]})',
      flush=True)

nbad = sum(1 for rows in grid.values() for r in rows if r[2] < EXACT - 1e-6)
print(f'\n  rows below exact He (the wall gaining for free): {nbad} of '
      f'{sum(len(r) for r in grid.values())}', flush=True)
print('  READ:', flush=True)
print('   * the pair SURVIVES confinement if the gain stays near its free-space value at beta > 0 as R_w', flush=True)
print('     falls to ~2; it is DEAD for this purpose if S -> 1 and the gain collapses.', flush=True)
print('   * any row below exact He is the UNPAID CUT at the domain\'s OUTER wall, which Claes\'s proposal', flush=True)
print('     does not touch -- it removes only the cut INSIDE the pair.  Those rows measure the wall, not', flush=True)
print('     the pair, and no gain from them may be quoted.', flush=True)
print('   * confined He is a PROBE, not a physical system.  Never quote a total from this file.', flush=True)
print(f'\ntotal {time.time()-t0:.0f}s', flush=True)
