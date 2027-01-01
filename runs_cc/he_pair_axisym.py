"""
HELIUM, THE ANGULAR CHANNEL: does the pair split LEFT-RIGHT as well as IN-OUT?  (2027-01-01, Claes)

WHERE THIS COMES FROM.  he_pair_radial.py applied H2's pair functional to He with both functions spherically
symmetric and found the energy leaves 2hom: E -2.877940 at S 0.8789, radii 0.687 / 1.219 -- an INNER and an
OUTER shell.  That is RADIAL avoidance.  But a spherical reduction forbids the other kind by construction:
two electrons on OPPOSITE SIDES of the same nucleus at the same radius, which is the left-right split H2 has
between its two protons.  So 38.8 % of He's correlation is all the radial pair COULD reach -- not a measure
of the pair, a measure of the reduction.  This run removes the reduction.

THE GRID.  axisym_realqm: functions of (z, rho), axially symmetric about z but FREE in z.  That admits
  - in-out   (both functions spherically symmetric, different widths)      <- what the radial code had
  - left-right (one function displaced to +z, the other to -z)             <- the angular channel, new
  - any mixture,
so the minimiser is not told which to use.  Full 3D would add nothing for a two-function pair: two functions
define a plane through the nucleus, and the axis can be taken along their separation.

THE FUNCTIONAL IS H2's, UNCHANGED (h2_gvb_levels.py), one kernel at the origin, Z = 2, NO nuclear repulsion:
    E = [ h_aa s_b + h_bb s_a + 2 s h_ab + J + K ] / ( s_a s_b + s^2 ),    K = INT (ab) P[ab] dV.
Setting b = a gives 2hom = RHF exactly, so 2hom is INSIDE the search space and can only be left by lowering E.

THREE RUNS
  MIRROR  b = mirror(a) through z = 0.  A symmetric a forces b = a, so this branch holds 2hom and the PURE
          ANGULAR pair and nothing else: it is the united-atom limit of the H2 GVB singlet, the exact
          counterpart of he_pair_radial.py's orthohelium = the united-atom limit of the H2 triplet.
  FREE    a and b independent.  Everything the grid allows; started from radial, angular, mixed and 2hom.
  2hom    b = a, the RHF reference on the IDENTICAL grid.

GATES
  G1  one electron at the origin, Z=2:  -2.0 (He+).
  G2  2hom:  the recorded axisym He atom -2.860359 (he2_dir.py), basis limit -2.861680.
  G3  gauge invariance under a -> alpha a, b -> beta b independently.
  G4  analytic gradient vs 4th-order directional finite difference.  The house Pf overrides the outer
      boundary with the monopole q/r and is therefore NOT symmetric, so K's gradient uses the EXACT adjoint
      dP_adj (heh_orth.py): the naive 2 P[ab] V b form is wrong by ~1e-3 relative.
  G5  E(free) <= E(mirror) <= E(2hom), each search space containing the one before it.
  Reference: exact He -2.903724.  Radial in-out on its own 1D grid: -2.877940 (DIFFERENT grid, see caveat).

usage: python3 he_pair_axisym.py [h=0.1] [L=12] [Z=2]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 12)); Z = float(o.get('Z', 2.0))
SOFT = 0.285 * h
EXACT = -2.903724; RHF_LIM = -2.861680; AXISYM_2HOM = -2.860359; RADIAL_PAIR = -2.877940

print(f'He pair, axisym (angular channel open).  h={h} L={L} Z={Z} soft={SOFT:.4f}', flush=True)
g = Grid(L, L, h, zmin=-L); Sst = stiffness(g); Vc = g.V
assert g.nz % 2 == 0
mir = (np.arange(g.nz)[::-1][:, None] * g.nr + np.arange(g.nr)[None, :]).ravel()

Lap = laplacian(g).tolil()
rr = np.sqrt(g.Z ** 2 + g.R ** 2).ravel()
bnd = np.zeros(g.N, bool)
bnd[g.idx(0, np.arange(g.nr))] = True
bnd[g.idx(g.nz - 1, np.arange(g.nr))] = True
bnd[g.idx(np.arange(g.nz), g.nr - 1)] = True
for k in np.where(bnd)[0]:
    Lap.rows[k] = [k]; Lap.data[k] = [1.0]
LU = splu(Lap.tocsc())
zz = g.Z.ravel()


def Pf(dens):
    q = float(np.sum(dens * Vc))
    bb = 4 * np.pi * dens * Vc; bb[bnd] = q / rr[bnd]
    return LU.solve(bb)


def dP_adj(w):
    """EXACT derivative of sum(w * Pf(dens) * Vc) w.r.t. dens, holding w.  NOT Pf(w)*Vc: the monopole
    boundary override makes the discrete Coulomb operator non-symmetric (heh_orth.py)."""
    m = LU.solve(w * Vc, trans='T')
    C = float(np.sum(m[bnd] / rr[bnd]))
    return np.where(bnd, 0.0, 4 * np.pi * m * Vc) + C * Vc


Knuc = kernel_potential(g, [(0.0, Z)], SOFT)
Hone = (Sst + sp.diags(-Knuc * Vc)).tocsr()


def energy(y, grad=True, mode='free'):
    """mode: 'free' (y = [a, b]), 'mirror' (y = a, b = mirror(a)), 'hom' (y = a, b = a)."""
    if mode == 'free':
        a, b = y[:g.N], y[g.N:]
    elif mode == 'mirror':
        a, b = y, y[mir]
    else:
        a = b = y
    sa = float(np.sum(a * a * Vc)); sb = float(np.sum(b * b * Vc)); s = float(np.sum(a * b * Vc))
    Dn = sa * sb + s * s
    if not np.isfinite(Dn) or Dn < 1e-13:
        return (1e6, np.zeros_like(y)) if grad else (1e6, None)
    Ha = Hone @ a; Hb = Hone @ b
    haa = float(a @ Ha); hbb = float(b @ Hb); hab = float(a @ Hb)
    Paa = Pf(a * a); Pbb = Pf(b * b); Pab = Pf(a * b)
    J = float(np.sum(a * a * Pbb * Vc)); K = float(np.sum(a * b * Pab * Vc))
    E = (haa * sb + hbb * sa + 2 * s * hab + J + K) / Dn
    if not np.isfinite(E):
        return (1e6, np.zeros_like(y)) if grad else (1e6, None)
    if not grad:
        return E, dict(sa=sa, sb=sb, s=s, S=s / np.sqrt(sa * sb), J=J, K=K, a=a, b=b)
    # Every place a function sits INSIDE Pf needs the exact adjoint, not Pf's own value.
    #   J = INT a^2 P[b^2]:  a is OUTSIDE  -> dJ/da = 2 P[b^2] V a   (plain)
    #                        b is INSIDE   -> dJ/db = 2 b dP_adj(a^2)
    #   K = INT (ab) P[ab]:  each of a, b is outside once and inside once.
    # Using the plain form for dJ/db failed G4 at 2.0e-05 on the steepest direction while the a-block
    # alone read 3.8e-07, which is what localised it.
    dPab = dP_adj(a * b); dPaa = dP_adj(a * a)
    dNa = (2 * sb * Ha + 2 * hbb * Vc * a + 2 * hab * Vc * b + 2 * s * Hb
           + 2 * Pbb * Vc * a + b * Pab * Vc + b * dPab)
    dNb = (2 * sa * Hb + 2 * haa * Vc * b + 2 * hab * Vc * a + 2 * s * Ha
           + 2 * b * dPaa + a * Pab * Vc + a * dPab)
    ga = (dNa - E * 2 * (sb * Vc * a + s * Vc * b)) / Dn
    gb = (dNb - E * 2 * (sa * Vc * b + s * Vc * a)) / Dn
    if mode == 'free':
        return E, np.concatenate([ga, gb])
    if mode == 'mirror':
        return E, ga + gb[mir]
    return E, ga + gb


# ---- G1 -------------------------------------------------------------------------------------------------
_w = 1.0 / np.sqrt(Vc); _A = (sp.diags(_w) @ Hone @ sp.diags(_w)).tocsr()
e1 = float(eigsh(_A, k=1, which='SA', tol=1e-11, maxiter=200000)[0][0])
print(f'G1  one electron Z={Z}: {e1:+.6f}   (exact {-Z*Z/2:+.1f}, {100*(e1+Z*Z/2)/(Z*Z/2):+.3f} %)', flush=True)


def norm(v):
    return v / np.sqrt(float(np.sum(v * v * Vc)))


def sph(zeta):
    return norm(np.exp(-zeta * rr))


def pol(zeta, c):
    """a spherical function polarised along +z: the angular (left-right) direction."""
    return norm(np.exp(-zeta * rr) * (1.0 + c * zz))


# ---- G2: 2hom -------------------------------------------------------------------------------------------
t0 = time.time()
r2 = minimize(lambda y: energy(y, mode='hom'), sph(1.6875), jac=True, method='L-BFGS-B',
              options=dict(maxiter=8000, gtol=1e-12, ftol=1e-17))
E2HOM = energy(r2.x, grad=False, mode='hom')[0]
print(f'G2  2hom: {E2HOM:+.6f}   (axisym record {AXISYM_2HOM:+.6f}, basis limit {RHF_LIM:+.6f}, '
      f'{100*(E2HOM-RHF_LIM)/abs(RHF_LIM):+.3f} %)   [{time.time()-t0:.0f}s]', flush=True)
assert abs(E2HOM - AXISYM_2HOM) < 2e-4, f'2hom does not reproduce the axisym record: {E2HOM:+.6f}'

# ---- G3: gauge ------------------------------------------------------------------------------------------
yt = np.concatenate([pol(2.0, 0.4), pol(1.4, -0.3)])
Eg = energy(yt, grad=False)[0]
Eg1 = energy(np.concatenate([3.0 * yt[:g.N], yt[g.N:]]), grad=False)[0]
Eg2 = energy(np.concatenate([yt[:g.N], 0.2 * yt[g.N:]]), grad=False)[0]
spread = max(abs(Eg1 - Eg), abs(Eg2 - Eg))
print(f'G3  gauge: E {Eg:+.10f}  a->3a {Eg1:+.10f}  b->0.2b {Eg2:+.10f}   spread {spread:.2e}', flush=True)
assert spread < 1e-9, 'GAUGE INVARIANCE BROKEN'

# ---- G4: gradient ---------------------------------------------------------------------------------------
rng = np.random.default_rng(11)
E0, gan = energy(yt)
out = []
for nm, d in (('steepest', gan.copy()), ('random both', rng.normal(size=2 * g.N)),
              ('random a', np.concatenate([rng.normal(size=g.N), np.zeros(g.N)]))):
    d = d / np.linalg.norm(d); e = 1e-5
    f = lambda q: energy(yt + q * d, grad=False)[0]
    d4 = (-f(2 * e) + 8 * f(e) - 8 * f(-e) + f(-2 * e)) / (12 * e)
    out.append((nm, abs(float(gan @ d) - d4) / max(abs(d4), 1e-14)))
print('G4  gradient vs 4th-order directional FD: ' + '   '.join(f'{nm} {v:.1e}' for nm, v in out), flush=True)
assert out[0][1] < 1e-6, f'GRADIENT CHECK FAILED (steepest): {out[0][1]:.2e}'


def shape(a, b):
    """<z> separates the ANGULAR split (the two functions sit on opposite sides) from the RADIAL one
    (<z> = 0 for both, <r> differs)."""
    a = norm(a); b = norm(b)
    za = float(np.sum(a * a * zz * Vc)); zb = float(np.sum(b * b * zz * Vc))
    ra = float(np.sum(a * a * rr * Vc)); rb = float(np.sum(b * b * rr * Vc))
    return za, zb, ra, rb


def report(tag, E, d):
    za, zb, ra, rb = shape(d['a'], d['b'])
    kind = 'ANGULAR' if max(abs(za), abs(zb)) > 0.02 else 'radial'
    if abs(ra - rb) > 0.02 * max(ra, rb) and max(abs(za), abs(zb)) > 0.02:
        kind = 'BOTH'
    elif max(abs(za), abs(zb)) <= 0.02 and abs(ra - rb) <= 0.02 * max(ra, rb):
        kind = '2hom'
    print(f'  {tag:30s} E {E:+.6f}  S {d["S"]:.6f}  <z> {za:+.4f}/{zb:+.4f}  '
          f'<r> {ra:.4f}/{rb:.4f}  -> {kind}', flush=True)


# ---- MIRROR: the pure angular branch ----------------------------------------------------------------------
print('\nMIRROR  b = mirror(a) through z=0: holds 2hom and the PURE ANGULAR pair, nothing else.', flush=True)
bestm = None
for tag, (zeta, c) in (('weak polarisation', (1.80, 0.15)),
                       ('medium', (1.70, 0.45)),
                       ('strong', (1.55, 0.90))):
    t0 = time.time()
    rm = minimize(lambda y: energy(y, mode='mirror'), pol(zeta, c), jac=True, method='L-BFGS-B',
                  options=dict(maxiter=12000, gtol=1e-12, ftol=1e-17))
    E, d = energy(rm.x, grad=False, mode='mirror')
    report(f'start {tag}', E, d)
    if bestm is None or E < bestm[0]:
        bestm = (E, d)

# ---- FREE ---------------------------------------------------------------------------------------------
print('\nFREE  a and b independent: in-out, left-right and any mixture all available.', flush=True)
bestf = None
starts = (('radial (in/out)', (sph(2.40), sph(1.05))),
          ('angular (left/right)', (pol(1.70, 0.45), pol(1.70, -0.45))),
          ('both at once', (pol(2.30, 0.40), pol(1.15, -0.40))),
          ('2hom + tiny split', (sph(1.90), sph(1.55))))
for tag, (a0, b0) in starts:
    t0 = time.time()
    rf = minimize(lambda y: energy(y), np.concatenate([a0, b0]), jac=True, method='L-BFGS-B',
                  options=dict(maxiter=16000, gtol=1e-12, ftol=1e-17))
    E, d = energy(rf.x, grad=False)
    report(f'start {tag}', E, d)
    if bestf is None or E < bestf[0]:
        bestf = (E, d)

Em, dm = bestm
Ef, df = bestf
print(f'\n{"="*95}', flush=True)
print(f'  2hom            {E2HOM:+.6f}', flush=True)
print(f'  mirror/angular  {Em:+.6f}   gain over 2hom {E2HOM-Em:+.6f} Ha '
      f'({(E2HOM-Em)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  FREE            {Ef:+.6f}   gain over 2hom {E2HOM-Ef:+.6f} Ha '
      f'({(E2HOM-Ef)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  exact He        {EXACT:+.6f}   free vs exact {Ef-EXACT:+.6f} Ha '
      f'({(Ef-EXACT)*627.5095:+.2f} kcal/mol)', flush=True)
print(f'  correlation recovered by the free pair: {100*(E2HOM-Ef)/(E2HOM-EXACT):.1f} %', flush=True)
assert Ef <= Em + 1e-9, 'G5 BROKEN: free is above mirror, whose space it contains'
assert Em <= E2HOM + 1e-9, 'G5 BROKEN: mirror is above 2hom, which is inside its space'
print(f'\n  CAVEAT: the radial pair {RADIAL_PAIR:+.6f} was computed on a 1D radial grid, NOT this one.'
      f'  Compare gains over each grid\'s OWN 2hom, never the totals.', flush=True)
