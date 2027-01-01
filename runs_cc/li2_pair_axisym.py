"""
Li2: THE FIRST MOLECULE WHERE A CORE PAIR AND A BOND PAIR COEXIST.  (2027-01-01, Claes: "Li2")

THE LADDER.  H2 settled the pair itself (overlap determined by K, four spectroscopic marks passed with
nothing fitted).  He2 showed the remaining error is the PARTITION, not the pair.  HeH showed the excess
is NOT one constant per interface class (+27..44 % against He2's +11..21 %).  Li2 is the next rung: two
cores and one bond, so the bond pair must live ORTHOGONAL to core electrons for the first time in a real
molecule, and the 2s-like bond function gets its node from that orthogonality rather than from a wall.

THE CONSTRUCTION
  core A   one function cA, doubly used (2hom).  core B = mirror(cA) through z = 0.
  bond     a GVB pair (b, mirror(b)) with the overlap determined by the energy, exactly as in H2.
  b is orthogonalised against span{cA, cB} by Gram-Schmidt; mirror(b) is then automatically orthogonal
  to the same span, the span being mirror-invariant.  Core-core orthogonality is NOT imposed -- at
  R ~ 5 the 1s overlap is ~1e-5 -- it is REPORTED as a diagnostic instead.

WHY 2hom CORES ARE DEFENSIBLE HERE, AND THIS IS NOT AN ASSUMPTION ANY MORE.  he_pair_radial.py over the
He-like series measured the gain of an inner+outer core over 2hom as nearly CONSTANT in Ha: 0.016319 (Z=2),
0.015007 (3), 0.014478 (4), 0.014020 (6), 0.013721 (10).  Two cores appear in Li2 and two in 2 Li, so the
correction cancels in D_e to the difference between a core at R = 5 and a core at infinity -- far below
everything else here.  The TOTAL energy carries it; the binding energy does not.

  E = 2 h_AA + 2 h_BB + J_AA + J_BB + 4 J_AB            cores (4 electrons, every Coulomb pair once)
    + [h_bb s_b' + h_b'b' s_b + 2 s h_bb' + J + K]/(s_b s_b' + s^2)      the bond pair, H2's functional
    + INT rho_core P[rho_bond]                          core-bond, 4 x 2 = 8 pairs
    + Z^2 / R                                            Z = 3
  rho_core = 2 cA^2 + 2 cB^2 (4 e),  rho_bond = (b^2 s_b' + b'^2 s_b + 2 s b b')/(s_b s_b' + s^2) (2 e).

REFERENCE, same grid, same construction, one kernel:  E(Li) = 2 h_cc + J_cc + h_vv + 2 J_cv, v orthogonal
to c.  D_e = 2 E(Li) - E(Li2).  Experiment: R_e 5.051 a0, D_e 1.06 eV = 0.03896 Ha (Wikipedia/NIST).
NO Hartree-Fock number for Li2 is quoted: the search did not pin one, and this file quotes nothing it
has not either computed or cited.

GATES
  G1  one electron, two kernels Z=3 at +-R/2: the Li2^5+ ground state, finite and smooth in R.
  G2  E(Li+) = 2 h_cc + J_cc, one kernel: against the radial run's -7.235962 and the RHF limit -7.236415.
  G3  gauge invariance of the bond block under b -> alpha b (the core block is NOT gauge free: cA is
      normalised explicitly).
  G4  analytic gradient vs 4th-order directional finite difference.  Every function that sits INSIDE a
      Poisson solve needs the EXACT adjoint dP_adj, because the house Pf overrides the outer boundary
      with the monopole q/r and is therefore non-symmetric (heh_orth.py; he_pair_axisym.py lost 2.0e-05
      on exactly this).
  G5  mirror consistency: h_AA = h_BB and J_AA = J_BB to round-off.
  G6  DISSOCIATION: E(Li2, R large) -> 2 E(Li) on the identical grid, and S_bond -> 0.

usage: python3 li2_pair_axisym.py [h=0.1] [L=14] [Rs=4.0,4.6,5.0,5.4,6.0,10.0]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 14)); Z = float(o.get('Z', 3.0))
SOFT = 0.285 * h
_Rreq = [float(v) for v in o.get('Rs', '4.0,4.4,4.8,5.2,5.6,6.0,7.0,9.0').split(',')]
# COMMENSURATE R ONLY.  Grid nodes sit at +-(j+0.5)h, so R/h odd puts both kernels ON nodes while other R
# put them mid-cell, and a softened Z=3 kernel is 0.58 Ha deeper on a node at h=0.2.  Mixing the two
# classes in one curve produced a 1.16 Ha spike at R=5 with every other R flat.  h2_gvb_levels.py's
# convention is followed: R a multiple of 2h, so every kernel sits on a cell FACE.  The atom reference
# at -R/2 is then automatically in the same class.
Rs = sorted({round(round(v / (2 * h)) * 2 * h, 10) for v in _Rreq})
if Rs != sorted(round(v, 10) for v in _Rreq):
    print(f'  R snapped to multiples of 2h = {2*h}: {_Rreq} -> {Rs}', flush=True)
R_EXP = 5.051; DE_EXP = 0.03896          # 1.06 eV
R_GATE = None                            # set below: R_EXP snapped to the grid class
RADIAL_LIP = -7.235962; RHF_LIP = -7.236415
RADIAL_LI_2HOMCORE = -7.423639           # li_pair_radial.py, 1D radial grid, NOT this one

print(f'Li2, axisym.  h={h} L={L} Z={Z} soft={SOFT:.4f}  R = {Rs}', flush=True)
g = Grid(L, L, h, zmin=-L); Sst = stiffness(g); Vc = g.V
assert g.nz % 2 == 0
mir = (np.arange(g.nz)[::-1][:, None] * g.nr + np.arange(g.nr)[None, :]).ravel()
N = g.N

Lap = laplacian(g).tolil()
rr = np.sqrt(g.Z ** 2 + g.R ** 2).ravel()
bnd = np.zeros(N, bool)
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
    """EXACT derivative of sum(w * Pf(d) * Vc) w.r.t. d.  NOT Pf(w)*Vc: the monopole boundary override
    makes the discrete Coulomb operator non-symmetric."""
    m = LU.solve(w * Vc, trans='T')
    C = float(np.sum(m[bnd] / rr[bnd]))
    return np.where(bnd, 0.0, 4 * np.pi * m * Vc) + C * Vc


def ip(f, ge):
    return float(np.sum(f * ge * Vc))


def nrm(v):
    return v / np.sqrt(ip(v, v))


# ==========================================================================================================
# THE ATOM, same grid, one kernel:  E = 2 h_cc + J_cc + h_vv + 2 J_cv,  <c,v> = 0.
# ==========================================================================================================
def make_at(z0):
    return (Sst + sp.diags(-kernel_potential(g, [(z0, Z)], SOFT) * Vc)).tocsr()


def e_atom(zv, Hat, grad=True, core_only=False):
    x, y = zv[:N], zv[N:]
    nx = np.sqrt(ip(x, x))
    if not np.isfinite(nx) or nx < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    c = x / nx
    t = ip(c, y); p = y - c * t
    np_ = np.sqrt(ip(p, p))
    if not np.isfinite(np_) or np_ < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    v = p / np_
    Hc = Hat @ c; Hv = Hat @ v
    hcc = float(c @ Hc); hvv = float(v @ Hv)
    Pcc = Pf(c * c); Pvv = Pf(v * v)
    Jcc = ip(c * c, Pcc); Jcv = ip(c * c, Pvv)
    E = 2 * hcc + Jcc if core_only else 2 * hcc + Jcc + hvv + 2 * Jcv
    if not np.isfinite(E):
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    if not grad:
        return E, dict(S=ip(c, v), hcc=hcc, hvv=hvv, Jcc=Jcc, Jcv=Jcv, c=c, v=v)
    # J_cc: c outside once, inside once.  J_cv = INT c^2 P[v^2]: c outside, v inside.
    Gc = 4 * Hc + 2 * (c * Pcc * Vc + c * dP_adj(c * c))
    Gv = np.zeros(N)
    if not core_only:
        Gc = Gc + 2 * 2 * c * Pvv * Vc
        Gv = 2 * Hv + 2 * 2 * v * dP_adj(c * c)
    gp = (Gv - Vc * v * float(Gv @ v)) / np_
    gy = gp - Vc * c * float(gp @ c)
    Gc = Gc - t * gp - Vc * y * float(gp @ c)
    gx = (Gc - Vc * c * float(Gc @ c)) / nx
    return E, np.concatenate([gx, gy])


# ==========================================================================================================
# THE MOLECULE
# ==========================================================================================================
def make_mol(R):
    return (Sst + sp.diags(-kernel_potential(g, [(-R / 2, Z), (R / 2, Z)], SOFT) * Vc)).tocsr()


def e_mol(zv, Hm, R, grad=True):
    """PARITY PARAMETRISATION, forced on this script by a measured collapse.

    The first version left cA free with cB = mirror(cA) and did NOT impose core-core orthogonality, on
    the argument that the 1s overlap at R ~ 5 is ~1e-5.  The minimiser destroyed it: at R = 10 it drove
    <cA,cB> to -1.0, i.e. cA antisymmetric and the two cores the SAME function up to sign, with D_e
    running to +1.17 Ha (+31.9 eV).  Nothing in the energy forbids the four core electrons from sharing
    one function -- only the pair rule does (a domain holds 1 electron or a 2hom pair, never 4).

    So core-core orthogonality is NOT an approximation to be skipped, it is the Pauli constraint that
    keeps the two cores distinct, and it is imposed EXACTLY here:
        cA = (g + u)/sqrt(2),  cB = (g - u)/sqrt(2) = mirror(cA),   g symmetric, u antisymmetric,
    each normalised, whereupon <cA, cB> = (|g|^2 - |u|^2)/2 = 0 identically, with no multiplier.
    g and u are then an orthonormal basis of the core space, so the bond only needs two projections.
    """
    p, q, y = zv[:N], zv[N:2 * N], zv[2 * N:]
    sg = 0.5 * (p + p[mir]); su = 0.5 * (q - q[mir])
    ng = np.sqrt(ip(sg, sg)); nu = np.sqrt(ip(su, su))
    if not np.isfinite(ng) or ng < 1e-12 or not np.isfinite(nu) or nu < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    gsym = sg / ng; uasy = su / nu
    cA = (gsym + uasy) / np.sqrt(2.0)
    cB = cA[mir]
    t1 = ip(cA, cB)
    c1 = ip(gsym, y); c2 = ip(uasy, y)
    b = y - gsym * c1 - uasy * c2
    b2 = b[mir]

    sa = ip(b, b); sb = ip(b2, b2); s = ip(b, b2)
    Dn = sa * sb + s * s
    if not np.isfinite(Dn) or Dn < 1e-16:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)

    HA = Hm @ cA; HB = Hm @ cB
    hAA = float(cA @ HA); hBB = float(cB @ HB)
    PA = Pf(cA * cA); PB = PA[mir]
    JAA = ip(cA * cA, PA); JBB = ip(cB * cB, PB); JAB = ip(cA * cA, PB)
    Vcore = 2 * PA + 2 * PB

    Hb = Hm @ b; Hb2 = Hm @ b2
    hbb = float(b @ Hb); hb2 = float(b2 @ Hb2); hab = float(b @ Hb2)
    Pb2 = Pf(b2 * b2); Pw = Pf(b * b2)
    Jp = ip(b * b, Pb2); Kp = ip(b * b2, Pw)
    Nn = hbb * sb + hb2 * sa + 2 * s * hab + Jp + Kp
    Np = b * b * sb + b2 * b2 * sa + 2 * s * b * b2          # rho_bond * Dn
    A = float(np.sum(Np * Vcore * Vc))
    F = (Nn + A) / Dn
    Ecore = 2 * hAA + 2 * hBB + JAA + JBB + 4 * JAB
    E = Ecore + F + Z * Z / R
    if not np.isfinite(E):
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    if not grad:
        return E, dict(S=s / np.sqrt(sa * sb), Score=t1, Ecore=Ecore, Epair=Nn / Dn, Ecb=A / Dn,
                       cA=cA, b=b, b2=b2, JAB=JAB, Kp=Kp / (sa * sb), qb=Np / Dn)

    # ---- bond block ----
    dPw = dP_adj(b * b2)
    dNb = (2 * sb * Hb + 2 * hb2 * Vc * b + 2 * hab * Vc * b2 + 2 * s * Hb2
           + 2 * Pb2 * Vc * b + b2 * Pw * Vc + b2 * dPw)
    dNb2 = (2 * sa * Hb2 + 2 * hbb * Vc * b2 + 2 * hab * Vc * b + 2 * s * Hb
            + 2 * b2 * dP_adj(b * b) + b * Pw * Vc + b * dPw)
    Ab1 = float(np.sum(b * b * Vcore * Vc)); Ab2 = float(np.sum(b2 * b2 * Vcore * Vc))
    Aw = float(np.sum(b * b2 * Vcore * Vc))
    dAb = 2 * sb * b * Vcore * Vc + 2 * s * b2 * Vcore * Vc + 2 * Vc * b * Ab2 + 2 * Vc * b2 * Aw
    dAb2 = 2 * sa * b2 * Vcore * Vc + 2 * s * b * Vcore * Vc + 2 * Vc * b2 * Ab1 + 2 * Vc * b * Aw
    dDb = 2 * sb * Vc * b + 2 * s * Vc * b2
    dDb2 = 2 * sa * Vc * b2 + 2 * s * Vc * b
    gb = (dNb + dAb - F * dDb) / Dn
    gb2 = (dNb2 + dAb2 - F * dDb2) / Dn
    Gb = gb + gb2[mir]                       # b2 = mirror(b)

    # ---- core block, cA and cB held independent then folded ----
    qb = Np / Dn
    dPqb = dP_adj(qb)
    dPAA = dP_adj(cA * cA)
    #   The energy holds 4 J_AB, so each of its two derivatives carries the 4 as well:
    #     d(4 J_AB)/dcA = 8 cA P[cB^2] Vc      (cA OUTSIDE the solve)
    #     d(4 J_AB)/dcB = 8 cB dP_adj(cA^2)    (cB INSIDE it)
    #   Writing 4 for either of these failed G4 at 1.1e-03 while the bond block alone read 2.3e-07.
    GA = 4 * HA + 2 * (cA * PA * Vc + cA * dPAA) + 8 * cA * PB * Vc + 4 * cA * dPqb
    GB = 4 * HB + 2 * (cB * PB * Vc + cB * dP_adj(cB * cB)) + 8 * cB * dPAA + 4 * cB * dPqb

    # ---- chain: b = y - g c1 - u c2, with g, u orthonormal ----
    gy = Gb - Vc * gsym * float(Gb @ gsym) - Vc * uasy * float(Gb @ uasy)
    Gg = -c1 * Gb - Vc * y * float(Gb @ gsym)
    Gu = -c2 * Gb - Vc * y * float(Gb @ uasy)
    #   cA = (g+u)/sqrt2, cB = (g-u)/sqrt2
    rt = np.sqrt(2.0)
    Gg = Gg + (GA + GB[mir] + GB + GA[mir]) / (2 * rt)
    Gu = Gu + (GA + GB[mir] - GB - GA[mir]) / (2 * rt)
    #   GB is a gradient w.r.t. cB = mirror(cA); folding it back onto the (g, u) pair means symmetrising
    #   the cA branch and antisymmetrising it, which is what the two combinations above do.
    #   g = sym(p)/|sym(p)|, u = anti(q)/|anti(q)|; sym and anti are self-adjoint projectors.
    Gsg = (Gg - Vc * gsym * float(Gg @ gsym)) / ng
    Gsu = (Gu - Vc * uasy * float(Gu @ uasy)) / nu
    gp = 0.5 * (Gsg + Gsg[mir])
    gq = 0.5 * (Gsu - Gsu[mir])
    return E, np.concatenate([gp, gq, gy])


# ==========================================================================================================
# GATES
# ==========================================================================================================
def dir_check(fn, zv, gan, tag, names):
    rng = np.random.default_rng(3)
    nb = len(zv) // N
    dirs = [('steepest', gan.copy()), ('random all', rng.normal(size=len(zv)))]
    for k in range(nb):
        d = np.zeros(len(zv)); d[k * N:(k + 1) * N] = rng.normal(size=N)
        dirs.append((f'random {names[k]}', d))
    out = []
    for nm, d in dirs:
        d = d / np.linalg.norm(d); e = 1e-5
        f = lambda q: fn(zv + q * d)
        d4 = (-f(2 * e) + 8 * f(e) - 8 * f(-e) + f(-2 * e)) / (12 * e)
        out.append((nm, abs(float(gan @ d) - d4) / max(abs(d4), 1e-14)))
    print(f'G4  {tag}: ' + '   '.join(f'{nm} {v:.1e}' for nm, v in out), flush=True)
    assert out[0][1] < 1e-6, f'GRADIENT CHECK FAILED ({tag}): {out[0][1]:.2e}'


def core0(zeta, z0):
    return nrm(np.exp(-zeta * np.sqrt((g.Z - z0) ** 2 + g.R ** 2)).ravel())


def val0(zeta, z0):
    d = np.sqrt((g.Z - z0) ** 2 + g.R ** 2).ravel()
    return nrm(np.exp(-zeta * d) * (1.0 - 0.65 * d))


# --- G2 and the atom ---
# THE KERNEL MUST SIT WHERE THE MOLECULE PUTS IT.  Grid nodes are at zmin + (k+0.5)h, so z = 0 falls
# MID-CELL while z = -R/2 lands on a node for commensurate R, and a softened kernel is deeper on a node.
# Referencing the molecule to an atom at the origin is therefore not a physical binding energy: at
# h=0.2 L=10 it manufactured D_e = +1.17 Ha (+31.9 eV).  Exactly the error that made ROHF HeH come out
# bound (heh_orth.py).  So E(Li) is recomputed at EVERY R with the kernel at that R's own -R/2.
t0 = time.time()
za = np.concatenate([core0(2.69, -Rs[0] / 2), val0(0.65, -Rs[0] / 2)])
Hat0 = make_at(-Rs[0] / 2)
rc = minimize(lambda q: e_atom(q, Hat0, core_only=True), za, jac=True, method='L-BFGS-B',
              options=dict(maxiter=8000, gtol=1e-12, ftol=1e-17))
ELIP = e_atom(rc.x, Hat0, grad=False, core_only=True)[0]
print(f'G2  Li+ (2hom core): {ELIP:+.6f}   (1D radial {RADIAL_LIP:+.6f}, RHF limit {RHF_LIP:+.6f}, '
      f'{100*(ELIP-RHF_LIP)/abs(RHF_LIP):+.3f} %)   [{time.time()-t0:.0f}s]', flush=True)

E0, gan = e_atom(za, Hat0)
dir_check(lambda q: e_atom(q, Hat0, grad=False)[0], za, gan, 'atom   ', ['core', 'val'])


# THE ATOM REFERENCE GOES AT z = 0, AND THAT IS THE SAME GRID CLASS.  Pf imposes the monopole boundary
# as q/r measured from the ORIGIN, so a density centred at z0 != 0 gets the wrong far field, and the
# error grows with |z0|: measured here, E(Li) drifts -7.27320 / -7.27726 / -7.28303 / -7.30712 at
# z0 = -2.0 / -2.6 / -3.2 / -4.6 (converged, three starts each, 1000+ iterations).  That is 0.034 Ha,
# ten times D_e, and it is instrumentation, not physics -- the same fault the He2 work fixed by putting
# the Dirichlet value at the density centroid.  With R a multiple of 2h, +-R/2 are cell FACES, and
# z = 0 is a face too (zmin = -L, L a multiple of h), so one atom at the origin serves every R without
# mixing grid classes.  The molecule's own density is centred at 0, so its boundary is right as it is.
def atom_at_origin():
    Hat = make_at(0.0)
    best = None
    for zc, zv_ in ((2.69, 0.65), (2.40, 0.50), (3.00, 0.80)):
        z = np.concatenate([core0(zc, 0.0), val0(zv_, 0.0)])
        r_ = minimize(lambda q: e_atom(q, Hat), z, jac=True, method='L-BFGS-B',
                      options=dict(maxiter=60000, gtol=1e-14, ftol=1e-18))
        E, d = e_atom(r_.x, Hat, grad=False)
        if best is None or E < best[0]:
            best = (E, d)
    return best


EATOM, dA0 = atom_at_origin()
print(f'    Li atom (2hom core + orthogonal valence) at z=0: {EATOM:+.6f}   |S| {abs(dA0["S"]):.1e}   '
      f'(1D radial same construction {RADIAL_LI_2HOMCORE:+.6f})   '
      f'valence eps = {dA0["hvv"] + 2*dA0["Jcv"]:+.5f} (exact Li IE -0.19814)', flush=True)

# --- G1, G3, G4, G5 on the molecule, at the grid-commensurate R nearest experiment ---
R_GATE = round(round(R_EXP / (2 * h)) * 2 * h, 10)
Hm = make_mol(R_GATE)
_w = 1.0 / np.sqrt(Vc)
e1 = float(eigsh((sp.diags(_w) @ Hm @ sp.diags(_w)).tocsr(), k=1, which='SA', tol=1e-11,
                 maxiter=200000)[0][0])
print(f'G1  one electron, two Z={Z} kernels at R={R_GATE}: {e1:+.6f}', flush=True)

zm = np.concatenate([core0(2.69, -R_GATE / 2), core0(2.69, -R_GATE / 2), val0(0.65, -R_GATE / 2)])
Eg = e_mol(zm, Hm, R_GATE, grad=False)[0]
Eg2 = e_mol(np.concatenate([zm[:2 * N], 4.0 * zm[2 * N:]]), Hm, R_GATE, grad=False)[0]
print(f'G3  bond gauge: E {Eg:+.10f}  b->4b {Eg2:+.10f}   spread {abs(Eg2-Eg):.2e}', flush=True)
assert abs(Eg2 - Eg) < 1e-9, 'BOND GAUGE INVARIANCE BROKEN'

E0, gan = e_mol(zm, Hm, R_GATE)
dir_check(lambda q: e_mol(q, Hm, R_GATE, grad=False)[0], zm, gan, 'molecule', ['g', 'u', 'bond'])

# ==========================================================================================================
# THE CURVE
# ==========================================================================================================
print(f'\n{"R":>6} {"E":>12} {"D_e":>10} {"S_bond":>8} {"S_core":>9} {"E_core":>11} {"E_pair":>10} '
      f'{"E_cb":>10} {"K":>8}', flush=True)
x_warm = None
rows = []
for R in Rs:
    t0 = time.time()
    Hm = make_mol(R)
    z0 = (np.concatenate([core0(2.69, -R / 2), core0(2.69, -R / 2), val0(0.65, -R / 2)])
          if x_warm is None else x_warm)
    rm = minimize(lambda q: e_mol(q, Hm, R), z0, jac=True, method='L-BFGS-B',
                  options=dict(maxiter=20000, gtol=1e-12, ftol=1e-17))
    E, d = e_mol(rm.x, Hm, R, grad=False)
    x_warm = rm.x
    EAT = EATOM
    De = 2 * EAT - E
    rows.append((R, E, De, d['S'], EAT))
    print(f'{R:6.2f} {E:12.6f} {De:+10.6f} {d["S"]:8.4f} {d["Score"]:+9.1e} {d["Ecore"]:11.6f} '
          f'{d["Epair"]:10.6f} {d["Ecb"]:10.6f} {d["Kp"]:8.5f}   [{time.time()-t0:.0f}s]', flush=True)

print('', flush=True)
Rv = np.array([r_[0] for r_ in rows]); Ev = np.array([r_[1] for r_ in rows])
inner = [r_ for r_ in rows if r_[0] <= 8.0]
if inner:
    i = int(np.argmin([r_[1] for r_ in inner]))
    Rb, Eb, Db, Sb, EAb = inner[i]
    print(f'  minimum on the grid: R {Rb:.2f}  E {Eb:+.6f}  D_e {Db:+.6f} Ha  ({Db*27.2114:+.3f} eV)  '
          f'S_bond {Sb:.4f}', flush=True)
    print(f'  experiment:          R_e {R_EXP:.3f}  D_e {DE_EXP:+.6f} Ha  (+1.060 eV)', flush=True)
    print(f'  -> R_e {100*(Rb-R_EXP)/R_EXP:+.1f} %,  D_e {100*(Db-DE_EXP)/DE_EXP:+.1f} %', flush=True)
far = [r_ for r_ in rows if r_[0] >= 9.0]
for R, E, De, S, EAT in far:
    print(f'  G6 dissociation at R {R:.1f}: E - 2E(Li) = {E-2*EAT:+.6f} Ha (2E(Li) = {2*EAT:+.6f}), '
          f'S_bond {S:.4f}', flush=True)
