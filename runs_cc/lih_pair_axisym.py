"""LiH: THE FIRST MOLECULE WHERE ORTHOGONALITY IS NOT HANDED OVER BY SYMMETRY.  (2027-01-01)

WHY THIS ONE.  Every test of the modification so far -- H2, He2, Li2, linear water -- has been
MIRROR-SYMMETRIC, and in all of them the orthogonality was supplied by the parity parametrisation
a = (g + u)/sqrt(2), which makes <a, mirror(a)> = 0 identically with no multiplier and no projection.
That is a gift of the geometry, not a mechanism.  LiH has no mirror plane, so the core and the two
bond functions must be held apart by an EXPLICIT Gram-Schmidt, which is the mechanism a polyatomic
would actually have to use.  LiH is also in the FORCED class of the symmetry criterion (two centres,
a discrete orbit), and it carries a third observable -- the dipole -- that H2 and Li2 cannot provide.

THE CONSTRUCTION (4 electrons)
  core    one function c on Li, doubly used (2hom).  Li+ is 1s^2 and nothing else.
  bond    a GVB pair (b1, b2), overlap determined by the energy exactly as in H2, each
          Gram-Schmidt orthogonalised against c.  b1 and b2 are NOT orthogonal to each other --
          their overlap s is the thing the energy is allowed to choose.
  There is no mirror, so b2 is an independent function, not mirror(b1).

  E = 2 h_cc + J_cc                                           core, 1 pair
    + [h_11 s_2 + h_22 s_1 + 2 s h_12 + J + K]/(s_1 s_2 + s^2)   bond pair, H2's functional
    + INT rho_core P[rho_bond]                                 core-bond, 2 x 2 = 4 pairs
    + Z_Li Z_H / R = 3/R
  rho_core = 2 c^2,  rho_bond = (b1^2 s_2 + b2^2 s_1 + 2 s b1 b2)/(s_1 s_2 + s^2).

THE BOUNDARY IS MONOPOLE + DIPOLE, NOT MONOPOLE.  LiH's density is not centred on the box, and the
house Pf imposes q/r from the ORIGIN: li2_pair_axisym.py measured that fault at 0.034 Ha for a
density displaced by 4.6 a0 -- ten times Li2's D_e.  A centroid-based boundary is not a LINEAR
functional of rho and so has no exact adjoint; monopole + dipole is linear and does.

REFERENCES, same grid, same construction.  E(Li) = 2 h_cc + J_cc + h_vv + 2 J_cv with <c,v> = 0,
kernel at the origin; E(H) = the one-electron ground state of a Z=1 kernel at the origin.
D_e = E(Li) + E(H) - E(LiH).

DECLARED BEFORE THE RUN -- PySCF marks computed first (cc-pVQZ):
      HF        R_e 3.0436   D_e 1.484 eV   mu 5.982 D
      CCSD(T)   R_e 3.0058   D_e 2.528 eV   mu 5.831 D (CCSD relaxed density)
  (cc-pVTZ: 3.0478/1.474/5.989 and 3.0265/2.471/5.835, so R_e and mu are basis-converged to
   ~0.04 a0 and ~0.01 D; D_e is not, and moves +0.057 eV TZ->QZ.)

THE PREDICTION, written before the first number.  The basic model already has this molecule, with a
pseudo-core: R_e 2.85 (-5 %), D_e 0.0947 Ha (+3 %), mu +11 % (project_lih_pair_pseudocore).  The
modification under-binds where basic over-binds (Li2: D_e -53 %), so the expectation is R_e somewhat
LONG and D_e LOW, with the dipole the open question -- it is the observable that says whether the
bond pair sits where it should, and no previous test of the modification has measured one.

GATES
  G1  one electron, Z=3 at -R/2 and Z=1 at +R/2: finite and smooth.
  G2  E(Li+) = 2 h_cc + J_cc against the 1D radial -7.235962 and the RHF limit -7.236415;
      E(H) on this grid against the exact -0.5.
  G3  Poisson adjoint identity for the monopole+dipole boundary.
  G4  gauge invariance of the bond block under b1 -> 4 b1 and b2 -> 0.3 b2 separately.
  G5  orthogonality residuals <c,b1>, <c,b2> after the Gram-Schmidt.
  G6  analytic gradient vs 4th-order directional finite difference, every block.
  G7  dissociation: E(LiH, R large) -> E(Li) + E(H) on the identical grid, S_bond -> 0.

usage: python3 lih_pair_axisym.py [h=0.1] [L=12] [Rs=2.6,...]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 12)); ZLI = float(o.get('Zli', 3.0))
ZH = float(o.get('Zh', 1.0))
SOFT = 0.285 * h
_Rreq = [float(v) for v in o.get('Rs', '2.6,2.8,3.0,3.2,3.4,3.8,4.6,8.0').split(',')]
# COMMENSURATE R ONLY: nodes sit at zmin+(k+0.5)h, so R a multiple of 2h puts every kernel on a cell
# FACE and keeps one grid class across the curve (li2_pair_axisym.py: 0.58 Ha per kernel otherwise).
Rs = sorted({round(round(v / (2 * h)) * 2 * h, 10) for v in _Rreq})
HA_EV = 27.211386; AU_D = 2.541746
R_QZ = 3.0058; DE_QZ = 0.092904; MU_QZ = 5.8306          # CCSD(T)/CCSD, cc-pVQZ, computed first
R_HF = 3.0436; DE_HF = 0.054545; MU_HF = 5.9817
RADIAL_LIP = -7.235962; RHF_LIP = -7.236415

print(f'LiH, axisym.  h={h} L={L} Z={ZLI}/{ZH} soft={SOFT:.4f}  R = {Rs}', flush=True)
g = Grid(L, L, h, zmin=-L); Sst = stiffness(g); Vc = g.V
N = g.N
zz = g.Z.ravel(); rr = np.sqrt(g.Z ** 2 + g.R ** 2).ravel()

Lap = laplacian(g).tolil()
bnd = np.zeros(N, bool)
bnd[g.idx(0, np.arange(g.nr))] = True
bnd[g.idx(g.nz - 1, np.arange(g.nr))] = True
bnd[g.idx(np.arange(g.nz), g.nr - 1)] = True
for k in np.where(bnd)[0]:
    Lap.rows[k] = [k]; Lap.data[k] = [1.0]
LU = splu(Lap.tocsc())
C_MONO = 1.0 / rr
C_DIP = zz / rr ** 3


def Pf(dens):
    """Coulomb potential of dens, outer boundary set to the MONOPOLE + DIPOLE field.  Linear in dens,
    so dP_adj below is exact; a centroid-based boundary would not be."""
    q = float(np.sum(dens * Vc)); p = float(np.sum(dens * zz * Vc))
    bb = 4 * np.pi * dens * Vc
    bb[bnd] = q * C_MONO[bnd] + p * C_DIP[bnd]
    return LU.solve(bb)


def dP_adj(w):
    """EXACT derivative of sum(w * Pf(d) * Vc) w.r.t. d.  The boundary override makes the discrete
    operator non-symmetric, so this is NOT Pf(w)*Vc."""
    m = LU.solve(w * Vc, trans='T')
    out = np.where(bnd, 0.0, 4 * np.pi * m * Vc)
    out = out + Vc * float(np.sum(m[bnd] * C_MONO[bnd])) + Vc * zz * float(np.sum(m[bnd] * C_DIP[bnd]))
    return out


def ip(f, ge):
    return float(np.sum(f * ge * Vc))


def nrm(v):
    return v / np.sqrt(ip(v, v))


def make_H(kernels):
    return (Sst + sp.diags(-kernel_potential(g, kernels, SOFT) * Vc)).tocsr()


# ==========================================================================================================
# THE ATOM REFERENCES, kernel at the origin (a cell face, the same grid class as +-R/2)
# ==========================================================================================================
def e_atom(zv, Hat, grad=True, core_only=False):
    """E = 2 h_cc + J_cc (+ h_vv + 2 J_cv), v Gram-Schmidt orthogonal to c."""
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
    Gc = 4 * Hc + 2 * (c * Pcc * Vc + c * dP_adj(c * c))
    Gv = np.zeros(N)
    if not core_only:
        Gc = Gc + 4 * c * Pvv * Vc
        Gv = 2 * Hv + 4 * v * dP_adj(c * c)
    gp = (Gv - Vc * v * float(Gv @ v)) / np_
    gy = gp - Vc * c * float(gp @ c)
    Gc = Gc - t * gp - Vc * y * float(gp @ c)
    gx = (Gc - Vc * c * float(Gc @ c)) / nx
    return E, np.concatenate([gx, gy])


# ==========================================================================================================
# THE MOLECULE
# ==========================================================================================================
def e_mol(zv, Hm, R, grad=True):
    """No mirror: c, b1, b2 are three independent functions.  b1 and b2 are each Gram-Schmidt
    orthogonalised against the normalised core c; they are NOT orthogonalised against each other,
    because their overlap s is precisely the quantity the energy is allowed to choose (H2's K term).
    The pair block is homogeneous of degree zero in b1 and in b2 separately (G4), so neither needs
    a normalisation and neither carries a multiplier."""
    x, y1, y2 = zv[:N], zv[N:2 * N], zv[2 * N:]
    nx = np.sqrt(ip(x, x))
    if not np.isfinite(nx) or nx < 1e-12:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    c = x / nx
    t1 = ip(c, y1); t2 = ip(c, y2)
    b1 = y1 - c * t1; b2 = y2 - c * t2

    sa = ip(b1, b1); sb = ip(b2, b2); s = ip(b1, b2)
    Dn = sa * sb + s * s
    if not np.isfinite(Dn) or Dn < 1e-16 or sa < 1e-14 or sb < 1e-14:
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)

    Hc = Hm @ c
    hcc = float(c @ Hc)
    Pcc = Pf(c * c)
    Jcc = ip(c * c, Pcc)
    Vcore = 2 * Pcc

    Hb1 = Hm @ b1; Hb2 = Hm @ b2
    h11 = float(b1 @ Hb1); h22 = float(b2 @ Hb2); h12 = float(b1 @ Hb2)
    Pb2 = Pf(b2 * b2); Pw = Pf(b1 * b2)
    Jp = ip(b1 * b1, Pb2); Kp = ip(b1 * b2, Pw)
    Nn = h11 * sb + h22 * sa + 2 * s * h12 + Jp + Kp
    Np = b1 * b1 * sb + b2 * b2 * sa + 2 * s * b1 * b2          # = rho_bond * Dn
    A = float(np.sum(Np * Vcore * Vc))
    F = (Nn + A) / Dn
    Ecore = 2 * hcc + Jcc
    E = Ecore + F + ZLI * ZH / R
    if not np.isfinite(E):
        return (1e6, np.zeros_like(zv)) if grad else (1e6, None)
    if not grad:
        rho = 2 * c * c + Np / Dn
        muz = (ZLI * (-R / 2) + ZH * (R / 2)) - float(np.sum(rho * zz * Vc))
        return E, dict(S=s / np.sqrt(sa * sb), Ecore=Ecore, Epair=Nn / Dn, Ecb=A / Dn,
                       o1=ip(c, b1), o2=ip(c, b2), c=c, b1=b1, b2=b2, Kp=Kp / (sa * sb),
                       mu=muz * AU_D, qb=Np / Dn,
                       qH=float(np.sum((Np / Dn) * (zz > 0) * Vc)))

    # ---- bond block (H2's functional, both functions independent) ----
    dPw = dP_adj(b1 * b2)
    dN1 = (2 * sb * Hb1 + 2 * h22 * Vc * b1 + 2 * h12 * Vc * b2 + 2 * s * Hb2
           + 2 * Pb2 * Vc * b1 + b2 * Pw * Vc + b2 * dPw)
    dN2 = (2 * sa * Hb2 + 2 * h11 * Vc * b2 + 2 * h12 * Vc * b1 + 2 * s * Hb1
           + 2 * b2 * dP_adj(b1 * b1) + b1 * Pw * Vc + b1 * dPw)
    A1 = float(np.sum(b1 * b1 * Vcore * Vc)); A2 = float(np.sum(b2 * b2 * Vcore * Vc))
    Aw = float(np.sum(b1 * b2 * Vcore * Vc))
    dA1 = 2 * sb * b1 * Vcore * Vc + 2 * s * b2 * Vcore * Vc + 2 * Vc * b1 * A2 + 2 * Vc * b2 * Aw
    dA2 = 2 * sa * b2 * Vcore * Vc + 2 * s * b1 * Vcore * Vc + 2 * Vc * b2 * A1 + 2 * Vc * b1 * Aw
    dD1 = 2 * sb * Vc * b1 + 2 * s * Vc * b2
    dD2 = 2 * sa * Vc * b2 + 2 * s * Vc * b1
    Gb1 = (dN1 + dA1 - F * dD1) / Dn
    Gb2 = (dN2 + dA2 - F * dD2) / Dn

    # ---- core block ----
    qb = Np / Dn
    Gc = (4 * Hc + 2 * (c * Pcc * Vc + c * dP_adj(c * c))     # 2 h_cc + J_cc
          + 4 * c * dP_adj(qb))                                # INT rho_core P[rho_bond], c INSIDE
    # ---- chain: b_i = y_i - c <c, y_i> ----
    for Gb, yv, tv in ((Gb1, y1, t1), (Gb2, y2, t2)):
        Gc = Gc - tv * Gb - Vc * yv * float(Gb @ c)
    gy1 = Gb1 - Vc * c * float(Gb1 @ c)
    gy2 = Gb2 - Vc * c * float(Gb2 @ c)
    gx = (Gc - Vc * c * float(Gc @ c)) / nx
    return E, np.concatenate([gx, gy1, gy2])


# ==========================================================================================================
# GATES
# ==========================================================================================================
def dir_check(fn, zv, gan, tag, names):
    rng = np.random.default_rng(5)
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
    print(f'G6  {tag}: ' + '   '.join(f'{nm} {v:.1e}' for nm, v in out), flush=True)
    assert out[0][1] < 1e-6, f'GRADIENT CHECK FAILED ({tag}): {out[0][1]:.2e}'


def core0(zeta, z0):
    return nrm(np.exp(-zeta * np.sqrt((g.Z - z0) ** 2 + g.R ** 2)).ravel())


def val0(zeta, z0, node=0.65):
    d = np.sqrt((g.Z - z0) ** 2 + g.R ** 2).ravel()
    return nrm(np.exp(-zeta * d) * (1.0 - node * d))


t_all = time.time()
R_GATE = round(round(R_QZ / (2 * h)) * 2 * h, 10)

# --- G3: the adjoint identity for the monopole+dipole boundary ---
rng = np.random.default_rng(11)
d_t = np.abs(rng.normal(size=N)) * np.exp(-rr); w_t = np.abs(rng.normal(size=N)) * np.exp(-0.7 * rr)
lhs = float(np.sum(w_t * Pf(d_t) * Vc)); rhs = float(np.sum(dP_adj(w_t) * d_t))
print(f'G3  Poisson adjoint: {lhs:.10f} vs {rhs:.10f}  rel {abs(lhs-rhs)/abs(lhs):.2e}', flush=True)
assert abs(lhs - rhs) / abs(lhs) < 1e-10, 'ADJOINT IDENTITY FAILED'

# --- G2: Li+ and H on this grid ---
Hat = make_H([(0.0, ZLI)])
za = np.concatenate([core0(2.69, 0.0), val0(0.65, 0.0)])
rc = minimize(lambda q: e_atom(q, Hat, core_only=True), za, jac=True, method='L-BFGS-B',
              options=dict(maxiter=8000, gtol=1e-12, ftol=1e-17))
ELIP = e_atom(rc.x, Hat, grad=False, core_only=True)[0]
print(f'G2  Li+ (2hom core): {ELIP:+.6f}   (1D radial {RADIAL_LIP:+.6f}, RHF limit {RHF_LIP:+.6f}, '
      f'{100*(ELIP-RHF_LIP)/abs(RHF_LIP):+.3f} %)', flush=True)

HH = make_H([(0.0, ZH)])
_w = 1.0 / np.sqrt(Vc)
EH = float(eigsh((sp.diags(_w) @ HH @ sp.diags(_w)).tocsr(), k=1, which='SA', tol=1e-12,
                 maxiter=300000)[0][0])
print(f'    H atom on this grid: {EH:+.6f}  (exact -0.5, mesh error {EH+0.5:+.2e})', flush=True)

E0, gan = e_atom(za, Hat)
dir_check(lambda q: e_atom(q, Hat, grad=False)[0], za, gan, 'atom    ', ['core', 'val'])

best = None
for zc, zv_ in ((2.69, 0.65), (2.40, 0.50), (3.00, 0.80)):
    z = np.concatenate([core0(zc, 0.0), val0(zv_, 0.0)])
    r_ = minimize(lambda q: e_atom(q, Hat), z, jac=True, method='L-BFGS-B',
                  options=dict(maxiter=60000, gtol=1e-14, ftol=1e-18))
    E_, d_ = e_atom(r_.x, Hat, grad=False)
    if best is None or E_ < best[0]:
        best = (E_, d_)
ELI, dA0 = best
print(f'    Li atom (2hom core + orthogonal valence): {ELI:+.6f}   |<c,v>| {abs(dA0["S"]):.1e}   '
      f'valence eps = {dA0["hvv"] + 2*dA0["Jcv"]:+.5f} (exact Li IE -0.19814)', flush=True)
EREF = ELI + EH
print(f'    reference E(Li) + E(H) = {EREF:+.6f}', flush=True)

# --- G1, G4, G5, G6 on the molecule ---
Hm = make_H([(-R_GATE / 2, ZLI), (R_GATE / 2, ZH)])
e1 = float(eigsh((sp.diags(_w) @ Hm @ sp.diags(_w)).tocsr(), k=1, which='SA', tol=1e-11,
                 maxiter=300000)[0][0])
print(f'G1  one electron, Z={ZLI} at {-R_GATE/2} and Z={ZH} at {R_GATE/2}: {e1:+.6f}', flush=True)

zm = np.concatenate([core0(2.69, -R_GATE / 2), core0(1.0, R_GATE / 2), val0(0.65, -R_GATE / 2)])
Eg = e_mol(zm, Hm, R_GATE, grad=False)[0]
Eg1 = e_mol(np.concatenate([zm[:N], 4.0 * zm[N:2 * N], zm[2 * N:]]), Hm, R_GATE, grad=False)[0]
Eg2 = e_mol(np.concatenate([zm[:2 * N], 0.3 * zm[2 * N:]]), Hm, R_GATE, grad=False)[0]
print(f'G4  bond gauge: E {Eg:+.10f}  b1->4b1 {Eg1:+.10f}  b2->0.3b2 {Eg2:+.10f}   '
      f'spread {max(abs(Eg1-Eg), abs(Eg2-Eg)):.2e}', flush=True)
assert max(abs(Eg1 - Eg), abs(Eg2 - Eg)) < 1e-9, 'BOND GAUGE INVARIANCE BROKEN'

_d = e_mol(zm, Hm, R_GATE, grad=False)[1]
print(f'G5  orthogonality: <c,b1> {_d["o1"]:+.1e}  <c,b2> {_d["o2"]:+.1e}', flush=True)
assert max(abs(_d['o1']), abs(_d['o2'])) < 1e-12, 'GRAM-SCHMIDT FAILED'

E0, gan = e_mol(zm, Hm, R_GATE)
dir_check(lambda q: e_mol(q, Hm, R_GATE, grad=False)[0], zm, gan, 'molecule', ['core', 'b1', 'b2'])

# ==========================================================================================================
# THE CURVE
# ==========================================================================================================
print(f'\n{"R":>6} {"E":>12} {"D_e":>10} {"eV":>8} {"S":>7} {"mu/D":>8} {"qH":>6} {"E_core":>11} '
      f'{"E_pair":>10} {"E_cb":>10} {"K":>8}', flush=True)
x_warm = None
rows = []
for R in Rs:
    t0 = time.time()
    Hm = make_H([(-R / 2, ZLI), (R / 2, ZH)])
    starts = []
    if x_warm is not None:
        starts.append(x_warm)
    starts.append(np.concatenate([core0(2.69, -R / 2), core0(1.0, R / 2), val0(0.65, -R / 2)]))
    starts.append(np.concatenate([core0(2.69, -R / 2), core0(0.8, R / 2), core0(0.9, R / 2)]))
    bestR = None
    for z0 in starts:
        rm = minimize(lambda q: e_mol(q, Hm, R), z0, jac=True, method='L-BFGS-B',
                      options=dict(maxiter=20000, gtol=1e-12, ftol=1e-17))
        E_, d_ = e_mol(rm.x, Hm, R, grad=False)
        if bestR is None or E_ < bestR[0]:
            bestR = (E_, d_, rm.x)
    E, d, x_warm = bestR
    De = EREF - E
    rows.append((R, E, De, d['S'], d['mu']))
    print(f'{R:6.2f} {E:12.6f} {De:+10.6f} {De*HA_EV:8.3f} {d["S"]:7.4f} {d["mu"]:+8.3f} '
          f'{d["qH"]:6.3f} {d["Ecore"]:11.6f} {d["Epair"]:10.6f} {d["Ecb"]:10.6f} {d["Kp"]:8.5f}   '
          f'[{time.time()-t0:.0f}s]', flush=True)

print('', flush=True)
inner = [r_ for r_ in rows if r_[0] <= 5.0]
if inner:
    i = int(np.argmin([r_[1] for r_ in inner]))
    if 0 < i < len(inner) - 1:
        xs = np.array([inner[j][0] for j in (i - 1, i, i + 1)])
        ys = np.array([inner[j][1] for j in (i - 1, i, i + 1)])
        cpar = np.polyfit(xs, ys, 2)
        Rb = -cpar[1] / (2 * cpar[0]); Eb = np.polyval(cpar, Rb)
    else:
        Rb, Eb = inner[i][0], inner[i][1]
    Db = EREF - Eb
    Sb, mub = inner[i][3], inner[i][4]
    print(f'  minimum (parabola): R_e {Rb:.4f}  E {Eb:+.6f}  D_e {Db:+.6f} Ha = {Db*HA_EV:.3f} eV   '
          f'S_bond {Sb:.4f}  mu {mub:+.3f} D  (at the grid point {inner[i][0]:.2f})', flush=True)
    print(f'  CCSD(T)/cc-pVQZ:    R_e {R_QZ:.4f}  D_e {DE_QZ*HA_EV:.3f} eV  mu {MU_QZ:.3f} D', flush=True)
    print(f'  HF/cc-pVQZ:         R_e {R_HF:.4f}  D_e {DE_HF*HA_EV:.3f} eV  mu {MU_HF:.3f} D', flush=True)
    print(f'  -> vs CCSD(T):  R_e {100*(Rb-R_QZ)/R_QZ:+.1f} %,  D_e {100*(Db-DE_QZ)/DE_QZ:+.1f} %,  '
          f'mu {100*(abs(mub)-MU_QZ)/MU_QZ:+.1f} %', flush=True)
for R, E, De, S, mu in [r_ for r_ in rows if r_[0] >= 6.0]:
    print(f'  G7 dissociation at R {R:.1f}: E - [E(Li)+E(H)] = {E-EREF:+.6f} Ha, S_bond {S:.4f}, '
          f'mu {mu:+.3f} D', flush=True)
print(f'\ntotal {time.time()-t_all:.0f}s', flush=True)
