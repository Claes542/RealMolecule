"""BH: DOES A LONE PAIR SIT ORTHOGONAL TO A BOND PAIR?  (2027-01-01)

WHY THIS ONE.  The modification -- overlap inside a pair, orthogonality between groups -- now has two
outcomes that point opposite ways.  LiH works without any symmetry help (R_e +4.3 %, D_e -20.4 %,
mu +2.4 %; lih_pair_axisym.py), and linear water fails outright, dE/dR changing sign with no bound state
out to R = 4.4 (h2o_linear_orth.py).  Two explanations survive:

  (a) the lone pair cannot be held orthogonal to a bond pair, or
  (b) water's four domains leave the AZIMUTHAL placement of the two lone pairs free, and that is what
      breaks -- the continuous degeneracy of the symmetry criterion.

BH separates them.  It adds ONE lone pair to LiH's core-plus-bond, and the lone pair sits ON THE AXIS,
so there is no azimuthal freedom at all.  If BH works, (a) is dead and water's failure is the free
azimuth; if BH fails the way water did, (a) is the answer and the modification stops at one pair.

BH IS ALSO WHERE THE BASIC MODEL FAILS IRREPARABLY.  Every BH dipole in the record (3.935 / 1.590 /
1.324 / 1.141 D) was measuring the free ATOM, whose own dipole spans 90x across constructions while
mu(BH) - mu(atom) stays in 0.124..0.337 D.  With a boron that passes the free-atom symmetry gate the
basic model gives 0.250 D against a measured 1.27-1.385 D, too weakly polar by 4-6x, and the recorded
verdict is that no change of ATOM model can repair it, since mu(BH) comes from BH alone.  The dipole is
the declared test.

A WRONG CLAIM, CORRECTED (2027-01-01).  This docstring first said that under the modification there are
no walls, so the free-atom artefact cannot arise by construction.  THAT IS FALSE.  Measured here, free
boron comes out at +1.021 D (h = 0.1; +1.281 at h = 0.2).  The artefact did not vanish, it CHANGED CAUSE:
not a wall pooling charge, but AXISYMMETRY, which cannot place three valence electrons at 120 deg and
forces the lone pair and the single electron onto the axis.  mu(BH) - mu(atom) is therefore still the
quantity to read, exactly as in the basic model.

RESULT (h = 0.1, L = 12; this file's own output)
  R_e 2.3526 (+1.1 % vs CCSD(T)/aug-cc-pVTZ 2.3268) -- the best geometry the modification has given.
  D_e 0.171434 Ha = 4.665 eV, +25.2 % over CCSD(T) 3.725 eV.  Against the run's OWN R = 9 point (which
      sits 0.017971 Ha below E(B) + E(H), a box residual of the LiH kind) D_e = 0.1535 Ha = 4.176 eV,
      +12.1 %.  So BH OVER-binds, where LiH under-bound by 20 %: the sign does not transfer.
  mu +1.764 D at R_e, +23.8 % over CCSD(T) +1.4249 D -- but mu(BH) - mu(atom) = 1.764 - 1.021 = +0.743 D,
      which is 2.2-3.0x the basic model's 0.124-0.337 D and of the right size against measured 1.27-1.385.
  S 0.8338 at R_e, falling to 0.0406 at R = 9: the bond dissociates.
  CAVEAT, the strong core: one electron on the bare Z = 5 kernel is +0.67 % at h = 0.1 (+6.53 % at h = 0.2)
      and the B atom itself is 1.6 % above UCCSD(T) -24.606202.  Nothing below ~1 % in E is resolved.

  VERDICT ON THE QUESTION ASKED.  A lone pair DOES sit orthogonal to a bond pair -- reading (a) is dead.
  Linear water's failure is therefore the free azimuth of its two lone pairs, reading (b): the continuous
  degeneracy, not the orthogonality.

THE CONSTRUCTION (6 electrons, 4 functions)
  core c   B 1s, doubly used (2hom).
  lone p   the non-bonding pair on B, pointing away from H (2hom).  Its 2s-like node is supplied by
           orthogonality to c, not by a wall.
  bond     a GVB pair (b1, b2), overlap chosen by the energy as in H2.
  c, p, b1, b2 are mutually orthogonal EXCEPT b1 and b2, whose overlap s is the free quantity.
  Three-stage Gram-Schmidt: c normalised; p orthogonalised to c and normalised; b_i orthogonalised to
  both.  b1, b2 need no normalisation -- the pair block is homogeneous of degree zero in each (G4).

  E = 2h_cc + J_cc                                   core pair
    + 2h_pp + J_pp                                   lone pair
    + 4 INT c^2 P[p^2]                               core-lone, 2 x 2 pairs
    + [h11 s2 + h22 s1 + 2 s h12 + J + K]/(s1 s2 + s^2)   bond pair, H2's functional
    + INT (2c^2 + 2p^2) P[rho_bond]                  core-bond + lone-bond, 4 + 4 pairs
    + Z_B Z_H / R = 5/R
  Pair count: 1 + 1 + 4 + 1 + 4 + 4 = 15 = C(6,2).  Every Coulomb pair once, no self-repulsion.

REFERENCES, same grid.  E(B) = core 2hom + lone 2hom + one single valence electron, all mutually
orthogonal (the pair rule's 3 -> 2hom + 1); E(H) = the one-electron ground state of a Z=1 kernel.
CAVEAT, stated before the run: in AXISYMMETRY the boron's lone pair and single electron must both lie
on the axis, so the reference atom is POLAR -- three valence electrons at 120 degrees cannot be
represented.  Its dipole is reported as a diagnostic and D_e inherits that error.  THE DIPOLE OF BH
NEEDS NO ATOM and is the clean test.

DECLARED BEFORE THE RUN -- PySCF marks computed first:
                        R_e      D_e                     mu_z (+z = B(-)H(+))
  CCSD(T)/aug-cc-pVTZ   2.3268   0.136895 Ha = 3.725 eV  +1.4249 D (CCSD density)
  CCSD(T)/cc-pVQZ       2.3380   0.135531 Ha = 3.688 eV  +1.4086 D
  HF/aug-cc-pVTZ        2.3227   2.673 eV                +1.7482 D
  measured mu 1.27-1.385 D.  The 0.13688 Ha used for earlier BH percentages, which memory records as
  neither in the repo nor derivable from it, IS CCSD(T)/aug-cc-pVTZ to five decimals -- derived here.

THE PREDICTION, written before the first number.  LiH under the modification came out long and
under-bound with the dipole right.  So: R_e long by a few per cent, D_e low, and -- the test -- mu
nearer 1.3-1.5 D than the basic model's 0.250 D.  A mu that stays near 0.25 D, or an unbound curve,
kills explanation (b) and with it the modification beyond a single pair.

GATES
  G1  Poisson adjoint identity for the monopole+dipole boundary.
  G2  one electron on each kernel: Z=5 exact -12.5, Z=1 exact -0.5.  Z=5 is the real test of the mesh:
      the record's strong-core limit says +5 cores over-bind by hartrees at h=0.1.
  G3  bond gauge invariance under b1 -> 4 b1 and b2 -> 0.3 b2 separately.
  G4  the four orthogonality residuals.
  G5  analytic gradient vs 4th-order directional finite difference, all four blocks.
  G6  dissociation: E(BH, R large) -> E(B) + E(H) on the identical grid, S_bond -> 0.

usage: python3 bh_pair_axisym.py [h=0.1] [L=12] [Rs=...]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 12))
ZB = float(o.get('Zb', 5.0)); ZH = float(o.get('Zh', 1.0))
SOFT = 0.285 * h
_Rreq = [float(v) for v in o.get('Rs', '2.0,2.2,2.33,2.5,2.7,3.1,4.0,9.0').split(',')]
Rs = sorted({round(round(v / (2 * h)) * 2 * h, 10) for v in _Rreq})
HA_EV = 27.211386; AU_D = 2.541746
R_CC = 2.3268; DE_CC = 0.136895; MU_CC = 1.4249        # CCSD(T)/CCSD, aug-cc-pVTZ
R_HF = 2.3227; DE_HF = 0.098223; MU_HF = 1.7482
MU_MEAS = (1.27, 1.385)
MU_BASIC = 0.250                                        # basic model, boron that passes the gate

print(f'BH, axisym.  h={h} L={L} Z={ZB}/{ZH} soft={SOFT:.4f}  R = {Rs}', flush=True)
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
    q = float(np.sum(dens * Vc)); p = float(np.sum(dens * zz * Vc))
    bb = 4 * np.pi * dens * Vc
    bb[bnd] = q * C_MONO[bnd] + p * C_DIP[bnd]
    return LU.solve(bb)


def dP_adj(w):
    m = LU.solve(w * Vc, trans='T')
    out = np.where(bnd, 0.0, 4 * np.pi * m * Vc)
    return out + Vc * float(np.sum(m[bnd] * C_MONO[bnd])) \
               + Vc * zz * float(np.sum(m[bnd] * C_DIP[bnd]))


def ip(f, ge):
    return float(np.sum(f * ge * Vc))


def nrm(v):
    return v / np.sqrt(ip(v, v))


def make_H(kernels):
    return (Sst + sp.diags(-kernel_potential(g, kernels, SOFT) * Vc)).tocsr()


BAD = 1e6


# ==========================================================================================================
# THE BORON ATOM: core 2hom + lone 2hom + one single electron, all mutually orthogonal
# ==========================================================================================================
def e_atom(zv, Hat, grad=True, core_only=False):
    x, y, w = zv[:N], zv[N:2 * N], zv[2 * N:]
    nx = np.sqrt(ip(x, x))
    if not np.isfinite(nx) or nx < 1e-12:
        return (BAD, np.zeros_like(zv)) if grad else (BAD, None)
    c = x / nx
    tp = ip(c, y); pt = y - c * tp
    npp = np.sqrt(ip(pt, pt))
    if not np.isfinite(npp) or npp < 1e-12:
        return (BAD, np.zeros_like(zv)) if grad else (BAD, None)
    p = pt / npp
    tvc = ip(c, w); tvp = ip(p, w); vt = w - c * tvc - p * tvp
    nv = np.sqrt(ip(vt, vt))
    if not np.isfinite(nv) or nv < 1e-12:
        return (BAD, np.zeros_like(zv)) if grad else (BAD, None)
    v = vt / nv

    Hc = Hat @ c; Hp = Hat @ p; Hv = Hat @ v
    hcc = float(c @ Hc); hpp = float(p @ Hp); hvv = float(v @ Hv)
    Pcc = Pf(c * c); Ppp = Pf(p * p); Pvv = Pf(v * v)
    Jcc = ip(c * c, Pcc); Jpp = ip(p * p, Ppp)
    Jcp = ip(c * c, Ppp); Jcv = ip(c * c, Pvv); Jpv = ip(p * p, Pvv)
    if core_only:
        E = 2 * hcc + Jcc
    else:
        E = (2 * hcc + Jcc + 2 * hpp + Jpp + 4 * Jcp
             + hvv + 2 * Jcv + 2 * Jpv)
    if not np.isfinite(E):
        return (BAD, np.zeros_like(zv)) if grad else (BAD, None)
    if not grad:
        rho = 2 * c * c + (0 if core_only else 2 * p * p + v * v)
        muz = -float(np.sum(rho * zz * Vc))
        return E, dict(c=c, p=p, v=v, hcc=hcc, hpp=hpp, hvv=hvv, Jcc=Jcc, Jcp=Jcp,
                       Jcv=Jcv, Jpv=Jpv, mu=muz * AU_D,
                       o_cp=ip(c, p), o_cv=ip(c, v), o_pv=ip(p, v),
                       eps_v=hvv + 2 * Jcv + 2 * Jpv)

    Gc = 4 * Hc + 2 * (c * Pcc * Vc + c * dP_adj(c * c))
    Gp = np.zeros(N); Gv = np.zeros(N)
    if not core_only:
        Gc = Gc + 8 * c * Ppp * Vc + 4 * c * Pvv * Vc
        Gp = (4 * Hp + 2 * (p * Ppp * Vc + p * dP_adj(p * p))
              + 8 * p * dP_adj(c * c) + 4 * p * Pvv * Vc)
        Gv = 2 * Hv + 4 * v * dP_adj(c * c) + 4 * v * dP_adj(p * p)
    # chain v = (w - c tvc - p tvp)/nv
    Gvt = (Gv - Vc * v * float(Gv @ v)) / nv
    gw = Gvt - Vc * c * float(Gvt @ c) - Vc * p * float(Gvt @ p)
    Gc = Gc - tvc * Gvt - Vc * w * float(Gvt @ c)
    Gp = Gp - tvp * Gvt - Vc * w * float(Gvt @ p)
    # chain p = (y - c tp)/npp
    Gpt = (Gp - Vc * p * float(Gp @ p)) / npp
    gy = Gpt - Vc * c * float(Gpt @ c)
    Gc = Gc - tp * Gpt - Vc * y * float(Gpt @ c)
    gx = (Gc - Vc * c * float(Gc @ c)) / nx
    return E, np.concatenate([gx, gy, gw])


# ==========================================================================================================
# THE MOLECULE
# ==========================================================================================================
def e_mol(zv, Hm, R, grad=True):
    x, y, z1, z2 = zv[:N], zv[N:2 * N], zv[2 * N:3 * N], zv[3 * N:]
    nx = np.sqrt(ip(x, x))
    if not np.isfinite(nx) or nx < 1e-12:
        return (BAD, np.zeros_like(zv)) if grad else (BAD, None)
    c = x / nx
    tp = ip(c, y); pt = y - c * tp
    npp = np.sqrt(ip(pt, pt))
    if not np.isfinite(npp) or npp < 1e-12:
        return (BAD, np.zeros_like(zv)) if grad else (BAD, None)
    p = pt / npp
    t1c = ip(c, z1); t1p = ip(p, z1); b1 = z1 - c * t1c - p * t1p
    t2c = ip(c, z2); t2p = ip(p, z2); b2 = z2 - c * t2c - p * t2p

    sa = ip(b1, b1); sb = ip(b2, b2); s = ip(b1, b2)
    Dn = sa * sb + s * s
    if not np.isfinite(Dn) or Dn < 1e-16 or sa < 1e-14 or sb < 1e-14:
        return (BAD, np.zeros_like(zv)) if grad else (BAD, None)

    Hc = Hm @ c; Hp = Hm @ p
    hcc = float(c @ Hc); hpp = float(p @ Hp)
    Pcc = Pf(c * c); Ppp = Pf(p * p)
    Jcc = ip(c * c, Pcc); Jpp = ip(p * p, Ppp); Jcp = ip(c * c, Ppp)
    Vcore = 2 * Pcc + 2 * Ppp

    Hb1 = Hm @ b1; Hb2 = Hm @ b2
    h11 = float(b1 @ Hb1); h22 = float(b2 @ Hb2); h12 = float(b1 @ Hb2)
    Pb2 = Pf(b2 * b2); Pw = Pf(b1 * b2)
    Jp_ = ip(b1 * b1, Pb2); Kp = ip(b1 * b2, Pw)
    Nn = h11 * sb + h22 * sa + 2 * s * h12 + Jp_ + Kp
    Np = b1 * b1 * sb + b2 * b2 * sa + 2 * s * b1 * b2
    A = float(np.sum(Np * Vcore * Vc))
    F = (Nn + A) / Dn
    Estat = 2 * hcc + Jcc + 2 * hpp + Jpp + 4 * Jcp
    E = Estat + F + ZB * ZH / R
    if not np.isfinite(E):
        return (BAD, np.zeros_like(zv)) if grad else (BAD, None)
    if not grad:
        qb = Np / Dn
        rho = 2 * c * c + 2 * p * p + qb
        muz = (ZB * (-R / 2) + ZH * (R / 2)) - float(np.sum(rho * zz * Vc))
        return E, dict(S=s / np.sqrt(sa * sb), Ecore=2 * hcc + Jcc, Elone=2 * hpp + Jpp,
                       Ecl=4 * Jcp, Epair=Nn / Dn, Ecb=A / Dn, Kp=Kp / (sa * sb),
                       mu=muz * AU_D, qb=qb, c=c, p=p, b1=b1, b2=b2,
                       o_cp=ip(c, p), o_cb1=ip(c, b1), o_pb1=ip(p, b1), o_pb2=ip(p, b2),
                       qH=float(np.sum(qb * (zz > 0) * Vc)),
                       zlone=float(np.sum(2 * p * p * zz * Vc)) / 2.0)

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

    qb = Np / Dn
    dPqb = dP_adj(qb)
    Gc = (4 * Hc + 2 * (c * Pcc * Vc + c * dP_adj(c * c)) + 8 * c * Ppp * Vc + 4 * c * dPqb)
    Gp = (4 * Hp + 2 * (p * Ppp * Vc + p * dP_adj(p * p)) + 8 * p * dP_adj(c * c) + 4 * p * dPqb)

    # chain b_i = z_i - c t_ic - p t_ip
    for Gb, zv_, tc_, tp_ in ((Gb1, z1, t1c, t1p), (Gb2, z2, t2c, t2p)):
        Gc = Gc - tc_ * Gb - Vc * zv_ * float(Gb @ c)
        Gp = Gp - tp_ * Gb - Vc * zv_ * float(Gb @ p)
    gz1 = Gb1 - Vc * c * float(Gb1 @ c) - Vc * p * float(Gb1 @ p)
    gz2 = Gb2 - Vc * c * float(Gb2 @ c) - Vc * p * float(Gb2 @ p)
    # chain p = (y - c tp)/npp
    Gpt = (Gp - Vc * p * float(Gp @ p)) / npp
    gy = Gpt - Vc * c * float(Gpt @ c)
    Gc = Gc - tp * Gpt - Vc * y * float(Gpt @ c)
    gx = (Gc - Vc * c * float(Gc @ c)) / nx
    return E, np.concatenate([gx, gy, gz1, gz2])


# ==========================================================================================================
# GATES
# ==========================================================================================================
def dir_check(fn, zv, gan, tag, names):
    rng = np.random.default_rng(7)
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
    print(f'G5  {tag}: ' + '   '.join(f'{nm} {v:.1e}' for nm, v in out), flush=True)
    assert out[0][1] < 1e-6, f'GRADIENT CHECK FAILED ({tag}): {out[0][1]:.2e}'


def s0(zeta, z0):
    return nrm(np.exp(-zeta * np.sqrt((g.Z - z0) ** 2 + g.R ** 2)).ravel())


def lobe(zeta, z0, side, w=0.8):
    """a function localised on one side of z0 -- needed because a purely radial seed gives the lone
    pair no way to point, and the minimiser then cannot separate it from the bond."""
    d = np.sqrt((g.Z - z0) ** 2 + g.R ** 2).ravel()
    return nrm(np.exp(-zeta * d) * (0.5 + 0.5 * np.tanh(side * (g.Z.ravel() - z0) / w)))


t_all = time.time()
R_GATE = round(round(R_CC / (2 * h)) * 2 * h, 10)

rng = np.random.default_rng(13)
d_t = np.abs(rng.normal(size=N)) * np.exp(-rr); w_t = np.abs(rng.normal(size=N)) * np.exp(-0.7 * rr)
lhs = float(np.sum(w_t * Pf(d_t) * Vc)); rhs = float(np.sum(dP_adj(w_t) * d_t))
print(f'G1  Poisson adjoint: {lhs:.10f} vs {rhs:.10f}  rel {abs(lhs-rhs)/abs(lhs):.2e}', flush=True)
assert abs(lhs - rhs) / abs(lhs) < 1e-10, 'ADJOINT IDENTITY FAILED'

_w = 1.0 / np.sqrt(Vc)
for Zk, exact in ((ZB, -ZB ** 2 / 2), (ZH, -ZH ** 2 / 2)):
    Hk = make_H([(0.0, Zk)])
    ek = float(eigsh((sp.diags(_w) @ Hk @ sp.diags(_w)).tocsr(), k=1, which='SA', tol=1e-12,
                     maxiter=300000)[0][0])
    print(f'G2  one electron on Z={Zk}: {ek:+.6f}  (exact {exact:+.4f}, err {ek-exact:+.4f} = '
          f'{100*(ek-exact)/abs(exact):+.2f} %)', flush=True)
EH = float(eigsh((sp.diags(_w) @ make_H([(0.0, ZH)]) @ sp.diags(_w)).tocsr(), k=1, which='SA',
                 tol=1e-12, maxiter=300000)[0][0])

HatB = make_H([(0.0, ZB)])
zb = np.concatenate([s0(4.7, 0.0), lobe(1.4, 0.0, -1.0), lobe(1.4, 0.0, +1.0)])
E0, gan = e_atom(zb, HatB)
dir_check(lambda q: e_atom(q, HatB, grad=False)[0], zb, gan, 'atom    ', ['core', 'lone', 'val'])

best = None
for zc, zv_ in ((4.7, 1.4), (4.4, 1.1), (5.0, 1.8)):
    z = np.concatenate([s0(zc, 0.0), lobe(zv_, 0.0, -1.0), lobe(zv_, 0.0, +1.0)])
    r_ = minimize(lambda q: e_atom(q, HatB), z, jac=True, method='L-BFGS-B',
                  options=dict(maxiter=40000, gtol=1e-13, ftol=1e-18))
    E_, d_ = e_atom(r_.x, HatB, grad=False)
    if best is None or E_ < best[0]:
        best = (E_, d_)
EB, dB = best
print(f'    B atom (2hom core + 2hom lone + 1 single): {EB:+.6f}   |<c,p>| {abs(dB["o_cp"]):.1e} '
      f'|<c,v>| {abs(dB["o_cv"]):.1e} |<p,v>| {abs(dB["o_pv"]):.1e}', flush=True)
print(f'    B atom dipole {dB["mu"]:+.3f} D  -- DIAGNOSTIC: axisymmetry cannot place three valence '
      f'electrons at 120 deg, so a nonzero value here is the representation, not physics', flush=True)
EREF = EB + EH
print(f'    reference E(B) + E(H) = {EREF:+.6f}   (E(H) {EH:+.6f})', flush=True)

Hm = make_H([(-R_GATE / 2, ZB), (R_GATE / 2, ZH)])
zm = np.concatenate([s0(4.7, -R_GATE / 2), lobe(1.4, -R_GATE / 2, -1.0),
                     s0(1.0, R_GATE / 2), lobe(1.3, -R_GATE / 2, +1.0)])
Eg = e_mol(zm, Hm, R_GATE, grad=False)[0]
Eg1 = e_mol(np.concatenate([zm[:2 * N], 4.0 * zm[2 * N:3 * N], zm[3 * N:]]), Hm, R_GATE, grad=False)[0]
Eg2 = e_mol(np.concatenate([zm[:3 * N], 0.3 * zm[3 * N:]]), Hm, R_GATE, grad=False)[0]
print(f'G3  bond gauge: E {Eg:+.10f}  b1->4b1 {Eg1:+.10f}  b2->0.3b2 {Eg2:+.10f}   '
      f'spread {max(abs(Eg1-Eg), abs(Eg2-Eg)):.2e}', flush=True)
assert max(abs(Eg1 - Eg), abs(Eg2 - Eg)) < 1e-9, 'BOND GAUGE INVARIANCE BROKEN'

_d = e_mol(zm, Hm, R_GATE, grad=False)[1]
print(f'G4  orthogonality: <c,p> {_d["o_cp"]:+.1e}  <c,b1> {_d["o_cb1"]:+.1e}  '
      f'<p,b1> {_d["o_pb1"]:+.1e}  <p,b2> {_d["o_pb2"]:+.1e}', flush=True)
assert max(abs(_d['o_cp']), abs(_d['o_cb1']), abs(_d['o_pb1']), abs(_d['o_pb2'])) < 1e-12, \
    'GRAM-SCHMIDT FAILED'

E0, gan = e_mol(zm, Hm, R_GATE)
dir_check(lambda q: e_mol(q, Hm, R_GATE, grad=False)[0], zm, gan, 'molecule',
          ['core', 'lone', 'b1', 'b2'])

# ==========================================================================================================
# THE CURVE
# ==========================================================================================================
print(f'\n{"R":>6} {"E":>12} {"D_e":>10} {"eV":>7} {"S":>7} {"mu/D":>8} {"qH":>6} {"z_lone":>7} '
      f'{"E_core":>10} {"E_lone":>9} {"E_pair":>9} {"E_cb":>9}', flush=True)
x_warm = None
rows = []
for R in Rs:
    t0 = time.time()
    Hm = make_H([(-R / 2, ZB), (R / 2, ZH)])
    starts = []
    if x_warm is not None:
        starts.append(x_warm)
    starts.append(np.concatenate([s0(4.7, -R / 2), lobe(1.4, -R / 2, -1.0),
                                  s0(1.0, R / 2), lobe(1.3, -R / 2, +1.0)]))
    starts.append(np.concatenate([s0(4.7, -R / 2), lobe(1.2, -R / 2, -1.0),
                                  s0(0.9, R / 2), s0(1.1, R / 2)]))
    bestR = None
    for z0 in starts:
        rm = minimize(lambda q: e_mol(q, Hm, R), z0, jac=True, method='L-BFGS-B',
                      options=dict(maxiter=25000, gtol=1e-12, ftol=1e-17))
        E_, d_ = e_mol(rm.x, Hm, R, grad=False)
        if bestR is None or E_ < bestR[0]:
            bestR = (E_, d_, rm.x)
    E, d, x_warm = bestR
    De = EREF - E
    rows.append((R, E, De, d['S'], d['mu']))
    print(f'{R:6.2f} {E:12.6f} {De:+10.6f} {De*HA_EV:7.3f} {d["S"]:7.4f} {d["mu"]:+8.3f} '
          f'{d["qH"]:6.3f} {d["zlone"]:+7.3f} {d["Ecore"]:10.4f} {d["Elone"]:9.4f} '
          f'{d["Epair"]:9.4f} {d["Ecb"]:9.4f}   [{time.time()-t0:.0f}s]', flush=True)

print('', flush=True)
inner = [r_ for r_ in rows if r_[0] <= 5.0]
if inner:
    i = int(np.argmin([r_[1] for r_ in inner]))
    if 0 < i < len(inner) - 1:
        xs = np.array([inner[j][0] for j in (i - 1, i, i + 1)])
        ys = np.array([inner[j][1] for j in (i - 1, i, i + 1)])
        cp = np.polyfit(xs, ys, 2)
        Rb = -cp[1] / (2 * cp[0]); Eb = np.polyval(cp, Rb)
    else:
        Rb, Eb = inner[i][0], inner[i][1]
    Db = EREF - Eb
    mub = inner[i][4]
    print(f'  minimum (parabola): R_e {Rb:.4f}  E {Eb:+.6f}  D_e {Db:+.6f} Ha = {Db*HA_EV:.3f} eV   '
          f'S {inner[i][3]:.4f}  mu {mub:+.3f} D  (grid point {inner[i][0]:.2f})', flush=True)
    print(f'  CCSD(T)/aug-cc-pVTZ: R_e {R_CC:.4f}  D_e {DE_CC*HA_EV:.3f} eV  mu {MU_CC:+.3f} D',
          flush=True)
    print(f'  HF/aug-cc-pVTZ:      R_e {R_HF:.4f}  D_e {DE_HF*HA_EV:.3f} eV  mu {MU_HF:+.3f} D',
          flush=True)
    print(f'  -> vs CCSD(T):  R_e {100*(Rb-R_CC)/R_CC:+.1f} %,  D_e {100*(Db-DE_CC)/DE_CC:+.1f} %,  '
          f'mu {100*(mub-MU_CC)/MU_CC:+.1f} %', flush=True)
    print(f'  THE TEST: measured mu {MU_MEAS[0]}-{MU_MEAS[1]} D; the basic model with a boron that '
          f'passes the free-atom gate gives {MU_BASIC:.3f} D.  This run: {mub:+.3f} D.', flush=True)
for R, E, De, S, mu in [r_ for r_ in rows if r_[0] >= 6.0]:
    print(f'  G6 dissociation at R {R:.1f}: E - [E(B)+E(H)] = {E-EREF:+.6f} Ha, S {S:.4f}, '
          f'mu {mu:+.3f} D', flush=True)
print(f'\ntotal {time.time()-t_all:.0f}s', flush=True)
