"""
He2 as TWO NESTED 2hom PAIRS around BOTH +2 kernels (Claes' construction, 2026-12-30), the alternative to the
atom-localised pairs that every other He2 script here uses (he2_dir.py, he2_split.py, he2_cal.py).

WHY. In he2_dir/he2_split the wall is the MIDPLANE between two EQUIVALENT closed shells -- a mirror plane. There
territorial non-overlap supplies exactly nothing, because the zero-normal-derivative condition it imposes is what
the symmetry gives anyway (project_crystals_contract: masked and continuous agree to 4e-8 across a mirror, while an
ASYMMETRIC interface has stiffness 0.739). So in those runs the wall CANNOT act, whatever law it is given, and only
the attraction survives: -0.549 Ha at R = 2 against RHF +0.121. This construction removes the mirror: an INNER pair
enclosing both kernels and an OUTER pair outside it are not equivalent units, so their interface is asymmetric.
It is also the RealQM transcription of sigma_g^2 sigma_u^2, and in stdQM He2's repulsion IS the sigma_u occupation:
as R shrinks the inner domain shortens and the outer pair is squeezed, which is a mechanism for repulsion that the
midplane partition structurally lacks.

INTERFACE: the prolate spheroid r1 + r2 = 2a (r1, r2 the distances to the two kernels), one parameter a > R/2,
confocal with the kernels -- the natural one-parameter family that encloses both. a is NOT minimised over: per
project_axisym_hetero_interface the adopted rule is DENSITY CONTINUITY across the interface (min-E over the plane
position was a deviation and runs away; in he2_cal it produced a fake near-zero binding with a 1.35 au atomic dipole).
This script scans a and bisects on the continuity mismatch.

ENERGY (same convention as he2_dir.py: one electron function per pair, intra-pair repulsion counted ONCE, the four
cross pairs counted once each):
    E = 2(T_A + V_A) + 2(T_B + V_B) + J_AA + J_BB + 4 J_AB + 4/R
Atom reference: one 2hom pair on the same grid, same h and soft, kernel +2.

WALLS ARE FREE (masked_stiffness = true Neumann, the model's own rule). That is the baseline. NOTE the standing
caveat from project_flexible_core: masked NESTED shells collapsed for Li (-40.26 Ha against -7.478, inner shell
pinning at 0.128 a0) because the collapse mode is a jump at the interface, forbidden in H^1. Here the interface is
a PARAMETER that is scanned, not a free variational quantity, so that mode is not available -- but a monotone E(a)
running to the smallest a is the signature to watch for, and it would say the H^1 form is needed.

usage: python3 he2_nested.py <h> scan <R> <a1,a2,...>     E(a) at one R
       python3 he2_nested.py <h> cont <R1,R2,...>         bisect a on density continuity at each R
       python3 he2_nested.py <h> atom                     the 2hom He reference
"""
import sys, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, masked_stiffness, kernel_potential
from axisym_hom2 import _poisson_setup

h = float(sys.argv[1]); MODE = sys.argv[2]; L = 12.0; SOFT = 0.285*h; ZN = 2.0
g = Grid(L, L, h, zmin=-L)
solveP, bnd, rrf = _poisson_setup(g)
w = 1.0/np.sqrt(g.V); W = sp.diags(w)


def pot(rho):
    """Hartree potential of a density given on the grid (zero outside its own domain)."""
    b = 4*np.pi*rho*g.V
    b[bnd] = np.sum(rho*g.V)/rrf[bnd]      # monopole on the box face
    return solveP(b)


def ground(S, Veff, u0):
    A = (W @ (S + sp.diags(Veff*g.V)).tocsr() @ W).tocsr()
    val, vec = eigsh(A, k=1, which='SA', tol=1e-11, maxiter=300000, v0=None if u0 is None else u0/w)
    u = w*vec[:, 0]; u *= np.sign(u.sum())
    return u/np.sqrt(np.sum(u*u*g.V))


def solve(keep_in, K, nn, iters=300, tol=1e-9):
    """two 2hom pairs on complementary domains; keep_in None = ONE pair on the whole grid (the atom)."""
    if keep_in is None:
        S = stiffness(g); uA = None; PA = np.zeros(g.N); Eo = None
        for it in range(iters):
            uA = ground(S, -K + PA, uA); rA = uA*uA
            PA = pot(rA)
            T = float(uA@(S@uA)); VK = -float(np.sum(K*rA*g.V)); J = float(np.sum(PA*rA*g.V))
            E = 2*(T + VK) + J + nn
            if Eo is not None and abs(E - Eo) < tol: break
            Eo = E
        return E, uA, None
    keep_out = ~keep_in
    SA = masked_stiffness(g, keep_in); SB = masked_stiffness(g, keep_out)
    BIG = 1e6                                   # confine each pair to its own domain
    mA = np.where(keep_in, 0.0, BIG); mB = np.where(keep_out, 0.0, BIG)
    uA = uB = None; PA = PB = np.zeros(g.N); Eo = None
    for it in range(iters):
        uA = ground(SA, -K + PA + 2*PB + mA, uA); rA = uA*uA; rA[~keep_in] = 0.0; PA = pot(rA)
        uB = ground(SB, -K + PB + 2*PA + mB, uB); rB = uB*uB; rB[~keep_out] = 0.0; PB = pot(rB)
        TA = float(uA@(SA@uA)); TB = float(uB@(SB@uB))
        VA = -float(np.sum(K*rA*g.V)); VB = -float(np.sum(K*rB*g.V))
        JAA = float(np.sum(PA*rA*g.V)); JBB = float(np.sum(PB*rB*g.V)); JAB = float(np.sum(PA*rB*g.V))
        E = 2*(TA + VA) + 2*(TB + VB) + JAA + JBB + 4*JAB + nn
        if Eo is not None and abs(E - Eo) < tol: break
        Eo = E
    return E, uA, uB


def domain(R, a):
    r1 = np.hypot(g.Z - R/2, g.R).ravel(); r2 = np.hypot(g.Z + R/2, g.R).ravel()
    return (r1 + r2) <= 2*a


def mismatch(keep_in, uA, uB):
    """density continuity across the interface: mean rho_in - mean rho_out over the faces that join the domains,
    weighted by face area (the adopted interface rule, as he2_split.py uses on its plane)."""
    nz, nr = g.nz, g.nr
    ki = keep_in.reshape(nz, nr); rA = (uA*uA).reshape(nz, nr); rB = (uB*uB).reshape(nz, nr)
    num = den = 0.0
    for (di, dj) in ((1, 0), (0, 1)):
        A = ki[:nz-di, :nr-dj]; B = ki[di:, dj:]
        face = A != B
        if not face.any(): continue
        ar = (np.pi*g.r[None, :nr-dj]*h if di else np.pi*(np.arange(nr-1)[None, :]+1)*h)
        ar = np.broadcast_to(ar, A.shape)[face]
        inA = A[face]
        rin = np.where(inA, rA[:nz-di, :nr-dj][face], rA[di:, dj:][face])
        rout = np.where(inA, rB[di:, dj:][face], rB[:nz-di, :nr-dj][face])
        num += float(np.sum((rin - rout)*ar)); den += float(np.sum(ar))
    return num/den


if MODE == 'atom':
    K = kernel_potential(g, [(0.0, ZN)], SOFT)
    E, _, _ = solve(None, K, 0.0)
    print('He 2hom atom  h=%.3f  E=%.6f   (exact -2.903724, RHF -2.861680)' % (h, E), flush=True)
    sys.exit()

Rs = [float(x) for x in (sys.argv[3] if MODE == 'cont' else sys.argv[3]).split(',')]
for R in Rs:
    K = kernel_potential(g, [(-R/2, ZN), (R/2, ZN)], SOFT)
    nn = ZN*ZN/R
    if MODE == 'scan':
        for a in [float(x) for x in sys.argv[4].split(',')]:
            ki = domain(R, a)
            if ki.sum() == 0 or (~ki).sum() == 0: print('  a=%.2f empty domain' % a); continue
            E, uA, uB = solve(ki, K, nn)
            print('He2 nested R=%.2f a=%.3f  E=%.6f  cells in/out %d/%d  mis %+.5f'
                  % (R, a, E, ki.sum(), (~ki).sum(), mismatch(ki, uA, uB)), flush=True)
    else:
        lo, hi = R/2 + 2*h, R/2 + 3.0
        fl = fh = None
        for aa, side in ((lo, 'lo'), (hi, 'hi')):
            ki = domain(R, aa); E, uA, uB = solve(ki, K, nn); m = mismatch(ki, uA, uB)
            if side == 'lo': fl, El = m, E
            else: fh, Eh = m, E
        if fl*fh > 0:
            print('He2 nested R=%.2f no continuity root in a=[%.3f,%.3f] (mis %+.5f %+.5f, E %.6f %.6f)'
                  % (R, lo, hi, fl, fh, El, Eh), flush=True); continue
        for _ in range(18):
            am = 0.5*(lo + hi); ki = domain(R, am); E, uA, uB = solve(ki, K, nn); m = mismatch(ki, uA, uB)
            if m*fl > 0: lo, fl = am, m
            else: hi, fh = am, m
        print('He2 nested R=%.2f a=%.4f  E=%.6f  mis %+.6f' % (R, am, E, m), flush=True)
