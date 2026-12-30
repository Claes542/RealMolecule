"""PARTIAL MIXING for a PSEUDO-KERNEL X2 -- does the width fitted on H2 transfer to Li2 and Na2? (2026-12-30)

runs_cc/h2_phasefield.py did this for H2 only. For X2 with ONE valence electron per atom (H, Li, Na) the construction
is identical in this solver -- two kernels of charge +1 at +-R/2, V_nn = 1/R, mirror-symmetric, one bond pair -- and
the ONLY difference is a frozen core of radius r_c around each kernel. Such X2 have NO non-partner valence wall, so
beta has nothing to act on and the MIX is the whole law (the valence-count ladder, 2026-12-30). The width was fitted
on H2 alone (l = 0.5820 bohr, to the MEASURED fundamental 4158.53 cm^-1); whether one width carries to another
element has never been tested. This is the mix-class analogue of today's beta transfer, which FAILED across classes.

WHY NOT axisym_linear.Linear: it normalises int u^2 dV = 1, which equals int w u^2 dV only while w is a 0/1 mask, so
a smooth ramp there gives E RISING with l (gate on 2026-12-30: -0.888 at l = 0.582 against the phase field's -1.21).
This script keeps h2_phasefield's correct normalisation (Bd = w1*V in the generalised eigenproblem).

CORE. Cells within r_c of either kernel are EXCLUDED, and every face touching one is dropped AT ASSEMBLY -- not by
taking a submatrix, which keeps the diagonal contribution of those faces and so imposes Dirichlet at the core edge
(masked_stiffness records that as worth ~36 % on a one-electron IE). r_c is fitted on the ATOM, which has no bond
pair and so is mix-independent: unlike r_c across partitions (which does not transfer, BH/water 2026-12-30), r_c
carries into the mixed molecule legitimately.

usage: python3 x2_phasefield.py gate <h>                 reproduce h2_phasefield on H2 (r_c = 0)
       python3 x2_phasefield.py atom <h> <X>             the pseudo-atom reference
       python3 x2_phasefield.py run  <h> <l> <X> <R,..>  D_e at one width, nothing refitted
"""
import os, sys, warnings, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, kernel_potential, poisson

MODE = sys.argv[1]; h = float(sys.argv[2])
# SOFT is the soft-core radius of the +1 kernel, as a multiple of h.  0.285 was calibrated with the kernel sitting
# OFF a cell centre by h/2 (it gave E(H) = -0.500277 there); with the on-centre placement above it gives -0.501641,
# exact E(H) = -0.5 (project feedback_verify_against_exact).  Override with X2PF_SOFT to recalibrate.
SOFT, MARG, LR = float(os.environ.get('X2PF_SOFT', 0.340))*h, 7.0, 7.0
# r_c fitted in axisym to each atom's IE (project_x2_axisym_series); H is a bare proton, r_c = 0
RC = {'H': 0.0, 'Li': 2.251, 'Na': 2.512}   # refit 2026-12-30 IN THIS SOLVER to the exact IEs (Li 0.198140, Na 0.188858)
# h2_phasefield's own H2 reference at h = 0.1, from its header and log
REF_H2 = {0.0: -1.27426, 30.0: -1.13417}


def ramp(z, l):
    if l <= 1e-9: return (z > 0).astype(float) + 0.5*(z == 0)
    t = np.clip((z + l)/(2*l), 0, 1); return t*t*(3 - 2*t)


def wstiff(g, w, ok):
    """1/2 int w |grad u|^2, face-averaged w, with every face touching a cell of ZERO weight dropped -- both the
    excluded core cells and the cells the ramp gives w = 0. Face-averaging alone leaves c = (w_a+w_b)/2 > 0 when
    only ONE side is zero, and the later submatrix then keeps that face's diagonal, i.e. DIRICHLET: at l = 0 that
    gave E(H2) = -0.3484 here, the very number h2_phasefield.py's header records for this bug (true value -1.2743).
    Dropping the face at assembly is the model's own no-flux condition (cf. axisym_realqm.masked_stiffness)."""
    ok = ok & (w > 1e-10)
    nz, nr = g.nz, g.nr
    W2 = w.reshape(nz, nr); ok2 = ok.reshape(nz, nr); I = np.arange(g.N).reshape(nz, nr)
    cz = np.pi*g.r[None, :]*0.5*(W2[1:] + W2[:-1])*(ok2[1:] & ok2[:-1])
    cr = np.pi*(np.arange(1, nr)*g.h)[None, :]*0.5*(W2[:, 1:] + W2[:, :-1])*(ok2[:, 1:] & ok2[:, :-1])
    a = np.concatenate([I[:-1].ravel(), I[:, :-1].ravel()]); b = np.concatenate([I[1:].ravel(), I[:, 1:].ravel()])
    c = np.concatenate([cz.ravel(), cr.ravel()]); m = c > 0; a, b, c = a[m], b[m], c[m]
    return sp.coo_matrix((np.concatenate([c, c, -c, -c]),
                          (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))), shape=(g.N, g.N)).tocsr()


# ---------------------------------------------------------------------------------------------------------------
# 2026-12-30: KERNEL PLACEMENT.  Grid is CELL-CENTRED (z = zmin + (k+0.5)h), so a kernel at z0 sits on a cell centre
# only when (z0 - zmin)/h - 0.5 is an integer.  With the old zmin = -(R/2 + MARG) that held for R = 0.05 mod 0.1 and
# failed by a full h/2 otherwise, splitting every scan into TWO FAMILIES 0.0166 Ha = 10.4 kcal/mol apart at h = 0.1
# (H2, l = 0.582) -- the artefact project_kernel_grid_snapping records as 39.5 kcal/mol in NH3.  Interpolating R_e
# across the two families is meaningless.  These builders put the kernels EXACTLY on cell centres, in the molecule
# and in the atom alike, for any R that is a multiple of h (asserted, as axisym_beta.solve_beta asserts its own
# commensurability).  PAD is in cells, so the margin is identical in both.
PAD = int(round(MARG/h))


def mol_grid(R):
    """symmetric grid with -R/2 and +R/2 both on cell centres."""
    n = R/h
    assert abs(n - round(n)) < 1e-9, 'R = %.4f is not a multiple of h = %.3f: kernels cannot sit on cell centres' % (R, h)
    L = R/2 + (PAD + 0.5)*h
    return Grid(L, LR, h, zmin=-L)


def atom_grid(L_pad_cells):
    """symmetric grid with z = 0 on a cell centre."""
    L = (L_pad_cells + 0.5)*h
    return Grid(L, LR, h, zmin=-L)


def atom(X, L=None):
    """one valence electron on one pseudo-kernel +1 with a frozen core r_c; free outer boundary, no mix."""
    rc = RC[X]
    g = atom_grid(int(round((L or (MARG + 3.0))/h)))
    K = kernel_potential(g, [(0.0, 1.0)], SOFT)
    ok = (np.hypot(g.Z, g.R).ravel() >= rc) if rc > 0 else np.ones(g.N, bool)
    one = np.where(ok, 1.0, 0.0)
    S = wstiff(g, one, ok); keep = np.where(ok)[0]
    A = (S + sp.diags((-K*g.V)))[keep][:, keep].tocsr()
    Bd = g.V[keep]; s = 1/np.sqrt(Bd)
    val, vec = eigsh((sp.diags(s) @ A @ sp.diags(s)).tocsr(), k=1, which='SA', tol=1e-11, maxiter=200000)
    u = np.zeros(g.N); u[keep] = s*vec[:, 0]; u /= np.sqrt(np.sum(u*u*g.V))
    T = float(u[keep] @ (S[keep][:, keep] @ u[keep])); VK = -float(np.sum(K*u*u*g.V))
    return T + VK


def run(X, R, l, it_max=400, tol=1e-9):
    rc = RC[X]
    g = mol_grid(R)
    K = kernel_potential(g, [(-R/2, 1.0), (R/2, 1.0)], SOFT)
    zc = g.Z.ravel()
    d1 = np.hypot(g.Z + R/2, g.R).ravel(); d2 = np.hypot(g.Z - R/2, g.R).ravel()
    ok = ((d1 >= rc) & (d2 >= rc)) if rc > 0 else np.ones(g.N, bool)
    mirror = np.arange(g.N).reshape(g.nz, g.nr)[::-1, :].ravel()
    P2 = np.zeros(g.N); E_old = 0.0; u1 = None
    for it in range(it_max):
        w1 = ramp(zc, l)*ok; w2 = w1[mirror]
        keep = np.where((w1 > 1e-10) & ok)[0]
        S = wstiff(g, w1, ok)
        A = (S + sp.diags((-K + P2)*w1*g.V))[keep][:, keep].tocsr()
        Bd = (w1*g.V)[keep]; s = 1/np.sqrt(Bd)
        val, vec = eigsh((sp.diags(s) @ A @ sp.diags(s)).tocsr(), k=1, which='SA', tol=1e-10, maxiter=200000,
                         v0=None if u1 is None else (u1[keep]/s))
        u1 = np.zeros(g.N); u1[keep] = s*vec[:, 0]; u1 /= np.sqrt(np.sum(w1*u1*u1*g.V))
        if u1[np.argmax(np.abs(u1))] < 0: u1 = -u1
        u2 = u1[mirror]
        P2n = poisson(g, w2*u2*u2, 1.0)
        P2 = P2n if it == 0 else 0.5*P2 + 0.5*P2n
        Sk = S[keep][:, keep]
        T = float(u1[keep] @ (Sk @ u1[keep])); VK = -float(np.sum(K*w1*u1*u1*g.V))
        U12 = float(np.sum(P2n*w1*u1*u1*g.V))
        E = 2*(T + VK) + U12 + 1.0/R
        if it > 5 and abs(E - E_old) < tol: break
        E_old = E
    # 2026-12-30: THE WALL SURFACE INTEGRAL int_wall u^2 dS, RealQM's own measure of how much function meets the
    # wall -- the native analogue of HL's overlap S, and exactly the factor a Robin/beta term multiplies.  The wall
    # is the midplane; with the free (Neumann) condition du/dz = 0 there, u is flat across the last half-cell, so
    # the first KEPT row estimates the face value to O(h^2).  Reported so that need/(int u^2 dS) can be tested for
    # constancy: if it is constant, beta is DETERMINED, not fitted.
    #   PARITY, and it bites: at l = 0 the midplane must sit on a cell FACE, which needs R an ODD multiple of h.
    # Otherwise z = 0 is a cell CENTRE and ramp()'s `0.5*(z == 0)` term -- a float equality test on a COMPUTED
    # coordinate -- makes that row's weight 0, 0.5 or 1 by round-off: R = 1.4 came out with no z = 0 row while
    # R = 2.0-5.0 came out with one at w = 0.5.  That shifts the wall and perturbs the energy.  Note an odd multiple
    # of 0.1 is always an EVEN multiple of 0.05, so NO R is legal at both h = 0.1 and h = 0.05: mesh-ladder x3
    # (h = 1/30), not x2.  Checked at R = 1.5: D_e 0.270343 -> 0.270321, int u^2 dS 0.702080 -> 0.701912 (0.024 %).
    W2d = (ramp(zc, l)*ok).reshape(g.nz, g.nr)
    rows = np.where(W2d.max(axis=1) > 1e-10)[0]
    k0 = rows[int(np.searchsorted(g.z[rows], 0.0))] if (g.z[rows] > 0).any() else rows[0]
    u2d = u1.reshape(g.nz, g.nr)
    wall = float(np.sum(u2d[k0]**2 * 2*np.pi*g.r*g.h))
    return dict(E=E, eps=float(val[0]), it=it, T=T, VK=VK, U12=U12, wall=wall, zwall=float(g.z[k0]))


if MODE == 'gate':
    print('GATE: this script vs runs_cc/h2_phasefield.py, H2 (r_c = 0) at R = 1.4, h = %.3f' % h)
    print('  reference: l=0 -> %.5f (2split),  l=30 -> %.5f (RHF)' % (REF_H2[0.0], REF_H2[30.0]))
    for l in (0.0, 0.5820, 4.0, 30.0):
        r = run('H', 1.4, l)
        ref = REF_H2.get(l)
        print('  l = %-7.4f  E(H2) = %-12.6f  eps = %-10.5f  it %3d%s'
              % (l, r['E'], r['eps'], r['it'], ('   ref %.5f  diff %+.5f' % (ref, r['E'] - ref)) if ref else ''),
              flush=True)
    print('  E(H) here = %.6f   (exact -0.5)' % atom('H'), flush=True)
    sys.exit()

# 2026-12-30: r_c OVERRIDE. RC above was fitted to each atom's IE in axisym_linear (soft core, masked stiffness),
# NOT in this solver: here Li at r_c = 2.00 gives E = -0.208761 against the exact IE 0.198140, 5.4 % too deep, and
# D_e = 2E_atom - E_mol carries that twice (0.0212 Ha, over half the Li2 bond). r_c must be refit IN THIS SOLVER
# before any D_e is quoted. Pass it as the last argument.
if len(sys.argv) > (4 if MODE == 'atom' else 6):
    RC[sys.argv[3] if MODE == 'atom' else sys.argv[4]] = float(sys.argv[-1])

if MODE == 'atom':
    X = sys.argv[3]
    print('pseudo-atom %s  r_c = %.2f  h = %.3f   E = %.6f' % (X, RC[X], h, atom(X)), flush=True)
    sys.exit()

l = float(sys.argv[3]); X = sys.argv[4]; Rs = [float(x) for x in sys.argv[5].split(',')]
EA = atom(X)
print('%s2, mixing width l = %.4f, r_c = %.2f, h = %.3f, E(atom) = %.6f'
      % (X, l, RC[X], h, EA))
print('%-8s %-13s %-11s %-12s %-9s %-8s' % ('R', 'E', 'D_e', 'int_wall u2', 'eps', 'kappa'))
for R in Rs:
    r = run(X, R, l)
    print('%-8.3f %-13.6f %-11.6f %-12.6f %-9.5f %-8.4f'
          % (R, r['E'], 2*EA - r['E'], r['wall'], r['eps'], (-2*r['eps'])**0.5), flush=True)
