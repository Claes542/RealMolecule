"""EXPLICIT 1s^2 Li CORE WITH A PHASE FIELD AT THE CORE/VALENCE INTERFACE -- does the boundary find itself? (2026-12-30)

WHY. Li2's bond in runs_cc/x2_phasefield.py is controlled by r_c, not by the bond-pair mix (free core-core gap 0.537
bohr at R = 5.051, narrower than the 0.582 mixing width itself; a 13 % change in r_c swings D_e from +19 % to -20 %).
So Li2 is currently a test of r_c, not of Li.  The explicit 1s^2 core does not remove that parameter -- minimising
over the core/valence boundary runs away to a collapsed branch, and project_flexible_core's mesh ladder marks that
branch as discretisation (still -0.0046 per step at n = 3000, against -0.00004 at boundary 2.00), so the boundary has
to be IMPOSED either way.  What has never been tried: a PHASE FIELD at the core/valence interface.  Every mixing
script in the repo (h2_phasefield, h2_mix_*, x2_phasefield, axisym_linear.wmix) ramps the BOND pair only.  The
collapse mode is a JUMP at a free interface, which a partition of unity forbids outright -- so an intermediate width
is the "flexible core" the record asked for, and it would let the boundary be FOUND instead of imposed.

MODEL, and it IS a model extension, not a derivation.  Two domains on one +Z kernel, weights summing to 1 everywhere:
  w_v = smoothstep((d - a + l)/(2l)),  w_c = 1 - w_v,   d = spherical radius, a = interface radius, l = half-width.
The core is ONE 2hom pair (2 electrons sharing one domain, the house rule for a shared core pair); the valence is one
electron.  rho_c = w_c u_c^2 is ONE core electron's density (int = 1), so the total electron density is 2 rho_c + rho_v.
  E = 2(T_c - int K rho_c) + J(rho_c,rho_c) + (T_v - int K rho_v) + 2 J(rho_c,rho_v),   J(a,b) = int a P[b]
the pair's own interaction counted ONCE (he2_dir.py's convention), and the cross term twice because the core holds two
electrons.  Effective potentials: core sees its partner plus the valence, valence sees both core electrons.
l > 0 means the two densities OVERLAP in the ramp, i.e. partial core/valence sharing -- deliberate, and the thing
being tested.  l -> 0 is the masked wall that collapses; l large is full sharing, which is wrong.

NORMALISATION is int w u^2 dV = 1, carried through the generalised eigenproblem (B = w*V), as h2_phasefield does and
as tools/axisym_linear.Linear does NOT -- that class normalises int u^2 dV and so cannot take a smooth weight at all.
Faces touching a cell of ZERO weight are dropped AT ASSEMBLY; keeping them imposes Dirichlet (worth +0.93 Ha on H2 at
l = 0, measured 2026-12-30).

MESH CAVEAT, stated up front: at h = 0.1 an explicit core's kinetic energy is short by ~19 % at Z = 3
(project_sigma_z_core_resolution), with the total right only by cancellation.  So ABSOLUTE E here is not trustworthy;
the question this script asks is a SHAPE question -- where does E(a) put its minimum -- and it needs the h ladder
before any radius is quoted.

usage: python3 li_core_phasefield.py ion  <h>                  Li+ control: the 2hom core alone, exact -7.279914
       python3 li_core_phasefield.py atom <h> <l> <a1,a2,..>   E(a) at one width; does a minimum appear near 2.0?
"""
import os, sys, warnings, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, kernel_potential, poisson, laplacian
from scipy.sparse.linalg import splu

# axisym_realqm.poisson accepts a `solver` argument but NEVER USES IT: every call rebuilds laplacian(g).tolil(),
# rewrites ~600 boundary rows in a python loop and calls spsolve afresh.  Over an SCF scan that is thousands of
# factorisations (the first run of this script spent 8.5 min on three radii).  The grid is fixed here, so factorise
# once and reuse.  Verified against poisson() itself in mode `pgate`.
_LU = {}


def poisson_fast(g, dens, qtot):
    key = (g.nz, g.nr, g.h)
    if key not in _LU:
        L = laplacian(g).tolil()
        bnd = np.zeros(g.N, bool)
        bnd[g.idx(0, np.arange(g.nr))] = True
        bnd[g.idx(g.nz-1, np.arange(g.nr))] = True
        bnd[g.idx(np.arange(g.nz), g.nr-1)] = True
        for k in np.where(bnd)[0]:
            L.rows[k] = [k]; L.data[k] = [1.0]
        _LU[key] = (splu(L.tocsc()), bnd, np.sqrt(g.Z**2 + g.R**2).ravel())
    lu, bnd, rr = _LU[key]
    b = 4*np.pi*dens*g.V
    b[bnd] = qtot/rr[bnd]
    return lu.solve(b)

MODE = sys.argv[1]; h = float(sys.argv[2])
# soft-core coefficient refit 2026-12-30 to E(H) = -0.5 with the kernel ON a cell centre (0.285 was calibrated with it
# off-centre by h/2 and gives -0.501641 here).  Override with LICP_SOFT.
SOFT = float(os.environ.get('LICP_SOFT', 0.340))*h
LZ, LR, ZN = 12.0, 12.0, 3.0
EXACT_ION, EXACT_ATOM = -7.279914, -7.478060          # Li+ and Li total energies


def atom_grid():
    """symmetric grid with z = 0 on a cell centre (kernel placement, 2026-12-30: off-centre costs 10.4 kcal/mol)."""
    n = int(round(LZ/h)); L = (n + 0.5)*h
    return Grid(L, LR, h, zmin=-L)


def wstiff(g, w, ok):
    """1/2 int w |grad u|^2, face-averaged w, every face touching a ZERO-weight cell dropped at assembly.
    Transcribed from runs_cc/x2_phasefield.py (same routine; that script reads sys.argv at import, so it cannot
    be imported here)."""
    ok = ok & (w > 1e-10)
    nz, nr = g.nz, g.nr
    W2 = w.reshape(nz, nr); ok2 = ok.reshape(nz, nr); I = np.arange(g.N).reshape(nz, nr)
    cz = np.pi*g.r[None, :]*0.5*(W2[1:] + W2[:-1])*(ok2[1:] & ok2[:-1])
    cr = np.pi*(np.arange(1, nr)*g.h)[None, :]*0.5*(W2[:, 1:] + W2[:, :-1])*(ok2[:, 1:] & ok2[:, :-1])
    a = np.concatenate([I[:-1].ravel(), I[:, :-1].ravel()])
    b = np.concatenate([I[1:].ravel(), I[:, 1:].ravel()])
    c = np.concatenate([cz.ravel(), cr.ravel()]); m = c > 0; a, b, c = a[m], b[m], c[m]
    return sp.coo_matrix((np.concatenate([c, c, -c, -c]),
                          (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))), shape=(g.N, g.N)).tocsr()


def ramp(d, a, l):
    """valence weight: 0 inside the core, 1 outside, smoothstep across +-l about radius a."""
    if l <= 1e-9: return (d > a).astype(float)
    t = np.clip((d - a + l)/(2*l), 0, 1); return t*t*(3 - 2*t)


def ground(g, w, v):
    """lowest state of -1/2 div(w grad) + w*v with int w u^2 dV = 1."""
    ok = np.ones(g.N, bool)
    S = wstiff(g, w, ok)
    keep = np.where(w > 1e-10)[0]
    A = (S + sp.diags(v*w*g.V))[keep][:, keep].tocsr()
    Bd = (w*g.V)[keep]; s = 1/np.sqrt(Bd)
    val, vec = eigsh((sp.diags(s) @ A @ sp.diags(s)).tocsr(), k=1, which='SA', tol=1e-11, maxiter=200000)
    u = np.zeros(g.N); u[keep] = s*vec[:, 0]
    u /= np.sqrt(np.sum(w*u*u*g.V))
    return u, float(val[0]), S, keep


def solve(a, l, nval=1, it_max=300, tol=1e-10, damp=0.5):
    g = atom_grid()
    K = kernel_potential(g, [(0.0, ZN)], SOFT)
    d = np.hypot(g.Z, g.R).ravel()
    if nval:
        wv = ramp(d, a, l); wc = 1.0 - wv
    else:
        wc = np.ones(g.N); wv = None
    Pc = np.zeros(g.N); Pv = np.zeros(g.N); E_old = 0.0
    for it in range(it_max):
        uc, _, Sc, kc = ground(g, wc, -K + Pc + (Pv if nval else 0.0))
        rc_ = wc*uc*uc
        Pc_new = poisson_fast(g, rc_, 1.0)
        Pc = Pc_new if it == 0 else damp*Pc_new + (1 - damp)*Pc
        if nval:
            uv, _, Sv, kv = ground(g, wv, -K + 2*Pc)
            rv_ = wv*uv*uv
            Pv_new = poisson_fast(g, rv_, 1.0)
            Pv = Pv_new if it == 0 else damp*Pv_new + (1 - damp)*Pv
        Tc = float(uc[kc] @ (Sc[kc][:, kc] @ uc[kc])); VKc = -float(np.sum(K*rc_*g.V))
        E = 2*(Tc + VKc) + float(np.sum(rc_*Pc*g.V))
        if nval:
            Tv = float(uv[kv] @ (Sv[kv][:, kv] @ uv[kv])); VKv = -float(np.sum(K*rv_*g.V))
            E += (Tv + VKv) + 2*float(np.sum(rv_*Pc*g.V))
        if it and abs(E - E_old) < tol: break
        E_old = E
    out = dict(E=E, it=it, Tc=Tc, rc_mean=float(np.sum(d*rc_*g.V)))
    if nval:
        sh = np.abs(d - a) < 0.75*g.h                      # the shell of cells at the interface radius
        uc2 = float(np.mean(uc[sh]**2)); uv2 = float(np.mean(uv[sh]**2))
        out.update(Tv=Tv, rv_mean=float(np.sum(d*rv_*g.V)),
                   u_mis=(uc2 - uv2)/(uc2 + uv2 + 1e-300),        # per-electron function continuity
                   n_mis=(2*uc2 - uv2)/(2*uc2 + uv2 + 1e-300))    # total-density continuity (core holds 2)
    return out


if MODE == 'pgate':
    g = atom_grid()
    dens = np.exp(-2*np.hypot(g.Z, g.R).ravel()); dens /= np.sum(dens*g.V)
    Pa = poisson(g, dens, 1.0); Pb = poisson_fast(g, dens, 1.0)
    print('poisson_fast vs poisson: max|diff| = %.3e   (rel %.3e)'
          % (np.max(np.abs(Pa - Pb)), np.max(np.abs(Pa - Pb))/np.max(np.abs(Pa))), flush=True)
    sys.exit()

if MODE == 'ion':
    r = solve(0.0, 0.0, nval=0)
    print('Li+ : 2hom core alone on +%g, h = %.3f, soft = %.4f' % (ZN, h, SOFT))
    print('  E = %.6f   exact %.6f   %+.2f %%   <r>_core = %.4f   it %d'
          % (r['E'], EXACT_ION, 100*(r['E']/EXACT_ION - 1), r['rc_mean'], r['it']), flush=True)
    sys.exit()

l = float(sys.argv[3]); As = [float(x) for x in sys.argv[4].split(',')]
print('Li, explicit 1s^2 core + 1 valence, interface width l = %.4f, h = %.3f, soft = %.4f' % (l, h, SOFT))
print('  exact E(Li) = %.6f   (mesh caveat: explicit core T short ~19 %% at Z = 3 -- shape, not absolute)' % EXACT_ATOM)
print('%-8s %-13s %-9s %-9s %-9s %-10s %-10s %s'
      % ('a', 'E', 'vs exact', '<r>core', '<r>val', 'u_mis', 'n_mis', 'it'))
for a in As:
    r = solve(a, l)
    print('%-8.3f %-13.6f %+8.2f%% %-9.4f %-9.4f %+-10.5f %+-10.5f %d'
          % (a, r['E'], 100*(r['E']/EXACT_ATOM - 1), r['rc_mean'], r['rv_mean'],
             r['u_mis'], r['n_mis'], r['it']), flush=True)
