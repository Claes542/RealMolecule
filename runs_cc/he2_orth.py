"""
ORTHOGONALITY INSTEAD OF NON-OVERLAP, on He2.  (2026-12-31, Claes: "try orth instead of non-overlap")

THE PROPOSAL.  Replace the territorial rule (domains have DISJOINT support, boundary free) by the weaker
constraint that neighbouring one-electron functions be ORTHOGONAL, INT a b dV = 0, with overlap otherwise
allowed.  Disjoint support IMPLIES orthogonality, so this RELAXES the existing postulate to its minimal form
rather than adding one.  It is a condition on two real 3D scalar fields (no 3N object), it is pairwise, and it
introduces no independent amplitude -- admissible on the premise as Claes restated it today.  Its physical
content is that it forces a NODE between the two functions, and a node costs kinetic energy: the Pauli cost is
PAID rather than asserted.  (Territorial non-overlap with a FREE boundary asserts exclusion and charges nothing
-- that is the -0.55 Ha of project_he2_free_wall_attracts.)

THE ENERGY IS UNCHANGED -- it is RealQM's own expression, he2_dir.py line 87, with no exchange between pairs:
    E = 2h_aa + 2h_bb + J_aa + J_bb + 4 J_ab + Z^2/R
one-electron energy per electron, the intra-pair repulsion counted ONCE, four cross pairs once each.  By the
identity verified in he2_K_split.py this equals E_RHF + 2 K_ab on orthonormal a, b.  NOTE the expression is NOT
invariant under rotating (a,b) -> (g,u): J_aa + J_bb + 4J_ab = Hartree + 2J_ab, and J_ab depends on which pair
is which.  That is correct and is the point -- in RealQM the partition into PAIRS is physical input.

RIGOROUS BRACKET BEFORE ANY RUN (h=0.1, R=2, from he2_K_h01.out):
  upper  +0.136745  -- RHF's own localised orbitals are orthonormal, hence FEASIBLE here
  lower  +0.122331  -- E_RQM = E_RHF + 2K_ab with K_ab >= 0, so no feasible point beats min E_RHF
against exact (CCSD(T)) +0.114881: the answer is pinned to +7 % .. +19 % with nothing fitted.  This run says
where in that window it lands, and whether the shape over R is right -- which is where the uniform evanescent
beta failed (right at R=3, 2x too weak at R=2, 3x too strong at R=4).

PARAMETRISATION (makes the constraint EXACT, no Lagrange multiplier).  With b = mirror(a), orthogonality is
    INT a*mirror(a) = ( ||g||^2 - ||u||^2 ) / 2 = 0,   g = sym part, u = antisym part of a,
so a = (g + u)/sqrt2 with g symmetric, u antisymmetric, EACH normalised, is exactly the feasible set; and then
b = (g - u)/sqrt2 = mirror(a) automatically, with a, b orthonormal.  Optimise over a free vector x, take
s = sym(x), t = anti(x), g = s/||s||, u = t/||t||.  Analytic gradient throughout.

ATOM REFERENCE IS UNAMBIGUOUS: with a single pair there is no inter-pair exchange to drop, so this model's He
atom is EXACTLY RHF's, -2.860359 at h=0.1 -- which is also he2_dir.py's recorded 2hom atom value.

usage: python3 he2_orth.py [h=0.1] [L=12] [Rs=2.0,3.0,4.0,6.0]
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
Rs = [float(v) for v in o.get('Rs', '2.0,3.0,4.0,6.0').split(',')]
ZN = 2.0
REF = {2.0: (0.120780, 0.1148812), 3.0: (0.013522, 0.0120598), 4.0: (0.001359, 0.0009627),
       6.0: (0.000011, -0.0000273)}
# same-grid territorial numbers, from runs_cc/he2_dir_h01.out and he2_local.out / he2_eps.out (h=0.1),
# each referred to its OWN R=10 asymptote
TERR = {2.0: dict(free=-0.548488, local=-0.309577, eps=+0.078744),
        3.0: dict(free=-0.179580, local=-0.037904, eps=+0.015752),
        4.0: dict(free=-0.054513, local=-0.006116, eps=+0.003903),
        6.0: dict(free=-0.004417, local=-0.000180, eps=+0.000297)}

print(f'He2: ORTHOGONALITY instead of non-overlap.  h={h} L={L} soft={SOFT:.4f} Z={ZN}', flush=True)

g_ = Grid(L, L, h, zmin=-L); Sst = stiffness(g_); Vc = g_.V
print(f'grid {g_.nz} x {g_.nr} = {g_.N} cells', flush=True)
assert g_.nz % 2 == 0
mir = (np.arange(g_.nz)[::-1][:, None] * g_.nr + np.arange(g_.nr)[None, :]).ravel()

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
    q = float(np.sum(dens * Vc))
    bb = 4 * np.pi * dens * Vc; bb[bnd] = q / rr[bnd]; return LU.solve(bb)

wv = 1.0 / np.sqrt(Vc); Wm = sp.diags(wv)

_K2 = kernel_potential(g_, [(0.0, ZN)], SOFT)
_A = (Wm @ (Sst + sp.diags(-_K2 * Vc)).tocsr() @ Wm).tocsr()
_v, _ = eigsh(_A, k=1, which='SA', tol=1e-11, maxiter=200000)
print(f'E(He+) control Z={ZN}: {float(_v[0]):+.6f}  (exact -2.0, error '
      f'{100*(float(_v[0]) + 2)/2:+.3f} %)', flush=True)


def rhf(Knuc, nocc, maxit=300, tol=1e-9):
    """Closed-shell HF on the grid, exact nonlocal exchange.  Used for the He atom reference and, at each R,
    for the FEASIBLE POINT that upper-bounds the constrained minimum."""
    H1 = (Sst + sp.diags(-Knuc * Vc)).tocsr()
    val, vec = eigsh((Wm @ H1 @ Wm).tocsr(), k=nocc, which='SA', tol=1e-10, maxiter=200000)
    psi = [wv * vec[:, i] for i in range(nocc)]
    psi = [p / np.sqrt(np.sum(p * p * Vc)) for p in psi]
    Eo = None; Pn = None; E = None
    for it in range(maxit):
        n = sum(p * p for p in psi)
        Pnew = Pf(n); Pn = Pnew if Pn is None else Pn + 0.5 * (Pnew - Pn)
        Hloc = (Sst + sp.diags((-Knuc + 2 * Pn) * Vc)).tocsr()
        occ = list(psi)
        def mv(x):
            uu = wv * x; y = Hloc @ uu
            for p in occ:
                y = y - Vc * p * Pf(p * uu)
            return wv * y
        val, vec = eigsh(LinearOperator((g_.N, g_.N), matvec=mv, dtype=float), k=nocc,
                         which='SA', tol=1e-9, maxiter=100000, v0=psi[0] / wv)
        ort = []
        for p in [wv * vec[:, i] for i in range(nocc)]:
            for q in ort:
                p = p - q * float(np.sum(p * q * Vc))
            ort.append(p / np.sqrt(np.sum(p * p * Vc)))
        psi = ort
        hii = [float(p @ (H1 @ p)) for p in psi]
        Jm = np.zeros((nocc, nocc)); Km = np.zeros((nocc, nocc))
        Pd = [Pf(p * p) for p in psi]
        for i in range(nocc):
            for j in range(nocc):
                Jm[i, j] = float(np.sum(psi[i] * psi[i] * Pd[j] * Vc))
                if j >= i:
                    wij = psi[i] * psi[j]
                    Km[i, j] = Km[j, i] = float(np.sum(wij * Pf(wij) * Vc))
        E = 2 * sum(hii) + float(np.sum(2 * Jm - Km))
        if Eo is not None and abs(E - Eo) < tol:
            break
        Eo = E
    return dict(E=E, psi=psi, it=it)


t0 = time.time()
at = rhf(kernel_potential(g_, [(0.0, ZN)], SOFT), 1)
EHe = at['E']
print(f'E(He) on this grid: {EHe:+.6f}  (= he2_dir.py 2hom atom -2.860359; basis-limit RHF -2.861680)'
      f'   [{at["it"]} it, {time.time()-t0:.0f}s]', flush=True)
print(f'  2 E(He) = {2*EHe:+.6f}\n', flush=True)

hdr = (f'{"R":>5}  {"dE orth":>10}  {"[lower":>9} {"upper]":>9}  {"exact":>10}  {"err":>7}   '
       f'{"free wall":>10}  {"local b":>9}  {"unif b":>9}')
print(hdr, flush=True); print('-' * len(hdr), flush=True)

rows = []
for R in Rs:
    t0 = time.time()
    assert abs((R / 2) / h - round((R / 2) / h)) < 1e-9, f'R={R}: R/2 must be a multiple of h'
    Knuc = kernel_potential(g_, [(-R / 2, ZN), (R / 2, ZN)], SOFT)
    H1 = (Sst + sp.diags(-Knuc * Vc)).tocsr()
    Vnn = ZN * ZN / R

    def unpack(x):
        s = 0.5 * (x + x[mir]); t = 0.5 * (x - x[mir])
        ns = np.sqrt(np.sum(s * s * Vc)); nt = np.sqrt(np.sum(t * t * Vc))
        gg = s / ns; uu = t / nt
        a = (gg + uu) / np.sqrt(2.0); b = (gg - uu) / np.sqrt(2.0)
        return a, b, gg, uu, ns, nt

    def energy(x, grad=True):
        a, b, gg, uu, ns, nt = unpack(x)
        Ha = H1 @ a; Hb = H1 @ b
        haa = float(a @ Ha); hbb = float(b @ Hb)
        Pa = Pf(a * a); Pb = Pf(b * b)
        Jaa = float(np.sum(a * a * Pa * Vc)); Jbb = float(np.sum(b * b * Pb * Vc))
        Jab = float(np.sum(a * a * Pb * Vc))
        E = 2 * haa + 2 * hbb + Jaa + Jbb + 4 * Jab + Vnn
        if not np.isfinite(E):
            return (1e6, np.zeros_like(x)) if grad else (1e6, None)
        if not grad:
            wab = a * b
            return E, dict(a=a, b=b, haa=haa, Jaa=Jaa, Jab=Jab,
                           S=float(np.sum(a * b * Vc)), Kab=float(np.sum(wab * Pf(wab) * Vc)))
        dEa = 4 * Ha + 4 * Pa * Vc * a + 8 * Pb * Vc * a
        dEb = 4 * Hb + 4 * Pb * Vc * b + 8 * Pa * Vc * b
        dEg = (dEa + dEb) / np.sqrt(2.0); dEu = (dEa - dEb) / np.sqrt(2.0)
        ds = (dEg - Vc * gg * float(dEg @ gg)) / ns
        dt = (dEu - Vc * uu * float(dEu @ uu)) / nt
        return E, 0.5 * (ds + ds[mir]) + 0.5 * (dt - dt[mir])

    # feasible point / upper bound: RHF's own localised orbitals, and a start for the minimiser
    r = rhf(Knuc, 2)
    p0, p1 = r['psi']
    sym = [float(np.sum(p * p[mir] * Vc)) for p in (p0, p1)]
    gmo, umo = (p0, p1) if sym[0] > sym[1] else (p1, p0)
    x0 = (gmo + umo) / np.sqrt(2.0)
    if float(np.sum(g_.Z.ravel() * x0 * x0 * Vc)) > 0:      # localise on the LEFT kernel, consistently
        x0 = (gmo - umo) / np.sqrt(2.0)
    E_feas, _ = energy(x0, grad=False)
    E_rhf = r['E'] + Vnn

    res = minimize(lambda y: energy(y), x0, jac=True, method='L-BFGS-B',
                   options=dict(maxiter=6000, gtol=1e-11, ftol=1e-16))
    E, d = energy(res.x, grad=False)
    assert abs(d['S']) < 1e-8, f'orthogonality constraint broken: S = {d["S"]:.2e}'
    assert E <= E_feas + 1e-9, f'minimiser came out ABOVE the feasible point at R={R}'
    assert E + 1e-9 >= E_rhf, f'came out BELOW min E_RHF at R={R}: bracket violated'

    dE = E - 2 * EHe
    lo = E_rhf - 2 * EHe; up = E_feas - 2 * EHe
    ex = REF.get(R, (float('nan'), float('nan')))[1]
    tr = TERR.get(R, dict(free=float('nan'), local=float('nan'), eps=float('nan')))
    print(f'{R:5.1f}  {dE:+10.6f}  {lo:+9.6f} {up:+9.6f}  {ex:+10.6f}  {100*(dE-ex)/abs(ex):+6.1f}%   '
          f'{tr["free"]:+10.6f}  {tr["local"]:+9.6f}  {tr["eps"]:+9.6f}'
          f'    ({res.nit} it, {time.time()-t0:.0f}s)', flush=True)
    rows.append(dict(R=R, dE=dE, lo=lo, up=up, ex=ex, Kab=d['Kab'], nit=res.nit))

print('\nBracket respected at every R (asserts above): min E_RHF <= E_orth <= E_RQM[RHF orbitals].', flush=True)
print('The orthogonality model has NOTHING fitted: no beta, no wall, no placement.  Compare the three', flush=True)
print('territorial columns, all of which DO place a boundary, and two of which have the wrong sign.', flush=True)
if len(rows) > 1:
    print('\nSHAPE OVER R  -d ln(dE)/dR  (the uniform-beta rule got the sign right and the shape wrong):', flush=True)
    print(f'{"window":>12}  {"orth":>8}  {"exact":>8}', flush=True)
    for i in range(len(rows) - 1):
        A, B = rows[i], rows[i + 1]; dR = B['R'] - A['R']
        def sl(va, vb):
            return -np.log(abs(vb / va)) / dR if va * vb > 0 else float('nan')
        print(f'{A["R"]:5.1f}-{B["R"]:<6.1f}  {sl(A["dE"], B["dE"]):8.3f}  {sl(A["ex"], B["ex"]):8.3f}',
              flush=True)
