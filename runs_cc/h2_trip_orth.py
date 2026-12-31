"""
THE H2 TRIPLET UNDER ORTHOGONALITY: IS THE EXPONENT FIXED?  (2026-12-31)

WHY THE TRIPLET, AND WHY IT IS AN EXPONENT TEST AND NOT A SIGN TEST.  project_pauli_walls_framing records that
the evanescent Pauli wall ALREADY gets the triplet nearly right at short range: +0.219/+0.094/+0.029 at
R = 1.4/2/3 against UHF +0.222/+0.107/+0.030.  Its failure is the TAIL -- 3.5x too repulsive at R=5 (+0.006 vs
+0.0017) -- because every wall effect decays as e^{-kappa R} (mesh-converged 0.742 /bohr) where exchange decays
as e^{-2 kappa R}.  That is the SHARED WRONG EXPONENT, this morning's structural defect, the one a coefficient
cannot reach (367302d: "beta is a coefficient, the defect is an exponent").

WHY ORTHOGONALITY HAS A REASON TO FIX IT.  A wall term is built from ONE function at a surface, so it inherits
that function's decay, e^{-kappa R}.  An orthogonality constraint is built from the PRODUCT of two functions,
INT a b, which decays as e^{-kappa R}, and its energy consequence is second order in that -- so e^{-2 kappa R}
by construction, the same reason K came out quadratic in tonight's GVB measurement.  This is a structural
prediction, not a fit.

MARK SET IN ADVANCE: the decay rate -d ln(dE)/dR over R = 1.4 -> 4 should come out near the reference's ~1.2
/bohr.  The wall gives 0.742.  Anything near 0.74 means orthogonality inherits the same defect and the
structural argument is wrong.

REFERENCE (project_gvb_exchange_bridge, gvb_h2.py triplet, h0.1, SAME solver family and grid convention):
|D_trip| = 0.2216 / 0.1076 / 0.0311 / 0.0094 / 0.0042 at R = 1.4 / 2 / 3 / 4 / 6, with ~0.004 of the R=6 value
being box/mesh offset -- so R=6 is NOT usable and R=4 is the last clean point.

THE MODEL.  Two electrons, SAME SPIN, NO pair -- so this is pure inter-function orthogonality with no counting
ambiguity about intra-pair repulsion:
    E = h_aa + h_bb + J_ab + 1/R,    b = mirror(a),   INT a b = 0
one Coulomb pair counted once, no exchange.  Note the RealQM expression is NOT invariant under rotations within
the occupied span (the record's "triplet S is arbitrary" applies to the DETERMINANT's energy, not to this one),
so the localised choice is physical input: a = (g+u)/sqrt2 localised on the left kernel, the same convention as
he2_orth.py.  Orthogonality is made exact by the parity parametrisation (g symmetric, u antisymmetric, each
normalised), so no multiplier is needed and the constraint holds identically.
BRACKET, provable in advance: E_orth = E_HFtriplet + K_ab with K_ab >= 0, and the HF triplet's own orbitals are
orthonormal hence feasible here.  Both bounds are computed on this grid, where the mesh error cancels.

usage: python3 h2_trip_orth.py [h=0.1] [L=12] [Rs=1.4,2.0,3.0,4.0,5.0,6.0]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 12)); SOFT = 0.285 * h
Rs = [float(v) for v in o.get('Rs', '1.4,2.0,3.0,4.0,5.0,6.0').split(',')]
DTRIP = {1.4: 0.2216, 2.0: 0.1076, 3.0: 0.0311, 4.0: 0.0094, 6.0: 0.0042}
WALL = {1.4: 0.219, 2.0: 0.094, 3.0: 0.029, 5.0: 0.006}

print(f'H2 TRIPLET under orthogonality.  h={h} L={L} soft={SOFT:.4f}', flush=True)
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
def Pf(dens):
    q = float(np.sum(dens * Vc))
    b = 4 * np.pi * dens * Vc; b[bnd] = q / rr[bnd]; return LU.solve(b)

_Kh = kernel_potential(g, [(0.0, 1.0)], SOFT)
_w = 1.0 / np.sqrt(Vc); _W = sp.diags(_w)
_v, _ = eigsh((_W @ (Sst + sp.diags(-_Kh * Vc)).tocsr() @ _W).tocsr(), k=1, which='SA',
              tol=1e-11, maxiter=200000)
EH = float(_v[0]); E2 = 2 * EH
print(f'E(H) control: {EH:+.6f} ({100*(EH+0.5)/0.5:+.3f} %)  -> 2E(H) = {E2:+.6f}\n', flush=True)

hdr = (f'{"R":>5}  {"dE orth":>10}  {"[lower":>9} {"upper]":>9}  {"ref |Dtrip|":>11}  {"err":>8}  '
       f'{"Pauli wall":>10}')
print(hdr, flush=True); print('-' * len(hdr), flush=True)
rows = []
for R in Rs:
    t0 = time.time()
    assert abs((R / 2) / h - round((R / 2) / h)) < 1e-9, f'R={R}: R/2 must be a multiple of h'
    Knuc = kernel_potential(g, [(-R / 2, 1.0), (R / 2, 1.0)], SOFT)
    H1 = (Sst + sp.diags(-Knuc * Vc)).tocsr()
    Vnn = 1.0 / R

    def unpack(x):
        s = 0.5 * (x + x[mir]); t = 0.5 * (x - x[mir])
        ns = np.sqrt(np.sum(s * s * Vc)); nt = np.sqrt(np.sum(t * t * Vc))
        gg = s / ns; uu = t / nt
        return (gg + uu) / np.sqrt(2.0), (gg - uu) / np.sqrt(2.0), gg, uu, ns, nt

    def make(with_exchange):
        def f(x, grad=True):
            a, b, gg, uu, ns, nt = unpack(x)
            Ha = H1 @ a; Hb = H1 @ b
            Pa = Pf(a * a); Pb = Pf(b * b)
            haa = float(a @ Ha); hbb = float(b @ Hb)
            Jab = float(np.sum(a * a * Pb * Vc))
            wab = a * b; Pab = Pf(wab); Kab = float(np.sum(wab * Pab * Vc))
            E = haa + hbb + Jab - (Kab if with_exchange else 0.0) + Vnn
            if not np.isfinite(E):
                return (1e6, np.zeros_like(x)) if grad else (1e6, None)
            if not grad:
                return E, dict(S=float(np.sum(a * b * Vc)), Kab=Kab, Jab=Jab)
            dEa = 2 * Ha + 2 * Pb * Vc * a
            dEb = 2 * Hb + 2 * Pa * Vc * b
            if with_exchange:
                dEa = dEa - 2 * Pab * Vc * b
                dEb = dEb - 2 * Pab * Vc * a
            dEg = (dEa + dEb) / np.sqrt(2.0); dEu = (dEa - dEb) / np.sqrt(2.0)
            ds = (dEg - Vc * gg * float(dEg @ gg)) / ns
            dt = (dEu - Vc * uu * float(dEu @ uu)) / nt
            return E, 0.5 * (ds + ds[mir]) + 0.5 * (dt - dt[mir])
        return f

    x0 = np.exp(-np.sqrt((g.Z + R / 2) ** 2 + g.R ** 2)).ravel()
    x0 /= np.sqrt(np.sum(x0 * x0 * Vc))
    out = {}
    for tag, wx in (('hf', True), ('orth', False)):
        fn = make(wx)
        res = minimize(lambda y: fn(y), x0, jac=True, method='L-BFGS-B',
                       options=dict(maxiter=6000, gtol=1e-11, ftol=1e-16))
        E, d = fn(res.x, grad=False)
        assert abs(d['S']) < 1e-8, f'orthogonality broken at R={R}: S={d["S"]:.2e}'
        out[tag] = (E, d, res.nit)
    E_hf, d_hf, _ = out['hf']
    E_or, d_or, nit = out['orth']
    E_feas = E_hf + d_hf['Kab']          # RealQM expression on the HF triplet's own orbitals
    assert E_or <= E_feas + 1e-9 and E_or + 1e-9 >= E_hf, f'bracket violated at R={R}'
    dE = E_or - E2
    ref = DTRIP.get(R, float('nan'))
    print(f'{R:5.1f}  {dE:+10.6f}  {E_hf-E2:+9.6f} {E_feas-E2:+9.6f}  {ref:+11.6f}  '
          f'{100*(dE-ref)/abs(ref) if ref==ref else float("nan"):+7.1f}%  '
          f'{WALL.get(R, float("nan")):+10.4f}    ({nit} it, {time.time()-t0:.0f}s)', flush=True)
    rows.append(dict(R=R, dE=dE, hf=E_hf - E2, ref=ref, Kab=d_or['Kab']))

print('\nDECAY RATE  -d ln(dE)/dR  /bohr   (MARK: orth should be near the reference ~1.2, NOT the wall 0.742)',
      flush=True)
print(f'{"window":>12}  {"orth":>8}  {"HF here":>8}  {"reference":>10}', flush=True)
for i in range(len(rows) - 1):
    A, B = rows[i], rows[i + 1]; dR = B['R'] - A['R']
    def sl(va, vb):
        return -np.log(abs(vb / va)) / dR if (va == va and vb == vb and va * vb > 0) else float('nan')
    print(f'{A["R"]:5.1f}-{B["R"]:<6.1f}  {sl(A["dE"], B["dE"]):8.3f}  {sl(A["hf"], B["hf"]):8.3f}  '
          f'{sl(A["ref"], B["ref"]):10.3f}', flush=True)
print('\nThe Pauli wall, mesh-converged, gives 0.742 /bohr (project_robin_beta).', flush=True)
