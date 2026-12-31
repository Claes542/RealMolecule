"""
IS H2 SETTLED?  THE GVB/OVERLAP CURVE AGAINST MEASURED LINE POSITIONS.  (2026-12-31, Claes asked
"so H2 is settled fully with overlap on energy min?")

WHY THIS AND NOT D_e.  The standing house rule (project_partial_mixing_phasefield, 2026-12-28): score any
mixing rule on the MEASURED rovibrational fundamental via runs_cc/h2_levels.py, NEVER on D_e or on EXACT[]
(Kolos-Wolniewicz is a Born-Oppenheimer CALCULATION; R_e, w_e, k are extrapolations to v = -1/2, a point no
state occupies).  Tonight's overlap-by-energy-minimisation curve has been scored on R_e, D_e and dissociation
only.  It has never been put through the nuclear Schroedinger equation.  Until it has, "settled" is not
established -- and the previous best H2 result got its spectroscopy right only with a FITTED width l = 0.5820.
This curve has nothing fitted at all, so the comparison is the honest one.

WHAT IS BEING SCORED.  E(R) from the GVB pair energy with the overlap determined at each R by free energy
minimisation (no switch, no width, no beta):
    E = [h_aa s_b + h_bb s_a + 2 s h_ab + J + K] / (s_a s_b + s^2) + 1/R,   b = mirror(a),
K = INT (ab) P[ab] dV the electrostatic self-energy of the overlap density.  Marks, solver and references are
h2_levels.py's, unchanged and set in advance on 2026-12-27:
    M1 fundamental within 5 %, M2 overtone within 5 %, M3 anharmonicity within 25 %, M4 B_0 within 5 %,
    M5 the solver returns the measured fundamental from the RKR curve to 1 % (if M5 fails the rest mean nothing).

GATE.  At h = 0.1 the curve must reproduce the recorded GVB table (project_gvb_exchange_bridge):
    R=1.2 -> -1.140879, R=1.4 -> -1.152187, R=3.0 -> -1.047920, to 1e-4.

usage: python3 h2_gvb_levels.py [h=0.1] [L=12] [Rmin=0.8] [Rmax=3.4]
R runs in steps of 2h so every kernel sits on a cell face, as h2_levels.py's own scan does.
"""
import sys, os, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh
from scipy.optimize import minimize

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
sys.path.insert(0, '/Users/cgjoh/Development/H2O/runs_cc')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian
import h2_levels as HL

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 12)); SOFT = 0.285 * h
Rmin = float(o.get('Rmin', 0.8)); Rmax = float(o.get('Rmax', 3.4))
GATE = {1.2: -1.140879, 1.4: -1.152187, 3.0: -1.047920}

print(f'H2 GVB curve -> nuclear levels.  h={h} L={L} soft={SOFT:.4f}', flush=True)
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
def Pf(dens, q):
    b = 4 * np.pi * dens * Vc; b[bnd] = q / rr[bnd]; return LU.solve(b)

_Kh = kernel_potential(g, [(0.0, 1.0)], SOFT)
_w = 1.0 / np.sqrt(Vc); _W = sp.diags(_w)
_A = (_W @ (Sst + sp.diags(-_Kh * Vc)).tocsr() @ _W).tocsr()
_v, _ = eigsh(_A, k=1, which='SA', tol=1e-11, maxiter=200000)
EH = float(_v[0])
print(f'E(H) control: {EH:+.6f} (exact -0.5, {100*(EH+0.5)/0.5:+.3f} %)  -> 2E(H) = {2*EH:+.6f}', flush=True)

Rs = np.arange(round(Rmin / (2 * h)), round(Rmax / (2 * h)) + 1) * 2 * h
Es = []; Ss = []
x = None
for R in Rs:
    t0 = time.time()
    Knuc = kernel_potential(g, [(-R / 2, 1.0), (R / 2, 1.0)], SOFT)
    Hone = (Sst + sp.diags(-Knuc * Vc)).tocsr()

    def energy(y, grad=True):
        a = y; b = y[mir]
        sa = float(np.sum(a * a * Vc)); sb = float(np.sum(b * b * Vc)); s = float(np.sum(a * b * Vc))
        Ha = Hone @ a; Hb = Hone @ b
        haa = float(a @ Ha); hbb = float(b @ Hb); hab = float(a @ Hb)
        Paa = Pf(a * a, sa); Pbb = Pf(b * b, sb); Pab = Pf(a * b, s)
        J = float(np.sum(a * a * Pbb * Vc)); K = float(np.sum(a * b * Pab * Vc))
        Nn = haa * sb + hbb * sa + 2 * s * hab + J + K
        Dn = sa * sb + s * s
        E = Nn / Dn
        if not np.isfinite(E) or Dn <= 1e-12:
            return (1e6, np.zeros_like(y)) if grad else (1e6, None)
        if not grad:
            return E, dict(s=s, sa=sa, sb=sb)
        ga = 2 * (sb * Ha + hbb * Vc * a + hab * Vc * b + s * Hb + Pbb * Vc * a + Pab * Vc * b) \
             - E * 2 * (sb * Vc * a + s * Vc * b)
        gb = 2 * (sa * Hb + haa * Vc * b + hab * Vc * a + s * Ha + Paa * Vc * b + Pab * Vc * a) \
             - E * 2 * (sa * Vc * b + s * Vc * a)
        return E, (ga + gb[mir]) / Dn

    x0 = np.exp(-np.sqrt((g.Z + R / 2) ** 2 + g.R ** 2)).ravel() if x is None else x
    x0 = x0 / np.sqrt(np.sum(x0 * x0 * Vc))
    r = minimize(lambda y: energy(y), x0, jac=True, method='L-BFGS-B',
                 options=dict(maxiter=6000, gtol=1e-11, ftol=1e-16))
    Ep, d = energy(r.x, grad=False)
    x = r.x
    E = Ep + 1.0 / R
    Sn = d['s'] / np.sqrt(d['sa'] * d['sb'])
    Es.append(E); Ss.append(Sn)
    gate = ''
    if round(R, 6) in GATE:
        dE = E - GATE[round(R, 6)]
        gate = f'  GATE {dE:+.2e} ' + ('OK' if abs(dE) < 1e-4 else '** MISMATCH **')
    print(f'   GVB h {h:.3f}  R {R:.3f}  E {E:+.6f}  S {Sn:.4f}  ({r.nit} it, {time.time()-t0:.0f}s){gate}',
          flush=True)

Es = np.array(Es)
iR = int(np.argmin(Es))
print(f'\nminimum on the grid at R = {Rs[iR]:.2f}, E = {Es[iR]:+.6f};  D_e vs 2E(H) = {2*EH - Es[iR]:.6f} '
      f'(exact 0.17447, {100*((2*EH - Es[iR])/0.17447 - 1):+.1f} %)', flush=True)

# ---------------- M5 and the measured references, from h2_levels.py unchanged ----------------
print('\n=== M5: does the pipeline return the MEASURED spacings? ===', flush=True)
print('   worst Morse error %.4f cm^-1 (analytic check of the Numerov solver)' % HL.morse_check(), flush=True)
fun_x, ovt_x, ah_x, b0_x = HL.we - 2*HL.wexe, 2*HL.we - 6*HL.wexe, 2*HL.wexe, HL.Be - 0.5*HL.ae
print('   MEASURED: fundamental %.2f  overtone %.2f  anharm %.2f  B_0 %.3f cm^-1'
      % (fun_x, ovt_x, ah_x, b0_x), flush=True)
Rr, Vr = HL.rkr_curve()
for a in (0.90, 1.04, 1.20):
    Rp, Vp = HL.pad_curve(Rr, Vr, a=a); gl = HL.levels(Rp, Vp, nmax=2) * HL.CM
    print('   RKR + continuation a=%.2f: fundamental %8.2f (%+.2f %%)  overtone %8.2f  anharm %7.2f  B_0 %7.3f'
          % (a, gl[1]-gl[0], 100*((gl[1]-gl[0])/fun_x - 1), gl[2]-gl[0], (gl[1]-gl[0])-(gl[2]-gl[1]),
             HL.Bv(Rp, Vp)), flush=True)

V = Es - Es.min()
gm = HL.levels(Rs, V, nmax=2) * HL.CM; b0_m = HL.Bv(Rs, V)
fun_m, ovt_m, ah_m = gm[1]-gm[0], gm[2]-gm[0], (gm[1]-gm[0]) - (gm[2]-gm[1])
print('\n=== RealQM GVB (overlap by energy minimisation), h %.3f, %d points %.2f-%.2f bohr, NOTHING FITTED ==='
      % (h, len(Rs), Rs[0], Rs[-1]), flush=True)
print('   fundamental %9.2f   overtone %9.2f   anharm %8.2f   B_0 %7.3f cm^-1'
      % (fun_m, ovt_m, ah_m, b0_m), flush=True)
print('\nMARKS SET IN ADVANCE 2026-12-27, against MEASURED values (+ = model high)', flush=True)
for nm, mod, ref, lim in (('M1 fundamental  ', fun_m, fun_x, .05), ('M2 overtone     ', ovt_m, ovt_x, .05),
                          ('M3 anharmonicity', ah_m, ah_x, .25), ('M4 B_0          ', b0_m, b0_x, .05)):
    d = mod/ref - 1
    print('   %s  model %9.2f  measured %9.2f  %+7.1f %%  limit %3.0f %%  %s'
          % (nm, mod, ref, 100*d, 100*lim, 'PASS' if abs(d) <= lim else 'FAIL'), flush=True)
print('\nFor comparison, the previous best (project_partial_mixing_phasefield), width l = 0.5820 FITTED to this', flush=True)
print('very fundamental: fundamental +0.08 %, overtone +0.7 %, anharmonicity -19.6 %, B_0 -2.5 %, R_e +1.5 %.', flush=True)
print('This curve fits nothing.  S(R) on the scan:', flush=True)
print('   ' + '  '.join(f'{r:.1f}:{s:.3f}' for r, s in zip(Rs, Ss)), flush=True)
