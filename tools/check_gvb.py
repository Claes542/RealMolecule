"""Independent GVB pair energy from a molecule.js WEAK-path dump (?weak=n&pairdom=1&dump=NAME).

Reads NAME.meta (JSON), NAME.lab (u32 S^3), NAME.K (f32 S^3), NAME.uw (f32 NELEC*S^3) and NAME.w
(f32 NELEC*S^3) -- the per-electron amplitudes and weights the weak path carries. NAME.psi is only the
OWNER field and is NOT enough for a pair (it holds one member's amplitude per cell).

Forms, for the pair given by --pair=a,b, with w the shared weight (the union indicator):
    s_a = INT w a^2      s_b = INT w b^2      s = INT w a b
    h_aa = T_aa + V_aa   h_ab = T_ab + V_ab   (T face-weighted exactly as the solver's energy kernel does)
    J  = INT INT (w a^2)(1) (w b^2)(2) / r12          (Hockney FFT convolution, as check_energy.py)
    Kx = INT INT (w a b)(1) (w a b)(2) / r12          <- the GVB exchange; w_ab = ab is its own source
    E_pair = [h_aa s_b + h_bb s_a + 2 s h_ab + J + Kx] / (s_a s_b + s^2)
    E_total = E_pair + V_KK

THE GATE. At the Hartree fixed point the two members are IDENTICAL (both seeded from the same field in the
same potential), so a = b and every cross term collapses onto its diagonal: s = s_a = s_b, h_ab = h_aa = h_bb
and -- the sharp one -- **Kx must equal J**, since w_ab = a^2 when a = b. The quotient then reduces to
(4h + 2J)/2 = 2h + J, which is RHF. So on a converged Hartree pair this script must reproduce the solver's own
energy. That is what validates the integrals, the cross-density Poisson solve and the signs BEFORE any of it
is used to drive a relaxation. A GVB gain cannot appear here: a = b is a critical point of the quotient, so
breaking the symmetry needs an asymmetric seed (Heitler-London), which is a separate step.

usage: python3 tools/check_gvb.py NAME DUMPDIR --pair=a,b [--bias=l1,l2,..]

RESULT (2027-01-02, wp_pair2 = H2 R=1.4 h=0.1 box=12, ?weak=-1&pairdom=1&pairid=1,1, solver E=-1.081245):
  w_a - w_b = 0 exactly (a genuine shared weight); s_a = s_b = 1.000101, s = 0.999926, S = 0.99983
  h_aa = h_bb = -1.218098, h_ab = -1.217995;  J = 0.640430, Kx = 0.640296
  E_pair = -1.795714 + V_KK 0.714286 = -1.081429, against the solver's -1.081245: diff -0.000183 Ha
                                                                              = -0.11 kcal/mol.
  GATE PASSES. Kx = J to 1.3e-4 on the symmetric state, which is the sharp check on the cross-density
  Poisson solve, and the quotient reproduces the solver. So the overlaps, the cross one-electron terms,
  the exchange integral, the denominator and every sign are validated independently of the solver.
  (First run FAILED two gates at a 1e-5 tolerance -- that was the THRESHOLD, not the physics: a run
  stopped at conv=3e-5 leaves residuals at ~1e-4. Held to SYMTOL = 5e-4 now.)

  VARIATIONAL PROBE, a -> a*exp(-lam*x), b -> b*exp(+lam*x) along the bond (lam=0 reproduces E exactly):
      lam    0.10    0.15    0.20    0.25    0.30    0.35    0.40
      S     .9748   .9468   .9094   .8633   .8096   .7493   .6838
      gain  -1.36   -2.40   -2.93   -2.07   +1.35   +8.79  +21.95   kcal/mol
  Minimum -2.93 kcal/mol at lam = 0.20, S = 0.9094. Polarising the pair DOES lower the quotient in 3D,
  so the mechanism is there. One rigid parameter recovers about a quarter of the axisym record's 11.67
  kcal/mol at this R (different grid, so indicative only), and the optimum stops at S = 0.91 rather than
  the recorded 0.80 because exp(+-lam x) cannot polarise without also distorting the radial shape -- at
  lam >= 0.3 that distortion dominates and the energy climbs steeply. The remaining gain needs genuine
  orbital relaxation, i.e. the gradient of the quotient, NOT a better one-parameter family.
  This is a LOWER BOUND on the 3D gain, obtained with no solver change.
"""
import sys, json, numpy as np

opts = [a for a in sys.argv[1:] if a.startswith('--')]
args = [a for a in sys.argv[1:] if not a.startswith('--')]
name = args[0]; D = args[1] if len(args) > 1 else '.'
PAIR = None
for o in opts:
    if o.startswith('--pair='): PAIR = [int(v) for v in o[7:].split(',')]
if PAIR is None or len(PAIR) != 2:
    sys.exit('need --pair=a,b (the two electron indices sharing one domain)')

meta = json.load(open('%s/%s.meta' % (D, name)))
NN, h = meta['NN'], meta['h']; S = NN + 1; n = S ** 3; dV = h ** 3
atoms = meta['atoms']
lab = np.fromfile('%s/%s.lab' % (D, name), dtype='<u4')[:n].reshape(S, S, S)
Kn  = np.fromfile('%s/%s.K'   % (D, name), dtype='<f4').astype(np.float64)[:n].reshape(S, S, S)
uw  = np.fromfile('%s/%s.uw'  % (D, name), dtype='<f4').astype(np.float64)
ww  = np.fromfile('%s/%s.w'   % (D, name), dtype='<f4').astype(np.float64)
# NELEC from the FILE, not from len(meta['atoms']): the meta pads its atom list to 2048 slots (the shader's
# fixed array), while uw/w carry exactly the real electron count. check_energy.py sidesteps this by filtering
# on Z > 0; here the stride itself depends on it, so it has to be right.
if uw.size % n: sys.exit('uw holds %d floats, not a whole multiple of S^3 = %d' % (uw.size, n))
NELEC = uw.size // n
if NELEC < 1: sys.exit('uw holds no complete field -- was the dump from a WEAK run?')
uw = uw[:NELEC * n].reshape(NELEC, S, S, S)
ww = ww[:NELEC * n].reshape(NELEC, S, S, S)

ia, ib = PAIR
a, b = uw[ia], uw[ib]
wa, wb = ww[ia], ww[ib]
print('%s: NN=%d h=%.5f  solver E=%.6f T=%.5f VeK=%.5f Vee=%.5f VKK=%.5f'
      % (name, NN, h, meta['E'], meta['T'], meta['VeK'], meta['Vee'], meta['VKK']))
dw = float(np.abs(wa - wb).max())
print('pair (%d,%d): max|w_a - w_b| = %.3e  %s' % (ia, ib, dw,
      'SHARED weight, as a pair domain requires' if dw < 1e-6 else
      '*** NOT a shared weight -- these two do not share a domain ***'))
w = wa

# ---- overlaps
s_a = (w * a * a).sum() * dV
s_b = (w * b * b).sum() * dV
s   = (w * a * b).sum() * dV
S_norm = s / np.sqrt(s_a * s_b)
print('s_a=%.6f  s_b=%.6f  s=%.6f   S = s/sqrt(s_a s_b) = %.6f' % (s_a, s_b, s, S_norm))

# ---- kinetic, face-weighted EXACTLY as the solver's weakEnergy kernel:
#      T = sum_{interior cells} sum_{3 forward faces} 0.5 * 0.5*(w_c + w_nb) * (du)^2 * h
def Tw(u, v):
    """0.5 * sum_faces w_face * (du)(dv) * h -- the polarised form, so Tw(u,u) is the solver's own T."""
    t = 0.0
    sl = (slice(1, NN), slice(1, NN), slice(1, NN))          # interior cells i,j,k = 1..NN-1
    for ax in range(3):
        fwd = [slice(1, NN)] * 3
        fwd[ax] = slice(2, NN + 1)                           # the forward neighbour along this axis
        fwd = tuple(fwd)
        du = u[fwd] - u[sl]; dv = v[fwd] - v[sl]
        wf = 0.5 * (w[sl] + w[fwd])
        t += (0.5 * wf * du * dv).sum() * h
    return t

T_aa, T_bb, T_ab = Tw(a, a), Tw(b, b), Tw(a, b)
V_aa = -(w * Kn * a * a).sum() * dV
V_bb = -(w * Kn * b * b).sum() * dV
V_ab = -(w * Kn * a * b).sum() * dV
h_aa, h_bb, h_ab = T_aa + V_aa, T_bb + V_bb, T_ab + V_ab
print('T_aa=%.6f T_bb=%.6f T_ab=%.6f   V_aa=%.6f V_bb=%.6f V_ab=%.6f' % (T_aa, T_bb, T_ab, V_aa, V_bb, V_ab))
print('h_aa=%.6f h_bb=%.6f h_ab=%.6f' % (h_aa, h_bb, h_ab))

# ---- Hockney FFT convolution with 1/r on a doubled grid (identical to check_energy.py)
M = 2 * S
x = np.arange(M); x = np.where(x < S, x, x - M) * h
X, Y, Zc = np.meshgrid(x, x, x, indexing='ij'); R = np.sqrt(X ** 2 + Y ** 2 + Zc ** 2)
G = np.zeros_like(R); G[R > 0] = 1.0 / R[R > 0]; G[0, 0, 0] = 2.380077 / h
Gf = np.fft.rfftn(G); del X, Y, Zc, R, G
def pot(r):
    P = np.zeros((M, M, M)); P[:S, :S, :S] = r
    return np.fft.irfftn(np.fft.rfftn(P) * Gf, s=(M, M, M), axes=(0, 1, 2))[:S, :S, :S] * dV

rho_a = w * a * a
rho_b = w * b * b
chi   = w * a * b                      # the cross density; its OWN electrostatic self-energy is K
J  = (rho_a * pot(rho_b)).sum() * dV
Kx = (chi * pot(chi)).sum() * dV
print('J = %.6f   Kx = %.6f   (Kx - J = %+.3e)' % (J, Kx, Kx - J))

# ---- V_KK over distinct nuclear positions (as check_energy.py)
pos = {}
for at in atoms:
    key = (round(at['i'], 4), round(at['j'], 4), round(at['k'], 4)); pos[key] = pos.get(key, 0) + at['Znuc']
P = list(pos.items()); VKK = 0.0
for x1 in range(len(P)):
    for x2 in range(x1 + 1, len(P)):
        d = np.sqrt(sum((P[x1][0][c] - P[x2][0][c]) ** 2 for c in range(3))) * h
        VKK += P[x1][1] * P[x2][1] / d

den = s_a * s_b + s * s
num = h_aa * s_b + h_bb * s_a + 2.0 * s * h_ab + J + Kx
E_pair = num / den
E_tot = E_pair + VKK
print('denominator s_a s_b + s^2 = %.6f' % den)
print('E_pair = %.6f   + V_KK %.6f  =  E_total %.6f   (solver %.6f, diff %+.6f)'
      % (E_pair, VKK, E_tot, meta['E'], E_tot - meta['E']))

# ---- the gate
# TOLERANCE. A run stopped at ?conv=3e-5 leaves the two members differing at ~1e-4, so 1e-5 here would fail on
# convergence residue and say nothing about the integrals (it did, first time out). The symmetry and Kx == J
# checks are therefore held to SYMTOL, the convergence level, and the energy to 2e-3 -- the level at which
# check_energy.py already agrees with the solver on H2 (0.008 there, on the full state).
SYMTOL = 5e-4
sym = max(abs(s - s_a), abs(s - s_b), abs(h_ab - h_aa), abs(h_ab - h_bb))
print('--- GATE (symmetric state; tolerance %.0e = the run''s convergence level) ---' % SYMTOL)
print('  symmetry a=b: max|cross - diagonal| = %.3e %s' % (sym, 'OK' if sym < SYMTOL else 'BROKEN (a != b)'))
print('  Kx == J     : %+.3e %s' % (Kx - J, 'OK' if abs(Kx - J) < SYMTOL else
      'FAIL -- the cross-density solve disagrees with the Coulomb solve'))
print('  E_total vs solver: %+.6f %s' % (E_tot - meta['E'], 'OK' if abs(E_tot - meta['E']) < 2e-3 else 'FAIL'))
if sym >= SYMTOL:
    print('  (with a != b the first two are EXPECTED to differ; only the energy check applies)')

# ---- VARIATIONAL PROBE (--bias=l1,l2,..): polarise the converged pair toward the two nuclei and re-evaluate
# the quotient. a -> a*exp(-lam*x), b -> b*exp(+lam*x) with x measured from the midpoint of the two kernels, so
# a leans to one nucleus and b to the other -- the Heitler-London direction GVB must find. ANY trial (a,b) is a
# variational upper bound on the pair energy, so a lam that lowers E below the symmetric value proves the 3D
# gain is real and bounds it from below, with no solver change and no gradient. lam = 0 must reproduce the row
# above exactly, which is the probe's own control.
BIAS = None
for o in opts:
    if o.startswith('--bias='): BIAS = [float(v) for v in o[7:].split(',')]
if BIAS:
    kern = [at for at in atoms if at['Znuc'] > 0]
    if len(kern) < 2: sys.exit('--bias needs two kernels to define an axis')
    pa, pb = kern[0], kern[-1]
    ax = np.array([pb['i'] - pa['i'], pb['j'] - pa['j'], pb['k'] - pa['k']], float)
    L = np.linalg.norm(ax)
    if L == 0: sys.exit('--bias: the two kernels coincide')
    ax /= L
    mid = np.array([(pa['i'] + pb['i']) / 2.0, (pa['j'] + pb['j']) / 2.0, (pa['k'] + pb['k']) / 2.0])
    gi, gj, gk = np.meshgrid(np.arange(S), np.arange(S), np.arange(S), indexing='ij')
    xax = ((gi - mid[0]) * ax[0] + (gj - mid[1]) * ax[1] + (gk - mid[2]) * ax[2]) * h   # au along the bond
    del gi, gj, gk
    print('--- VARIATIONAL PROBE along the bond axis (%s -> %s), E_total ---' % (pa['el'], pb['el']))
    best = (None, None)
    for lam in BIAS:
        g = np.exp(-lam * xax)
        aa, bb2 = a * g, b / g
        s_a2 = (w * aa * aa).sum() * dV; s_b2 = (w * bb2 * bb2).sum() * dV; s2 = (w * aa * bb2).sum() * dV
        h_a2 = Tw(aa, aa) - (w * Kn * aa * aa).sum() * dV
        h_b2 = Tw(bb2, bb2) - (w * Kn * bb2 * bb2).sum() * dV
        h_x2 = Tw(aa, bb2) - (w * Kn * aa * bb2).sum() * dV
        ra, rb2, ch2 = w * aa * aa, w * bb2 * bb2, w * aa * bb2
        J2 = (ra * pot(rb2)).sum() * dV
        K2 = (ch2 * pot(ch2)).sum() * dV
        E2 = (h_a2 * s_b2 + h_b2 * s_a2 + 2.0 * s2 * h_x2 + J2 + K2) / (s_a2 * s_b2 + s2 * s2) + VKK
        Sn = s2 / np.sqrt(s_a2 * s_b2)
        print('  lam=%6.3f  S=%.4f  E=%.6f  (vs symmetric %+.6f Ha = %+.2f kcal/mol)'
              % (lam, Sn, E2, E2 - E_tot, (E2 - E_tot) * 627.5095))
        if best[1] is None or E2 < best[1]: best = (lam, E2)
    print('  BEST lam=%.3f  E=%.6f   gain over symmetric %+.2f kcal/mol'
          % (best[0], best[1], (best[1] - E_tot) * 627.5095))
