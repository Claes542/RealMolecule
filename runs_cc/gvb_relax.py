"""GVB pair: the gradient of the quotient, gated, and a relaxation of a molecule.js 3D pair state.

The pair energy (tools/check_gvb.py validated the VALUE against the solver to 0.11 kcal/mol):

    N = h_aa s_b + h_bb s_a + 2 s h_ab + J + Kx          D = s_a s_b + s^2        E_pair = N / D

with s_a = INT w a^2, s_b = INT w b^2, s = INT w a b, h_xy = T(x,y) - INT w K x y,
T(u,v) = 0.5 SUM_faces w_face (du)(dv) h   (the solver's own face-weighted form, w_face = (w_c + w_nb)/2),
J = INT (w a^2) P[w b^2],  Kx = INT (w a b) P[w a b].

THE GRADIENT. With h_op u defined by T(u,v) = SUM v (A u), i.e. h_op u = A u - w K u:

  dN/da = 2[ s_b (h_op a) + h_bb w a + s (h_op b) + h_ab w b + w a P[rho_b] + w b P[chi] ]
  dD/da = 2[ w a s_b + s w b ]
  (the h_bb w a term is easy to miss -- N carries h_bb s_a and s_a depends on a; without it the FD gate
   below fails at 3.2e-2, which is exactly what it is for)
  dE/da = (dN/da - E_pair dD/da) / D        and a <-> b for dE/db.

WHY THIS SCRIPT EXISTS. a = b is a CRITICAL POINT of the quotient (by symmetry), so a relaxation started from
the converged Hartree pair sits there forever: the GVB gain is only reachable from an ASYMMETRIC start, which
is the Heitler-London direction. The variational probe in check_gvb.py found -2.93 kcal/mol with one rigid
parameter (exp(+-lam x), best at S = 0.91); the rest needs real orbital freedom, which is what this does.

GATES (run with no arguments): the gradient is checked against a 4th-order central directional finite
difference of the SAME discrete functional on a small random state -- the same gate he_pair_axisym.py and
he_pair_bounded.py use, where it reached 3e-10. A gradient that passes that cannot be wrong about the
functional it descends, whatever the functional's own merits.

RESULT (2027-01-02, wp_pair2 = H2 R=1.4 h=0.1 box=12, --pair=0,1 --seed=hl --iters=200):
  GATES: adjoint 1.7e-16; gradient vs 4th-order central FD 1.7e-11 (steepest), 1.1e-9 / 3.8e-9 (random);
         at a = b, Kx - J = 0 EXACTLY and E = 2h + J exactly (the Hartree/RHF collapse).
         The first gradient FAILED at 3.2e-2: the h_bb * s_a term was missing. That is the gate's whole job.
  |                                   |   E_total   |    S    |
  | symmetric start (= 2hom = RHF)    |  -1.081429  | 0.9998  |
  | Heitler-London seed (disjoint)    |  +6.401563  | 0.0000  |
  | RELAXED (CG, 200 it, |g| 2.8e-4)  |  -1.098446  | 0.801578|
  GAIN -0.017017 Ha = -10.68 kcal/mol over the symmetric state.
  AGAINST THE AXISYM RECORD at the same R: gain 0.018602 Ha = 11.67 kcal/mol at S = 0.80. The 3D run
  recovers 91.5 % of the gain and reproduces S to three decimals (0.8016 vs 0.80). So the GVB pair
  TRANSFERS from the axisym solver to a 3D molecule.js state -- the first independent confirmation.
  D_e against h2_R10 = -0.958879 on the same mesh: 0.139567 vs measured 0.1745 = -20.0 %. The ladder on
  this grid is therefore 2split 0.2564 (+47 %) -> pair/RHF 0.1224 (-30 %) -> pair+GVB 0.1396 (-20.0 %),
  against the axisym GVB's 0.152 (-13 %); the residue is grid (this grid's RHF already sits 0.052 Ha above
  continuum RHF at h = 0.1 with a softened kernel).

  SEED MATTERS, but the comparison is not clean. The exp(+-lam x) ramp seed under STEEPEST DESCENT reached
  only -1.087952 at S = 0.905 and was still descending at iteration 80 (-4.09 kcal/mol); the HL seed under
  CG converged to -1.098446 at S = 0.802. Two things changed at once, so this does not isolate whether the
  ramp start is a worse basin or steepest descent was simply too slow -- it only shows the HL + CG route
  works. If the ramp basin matters it should be rerun under CG before anything is concluded from it.

RESULT, LiH (2027-01-02, wp_lih_pair = pseudo-Li +1 r_c 1.99 + H, R=2.85 h=0.1 BOX 12, ?pairid=1,1):
  | 2hom (the settled model, solver)   | -0.778020 | S 1      |
  | Hartree pair (solver) -- LOCALISED | -0.613728 | S 0.7068 |
  | GVB relaxed (200 it)               | -0.785296 | S 0.8252 |
  GVB beats 2hom by 0.007276 Ha = 4.57 kcal/mol (H2's gain was 10.68).
  CAREFUL: the "GAIN over symmetric" line printed below is against the LOADED state, which for LiH is the
  localised Hartree one, NOT a symmetric state. It read -62.21 kcal/mol and means nothing. Score against 2hom.
  VALIDATION for LiH: the CPU functional's HARTREE energy on the dumped state, h_aa + h_bb + J + V_KK =
  -0.614539 against the solver's -0.613728, i.e. 0.51 kcal/mol. (For H2 the check was the a = b collapse;
  once a != b that one is unavailable, so this replaces it.)

  THE UPGRADE DOES NOT TRANSFER. GVB always lowers the molecule, and LiH's fragments hold no pair (pseudo-Li's
  valence is one electron, H is one, the frozen 1s^2 core cancels identically), so the gain lands wholly in D_e:
      H2  D_e 0.1224 (-30 %) -> 0.1396 (-20 %)   IMPROVES
      LiH D_e 0.1157 (+25.8 %) -> 0.1230 (+33.7 %)  DEGRADES      [box 12, see the box caveat]
  BOX CAVEAT (corrected 2027-01-02, same day): LiH needs BOX 20, not 12. pseudo-Li at r_c 1.99 is -0.18021 at
  box 12 against the record's box-20 -0.19777 -- box 12 loses 0.01756 Ha and inflates D_e by ~0.021, so the
  box-20 D_e is 0.0947 (+3 %). An earlier note here read "+3 % -> +11 %", which applied this box-12 GAIN to the
  box-20 BASELINE. The CONCLUSION survives either way (the gain is positive on both boxes, so GVB degrades LiH),
  but the percentages are not quotable until LiH is rerun at box 20. H is unaffected (-0.48209, box-converged).

  r_c DIAGNOSTIC (box 12, R=2.85, D_e = E(pLi) + E(H) - E(LiH), measured 0.092):
      r_c 1.80 -> D_e 0.10571 | 1.99 -> 0.11572 | 2.20 -> 0.12285, i.e. dD_e/dr_c = +0.0428 per a0.
  Absorbing the 0.0073 Ha gain needs r_c -0.17 -> 1.82, against the DETERMINED 1.98-2.05 (Li IE, and separately
  the 1D all-electron core-valence interface). VERDICT: a qualified NO. The core is the right SIZE (8.5 % in
  r_c), so the cancellation story is not absurd, but that is outside the range r_c's own determination fixes --
  it would become a fitted parameter. And the required DIRECTION is a SMALLER core, opening the core region to
  the valence, which is what r_c exists to prevent. So something STRUCTURAL is missing, most plausibly the
  Pauli kinetic cost at the core wall -- already the suspect for the +5/+6 core over-binding.
  The two 2hom errors have OPPOSITE SIGNS, so one correction cannot fix both. LiH's +3 % was a CANCELLATION --
  2hom's missing pair correlation offsetting something that over-binds, the frozen core with r_c fitted to the
  IE being the obvious suspect. This was predicted before the run and confirmed.

  OBSTACLE FOR A GPU PORT: the solver's inner iteration cannot reach 2hom for LiH through a pair domain at all.
  It converges to a charge-LOCALISED Hartree fixed point (h_aa -0.565 vs h_bb -0.792, one function on Li and one
  on H) 0.164 Ha ABOVE 2hom. Without exchange, Hartree lowers J by localising, and for a long polar bond the SCF
  lands there; H2 at R = 1.4 stayed symmetric so it never showed. An SCF fixed point need not be a minimum. With
  the GVB exchange present that fixed point would not exist -- an argument for putting GVB, not Hartree, in the
  solver. S converges near 0.8 in both systems (H2 0.802, LiH 0.825).

usage:
  python3 runs_cc/gvb_relax.py                      # gates only (small synthetic grid, seconds)
  python3 runs_cc/gvb_relax.py NAME DUMPDIR --pair=a,b [--iters=N] [--seed=hl|ramp] [--lam=0.2]
"""
import sys, json, numpy as np

# ---------------------------------------------------------------- discrete operators
def make_pot(S, h):
    """Hockney FFT convolution with 1/r on a doubled grid -- identical to tools/check_energy.py."""
    M = 2 * S
    x = np.arange(M); x = np.where(x < S, x, x - M) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij'); R = np.sqrt(X * X + Y * Y + Z * Z)
    G = np.zeros_like(R); G[R > 0] = 1.0 / R[R > 0]; G[0, 0, 0] = 2.380077 / h
    Gf = np.fft.rfftn(G); del X, Y, Z, R, G
    dV = h ** 3
    def pot(r):
        P = np.zeros((M, M, M)); P[:S, :S, :S] = r
        return np.fft.irfftn(np.fft.rfftn(P) * Gf, s=(M, M, M), axes=(0, 1, 2))[:S, :S, :S] * dV
    return pot

def _faces(S):
    """The solver's interior: cells 1..S-2 along each axis, each with its forward neighbour."""
    NN = S - 1
    sl = (slice(1, NN), slice(1, NN), slice(1, NN))
    out = []
    for ax in range(3):
        fwd = [slice(1, NN)] * 3; fwd[ax] = slice(2, NN + 1)
        out.append((sl, tuple(fwd)))
    return out

def Tw(u, v, w, h, F):
    t = 0.0
    for sl, fwd in F:
        t += (0.5 * (0.5 * (w[sl] + w[fwd])) * (u[fwd] - u[sl]) * (v[fwd] - v[sl])).sum() * h
    return t

def Aop(u, w, h, F):
    """A u, the adjoint of T: T(u,v) = SUM_cells v * (A u). Scatter the face terms back to both endpoints."""
    out = np.zeros_like(u)
    for sl, fwd in F:
        c = 0.5 * h * (0.5 * (w[sl] + w[fwd])) * (u[fwd] - u[sl])
        out[fwd] += c
        out[sl] -= c
    return out

# ---------------------------------------------------------------- energy and gradient
def energy(a, b, w, K, h, F, pot, want_grad=False):
    dV = h ** 3
    s_a = (w * a * a).sum() * dV; s_b = (w * b * b).sum() * dV; s = (w * a * b).sum() * dV
    h_aa = Tw(a, a, w, h, F) - (w * K * a * a).sum() * dV
    h_bb = Tw(b, b, w, h, F) - (w * K * b * b).sum() * dV
    h_ab = Tw(a, b, w, h, F) - (w * K * a * b).sum() * dV
    rho_a = w * a * a; rho_b = w * b * b; chi = w * a * b
    Pb = pot(rho_b); Pc = pot(chi)
    Pa = pot(rho_a) if want_grad else None      # P[rho_a] is needed only by dE/db; the line search skips it
    J = (rho_a * Pb).sum() * dV
    Kx = (chi * Pc).sum() * dV
    N = h_aa * s_b + h_bb * s_a + 2.0 * s * h_ab + J + Kx
    D = s_a * s_b + s * s
    E = N / D
    info = dict(s_a=s_a, s_b=s_b, s=s, h_aa=h_aa, h_bb=h_bb, h_ab=h_ab, J=J, Kx=Kx, N=N, D=D,
                S=s / np.sqrt(s_a * s_b))
    if not want_grad:
        return E, info
    ha = Aop(a, w, h, F) - w * K * a * dV          # h_op a, in the same measure as the integrals
    hb = Aop(b, w, h, F) - w * K * b * dV
    # NOTE on measure: Aop already carries its own h factor and the INT w K x y terms carry dV, so both
    # pieces of h_op are "per cell, already integrated" -- the same convention the FD gate checks.
    # h_bb * s_a is in N and s_a depends on a -- dropping that term failed the FD gate at 3.2e-2 (2027-01-02).
    dNa = 2.0 * (s_b * ha + h_bb * (w * a) * dV + s * hb + h_ab * (w * b) * dV
                 + (w * a) * Pb * dV + (w * b) * Pc * dV)
    dDa = 2.0 * ((w * a) * s_b * dV + s * (w * b) * dV)
    dNb = 2.0 * (s_a * hb + h_aa * (w * b) * dV + s * ha + h_ab * (w * a) * dV
                 + (w * b) * Pa * dV + (w * a) * Pc * dV)
    dDb = 2.0 * ((w * b) * s_a * dV + s * (w * a) * dV)
    ga = (dNa - E * dDa) / D
    gb = (dNb - E * dDb) / D
    return E, info, ga, gb

# ---------------------------------------------------------------- gates
def gates():
    rng = np.random.default_rng(7)
    S, h = 17, 0.25
    F = _faces(S); pot = make_pot(S, h)
    w = np.zeros((S, S, S)); w[2:-2, 2:-2, 2:-2] = 1.0          # a bounded domain, sharp weight
    K = 1.0 / np.maximum(np.sqrt(sum(((np.indices((S, S, S))[d] - S // 2) * h) ** 2 for d in range(3))), 2 * h)
    a = rng.normal(size=(S, S, S)) * 0.1 + np.exp(-0.5 * sum(((np.indices((S, S, S))[d] - S // 2) * h) ** 2
                                                             for d in range(3)))
    b = rng.normal(size=(S, S, S)) * 0.1 + np.exp(-0.7 * sum(((np.indices((S, S, S))[d] - S // 2) * h) ** 2
                                                             for d in range(3)))
    a *= w; b *= w
    print('G1 adjoint  : T(u,v) vs SUM v*(A u)')
    u = rng.normal(size=(S, S, S)) * w; v = rng.normal(size=(S, S, S)) * w
    lhs = Tw(u, v, w, h, F); rhs = (v * Aop(u, w, h, F)).sum()
    print('    %.12e vs %.12e   rel %.3e' % (lhs, rhs, abs(lhs - rhs) / max(abs(lhs), 1e-30)))
    assert abs(lhs - rhs) < 1e-12 * max(abs(lhs), 1.0), 'A is not the adjoint of T'
    print('G2 symmetry : T(u,v) == T(v,u)  %.3e' % abs(Tw(u, v, w, h, F) - Tw(v, u, w, h, F)))

    E0, info, ga, gb = energy(a, b, w, K, h, F, pot, want_grad=True)
    print('G3 energy   : E=%.9f  S=%.6f  J=%.6f Kx=%.6f' % (E0, info['S'], info['J'], info['Kx']))
    print('G4 gradient vs 4th-order central FD (same discrete functional):')
    for tag, da, db in [('steepest', ga.copy(), gb.copy()),
                        ('random  ', rng.normal(size=(S, S, S)) * w, rng.normal(size=(S, S, S)) * w),
                        ('a only  ', rng.normal(size=(S, S, S)) * w, np.zeros((S, S, S)))]:
        nrm = np.sqrt((da * da).sum() + (db * db).sum())
        if nrm == 0: continue
        da, db = da / nrm, db / nrm
        ana = (ga * da).sum() + (gb * db).sum()
        eps = 1e-5
        f = lambda t: energy(a + t * eps * da, b + t * eps * db, w, K, h, F, pot)[0]
        num = (f(-2) - 8 * f(-1) + 8 * f(1) - f(2)) / (12 * eps)
        print('    %s  analytic %+.12e  FD %+.12e  rel %.3e'
              % (tag, ana, num, abs(ana - num) / max(abs(ana), 1e-30)))
        assert abs(ana - num) < 1e-6 * max(abs(ana), 1.0), 'GRADIENT FAILS the FD gate (%s)' % tag

    print('G5 a=b collapses to Hartree: Kx==J, E == 2h+J over the same state')
    c = a.copy()
    E1, i1 = energy(c, c, w, K, h, F, pot)
    hh = i1['h_aa'] / i1['s_a']                         # per-electron h for the normalised function
    Jn = i1['J'] / (i1['s_a'] * i1['s_b'])
    print('    Kx-J %.3e   E %.9f   (2h+J)/norm %.9f' % (i1['Kx'] - i1['J'], E1, 2 * hh + Jn))
    assert abs(i1['Kx'] - i1['J']) < 1e-10 * max(abs(i1['J']), 1.0), 'Kx != J at a == b'
    print('GATES PASS')

# ---------------------------------------------------------------- relaxation on a real dump
def relax(name, D_, pair, iters, lam0, seed):
    meta = json.load(open('%s/%s.meta' % (D_, name)))
    NN, h = meta['NN'], meta['h']; S = NN + 1; n = S ** 3; dV = h ** 3
    atoms = meta['atoms']
    K = np.fromfile('%s/%s.K' % (D_, name), dtype='<f4').astype(np.float64)[:n].reshape(S, S, S)
    lab = np.fromfile('%s/%s.lab' % (D_, name), dtype='<u4')[:n].reshape(S, S, S)
    psi = np.fromfile('%s/%s.psi' % (D_, name), dtype='<f4').astype(np.float64)[:n].reshape(S, S, S)
    uw = np.fromfile('%s/%s.uw' % (D_, name), dtype='<f4').astype(np.float64)
    ww = np.fromfile('%s/%s.w' % (D_, name), dtype='<f4').astype(np.float64)
    NEL = uw.size // n
    uw = uw[:NEL * n].reshape(NEL, S, S, S); ww = ww[:NEL * n].reshape(NEL, S, S, S)
    ia, ib = pair
    a, b, w = uw[ia].copy(), uw[ib].copy(), ww[ia].copy()
    F = _faces(S); pot = make_pot(S, h)
    pos = {}
    for at in atoms:
        k = (round(at['i'], 4), round(at['j'], 4), round(at['k'], 4)); pos[k] = pos.get(k, 0) + at['Znuc']
    P = list(pos.items()); VKK = 0.0
    for x1 in range(len(P)):
        for x2 in range(x1 + 1, len(P)):
            d = np.sqrt(sum((P[x1][0][c] - P[x2][0][c]) ** 2 for c in range(3))) * h
            VKK += P[x1][1] * P[x2][1] / d
    E_sym, i0 = energy(a, b, w, K, h, F, pot)
    print('symmetric start : E_total %.6f  S %.6f   (solver %.6f)' % (E_sym + VKK, i0['S'], meta['E']))
    # ASYMMETRIC START: a = b is a critical point, so break it along the bond first.
    kern = [at for at in atoms if at['Znuc'] > 0]
    pa, pb = kern[0], kern[-1]
    ax = np.array([pb['i'] - pa['i'], pb['j'] - pa['j'], pb['k'] - pa['k']], float)
    ax /= np.linalg.norm(ax)
    mid = [(pa['i'] + pb['i']) / 2.0, (pa['j'] + pb['j']) / 2.0, (pa['k'] + pb['k']) / 2.0]
    gi, gj, gk = np.indices((S, S, S))
    xax = ((gi - mid[0]) * ax[0] + (gj - mid[1]) * ax[1] + (gk - mid[2]) * ax[2]) * h
    del gi, gj, gk
    if seed == 'hl':
        # HEITLER-LONDON start from the LABELS: each member gets the owner field on its own half. No radial
        # distortion at all, unlike exp(+-lam x) -- the only defect is a kink at the former wall, which the
        # relaxation smooths. This is the start the solver itself used before the union seed replaced it.
        a = np.where(lab == ia, psi, 0.0); b = np.where(lab == ib, psi, 0.0)
        na = (w * a * a).sum() * dV; nb = (w * b * b).sum() * dV
        if na > 0: a /= np.sqrt(na)
        if nb > 0: b /= np.sqrt(nb)
    else:
        g = np.exp(-lam0 * xax); a = a * g; b = b / g
    E, info = energy(a, b, w, K, h, F, pot)
    print('asymmetric seed : E_total %.6f  S %.6f  (%s)'
          % (E + VKK, info['S'], 'Heitler-London from labels' if seed == 'hl' else 'ramp lam %.3f' % lam0))

    # Polak-Ribiere conjugate gradients with backtracking. Steepest descent was still gaining in the fourth
    # decimal at iteration 80 (2027-01-02: -4.09 kcal/mol and falling) -- the functional is stiff in the
    # kinetic direction, so the search direction, not the physics, was the limit.
    step = 1.0; da = db = None; gold = None; nrst = 0
    for it in range(iters):
        E, info, ga, gb = energy(a, b, w, K, h, F, pot, want_grad=True)
        gn2 = (ga * ga).sum() + (gb * gb).sum()
        if gold is None:
            da, db = -ga, -gb
        else:
            beta = max(0.0, (ga * (ga - gold[0]) + gb * (gb - gold[1])).sum() / max(gold[2], 1e-300))
            da, db = -ga + beta * da, -gb + beta * db
            if (da * ga + db * gb).sum() > 0:       # not a descent direction -> restart
                da, db = -ga, -gb; nrst += 1
        gold = (ga.copy(), gb.copy(), gn2)
        ok = False
        for _ in range(40):
            a2, b2 = a + step * da, b + step * db
            E2, i2 = energy(a2, b2, w, K, h, F, pot)
            if E2 < E: a, b, ok = a2, b2, True; step *= 1.8; break
            step *= 0.35
        if it % 10 == 0 or not ok:
            print('  it %3d  E_total %.6f  S %.6f  |g| %.3e  step %.2e  restarts %d%s'
                  % (it, E + VKK, info['S'], np.sqrt(gn2), step, nrst,
                     '' if ok else '  (no decrease -- stop)'), flush=True)
        if not ok: break
    E, info = energy(a, b, w, K, h, F, pot)
    print('RELAXED         : E_total %.6f  S %.6f' % (E + VKK, info['S']))
    print('GAIN over symmetric: %+.6f Ha = %+.2f kcal/mol' % (E - E_sym, (E - E_sym) * 627.5095))
    np.save('%s/%s_gvb_a.npy' % (D_, name), a); np.save('%s/%s_gvb_b.npy' % (D_, name), b)
    print('(relaxed pair saved as %s/%s_gvb_{a,b}.npy -- restartable)' % (D_, name))

if __name__ == '__main__':
    opts = [x for x in sys.argv[1:] if x.startswith('--')]
    args = [x for x in sys.argv[1:] if not x.startswith('--')]
    if not args:
        gates()
    else:
        pr = [0, 1]; iters = 60; lam0 = 0.2; seed = 'ramp'
        for o in opts:
            if o.startswith('--pair='): pr = [int(v) for v in o[7:].split(',')]
            if o.startswith('--iters='): iters = int(o[8:])
            if o.startswith('--lam='): lam0 = float(o[6:])
            if o.startswith('--seed='): seed = o[7:]
        gates()
        print()
        relax(args[0], args[1] if len(args) > 1 else '.', pr, iters, lam0, seed)
