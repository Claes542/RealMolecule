"""
LARGER dv FOR THE PRECONDITIONED DENSITY UPDATE? (2026-12-10) CPU copy, in NumPy, of molecule.js's update for ONE
electron per domain (molecule.js:5664ff): explicit step w = -dt (H - sigma) u with dt = dv h^2, then u += M^{-1} w with
M = 1 + a L, a = 0.5 dv, L = graph Laplacian over same-domain neighbours (h^2-scaled, Neumann at walls), M^{-1} by K
Chebyshev sweeps on the spectrum [1, 1 + 12 a]; K = 0 is the plain explicit step. Normalised each step; sigma = Rayleigh
quotient (the GPU code drives sigma by norm growth; same fixed point). Cases:
  H   : one H atom, nucleus at a cell corner (no singular cell), exact -0.5 (minus mesh error)
  H2w : two H atoms at R = 1.6 (nuclei on cell corners at h 0.2 and 0.1), one electron each, a NEUMANN WALL on the midplane (fixed), no V_ee: tests walls at large dv
Reports steps to residual ||(H - sigma) u|| < 1e-4 (an energy-change test was fooled by stagnation at dv 400), final E, blow-up.  usage: python3 dv_test.py
"""
import numpy as np, time

def cheb_solve(apply_M, b, lo, hi, K):
    """K steps of Chebyshev iteration for M x = b, spectrum of M in [lo, hi], x0 = 0."""
    if K == 0: return b
    d, c = (hi + lo) / 2, (hi - lo) / 2
    x = np.zeros_like(b); r = b.copy(); p = None; alpha = 0
    for k in range(K):
        if k == 0: p = r.copy(); alpha = 1 / d
        else:
            beta = (c * alpha / 2) ** 2 if k > 1 else 0.5 * (c / d) ** 2
            alpha = 1 / (d - beta / alpha); p = r + beta * p
        x += alpha * p; r = b - apply_M(x)
    return x

def run(case, h, dv, K, L=8.0, maxit=40000):
    n = int(round(2 * L / h)); ax = (np.arange(n) - n / 2 + 0.5) * h                    # cell centres; nuclei on cell corners
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij')
    if case == 'H':
        V = -1 / np.sqrt(X ** 2 + Y ** 2 + Z ** 2); lab = np.zeros(X.shape, int); nd = 1
    else:
        R = 1.6; xa = -R / 2; xb = R / 2
        ra = np.sqrt((X - xa) ** 2 + Y ** 2 + Z ** 2); rb = np.sqrt((X - xb) ** 2 + Y ** 2 + Z ** 2)
        V = -1 / ra - 1 / rb; lab = (X > 0).astype(int); nd = 2
    # neighbour masks: same domain and inside the box (Neumann at walls and at the box)
    same = []
    for a_ in range(3):
        for s in (1, -1):
            m = np.roll(lab, -s, axis=a_) == lab
            idx = [slice(None)] * 3; idx[a_] = slice(-1, None) if s == 1 else slice(0, 1); m[tuple(idx)] = False
            same.append((a_, s, m))
    deg = sum(m.astype(float) for _, _, m in same)
    def graphL(x):                                              # sum over same-domain neighbours of (x - x_nb)
        out = deg * x
        for a_, s, m in same: out -= np.where(m, np.roll(x, -s, axis=a_), 0.0)
        return out
    def H(u): return 0.5 * graphL(u) / h ** 2 + V * u
    rng = np.random.default_rng(0)
    u = np.exp(-(X ** 2 + Y ** 2 + Z ** 2) / 8) * (1 + 0.05 * rng.standard_normal(X.shape))
    def norm(u):
        for k in range(nd):
            m = lab == k; u[m] /= np.sqrt(np.sum(u[m] ** 2) * h ** 3)
        return u
    u = norm(u); dt = dv * h ** 2; a = 0.5 * dv; Es = []; t0 = time.time()
    for it in range(maxit):
        Hu = H(u); sig = np.zeros_like(u); E = 0.0
        for k in range(nd):
            m = lab == k; ek = np.sum(u[m] * Hu[m]) / np.sum(u[m] ** 2); sig[m] = ek; E += ek
        w = -dt * (Hu - sig * u)
        x = cheb_solve(lambda y: y + a * graphL(y), w, 1.0, 1 + 12 * a, K) if K > 0 else w
        u = norm(u + x); Es.append(E)
        if not np.isfinite(E) or abs(E) > 1e3: return dict(steps=it, E=float('nan'), status='BLOW-UP', t=time.time() - t0)
        res = np.sqrt(np.sum((Hu - sig * u) ** 2) * h ** 3)       # residual ||(H - sigma) u||: stagnation cannot pass
        if res < 1e-4:
            return dict(steps=it, E=E, status='ok', t=time.time() - t0)
    return dict(steps=maxit, E=E, status='not converged', t=time.time() - t0)

if __name__ == '__main__':
    for case in ('H', 'H2w'):
        for h in (0.2, 0.1):
            for dv, K in ((0.15, 0), (1.2, 5), (5, 5), (5, 10), (20, 5), (20, 20), (100, 20)):
                r = run(case, h, dv, K)
                print(f'{case:4s} h {h:4.2f} dv {dv:6.2f} K {K:2d}: {r["status"]:13s} steps {r["steps"]:6d}  E {r["E"]:.6f}  '
                      f'{r["t"]:6.1f} s', flush=True)
