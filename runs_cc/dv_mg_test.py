"""
MULTIGRID FOR THE PRECONDITIONED DENSITY UPDATE: CPU prototype (2026-12-10), extending runs_cc/dv_test.py.
The step u <- u - M^{-1} dt (H - sigma) u keeps its fixed point exact for ANY positive-definite M (the shift sigma makes
(H - sigma) u = 0 the eigenproblem of H, molecule.js:5670), so M^{-1} = (1 + dt T)^{-1} may be approximated freely.
Here: ONE geometric V-cycle per step for M = 1 + a L (a = dv/2, L = h^2-scaled graph Laplacian): damped-Jacobi smoothing
(omega 0.8, 2 pre + 2 post), on the FINE level over same-domain neighbours only (Neumann walls), on coarse levels across
walls (whole-space Laplacian); cell-centred grids, restriction = 2x2x2 sum/8, prolongation = piecewise constant;
coarse operator M_c = 1 + (a / 4^l) L_c on level l; coarsest level (n <= 4) by 30 Jacobi sweeps. Compared with the
Chebyshev K = 5 of molecule.js. Same cases and residual convergence test as dv_test.py; dv up to 400.  usage: python3 dv_mg_test.py
"""
import numpy as np, time
from dv_test import cheb_solve

def lap_masks(lab):
    same = []
    for a_ in range(3):
        for s in (1, -1):
            m = np.roll(lab, -s, axis=a_) == lab
            idx = [slice(None)] * 3; idx[a_] = slice(-1, None) if s == 1 else slice(0, 1); m[tuple(idx)] = False
            same.append((a_, s, m))
    return same, sum(m.astype(float) for _, _, m in same)

def make_L(same, deg):
    def L(x):
        out = deg * x
        for a_, s, m in same: out -= np.where(m, np.roll(x, -s, axis=a_), 0.0)
        return out
    return L

def vcycle(b, a, lab, levels, omega=0.8, pre=2, post=2):
    """one V-cycle for (1 + a L) x = b; levels[l] = (same, deg) for level l (level 0 = fine, with walls)."""
    same, deg = levels[0]; L = make_L(same, deg); diag = 1 + a * deg
    x = np.zeros_like(b)
    if b.shape[0] <= 4 or b.shape[0] % 2:
        for _ in range(30): x += omega * (b - (x + a * L(x))) / diag
        return x
    for _ in range(pre): x += omega * (b - (x + a * L(x))) / diag
    r = b - (x + a * L(x)); n = r.shape[0] // 2
    rc = r.reshape(n, 2, n, 2, n, 2).sum(axis=(1, 3, 5)) / 8
    ec = vcycle(rc, a / 4, None, levels[1:], omega, pre, post)
    x += np.repeat(np.repeat(np.repeat(ec, 2, 0), 2, 1), 2, 2)
    for _ in range(post): x += omega * (b - (x + a * L(x))) / diag
    return x

def run(case, h, dv, method, L=8.0, maxit=3000):
    n = int(round(2 * L / h)); n -= n % 2
    ax = (np.arange(n) - n / 2 + 0.5) * h
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij')
    if case == 'H':
        V = -1 / np.sqrt(X ** 2 + Y ** 2 + Z ** 2); lab = np.zeros(X.shape, int); nd = 1
    else:
        R = 1.6; xa = -R / 2; xb = R / 2
        V = -1 / np.sqrt((X - xa) ** 2 + Y ** 2 + Z ** 2) - 1 / np.sqrt((X - xb) ** 2 + Y ** 2 + Z ** 2)
        lab = (X > 0).astype(int); nd = 2
    levels = [lap_masks(lab)]; m_ = n
    while m_ > 4 and m_ % 2 == 0: m_ //= 2; levels.append(lap_masks(np.zeros((m_, m_, m_), int)))
    Lf = make_L(*levels[0])
    def H(u): return 0.5 * Lf(u) / h ** 2 + V * u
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
        x = vcycle(w, a, lab, levels) if method == 'mg' else cheb_solve(lambda y: y + a * Lf(y), w, 1.0, 1 + 12 * a, 5)
        u = norm(u + x); Es.append(E)
        if not np.isfinite(E) or abs(E) > 1e3: return dict(steps=it, E=float('nan'), status='BLOW-UP', t=time.time() - t0)
        res = np.sqrt(np.sum((Hu - sig * u) ** 2) * h ** 3)       # residual ||(H - sigma) u||: stagnation cannot pass
        if res < 1e-4:
            return dict(steps=it, E=E, status='ok', t=time.time() - t0)
    return dict(steps=maxit, E=E, status='not converged', t=time.time() - t0)

if __name__ == '__main__':
    for case in ('H', 'H2w'):
        for h in (0.2, 0.1):
            for dv in (1.2, 5, 20, 50, 80, 100, 400):
                for method in ('cheb5', 'mg'):
                    if method == 'cheb5' and dv > 20: continue
                    r = run(case, h, dv, method)
                    print(f'{case:4s} h {h:4.2f} dv {dv:6.1f} {method:5s}: {r["status"]:13s} steps {r["steps"]:6d}  E {r["E"]:.6f}  '
                          f'{r["t"]:7.1f} s', flush=True)
