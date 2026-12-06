"""PARTIAL MIXING of a partner pair, H2 (2026-12-06). Model 4 in its simplest form: an interface of finite width.
Electron 1 lives on z > -w/2 (its own half plus a slab of depth w/2 into the partner's half), electron 2 is its mirror
image (z < +w/2). Both domains carry the free (homogeneous Neumann) condition on their edges; in the slab |z| < w/2 the
two densities overlap and repel each other through the Hartree term only (one electron each, opposite partners).
    w = 0       -> RealQM 2split (Neumann midplane)
    w = whole box -> two free densities with mutual Coulomb only (= UHF for an opposite-spin pair; 2hom at R < R_CF)
RULE (nothing fitted): penetration depth w/2 = l = 1/sqrt(-2 eps), eps the electron's own eigenvalue, self-consistent.
Energy, pair counted once:  E = 2 (T + V_K) + U_12 + 1/R,  U_12 = int P_2 u_1^2.
usage: python3 h2_partial_mix.py [h]      (axisym, tools/axisym_realqm.py operators; one scipy job at a time)
"""
import sys, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, masked_stiffness, kernel_potential, poisson

h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
SOFT = 0.285 * h          # kernel softening used for the earlier axisym H2 work (kappa bridge)
MARG, LR = 7.0, 7.0
# exact nonrelativistic Born-Oppenheimer H2 (Kolos-Wolniewicz), total energies incl. 1/R
EXACT = {1.0: -1.124539, 1.4: -1.174475, 2.0: -1.138133, 3.0: -1.057326, 4.0: -1.016400, 6.0: -1.000834}

def run(R, mode, w_fixed=None, it_max=400, tol=1e-8):
    g = Grid(R / 2 + MARG, LR, h)
    K = kernel_potential(g, [(-R / 2, 1.0), (R / 2, 1.0)], SOFT)
    zc = g.Z.ravel()
    mirror = np.arange(g.N).reshape(g.nz, g.nr)[::-1, :].ravel()        # index of the mirror cell z -> -z
    full = (mode == 'full')
    l = 0.0 if mode == 'split' else (w_fixed / 2 if w_fixed is not None else 0.5)
    P2 = np.zeros(g.N); E_old = 0; eps = -0.5
    for it in range(it_max):
        keep = np.ones(g.N, bool) if full else (zc > -l - 1e-12)
        idx = np.where(keep)[0]
        S = masked_stiffness(g, keep)[idx][:, idx]
        Hm = (S + sp.diags(((-K + P2) * g.V)[idx])).tocsr()
        wv = 1 / np.sqrt(g.V[idx]); A = (sp.diags(wv) @ Hm @ sp.diags(wv)).tocsr()
        val, vec = eigsh(A, k=1, which='SA', tol=1e-10, maxiter=100000)
        u1 = np.zeros(g.N); u1[idx] = wv * vec[:, 0]; u1 /= np.sqrt(np.sum(u1 * u1 * g.V))
        if u1[np.argmax(np.abs(u1))] < 0: u1 = -u1
        u2 = u1[mirror]
        P2n = poisson(g, u2 * u2, 1.0)
        P2 = P2n if it == 0 else 0.5 * P2 + 0.5 * P2n
        eps = val[0]
        T = u1[idx] @ (S @ u1[idx]); VK = -np.sum(K * u1 * u1 * g.V); U12 = np.sum(P2n * u1 * u1 * g.V)
        E = 2 * (T + VK) + U12 + 1 / R
        if mode == 'rule': l = 1 / np.sqrt(-2 * eps) if eps < 0 else LR
        if it > 5 and abs(E - E_old) < tol: break
        E_old = E
    ov = np.sum(u1 * u2 * g.V)
    return dict(E=E, eps=eps, l=l, it=it, ov=ov, T=T, VK=VK, U12=U12)

print(f'H2 partial mixing, axisym h={h}, soft {SOFT:.4f}, margin {MARG}, Lr {LR}')
print(f'{"R":>4} {"exact":>10} | {"2split w=0":>11} {"rule E":>10} {"l=1/sqrt(-2e)":>13} {"overlap":>7} | {"full (UHF)":>10}')
res = {}
for R in [1.0, 1.4, 2.0, 3.0, 4.0, 6.0]:
    s = run(R, 'split'); r = run(R, 'rule'); f = run(R, 'full')
    res[R] = (s, r, f)
    print(f'{R:4.1f} {EXACT[R]:10.6f} | {s["E"]:11.6f} {r["E"]:10.6f} {r["l"]:13.3f} {r["ov"]:7.3f} | {f["E"]:10.6f}'
          f'   (iters {s["it"]},{r["it"]},{f["it"]})', flush=True)
def bind(i):
    return {R: -1 - res[R][i]['E'] for R in res}   # D(R) = E(H)+E(H) - E(R) with E(H) = -0.5 exact; >0 bound
print('\nbinding D(R) = -1 - E (Ha):')
for nm, i in [('2split', 0), ('rule', 1), ('full', 2)]:
    print(f'{nm:7s} ' + '  '.join(f'{R}:{v:+.4f}' for R, v in bind(i).items()))
print('exact   ' + '  '.join(f'{R}:{-1 - E:+.4f}' for R, E in EXACT.items()))
