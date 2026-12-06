"""PARTIAL MIXING of a partner pair as a PHASE FIELD, H2 (2026-12-06). The smooth form of model 4, in mol_fast's weak
interface form (density w u^2, kinetic 1/2 int w |grad u|^2; cf. molecule.js USER_WEAK_W), but with a ramp of PHYSICAL
width instead of a cell count. Weights w1(z) + w2(z) = 1, w2(z) = w1(-z), w1 = smoothstep from 0 at z = -l to 1 at z = +l.
    l -> 0   : sharp Neumann midplane = RealQM 2split
    l -> inf : w = 1/2 everywhere = two free densities over all space (UHF; 2hom at equilibrium)
Electron 1: -1/2 div(w1 grad u) + w1 (-K + P2) u = eps w1 u,  int w1 u^2 = 1;  P2 from the density w2 u2^2.
E = 2 (T + V_K) + U_12 + 1/R with T = 1/2 int w1 |grad u1|^2, V_K = -int K w1 u1^2, U_12 = int P2 w1 u1^2.
Why: the sharp-edged version (h2_partial_mix.py) put a FREE edge in the partner's high density and dived below every
reference (R 1.4: -1.462 at w 2.0 vs exact -1.1745). A smooth weight has no such edge.
RULE (nothing fitted): l = 1/sqrt(-2 eps), self-consistent.   usage: python3 h2_phasefield.py [h] [scanR]
"""
import sys, warnings, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, kernel_potential, poisson

h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
SOFT, MARG, LR = 0.285 * h, 7.0, 7.0
EXACT = {1.0: -1.124539, 1.4: -1.174475, 2.0: -1.138133, 3.0: -1.057326, 4.0: -1.016400, 6.0: -1.000834}

def faces(g):
    a, b, c = [], [], []
    for j in range(g.nr):
        for i in range(g.nz - 1): a.append(g.idx(i, j)); b.append(g.idx(i + 1, j)); c.append(np.pi * g.r[j])
    for j in range(g.nr - 1):
        for i in range(g.nz): a.append(g.idx(i, j)); b.append(g.idx(i, j + 1)); c.append(np.pi * (j + 1) * g.h)
    return np.array(a), np.array(b), np.array(c)

def wstiff(g, F, w):
    a, b, c = F; cw = c * 0.5 * (w[a] + w[b])          # face weight = mean of the two cells (mol_fast)
    # a face into a ZERO-weight cell is dropped: that cell is excluded, and keeping half the face would be a Dirichlet
    # wall (cf. tools/axisym_realqm.masked_stiffness); dropping it is the free (Neumann) edge, so l -> 0 is 2split
    cw = np.where((w[a] > 1e-10) & (w[b] > 1e-10), cw, 0.0)
    rows = np.concatenate([a, b, a, b]); cols = np.concatenate([a, b, b, a]); vals = np.concatenate([cw, cw, -cw, -cw])
    return sp.coo_matrix((vals, (rows, cols)), shape=(g.N, g.N)).tocsr()

def ramp(z, l):
    if l <= 1e-9: return (z > 0).astype(float) + 0.5 * (z == 0)
    t = np.clip((z + l) / (2 * l), 0, 1); return t * t * (3 - 2 * t)

def run(R, l_fixed=None, it_max=300, tol=1e-8):
    g = Grid(R / 2 + MARG, LR, h); F = faces(g)
    K = kernel_potential(g, [(-R / 2, 1.0), (R / 2, 1.0)], SOFT); zc = g.Z.ravel()
    mirror = np.arange(g.N).reshape(g.nz, g.nr)[::-1, :].ravel()
    l = l_fixed if l_fixed is not None else 0.5
    P2 = np.zeros(g.N); E_old = 0
    for it in range(it_max):
        w1 = ramp(zc, l); w2 = w1[mirror]
        keep = np.where(w1 > 1e-10)[0]
        S = wstiff(g, F, w1)[keep][:, keep]
        A = (S + sp.diags(((-K + P2) * w1 * g.V)[keep])).tocsr()
        Bd = (w1 * g.V)[keep]; s = 1 / np.sqrt(Bd)
        val, vec = eigsh((sp.diags(s) @ A @ sp.diags(s)).tocsr(), k=1, which='SA', tol=1e-10, maxiter=100000)
        u1 = np.zeros(g.N); u1[keep] = s * vec[:, 0]; u1 /= np.sqrt(np.sum(w1 * u1 * u1 * g.V))
        if u1[np.argmax(np.abs(u1))] < 0: u1 = -u1
        u2 = u1[mirror]
        P2n = poisson(g, w2 * u2 * u2, 1.0)
        P2 = P2n if it == 0 else 0.5 * P2 + 0.5 * P2n
        eps = val[0]
        T = u1[keep] @ (S @ u1[keep]); VK = -np.sum(K * w1 * u1 * u1 * g.V); U12 = np.sum(P2n * w1 * u1 * u1 * g.V)
        E = 2 * (T + VK) + U12 + 1 / R
        if l_fixed is None: l = 1 / np.sqrt(-2 * eps) if eps < 0 else 50.0
        if it > 5 and abs(E - E_old) < tol: break
        E_old = E
    ov = np.sum(np.sqrt(w1 * w2) * u1 * u2 * g.V)
    return dict(E=E, eps=eps, l=l, it=it, ov=ov, T=T, VK=VK, U12=U12)

if len(sys.argv) > 2:      # width scan at one R: monotone between 2split and full?
    R = float(sys.argv[2])
    for l in [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0]:
        r = run(R, l_fixed=l)
        print(f'R {R} l {l:5.2f}  E {r["E"]:10.6f}  T {r["T"]:.4f} VK {r["VK"]:.4f} U12 {r["U12"]:.4f} eps {r["eps"]:.4f} it {r["it"]}', flush=True)
    sys.exit()
print(f'H2 phase-field partial mixing, axisym h={h}, soft {SOFT:.4f}, margin {MARG}, Lr {LR}')
print(f'{"R":>4} {"exact":>10} | {"2split":>10} {"rule E":>10} {"l":>6} {"eps":>8} | {"l=30 (~full)":>12}')
for R in [1.0, 1.4, 2.0, 3.0, 4.0, 6.0]:
    s = run(R, l_fixed=0); r = run(R); f = run(R, l_fixed=30.0)
    print(f'{R:4.1f} {EXACT[R]:10.6f} | {s["E"]:10.6f} {r["E"]:10.6f} {r["l"]:6.3f} {r["eps"]:8.4f} | {f["E"]:12.6f}', flush=True)
