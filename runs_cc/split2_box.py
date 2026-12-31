"""DID THE 0.742 /bohr TAIL EXPONENT MEASURE THE WALL, OR THE BOX?  (2026-12-31)

project_robin_beta records "tail fit over D = 3.1-5.1: 2split 0.742 /bohr, FCI 1.490 /bohr, ratio 2.01" and
calls it "mesh-converged physics" on the strength of a 9x-cells ladder. But the model's number comes from THIS
axisym grid with a Dirichlet q/r boundary at L = 12, while the FCI reference is a basis-set calculation with NO
box -- so a box floor inflates ONE side only. h2_trip_orth.py has just shown that EXACT EXCHANGE, which cannot
have the wrong exponent, reads 0.743 /bohr over R = 4-5 at L = 12 and 1.226 at L = 20. A mesh ladder does not
test the box. This replicates the original quantity directly: D(R) = 2E(H) - E(H2) for 2split, same solver
(axisym_hom2.split2, as h2_levels.py calls it), same window, L = 12 vs L = 20, everything else identical.

usage: python3 split2_box.py [h=0.1] [Ls=12,20] [Rs=3.2,4.0,5.0,6.0]
"""
import sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential
from axisym_hom2 import split2

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1))
Ls = [float(v) for v in o.get('Ls', '12,20').split(',')]
Rs = [float(v) for v in o.get('Rs', '3.2,4.0,5.0,6.0').split(',')]
SOFT = 0.285 * h
print(f'2split D(R) tail: box ladder.  h={h} soft={SOFT:.4f}', flush=True)

def EH_on(L):
    g = Grid(L, L, h, zmin=-L)
    K = kernel_potential(g, [(0.0, 1.0)], SOFT)
    w = 1/np.sqrt(g.V); W = sp.diags(w)
    A = (W @ (stiffness(g) + sp.diags(-K*g.V)).tocsr() @ W).tocsr()
    v, _ = eigsh(A, k=1, which='SA', tol=1e-11, maxiter=200000)
    return float(v[0])

res = {}
for L in Ls:
    Lz = round(L / h) * h
    eh = EH_on(L)
    print(f'\nL = {L}:  E(H) = {eh:+.8f}  ({100*(eh+0.5)/0.5:+.4f} %)   2E(H) = {2*eh:+.8f}', flush=True)
    D = []
    for R in Rs:
        t0 = time.time()
        e, _ = split2([(-R/2, 1.0), (R/2, 1.0)], 1.0/R, Lz, Lz, h, SOFT)
        d = 2*eh - e
        D.append(d)
        print(f'   R {R:.2f}  E {e:+.8f}  D {d:+.8f}   ({time.time()-t0:.0f}s)', flush=True)
    res[L] = np.array(D)

print('\nTAIL EXPONENT  -d ln D / dR  /bohr   (recorded: 2split 0.742, FCI reference 1.397-1.490)', flush=True)
hdr = f'{"window":>12}' + ''.join(f'{("L="+str(l)):>12}' for l in Ls)
print(hdr, flush=True)
for i in range(len(Rs)-1):
    dR = Rs[i+1]-Rs[i]
    line = f'{Rs[i]:5.2f}-{Rs[i+1]:<6.2f}'
    for L in Ls:
        a, b = res[L][i], res[L][i+1]
        line += f'{(-np.log(b/a)/dR if a*b > 0 else float("nan")):12.3f}'
    print(line, flush=True)
print('\nIf the L=20 column is materially steeper, 0.742 measured the BOX and the "exponent mismatch"', flush=True)
print('that closed the beta programme (commit 367302d) is not established.', flush=True)
