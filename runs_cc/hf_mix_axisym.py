"""
H-F sigma bond pair as 2hom, 2split, and a SELF-CONSISTENT 50/50 ENSEMBLE of the two (2026-12-09), axisym grid.
Model = axisym_linear preset 'hf21': pseudo-F +3 (2+4 frozen, r_c 0.4899 fitted to IE1+IE2+IE3), a 2e lone-pair
domain behind F (z < 0, plane through F fixed), then the bond pair in z > 0:
  hom   : one 2e domain over z > 0 (H inside it)
  split : Fbond (1e, 0 < z < p) | H (1e, z > p), p free (density continuity, as hf21)
  mix w : BOTH representations present; rep A = hom pair, rep B = split pair, weights w and 1-w.
          E = E_back + w E_A + (1-w) E_B + U(back, w rho_A + (1-w) rho_B) + V_nn
          (no interaction between the two representations: they are alternatives, not two pairs).
          Each orbital is solved in its own variational potential: back feels the MIXED pair; each rep feels
          the back and its own partner. Not GVB: no overlap/exchange cross term, the weight is imposed.
Dipole along the axis from the (mixed) density. Exp mu 1.82 D (H+F-), R 1.7325 a0.
usage: python3 hf_mix_axisym.py [h=0.1] [w=0.5] [rcF=0.4899]
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import axisym_linear as AL
from axisym_realqm import masked_stiffness

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); w = float(o.get('w', 0.5)); rcF = float(o.get('rcF', 0.4899)); R = 1.7325; L = float(o.get('L', 12))
NUC = [('F', 0.0, 3, rcF), ('H', R, 1, 0)]
AU2D = 2.541746

def mu_of(lin, rhos):
    """axial dipole (D) from nuclei and a list of (electron count x normalised u^2) densities"""
    V = lin.g.V
    return (sum(n['Z'] * n['z'] for n in lin.nuclei) - sum(float(np.sum(lin.zc * r * V)) for r in rhos)) * AU2D

# --- pure 2split = hf21 with its free plane
sp_ = AL.Linear(NUC, [('Fback', 2), ('Fbond', 1), ('H', 1)], [(0.0, 'fixed'), (0.5 * R + 0.5 * rcF, 'free')], h=h, L=L, hfix=R, name='hf_split')
sp_.relax(verbose=False)
es = sp_.scf()
mus = mu_of(sp_, [d['n'] * u ** 2 for d, u in zip(sp_.domains, sp_.u)])
print(f'2split : E {es["E"]:.6f}  plane {sp_.pk[1] * sp_.h:.3f}  mu {mus:+.3f} D', flush=True)

# --- pure 2hom
ho = AL.Linear(NUC, [('Fback', 2), ('bond', 2)], [(0.0, 'fixed')], h=h, L=L, hfix=R, name='hf_hom')
eh = ho.scf()
muh = mu_of(ho, [d['n'] * u ** 2 for d, u in zip(ho.domains, ho.u)])
print(f'2hom   : E {eh["E"]:.6f}  mu {muh:+.3f} D', flush=True)

# --- ensemble mix: domains 0 back (n2, common), 1 bond (n2, rep A), 2 Fbond (n1, rep B), 3 H (n1, rep B)
class Mix(AL.Linear):
    def masks(self):
        p = self.pk[0] * self.h
        base = self.ok
        return [(self.zc < 0) & base, (self.zc > 0) & base, (self.zc > 0) & (self.zc < p) & base, (self.zc > p) & base]

mx = Mix(NUC, [('Fback', 2), ('bond', 2)], [(sp_.pk[1] * sp_.h, 'fixed')], h=h, L=L, hfix=R, name='hf_mix')
mx.domains = [dict(label='Fback', n=2), dict(label='bond', n=2), dict(label='Fbond', n=1), dict(label='H', n=1)]
n = [2, 2, 1, 1]; rep = [None, 'A', 'B', 'B']; wt = {None: 1.0, 'A': w, 'B': 1 - w}
def c(k, l):
    if rep[k] is None or rep[l] is None: return wt[rep[l]] if rep[k] is None else wt[rep[k]]
    return wt[rep[k]] if rep[k] == rep[l] else 0.0

def run_mix(p_face, iters=300, tol=1e-9, mixp=0.5, u0=None):
    mx.pk = [p_face]; M = mx.masks(); V = mx.g.V
    S = [masked_stiffness(mx.g, m) for m in M]; keep = [np.where(m)[0] for m in M]
    u = u0 or [None] * 4; lam = [None] * 4; P = None; Eold = None
    for it in range(iters):
        for k in range(4):
            Veff = -mx.K.copy()
            if P is not None:
                Veff += (n[k] - 1) * P[k] + sum(c(k, l) / wt[rep[k]] * n[l] * P[l] for l in range(4) if l != k)
            u[k], lam[k] = mx.eig(S[k], Veff, keep[k], u[k], lam[k])
        nP = [mx.P(x) for x in u]
        P = nP if P is None else [(1 - mixp) * a + mixp * b for a, b in zip(P, nP)]
        T = [float(x @ (s @ x)) for x, s in zip(u, S)]
        Vk = [-float(np.sum(mx.K * x * x * V)) for x in u]
        Pt = [mx.P(x) for x in u]
        E = sum(wt[rep[k]] * n[k] * (T[k] + Vk[k]) for k in range(4))
        E += sum(wt[rep[k]] * n[k] * (n[k] - 1) / 2 * float(np.sum(Pt[k] * u[k] ** 2 * V)) for k in range(4))
        E += sum(c(k, l) * n[k] * n[l] * float(np.sum(Pt[l] * u[k] ** 2 * V)) for k in range(4) for l in range(k + 1, 4))
        E += mx.Vnn
        if Eold is not None and abs(E - Eold) < tol: break
        Eold = E
    rho = [n[k] * wt[rep[k]] * u[k] ** 2 for k in range(4)]
    # continuity jump across the split plane (Fbond | H), same sign convention as Linear.jump
    zf = p_face * mx.h; a = np.where(np.abs(mx.zc - (zf - mx.h / 2)) < 1e-9)[0]; b = a + mx.g.nr
    ok = M[2][a] & M[3][b]; a, b = a[ok], b[ok]; A = V[a]
    J = float(np.sum(u[2][a] ** 2 * A) / np.sum(A) - np.sum(u[3][b] ** 2 * A) / np.sum(A))
    return E, mu_of(mx, rho), J, u

# free split plane in the mix: density continuity between Fbond and H, bisection on the face index
lo, hi = int(round(0.2 / mx.h)), int(round((R - 0.2) / mx.h))
res = {}
def at(k):
    if k not in res: res[k] = run_mix(k)
    return res[k]
while hi - lo > 1:
    mid = (lo + hi) // 2
    if at(mid)[2] > 0: lo = mid
    else: hi = mid
k = lo if abs(at(lo)[2]) < abs(at(hi)[2]) else hi
E, mu, J, u = at(k)
print(f'mix w={w:.2f} (hom weight): E {E:.6f}  split plane {k * mx.h:.3f}  mu {mu:+.3f} D  (J {J:+.2e})', flush=True)
print(f'average of outputs (non-self-consistent): mu {w * muh + (1 - w) * mus:+.3f} D | exp +1.82 D (H+ F-)')
