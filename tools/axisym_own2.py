"""OWN DENSITIES FOR A BOND PAIR (2026-12-27): two electrons with their own densities u1^2, u2^2 on the whole domain, overlapping, each
feeling only the OTHER's charge; energy decides how different they are. Nothing borrowed from a joint function, nothing fitted:
    E = sum_i (1/2 int|grad u_i|^2 - int K u_i^2) + int int u1^2 u2^2/|x-y| + nuclei
Between hom2 (u1 = u2 forced) and split2 (no overlap forced) of axisym_hom2.py. Cores: (z, Z, rc), region inside rc excluded, free inner wall.
usage: python3 axisym_own2.py H2|LiH [h] [R ...]     control: hom row = same solver with u1 = u2 kept"""
import sys, time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu
from axisym_realqm import Grid, masked_stiffness, laplacian, kernel_potential
class Sys:
    def __init__(s, kern, Lz, Lr, h, soft=0.285):
        g = s.g = Grid(Lz, Lr, h); keep = np.ones(g.N, bool)
        for z, Z, rc in kern:
            if rc: keep &= ((g.Z-z)**2+g.R**2).ravel() >= rc*rc
        s.keep = keep; s.K = kernel_potential(g, [(z, Z) for z, Z, rc in kern], soft*h); s.S = masked_stiffness(g, keep)[keep][:, keep]; s.w = 1/np.sqrt(g.V[keep])
        L = laplacian(g).tolil(); b = np.zeros((g.nz, g.nr), bool); b[0] = b[-1] = True; b[:, -1] = True; s.bnd = b.ravel()
        for k in np.where(s.bnd)[0]: L.rows[k] = [k]; L.data[k] = [1.]
        s.lu = splu(L.tocsc()); s.kern = kern
    def pot(s, u):   # potential of the unit charge u^2; boundary value from its charge and dipole about its own centre
        g = s.g; b = 4*np.pi*u*u*g.V; zc = (u*u*g.V*g.Z.ravel()).sum(); b[s.bnd] = 1/np.sqrt((g.Z.ravel()[s.bnd]-zc)**2+g.R.ravel()[s.bnd]**2); return s.lu.solve(b)
    def low(s, P, guess):
        g = s.g; k = s.keep; A = sp.diags(s.w)@(s.S+sp.diags(((-s.K+P)*g.V)[k]))@sp.diags(s.w); v0 = None if guess is None else guess[k]/s.w
        e, v = eigsh(A.tocsc(), k=1, sigma=s.sig, which='LM', v0=v0, tol=1e-10); u = np.zeros(g.N); u[k] = s.w*v[:, 0]; u /= np.sqrt((u*u*g.V).sum()); s.sig = e[0]-0.15; return e[0], u*np.sign(u.sum())
    def h1(s, u): return u[s.keep]@(s.S@u[s.keep])-(s.K*u*u*s.g.V).sum()
def scf(s, u1, u2, same=False, mix=0.5, tol=1e-8, it=300):
    V = s.g.V; nn = sum(a[1]*b[1]/abs(a[0]-b[0]) for i, a in enumerate(s.kern) for b in s.kern[:i]); P1, P2 = s.pot(u1), s.pot(u2); E0 = 0; s1 = s2 = -1.; ok = 0
    for n in range(it):
        s.sig = s1; e1, u1 = s.low(P2, u1); s1 = s.sig
        if same: u2 = u1; e2 = e1
        else: s.sig = s2; e2, u2 = s.low(P1, u2); s2 = s.sig
        Q1 = s.pot(u1); Q2 = Q1 if same else s.pot(u2); E = s.h1(u1)+s.h1(u2)+(Q1*u2*u2*V).sum()+nn; P1 += mix*(Q1-P1); P2 += mix*(Q2-P2); ok = ok+1 if abs(E-E0) < tol else 0; E0 = E
        if ok >= 3: break
    z = s.g.Z.ravel(); mu = sum(a[0]*a[1] for a in s.kern)-((u1*u1+u2*u2)*V*z).sum(); return E, (u1*u2*V).sum(), mu*2.541746, n+1, u1, u2
if __name__ == '__main__':
    nm = sys.argv[1]; h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1; rc = 1.99 if nm == 'LiH' else 0
    Rs = [float(x) for x in sys.argv[3:]] or ([1., 1.4, 1.8, 2.2, 2.6, 3., 4., 5., 6., 8.] if nm == 'H2' else [2.4, 2.8, 3., 3.2, 3.6, 4., 4.4, 5., 6., 7., 8., 10.])
    print(f'{nm} h {h}: energy from the separated atoms on the same mesh (Ha), overlap <u1|u2>, dipole (D, + = H end negative)\n    R    |    2hom   dipole |     own   overlap  dipole  its   s', flush=True); prev = None
    for R in sorted(Rs, reverse=True):
        t = time.time(); Lz, Lr = round((R/2+(12 if nm == 'LiH' else 9))/h)*h, (12. if nm == 'LiH' else 9.); A, B = (-R/2, 1., rc), (R/2, 1., 0); at = []; ua = []
        for x in (A, B): a = Sys([x], Lz, Lr, h); a.sig = -.7; e, u = a.low(np.zeros(a.g.N), None); at.append(e); ua.append(u)
        s = Sys([A, B], Lz, Lr, h); ua = [np.where(s.keep, u, 0) for u in ua]; ua = [u/np.sqrt((u*u*s.g.V).sum()) for u in ua]
        E, S, mu, n, u1, u2 = scf(s, ua[0], ua[1]); b = np.sqrt(ua[0]**2+ua[1]**2); b /= np.sqrt((b*b*s.g.V).sum()); Eh, _, mh, nh, _, _ = scf(s, b, b, same=True)
        print(f'  {R:5.2f}  | {Eh-sum(at):+.5f} {-mh:7.2f} | {E-sum(at):+.5f}  {S:.4f}  {-mu:7.2f}  {n:3d}  {time.time()-t:4.0f}   atoms {at[0]:.5f} {at[1]:.5f}', flush=True)
