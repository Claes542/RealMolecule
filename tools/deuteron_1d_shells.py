"""1D radial deuteron (2026-12-17): spherically symmetric two-domain model.
   inner ball [0,r1]: electron (charge -1, mass me), outer shell [r1,R]: TWO protons as a 2hom pair (one orbital phi,
   density 2 phi^2, charge +2, mass mp), pair interaction J[phi^2] (no self-interaction).  Mirror of H- (2hom) with a
   cloud nucleus.  Neumann at r1 on both sides (natural BC), phi(R)=0, psi_e regular at 0.  P1 finite elements with r^2
   weight, generalized eigenproblem per domain, SCF.  Units: Hartree for mass 1.
   usage: python3 tools/deuteron_1d_shells.py [me] [mp] [R]"""
import sys, numpy as np
from scipy.linalg import eigh
me = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
mp = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
R  = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0

def mats(x, V):
    """P1 FEM on nodes x with weight 4 pi r^2, 3-point Gauss, vectorised. V: callable on arrays."""
    n = len(x); a, b = x[:-1], x[1:]; L = b - a
    g = np.array([-np.sqrt(3/5), 0, np.sqrt(3/5)]); w = np.array([5/9, 8/9, 5/9])
    r = 0.5*(a+b)[:, None] + 0.5*L[:, None]*g[None, :]; ww = w[None, :]*0.5*L[:, None]*4*np.pi*r*r
    N0 = (b[:, None]-r)/L[:, None]; N1 = (r-a[:, None])/L[:, None]; v = V(r)
    kd = ww.sum(1)/L**2; m00 = (ww*N0*N0).sum(1); m01 = (ww*N0*N1).sum(1); m11 = (ww*N1*N1).sum(1)
    w00 = (ww*v*N0*N0).sum(1); w01 = (ww*v*N0*N1).sum(1); w11 = (ww*v*N1*N1).sum(1)
    def asm(d0, d01, d1):
        A = np.zeros((n, n)); i = np.arange(n-1)
        A[i, i] += d0; A[i+1, i+1] += d1; A[i, i+1] += d01; A[i+1, i] += d01; return A
    return asm(kd, -kd, kd), asm(m00, m01, m11), asm(w00, w01, w11)

def ctrap(y, x): return np.concatenate([[0], np.cumsum(0.5*(y[1:] + y[:-1])*np.diff(x))])

def pot_dom(x, rho):
    """Coulomb potential (per unit charge density) of a spherical density living ONLY on its own grid x (one domain).
    2026-12-17 fix: integrating over a merged grid ran the trapezoid across the jump at r1 (electron ball charge 1.53,
    not 1). Returns a callable Phi(r)."""
    q = 4*np.pi*ctrap(rho*x*x, x); o = 4*np.pi*ctrap(rho*x, x); Q, O = q[-1], o[-1]
    def Phi(r):
        r = np.asarray(r, float)
        inside = np.interp(r, x, q)/np.maximum(r, 1e-300) + (O - np.interp(r, x, o))
        return np.where(r < x[0], O, np.where(r > x[-1], Q/np.maximum(r, 1e-300), inside))
    return Phi

def solve(r1, n=300, it=300, npr=2):
    """npr = protons in the outer shell: 2 (deuteron, 2hom pair) or 1 (the 'neutron' p+e reference)."""
    xe = r1*np.linspace(0, 1, n+1); xp = r1 + (R - r1)*np.linspace(0, 1, n+1)**1.5
    ue = np.ones_like(xe); up = np.exp(-(xp - r1)); rho_e = None; Eold = 0
    for k in range(it):
        if rho_e is None:
            Pe = lambda r: np.where(np.asarray(r) > r1, 1/np.maximum(r, 1e-300), 1/r1)     # start: point-like ball
            Pp = pot_dom(xp, up**2/(4*np.pi*np.trapz(up**2*xp**2, xp)))
        Ve = lambda r: -npr*Pp(r)                                  # electron sees the +npr shell
        Vp = lambda r: -Pe(r) + (npr-1)*Pp(r)                      # proton sees the -1 ball and its partner (+1) if any
        K, M, W = mats(xe, Ve); ee, ve = eigh(K/(2*me) + W, M); ue_n = ve[:, 0]*np.sign(ve[0, 0]); ue_n /= np.sqrt(ue_n @ M @ ue_n)
        K2, M2, W2 = mats(xp, Vp); A = (K2/(2*mp) + W2)[:-1, :-1]; B = M2[:-1, :-1]          # phi(R)=0
        ep, vp = eigh(A, B); up_n = np.concatenate([vp[:, 0], [0]]); up_n *= np.sign(up_n[0]); up_n /= np.sqrt(up_n @ M2 @ up_n)
        mix = 1.0 if rho_e is None else 0.5
        ue = ue_n if rho_e is None else np.sqrt(mix*ue_n**2 + (1-mix)*ue**2); up = up_n if rho_e is None else np.sqrt(mix*up_n**2 + (1-mix)*up**2)
        ue /= np.sqrt(ue @ M @ ue); up /= np.sqrt(up @ M2 @ up)
        rho_e = ue**2; rho_p = up**2
        Pe = pot_dom(xe, rho_e); Pp = pot_dom(xp, rho_p)
        Te = (ue @ K @ ue)/(2*me); Tp = (up @ K2 @ up)/(2*mp)
        Vep = -npr*4*np.pi*np.trapz(rho_e*Pp(xe)*xe**2, xe)                # electron ball in the field of the protons
        J = (npr-1)*4*np.pi*np.trapz(rho_p*Pp(xp)*xp**2, xp)             # the pair, once
        E = Te + npr*Tp + Vep + J
        if abs(E - Eold) < 1e-11 and k > 10: break
        Eold = E
    return dict(E=E, Te=Te, Tp=npr*Tp, Vep=Vep, J=J, rho_e_r1=ue[-1]**2, rho_p_r1=npr*up[0]**2, it=k)

if __name__ == '__main__':
    print(f'# me {me} mp {mp} R {R}')
    print('#  r1      E          T_e      2T_p      V_ep       J_pp    rho_e(r1)  rho_p(r1)  ratio')
    for r1 in [0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0]:
        d = solve(r1)
        print(f'{r1:5.2f} {d["E"]:10.5f} {d["Te"]:9.4f} {d["Tp"]:9.4f} {d["Vep"]:9.4f} {d["J"]:9.4f} {d["rho_e_r1"]:10.4e} {d["rho_p_r1"]:10.4e} {d["rho_e_r1"]/d["rho_p_r1"]:7.3f}')
