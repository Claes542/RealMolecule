"""Light nuclei as an electron core inside a proton shell (2026-12-23).

1D radial model in nuclear units (MeV, fm): electron ball [0, r1] (ne electrons, one orbital, 2hom for ne = 2),
proton shell [r1, R] with a free (Neumann) wall at r1 on both sides and psi(R) = 0. Interactions: Coulomb for
p-p, e-e and p-e (e^2 = 1.44 MeV fm), plus a short-range p-e attraction -g exp(-r/a)/r. No p-p or e-e strong force.
Electrons carry the nucleon mass ("heavy electrons"); their flat core density makes their kinetic energy ~0 anyway.
Protons: one shell orbital (spherical average, no Pauli cost), or with --pauli the alpha's 4 protons as 1s^2 1p^2
(two in an l = 1 state). The wall r1 is chosen by minimising the energy on [0.15, 3] fm.
g is fitted so the alpha (4p + 2e) has its measured energy against free protons and electrons, -(28.296 - 2*0.782);
the deuteron (2p + 1e, target -(2.2246 - 0.782)) and the neutron (p + e, target +0.782) are then predicted.
P1 finite elements with r^2 weight, generalized eigenproblem per domain, density mixing (after
tools/deuteron_1d_shells.py).

usage: python3 tools/pe_shell_yukawa.py a [--pauli] [--allpairs] [--core b c]     (a = Yukawa range in fm)
--core b c: add a short-range p-e REPULSION + c g exp(-r/b)/r (b < a, same fitted g), the repulsive pendant of
the attraction; p-p and e-e stay Coulomb.
--allpairs: the short-range term acts on every charge pair with the sign of Coulomb (one shared short-range
'distance' e^2/r_eff = e^2/r + g e^{-r/a}/r): p-e attract, p-p and e-e repel.
"""
import sys, numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
e2, hc, MASS = 1.44, 197.327, 938.9
PAULI = '--pauli' in sys.argv
ALL = '--allpairs' in sys.argv     # 2026-12-23: the short-range term for every charge pair (sign by charges): p-p and e-e repel
CB, CC = (float(sys.argv[sys.argv.index('--core')+1]), float(sys.argv[sys.argv.index('--core')+2])) if '--core' in sys.argv else (1.0, 0.0)     # range b, strength factor c of the p-e repulsion

def mats(x, V):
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
def trap(y, x): return float(np.sum(0.5*(y[1:] + y[:-1])*np.diff(x)))

def coul_dom(x, rho):
    """Coulomb potential (per unit charge) of a spherical density living on its own grid x."""
    q = 4*np.pi*ctrap(rho*x*x, x); o = 4*np.pi*ctrap(rho*x, x); Q, O = q[-1], o[-1]
    def Phi(r):
        r = np.asarray(r, float)
        inside = np.interp(r, x, q)/np.maximum(r, 1e-300) + (O - np.interp(r, x, o))
        return np.where(r < x[0], O, np.where(r > x[-1], Q/np.maximum(r, 1e-300), inside))
    return Phi

def yuk_dom(x, rho, a):
    """Yukawa potential exp(-|r-r'|/a)/|r-r'| of a spherical density on grid x."""
    wq = np.zeros_like(x); dx = np.diff(x); wq[:-1] += dx/2; wq[1:] += dx/2; src = rho*x*wq
    def Phi(r):
        r = np.asarray(r, float); sh = r.shape; rr = np.maximum(r.ravel(), 1e-9)[:, None]
        k = np.exp(-np.abs(rr - x[None, :])/a) - np.exp(-(rr + x[None, :])/a)
        return (2*np.pi*a/rr[:, 0]*(k @ src)).reshape(sh)
    return Phi

def solve(r1, g, a, npr, ne, R=14.0, n=100, it=400):
    h2m = hc**2/(2*MASS)
    occ = [(0, 2), (1, 2)] if (PAULI and npr == 4) else [(0, npr)]
    xe = r1*np.linspace(0, 1, n+1); xp = r1 + (R - r1)*np.linspace(0, 1, n+1)**1.5
    rho_e = np.ones_like(xe); rho_e /= 4*np.pi*trap(rho_e*xe**2, xe)
    rho_p = np.exp(-2*(xp - r1)); rho_p /= 4*np.pi*trap(rho_p*xp**2, xp)
    ue = np.sqrt(rho_e); up = np.sqrt(rho_p); Eold = 0
    cent = lambda l: (lambda r: h2m*l*(l+1)/np.maximum(r, 1e-9)**2)
    for k in range(it):
        Pe = coul_dom(xe, rho_e); Pp = coul_dom(xp, rho_p); Ye = yuk_dom(xe, rho_e, a); Yp = yuk_dom(xp, rho_p, a)
        gs = g if ALL else 0.0; gr = CC*g
        Re = yuk_dom(xe, rho_e, CB); Rp = yuk_dom(xp, rho_p, CB)
        Ve = lambda r: -e2*npr*Pp(r) - g*npr*Yp(r) + gr*npr*Rp(r) + (e2*Pe(r) + gs*Ye(r))*(ne-1)
        Vp = lambda r: -e2*ne*Pe(r) - g*ne*Ye(r) + gr*ne*Re(r) + (e2*Pp(r) + gs*Yp(r))*(npr-1)
        K, M, W = mats(xe, Ve); _, ve = eigh(h2m*K + W, M); un = ve[:, 0]*np.sign(ve[0, 0]); un /= np.sqrt(un @ M @ un)
        dens = 0; orbs = []
        for l, o in occ:
            K2, M2, W2 = mats(xp, lambda r, l=l: Vp(r) + cent(l)(r))
            _, vp = eigh((h2m*K2 + W2)[:-1, :-1], M2[:-1, :-1]); q = np.concatenate([vp[:, 0], [0]])
            q /= np.sqrt(q @ M2 @ q); orbs.append((l, o, q)); dens = dens + o/npr*q**2
        mix = 0.4; ue = np.sqrt(mix*un**2 + (1-mix)*ue**2); up = np.sqrt(mix*dens + (1-mix)*up**2)
        ue /= np.sqrt(ue @ M @ ue); up /= np.sqrt(up @ M2 @ up)
        rho_e = ue**2; rho_p = up**2; Pe = coul_dom(xe, rho_e); Pp = coul_dom(xp, rho_p); Yp = yuk_dom(xp, rho_p, a); Ye = yuk_dom(xe, rho_e, a)
        Te = h2m*(ue @ K @ ue)
        Tp = sum(o*(h2m*(q @ K2 @ q) + q @ mats(xp, cent(l))[2] @ q) for l, o, q in orbs)
        I = lambda f: 4*np.pi*trap(rho_e*f(xe)*xe**2, xe)
        Rp = yuk_dom(xp, rho_p, CB)
        Vc = -e2*ne*npr*I(Pp); Vy = -g*ne*npr*I(Yp) + gr*ne*npr*I(Rp)
        Jee = ne*(ne-1)/2*I(lambda r: e2*Pe(r) + gs*Ye(r))
        Jpp = npr*(npr-1)/2*4*np.pi*trap(rho_p*(e2*Pp(xp) + gs*Yp(xp))*xp**2, xp)
        E = ne*Te + Tp + Vc + Vy + Jee + Jpp
        if abs(E - Eold) < 1e-7 and k > 15: break
        Eold = E
    rms = lambda u, x: np.sqrt(trap(u**2*x**4, x)/trap(u**2*x**2, x))
    return dict(Vrep=gr*ne*npr*I(Rp), E=E, Te=ne*Te, Tp=Tp, Vc=Vc, Vy=Vy, Jee=Jee, Jpp=Jpp, rmsp=rms(up, xp), rmse=rms(ue, xe))

def best(g, a, npr, ne):
    res = minimize_scalar(lambda r1: solve(r1, g, a, npr, ne)['E'], bounds=(0.15, 3.0), method='bounded',
                          options=dict(xatol=0.05))
    d = solve(res.x, g, a, npr, ne); d['r1'] = res.x; return d

if __name__ == '__main__':
    a = float(sys.argv[1]); Ea = -(28.296 - 2*0.782); lo, hi = 20.0, (3000.0 if ALL or CC else 600.0)
    for i in range(14):
        g = 0.5*(lo + hi)
        if best(g, a, 4, 2)['E'] < Ea: hi = g
        else: lo = g
    g = 0.5*(lo + hi)
    for nm, npr, ne, Eexp in [('alpha 4p+2e', 4, 2, Ea), ('d 2p+1e', 2, 1, -(2.2246 - 0.782)), ('n 1p+1e', 1, 1, 0.782)]:
        d = best(g, a, npr, ne)
        print('%s a %.2f g %.2f MeV fm | %-12s E %8.3f (exp %7.3f) rms_p %.2f r1 %.2f | Te %.1f Tp %.1f Vy %.1f '
              '(rep %.1f) Vc %.2f Jpp %.2f Jee %.2f' % (('pauli  ' if PAULI else 'nopauli') + (' allpairs' if ALL else '')
              + (' core b %.2f c %.2f' % (CB, CC) if CC else ''), a, g, nm, d['E'], Eexp, d['rmsp'],
              d['r1'], d['Te'], d['Tp'], d['Vy'], d['Vrep'], d['Vc'], d['Jpp'], d['Jee']), flush=True)
