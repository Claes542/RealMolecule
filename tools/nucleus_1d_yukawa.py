"""1D RealQM-style light-nucleus test (2026-12-18). A <= 4 nucleons share one s-shell orbital phi (spin x isospin),
spherical average of split domains. Units MeV, fm. Hartree with centre-of-mass kinetic correction (1-1/A).
Pair force: V(r) = -ga exp(-r/a)/r + gr exp(-r/b)/r (all pairs), Coulomb 1.44/r between protons.
E = A(1-1/A) T + 1/2 A(A-1) <V_N> + 1/2 Z(Z-1) <V_C>,  T = hb2m * int |grad phi|^2."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
HB2M = 20.7355   # hbar^2/(2 m_N), MeV fm^2 (m_N = 938.92 MeV)
E2 = 1.439965    # e^2, MeV fm
R, NG = 16.0, 800
h = R/(NG+1); r = h*np.arange(1, NG+1)          # interior nodes, u = r phi, u(0)=u(R)=0

def yuk_pot(rho, a):
    """spherical average of exp(-|x-y|/a)/|x-y| folded with rho (per unit density), on grid r."""
    w = 4*np.pi*r*r*rho*h
    lo = np.minimum(r[:, None], r[None, :]); hi = np.maximum(r[:, None], r[None, :])
    G = a/(r[:, None]*r[None, :])*0.5*(np.exp((lo-hi)/a) - np.exp((-lo-hi)/a))
    return G @ w

def coul_pot(rho):
    q = np.cumsum(4*np.pi*r*r*rho)*h; o = np.cumsum((4*np.pi*r*rho)[::-1])[::-1]*h
    return q/r + o - 4*np.pi*r*rho*h  # inside + outside (crude midpoint)

def solve(A, Z, ga, a, gr, b, it=300, tol=1e-9):
    c = 1 - 1/A
    u = r*np.exp(-r/1.5); u /= np.sqrt(np.sum(u*u)*h)
    Eold = 0
    for k in range(it):
        rho = (u/r)**2/(4*np.pi)                              # normalised: int rho 4 pi r^2 = 1
        UN = -ga*yuk_pot(rho, a) + gr*yuk_pot(rho, b)
        UC = E2*coul_pot(rho)
        Vmf = (A-1)*UN + (Z*(Z-1)/A)*UC
        d = c*HB2M*2/h**2 + Vmf; e = -c*HB2M/h**2*np.ones(NG-1)
        w, v = eigh_tridiagonal(d, e, select='i', select_range=(0, 0))
        un = np.abs(v[:, 0]); un /= np.sqrt(np.sum(un*un)*h)
        u = np.sqrt(0.5*un**2 + 0.5*u**2); u /= np.sqrt(np.sum(u*u)*h)
        rho = (u/r)**2/(4*np.pi)
        UN = -ga*yuk_pot(rho, a) + gr*yuk_pot(rho, b); UC = E2*coul_pot(rho)
        du = np.diff(np.concatenate([[0], u, [0]]))/h
        T = HB2M*np.sum(du*du)*h                              # int |grad phi|^2 = int u'^2 (s-wave)
        VN = 0.5*A*(A-1)*np.sum(rho*UN*4*np.pi*r*r)*h
        VC = 0.5*Z*(Z-1)*np.sum(rho*UC*4*np.pi*r*r)*h
        E = A*c*T + VN + VC
        if abs(E-Eold) < tol and k > 20: break
        Eold = E
    r2 = np.sum(u*u*r*r)*h
    rm = np.sqrt(c*r2)                                         # point-nucleon rms about the CM
    return dict(E=E, T=A*c*T, VN=VN, VC=VC, rm=rm, eps=w[0], it=k)

def exact_d(ga, a, gr, b):
    """exact deuteron (relative s-wave, reduced mass m/2) with the same V, for checking the Hartree error."""
    V = -ga*np.exp(-r/a)/r + gr*np.exp(-r/b)/r
    d = 2*HB2M*2/h**2 + V; e = -2*HB2M/h**2*np.ones(NG-1)
    w, v = eigh_tridiagonal(d, e, select='i', select_range=(0, 0)); u = v[:, 0]/np.sqrt(np.sum(v[:, 0]**2)*h)
    return w[0], 0.5*np.sqrt(np.sum(u*u*r*r)*h)                # E, point-nucleon rms = half the n-p rms distance
