"""RealQCD test on heavy quarks: mesons (Q Qbar) and baryons (QQQ) with the Cornell potential, exact against RealQM forms.
Pair potential c*(-kappa/r + sigma r), c = 1 (meson), 1/2 (quark pair in a baryon: colour factor). GeV units, hbar=c=1.
Parameters from charmonium (Barnes, Godfrey, Swanson 2005): alpha_s 0.5461, sigma 0.1425 GeV^2, m_c 1.4794 GeV.
 exact : relative motion on a radial grid (meson); symmetrised correlated Gaussians (baryon, variational)
 hom   : all quarks share one orbital (allowed by colour), mean field without self-interaction, radial
 split : one quark per domain (half-spaces; 120-degree sectors) with free (Neumann) walls, mean field, 3D grid
 cm    : centre-of-mass kinetic energy removed, T -> (1-1/N) T, before variation
usage: python3 tools/realqcd_heavy.py [n] [L]     (3D grid points per side, half box in 1/GeV)
"""
import sys, numpy as np
from scipy.linalg import eigh_tridiagonal, eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lobpcg, eigsh
from scipy.optimize import brentq
KAP, SIG, MC = 4/3*0.5461, 0.1425, 1.4794

def meson(m, k=1, h=0.004, R=30.0):
    r = h*np.arange(1, int(R/h)); d = 2/(m*h*h) + (-KAP/r + SIG*r); e = -np.ones(len(r)-1)/(m*h*h)
    w, v = eigh_tridiagonal(d, e, select='i', select_range=(0, k-1)); u = v[:, 0]
    return w, np.sqrt(np.sum(u*u*r*r)/np.sum(u*u))/2          # energies, rms radius of a quark about the c.m.

def baryon(m, nb=40, seed=1):
    rng = np.random.default_rng(seed); Lam = np.diag([2/m, 1.5/m])      # x = r1-r2, y = r3-(r1+r2)/2
    P12 = np.diag([-1., 1.]); P23 = np.array([[.5, 1.], [.75, -.5]])  # x'=r1-r3, y'=r2-(r1+r3)/2
    G = [np.eye(2)]
    while len(G) < 6:
        for a in list(G):
            for p in (P12, P23):
                q = a @ p
                if not any(np.allclose(q, z) for z in G): G.append(q)
    w3 = [np.array([1., 0.]), np.array([.5, 1.]), np.array([.5, -1.])]       # r1-r2, r1-r3 up to sign, r2-r3
    def el(A, B):
        S = H = R2 = 0
        for g in G:
            Bg = g.T @ B @ g; C = np.linalg.inv(A + Bg); s = np.linalg.det(C)**1.5
            t = 1.5*np.trace(Lam @ A @ C @ Bg); v = 0
            for w in w3:
                c = w @ C @ w; v += 0.5*(-KAP*np.sqrt(2/(np.pi*c)) + SIG*2*np.sqrt(2*c/np.pi))
            S += s; H += s*(t + v); R2 += s*3*(C[0, 0]/2 + 2/3*C[1, 1])/3    # mean square radius per quark about the c.m.
        return S, H, R2
    A = []
    for i in range(nb):
        b = np.exp(rng.uniform(np.log(.3), np.log(6), 2)); th = rng.uniform(0, np.pi); c, s = np.cos(th), np.sin(th)
        U = np.array([[c, s], [-s, c]]); D = np.diag([1, np.sqrt(4/3)]); A.append(D @ U @ np.diag(1/b**2) @ U.T @ D)
    M = np.array([[el(a, b) for b in A] for a in A]); S, H, R2 = (0.5*(M[..., i] + M[..., i].T) for i in range(3))
    d = 1/np.sqrt(np.diag(S)); S, H, R2 = (x*d[:, None]*d[None] for x in (S, H, R2))
    w, U = np.linalg.eigh(S); keep = w > 1e-10; X = U[:, keep]/np.sqrt(w[keep]); e, c = np.linalg.eigh(X.T @ H @ X); c = X @ c[:, 0]
    return e[0], np.sqrt(c @ R2 @ c)

def hom(m, N, c, cm, h=0.01, R=20.0):
    r = h*np.arange(1, int(R/h)); f = (1 - 1/N) if cm else 1.0; u = r*np.exp(-r); u /= np.sqrt(h*np.sum(u*u)); E0 = 0
    for it in range(500):
        q = u*u*h; Q = np.cumsum(q); Q2 = np.cumsum(q*r*r); o1 = np.sum(q/r) - np.cumsum(q/r); o = np.sum(q*r) - np.cumsum(q*r)
        V = c*(-KAP*(Q/r + o1) + SIG*(Q*r + Q2/(3*r) + o + r*r/3*o1))
        w, v = eigh_tridiagonal(f/(m*h*h) + (N-1)*V, -f/(2*m*h*h)*np.ones(len(r)-1), select='i', select_range=(0, 0))
        un = np.abs(v[:, 0])/np.sqrt(h); J = np.sum(q*V); T = w[0] - (N-1)*np.sum(un*un*h*V)
        E = N*(w[0] - (N-1)*np.sum(un*un*h*V)) + N*(N-1)/2*J
        u = np.sqrt(0.5*u*u + 0.5*un*un)
        if abs(E - E0) < 1e-10: break
        E0 = E
    return E, np.sqrt(np.sum(u*u*r*r)*h)

def split(m, N, c, cm, n=48, L=8.0):
    h = 2*L/n; x = -L + h*(np.arange(n) + .5); X, Y, Z = np.meshgrid(x, x, x, indexing='ij'); f = (1 - 1/N) if cm else 1.0
    lab = np.floor(((np.arctan2(Y, X) + 1e-9) % (2*np.pi))/(2*np.pi/N)).astype(int)
    k = h*np.minimum(np.arange(2*n), 2*n - np.arange(2*n)); r = np.sqrt(k[:, None, None]**2 + k[None, :, None]**2 + k[None, None, :]**2)
    r0 = r.copy(); r0[0, 0, 0] = 1; K = c*(-KAP/r0 + SIG*r); K[0, 0, 0] = c*(-KAP*2.3801/h + SIG*0.4803*h); K = np.fft.rfftn(K)
    pot = lambda q: np.fft.irfftn(K*np.fft.rfftn(q, (2*n,)*3), (2*n,)*3)[:n, :n, :n]
    dom = []; idx = np.arange(n**3).reshape(n, n, n)
    for d in range(N):
        cells = idx[lab == d]; loc = -np.ones(n**3, int); loc[cells] = np.arange(len(cells)); I = []; J = []
        for ax in range(3):
            a = np.take(idx, range(n-1), ax).ravel(); b = np.take(idx, range(1, n), ax).ravel(); ok = (loc[a] >= 0) & (loc[b] >= 0)
            I.append(loc[a[ok]]); J.append(loc[b[ok]])
        I = np.concatenate(I); J = np.concatenate(J); o = np.ones(len(I)); nn = len(cells)
        A = coo_matrix((np.r_[o, o, -o, -o], (np.r_[I, J, I, J], np.r_[I, J, J, I])), (nn, nn)).tocsr()*(f/(2*m*h*h))
        p = np.exp(-(X.ravel()[cells]**2 + Y.ravel()[cells]**2 + Z.ravel()[cells]**2)/8); dom.append([cells, A, p/np.linalg.norm(p)])
    from scipy.sparse import diags
    E0 = 0; q = np.zeros((N, n**3))
    for d in range(N): q[d][dom[d][0]] = dom[d][2]**2
    for it in range(120):
        V = [pot(q[d].reshape(n, n, n)).ravel() for d in range(N)]; T = []
        qn = np.zeros_like(q)
        for d in range(N):
            cells, A, p = dom[d]; U = sum(V[e] for e in range(N) if e != d)[cells]
            w, v = eigsh(A + diags(U), k=1, which='SA', v0=p, tol=1e-7); p = np.abs(v[:, 0]); dom[d][2] = p; qn[d][cells] = p*p
        q = 0.5*q + 0.5*qn
        P = [np.sqrt(q[d][dom[d][0]]) for d in range(N)]; T = sum(P[d] @ (dom[d][1] @ P[d]) for d in range(N))
        V = [pot(q[d].reshape(n, n, n)).ravel() for d in range(N)]; Jp = sum(q[d] @ V[e] for d in range(N) for e in range(d))
        E = T + Jp
        if abs(E - E0) < 1e-6: break
        E0 = E
    R2 = (X**2 + Y**2 + Z**2).ravel(); return E, np.sqrt(q.sum(0) @ R2/N)

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 48; L = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    mb = brentq(lambda m: 2*m + meson(m)[0][0] - 9.4449, 4, 6); print('m_b from the 1S bottomonium average: %.4f' % mb)
    for q, m in (('c', MC), ('b', mb)):
        w, r = meson(m, 3); print('%s meson exact 1S 2S 3S E %s  M %s  r_q %.3f' % (q, np.round(w, 4), np.round(2*m + w, 4), r))
        for nb, sd in ((30, 1), (60, 2), (90, 3)): e, r = baryon(m, nb, sd); print('%s baryon exact nb %d E %.5f M %.4f r_q %.3f' % (q, nb, e, 3*m + e, r), flush=True)
        for N, c, nm in ((2, 1., 'meson'), (3, .5, 'baryon')):
            for cm in (0, 1):
                e, r = hom(m, N, c, cm); print('%s %s hom   cm%d E %.4f M %.4f r_q %.3f' % (q, nm, cm, e, N*m + e, r), flush=True)
                LL = L if q == 'c' else L*0.6
                e, r = split(m, N, c, cm, n, LL); print('%s %s split cm%d E %.4f M %.4f r_q %.3f  (n %d L %.1f)' % (q, nm, cm, e, N*m + e, r, n, LL), flush=True)
