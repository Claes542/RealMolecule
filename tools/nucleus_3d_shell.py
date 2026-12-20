"""3D RealNucleus with the NODE PAULI RULE (2026-12-19). Optional density term C/(al+2) int n^(al+2) (Skyrme-type t3).
 Up to four nucleons of different kinds (p up/down, n up/down)
share one real orbital; a fifth nucleon of a kind already present must take an orbital with a NODE. Orbitals have definite
parity in x, y, z (s = +++, px = -++, py = +-+, pz = ++-), solved on ONE OCTANT: a mirror face is Neumann (ghost = u) for an
even direction, face-Dirichlet (ghost = -u, the node on the face) for an odd one; the outer box faces are Dirichlet.
  Be-8 = s4 pz4,  C-12 = s4 px4 py4,  O-16 = s4 px4 py4 pz4,  He-4 = s4.
Densities mirrored to the full grid; Yukawa (-ga e^{-r/a}/r + gr e^{-r/b}/r, all pairs) and Coulomb (protons) by zero-padded FFT
convolution with cell-averaged centre (as nucleus_3d_yukawa.py). Hartree pair counting: n(n-1)/2 within an orbital,
n_k n_j between orbitals; kinetic with the centre-of-mass factor 1-1/A. Units MeV, fm."""
import numpy as np, scipy.sparse as sp, sys, time
from scipy.sparse.linalg import eigsh
HB2M = 20.7355; E2 = 1.439965
PAR = {'s': (1, 1, 1), 'px': (-1, 1, 1), 'py': (1, -1, 1), 'pz': (1, 1, -1)}

def kernel(f, M, h, sub=6):
    i = np.arange(2*M); i = np.where(i < M, i, i - 2*M)*h
    X, Y, Z = np.meshgrid(i, i, i, indexing='ij'); r = np.sqrt(X*X + Y*Y + Z*Z)
    K = np.zeros_like(r); m = r > 0; K[m] = f(r[m])
    s = (np.arange(sub) + 0.5)/sub - 0.5; S = np.meshgrid(s, s, s, indexing='ij')
    K[0, 0, 0] = np.mean(f(h*np.sqrt(S[0]**2 + S[1]**2 + S[2]**2))); return np.fft.rfftn(K)

def full(o):            # octant (N^3, cells at (i+1/2)h) -> full (2N)^3, mirror images
    a = np.concatenate([o[::-1], o], 0); a = np.concatenate([a[:, ::-1], a], 1); return np.concatenate([a[:, :, ::-1], a], 2)

def conv(Kf, rho_full, M, h, N):
    P = np.zeros((2*M,)*3); P[:M, :M, :M] = rho_full
    U = np.fft.irfftn(np.fft.rfftn(P)*Kf, s=P.shape)[:M, :M, :M]*h**3
    return U[N:, N:, N:]                                         # back to the octant

def lap_octant(N, h, par):
    """-Delta on the octant; at the mirror face of axis d (index 0) ghost = par[d]*u; at the outer face ghost = 0."""
    idx = np.arange(N**3).reshape(N, N, N); diag = np.zeros(N**3); rows, cols = [], []
    for d in range(3):
        for sgn in (1, -1):
            sl_in = [slice(None)]*3; sl_nb = [slice(None)]*3
            if sgn == 1: sl_in[d] = slice(0, N-1); sl_nb[d] = slice(1, N)
            else: sl_in[d] = slice(1, N); sl_nb[d] = slice(0, N-1)
            a = idx[tuple(sl_in)].ravel(); b = idx[tuple(sl_nb)].ravel()
            diag[a] += 1; rows.append(a); cols.append(b)
            edge = [slice(None)]*3; edge[d] = N-1 if sgn == 1 else 0; e = idx[tuple(edge)].ravel()
            if sgn == 1: diag[e] += 1                            # outer box face: Dirichlet (ghost 0)
            else: diag[e] += 1 - par[d]                          # mirror face: even -> 0, odd -> 2 (face node)
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    return (sp.csr_matrix((-np.ones(len(rows)), (rows, cols)), shape=(N**3,)*2) + sp.diags(diag))/h**2

def solve(orbs, ga=121.3, a=1.4, gr=239.0, b=0.45, L=16.0, N=24, it=300, tol=1e-6, mix=0.5, verbose=False, C=0.0, al=1/3, w=1.0):
    """orbs: list of orbital names from PAR; each holds 4 nucleons (2 p, 2 n). L = full box edge, N = cells per octant edge.
    w (2026-12-20, MAJORANA RULE): the nuclear (Yukawa) interaction between nucleons in DIFFERENT orbitals is scaled by w; within
    one orbital (a shared domain, even relative motion) it is full. w = 1 is the plain node rule; w = 1/2 keeps the even half of
    a pair in two orthogonal orbitals (Serber force, its exchange integral left out as in RealQM); Coulomb is never scaled."""
    h = L/(2*N); M = 2*N; A = 4*len(orbs); c = 1 - 1/A
    x = (np.arange(N) + 0.5)*h; X, Y, Z = np.meshgrid(x, x, x, indexing='ij'); r2 = X*X + Y*Y + Z*Z
    Ka = kernel(lambda r: np.exp(-r/a)/r, M, h); Kb = kernel(lambda r: np.exp(-r/b)/r, M, h); Kc = kernel(lambda r: 1/r, M, h)
    H0 = [c*HB2M*lap_octant(N, h, PAR[o]) for o in orbs]
    phi = []
    for o in orbs:
        p = PAR[o]; g = np.exp(-r2/3.0)*np.where(p[0] < 0, X, 1)*np.where(p[1] < 0, Y, 1)*np.where(p[2] < 0, Z, 1)
        phi.append(g/np.sqrt(8*(g*g).sum()*h**3))                   # normalised over the full space (8 octants)
    nk = [4]*len(orbs); zk = [2]*len(orbs); K = len(orbs); Eold = 0
    for itn in range(it):
        rho = [p*p for p in phi]; rf = [full(r) for r in rho]
        UN = [-ga*conv(Ka, f, M, h, N) + (gr*conv(Kb, f, M, h, N) if gr else 0) for f in rf]; UC = [E2*conv(Kc, f, M, h, N) for f in rf]
        T = sum(nk[k]*8*(phi[k].ravel() @ (H0[k] @ phi[k].ravel()))*h**3 for k in range(K))
        En = Ec = 0.0
        for k in range(K):
            for j in range(k, K):
                pn = nk[k]*(nk[k]-1)/2 if j == k else nk[k]*nk[j]; pc = zk[k]*(zk[k]-1)/2 if j == k else zk[k]*zk[j]
                En += (1.0 if j == k else w)*pn*8*(rho[k]*UN[j]).sum()*h**3; Ec += pc*8*(rho[k]*UC[j]).sum()*h**3
        nt = sum(nk[k]*rho[k] for k in range(K)); Ed = 8*C/(al + 2)*(nt**(al + 2)).sum()*h**3   # density term C/(a+2) int n^(a+2)
        E = T + En + Ec + Ed
        if verbose: print(itn, round(E, 4), flush=True)
        if abs(E - Eold) < tol and itn > 5: break
        Eold = E; new = []; eps = []
        for k in range(K):
            V = sum((nk[j] - (j == k))*(1.0 if j == k else w)*UN[j] for j in range(K)) + (zk[k]/nk[k])*sum((zk[j] - (j == k))*UC[j] for j in range(K)) + C*nt**(al + 1)
            e, v = eigsh(H0[k] + sp.diags(V.ravel()), k=1, which='SA', v0=phi[k].ravel(), tol=1e-9)
            u = np.abs(v[:, 0]).reshape(N, N, N); new.append(u/np.sqrt(8*(u*u).sum()*h**3)); eps.append(e[0])
        phi = [np.sqrt(mix*u*u + (1-mix)*p*p) for u, p in zip(new, phi)]
        phi = [p/np.sqrt(8*(p*p).sum()*h**3) for p in phi]
    rho_t = sum(nk[k]*phi[k]**2 for k in range(K))
    rm = np.sqrt(c*8*(rho_t*r2).sum()*h**3/A)
    return dict(E=E, T=T, En=En, Ec=Ec, Ed=Ed, rm=rm, eps=eps, it=itn, h=h)

if __name__ == '__main__':
    L = float(sys.argv[1]) if len(sys.argv) > 1 else 16.0
    for N in [int(v) for v in sys.argv[2:]] or [24]:
        t = time.time(); al = solve(['s'], L=L, N=N)
        out = ['N=%d h=%.3f L=%g  alpha E=%.3f rm=%.3f' % (N, al['h'], L, al['E'], al['rm'])]
        for nm, orbs, n, exp in [('Be-8', ['s', 'pz'], 2, 0.092), ('C-12', ['s', 'px', 'py'], 3, -7.275), ('O-16', ['s', 'px', 'py', 'pz'], 4, -14.437)]:
            s = solve(orbs, L=L, N=N)
            out.append('   %-5s E=%9.3f  E-%dEa=%8.3f (exp %+.2f)  rm=%.3f  T=%.1f En=%.1f Ec=%.2f eps=%s it=%d' % (
                nm, s['E'], n, s['E'] - n*al['E'], exp, s['rm'], s['T'], s['En'], s['Ec'], np.round(s['eps'], 2), s['it']))
        print('\n'.join(out) + '  (%.0f s)' % (time.time() - t), flush=True)
