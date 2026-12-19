"""3D RealQM light-nucleus solver with a Yukawa nucleon force (RealNucleus II, 2026-12-18). Units MeV, fm.
Domains = disjoint grid regions fixed by symmetry (one shared domain, midplane 2-split, tetrahedral 4-split, ...).
Each domain k holds n_k nucleons (Z_k protons) in one shared orbital (n_k<=2: 1 or 2hom; 4hom only as a control).
Kinetic: 7-point Laplacian with NO links across domain walls (free / Neumann walls), Dirichlet at the box edge,
times c = 1-1/A (centre-of-mass correction, as in the 1D model).
Pair force between ALL nucleons V = -ga e^{-r/a}/r + gr e^{-r/b}/r; Coulomb e^2/r between protons.
Optional nucleon-volume cap (2026-12-19): E_cap = K/2 int max(n-n0,0)^2, n = total nucleon density (needs mix ~300/K).
Pairs within a domain n(n-1)/2, between domains n_k n_j (i!=j rule). Potentials by zero-padded FFT convolution."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
HB2M = 20.7355; E2 = 1.439965

def grid(L, N):
    h = L/N; x = (np.arange(N) + 0.5)*h - L/2          # cell-centred: no node on the symmetry planes through 0
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij'); return h, X, Y, Z

def kernel(f, N, h, sub=6):
    """f(r) sampled on the (2N)^3 padded grid, centre cell = average of f over the cell (handles 1/r)."""
    i = np.arange(2*N); i = np.where(i < N, i, i - 2*N)*h
    X, Y, Z = np.meshgrid(i, i, i, indexing='ij'); r = np.sqrt(X*X + Y*Y + Z*Z)
    K = np.zeros_like(r); m = r > 0; K[m] = f(r[m])
    s = (np.arange(sub) + 0.5)/sub - 0.5; S = np.meshgrid(s, s, s, indexing='ij')
    K[0, 0, 0] = np.mean(f(h*np.sqrt(S[0]**2 + S[1]**2 + S[2]**2))); return np.fft.rfftn(K)

def conv(Kf, rho, N, h):
    P = np.zeros((2*N,)*3); P[:N, :N, :N] = rho
    return np.fft.irfftn(np.fft.rfftn(P)*Kf, s=P.shape)[:N, :N, :N]*h**3

def laplacian(mask, h, dirichlet_walls=False):
    """-Delta on the cells of mask; links to other domains dropped (Neumann), links out of the box Dirichlet."""
    N = mask.shape[0]; idx = -np.ones(mask.shape, int); idx[mask] = np.arange(mask.sum())
    rows, cols, vals = [], [], []; diag = np.zeros(mask.sum())
    for ax in range(3):
        for sgn in (1, -1):
            nb = np.roll(idx, -sgn, axis=ax); edge = np.zeros(mask.shape, bool)
            sl = [slice(None)]*3; sl[ax] = (N-1) if sgn == 1 else 0; edge[tuple(sl)] = True
            inside = mask & ~edge & (nb >= 0)                     # neighbour in the same domain
            diag[idx[inside]] += 1; rows.append(idx[inside]); cols.append(nb[inside])
            diag[idx[mask & edge]] += 1                            # box edge: Dirichlet (ghost = 0)
            if dirichlet_walls: diag[idx[mask & ~edge & (nb < 0)]] += 2   # other domain: Dirichlet at the cell FACE (ghost = -u), 2nd order
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    A = sp.csr_matrix((-np.ones(len(rows)), (rows, cols)), shape=(mask.sum(),)*2) + sp.diags(diag)
    return A/h**2

def wallfaces(mask):
    """number of faces of each cell of mask that touch ANOTHER domain (not the box edge)."""
    N = mask.shape[0]; cnt = np.zeros(mask.shape, int)
    for ax in range(3):
        for sgn in (1, -1):
            nb = np.roll(mask, -sgn, axis=ax); edge = np.zeros(mask.shape, bool)
            sl = [slice(None)]*3; sl[ax] = (N-1) if sgn == 1 else 0; edge[tuple(sl)] = True
            cnt += (mask & ~edge & ~nb)
    return cnt[mask]

def domains(kind, X, Y, Z):
    if kind == 'one': return [np.ones(X.shape, bool)]
    if kind == 'plane': return [Z > 0, Z <= 0]
    if kind == 'tetra':
        d = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/np.sqrt(3)
        lab = np.argmax(np.stack([d[i, 0]*X + d[i, 1]*Y + d[i, 2]*Z for i in range(4)]), axis=0)
        return [lab == i for i in range(4)]
    raise ValueError(kind)

def solve(kind, nk, zk, ga, a=1.4, gr=0.0, b=0.45, L=14.0, N=48, it=200, tol=1e-7, mix=0.5, verbose=False, cm=True, dw=False, robin=False, K=0.0, n0=1.0):
    h, X, Y, Z = grid(L, N); D = domains(kind, X, Y, Z); M = len(D); A = sum(nk); c = (1 - 1/A) if cm else 1.0
    Ka = kernel(lambda r: np.exp(-r/a)/r, N, h); Kb = kernel(lambda r: np.exp(-r/b)/r, N, h) if gr else None
    Kc = kernel(lambda r: 1/r, N, h)
    Hk = [c*HB2M*laplacian(m, h, dw) for m in D]
    WF = [wallfaces(m) for m in D] if robin else None   # soft Pauli wall: du/dn = -beta u, beta = sqrt(max(V-eps,0)/(c hb2m))
    epsk = [None]*len(D); Rk = [np.zeros(m.sum()) for m in D]   # Robin wall diagonal (enters T as the wall term)
    r2 = X*X + Y*Y + Z*Z; phi = []
    for m in D:                                                    # start: Gaussian pushed into each domain
        g = np.zeros(X.shape); cx = np.array([X[m].mean(), Y[m].mean(), Z[m].mean()])*0.5
        g[m] = np.exp(-((X[m]-cx[0])**2 + (Y[m]-cx[1])**2 + (Z[m]-cx[2])**2)/2.0); phi.append(g/np.sqrt((g*g).sum()*h**3))
    Eold = 0
    for itn in range(it):
        rho = [p*p for p in phi]
        UN = [-ga*conv(Ka, r, N, h) + (gr*conv(Kb, r, N, h) if gr else 0) for r in rho]
        UC = [E2*conv(Kc, r, N, h) for r in rho]
        T = sum(nk[k]*(phi[k][D[k]] @ (Hk[k] @ phi[k][D[k]]) + Rk[k] @ phi[k][D[k]]**2)*h**3 for k in range(M))
        En = 0; Ec = 0
        for k in range(M):
            for j in range(M):
                pn = nk[k]*(nk[k]-1)/2 if j == k else (nk[k]*nk[j] if j > k else 0)
                pc = zk[k]*(zk[k]-1)/2 if j == k else (zk[k]*zk[j] if j > k else 0)
                if pn: En += pn*(rho[k]*UN[j]).sum()*h**3
                if pc: Ec += pc*(rho[k]*UC[j]).sum()*h**3
        ntot = sum(nk[k]*rho[k] for k in range(M)); over = np.maximum(ntot - n0, 0) if K else 0*ntot
        Ecap = 0.5*K*(over*over).sum()*h**3                                 # nucleon-volume cap: K/2 int max(n-n0,0)^2
        E = T + En + Ec + Ecap
        if verbose: print(itn, E, T, En, Ec, flush=True)
        if abs(E - Eold) < tol and itn > 5: break
        Eold = E; new = []; eps = []
        for k in range(M):
            V = sum((nk[j] - (j == k))*UN[j] for j in range(M)) + K*over
            if zk[k]: V = V + (zk[k]/nk[k])*sum((zk[j]*(nk[j]-1)/nk[j] if j == k else zk[j])*UC[j] for j in range(M))
            H = Hk[k] + sp.diags(V[D[k]])
            if robin and epsk[k] is not None:
                beta = np.sqrt(np.maximum(V[D[k]] - epsk[k], 0)/(c*HB2M))
                Rk[k] = c*HB2M*WF[k]*(beta*h/(1 + 0.5*beta*h))/h**2   # face Robin: 0 = Neumann, beta->inf = face Dirichlet
                H = H + sp.diags(Rk[k])
            e, v = eigsh(H, k=1, which='SA', v0=phi[k][D[k]], tol=1e-9)
            u = np.zeros(X.shape); u[D[k]] = np.abs(v[:, 0]); u /= np.sqrt((u*u).sum()*h**3); new.append(u); eps.append(e[0]); epsk[k] = e[0]
        phi = [np.sqrt(mix*u*u + (1-mix)*p*p) for u, p in zip(new, phi)]
        phi = [p/np.sqrt((p*p).sum()*h**3) for p in phi]
    rho_t = sum(nk[k]*phi[k]**2 for k in range(M))
    rm = np.sqrt(c*(rho_t*r2).sum()*h**3/A)
    # density jump across walls: mean |log(rho_k/rho_j)| on adjacent cell pairs of different domains
    return dict(E=E, T=T, En=En, Ec=Ec, Ecap=Ecap, nmax=float(ntot.max()), rm=rm, eps=eps, it=itn, h=h, phi=phi)
