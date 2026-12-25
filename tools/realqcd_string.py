"""Classical confinement as a convex free-boundary problem: static energy V(R) of charges +Q, -Q in a medium that carries no
flux below a threshold field k (relaxed bag model). Energy density U(D) = k|D| for |D|<k, D^2/2 + k^2/2 beyond (convex hull
of 'zero without field, D^2/2 + B with field', B = k^2/2). Dual: minimise int 0.5(|grad phi|^2 - k^2)_+ - rho phi.
Axisymmetric finite volumes, ADMM. GeV units. Q^2/4pi = kappa and Q k = sigma of the Cornell potential.
usage: python3 tools/realqcd_string.py [h]
"""
import sys, numpy as np
from scipy.sparse import coo_matrix, diags, csr_matrix
from scipy.sparse.linalg import splu
from scipy.special import erf
KAP, SIG = 4/3*0.5461, 0.1425; Q = np.sqrt(4*np.pi*KAP); K = SIG/Q; W = 0.5     # W: Gaussian width of the charges
def run(R, h, Rm=12.0, Zm=10.0, its=3000, k=K, tol=1e-6):
    nr = int(round(Rm/h)); nz = int(round(2*(Zm + R/2)/h)); r = np.arange(nr+1)*h; z = -(Zm + R/2) + np.arange(nz+1)*h
    idx = np.arange((nr+1)*(nz+1)).reshape(nr+1, nz+1)                      # P1 nodes; Q1 cells with one gradient at the centre
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(); nc = len(a); I = np.arange(nc)
    rc = np.repeat(r[:-1] + h/2, nz); vol = 2*np.pi*rc*h*h; s = np.ones(nc)/(2*h)
    # two triangles per cell: gradients exact on each, no hourglass mode
    t1 = (a, b, c); rows = []; o = np.ones(nc)/h
    Gr = coo_matrix((np.r_[-o, o, -o, o], (np.r_[I, I, I+nc, I+nc], np.r_[a, b, c, d])), (2*nc, idx.size)).tocsr()
    Gz = coo_matrix((np.r_[-o, o, -o, o], (np.r_[I, I, I+nc, I+nc], np.r_[a, c, b, d])), (2*nc, idx.size)).tocsr()
    v = np.r_[vol, vol]/2; RR, ZZ = np.meshgrid(r, z, indexing='ij')
    wn = np.zeros(idx.size); [np.add.at(wn, q, vol/4) for q in (a, b, c, d)]
    g = lambda z0: np.exp(-(RR**2 + (ZZ - z0)**2)/(2*W*W)).ravel()
    f1, f2 = g(R/2)*wn, g(-R/2)*wn; f = Q*(f1/f1.sum() - f2/f2.sum())
    A = (Gr.T @ diags(v) @ Gr + Gz.T @ diags(v) @ Gz).tolil(); A[0, 0] += 1.0; lu = splu(A.tocsc())
    phi = lu.solve(f); pr, pz = Gr @ phi, Gz @ phi; lr = np.zeros(2*nc); lz = np.zeros(2*nc); rho = 1.0; E0 = 0
    for it in range(its):
        phi = lu.solve(f/rho + Gr.T @ (v*(pr - lr)) + Gz.T @ (v*(pz - lz))); gr, gz = Gr @ phi, Gz @ phi
        qr, qz = gr + lr, gz + lz; q = np.hypot(qr, qz) + 1e-300; m = np.where(q <= k, q, np.maximum(k, rho*q/(1 + rho)))
        pr, pz = qr*m/q, qz*m/q; lr, lz = qr - pr, qz - pz                    # rho*l = D (flux)
        if it % 50 == 49:
            D = rho*np.hypot(lr, lz); Ep = np.sum(v*np.where(D < k, k*D, D*D/2 + k*k/2)); g2 = gr*gr + gz*gz
            Ed = f @ phi - np.sum(v*0.5*np.maximum(g2 - k*k, 0))
            if abs(Ep - Ed) < tol*abs(Ep)*10 and abs(Ep - E0) < tol*abs(Ep): break
            E0 = Ep
    D = D.reshape(2, nr, nz).mean(0); mid = nz//2; A_half = np.sum((D[:, mid] > k/2)*2*np.pi*(r[:-1] + h/2)*h)
    return Ep, Ed, D, np.sqrt(A_half/np.pi), it, r, z
if __name__ == '__main__':
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
    print('Q %.4f k %.5f GeV^2  B^(1/4) %.1f MeV  tube radius sqrt(Q/(pi k)) %.3f /GeV = %.3f fm' % (Q, K, 1e3*(K*K/2)**.25, np.sqrt(Q/np.pi/K), .19733*np.sqrt(Q/np.pi/K)))
    out = []
    for R in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20):
        Ep, Ed, D, rt, it, r, z = run(float(R), h); C = -KAP*erf(R/(2*W))/R + SIG*R
        out.append((R, Ep, Ed, C, rt)); print('R %4.1f primal %.5f dual %.5f its %d | Cornell (smeared) %.5f | tube radius at midplane %.2f' % (R, Ep, Ed, it, C, rt), flush=True)
        np.savez(sys.argv[sys.argv.index('--save')+1] + '/rqcd_%d.npz' % R, D=D, r=r, z=z) if '--save' in sys.argv else None
