"""WHAT DO TWO ELECTRONS GAIN BY AVOIDING EACH OTHER, AND WHAT DOES IT COST? (2026-12-25)
Two electrons, singlet ground state, P = psi^2. At the EXACT density rho, compared with the shared independent pair P0 = rho(x1)rho(x2)/4:
   gain = V_ee[P0] - V_ee[P] = J/2 - V_ee            (J = 1/2 int int rho rho / r12)
   cost = T[P] - T[P0] = T - 1/8 int |grad rho|^2/rho  = mean of 1/2 |grad of the conditional amplitude|^2  (>= 0)
   net  = gain - cost = E[P0] - E[P]   (>= E_HF - E_exact, since rho is not the HF density)
He-like ions: Hylleraas functions (exact integrals, tools as hylleraas_he). H2: full CI (pyscf), basis ladder, He as control in the same basis.
usage: python3 avoidance_balance.py ions | h2 [basis] [R ...]"""
import sys, numpy as np
def hyl(Z, W, k):
    from decimal import Decimal as D, getcontext; from math import factorial; getcontext().prec = 45; k = D(str(k)); Z = D(str(Z))
    B = [(l, 2*m, n) for l in range(W+1) for m in range(W//2+1) for n in range(W+1) if l+2*m+n <= W]; N = len(B); pw = {}
    def I(a, b, c):
        if min(a, b, c) < 0: return D(0)
        if (a,b,c) not in pw: pw[a,b,c] = D(factorial(a+b+c+2)) / ((b+1)*(b+c+2)*(2*k)**(a+b+c+3))
        return pw[a,b,c]
    d = [([(f, -k)] + ([((f[0]-1, f[1], f[2]), D(f[0]))] if f[0] else []), [((f[0], f[1]-1, f[2]), D(f[1]))] if f[1] else [], [((f[0], f[1], f[2]-1), D(f[2]))] if f[2] else []) for f in B]
    Q = lambda A, C, w: sum((x*y*z*I(p[0]+q[0]+g[0], p[1]+q[1]+g[1], p[2]+q[2]+g[2]) for p, x in A for q, y in C for g, z in w), D(0))
    vol = [((2,0,1),1), ((0,2,1),-1)]; su = [((1,0,2),1), ((1,2,0),-1)]; tu = [((2,1,0),1), ((0,1,2),-1)]; vn = [((1,0,1),-4*Z)]; ve = [((2,0,0),1), ((0,2,0),-1)]
    S = [[None]*N for _ in B]; T = [[None]*N for _ in B]; U = [[None]*N for _ in B]; H = [[None]*N for _ in B]
    for i in range(N):
        for j in range(i+1):
            a, b = d[i], d[j]; o = [(B[i], D(1))], [(B[j], D(1))]; s = Q(*o, vol); u = Q(*o, ve)
            t = sum(Q(a[x], b[x], vol) for x in range(3)) + Q(a[0], b[2], su) + Q(a[2], b[0], su) + Q(a[1], b[2], tu) + Q(a[2], b[1], tu); h = t + u + Q(*o, vn)
            for M, v in ((S, s), (T, t), (U, u), (H, h)): M[i][j] = M[j][i] = v
    sh = -(Z*Z - D('0.625')*Z + D('0.1577')) - D('0.05'); A = [[H[i][j] - sh*S[i][j] for j in range(N)] for i in range(N)]; F = {}
    for p in range(N):
        for i in range(p+1, N):
            f = F[i,p] = A[i][p]/A[p][p]
            for j in range(p, N): A[i][j] -= f*A[p][j]
    x = [D(1)] + [D(0)]*(N-1); ex = lambda M, y: sum(y[i]*M[i][j]*y[j] for i in range(N) for j in range(N)); e0 = D(0)
    for it in range(80):
        y = [sum(S[i][j]*x[j] for j in range(N)) for i in range(N)]
        for i in range(N): y[i] -= sum((F[i,p]*y[p] for p in range(i)), D(0))
        for i in reversed(range(N)): y[i] = (y[i] - sum((A[i][j]*y[j] for j in range(i+1, N)), D(0)))/A[i][i]
        n = ex(S, y).sqrt(); x = [v/n for v in y]; e = ex(H, x)
        if abs(e-e0) < D('1e-14'): break
        e0 = e
    return float(e), float(ex(T, x)), float(ex(U, x)), B, [float(v) for v in x], float(k)
def ions():
    print('He-like ions (Ha)\n   Z      E          virial T/-E   gain     cost     net    cost/gain  | V_ee    rho norm')
    for Z in (1, 2, 3, 4, 6, 10):
        W = 7; e, T, U, B, c, k = min((hyl(Z, W, k) for k in ((.7, .85, 1.0, 1.15) if Z == 1 else [Z*f for f in (.95, 1.05, 1.15)])), key=lambda r: r[0])
        # density: rho(r1) = 2*(2 pi/r1) int r2 dr2 int_{|r1-r2|}^{r1+r2} u du psi^2 (psi normalised by the integral itself)
        L = (30. if Z == 1 else 14./Z*1.6); g, w = np.polynomial.legendre.leggauss(12); ed = L*np.linspace(0, 1, 61)**2
        r = np.concatenate([(b-a)/2*g+(a+b)/2 for a, b in zip(ed, ed[1:])]); wr = np.concatenate([(b-a)/2*w for a, b in zip(ed, ed[1:])]); gu, wu = np.polynomial.legendre.leggauss(24)
        f = np.zeros_like(r); df = np.zeros_like(r)   # f = int psi^2, df = d/dr1 at fixed cos(theta): use mu integration, u = sqrt(r1^2+r2^2-2 r1 r2 mu)
        gm, wm = np.polynomial.legendre.leggauss(80)
        # map mu -> u for smoothness: u du = r1 r2 dmu; derivative by psi_r1 + psi_u du/dr1
        for i, r1 in enumerate(r):
            lo = np.abs(r1-r)[:, None]; hi = (r1+r)[:, None]; u = (hi-lo)/2*gu[None]+(hi+lo)/2; wt = wr[:, None]*r[:, None]**2*(hi-lo)/2*wu[None]*u/(r1*r[:, None]); r2 = r[:, None]
            s = r1+r2; t = r1-r2; ex = np.exp(-k*s); p = ps = pt = pu = 0.
            for a, (l, m, n) in zip(c, B):
                p = p+a*s**l*t**m*u**n; ps = ps+(a*l*s**(l-1)*t**m*u**n if l else 0); pt = pt+(a*m*s**l*t**(m-1)*u**n if m else 0); pu = pu+(a*n*s**l*t**m*u**(n-1) if n else 0)
            cs = (r1*r1+u*u-r2*r2)/(2*r1*u); dp = ps-k*p+pt+pu*cs; f[i] = (wt*(p*ex)**2).sum(); df[i] = (wt*2*p*dp*ex**2).sum()
        nrm = (4*np.pi*wr*r*r*f).sum(); rho = 2*f/nrm; dr = 2*df/nrm; Tw = (4*np.pi*wr*r*r*dr**2/rho/8)[rho > 1e-14*rho.max()].sum()
        q = np.cumsum(4*np.pi*wr*r*r*rho); q = q-2*np.pi*wr*r*r*rho; J = (4*np.pi*wr*r*rho*q).sum()   # J = 1/2 int int rho rho/r12 = int rho(r) q(<r)/r
        gain = J/2-U; cost = T-Tw; print(f'  {Z:2d}  {e:.7f}  {T/-e:.6f}   {gain:.5f}  {cost:.5f}  {gain-cost:.5f}  {cost/gain:.4f}   | {U:.5f}  {(4*np.pi*wr*r*r*rho).sum():.6f}', flush=True)
def mol(atom, basis):
    from pyscf import gto, scf, fci, ao2mo, dft
    m = gto.M(atom=atom, basis=basis, unit='bohr', verbose=0); mf = scf.RHF(m).run(conv_tol=1e-11); C = mf.mo_coeff; n = C.shape[1]
    h1 = C.T@mf.get_hcore()@C; er = ao2mo.kernel(m, C); s = fci.direct_spin0.FCI(m); s.conv_tol = 1e-11; s.max_cycle = 200; e, v = s.kernel(h1, er, n, 2); e += m.energy_nuc()
    d = C@s.make_rdm1(v, n, 2)@C.T; T = np.einsum('ij,ji', m.intor('int1e_kin'), d); Vn = np.einsum('ij,ji', m.intor('int1e_nuc'), d); U = e-m.energy_nuc()-T-Vn; J = .5*np.einsum('ij,ji', mf.get_j(m, d), d)
    g = dft.gen_grid.Grids(m); g.atom_grid = (150, 770); g.prune = None; g.build(); Tw = 0
    for i in range(0, len(g.coords), 20000):
        r = dft.numint.eval_rho(m, dft.numint.eval_ao(m, g.coords[i:i+20000], deriv=1), d, xctype='GGA'); ok = r[0] > 1e-13; Tw += (g.weights[i:i+20000][ok]*(r[1:, ok]**2).sum(0)/r[0, ok]/8).sum()
    return e, mf.e_tot, J/2-U, T-Tw
def h2(basis, Rs):
    print(f'basis {basis} (Ha)\n   system      E exact     E-HF gap   gain     cost     net    cost/gain')
    for R in ['He'] + Rs:
        e, hf, ga, co = mol('He 0 0 0' if R == 'He' else f'H 0 0 {-R/2}; H 0 0 {R/2}', basis); print(f'  {"He" if R=="He" else "H2 R %.2f" % R:10s} {e:.6f}   {hf-e:.5f}   {ga:.5f}  {co:.5f}  {ga-co:.5f}  {co/ga:.4f}', flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'ions': ions()
    else: h2(sys.argv[2] if len(sys.argv) > 2 else 'aug-cc-pvtz', [float(x) for x in sys.argv[3:]] or [.7, 1., 1.4, 1.8, 2.2, 2.6, 3., 3.5, 4., 5., 6., 8.])
