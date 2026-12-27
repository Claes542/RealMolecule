"""A WALL THAT PAYS FOR ITS OWN THICKNESS (2026-12-27): midway between 2hom and 2split for He-like ions and H2, nothing fitted.
Start: 2hom (RHF) phi. Pair amplitude cos(t/2) phi phi - sin(t/2) phi g phi g, g = N tanh(z/a) odd about the symmetry plane, <g^2> = 1.
  E(t,a) = E_2hom + (1-cos t)/2 D(a) - sin t K(a),  K = (rho g/2|rho g/2),  D = <|grad g|^2> + (n(1-g^2)|n(1-g^2)), n = rho/2
a -> 0 is the sharp wall (K = its gain W, D -> infinity). t and a from the minimum of E. PASS MARK set in advance: within 0.005 Ha of exact.
Rows: A sharp-wall gain W with b = twice the gap to the lowest odd state (smooth bending), no minimisation over a;
      B thick wall at the fixed 2hom density;  C the same with phi and g both relaxed = GVB = CASSCF(2,2) (stdQM, for comparison);
      D walls in every direction of the next shell at once = CASSCF(2,5) (stdQM). usage: python3 wall_thickness_rule.py"""
import numpy as np
from pyscf import gto, scf, dft, mcscf
from numpy.polynomial.legendre import leggauss
def grid(a, s):   # spherical about the midpoint, nuclei at +-a on the axis, mu in (0,1); s = length scale
    ed = (list(a*(1-(1-np.linspace(0, 1, 13))**2)) + list(a+22*np.linspace(0, 1, 31)[1:]**2)) if a else list(20*s*np.linspace(0, 1, 40)**2)
    x, w = leggauss(10); r = np.concatenate([(b-c)/2*x+(b+c)/2 for c, b in zip(ed, ed[1:])]); wr = np.concatenate([(b-c)/2*w for c, b in zip(ed, ed[1:])])
    x, w = leggauss(12); me = np.concatenate([0.5*np.linspace(0, 1, 11)**2, 1-0.5*np.linspace(0, 1, 11)[::-1][1:]**2])
    return r, wr, np.concatenate([(b-c)/2*x+(b+c)/2 for c, b in zip(me, me[1:])]), np.concatenate([(b-c)/2*w for c, b in zip(me, me[1:])])
def coul(f, r, wr, mu, wm, par, L=80):   # (f|f), parity par
    lo, hi = np.log(np.minimum.outer(r, r)), np.log(np.maximum.outer(r, r)); p0, p1 = np.ones_like(mu), mu; s = 0
    for l in range(L+1):
        if l % 2 == par: c = (2*l+1)*(f*wm*p0).sum(1); q = wr*r*r*c; s += (4*np.pi/(2*l+1))**2*q@np.exp(l*lo-(l+1)*hi)@q
        p0, p1 = p1, ((2*l+3)*mu*p1-(l+1)*p0)/(l+2)
    return s
def ion(Z):
    b = [[l, [e, 1.]] for l, n, k in ((0, 18, 2.2), (1, 11, 2.2), (2, 6, 2.4)) for e in 0.06*Z*Z*k**np.arange(n)]; return gto.M(atom='He 0 0 0' if Z == 2 else {3: 'Li', 4: 'Be'}[Z]+' 0 0 0', charge=Z-2, basis={'He': b, 'Li': b, 'Be': b}, verbose=0)
S = [('He', 2, -2.903724), ('Li+', 3, -7.279913), ('Be2+', 4, -13.655566)] + [(f'H2 {R}', R, e) for R, e in ((1., -1.124540), (1.4, -1.174476), (2., -1.138133), (3., -1.057326), (4., -1.016390), (6., -1.000836))]
print(f'{"":8s}{"exact":>10s}{"2hom":>10s} | {"A":>8s}{"B":>8s}{"C":>8s}{"D":>8s}  error, Ha | B: thickness a, t/pi, g check | W   J check')
for nm, X, Ex in S:
    m = ion(X) if nm[0] != 'H' or nm == 'He' else gto.M(atom=f'H 0 0 {-X/2}; H 0 0 {X/2}', basis='aug-cc-pvqz', unit='bohr', verbose=0); R = 0 if m.natm == 1 else X
    mf = scf.RHF(m).run(conv_tol=1e-11); d = mf.make_rdm1(); r, wr, mu, wm = grid(R/2, 2/X if not R else 1)
    P = np.array([[q*np.sqrt(1-x*x), 0, q*x] for q in r for x in mu]); n = np.concatenate([dft.numint.eval_rho(m, dft.numint.eval_ao(m, P[i:i+20000]), d) for i in range(0, len(P), 20000)]).reshape(len(r), len(mu))/2
    w = 4*np.pi*wr[:, None]*r[:, None]**2*wm; z = r[:, None]*mu; Jc = coul(n, r, wr, mu, wm, 0)/(0.5*np.einsum('ij,ji', mf.get_j(m, d), d)/2)
    def DK(a):
        g = np.tanh(z/a); N = (w*n*g*g).sum()**-.5; g = N*g; dg = N/a/np.cosh(np.minimum(z/a, 300))**2; return (w*n*dg*dg).sum()+coul(n*(1-g*g), r, wr, mu, wm, 0, 40), coul(n*g, r, wr, mu, wm, 1)
    f = lambda a: (lambda D, K: (D/2-np.hypot(D/2, K), np.arctan2(2*K, D)/np.pi))(*DK(a))
    A = np.geomspace(.1, 30, 25)*(2/X if not R else 1); v = [f(a) for a in A]; k = int(np.argmin([q[0] for q in v]))
    fine = np.linspace(A[max(k-1, 0)], A[min(k+1, 24)], 13); v = [f(a) for a in fine]; k = int(np.argmin([q[0] for q in v])); eB, t = v[k]
    W = coul(n, r, wr, mu, wm, 0)*0+coul(n*np.sign(z), r, wr, mu, wm, 1, 100)
    h = mf.get_hcore()+mf.get_j(m, d)/2; e, c = scf.hf.eig(h, m.intor('int1e_ovlp')); ao = dft.numint.eval_ao(m, np.array([[.3, .2, .7], [.3, .2, -.7]])); od = [i for i in range(len(e)) if (lambda q: abs(q[0]+q[1]) < 1e-6*abs(q[0]) and abs(q[0]) > 1e-9)(ao@c[:, i])]
    if R == 0:   # degenerate p: any odd-parity block; use the inversion instead
        ai = dft.numint.eval_ao(m, np.array([[.3, .2, .7], [-.3, -.2, -.7]])); od = [i for i in range(len(e)) if abs((ai@c[:, i]).sum()) < 1e-6*abs(ai@c[:, i]).max() and abs(ai@c[:, i]).max() > 1e-9]
    b = 2*(e[od[0]]-e[0]); eA = b-np.hypot(b, W)
    def cas(nc):
        best = 0
        for sd in range(1 if nc > 2 else 4):
            mc = mcscf.CASSCF(mf, nc, 2); mc.fix_spin_(ss=0); mc.conv_tol = 1e-9; mc.max_cycle_macro = 200
            C = mf.mo_coeff.copy()
            if sd: C[:, [1, 1+sd]] = C[:, [1+sd, 1]]
            best = min(best, mc.kernel(C)[0])
        return best
    c2, c5 = cas(2), cas(5)
    print(f'{nm:8s}{Ex:10.5f}{mf.e_tot:10.5f} | {mf.e_tot+eA-Ex:+8.4f}{mf.e_tot+eB-Ex:+8.4f}{c2-Ex:+8.4f}{c5-Ex:+8.4f}            | {fine[k]:.2f} {t:.3f} b_A {b:.3f} | {W:.4f} {Jc:.5f}', flush=True)
