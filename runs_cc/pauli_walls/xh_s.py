"""X-H with an s-ONLY NODE (axisym): X = frozen-core potential (+Z nucleus screened by hydrogenic 1s^2, zeta):
K_X(d) = (Z-2)/d + 2 exp(-2 zeta d)(zeta + 1/d). Valence outside the HF 2s node sphere; plane through X (free) splits it
into BACK (n_back, lone pair) and FRONT (bond: n_front X electrons + the H electron, over a bare proton at +R).
Each domain: area-MEAN of u over its own part of the node sphere = 0. Sphere drawn in by h/2. Nothing fitted;
E(X) checked against -(sum of valence IEs).
MODE s (default): the BACK|FRONT plane is FREE (Neumann), as originally written.
MODE sp (2026-12-29): the same plane carries the evanescent Robin BETWEEN-PAIR wall, beta self-consistent from
beta = sqrt(-2 eps_mean) (the be2_s.py scheme). The plane passes THROUGH X, so beta_thru is the one that acts.
Applied to the ATOM as well as the molecule -- the atom carries the same back|front plane, which is why its
energy is testable against -(sum of valence IEs) at all.
usage: xh_s.py ELEMENT h R1,R2,... [s|sp|wkb|nod]     ELEMENT: B (Z5, back 2, front 1)"""
import os, sys, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh, LinearOperator
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_linear import Linear
import os, realcore
EL = {'B': dict(Z=5, zeta=4.6795, node=0.459, back=2, front=1, target=-2.6233),
      'C': dict(Z=6, zeta=5.6727, node=0.377, back=2, front=1, target=-5.0261)}   # C+ (2s2 2p1): -(IE2+IE3+IE4); CH+ -> C+ + H

def sphere_area(m):
    g = m.g; nz, nr, h = g.nz, g.nr, g.h; core = ~m.ok.reshape(nz, nr); mk = m.ok.reshape(nz, nr)
    rr = g.r[None, :]*np.ones((nz, 1)); jj = np.arange(nr)[None, :]*np.ones((nz, 1)); A = np.zeros((nz, nr))
    A[1:, :] += np.where(mk[1:, :] & core[:-1, :], 2*np.pi*rr[1:, :]*h, 0)
    A[:-1, :] += np.where(mk[:-1, :] & core[1:, :], 2*np.pi*rr[:-1, :]*h, 0)
    A[:, 1:] += np.where(mk[:, 1:] & core[:, :-1], 2*np.pi*jj[:, 1:]*h*h, 0)
    A[:, :-1] += np.where(mk[:, :-1] & core[:, 1:], 2*np.pi*(jj[:, :-1]+1)*h*h, 0)
    return A.ravel()

class XS(Linear):
    def eig(self, S, Veff, keep, u0, lam0=None):
        A = (self.W @ (S + sp.diags(Veff*self.g.V)).tocsr() @ self.W).tocsr()[keep][:, keep]
        c = (sphere_area(self)*self.w)[keep]
        if not np.any(c): return Linear.eig(self, S, Veff, keep, u0, lam0)
        c = c/np.linalg.norm(c); Pj = lambda x: x - c*(c @ x)
        op = LinearOperator(A.shape, matvec=lambda x: Pj(A @ Pj(x)) + 1e3*c*(c @ x), dtype=float)
        v0 = None if u0 is None else Pj((u0/self.w)[keep])
        val, vec = eigsh(op, k=1, which='SA', tol=1e-10, maxiter=400000, v0=v0)
        y = np.zeros(self.g.N); y[keep] = Pj(vec[:, 0]); u = self.w*y; u /= np.sqrt(np.sum(u*u*self.g.V))
        return (-u if np.sum(u) < 0 else u), float(val[0])

def build(p, R, h, mol):
    rcx = p['node'] - 0.5*h
    nuc = [('X', 0.0, p['Z'] - 2, rcx)] + ([('H', R, 1, 0)] if mol else [])
    # PLANE=free (2026-12-29): let the back|bond boundary be placed by DENSITY CONTINUITY instead of pinned at the
    # nucleus. For BH the plane through X is an arbitrary choice (the two domains are not equivalent), unlike BeH2
    # where mirror symmetry forces it. Default 'fixed' = the original behaviour.
    PL = os.environ.get('PLANE', 'fixed')          # fixed | free | curved
    m = XS(nuc, [('back', p['back']), ('front', p['front'] + (1 if mol else 0))],
           [(0.0, 'fixed' if PL == 'fixed' else 'free')],
           h=h, L=12.0, hfix=(0.0 if os.environ.get('FIXH') else R), name='xhs', curved=(PL == 'curved'))
    d = np.maximum(np.sqrt(m.zc**2 + m.g.R.ravel()**2), 1e-12)
    m.K = m.K + (realcore.screen(p['Z'])(d) if os.environ.get('CORE') == 'real' else 2*np.exp(-2*p['zeta']*d)*(p['zeta'] + 1/d)); return m

import os
el, h = sys.argv[1], float(sys.argv[2]); p = EL[el]
if 'RNODE' in os.environ: p['node'] = float(os.environ['RNODE'])
if sys.argv[3] == 'fit':          # node radius so the s-node atom reproduces -sum(IE); nothing else fitted
    lo, hi = float(sys.argv[4]), float(sys.argv[5])
    for _ in range(9):
        p['node'] = 0.5*(lo+hi); E = build(p, 2.2, h, False).scf()['E']; print('  rnode %.4f E %.6f' % (p['node'], E), flush=True)
        if E < p['target']: lo = p['node']
        else: hi = p['node']
    print('rnode* %.4f' % (0.5*(lo+hi))); sys.exit()
MODE = sys.argv[4] if len(sys.argv) > 4 else 's'
# THRUF: factor on beta for a plane THROUGH a nucleus. axisym_linear.py:68 records that this plane's lambda
# "was measured at about half the between-nuclei value", so THRUF=0.5 is the recorded value; 1.0 reproduces
# the first sp runs of 2026-12-29. beta itself is unused here -- the back|front plane is the only plane.
THRUF = float(os.environ.get('THRUF', 1.0))

def solve(m):
    """scf() pins the boundary; relax()/relax_curved() place it by DENSITY CONTINUITY (axisym_linear.py:280/401)."""
    PL = os.environ.get('PLANE', 'fixed')
    # The ATOM has one kernel, so bracket() has nothing to bisect between (OverflowError) and the plane position
    # is undetermined anyway -- any plane through the nucleus is equivalent. Relax the MOLECULE only.
    if len(m.nuclei) < 2: return m.scf()
    if PL == 'curved': return m.relax_curved(verbose=False)
    if PL == 'free':   return m.relax(verbose=False)
    return m.scf()

def eps_mean(m):
    """mean one-electron eigenvalue, including the Robin surface term -- the be2_s.py scheme verbatim"""
    V = m.g.V; P = [m.P(x) for x in m.u]; r = []
    for k, x in enumerate(m.u):
        Ve = -m.K + (m.domains[k]['n']-1)*P[k] + sum(m.domains[l]['n']*P[l] for l in range(len(m.u)) if l != k)
        Sb = m.S[k] + (sp.diags(0.5*m.bvec[k]) if m.bvec else 0)
        r.append(float(x @ (Sb @ x)) + float(np.sum(Ve*x*x*V)))
    return float(np.mean(r))

def solve_sp(R, h, mol):
    """self-consistent evanescent beta on the back|front plane; returns (energy dict, beta*, realised h)"""
    b = 1.0; u = None; m = None; e = None
    for _ in range(30):
        m = build(p, R, h, mol); m.beta = b; m.beta_thru = b*THRUF
        if u is not None and len(u) == len(m.u): m.u = u
        e = m.scf(); u = m.u; bn = np.sqrt(max(-2*eps_mean(m), 0.0))
        if abs(bn - b) < 1e-4: break
        b = bn
    return e, b, m.h

for R in [float(x) for x in sys.argv[3].split(',')]:
    if MODE == 'sp':
        e, bmol, hm = solve_sp(R, h, True)
        ea_e, batom, _ = solve_sp(R, hm, False); ea = ea_e['E']
    elif MODE == 'nod':
        # the NODAL wall (2026-12-30): u = 0 on the back|bond plane. he2_dir.py imposes u=0 half a cell out as a
        # stiffness penalty of area/h on the wall face, which is this solver's Robin term 0.5*beta*A at beta = 2/h.
        # Averaging E(free) and E(nodal) tests the He2 reading that RHF fills one even (Neumann-like) and one odd
        # (Dirichlet-like) solution per spin, so a wall between closed pairs is ONE FREE AND ONE NODAL. The ATOM
        # keeps its free plane: that plane divides a 2hom pair from a single electron, not two closed pairs.
        m = build(p, R, h, True); bD = 2.0 / m.h; m.beta = bD; m.beta_thru = bD
        e = solve(m); hm = m.h
        ea = solve(build(p, R, hm, False))['E']; bmol = bD; batom = 0.0
    elif MODE == 'wkb':
        # the agreed rule: PER-CELL beta = sqrt(2 max(V - eps, 0)) on the back|bond plane. Nothing fitted,
        # no outer self-consistency loop -- scf updates it from its own V and eps each iteration.
        m = build(p, R, h, True); m.betawkb = True; e = solve(m); hm = m.h
        ma = build(p, R, hm, False); ma.betawkb = True; ea = solve(ma)['E']
        bmol = float(np.mean(m.bvec[0][m.bvec[0] > 0])) if any(b.any() for b in m.bvec) else 0.0
        batom = float(np.mean(ma.bvec[0][ma.bvec[0] > 0])) if any(b.any() for b in ma.bvec) else 0.0
    else:
        m = build(p, R, h, True); e = solve(m); hm = m.h
        ea = solve(build(p, R, hm, False))['E']; bmol = batom = 0.0
    eH = Linear([('H', R, 1, 0)], [('H', 1)], [], h=hm, L=12.0, hfix=(0.0 if os.environ.get('FIXH') else R), name='H').scf()['E']
    print('%s[thruf %.2f] %sH R=%.3f h=%.5f E=%.6f beta_mol %.4f | %s %.6f (target %.4f) beta_at %.4f | H %.6f | D_e %.5f' % (
        MODE, THRUF, el, R, hm, e['E'], bmol, el, ea, p['target'], batom, eH, ea + eH - e['E']), flush=True)
