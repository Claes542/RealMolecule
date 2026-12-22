"""Wall arbiter (2026-12-21): is a molecule.js partition consistent with the density-continuity rule under EXACT Coulomb
potentials?  Independent of the solver's potential path (direct or local).

Takes a dump (h2_beta.html ?dump=NAME: meta, psi, lab, K), keeps the labels FIXED, and re-converges every domain's psi
with the Hartree potential from a zero-padded FFT convolution with 1/r (the potential of tools/check_energy.py):
    H_a = -1/2 Laplacian (7-point, Neumann at walls, cells of domain a only)
          - K + sum_{b != a} phi_b + (n_a - 1)/n_a phi_a + Robin (beta_a/2 per wall face, iso area factor)
lowest eigenpair per domain by LOBPCG (Jacobi preconditioner, warm start from the dump), SCF with potential mixing.
Reports E (the check_energy decomposition) and, for every pair of adjacent domains, the CONTINUITY DEFECT
    D_ab = mean over a|b wall faces of (rho_a - rho_b)/(rho_a + rho_b)
-- the velocity of molecule.js evolveBoundary: D_ab > 0 means a would take cells from b. Printed before (solver psi)
and after (exact-potential psi).

usage: python3 tools/wall_arbiter.py NAME DUMPDIR --log=RUN.log [--scf=12] [--mix=0.5] [--bs=0.25 --curv=0.15] [--savepsi=F]
2026-12-22: also the per-cell wall DRIVE of evolveBoundary (betanowall) on O walls: cells that want to flip, per my->best pair.
"""
import sys, json, re, time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import lobpcg
opts = {a.split('=')[0]: (a.split('=', 1)[1] if '=' in a else '1') for a in sys.argv[1:] if a.startswith('--')}
args = [a for a in sys.argv[1:] if not a.startswith('--')]
name, D = args[0], args[1]
NSCF, MIX = int(opts.get('--scf', 12)), float(opts.get('--mix', 0.5))
meta = json.load(open('%s/%s.meta' % (D, name))); NN, h = meta['NN'], meta['h']; S = NN + 1; n3 = S ** 3
psi = np.fromfile('%s/%s.psi' % (D, name), dtype='<f4')[:n3].astype(np.float64).reshape(S, S, S)
lab = np.fromfile('%s/%s.lab' % (D, name), dtype='<u4')[:n3].astype(np.int64).reshape(S, S, S)
K = np.fromfile('%s/%s.K' % (D, name), dtype='<f4')[:n3].astype(np.float64).reshape(S, S, S)
atoms = meta['atoms']; dV = h ** 3; dom = [a for a in range(len(atoms)) if atoms[a]['Z'] > 0]
ne = {a: atoms[a]['Z'] for a in dom}
ls = [l for l in open(opts['--log'], errors='ignore') if 'BETASC' in l and ' beta ' in l]
BETA = [float(v) for v in re.search(r' beta ([0-9.,]+)', ls[-1]).group(1).strip(',').split(',')]; bmap = dict(zip(dom, BETA))
ii, jj, kk = np.meshgrid(np.arange(S), np.arange(S), np.arange(S), indexing='ij')
excl = np.zeros((S, S, S), bool)
for a in atoms:
    if a['rc'] > 0 and a['Znuc'] > 0: excl |= np.sqrt((ii - a['i']) ** 2 + (jj - a['j']) ** 2 + (kk - a['k']) ** 2) * h < a['rc']
del ii, jj, kk
labx = np.where(excl, -1, lab); labx[[0, -1], :, :] = -1; labx[:, [0, -1], :] = -1; labx[:, :, [0, -1]] = -1
psi = np.where(labx >= 0, psi, 0.0)
# --- Robin: per cell, number of wall faces to ANOTHER domain entry (check_energy --iso, non-core), iso-scaled
f = []
for ax in range(3):
    for sh in (+1, -1):
        Ln = np.roll(lab, -sh, axis=ax); f.append(((Ln != lab) & (Ln < len(atoms))).astype(np.float64))
nf = sum(f); g = np.stack([f[0] - f[1], f[2] - f[3], f[4] - f[5]]); g1 = np.abs(g).sum(0); g2 = np.sqrt((g ** 2).sum(0))
nf = np.where(g1 >= 0.5, nf * g2 / np.maximum(g1, 1e-30), nf); nf[excl] = 0.0; del f, g, g1, g2
# --- FFT Coulomb (Hockney), as check_energy
M = 2 * S; x = np.arange(M); x = np.where(x < S, x, x - M) * h
X, Y, Z = np.meshgrid(x, x, x, indexing='ij'); R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
G = np.zeros_like(R); G[R > 0] = 1.0 / R[R > 0]; G[0, 0, 0] = 2.380077 / h; Gf = np.fft.rfftn(G); del X, Y, Z, R, G
def pot(r):
    P = np.zeros((M, M, M)); P[:S, :S, :S] = r
    return np.fft.irfftn(np.fft.rfftn(P) * Gf, s=(M, M, M), axes=(0, 1, 2))[:S, :S, :S] * dV
# --- per-domain operators
flat = labx.ravel(); idx = {}; Lap = {}; Rob = {}
for a in dom:
    cells = np.flatnonzero(flat == a); loc = -np.ones(n3, np.int64); loc[cells] = np.arange(len(cells)); idx[a] = cells
    rows, cols = [], []
    for st in (S * S, S, 1):
        nb = cells + st; ok = flat[nb] == a; rows.append(loc[cells[ok]]); cols.append(loc[nb[ok]])
    r = np.concatenate(rows); c = np.concatenate(cols); m = len(cells)
    Adj = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(m, m)); Adj = Adj + Adj.T
    Lap[a] = (sp.diags(np.asarray(Adj.sum(1)).ravel()) - Adj).tocsr() * (0.5 / h ** 2)   # -1/2 Laplacian, Neumann
    Rob[a] = 0.5 * bmap[a] * nf.ravel()[cells] / h
def defects(ps, tag):
    rho = ps ** 2; out = {}
    for ax in range(3):
        l1 = np.take(labx, range(S - 1), axis=ax); l2 = np.take(labx, range(1, S), axis=ax)
        r1 = np.take(rho, range(S - 1), axis=ax); r2 = np.take(rho, range(1, S), axis=ax)
        w = (l1 != l2) & (l1 >= 0) & (l2 >= 0)
        for a_, b_, ra, rb in zip(l1[w], l2[w], r1[w], r2[w]):
            pass
        A, B, RA, RB = l1[w], l2[w], r1[w], r2[w]; sw = A > B
        A, B, RA, RB = np.where(sw, B, A), np.where(sw, A, B), np.where(sw, RB, RA), np.where(sw, RA, RB)
        v = (RA - RB) / np.maximum(RA + RB, 1e-30)
        for key in set(zip(A.tolist(), B.tolist())):
            m = (A == key[0]) & (B == key[1]); s, cnt, sw_ = out.get(key, (0.0, 0, 0.0))
            out[key] = (s + float((v[m] * (RA[m] + RB[m])).sum()), cnt + int(m.sum()), sw_ + float((RA[m] + RB[m]).sum()))
    print('  continuity defect (%s), density-weighted mean of (rho_a-rho_b)/(rho_a+rho_b) over a|b faces:' % tag)
    for key in sorted(out):
        s, cnt, sw_ = out[key]
        if cnt > 200: print('    %s|%s  faces %6d  D %+.4f' % (atoms[key[0]]['el'], atoms[key[1]]['el'], cnt, s / sw_))
CURV, DTW = float(opts.get('--curv', 0.15)), float(opts.get('--bs', 0.25))
def flips(ps, tag):
    # per boundary cell, the evolveBoundary drive (betanowall): dt_w*(rho_my-rho_best)/(sum) + curvReg*(myCnt-3)/3,
    # best = cross-wall neighbour of highest rho; drive < 0 -> the cell wants to flip. Counted per (my -> best) pair.
    rho = ps ** 2; L = lab; cnt = np.zeros((S, S, S)); best = np.zeros((S, S, S)); bl = L.copy()
    for ax in range(3):
        for sh in (+1, -1):
            Ln = np.roll(L, -sh, axis=ax); Rn = np.roll(rho, -sh, axis=ax); same = Ln == L
            cnt += same; take = (~same) & (Rn > best); best = np.where(take, Rn, best); bl = np.where(take, Ln, bl)
    bnd = (cnt < 6) & (labx >= 0) & (bl < len(atoms)) & (bl != L)
    den = rho + best; v = np.where(den > 1e-20, (rho - best) / np.maximum(den, 1e-30), 0.0)
    drv = DTW * v + CURV * (cnt - 3) / 3
    out = {}
    for a_, b_ in set(zip(L[bnd].tolist(), bl[bnd].tolist())):
        m = bnd & (L == a_) & (bl == b_); n = int(m.sum())
        if n > 200: out[(a_, b_)] = (n, int((drv[m] < 0).sum()), float(v[m].mean()))
    print('  wall drive (%s, bs %.2f curv %.2f): my->best  boundary cells, wanting to flip, mean velocity' % (tag, DTW, CURV))
    for (a_, b_), (n, nf_, mv) in sorted(out.items()):
        if atoms[a_]['el'][0] == 'O' or atoms[b_]['el'][0] == 'O': print('    %s->%s  %6d  %6d  %+.4f' % (atoms[a_]['el'], atoms[b_]['el'], n, nf_, mv))
def energy(ps, phi):
    rho = ps ** 2; T = 0.0
    for a in dom:
        u = ps.ravel()[idx[a]]; T += float(u @ (Lap[a] @ u)) * dV
    VK = -float((rho * K).sum()) * dV; Vee = 0.0
    for i_, a in enumerate(dom):
        ra = np.where(labx == a, rho, 0.0)
        for b in dom[i_ + 1:]: Vee += float((ra * phi[b]).sum()) * dV
        Vee += (ne[a] - 1) / ne[a] * 0.5 * float((ra * phi[a]).sum()) * dV
    Ew = sum(float(Rob[a] @ ps.ravel()[idx[a]] ** 2) * dV for a in dom)
    return T + VK + Vee + Ew + meta['VKK'], T, VK, Vee, Ew
t0 = time.time()
print('%s: NN %d h %.3f, domains %s, beta %s' % (name, NN, h, [atoms[a]['el'] for a in dom], BETA), flush=True)
phi = {a: pot(np.where(labx == a, psi ** 2, 0.0)) for a in dom}
E = energy(psi, phi); print('  start (solver psi): E %.5f  T %.5f VeK %.5f Vee %.5f wall %.5f' % E, flush=True)
defects(psi, 'solver psi'); flips(psi, 'solver psi')
Veff = None
for it in range(NSCF):
    Vn = {a: (-K + sum(phi[b] for b in dom if b != a) + (ne[a] - 1) / ne[a] * phi[a]).ravel() for a in dom}
    Veff = Vn if Veff is None else {a: Veff[a] + MIX * (Vn[a] - Veff[a]) for a in dom}
    its = []; new = psi.ravel().copy()
    for a in dom:
        cells = idx[a]; A = (Lap[a] + sp.diags(Veff[a][cells] + Rob[a])).tocsr(); d = A.diagonal()
        Mop = sp.diags(1.0 / np.maximum(d - d.min() + 1.0, 1e-3))
        x0 = np.abs(psi.ravel()[cells])[:, None] + 1e-12
        lam, X, hist = lobpcg(A, x0, M=Mop, tol=1e-6, maxiter=300, largest=False, retResidualNormsHistory=True)
        u = np.abs(X[:, 0]); u *= np.sqrt(ne[a] / (u @ u * dV)); new[cells] = u; its.append(len(hist))
    psi = new.reshape(S, S, S)
    phi = {a: pot(np.where(labx == a, psi ** 2, 0.0)) for a in dom}
    E = energy(psi, phi)
    print('  SCF %2d  E %.5f  T %.5f VeK %.5f Vee %.5f wall %.5f  LOBPCG %s  %.0fs' % ((it + 1,) + E + (its, time.time() - t0)), flush=True)
defects(psi, 'exact-potential psi, walls fixed'); flips(psi, 'exact-potential psi')
if '--savepsi' in opts: psi.astype('<f4').tofile(opts['--savepsi'])
mu = [-(sum(float((np.where(labx == a, psi ** 2, 0.0) * c).sum()) for a in dom)) * dV for c in
      [(np.arange(S)[:, None, None] * h) * np.ones((1, S, S)), (np.arange(S)[None, :, None] * h) * np.ones((S, 1, S)),
       (np.arange(S)[None, None, :] * h) * np.ones((S, S, 1))]]
nuc = [sum(a['Znuc'] * a[c] * h for a in atoms if a['Znuc'] > 0) for c in 'ijk']
print('  mu (au) %s' % np.round(np.array(nuc) + np.array(mu), 4))
