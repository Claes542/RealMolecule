"""
WHERE DOES He2's REPULSION COME FROM -- THE EXCHANGE TERM, OR THE ORBITALS?  (2026-12-31)

CONTEXT.  He2 is the first system with an inter-PAIR interface and no bond to form, and it is the case
RealQM gets QUALITATIVELY wrong: free walls give -0.549 Ha at R = 2 against RHF +0.1208 (he2_dir.py,
project_he2_free_wall_attracts).  he2_nested.py records WHY no wall law can rescue it: the midplane
between two EQUIVALENT closed shells is a MIRROR PLANE, so the zero-normal-derivative condition the
territorial rule imposes is exactly what the symmetry already gives.  The wall is structurally impotent
there, whatever law it is given.  So He2 is the sharpest possible test of an ingredient that is an
ENERGY TERM rather than an interface condition -- which is what tonight's GVB measurement showed K is.

THE EXACT IDENTITY THAT SETS THE TEST.  For two ORTHONORMAL localised orbitals a, b (closed shell, each
doubly occupied), standard closed-shell HF is
    E = 2(h_aa + h_bb) + (2J_aa - K_aa) + (2J_bb - K_bb) + 2(2J_ab - K_ab) + Z^2/R
and since J_aa = K_aa for one orbital this collapses to
    E_RHF = [ 2h_aa + 2h_bb + J_aa + J_bb + 4 J_ab + Z^2/R ]  -  2 K_ab
            \_________________ the RealQM energy expression _________________/
The bracket IS the house counting (he2_dir.py line 87): one-electron energy per electron, the intra-pair
repulsion counted ONCE, the four cross pairs counted once each.  So ON THE SAME ORBITALS, RealQM and RHF
differ by EXACTLY -2 K_ab -- and K_ab > 0, so the exchange term is ATTRACTIVE.  Adding K cannot by itself
make He2 repulsive; it makes it MORE bound.  If that is right, He2's repulsion is carried by the ORBITALS
(the orthogonality tails that keep a and b apart), not by any term in the energy.

WHAT THIS SCRIPT MEASURES.  Three energies at each R, same grid, same soft, same kernels:
  (1) E_RHF       -- full closed-shell HF on the grid.  The two-function mirror ansatz b = mirror(a) is
                     EXACTLY full He2 RHF, because g = (a+b) and u = (a-b) ARE sigma_g and sigma_u.
  (2) E_RQM|RHF   -- the RealQM expression above, evaluated on RHF's own localised orbitals a = (g+u)/sqrt2,
                     b = (g-u)/sqrt2 (an orthogonal rotation of orthonormal MOs, so a, b are orthonormal).
  (3) the split    -- interaction = E - 2 E(He), decomposed into the orbital part and the -2K_ab part.
Against (4) the RECORDED territorial free-wall numbers, which are the current model.

READING.
  If E_RQM|RHF is still bound while E_RHF is repulsive, the repulsion is ORTHOGONALITY, not exchange, and
    K is the wrong ingredient for a closed-shell interface -- the Pauli wall stays the only mechanism.
  If E_RQM|RHF is repulsive too, then most of the repulsion is already in the orbital shapes and the
    territorial partition's error is that it forbids the overlap that produces them.

CONTROLS (this session lost a day once to an uncalibrated solver):
  - E(He+) on this grid with Z = 2 must be -2.0 (soft = 0.285h is calibrated for one-electron exactness).
  - E(He) RHF on this grid, against the basis-set-limit RHF -2.8617.
  - at large R the interaction must go to zero.

usage: python3 he2_K_split.py [h=0.1] [L=12] [Rs=2.0,3.0,4.0,6.0]
NOTE R/2 must be a multiple of h: kernels sit on cell faces, as every He2 run here has them.
"""
import sys, os, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh, LinearOperator

sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_realqm import Grid, stiffness, kernel_potential, laplacian

o = dict(a.split('=') for a in sys.argv[1:])
h = float(o.get('h', 0.1)); L = float(o.get('L', 12)); SOFT = 0.285 * h
Rs = [float(v) for v in o.get('Rs', '2.0,3.0,4.0,6.0').split(',')]
ZN = 2.0
REF = {2.0: (0.120780, 0.1148812), 3.0: (0.013522, 0.0120598), 4.0: (0.001359, 0.0009627),
       5.0: (0.000126, 0.0000099), 6.0: (0.000011, -0.0000273), 8.0: (0.0, -0.0000062)}
# recorded territorial free-wall RealQM (he2_dir_h01.out, neumann, h=0.1): E(He2) absolute
FREEWALL = {2.0: None, 3.0: None, 4.0: -5.775230, 6.0: -5.725134}

print(f'He2: exchange term vs orthogonality.  h={h} L={L} soft={SOFT:.4f} Z={ZN}', flush=True)

g = Grid(L, L, h, zmin=-L); Sst = stiffness(g); Vc = g.V
print(f'grid {g.nz} x {g.nr} = {g.N} cells', flush=True)
assert g.nz % 2 == 0, 'need an even number of z cells so the mirror maps cell centres onto cell centres'

# prefactorised Poisson, Dirichlet q/r on the outer faces, reused for every density
Lap = laplacian(g).tolil()
rr = np.sqrt(g.Z ** 2 + g.R ** 2).ravel()
bnd = np.zeros(g.N, bool)
bnd[g.idx(0, np.arange(g.nr))] = True
bnd[g.idx(g.nz - 1, np.arange(g.nr))] = True
bnd[g.idx(np.arange(g.nz), g.nr - 1)] = True
LU = splu(Lap.tocsc()) if False else None
for k in np.where(bnd)[0]:
    Lap.rows[k] = [k]; Lap.data[k] = [1.0]
LU = splu(Lap.tocsc())
def Pf(dens):
    q = float(np.sum(dens * Vc))
    b = 4 * np.pi * dens * Vc; b[bnd] = q / rr[bnd]; return LU.solve(b)

wv = 1.0 / np.sqrt(Vc); W = sp.diags(wv)

# ---------------- one-electron control: Z = 2 must give -2.0 exactly ----------------
_K2 = kernel_potential(g, [(0.0, ZN)], SOFT)
_A = (W @ (Sst + sp.diags(-_K2 * Vc)).tocsr() @ W).tocsr()
_v, _ = eigsh(_A, k=1, which='SA', tol=1e-11, maxiter=200000)
EHe1 = float(_v[0])
print(f'E(He+) control, Z={ZN} one electron: {EHe1:+.6f}  (exact {-ZN**2/2:.1f}, '
      f'error {100*(EHe1 + ZN**2/2)/(ZN**2/2):+.3f} %)', flush=True)


def rhf(Knuc, nocc, maxit=300, tol=1e-9, label=''):
    """Closed-shell HF on the grid: nocc doubly-occupied orbitals, exact nonlocal exchange.

    Generalised problem (Sst + diag(v*V)) psi = eps diag(V) psi, symmetrised by W = diag(1/sqrt(V)).
    Exchange acts as (Kx psi) = sum_i V * psi_i * P[psi_i psi], so psi^T Kx psi = sum_i INT psi psi_i P[psi psi_i] dV.
    """
    H1 = (Sst + sp.diags(-Knuc * Vc)).tocsr()
    A0 = (W @ H1 @ W).tocsr()
    val, vec = eigsh(A0, k=nocc, which='SA', tol=1e-10, maxiter=200000)
    psi = [wv * vec[:, i] for i in range(nocc)]
    psi = [p / np.sqrt(np.sum(p * p * Vc)) for p in psi]
    Eo = None; Pn = None
    for it in range(maxit):
        n = sum(p * p for p in psi)                      # sum over occupied; total density is 2n
        Pnew = Pf(n)
        Pn = Pnew if Pn is None else Pn + 0.5 * (Pnew - Pn)
        Hloc = (Sst + sp.diags((-Knuc + 2 * Pn) * Vc)).tocsr()
        occ = list(psi)

        def mv(x):
            u = wv * x
            y = Hloc @ u
            for p in occ:
                y = y - Vc * p * Pf(p * u)
            return wv * y

        op = LinearOperator((g.N, g.N), matvec=mv, dtype=float)
        val, vec = eigsh(op, k=nocc, which='SA', tol=1e-9, maxiter=100000,
                         v0=psi[0] / wv)
        new = [wv * vec[:, i] for i in range(nocc)]
        # Gram-Schmidt in the diag(V) metric, then normalise
        ort = []
        for p in new:
            for q in ort:
                p = p - q * float(np.sum(p * q * Vc))
            ort.append(p / np.sqrt(np.sum(p * p * Vc)))
        psi = ort
        # energy
        hii = [float(p @ (H1 @ p)) for p in psi]
        Jm = np.zeros((nocc, nocc)); Km = np.zeros((nocc, nocc))
        Pd = [Pf(p * p) for p in psi]
        for i in range(nocc):
            for j in range(nocc):
                Jm[i, j] = float(np.sum(psi[i] * psi[i] * Pd[j] * Vc))
                if j >= i:
                    wij = psi[i] * psi[j]
                    Km[i, j] = Km[j, i] = float(np.sum(wij * Pf(wij) * Vc))
        E = 2 * sum(hii) + float(np.sum(2 * Jm - Km))
        if Eo is not None and abs(E - Eo) < tol:
            break
        Eo = E
    return dict(E=E, psi=psi, hii=hii, Jm=Jm, Km=Km, it=it, eps=val)


# ---------------- He atom reference on this grid ----------------
t0 = time.time()
at = rhf(kernel_potential(g, [(0.0, ZN)], SOFT), 1, label='He')
EHe = at['E']
print(f'E(He) RHF on this grid: {EHe:+.6f}  (basis-limit RHF -2.861680, '
      f'error {100*(EHe + 2.861680)/2.861680:+.3f} %)   [{at["it"]} it, {time.time()-t0:.0f}s]', flush=True)
print(f'  2 E(He) = {2*EHe:+.6f}', flush=True)
print()

hdr = (f'{"R":>5}  {"E_RHF":>11}  {"int_RHF":>10}  {"E_RQM|RHF":>11}  {"int_RQM":>10}  '
       f'{"-2K_ab":>10}  {"RHF ref":>10}  {"CCSD(T)":>10}')
print(hdr, flush=True)
print('-' * len(hdr), flush=True)

rows = []
for R in Rs:
    t0 = time.time()
    m = (R / 2) / h
    assert abs(m - round(m)) < 1e-9, f'R={R}: R/2 must be a multiple of h (kernels on cell faces)'
    Knuc = kernel_potential(g, [(-R / 2, ZN), (R / 2, ZN)], SOFT)
    r = rhf(Knuc, 2)
    Vnn = ZN * ZN / R
    E_rhf = r['E'] + Vnn

    # localise: a = (g + u)/sqrt2, b = (g - u)/sqrt2 -- an orthogonal rotation of orthonormal MOs,
    # so a and b are orthonormal.  Which MO is which is fixed by parity, not by the eigenvalue order.
    p0, p1 = r['psi']
    mirmap = (np.arange(g.nz)[::-1][:, None] * g.nr + np.arange(g.nr)[None, :]).ravel()
    sym = [float(np.sum(p * p[mirmap] * Vc)) for p in (p0, p1)]      # +1 symmetric, -1 antisymmetric
    gmo, umo = (p0, p1) if sym[0] > sym[1] else (p1, p0)
    a = (gmo + umo) / np.sqrt(2.0); b = (gmo - umo) / np.sqrt(2.0)
    assert abs(np.sum(a * a * Vc) - 1) < 1e-8 and abs(np.sum(a * b * Vc)) < 1e-8, 'localisation broke orthonormality'

    H1 = (Sst + sp.diags(-Knuc * Vc)).tocsr()
    haa = float(a @ (H1 @ a)); hbb = float(b @ (H1 @ b))
    Pa = Pf(a * a); Pb = Pf(b * b); wab = a * b
    Jaa = float(np.sum(a * a * Pa * Vc)); Jbb = float(np.sum(b * b * Pb * Vc))
    Jab = float(np.sum(a * a * Pb * Vc)); Kab = float(np.sum(wab * Pf(wab) * Vc))

    E_rqm = 2 * haa + 2 * hbb + Jaa + Jbb + 4 * Jab + Vnn
    ident = E_rqm - 2 * Kab - E_rhf        # must be ~0: the exact identity, a check on the whole pipeline
    assert abs(ident) < 1e-6, f'IDENTITY BROKEN at R={R}: E_RQM - 2K_ab - E_RHF = {ident:.2e}'

    iR = E_rhf - 2 * EHe; iQ = E_rqm - 2 * EHe
    ref = REF.get(R, (float('nan'), float('nan')))
    print(f'{R:5.1f}  {E_rhf:+11.6f}  {iR:+10.6f}  {E_rqm:+11.6f}  {iQ:+10.6f}  '
          f'{-2*Kab:+10.6f}  {ref[0]:+10.6f}  {ref[1]:+10.7f}    ({r["it"]} it, {time.time()-t0:.0f}s)',
          flush=True)
    rows.append(dict(R=R, E_rhf=E_rhf, E_rqm=E_rqm, iR=iR, iQ=iQ, Kab=Kab, haa=haa, Jaa=Jaa, Jab=Jab,
                     sep=float(np.sum(np.abs(g.Z.ravel()) * a * a * Vc))))

print()
print('IDENTITY E_RQM - 2 K_ab = E_RHF verified at every R (assert above).', flush=True)
print()
print('DECOMPOSITION OF THE INTERACTION (Ha), on RHF\'s own orbitals:', flush=True)
print(f'{"R":>5}  {"int_RHF":>10}  {"= orbital part":>15}  {"+ (-2K_ab)":>12}  {"K_ab":>10}', flush=True)
for r in rows:
    print(f'{r["R"]:5.1f}  {r["iR"]:+10.6f}  {r["iQ"]:+15.6f}  {-2*r["Kab"]:+12.6f}  {r["Kab"]:10.6f}',
          flush=True)
print(flush=True)
print('The "orbital part" is the RealQM energy expression on RHF orbitals minus 2 E(He): it carries', flush=True)
print('NO exchange between the pairs.  If it is already repulsive, He2 needs no new energy term --', flush=True)
print('it needs the ORBITALS, i.e. the overlap the territorial partition forbids.  Compare the', flush=True)
print('recorded territorial free-wall value at R=4: E = -5.775230, i.e. interaction %+.6f with' % (
    -5.775230 - 2 * EHe), flush=True)
print('this grid\'s 2 E(He) -- the current model, for the same R.', flush=True)
