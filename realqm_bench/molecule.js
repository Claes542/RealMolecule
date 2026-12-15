// Molecule Quantum Simulation — WebGPU Compute Shaders + Nuclear Dynamics
// Up to 10 atoms placed interactively, 3D geometry
console.log("molecule.js loaded v3 — shear body force available via USER_SHEAR_RATE");
const NN = window.USER_NN || 200;
const S = NN + 1;
const S2 = S * S;
const S3 = S * S * S;
const N2 = Math.round(NN / 2);
const MAX_ATOMS = window.USER_MAX_ATOMS || 2048;
const _uz = window.USER_Z || [2, 3, 1, 0, 0];
while (_uz.length < MAX_ATOMS) _uz.push(0);
const NELEC = (function() {
  const zn = window.USER_Z_NUC || _uz;
  let c = 0;
  for (let i = 0; i < _uz.length; i++) if (_uz[i] > 0 || (zn[i] && zn[i] > 0)) c++;
  return c || 3;
})();
const N_ELECTRONS = _uz.reduce((s, z) => s + z, 0);  // total valence electrons
const NRED_E = 6;  // Energy reduce: T + V_eK + V_ee + dipole(x,y,z)
//
// *** CURRENT STATE, MEASURED 2026-11-11 -- V_ee IS CORRECT; THE ACCOUNT BELOW IS HISTORY. ***
//
// H2, R = 2.0, h = 0.1, box 10, direct path, p5 relaxation (jac=10), h2_beta.html, run to true convergence,
// against tools/axisym_linear.py (same hard model, exact eigensolve, UNSOFTENED kernel, same h and box):
//
//                              E          T        V_eK      V_ee     V_KK
//     molecule.js, fixed plane -1.13619   0.94053  -3.02145  0.44476  0.49998   (9800 steps)
//     molecule.js, free        -1.1445    0.9381   -3.0308   0.4482   0.5000    (+-0.001 flicker, 73k steps)
//     axisym hard              -1.23685   1.0321   -3.2200   0.4510   0.5000
//     H atom: molecule.js -0.46654;  softened continuum (eps=0.1) -0.47417;  exact -0.5
//
//   V_ee agrees to 1.4%.  The 0.10 Ha gap in E is ONE-ELECTRON: kernel softening eps = h costs 0.026 Ha per
//   H atom, the h = 0.1 grid 0.008 (both measured on the atom).  E_bind (fixed) 0.203 vs axisym 0.224: the
//   solver reproduces the hard model.  The free boundary is deterministic (two runs identical) but never
//   still, and sits 0.008 Ha BELOW the flat midplane -- the hard model's ragged-boundary gain (a jagged
//   Neumann wall lowers E for free; axisym shows one kink worth 0.015), not a code fault.
//   Convergence: the step-to-step test with 2e-4 stops while T, V_eK still drift 0.03 Ha (H2 stopped at
//   step 1450, E -1.137); use window.CONVERGENCE_WINDOW = 3000 with threshold 1e-4 (stops at 6600,
//   <E> -1.14464, within 2e-4 of the 73k-step mean).
//
// *** HISTORICAL: V_ee WAS WRONG IN BOTH BUILDS, IN OPPOSITE DIRECTIONS. (Fixed by the p5 relaxation.) ***
//
// Settled against the EXACT value rather than against another code: two electrons a
// distance R apart have V_ee = 1/R to better than a percent by R = 6. At R = 6, where the
// exact value is 0.1667:
//
//     molecule_h2.js    0.332   = 2.0x exact    double counted -> UNDER-binds
//     molecule.js       0.048   = 0.29x exact   under counted  -> OVER-binds
//     (prebeta same as molecule.js: the defect is original, not introduced with beta)
//
// AND THE ORIGINAL p5 IMPLEMENTATION IS THE ONE THAT HAS IT RIGHT. h2_p5_original.html,
// measured at R=2 and extrapolated to remove the wall truncation every one of these codes
// shares (V_ee = A - c/L, fitted through two box sizes):
//
//     box 16 (L=8)   V_ee 0.3785
//     box 24 (L=12)  V_ee 0.3915   ->  c = 0.312,  A = 0.4175
//
// against the exact 0.448 that is 93%, and the remaining 7% is its much coarser grid
// (h = 0.13-0.20 against 0.05) plus its explicit r -> sqrt(r^2+h^2) softening, which
// suppresses V_ee directly. So the framework's first and simplest implementation computes
// this term correctly, and BOTH later builds are regressions -- one doubling it, one
// losing more than half. The error is invisible except in an absolute energy checked
// against a known value, which is why it survived.
//
// Each build's total energy follows from its own V_ee error, which is how the account
// closes: at R=6 two H atoms give about -0.94, and
//     molecule_h2.js   -0.94 + 0.166 = -0.774   measured -0.81
//     molecule.js      -0.94 - 0.120 = -1.060   measured -1.06
//
// STATE OF THE INVESTIGATION, molecule.js
//
//   ESTABLISHED, at R=6 where the exact V_ee is 1/R = 0.1667:
//     JACOBI_DIRECT = 0    V_ee 0.17     the direct sum P = sum 0.5/r is CORRECT
//     JACOBI_DIRECT = 10   V_ee 0.042    the relaxation DESTROYS it
//
//   EXCLUDED as causes:
//     the energy formula      -- identical in all four builds, and correct in two of them
//     the direct init         -- exact at large R (the jac=0 run)
//     the Poisson boundary    -- initPdirect now covers the full grid; barely moved it
//     the scratch boundary    -- now per-electron and seeded at init; NO change at all
//
//   NOT FOUND: what inside the relaxation is wrong. Three hypotheses have failed.
//
//   USABLE MEANWHILE:
//     molecules, well separated -> JACOBI_DIRECT = 0 is exact (the direct sum needs no
//       relaxation when densities barely overlap); ~12% high at R=2 where they do
//     atoms -> NOT usable at any setting. Two electrons on one nucleus make the direct
//       sum singular, so the relaxation does all the work and it is the broken part.
//     absolute energies -> use essence_solver.html or h2_p5_original.html, both correct
//     differences at fixed composition -> unaffected; V_ee cancels
//
// NO FACTOR FIX IS LICENSED FOR EITHER BUILD. The obvious repair -- halve molecule_h2.js,
// scale up molecule.js -- fails its own test: neither error is a constant.
//
//     molecule_h2.js   R=6 ratio 1.99   R=2 ratio 1.07
//     molecule.js      R=6 ratio 0.29   R=2 ratio 0.46
//
// A factor tuned on H2 would leave every other system wrong by an unknown amount and
// would destroy the evidence that anything is broken. All three builds share the SAME
// energy convention (2*PI Poisson, un-halved Int P rho), so the fault is not in the energy
// formula: it is in how P is computed, and the builds use different algorithms for it --
// molecule.js a direct per-electron Poisson, molecule_h2.js total Poisson plus SIC. Each
// must be debugged against the original p5, which is the only implementation shown correct.
//
// molecule_h2.js sums the interaction from both domains without the compensating half.
// molecule.js has two faults: the wall truncation below (now fixed, worth ~1/L) and a
// residual roughly CONSTANT shortfall of about 2.2x that remains -- constant across
// separations, which is the signature of a convention error and is the next thing to find.
//
// Found by comparing H2 at R=2.0 against two independent implementations that agree with
// each other: a Python solving the same problem variationally on a cylindrical grid, and
// h2_p5_original.html, the original 3D p5 code with a front-tracked boundary.
//
//     code           E(H2)      boundary treatment
//     python        -1.23264    fixed plane, symmetry-imposed
//     original p5   -1.210      smooth field, front-tracked   (h=0.08 vs 0.05)
//     molecule.js   -1.432      hard label, moving            (mean of 5 runs, +/-0.03)
//
// Component breakdown at R=2.0 against the python (totals over both electrons):
//
//     T      0.99386   vs   1.03514    -0.041
//     V_eK  -3.16606   vs  -3.21556    +0.050    (these two largely cancel)
//     V_ee   0.20597   vs   0.44778    -0.242    <-- the entire discrepancy
//     V_KK   0.49999   vs   0.50000     0.000
//
// Substituting the python's V_ee and leaving the other three alone gives -1.22443 against
// -1.23264, i.e. agreement to 0.008 Ha, which is grid level. One term carries all of it.
//
// The ratio is 2.17. P is stored as HALF the Hartree potential by design -- P_direct[m] =
// sum_{n!=m} 0.5/r below, and the Poisson right-hand side uses TWO_PI rather than 4*PI --
// so Int P rho summed over BOTH domains should give U_12 exactly. It gives about half,
// which is what accumulating only one domain's contribution would produce.
//
// WHAT IT AFFECTS. Any energy comparing systems with different numbers of interacting
// electron pairs: binding energies, atomisation energies, ionisation energies. E(H) has no
// V_ee at all, so E_bind = 2E(H) - E(H2) carries the error in full -- 0.474 computed here
// against 0.230 from the python and 0.138 from experiment.
//
// WHAT IT DOES NOT AFFECT. Differences at fixed composition and geometry, where V_ee is
// nearly the same in both configurations and the error cancels. That covers the barrier
// and pinning work, which is why those numbers held up across grids and settings.

const r_cut = window.USER_RC || [0, 0, 0, 0, 0];
// USER_CORE_EDGE (2026-11-20): FROZEN-CORE CONTINUITY at the r_c sphere. Unset (default) = the free Neumann wall: a
// neighbour inside an r_c exclusion reflects the cell's own value. Set to psi_b >= 0 = the valence must meet the
// frozen core's edge amplitude psi_b = sqrt(rho_b) (1D atom, rho per volume): the excluded neighbour becomes the
// Dirichlet ghost 2*psi_b - u_c, so the field equals psi_b on the wall face. Kinetic energy then carries the wall
// term h*sum_faces (u_c - psi_b)^2, which the energy readout does NOT include (add it in post-processing).
// Used with r_c = the 1D atom's core wall (C 2+4: 0.700, psi_b 0.5548 from rho_b 0.3078). The +Z_val kernel is
// exact outside the core (the core's charge lies inside r_c).
const CORE_EDGE = (window.USER_CORE_EDGE !== undefined) ? window.USER_CORE_EDGE : -1.0;
const CE_GHOST = (ex) => CORE_EDGE >= 0 ? `select(uc, ${(2 * CORE_EDGE).toFixed(8)} - uc, ${ex})` : 'uc';
while (r_cut.length < MAX_ATOMS) r_cut.push(0);
// Z_nuc: nuclear charge for K potential (defaults to Z if not set)
// Allows bare protons (Z=0 no electron, Z_nuc=1 contributes to K)
const Z_nuc = window.USER_Z_NUC || _uz.map(z => z);
while (Z_nuc.length < MAX_ATOMS) Z_nuc.push(0);
// Per-atom shell-split (optional). Defaults = sphere (no angular restriction).
// USER_SPLIT_TYPE[n] ∈ 'sphere'|'hemi'|'third'; USER_SPLIT_IDX[n] = sector index;
// USER_SPLIT_AXIS[n] = [x,y,z]; USER_SPLIT_ROT[n] = angular offset (rad).
const SPLIT_TYPE = window.USER_SPLIT_TYPE || [];
const SPLIT_IDX  = window.USER_SPLIT_IDX  || [];
const SPLIT_AXIS = window.USER_SPLIT_AXIS || [];
const SPLIT_ROT  = window.USER_SPLIT_ROT  || [];
// USER_SPLIT_CYL_ORG[n] = [i,j,k] in CELLS: a point on the axis of the splitType-5 cylinder that
// bounds domain n. Omitted => box centre, which is what a single centred cable wants.
const SPLIT_CYL_ORG = window.USER_SPLIT_CYL_ORG || [];
let R_out = 0.5;   // au, unused legacy
let curvReg = (window.USER_CURV_REG !== undefined) ? window.USER_CURV_REG : 0.15;  // curvature regularization for free boundary
// Robin surface tension on the electron-electron interface: the natural boundary condition of
// the surface energy (beta/2) INT psi^2 dS is d(psi)/dn + beta*psi = 0, so nothing is imposed --
// adding the energy is enough. beta = 0 reproduces the framework exactly as before.
//
// STATUS: HALF IMPLEMENTED. Do not quote energies at beta > 0.
//
//   beta = 0 regression PASSED: ring_slide n=6 a=2.2 dr=1.2 phi=0 returns -3.36796, matching
//   the paper's sliding calculation and wire_coaxial's independent reproduction of it.
//
//   psi-side PASSED. First-order perturbation theory requires dE = (beta/2) INT psi^2 dS, so at
//   small beta the energy must rise linearly. Measured on that same configuration:
//        beta 0.05  dE 0.191   dE/beta 3.82
//        beta 0.10  dE 0.395   dE/beta 3.95
//        beta 0.20  dE 0.848   dE/beta 4.24
//   Sign right, and the ratio at 0.10 is 2.07 where 2.00 is exact -- so the face counting and
//   the factor of 1/2 are both correct.
//
//   BOUNDARY-SIDE MISSING, and the same numbers show it. dE/beta RISES, so E(beta) is convex.
//   It must be concave: E(beta) is a minimum over psi of quantities linear in beta, hence below
//   its tangent at zero. Convexity means the solver is not minimising the energy it reports --
//   because beta enters the psi equation and the energy sum but NOT the boundary motion, which
//   is still density balance plus curvReg and knows nothing of the surface energy it is being
//   charged for. The partition is optimal for beta=0 and merely EVALUATED at beta>0, and the
//   mismatch grows: +3.4% at beta 0.10, +11% at 0.20.
//
//   NOW COMPLETE. The boundary force was added and the concavity restored:
//
//        dE/beta        beta 0.10   beta 0.20    across
//        curvReg 0.10     3.636       3.608      -0.8%   concave
//        curvReg 0        3.970       3.887      -2.1%   concave, more strongly
//
//   against 3.93 / 4.01 / 4.27 -- rising 8.5% -- before the force was added. Every energy
//   also fell, by an amount growing with beta (0.037 at 0.10, 0.132 at 0.20), recovering
//   exactly the suboptimality the frozen partition had been carrying.
//
//   curvReg is now redundant for CONSISTENCY: beta supplies the same force, derived rather
//   than chosen, with the U^2 weighting and the zero at a flat interface. It still reduces
//   interface AREA -- dE/beta is 3.97 at curvReg=0 against 3.64 with it -- so a smoothed
//   boundary is genuinely cheaper, but keeping it means every absolute number carries an
//   unquantified extra smoothing. curvReg = 0 is the physical setting at finite beta.
//
//   (superseded note) the flip criterion in evolveBoundaryWGSL had to include the surface-energy change
//   when a cell changes hands -- of order (beta/2)[psi_j^2 nface_j - psi_i^2 nface_i] h^2,
//   normalised against the density-balance term it competes with. That also subsumes curvReg,
//   which is the same force with an arbitrary coefficient, no psi^2 weighting, and the wrong
//   zero: it vanishes at a three-exposed-face corner rather than at a flat interface.
let betaSurf = (window.USER_BETA !== undefined) ? window.USER_BETA : 0.0;
let Z = [..._uz];
let Ne = [..._uz];
const Z_orig = [..._uz];
const Ne_orig = [..._uz];

// Atom positions from interactive placement or defaults
const _atoms = window.USER_ATOMS || [
  { i: 80, j: 120, Z: 2, el: 'O' },
  { i: 100, j: 77, Z: 3, el: 'N' },
  { i: 120, j: 120, Z: 1, el: 'H' },
  { i: 100, j: 100, Z: 0, el: '' },
  { i: 100, j: 100, Z: 0, el: '' }
];
while (_atoms.length < MAX_ATOMS) _atoms.push({ i: N2, j: N2, Z: 0, el: '' });
const atomLabels = _atoms.map(a => a.el);
// Build unique nucleus list for V_KK (electrons on same nucleus share position)
// Z_eff = valence charge (core electrons screen full nuclear charge)
const _nucMap = new Map(); // key "i,j,k" -> { idx, Z_eff, elecIndices }
for (let e = 0; e < _atoms.length; e++) {
  const zEl = _atoms[e].Z;
  const zNucVal = Z_nuc[e] || 0;
  if (zEl === 0 && zNucVal === 0) continue;
  const a = _atoms[e];
  const k = a.k !== undefined ? a.k : N2;
  const key = a.i + "," + a.j + "," + k;
  // Z_eff for nuclear repulsion is Z_nuc, STRICTLY. The old `zNucVal || zEl` fell back to the
  // domain's ELECTRON count whenever Z_nuc was zero -- but Z_nuc = 0 is how a page says "this
  // entry carries no kernel", which is exactly what split siblings and lone-pair domains are.
  // h2o_split.html sets USER_Z_NUC = [2,0,1,1] intending an oxygen kernel of 2 and was getting 3;
  // a 4-lobe nitrogen with the kernel on lobe 0 was getting 5+1+1+2 = 9 instead of 5. The fallback
  // is never needed: Z_nuc defaults to Z when USER_Z_NUC is unset, so it is always meaningful.
  if (_nucMap.has(key)) { _nucMap.get(key).Z_eff += zNucVal; _nucMap.get(key).elecIndices.push(e); }
  else _nucMap.set(key, { idx: _nucMap.size, Z_eff: zNucVal, elecIndices: [e] });
}
const uniqueNuclei = [..._nucMap.values()]; // [{idx, Z_eff, elecIndices}, ...]
// Homogenised shells, grouped the same way the kernels are. A shell is a FIXED external charge,
// so it must enter V_KK as well as the electron potential K -- otherwise a kernel approaching a
// shelled atom feels the bare Z_nuc and none of the screening, which is the whole point of the
// shell. With q = Z_nuc the atom is neutral outside R and a passing proton must feel exactly zero.
const _shQ = window.USER_SHELL_Q || [], _shR = window.USER_SHELL_R || [];
for (const nuc of uniqueNuclei) {
  nuc.shQ = 0; nuc.shR = 0;
  for (const e of nuc.elecIndices) {
    if ((_shR[e] || 0) > 0 && (_shQ[e] || 0) !== 0) { nuc.shQ += _shQ[e]; nuc.shR = _shR[e]; }
  }
}
// Potential at distance d from a uniform shell of charge q at radius R (Newton): q/d outside,
// q/R inside. Exact against a POINT charge, which is the only case used here (one shelled atom).
function _shellPot(q, R, d) { return R > 0 && q !== 0 ? q / (d > R ? d : R) : 0; }
// Map electron index -> unique nucleus index
const elecToNuc = new Array(_atoms.length).fill(-1);
for (const nuc of uniqueNuclei) for (const e of nuc.elecIndices) elecToNuc[e] = nuc.idx;
let nucPos = _atoms.map(a => [a.i, a.j, a.k !== undefined ? a.k : N2]);
// Live getter so external readers always see the current nucPos array,
// even if it gets reassigned later (e.g., by restartWithPositions).
Object.defineProperty(window, '_nucPos', { get() { return nucPos; }, configurable: true });
const molNucPos = nucPos.map(p => [...p]);

let E_min = Infinity;
const PROTEIN_COUNT = window.USER_PROTEIN_COUNT || NELEC;  // atoms with force arrows
let screenAu = window.USER_SCREEN || 10;
let hGrid = screenAu / NN, h2v = hGrid * hGrid, h3v = hGrid * hGrid * hGrid;
const dv = window.USER_DV || (NELEC > 500 ? 0.01 : NELEC > 100 ? 0.03 : 0.12);  // smaller timestep for large systems
// half_dv carries the kinetic coefficient into the imaginary-time step: psi += half_d*lap + ...
// so scaling it scales the kinetic term the RELAXATION minimises. The diagnostic H.psi has its
// own copy (KIN_C below) and both must move together or the reported energy will not belong to
// the state produced. Default 0.5 reproduces the standard operator exactly.
let dtv = dv * h2v, half_dv = ((window.USER_KIN !== undefined) ? window.USER_KIN : 0.5) * dv;
// 2026-12-06 (review of ?pc): the potential relaxations (relaxPdirect, localBoxRelax: P += dt (lap/h^2 + 2 pi rho)) used the
// SAME dt as psi. Their checkerboard factor is 1 - 12 dv per sweep: divergent above dv = 1/6, 10 sweeps per step -- that,
// not psi, is why dv 0.24 / 0.30 went NaN at step 50 (psi itself is stable to dv 1/3). The potentials now get their own
// step, capped at dv 0.16; identical to before for every dv <= 0.16 (all earlier runs).
const DTP = Math.min(dv, 0.16) * h2v;
const CANVAS_SIZE = window.USER_CANVAS || 700;
const PX = CANVAS_SIZE / NN;
const INTERIOR = (NN - 1) * (NN - 1) * (NN - 1);
// R_SING: the radius at which a bare -Z/r well is clamped, since 1/r cannot be represented at the
// origin on a finite grid. There are no analytical inner-sphere corrections, so whatever is
// excluded here is simply absent from the energy.
//
// Tying the radius to the mesh -- the default 2*hGrid below -- makes the NUCLEAR POTENTIAL ITSELF
// a function of the discretisation: refine the grid and every well deepens. Absolute energies then
// drift with h, which is visible and easy to allow for. Less obviously, so do energy DIFFERENCES
// between configurations that place domain boundaries differently with respect to the nuclei: a
// wall lying ON a nucleus samples the clamped region, a wall lying BETWEEN nuclei does not, so the
// clamping error does not cancel between them. That is exactly the difference every corrugation
// measurement here is built on. Measured on the H7 chain at a = 2.0, E(d=0) - E(d=0.5) came out
// -0.1277 Ha at h = 0.143 and -0.0482 Ha at h = 0.125 -- a factor of 2.65 from a 12% change in
// mesh, with no physics in it.
//
// window.USER_R_SING pins the radius to an absolute value instead, so the potential is the same
// physical object at every mesh and a mesh ladder tests convergence rather than redefining the
// problem at each rung. It is still floored at two cells, below which the clamp is unresolved.
// Pseudopotential atoms (rc > 0) are unaffected either way: their cutoff is rc, already absolute,
// which is why the lithium-chain corrugation passed a mesh ladder where the bare-proton one does not.
const R_SING = Math.max(2 * hGrid, window.USER_R_SING || 0);
// ENERGY_INNER (DEFAULT ON since 2026-11-11; window.USER_ENERGY_INNER = 0 restores the old readout): the old energy reduce SKIPPED every cell within R_SING of its
// owner's nucleus (isInsideExcl uses max(rc, R_SING)), for bare atoms too -- but the U update never zeroes those
// cells (isInsideAnalytical is defined and never called), so their density is normalised and feels the clamped
// kernel while its V_eK and T are dropped from the REPORTED energy. The reported E is then not the functional
// being minimised. Measured 2026-11-11, H2 R=2 h=0.1 box 10 fixed: the weak path with a sharp w (which counts
// every cell) gave -1.1941 against the standard readout's -1.1362.  With this flag only pseudo-atom cores
// (rc > 0) are excluded, so the readout matches the update.
// With it, hard molecule.js gives H2 (R=2, h=0.1, box 10) E_bind 0.2251 against axisym's 0.2241 -- the 3D solver
// reproduces the hard model.  Every molecule.js energy recorded before this date omitted the inner spheres.
const ENERGY_INNER = !(typeof window !== 'undefined' && window.USER_ENERGY_INNER === 0);
console.log('molecule.js energy readout: inner r<R_SING spheres ' + (ENERGY_INNER ? 'COUNTED (default)' : 'SKIPPED (old readout)'));
// USER_KIN: the coefficient of the kinetic term, normally 1/2 from hbar^2/2m. Raising it penalises
// density gradients, i.e. makes the charge stiffer against being modulated -- a stand-in for the
// degeneracy pressure this construction lacks (C = 0), and a way to test whether the corrugation is
// set by the stiffness-versus-modulation competition. Not a physical knob: it corresponds to a
// lighter carrier, and it rescales every length in the problem, so read trends, not totals.
const KIN_C = (window.USER_KIN !== undefined) ? window.USER_KIN : 0.5;
// KIN_S applies to domains with label >= FIRST_SHELL -- the outer shell in the coaxial wire, so the
// carriers can be stiffened against axial modulation while the cores keep the physical coefficient.
// Defaults reproduce the standard operator exactly: KIN_S = KIN_C and FIRST_SHELL beyond any label.
const KIN_S = (window.USER_KIN_SHELL !== undefined) ? window.USER_KIN_SHELL : KIN_C;
// Per-domain half_d for the RELAXATION step (the diagnostic has its own copy above). dv is set
// by the caller from the LARGER coefficient so both stay inside the explicit-step limit 1/6.
const HD_C = KIN_C * dv, HD_S = KIN_S * dv;
const FIRST_SHELL = (window.USER_FIRST_SHELL !== undefined) ? window.USER_FIRST_SHELL : 999999;
const W_CUTOFF = window.USER_W_CUTOFF || 0;  // smooth ψ cutoff near other nuclei (au), 0 = off
// Detect if any bare nuclei exist (Z=0, Z_nuc>0) at compile time
// Exclude a cell from EVERY pseudopotential core, not just its own domain's.
//
// isInsideRc originally tested only atoms[lbl] plus bare nuclei, so a cell belonging to domain
// A but lying inside neighbouring core B (which carries an electron, Z>0) was NOT excluded --
// A's density flowed into B's core and collected its attraction. That is invisible in a
// configuration where every domain contains its own core, and decisive in one where a wall
// passes THROUGH a core: at d = 0.5 every core is split between two domains, the "own atom" is
// a full spacing away, and the exclusion never fires on either half. It is very likely why the
// bond-centred registry came out below the atom-centred one.
//
// Note what this means for the controls: a systematic error that respects the lattice symmetry
// passes translation covariance, reflection pairs and mesh convergence alike. Those controls
// verify self-consistency, never correctness.
//
// Off by default so the change can be MEASURED against the old behaviour rather than assumed.
const FULL_RC = !!window.USER_FULL_RC;
// s-NODE (2026-11-24, USER_SNODE): the 2s node cost of orthogonality to a frozen 1s^2. On the r_c sphere (r_c = the 2s
// node radius) each domain's u must have ZERO area-mean over its own shell cells (faces onto core-excluded cells): the
// l=0 part vanishes, p-like parts stay free. Enforced by projection at every normalisation. Off by default.
// USER_FCORE_ZETA / USER_FCORE_ZVAL: frozen-core screening -- every entry with r_c > 0 adds (Z_nuc/ZVAL)*2e^{-2 zeta r}
// (zeta + 1/r) to K, the potential of a hydrogenic 1s^2 with exponent zeta (ZVAL = the atom's valence charge, so its
// co-located entries sum to one 1s^2). Off (0) by default. Axisym prototypes: scratchpad lih_s.py, beh2_s.py, xh_s.py.
const SNODE = !!window.USER_SNODE;
const FCORE_ZETA = window.USER_FCORE_ZETA || 0.0;
const FCORE_ZVAL = window.USER_FCORE_ZVAL || 4.0;
const SN_SCALE = 262144.0;
// USER_VPAULI (2026-11-26): local PAULI pseudopotential for a vW valence, runs_cc/pauli_pp.py. A list of Gaussians
// [[A, a], ...] (Ha, bohr): every entry index in USER_VPAULI_IDX gets K -= (Z_nuc/USER_VPAULI_ZVAL) * sum A exp(-(r/a)^2),
// so its co-located entries together carry the whole repulsive V_P (soft replacement for the hard r_c; run with r_c = 0).
// K feeds the update AND the energy readout, so E includes int V_P rho. NOT in the nuclear force (fixed geometry only).
const VPAULI = window.USER_VPAULI || null, VPAULI_IDX = window.USER_VPAULI_IDX || [], VPAULI_ZVAL = window.USER_VPAULI_ZVAL || 6.0;
const vpauliTermWGSL = (rexpr) => (VPAULI && VPAULI_IDX.length) ? `
    if (${VPAULI_IDX.map(function (i) { return 'n == ' + i + 'u'; }).join(' || ')}) {
      let rp = ${rexpr};
      Kval -= (Zn / ${VPAULI_ZVAL.toFixed(4)}) * (${VPAULI.map(function (g) { return Number(g[0]).toFixed(6) + ' * exp(-(rp * rp) / ' + (g[1] * g[1]).toFixed(6) + ')'; }).join(' + ')});
    }` : '';
if (VPAULI) console.log('molecule.js USER_VPAULI on entries ' + VPAULI_IDX.join(',') + ': ' + JSON.stringify(VPAULI) + ' zval ' + VPAULI_ZVAL);
const fcoreTermWGSL = (rexpr) => FCORE_ZETA > 0 ? `
    if (atoms[n].rc > 0.0) {
      let rf = ${rexpr};
      Kval += (Zn / ${FCORE_ZVAL.toFixed(4)}) * 2.0 * exp(-2.0 * ${FCORE_ZETA.toFixed(6)} * rf) * (${FCORE_ZETA.toFixed(6)} + 1.0 / rf);
    }` : '';
// USER_MULTI_OCC: keep (Z_eff-1)/Z_eff of a multi-occupancy domain's own potential, which is the
// intra-atomic pair repulsion the i!=j exclusion otherwise throws away with the self-interaction.
// MULTI_OCC: a domain of N electrons feels (N-1)/N of its own Hartree field, so a pair counts its one pair
// (the n(n-1)/2 rule). DEFAULT ON since 2026-11-11: without it a 2-electron domain has NO repulsion between its
// own electrons, in the update and the energy (He as one pair: ~-4.0 instead of ~-2.86). USER_MULTI_OCC = false
// restores the old behaviour.
const MULTI_OCC = !(window.USER_MULTI_OCC === false);
// ?rcloopoff=1 (2026-12-15): TIMING DIAGNOSTIC ONLY, physics wrong: drops the per-cell loop over all entries (other cores, bare
// nuclei) from isInsideRc, to measure its cost (whole chignolin: 7 calls x 369 entries per cell per update).
const RC_LOOP_OFF = new URLSearchParams(location.search).get('rcloopoff') === '1';
// 2026-12-15 SPEED: the core test runs 7x per cell per update (own cell + 6 neighbours). It looped over ALL NELEC entries
// (whole chignolin: 369 -> ~80% of the step, queue125: 11.2 s -> 2.4 s per 2-step frame without it). Entries on one nucleus
// share its position and r_c, so test each distinct core ONCE: CORE_LIST = one entry index per (position, r_c), unrolled
// with constant indices (positions are still read from atoms[], so moving nuclei are followed). Same cells excluded.
const CORE_LIST = (function () {
  const seen = {}, out = [];
  for (let n = 0; n < NELEC; n++) {
    if (!(r_cut[n] > 0) || !((Z_nuc[n] || 0) > 0)) continue;
    const a = _atoms[n] || {}, key = [a.i, a.j, a.k === undefined ? 'c' : a.k, r_cut[n]].map(v => typeof v === 'number' ? v.toFixed(4) : String(v)).join(',');
    if (seen[key]) continue; seen[key] = 1; out.push(n);
  }
  return out;
})();
// a LOOP over a function-local index array (unrolling 77 tests into every inlined call stalled shader compilation on
// whole chignolin: no GPU init within 400 s, queue126)
const CORE_ARR = CORE_LIST.length ? `var coreIdx = array<u32, ${CORE_LIST.length}>(${CORE_LIST.map(n => n + 'u').join(', ')});` : '';
const rcAllLoopWGSL = (FULL_RC && !RC_LOOP_OFF && CORE_LIST.length) ? `
  ${CORE_ARR}
  for (var t: u32 = 0u; t < ${CORE_LIST.length}u; t++) {
    let nrc = coreIdx[t];
    if (atoms[nrc].rc > 0.0 && atoms[nrc].Z_nuc > 0.0) {
      if (distToAtom(ci, cj, ck, nrc) < atoms[nrc].rc) { return true; }
    }
  }
` : '';
// 2026-12-15 CORE MASK: one u32 per cell (1 = inside some distinct core), computed by a GPU pass over CORE_LIST whenever the
// atoms buffer is rewritten (fillAtomBuf), read by isInsideRc in the update and the preconditioner instead of the loop.
// ?coremask=0 keeps the loop (for comparison). Chebyshev-ITP and LOBPCG shaders keep the loop.
const CORE_MASK = FULL_RC && !RC_LOOP_OFF && CORE_LIST.length > 0 && new URLSearchParams(location.search).get('coremask') !== '0';
const rcMaskWGSL = CORE_MASK ? `
  if (coreMask[(ci * p.S + cj) * p.S + ck] != 0u) { return true; }
` : '';
const coreMaskDeclWGSL = (b) => CORE_MASK ? `@group(0) @binding(${b}) var<storage, read> coreMask: array<u32>;` : '';
let coreMaskBuf = null, coreMaskPL = null, coreMaskBG = null;
if (FULL_RC) console.log('core test: ' + CORE_LIST.length + ' distinct cores (of ' + NELEC + ' entries) per cell' + (RC_LOOP_OFF ? ' -- OFF (rcloopoff, timing only)' : ''));

const HAS_BARE_NUCLEI = (function() {
  const zn = window.USER_Z_NUC || _uz.map(z => z);
  for (let i = 0; i < _uz.length; i++) {
    if (_uz[i] === 0 && (zn[i] || 0) > 0) return true;
  }
  return false;
})();

// 2D dispatch to handle >65535 workgroups (300^3 grid needs ~104K)
const DISPATCH_X = 256;  // workgroups in x dimension (fixed)
const THREADS_X = DISPATCH_X * 256;  // 65536 total x-threads
function dispatchLinear(pass, totalCells) {
  const wg = Math.ceil(totalCells / 256);
  if (wg <= 65535) {
    pass.dispatchWorkgroups(wg);
  } else {
    pass.dispatchWorkgroups(DISPATCH_X, Math.ceil(wg / DISPATCH_X));
  }
}

// ?spf=N (2026-12-14): steps per frame. Every per-frame action (beta update ?betasc, change monitor ?chg, stop test) runs at
// most once per frame, so ?betasc below the frame length (50 here) did nothing (queue113: betasc 5/10/30 identical step for step).
if (new URLSearchParams(location.search).get('spf') && window.USER_STEPS_PER_FRAME === undefined) window.USER_STEPS_PER_FRAME = +new URLSearchParams(location.search).get('spf');
const STEPS_PER_FRAME = window.USER_STEPS_PER_FRAME || (NELEC <= 5 ? 50 : NELEC <= 15 ? 50 : NELEC <= 30 ? 50 : NELEC <= 100 ? 5 : 2);
const W_STEPS_PER_FRAME = Math.max(1, STEPS_PER_FRAME);  // match U steps per frame
const BOUNDARY_INTERVAL = 20;
// 2026-12-06: ?normint=k (USER_NORM_INTERVAL). Between normalisations the plain update grows psi by (1 - dt eps) per step
// (~3% in density over 20 steps); the potentials relax from that grown density and the run settles with P ~1-2% high
// (the V_ee over-count, ~0.37 Ha in formaldehyde, that check_energy finds and a psi-held relax removes). The ?pc step
// has no growth (sigma shift) and showed 0.03 Ha. normint=1 tests the same cure on the plain path (mol_fast: normint=1).
const NORM_INTERVAL = Math.max(1, (window.USER_NORM_INTERVAL | 0) || 20);
const POISSON_INTERVAL = window.USER_POISSON_INTERVAL || 50;
// Direct per-electron Poisson solve is the default up to 30 entries (2026-11-14). The total-Poisson+SIC path
// under-counts V_ee by several Ha (CH4 ~2.5): P_total walls held at 0 (initPdirect's far-field fix never
// carried over), Jacobi weight 0.3333 (screened Poisson), SIC self-solve under-converged with a wrong-signed
// coarse step, V-cycle trigger never fires (s < STEPS_PER_FRAME = POISSON_INTERVAL). Above 30 entries that
// path is still used for speed; its energies and forces are NOT validated.
// LOCAL path (USER_POT_LOCAL, in development 2026-11-14): one P_total with far-field walls relaxed by p5, minus each
// domain's self-potential solved on a small box around it (rho_m has compact support). Cost ~ a few full-grid passes,
// memory one grid -- not one per electron. Step 1: P_total only (LOCAL_SELF=false keeps the self-repulsion in).
// URL switches for ANY page (2026-11-14), used only when the page did not set the window variable itself:
// ?pot=local|direct|sic, ?nodyn=1 (nuclei held), ?dumpat=STEP&dump=NAME[&dumpport=] (state to tools/check_energy.py)
const _MQ = new URLSearchParams(location.search);
if (_MQ.get('pot') === 'local' && window.USER_POT_LOCAL === undefined) window.USER_POT_LOCAL = true;
if (_MQ.get('pot') === 'direct' && window.USER_DIRECT_POTHER === undefined) window.USER_DIRECT_POTHER = true;
if (_MQ.get('pot') === 'sic' && window.USER_DIRECT_POTHER === undefined) window.USER_DIRECT_POTHER = false;
const USE_LOCAL_POT = window.USER_POT_LOCAL === true;
const LOCAL_SELF = window.USER_LOCAL_SELF !== false;
const USE_DIRECT_POTHER = USE_LOCAL_POT ? false : (window.USER_DIRECT_POTHER !== undefined) ? window.USER_DIRECT_POTHER : (NELEC <= 30);
if (!USE_DIRECT_POTHER && !USE_LOCAL_POT) console.warn('molecule.js: NELEC=' + NELEC + ' uses the total-Poisson+SIC path; V_ee is known to be under-counted there (not validated).');
// WEAK INTERFACE (opt-in, window.USER_WEAK_W = n): mol_fast's weak Neumann on molecule.js's partition. Each
// electron m carries its OWN amplitude u_m and weight w_m; w_m is the label indicator chi_m smoothed by n
// linear passes, so sum_m w_m = 1 (a partition of unity) and the ramp is ~sqrt(n) cells wide. Update as in
// mol_fast: u += HD_C * sum_faces (u_nb - u_c)(w_nb + w_c)/2 + dt (K - V_other) u w;  density w u^2 in the
// norm, the Poisson source and the energy (mol_fast wd=1 + wkinw=1, the consistent functional).
// The owner field U = u_label is assembled every step, so label flips, viewer and readouts are unchanged.
// NOTE (axisym, 2026-11-11): with a ONE-cell ramp and density w u^2 this is identical to hard Neumann (the
// overhang cell has zero weight and a free amplitude); the weak effect needs n >= 1 smoothing passes.
// Requires the direct per-electron Poisson path; Chebyshev and LOBPCG are disabled.
// USER_WEAK_W < 0 runs the weak path with ZERO smoothing passes (w = the sharp label indicator): the CONTROL,
// which must reproduce hard Neumann.
const WEAK_REQ = (typeof window !== 'undefined' && window.USER_WEAK_W) ? (window.USER_WEAK_W | 0) : 0;
const WEAK_W = Math.max(0, WEAK_REQ);
const WEAK = WEAK_REQ !== 0 && USE_DIRECT_POTHER && N_ELECTRONS > 1;
if (WEAK_REQ !== 0) console.log('WEAK interface: ' + (WEAK ? ('ON, ' + WEAK_W + ' smoothing passes') : 'REQUESTED BUT OFF (needs the direct Poisson path and >1 electron)'));
const SIC_INTERVAL = NELEC <= 15 ? 1 : NELEC <= 30 ? 5 : 999999;  // SIC in dynamics to remove self-interaction from wavefunction evolution
const SIC_JACOBI = NELEC <= 15 ? 50 : 10;

// === Nuclear dynamics state ===
const N_MOVE = window.USER_N_MOVE || 10;  // electronic steps between nuclear moves
const DT_NUC = window.USER_DT_NUC || (NELEC <= 5 ? 2.0 : NELEC > 200 ? 0.2 : 0.8);  // au
const NUC_SUBSTEPS = window.USER_NUC_SUBSTEPS || (NELEC <= 5 ? 2 : 1);
const DAMPING = window.USER_DAMPING || 0.98;       // light damping
const MAX_VEL = NELEC <= 5 ? 0.3 : NELEC > 200 ? 0.03 : 0.1;  // au/au_time
let forceScale = window.USER_FORCE_SCALE || 1.0;       // adjustable via slider/keys
// Langevin thermostat: gamma = friction, kT = target temperature in Hartree
// T(K) = kT * 315775.  Room temp 300K → kT = 0.00095 Ha.  Set USER_TEMPERATURE_K to enable.
const LANGEVIN_GAMMA = window.USER_LANGEVIN_GAMMA || 0.01;  // friction coefficient (au^-1)
let langevinKT = 0;  // 0 = thermostat off (pure damping)
if (window.USER_TEMPERATURE_K) {
  langevinKT = window.USER_TEMPERATURE_K / 315775.0;
  console.log("Langevin thermostat: T=" + window.USER_TEMPERATURE_K + " K, kT=" + langevinKT.toExponential(3) + " Ha, gamma=" + LANGEVIN_GAMMA);
}
// Expose for runtime temperature control (slider)
Object.defineProperty(window, 'langevinKT', {
  get() { return langevinKT; },
  set(v) { langevinKT = v; }
});
let boundarySpeed = 0.5;    // dt_w for free boundary evolution
let nucVel = Array.from({length: MAX_ATOMS}, () => [0, 0, 0]);
Object.defineProperty(window, '_nucVel', { get() { return nucVel; }, configurable: true });
// Apply initial velocities if specified
if (window.USER_INIT_VEL) {
  for (let a = 0; a < window.USER_INIT_VEL.length && a < MAX_ATOMS; a++) {
    nucVel[a] = [...window.USER_INIT_VEL[a]];
  }
}
let nucForce = Array.from({length: MAX_ATOMS}, () => [0, 0, 0]);
let nucForceElec = Array.from({length: MAX_ATOMS}, () => [0, 0, 0]);
let nucForceNuc = Array.from({length: MAX_ATOMS}, () => [0, 0, 0]);
let nucForceTotal = Array.from({length: MAX_ATOMS}, () => [0, 0, 0]);
window._nucForceTotal = nucForceTotal;
// Published for DOM-visible progress reporting: AppleScript cannot read page globals, so a driver
// has no way to tell a slow run from a stalled one unless the PAGE writes these somewhere visible.
Object.defineProperty(window, '_dynOn', { get() { return dynamicsEnabled; }, configurable: true });
window._nucForce = nucForce;          // what the INTEGRATOR actually uses (4839); the total above is a display copy
window._nucForceElec = nucForceElec;
window._nucForceNuc  = nucForceNuc;
let nucStepCount = 0, dynamicsEnabled = (window.USER_DYNAMICS || false) && !(new URLSearchParams(location.search).get('nodyn') === '1');
Object.defineProperty(window, '_nucStepCount', { get() { return nucStepCount; }, configurable: true });
// USER_NUC_MASS overrides the element table with a single mass in proton units, for runs
// where the nuclei are moved to MEASURE a lattice frequency rather than to do chemistry.
// The table is keyed by domain charge, not atomic number, so a +3 kernel picks up nitrogen's
// mass (14) whether or not the system is lithium -- harmless for relaxation, wrong by a
// factor of two for a frequency, since nu goes as M^(-1/2).
function nucMass(z) {
  if (window.USER_NUC_MASS) return window.USER_NUC_MASS * 1836;
  return ({1:1, 2:16, 3:14, 4:12}[z] || 1) * 1836;
}

// Multigrid coarse grid
if (NN % 2 !== 0) throw new Error("NN must be even for multigrid");
const NC = Math.floor(NN / 2);
const SC = NC + 1, SC2 = SC * SC, SC3 = SC * SC * SC;
const INTERIOR_C = (NC - 1) * (NC - 1) * (NC - 1);

// Energy reduce: 6 values (T, V_eK, V_ee, dipX, dipY, dipZ) — REDUCE_WG=128 (6*128*4 = 3072 bytes shared mem)
const REDUCE_WG = 128;
// Fixed-point atomic norm accumulation. The OLD form, u32(rho*h^3*2^24), TRUNCATED every cell: it lost half a
// unit of 2^-24 per cell on average and every cell below one unit entirely. On N=200 (8e6 cells) a diffuse density
// lost several percent of its norm, the normaliser then scaled u UP, and T and V_eK were inflated by the same factor:
// pseudo-Li (Z 1, r_c 1.6, box 20, h 0.1) read -0.2401 against -0.2245 from an independent 3D FD solve of the same
// staircase problem and -0.2252 exact radial (2026-11-11). Now: round to nearest, and the largest power-of-two scale
// that keeps 2x headroom for the biggest domain charge in u32. USER_NORM_LEGACY = true restores the old readout.
const NORM_LEGACY = !!window.USER_NORM_LEGACY;
const _maxDomZ = Math.max(1, ..._uz.map(z => Math.abs(z) || 0));
const NORM_SCALE = NORM_LEGACY ? 16777216.0 : Math.pow(2, Math.min(30, Math.floor(Math.log2(4294967295 / (2 * _maxDomZ)))));
const NORM_INV_SCALE = 1.0 / NORM_SCALE;
const NORM_RND = NORM_LEGACY ? '0.0' : '0.5';
console.log('molecule.js norms: scale 2^' + Math.log2(NORM_SCALE) + (NORM_LEGACY ? ' TRUNCATED (legacy)' : ' rounded'));

// ===== WGSL SHADERS =====

// WGSL helper: compute linear cell index from 2D dispatch
const cellIdxWGSL = `
fn cellIdx(gid: vec3<u32>) -> u32 {
  return gid.x + gid.y * ${THREADS_X}u;
}`;

// Param struct: 16 common fields = 64 bytes. Atom data in separate storage buffer.
const PARAM_BYTES = 80;   // 20 fields; was 64 before beta was added
const paramStructWGSL = `
struct P {
  NN: u32, S: u32, S2: u32, S3: u32,
  N2: u32, dt_w: f32, curvReg: f32, TWO_PI: f32,
  h: f32, h2: f32, inv_h: f32, inv_h2: f32,
  dt: f32, half_d: f32, h3: f32, sliceK: u32,
  beta: f32, fieldX: f32, betaInter: f32, betaIso: f32,
}`;

const ATOM_STRIDE = 25; // 8 base + 6 split + 3 cylinder origin + 2 shell (q,R) + 1 homog flag + betaD + betaFl + pairId + wallCls + cxFac
const ATOM_BUF_BYTES = MAX_ATOMS * ATOM_STRIDE * 4;
const atomStructWGSL = `
struct Atom {
  posI: f32, posJ: f32, posK: f32, Z: f32,
  rc: f32, Z_nuc: f32, initZeff: f32, initRcut: f32,
  splitType: u32, splitIdx: u32, splitAxX: f32, splitAxY: f32,
  splitAxZ: f32, splitRot: f32,
  cylOX: f32, cylOY: f32, cylOZ: f32,
  shellQ: f32, shellR: f32, homog: f32,
  betaD: f32, betaFl: f32,   // 2026-11-25: this domain's Robin beta (USER_BETA_D, default ?beta); betaFl 1 = no beta wall force
  pairId: f32,               // 2026-11-25: USER_PAIR_ID; two domains with the same id > 0 are one singlet pair split in two: their wall is free
  wallCls: f32, cxFac: f32,  // 2026-12-04: USER_WALL_CLS (1 = C sector, 2 = N/O sector, 0 other); a wall between classes 1 and 2 has weight cxFac (?betacx)
}
// Surface-energy weight of the wall between domains a and b (2026-11-18). 0 inside one domain. With
// inter = 0 every other domain counts (the original rule). With ?betainter (USER_BETA_INTER) only walls
// between DIFFERENT atoms count: entries whose kernels sit at the same point (one atom's sectors/pairs)
// share free walls at beta = 0.
fn betaW(a: u32, b: u32, A: Atom, B: Atom, inter: f32) -> f32 {
  if (a == b) { return 0.0; }
  if (A.pairId > 0.5 && abs(A.pairId - B.pairId) < 0.5) { return 0.0; }   // inside one singlet pair (2split): free
  // C|X wall (2026-12-04, ?betacx=f): between a C sector and an N or O sector the Pauli cost carries the factor f
  let wcx = select(1.0, A.cxFac, A.wallCls > 0.5 && B.wallCls > 0.5 && abs(A.wallCls - B.wallCls) > 0.5);
  if (inter == 0.0) { return wcx; }
  if (abs(A.posI - B.posI) + abs(A.posJ - B.posJ) + abs(A.posK - B.posK) > 0.01) { return wcx; }
  return 0.0;
}
// Wall area carried by one cell, in units of h^2 (2026-11-18). Counting faces measures a wall's area in the L1
// norm: exact for a wall in a grid plane, sqrt2 too large at 45 deg, sqrt3 on the cube diagonal. With iso != 0 the
// face count is scaled by |g|_2/|g|_1, g = (f_ip - f_im, f_jp - f_jm, f_kp - f_km) the six-neighbour wall normal,
// which is exact for any flat wall (a staircase cell on x+y+z=c has three faces and area sqrt3 per sqrt3 h^2 of wall).
// Where g cancels (a sheet one cell thick) the plain count is kept.
fn betaArea(fip: f32, fim: f32, fjp: f32, fjm: f32, fkp: f32, fkm: f32, iso: f32) -> f32 {
  let n = fip + fim + fjp + fjm + fkp + fkm;
  if (iso == 0.0 || n == 0.0) { return n; }
  let gx = fip - fim; let gy = fjp - fjm; let gz = fkp - fkm;
  let g1 = abs(gx) + abs(gy) + abs(gz);
  if (g1 < 0.5) { return n; }
  return n * sqrt(gx*gx + gy*gy + gz*gz) / g1;
}`;

// Angular shell-split test (ported from mol_fast.js). A split sibling only owns
// grid cells inside its angular sector around its (shared) nucleus. Requires an
// `atoms` storage binding in the including shader. splitType: 0/1=sphere(none),
// 2=hemi, 3=third(120° sectors). dx,dy,dz = cell − nucleus (au); r = |d|.
const inSplitWGSL = `
fn inSplitAtom(dx: f32, dy: f32, dz: f32, r: f32, n: u32) -> bool {
  let st = atoms[n].splitType;
  if (st <= 1u || r < 1e-6) { return true; }
  if (st == 6u) { return true; }   // absolute half-space: enforced in cellSectorOK, not here
  // 10 = HALF-SPACE bounded by a plane PERPENDICULAR to the axis at signed distance splitRot (au) from this atom's
  // nucleus (not through it, unlike 2): idx 0 owns dotp < splitRot, idx 1 owns dotp >= splitRot. Two atoms given
  // offsets to the SAME absolute plane are separated by it -- a fixed ionic interface (Li+ | H-) whose position is a
  // variational parameter instead of the density-continuity rule.
  if (st == 10u) {
    let axL10 = max(sqrt(atoms[n].splitAxX*atoms[n].splitAxX + atoms[n].splitAxY*atoms[n].splitAxY + atoms[n].splitAxZ*atoms[n].splitAxZ), 1e-12);
    let d10 = (dx*atoms[n].splitAxX + dy*atoms[n].splitAxY + dz*atoms[n].splitAxZ) / axL10;
    if (atoms[n].splitIdx == 0u) { return d10 < atoms[n].splitRot; }
    return d10 >= atoms[n].splitRot;
  }
  let axL = max(sqrt(atoms[n].splitAxX*atoms[n].splitAxX + atoms[n].splitAxY*atoms[n].splitAxY + atoms[n].splitAxZ*atoms[n].splitAxZ), 1e-12);
  let a0 = atoms[n].splitAxX/axL; let a1 = atoms[n].splitAxY/axL; let a2 = atoms[n].splitAxZ/axL;
  let dotp = dx*a0 + dy*a1 + dz*a2;
  if (st == 2u) {
    if (atoms[n].splitIdx == 0u) { return dotp < 0.0; }
    return dotp >= 0.0;
  }
  // 11 = CONE: idx 1 owns the cone about +axis with cos(half-angle) = splitRot (default 1/3, half-angle 70.53 deg,
  // one third of the solid angle -- the single of a 2hom+1 shell); idx 0 owns the rest (the 2hom pair, 2/3).
  if (st == 11u) {
    var cc11 = atoms[n].splitRot;
    if (cc11 == 0.0) { cc11 = 0.33333333; }
    if (atoms[n].splitIdx == 1u) { return dotp >= cc11 * r; }
    return dotp < cc11 * r;
  }
  // 9 = BOND + TWO BACK (3-split of an outer shell along a bond): idx 0 owns the half-space facing +axis
  // (the bond); idx 1 and 2 share the back half, divided by a plane CONTAINING the axis (e1 as in 'third',
  // rotated by splitRot). Every lobe is a 1e domain -- the 3D form of the axisym 2hom-back | 1-bond.
  if (st == 9u) {
    if (atoms[n].splitIdx == 0u) { return dotp >= 0.0; }
    if (dotp >= 0.0) { return false; }
    var f1x: f32; var f1y: f32; var f1z: f32;
    if (abs(a2) < 0.9) { f1x = a1; f1y = -a0; f1z = 0.0; } else { f1x = 0.0; f1y = a2; f1z = -a1; }
    let f1L = max(sqrt(f1x*f1x+f1y*f1y+f1z*f1z), 1e-12);
    f1x = f1x/f1L; f1y = f1y/f1L; f1z = f1z/f1L;
    let f2x = a1*f1z - a2*f1y; let f2y = a2*f1x - a0*f1z; let f2z = a0*f1y - a1*f1x;
    let side = cos(atoms[n].splitRot) * (dx*f1x + dy*f1y + dz*f1z) + sin(atoms[n].splitRot) * (dx*f2x + dy*f2y + dz*f2z);
    if (atoms[n].splitIdx == 1u) { return side >= 0.0; }
    return side < 0.0;
  }
  if (st == 3u) {
    let px = dx - dotp*a0; let py = dy - dotp*a1; let pz = dz - dotp*a2;
    var e1x: f32; var e1y: f32; var e1z: f32;
    if (abs(a2) < 0.9) { e1x = a1; e1y = -a0; e1z = 0.0; } else { e1x = 0.0; e1y = a2; e1z = -a1; }
    let e1L = max(sqrt(e1x*e1x+e1y*e1y+e1z*e1z), 1e-12);
    e1x = e1x/e1L; e1y = e1y/e1L; e1z = e1z/e1L;
    let e2x = a1*e1z - a2*e1y; let e2y = a2*e1x - a0*e1z; let e2z = a0*e1y - a1*e1x;
    let pe1 = px*e1x + py*e1y + pz*e1z;
    let pe2 = px*e2x + py*e2y + pz*e2z;
    var th = atan2(pe2, pe1) - atoms[n].splitRot;
    if (th < -3.14159265) { th = th + 6.28318530; }
    if (th >  3.14159265) { th = th - 6.28318530; }
    let sector = u32(floor((th + 3.14159265) / 2.09439510)) % 3u;
    return sector == atoms[n].splitIdx;
  }
  // 12 = QUADRANT: four 90 deg wedges about the axis (same frame and rot convention as 3). Sector k covers
  // th - rot in [-pi + k pi/2, -pi + (k+1) pi/2). Added 2026-11-13 for square-planar CH4 (D4h vs Td).
  if (st == 12u) {
    let qx = dx - dotp*a0; let qy = dy - dotp*a1; let qz = dz - dotp*a2;
    var f1x: f32; var f1y: f32; var f1z: f32;
    if (abs(a2) < 0.9) { f1x = a1; f1y = -a0; f1z = 0.0; } else { f1x = 0.0; f1y = a2; f1z = -a1; }
    let f1L = max(sqrt(f1x*f1x+f1y*f1y+f1z*f1z), 1e-12);
    f1x = f1x/f1L; f1y = f1y/f1L; f1z = f1z/f1L;
    let f2x = a1*f1z - a2*f1y; let f2y = a2*f1x - a0*f1z; let f2z = a0*f1y - a1*f1x;
    var tq = atan2(qx*f2x + qy*f2y + qz*f2z, qx*f1x + qy*f1y + qz*f1z) - atoms[n].splitRot;
    if (tq < -3.14159265) { tq = tq + 6.28318530; }
    if (tq >  3.14159265) { tq = tq - 6.28318530; }
    let sq = u32(floor((tq + 3.14159265) / 1.57079633)) % 4u;
    return sq == atoms[n].splitIdx;
  }
  // 13 = C2v FOUR DIRECTIONS (an sp3 centre bent to an H-X-H angle): nearest of four unit vectors. Axis a = the
  // bond bisector, e1 as in 'third' (in the bond plane), e2 = a x e1. idx 0,1 = bonds  cos(hb) a +- sin(hb) e1,
  // hb = splitRot = half the bond angle; idx 2,3 = lone pairs  -cos(hl) a +- sin(hl) e2, hl = half the lone-pair
  // angle, carried in cylOX (that field is read only by splitType 5). hb = hl = 54.7356 deg is splitType 4
  // exactly. Added 2026-11-14 for the H2O angle with explicit 2hom lone pairs.
  if (st == 13u) {
    var g1x: f32; var g1y: f32; var g1z: f32;
    if (abs(a2) < 0.9) { g1x = a1; g1y = -a0; g1z = 0.0; } else { g1x = 0.0; g1y = a2; g1z = -a1; }
    let g1L = max(sqrt(g1x*g1x+g1y*g1y+g1z*g1z), 1e-12);
    g1x = g1x/g1L; g1y = g1y/g1L; g1z = g1z/g1L;
    let g2x = a1*g1z - a2*g1y; let g2y = a2*g1x - a0*g1z; let g2z = a0*g1y - a1*g1x;
    // twist (2026-11-19, ethene torsion): rotate the frame about the axis by cylOY (radians; every splitType-13 driver
    // passes USER_SPLIT_CYL_ORG = [hl, 0, 0], so the default is 0 = no twist)
    let tw13 = atoms[n].cylOY; let ct13 = cos(tw13); let st13 = sin(tw13);
    let v1 = (dx*g1x + dy*g1y + dz*g1z) / r;
    let v2 = (dx*g2x + dy*g2y + dz*g2z) / r;
    let u1 = ct13 * v1 + st13 * v2;
    let u2 = -st13 * v1 + ct13 * v2;
    let ua = dotp / r;
    let hb = atoms[n].splitRot; let hl = atoms[n].cylOX;
    var d13: array<f32, 4>;
    d13[0] = cos(hb)*ua + sin(hb)*u1;
    d13[1] = cos(hb)*ua - sin(hb)*u1;
    d13[2] = -cos(hl)*ua + sin(hl)*u2;
    d13[3] = -cos(hl)*ua - sin(hl)*u2;
    var b13: u32 = 0u; var bd13: f32 = d13[0];
    for (var k13: u32 = 1u; k13 < 4u; k13 = k13 + 1u) { if (d13[k13] > bd13) { bd13 = d13[k13]; b13 = k13; } }
    return b13 == atoms[n].splitIdx;
  }
  // 14 = CELLS: NEAREST OF m GIVEN DIRECTIONS (2026-12-01, the atom model's valence cells carried into the molecule).
  // The m sibling entries of one atom are CONTIGUOUS; each stores its own cell direction in splitAx and the group in
  // cylOX = index of the first sibling, cylOY = m. A cell (grid point) belongs to the sibling whose direction makes the
  // smallest angle with it (ties to the lower index). Any m >= 2: octahedron (O 2+6), trigonal bipyramid (N 2+5), ...
  if (st == 14u) {
    let f14 = u32(atoms[n].cylOX + 0.5); let m14 = u32(atoms[n].cylOY + 0.5);
    var b14: u32 = f14; var bd14: f32 = -1e30;
    for (var k14: u32 = f14; k14 < f14 + m14; k14 = k14 + 1u) {
      let L14 = max(sqrt(atoms[k14].splitAxX*atoms[k14].splitAxX + atoms[k14].splitAxY*atoms[k14].splitAxY + atoms[k14].splitAxZ*atoms[k14].splitAxZ), 1e-12);
      let d14 = (dx*atoms[k14].splitAxX + dy*atoms[k14].splitAxY + dz*atoms[k14].splitAxZ) / L14;
      if (d14 > bd14) { bd14 = d14; b14 = k14; }
    }
    return b14 == n;
  }
  if (st == 4u) {
    // TETRAHEDRAL: four lobes. idx 3 points along -axis (the lone pair of an sp3 centre);
    // idx 0,1,2 at the tetrahedral polar angle 70.53 deg from +axis, 120 deg apart in azimuth,
    // offset by splitRot. A cell belongs to whichever of the four directions it is nearest to.
    // 'tetra' was already in the JS code map (stCode) but had no branch here, so it silently
    // fell through to 'return true' -- four co-located spheres with no angular separation.
    var e1x: f32; var e1y: f32; var e1z: f32;
    if (abs(a2) < 0.9) { e1x = a1; e1y = -a0; e1z = 0.0; } else { e1x = 0.0; e1y = a2; e1z = -a1; }
    let e1L = max(sqrt(e1x*e1x+e1y*e1y+e1z*e1z), 1e-12);
    e1x = e1x/e1L; e1y = e1y/e1L; e1z = e1z/e1L;
    let e2x = a1*e1z - a2*e1y; let e2y = a2*e1x - a0*e1z; let e2z = a0*e1y - a1*e1x;
    let ux = dx/r; let uy = dy/r; let uz = dz/r;
    let ct = 0.33333333;                 // cos(70.53 deg)
    let stt = 0.94280904;                // sin(70.53 deg)
    var best: u32 = 3u;
    var bestDot: f32 = -(ux*a0 + uy*a1 + uz*a2);     // direction 3 = -axis
    for (var kq: u32 = 0u; kq < 3u; kq = kq + 1u) {
      let ph = atoms[n].splitRot + 2.09439510 * f32(kq);
      let dxk = ct*a0 + stt*(cos(ph)*e1x + sin(ph)*e2x);
      let dyk = ct*a1 + stt*(cos(ph)*e1y + sin(ph)*e2y);
      let dzk = ct*a2 + stt*(cos(ph)*e1z + sin(ph)*e2z);
      let dd = ux*dxk + uy*dyk + uz*dzk;
      if (dd > bestDot) { bestDot = dd; best = kq; }
    }
    return best == atoms[n].splitIdx;
  }
  if (st == 7u) {
    // CUBE: eight lobes, a tetrahedron TOGETHER WITH ITS INVERSION -- the eight corners of a
    // cube, which is the closed octet of Section sec:packing. idx 0..3 are the tetra directions
    // about +axis (3 = -axis, 0..2 at 70.53 deg), idx 4..7 their negatives. Needed because
    // splitType 4 partitions the WHOLE sphere four ways: four co-located tetra domains already
    // tile everything, so a second tetra on the reversed axis claims overlapping cells and, the
    // trial value being identical for co-located siblings, wins none of them. There was no way
    // to express eight sectors before this branch.
    var e1x: f32; var e1y: f32; var e1z: f32;
    if (abs(a2) < 0.9) { e1x = a1; e1y = -a0; e1z = 0.0; } else { e1x = 0.0; e1y = a2; e1z = -a1; }
    let e1L = max(sqrt(e1x*e1x+e1y*e1y+e1z*e1z), 1e-12);
    e1x = e1x/e1L; e1y = e1y/e1L; e1z = e1z/e1L;
    let e2x = a1*e1z - a2*e1y; let e2y = a2*e1x - a0*e1z; let e2z = a0*e1y - a1*e1x;
    let ux = dx/r; let uy = dy/r; let uz = dz/r;
    let ct = 0.33333333;                 // cos(70.53 deg)
    let stt = 0.94280904;                // sin(70.53 deg)
    var best8: u32 = 3u;
    var bestDot8: f32 = -(ux*a0 + uy*a1 + uz*a2);    // idx 3 = -axis
    if (ux*a0 + uy*a1 + uz*a2 > bestDot8) { bestDot8 = ux*a0 + uy*a1 + uz*a2; best8 = 7u; }
    for (var kq: u32 = 0u; kq < 3u; kq = kq + 1u) {
      let ph = atoms[n].splitRot + 2.09439510 * f32(kq);
      let dxk = ct*a0 + stt*(cos(ph)*e1x + sin(ph)*e2x);
      let dyk = ct*a1 + stt*(cos(ph)*e1y + sin(ph)*e2y);
      let dzk = ct*a2 + stt*(cos(ph)*e1z + sin(ph)*e2z);
      let dd = ux*dxk + uy*dyk + uz*dzk;
      if (dd > bestDot8) { bestDot8 = dd; best8 = kq; }
      if (-dd > bestDot8) { bestDot8 = -dd; best8 = kq + 4u; }
    }
    return best8 == atoms[n].splitIdx;
  }
  if (st == 8u) {
    // SQUARE ANTIPRISM: eight lobes as two squares of four in parallel planes, the lower twisted
    // 45 deg against the upper, at the half-height h = 0.5605 that minimises the Coulomb energy of
    // eight points on a sphere. This is the PROVEN minimiser for N = 8 (arXiv:2609.22077), lower
    // than the cube (splitType 7) by 0.33% for point charges. Added to ask whether extended
    // non-overlapping domains agree with the point-charge result or not: the octet of
    // Section sec:packing is claimed as two dual tetrahedra, i.e. a cube, and the cube is NOT the
    // point-charge minimum. idx 0..3 are the upper square, idx 4..7 the lower.
    var e1x: f32; var e1y: f32; var e1z: f32;
    if (abs(a2) < 0.9) { e1x = a1; e1y = -a0; e1z = 0.0; } else { e1x = 0.0; e1y = a2; e1z = -a1; }
    let e1L = max(sqrt(e1x*e1x+e1y*e1y+e1z*e1z), 1e-12);
    e1x = e1x/e1L; e1y = e1y/e1L; e1z = e1z/e1L;
    let e2x = a1*e1z - a2*e1y; let e2y = a2*e1x - a0*e1z; let e2z = a0*e1y - a1*e1x;
    let ux = dx/r; let uy = dy/r; let uz = dz/r;
    let hh: f32 = 0.5605;                       // optimal half-height
    let rr: f32 = 0.82815;                      // sqrt(1 - hh*hh)
    var bestA: u32 = 0u;
    var bestDotA: f32 = -2.0;
    for (var kq: u32 = 0u; kq < 4u; kq = kq + 1u) {
      let ph = atoms[n].splitRot + 1.57079633 * f32(kq);
      // upper square, +h
      let ax1 = hh*a0 + rr*(cos(ph)*e1x + sin(ph)*e2x);
      let ay1 = hh*a1 + rr*(cos(ph)*e1y + sin(ph)*e2y);
      let az1 = hh*a2 + rr*(cos(ph)*e1z + sin(ph)*e2z);
      let d1 = ux*ax1 + uy*ay1 + uz*az1;
      if (d1 > bestDotA) { bestDotA = d1; bestA = kq; }
      // lower square, -h, twisted by 45 deg
      let pl = ph + 0.78539816;
      let ax2 = -hh*a0 + rr*(cos(pl)*e1x + sin(pl)*e2x);
      let ay2 = -hh*a1 + rr*(cos(pl)*e1y + sin(pl)*e2y);
      let az2 = -hh*a2 + rr*(cos(pl)*e1z + sin(pl)*e2z);
      let d2 = ux*ax2 + uy*ay2 + uz*az2;
      if (d2 > bestDotA) { bestDotA = d2; bestA = kq + 4u; }
    }
    return bestA == atoms[n].splitIdx;
  }
  return true;
}
`;

// splitType 5 in ABSOLUTE coordinates, for kernels that have grid indices to hand.
//
// The cylinder previously lived only in cellSectorOK, which the BOUNDARY-EVOLUTION shader
// calls -- so it was enforced only where a boundary actually moved. A domain with no
// competitor nearby never had its boundary pushed and simply kept whatever cells the
// initial Voronoi labelling gave it, cylinder or not. In H- + H that showed as a bound
// visible on the left, where two domains compete, and none on the right, where one domain
// sits unchallenged. The constraint has to be imposed at initialisation as well.
const cylSplitWGSL = `
fn cylOK(i: u32, j: u32, k: u32, n: u32) -> bool {
  if (atoms[n].splitType != 5u) { return true; }
  // Origin of THIS domain's cylinder axis, in cells. Defaults to the box centre, so a single
  // centred cable is unchanged; an array gives each cable its own. The seed of a shell domain
  // sits OFF the axis, so the origin cannot be taken from the atom's own position.
  let cx = (f32(i) - atoms[n].cylOX) * p.h;
  let cy = (f32(j) - atoms[n].cylOY) * p.h;
  let cz = (f32(k) - atoms[n].cylOZ) * p.h;
  let axL = max(sqrt(atoms[n].splitAxX*atoms[n].splitAxX
                   + atoms[n].splitAxY*atoms[n].splitAxY
                   + atoms[n].splitAxZ*atoms[n].splitAxZ), 1e-12);
  let a0 = atoms[n].splitAxX/axL; let a1 = atoms[n].splitAxY/axL; let a2 = atoms[n].splitAxZ/axL;
  let dp = cx*a0 + cy*a1 + cz*a2;
  let qx = cx - dp*a0; let qy = cy - dp*a1; let qz = cz - dp*a2;
  let pr = sqrt(qx*qx + qy*qy + qz*qz);
  if (atoms[n].splitIdx == 0u) { return pr < atoms[n].splitRot; }
  return pr >= atoms[n].splitRot;
}
`;


// U update — label-based domains, Neumann BC at domain boundaries and r_c surfaces
const updateU_WGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Ui: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<storage, read> Pi: array<f32>;
@group(0) @binding(5) var<storage, read_write> Uo: array<f32>;
@group(0) @binding(6) var<storage, read> atoms: array<Atom>;
${coreMaskDeclWGSL(7)}

fn distToAtom(ci: u32, cj: u32, ck: u32, n: u32) -> f32 {
  let dx = (f32(ci) - atoms[n].posI) * p.h;
  let dy = (f32(cj) - atoms[n].posJ) * p.h;
  let dz = (f32(ck) - atoms[n].posK) * p.h;
  return sqrt(dx*dx + dy*dy + dz*dz);
}

fn isInsideRc(ci: u32, cj: u32, ck: u32, lbl: u32) -> bool {
  let rc = atoms[lbl].rc;
  if (rc > 0.0 && distToAtom(ci, cj, ck, lbl) < rc) { return true; }
${CORE_MASK ? rcMaskWGSL : rcAllLoopWGSL}
${(!FULL_RC && HAS_BARE_NUCLEI && !RC_LOOP_OFF) ? `
  // Check bare nuclei (Z=0, Z_nuc>0) — only compiled when they exist
  for (var n: u32 = 0u; n < ${NELEC}u; n++) {
    if (atoms[n].Z <= 0.0 && atoms[n].Z_nuc > 0.0 && atoms[n].rc > 0.0) {
      if (distToAtom(ci, cj, ck, n) < atoms[n].rc) { return true; }
    }
  }
` : ''}
  return false;
}

fn isInsideAnalytical(ci: u32, cj: u32, ck: u32, lbl: u32) -> bool {
  if (atoms[lbl].rc > 0.0) { return false; }  // pseudopotential atoms: handled by isInsideRc
  return distToAtom(ci, cj, ck, lbl) < ${R_SING};
}

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }

  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let myL = label[id];

  // Inside r_c (pseudopotential): U = 0 (Dirichlet)
  if (isInsideRc(i, j, k, myL)) {
    Uo[id] = 0.0;
    return;
  }

  let uc = Ui[id];

  // Neumann BC at r_c boundaries and domain boundaries
  let l_ip = label[id + p.S2]; let excl_ip = isInsideRc(i+1u, j, k, l_ip);
  let l_im = label[id - p.S2]; let excl_im = isInsideRc(i-1u, j, k, l_im);
  let l_jp = label[id + p.S];  let excl_jp = isInsideRc(i, j+1u, k, l_jp);
  let l_jm = label[id - p.S];  let excl_jm = isInsideRc(i, j-1u, k, l_jm);
  let l_kp = label[id + 1u];   let excl_kp = isInsideRc(i, j, k+1u, l_kp);
  let l_km = label[id - 1u];   let excl_km = isInsideRc(i, j, k-1u, l_km);

  // Smooth W cutoff: Neumann BC near other electrons' nuclei
  // w(r) blends neighbor toward uc (flat) near other nucleus
  let w_c = ${W_CUTOFF.toFixed(6)};
  var w_ip: f32 = 1.0; var w_im: f32 = 1.0;
  var w_jp: f32 = 1.0; var w_jm: f32 = 1.0;
  var w_kp: f32 = 1.0; var w_km: f32 = 1.0;
  if (w_c > 0.0) {
    let hw = 2.0 * p.h;
    for (var n: u32 = 0u; n < ${NELEC}u; n++) {
      if (n == myL) { continue; }
      let ax = atoms[n].posI; let ay = atoms[n].posJ; let az = atoms[n].posK;
      // w(r) for each neighbor position
      let d_ip = sqrt((f32(i+1u)-ax)*(f32(i+1u)-ax) + (f32(j)-ay)*(f32(j)-ay) + (f32(k)-az)*(f32(k)-az)) * p.h;
      let d_im = sqrt((f32(i-1u)-ax)*(f32(i-1u)-ax) + (f32(j)-ay)*(f32(j)-ay) + (f32(k)-az)*(f32(k)-az)) * p.h;
      let d_jp = sqrt((f32(i)-ax)*(f32(i)-ax) + (f32(j+1u)-ay)*(f32(j+1u)-ay) + (f32(k)-az)*(f32(k)-az)) * p.h;
      let d_jm = sqrt((f32(i)-ax)*(f32(i)-ax) + (f32(j-1u)-ay)*(f32(j-1u)-ay) + (f32(k)-az)*(f32(k)-az)) * p.h;
      let d_kp = sqrt((f32(i)-ax)*(f32(i)-ax) + (f32(j)-ay)*(f32(j)-ay) + (f32(k+1u)-az)*(f32(k+1u)-az)) * p.h;
      let d_km = sqrt((f32(i)-ax)*(f32(i)-ax) + (f32(j)-ay)*(f32(j)-ay) + (f32(k-1u)-az)*(f32(k-1u)-az)) * p.h;
      w_ip = min(w_ip, clamp((d_ip - w_c + hw) / (2.0 * hw), 0.0, 1.0));
      w_im = min(w_im, clamp((d_im - w_c + hw) / (2.0 * hw), 0.0, 1.0));
      w_jp = min(w_jp, clamp((d_jp - w_c + hw) / (2.0 * hw), 0.0, 1.0));
      w_jm = min(w_jm, clamp((d_jm - w_c + hw) / (2.0 * hw), 0.0, 1.0));
      w_kp = min(w_kp, clamp((d_kp - w_c + hw) / (2.0 * hw), 0.0, 1.0));
      w_km = min(w_km, clamp((d_km - w_c + hw) / (2.0 * hw), 0.0, 1.0));
    }
  }

  // Blend neighbors toward uc where w < 1 (smooth Neumann at cutoff)
  let u_raw_ip = select(${CE_GHOST('excl_ip')}, Ui[id + p.S2], l_ip == myL && !excl_ip);
  let u_raw_im = select(${CE_GHOST('excl_im')}, Ui[id - p.S2], l_im == myL && !excl_im);
  let u_raw_jp = select(${CE_GHOST('excl_jp')}, Ui[id + p.S],  l_jp == myL && !excl_jp);
  let u_raw_jm = select(${CE_GHOST('excl_jm')}, Ui[id - p.S],  l_jm == myL && !excl_jm);
  let u_raw_kp = select(${CE_GHOST('excl_kp')}, Ui[id + 1u],   l_kp == myL && !excl_kp);
  let u_raw_km = select(${CE_GHOST('excl_km')}, Ui[id - 1u],   l_km == myL && !excl_km);

  let u_ip = mix(uc, u_raw_ip, w_ip);
  let u_im = mix(uc, u_raw_im, w_im);
  let u_jp = mix(uc, u_raw_jp, w_jp);
  let u_jm = mix(uc, u_raw_jm, w_jm);
  let u_kp = mix(uc, u_raw_kp, w_kp);
  let u_km = mix(uc, u_raw_km, w_km);

  let lap = u_ip + u_im + u_jp + u_jm + u_kp + u_km - 6.0 * uc;

  // Full nuclear potential (all nuclei) minus other-electron repulsion (no self-repulsion)
  // Surface tension: a cell with nface faces onto a DIFFERENT domain carries an extra
  // diagonal potential beta*nface/h -- the discrete form of the Robin condition that the
  // surface energy (beta/2) INT psi^2 dS generates naturally. Zero when beta is zero.
  var nface: f32 = 0.0;
  if (p.beta != 0.0) {
    let f_ip = betaW(l_ip, myL, atoms[l_ip], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_im = betaW(l_im, myL, atoms[l_im], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_jp = betaW(l_jp, myL, atoms[l_jp], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_jm = betaW(l_jm, myL, atoms[l_jm], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_kp = betaW(l_kp, myL, atoms[l_kp], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_km = betaW(l_km, myL, atoms[l_km], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    // betaInter = 2 (USER_BETA_CORE, 2026-11-18): the surface term ONLY on the core sphere -- faces onto a cell inside
    // an r_c exclusion -- with every domain wall free. Charges the valence density piled onto the core surface, where a
    // double-Neumann domain can sit as a flat layer at no kinetic cost (the methyl C-C electron in ethane).
    if (p.betaInter > 1.5) {
      nface = betaArea(select(0.0, 1.0, excl_ip), select(0.0, 1.0, excl_im), select(0.0, 1.0, excl_jp), select(0.0, 1.0, excl_jm), select(0.0, 1.0, excl_kp), select(0.0, 1.0, excl_km), p.betaIso);
    } else {
      nface = betaArea(f_ip, f_im, f_jp, f_jm, f_kp, f_km, p.betaIso);
    }
    // betaInter = 3 (USER_BETA_CORE_ALL, 2026-12-03): core sphere AND every pair wall carry beta (Pauli core|valence wall,
    // as the 1D pair model 'both' whose r_c is used with it)
    if (p.betaInter > 2.5) { nface += betaArea(f_ip, f_im, f_jp, f_jm, f_kp, f_km, p.betaIso); }
  }
  // 2026-11-24 FIX: the energy carries (beta/2) INT psi^2 dS (energy shader below), whose variation with the kinetic
  // operator -0.5*Lap is the diagonal (beta/2)*nface/h -- the Robin ghost cell gives 0.5*(-beta*h*u)/h^2 per face.
  // It was beta*nface/h: the state relaxed under TWICE the beta the energy is evaluated at (the convex E(beta) noted
  // above). Every molecule.js run with beta > 0 before this date used an effective 2*beta in the psi update.
  // LOCAL WKB PAULI WALL (2026-12-03, ?betawkb=1 -> USER_BETA_WKB -> p.betaIso = 2): beta at this wall cell is
  // sqrt(2 max(V_eff - eps, 0)) with V_eff = 2 Pother - K this domain's own potential here and eps its eigenvalue, carried
  // as betaD = -eps (USER_BETA_SC sets it); a wall in a classically allowed region costs nothing. Otherwise betaD itself.
  let bLoc = select(atoms[myL].betaD, sqrt(2.0 * max(2.0 * Pi[id] - K[id] + atoms[myL].betaD, 0.0)), p.betaIso > 1.5);
  let vBeta = 0.5 * bLoc * nface * p.inv_h;   // per-domain beta (2026-11-25); = p.beta unless USER_BETA_D
  let vExt = p.fieldX * (f32(i) - f32(p.NN) * 0.5) * p.h;
  Uo[id] = uc + select(${HD_C.toFixed(8)}, ${HD_S.toFixed(8)}, myL >= ${FIRST_SHELL}u) * lap + p.dt * (K[id] - 2.0 * Pi[id] - vBeta - vExt) * uc;
}
`;

// Chebyshev semi-iterative acceleration of ITP
// ψ_{n+1} = ω * (standard ITP step) + (1-ω) * ψ_{n-1}
// Same stencil as updateU, with momentum term
const chebyshevStepWGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Ui: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<storage, read> Pi: array<f32>;
@group(0) @binding(5) var<storage, read_write> Uo: array<f32>;
@group(0) @binding(6) var<storage, read> atoms: array<Atom>;
@group(0) @binding(7) var<storage, read> Uprev: array<f32>;

struct ChebP { omega: f32, _p0: f32, _p1: f32, _p2: f32 }
@group(0) @binding(8) var<uniform> cheb: ChebP;

fn distToAtom(ci: u32, cj: u32, ck: u32, n: u32) -> f32 {
  let dx = (f32(ci) - atoms[n].posI) * p.h;
  let dy = (f32(cj) - atoms[n].posJ) * p.h;
  let dz = (f32(ck) - atoms[n].posK) * p.h;
  return sqrt(dx*dx + dy*dy + dz*dz);
}

fn isInsideRc(ci: u32, cj: u32, ck: u32, lbl: u32) -> bool {
  let rc = atoms[lbl].rc;
  if (rc > 0.0 && distToAtom(ci, cj, ck, lbl) < rc) { return true; }
${rcAllLoopWGSL}
  return false;
}

fn isInsideAnalytical(ci: u32, cj: u32, ck: u32, lbl: u32) -> bool {
  return false;
}

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }

  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let myL = label[id];

  if (isInsideRc(i, j, k, myL)) {
    Uo[id] = 0.0;
    return;
  }

  let uc = Ui[id];

  let l_ip = label[id + p.S2]; let excl_ip = isInsideRc(i+1u, j, k, l_ip);
  let l_im = label[id - p.S2]; let excl_im = isInsideRc(i-1u, j, k, l_im);
  let l_jp = label[id + p.S];  let excl_jp = isInsideRc(i, j+1u, k, l_jp);
  let l_jm = label[id - p.S];  let excl_jm = isInsideRc(i, j-1u, k, l_jm);
  let l_kp = label[id + 1u];   let excl_kp = isInsideRc(i, j, k+1u, l_kp);
  let l_km = label[id - 1u];   let excl_km = isInsideRc(i, j, k-1u, l_km);

  let u_ip = select(${CE_GHOST('excl_ip')}, Ui[id + p.S2], l_ip == myL && !excl_ip);
  let u_im = select(${CE_GHOST('excl_im')}, Ui[id - p.S2], l_im == myL && !excl_im);
  let u_jp = select(${CE_GHOST('excl_jp')}, Ui[id + p.S],  l_jp == myL && !excl_jp);
  let u_jm = select(${CE_GHOST('excl_jm')}, Ui[id - p.S],  l_jm == myL && !excl_jm);
  let u_kp = select(${CE_GHOST('excl_kp')}, Ui[id + 1u],   l_kp == myL && !excl_kp);
  let u_km = select(${CE_GHOST('excl_km')}, Ui[id - 1u],   l_km == myL && !excl_km);

  let lap = u_ip + u_im + u_jp + u_jm + u_kp + u_km - 6.0 * uc;

  // Surface tension: a cell with nface faces onto a DIFFERENT domain carries an extra
  // diagonal potential beta*nface/h -- the discrete form of the Robin condition that the
  // surface energy (beta/2) INT psi^2 dS generates naturally. Zero when beta is zero.
  var nface: f32 = 0.0;
  if (p.beta != 0.0) {
    let f_ip = betaW(l_ip, myL, atoms[l_ip], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_im = betaW(l_im, myL, atoms[l_im], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_jp = betaW(l_jp, myL, atoms[l_jp], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_jm = betaW(l_jm, myL, atoms[l_jm], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_kp = betaW(l_kp, myL, atoms[l_kp], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    let f_km = betaW(l_km, myL, atoms[l_km], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
    // betaInter = 2 (USER_BETA_CORE, 2026-11-18): the surface term ONLY on the core sphere -- faces onto a cell inside
    // an r_c exclusion -- with every domain wall free. Charges the valence density piled onto the core surface, where a
    // double-Neumann domain can sit as a flat layer at no kinetic cost (the methyl C-C electron in ethane).
    if (p.betaInter > 1.5) {
      nface = betaArea(select(0.0, 1.0, excl_ip), select(0.0, 1.0, excl_im), select(0.0, 1.0, excl_jp), select(0.0, 1.0, excl_jm), select(0.0, 1.0, excl_kp), select(0.0, 1.0, excl_km), p.betaIso);
    } else {
      nface = betaArea(f_ip, f_im, f_jp, f_jm, f_kp, f_km, p.betaIso);
    }
    // betaInter = 3 (USER_BETA_CORE_ALL, 2026-12-03): core sphere AND every pair wall carry beta (Pauli core|valence wall,
    // as the 1D pair model 'both' whose r_c is used with it)
    if (p.betaInter > 2.5) { nface += betaArea(f_ip, f_im, f_jp, f_jm, f_kp, f_km, p.betaIso); }
  }
  // 2026-11-24 FIX: the energy carries (beta/2) INT psi^2 dS (energy shader below), whose variation with the kinetic
  // operator -0.5*Lap is the diagonal (beta/2)*nface/h -- the Robin ghost cell gives 0.5*(-beta*h*u)/h^2 per face.
  // It was beta*nface/h: the state relaxed under TWICE the beta the energy is evaluated at (the convex E(beta) noted
  // above). Every molecule.js run with beta > 0 before this date used an effective 2*beta in the psi update.
  // LOCAL WKB PAULI WALL (2026-12-03, ?betawkb=1 -> USER_BETA_WKB -> p.betaIso = 2): beta at this wall cell is
  // sqrt(2 max(V_eff - eps, 0)) with V_eff = 2 Pother - K this domain's own potential here and eps its eigenvalue, carried
  // as betaD = -eps (USER_BETA_SC sets it); a wall in a classically allowed region costs nothing. Otherwise betaD itself.
  let bLoc = select(atoms[myL].betaD, sqrt(2.0 * max(2.0 * Pi[id] - K[id] + atoms[myL].betaD, 0.0)), p.betaIso > 1.5);
  let vBeta = 0.5 * bLoc * nface * p.inv_h;   // per-domain beta (2026-11-25); = p.beta unless USER_BETA_D
  let vExt = p.fieldX * (f32(i) - f32(p.NN) * 0.5) * p.h;
  let itpStep = uc + select(${HD_C.toFixed(8)}, ${HD_S.toFixed(8)}, myL >= ${FIRST_SHELL}u) * lap + p.dt * (K[id] - 2.0 * Pi[id] - vBeta - vExt) * uc;

  Uo[id] = cheb.omega * itpStep + (1.0 - cheb.omega) * Uprev[id];
}
`;

// Level set boundary evolution — accumulate density difference in W, flip when W < 0
// W > 0 means "I belong here", W < 0 means "neighbor density dominates, should flip"
const evolveBoundaryWGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> labelIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> labelOut: array<u32>;
@group(0) @binding(3) var<storage, read> U: array<f32>;
@group(0) @binding(4) var<storage, read_write> W: array<f32>;
@group(0) @binding(5) var<storage, read> atoms: array<Atom>;

${cellIdxWGSL}
${inSplitWGSL}
fn cellSectorOK(i: u32, j: u32, k: u32, n: u32) -> bool {
  let dx = (f32(i) - atoms[n].posI) * p.h;
  let dy = (f32(j) - atoms[n].posJ) * p.h;
  let dz = (f32(k) - atoms[n].posK) * p.h;
  // splitType 5: CYLINDRICAL BAND about the axis through the BOX CENTRE (not about the
  // atom's own nucleus, unlike the angular splits). splitIdx 0 = this domain may own only
  // cells INSIDE radius splitRot, 1 = only cells OUTSIDE it. Used to hold a chain's own
  // electrons in an inner cylinder while carriers are confined to an outer one, so a
  // carrier cannot quietly re-bind to its donor and turn a transport calculation into a
  // binding calculation. Absolute coordinates are needed for this, which is why it lives
  // here rather than in inSplitAtom.
  if (atoms[n].splitType == 5u) {
    let c = f32(p.NN) * 0.5;
    let cx = (f32(i) - c) * p.h; let cy = (f32(j) - c) * p.h; let cz = (f32(k) - c) * p.h;
    let axL = max(sqrt(atoms[n].splitAxX*atoms[n].splitAxX
                     + atoms[n].splitAxY*atoms[n].splitAxY
                     + atoms[n].splitAxZ*atoms[n].splitAxZ), 1e-12);
    let a0 = atoms[n].splitAxX/axL; let a1 = atoms[n].splitAxY/axL; let a2 = atoms[n].splitAxZ/axL;
    let dp = cx*a0 + cy*a1 + cz*a2;
    let qx = cx - dp*a0; let qy = cy - dp*a1; let qz = cz - dp*a2;
    let pr = sqrt(qx*qx + qy*qy + qz*qz);
    if (atoms[n].splitIdx == 0u) { return pr < atoms[n].splitRot; }
    return pr >= atoms[n].splitRot;
  }
  // splitType 6: ABSOLUTE HALF-SPACE about the plane j = box centre. splitIdx 0 = this domain may
  // own only cells ABOVE the plane, 1 = only below. Unlike splitType 2 (hemi), the plane does NOT
  // pass through the domain's own nucleus, which is what a chain of domains held above and below a
  // shared axis needs: their seeds sit off the plane and the plane is common to all of them.
  if (atoms[n].splitType == 6u) {
    let cc = f32(p.NN) * 0.5;
    let cy = (f32(j) - cc) * p.h;
    if (atoms[n].splitIdx == 0u) { return cy >= 0.0; }
    return cy < 0.0;
  }
  return inSplitAtom(dx, dy, dz, sqrt(dx*dx + dy*dy + dz*dz), n);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }

  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let myL = labelIn[id];
  let myRho = U[id] * U[id];

  let id_ip = id + p.S2; let id_im = id - p.S2;
  let id_jp = id + p.S;  let id_jm = id - p.S;
  let id_kp = id + 1u;   let id_km = id - 1u;

  let l_ip = labelIn[id_ip]; let l_im = labelIn[id_im];
  let l_jp = labelIn[id_jp]; let l_jm = labelIn[id_jm];
  let l_kp = labelIn[id_kp]; let l_km = labelIn[id_km];

  // Find best cross-boundary neighbor (highest density U²) + count same-domain
  var bestOtherL: u32 = myL;
  var bestOtherRho: f32 = 0.0;
  var myCnt: f32 = 0.0;

  if (l_ip == myL) { myCnt += 1.0; } else { let r = U[id_ip] * U[id_ip]; if (r > bestOtherRho) { bestOtherRho = r; bestOtherL = l_ip; } }
  if (l_im == myL) { myCnt += 1.0; } else { let r = U[id_im] * U[id_im]; if (r > bestOtherRho) { bestOtherRho = r; bestOtherL = l_im; } }
  if (l_jp == myL) { myCnt += 1.0; } else { let r = U[id_jp] * U[id_jp]; if (r > bestOtherRho) { bestOtherRho = r; bestOtherL = l_jp; } }
  if (l_jm == myL) { myCnt += 1.0; } else { let r = U[id_jm] * U[id_jm]; if (r > bestOtherRho) { bestOtherRho = r; bestOtherL = l_jm; } }
  if (l_kp == myL) { myCnt += 1.0; } else { let r = U[id_kp] * U[id_kp]; if (r > bestOtherRho) { bestOtherRho = r; bestOtherL = l_kp; } }
  if (l_km == myL) { myCnt += 1.0; } else { let r = U[id_km] * U[id_km]; if (r > bestOtherRho) { bestOtherRho = r; bestOtherL = l_km; } }

  var w = W[id];

  // Interior cells (all 6 neighbors same domain): keep W positive, no evolution
  if (myCnt >= 6.0) {
    w = max(w, 1.0);
    W[id] = w;
    labelOut[id] = myL;
    return;
  }

  // Check locked boundaries: don't evolve if both labels are in a locked group
${(function() {
    const groups = window.USER_LOCKED_GROUPS || [];
    if (groups.length === 0) return '';
    let code = '  var locked = false;\n';
    for (const g of groups) {
      const checks = g.map(a => `myL == ${a}u || bestOtherL == ${a}u`);
      // Both must be in the same group
      const myChecks = g.map(a => `myL == ${a}u`).join(' || ');
      const otherChecks = g.map(a => `bestOtherL == ${a}u`).join(' || ');
      code += `  if ((${myChecks}) && (${otherChecks})) { locked = true; }\n`;
    }
    code += '  if (locked) { W[id] = max(w, 0.5); labelOut[id] = myL; return; }\n';
    return code;
  })()}
  // Boundary cell: evolve W based on relative density difference
  // Normalized velocity in [-1,+1] so boundary speed is independent of system size
  let denom = myRho + bestOtherRho;
  let velocity = select((myRho - bestOtherRho) / denom, 0.0, denom < 1e-20);
  w += p.dt_w * velocity;

  // Curvature regularization: smooth jagged boundaries
  // --- surface-tension force from beta -------------------------------------------------
  // Flipping this cell from its own domain i to the candidate j changes the surface energy
  // by  dE = (beta/2) h^2 [ U_c^2 (cnt_i - cnt_j) + S_i - S_j ],  where cnt_x counts the
  // neighbours in domain x and S_x sums U^2 over them: faces onto i turn into interface,
  // faces onto j turn internal, and each of those neighbours' own exposure changes to match.
  // Dividing by the density sum -- the same denominator the density-balance term uses --
  // makes it dimensionless and of order beta*h, which is the range curvReg occupies. A
  // positive dE means the flip costs energy, so it ADDS to w, resisting the flip.
  //
  // This is what was missing when beta entered only the psi equation: the partition stayed
  // optimal for beta=0 and was merely evaluated at beta>0, which showed up as E(beta) coming
  // out convex where a minimum over psi of quantities linear in beta must be concave.
  // 2026-11-25: betaFl = 1 (USER_BETA_NOWALL) switches this force off -- walls then move by the density-continuity
  // rule alone, the agreed interface rule; beta enters the psi equation and the energy only.
  if (p.beta != 0.0 && bestOtherL != myL && p.betaInter < 1.5 && atoms[myL].betaFl < 0.5) {   // core-only beta: a flip leaves the core faces unchanged
    // General form: dE = sum over the six neighbours n of (U_c^2 + U_n^2) [w(j, l_n) - w(i, l_n)], w = betaW.
    // With every wall weighted 1 this is exactly U_c^2 (cnt_i - cnt_j) + S_i - S_j.
    let Ai = atoms[myL]; let Aj = atoms[bestOtherL]; let bI = p.betaInter;
    var dEsurf: f32 = 0.0;
    dEsurf += (myRho + U[id_ip]*U[id_ip]) * (betaW(bestOtherL, l_ip, Aj, atoms[l_ip], bI) - betaW(myL, l_ip, Ai, atoms[l_ip], bI));
    dEsurf += (myRho + U[id_im]*U[id_im]) * (betaW(bestOtherL, l_im, Aj, atoms[l_im], bI) - betaW(myL, l_im, Ai, atoms[l_im], bI));
    dEsurf += (myRho + U[id_jp]*U[id_jp]) * (betaW(bestOtherL, l_jp, Aj, atoms[l_jp], bI) - betaW(myL, l_jp, Ai, atoms[l_jp], bI));
    dEsurf += (myRho + U[id_jm]*U[id_jm]) * (betaW(bestOtherL, l_jm, Aj, atoms[l_jm], bI) - betaW(myL, l_jm, Ai, atoms[l_jm], bI));
    dEsurf += (myRho + U[id_kp]*U[id_kp]) * (betaW(bestOtherL, l_kp, Aj, atoms[l_kp], bI) - betaW(myL, l_kp, Ai, atoms[l_kp], bI));
    dEsurf += (myRho + U[id_km]*U[id_km]) * (betaW(bestOtherL, l_km, Aj, atoms[l_km], bI) - betaW(myL, l_km, Ai, atoms[l_km], bI));
    // iso: scale the face-count change by this cell's area weight |g|_2/|g|_1 (an approximation: the weight of the
    // cell after the flip is taken equal to before).
    let fb_ip = betaW(l_ip, myL, atoms[l_ip], Ai, bI); let fb_im = betaW(l_im, myL, atoms[l_im], Ai, bI);
    let fb_jp = betaW(l_jp, myL, atoms[l_jp], Ai, bI); let fb_jm = betaW(l_jm, myL, atoms[l_jm], Ai, bI);
    let fb_kp = betaW(l_kp, myL, atoms[l_kp], Ai, bI); let fb_km = betaW(l_km, myL, atoms[l_km], Ai, bI);
    let nb0 = fb_ip + fb_im + fb_jp + fb_jm + fb_kp + fb_km;
    let wIso = select(1.0, betaArea(fb_ip, fb_im, fb_jp, fb_jm, fb_kp, fb_km, p.betaIso) / max(nb0, 1.0), p.betaIso != 0.0 && nb0 > 0.0);
    w += 0.5 * (Ai.betaD + Aj.betaD) * p.h * wIso * dEsurf / max(myRho + bestOtherRho, 1e-12);   // per-domain: mean of the two
  }

  // curvReg is the same force with an arbitrary coefficient, no U^2 weighting and the wrong
  // zero -- it vanishes at a three-exposed-face corner rather than at a flat interface. It is
  // kept because it also serves as numerical smoothing, and because being independent of beta
  // it shifts the baseline without affecting the concavity test. For physical runs at finite
  // beta it should be set to zero, the beta term above supplying the force properly.
  let curv = (myCnt - 3.0) / 3.0;  // [-1, +1], negative = surrounded by others
  w += p.curvReg * curv;

  var newL = myL;
  if (w < 0.0) {
    // Flip to best neighbor domain
    newL = bestOtherL;
    w = 0.1;  // reset W slightly positive in new domain
  }

  // --- shell-split sector enforcement (no-op unless a split atom is involved) ---
  // A split sibling owns ONLY cells inside its angular sector around its nucleus.
  let myOK = cellSectorOK(i, j, k, myL);       // does my domain still own this cell's sector?
  if (!cellSectorOK(i, j, k, newL)) {
    // Target sector excludes this cell: cancel the flip.
    newL = myL; w = max(w, 0.1);
    // If my own domain also no longer owns the sector (molecule moved/rotated),
    // hand the cell to the best neighbor whose sector DOES contain it.
    if (!myOK && bestOtherL != myL && cellSectorOK(i, j, k, bestOtherL)) {
      newL = bestOtherL; w = 0.1;
    }
  } else if (!myOK && newL == myL) {
    // Stayed put but drifted out of my sector: release toward best neighbor if it fits.
    if (bestOtherL != myL && cellSectorOK(i, j, k, bestOtherL)) { newL = bestOtherL; w = 0.1; }
  }

  W[id] = w;
  labelOut[id] = newL;
}
`;

// Fix U at flipped boundary cells for density continuity: Z_old * u² = Z_new * u'²
const fixBoundaryU_WGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> labelOld: array<u32>;
@group(0) @binding(2) var<storage, read> labelNew: array<u32>;
@group(0) @binding(3) var<storage, read_write> U: array<f32>;
@group(0) @binding(4) var<storage, read> atoms: array<Atom>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let oldL = labelOld[id];
  let newL = labelNew[id];
  // When cell flips domain, keep U continuous (density U² is the physical quantity)
  // Normalization step will adjust ∫U² = Z_eff for each domain
}
`;

// Compute density for a single domain (for self-potential calculation)
const computeRhoSelfWGSL = `
${paramStructWGSL}
struct DomIdx { idx: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read_write> rhoSelf: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<uniform> dom: DomIdx;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  let u = U[id];
  rhoSelf[id] = select(0.0, u * u, label[id] == dom.idx);
}
`;

// Compute rho of all electrons EXCEPT the target label (for direct Pother solve)
const computeRhoOtherWGSL = `
${paramStructWGSL}
struct DomIdx { idx: u32, zeff_bits: u32, grp: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read_write> rhoOther: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<uniform> dom: DomIdx;
@group(0) @binding(5) var<storage, read> domGroup: array<u32>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  let u = U[id];
  // Exclude every domain in the SAME GROUP, not only this one. With groups unset each domain is
  // its own group and domGroup[label] == dom.grp reduces to label == dom.idx.
  //
  // MULTI-OCCUPANCY PAIR COUNTING. A domain holding Z_eff = N electrons in one shape has Hartree
  // self-energy proportional to N^2, but only N(N-1) of those pairs are real. Removing the WHOLE
  // domain therefore deletes the genuine intra-atomic repulsion along with the spurious
  // self-repulsion; the correct fraction to keep is (N-1)/N. The house map makes every heavy atom
  // multi-occupancy -- C:4 should keep 0.75, N:3 0.67, O:2 0.50 -- and all kept zero, which
  // over-binds. mol_fast.js has carried this as fm = 1/N_m since the split-water work.
  // Guarded: unset, keep = 0 and the behaviour is exactly as before.
  let ownGroup = (domGroup[label[id]] == dom.grp);
  let zeff = bitcast<f32>(dom.zeff_bits);
  let keep = select(0.0, max(zeff - 1.0, 0.0) / max(zeff, 1.0), ${MULTI_OCC} && zeff > 1.0);
  rhoOther[id] = select(u * u, u * u * keep, ownGroup);
}
`;

// GPU-side initialization of P_direct[m] = sum_{n≠m} 0.5/r (replaces CPU triple loop)
// KERNEL SOFTENING. molecule.js hard-codes eps = h (soft = p.h2). On a grid, charge concentrating
// in one cell gains ~Z/eps while the kinetic penalty is capped at ~1/h^2, so collapse sets in when
// Z*h/c exceeds ~0.1 with eps = c*h. At eps = h that is Z*h, and Li at h = 0.04 gives 0.12 -- over
// the line, which is why the all-electron Li runs came out near -13 Ha against -7.478. Setting
// window.USER_SOFT = 2 gives eps = 2h and Z*h/c = 0.06, at ~5% error in the well at Li's 1s peak.
// Default 1 -- every existing page in this collection was tuned against eps = h.
const SOFT_MULT = (typeof window !== 'undefined' && window.USER_SOFT !== undefined)
                  ? Number(window.USER_SOFT) : 1.0;
const SOFT_SQ = SOFT_MULT * SOFT_MULT;
console.log('molecule.js kernel softening: eps = ' + SOFT_MULT + '*h');

// 2026-12-02: BOUNDARY-ONLY variant (shiftEvalState): rewrites the monopole wall values of P_direct for the current
// atom positions and leaves the relaxed interior alone (Pother untouched). Built from initPdirectWGSL below.
let initPdirectBndPL; const initPdirectBndBG = [];
const initPdirectWGSL = `
${paramStructWGSL}
${atomStructWGSL}
struct DomIdx { idx: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read_write> Pdirect: array<f32>;
@group(0) @binding(3) var<storage, read_write> Pother: array<f32>;
@group(0) @binding(4) var<uniform> dom: DomIdx;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // FULL grid, 0..NN inclusive -- NOT the interior only.
  //
  // This kernel used to run over the interior (1..NN-1), leaving the boundary cells of
  // Pdirect at their zero-initialised value. The Jacobi smoother also updates only the
  // interior, so it read that zero as its boundary condition: P was pinned to 0 at the box
  // wall where it should carry the monopole tail 0.5*Q/r. The electron-electron energy was
  // therefore short by about 1/L for a wall at distance L, uniformly, regardless of the
  // separation of the charges.
  //
  //     R=6, box 16 (L=8):   V_ee 0.048 measured, 0.042 predicted, 0.167 exact
  //     R=2, box 10 (L=5):   V_ee 0.206 measured, 0.248 predicted, 0.448 exact
  //
  // A fixed deficit against a quantity that falls as 1/R looks like a growing fractional
  // error, which is how it hid: it reads as a scaling law rather than a constant.
  // Every molecule was over-bound, worst in the dissociation tail.
  //
  // Covering the full grid gives the boundary the same monopole sum the interior gets,
  // which is exactly the condition wanted, and costs one extra shell of cells.
  let NF = p.NN + 1u;
  let tot = NF * NF * NF;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = cell % NF;
  let j = (cell / NF) % NF;
  let i = cell / (NF * NF);
  let id = i * p.S2 + j * p.S + k;
  let xi = f32(i) * p.h;
  let yj = f32(j) * p.h;
  let zk = f32(k) * p.h;
  let m = dom.idx;
  var val: f32 = 0.0;
  // Monopole seed, which also fixes P at the box walls (never updated by the relaxation). Weighted by each
  // domain's electron count Z (a pair is TWO charges, not one), and including the domain's OWN kept share
  // (N-1)/N of its charge when MULTI_OCC: without it a lone pair domain had P pinned to 0 at the walls and its
  // pair repulsion came out 17% short (He as one pair, h=0.1: V_ee 0.764 vs 0.918; 2026-11-11).
  let Zm = atoms[m].Z;
  let keepM = select(0.0, (Zm - 1.0) / max(Zm, 1.0), ${MULTI_OCC} && Zm > 1.0);
  for (var n: u32 = 0u; n < ${NELEC}u; n++) {
    let Za = atoms[n].Z;
    if (Za <= 0.0) { continue; }
    let wgt = select(Za, Za * keepM, n == m);
    if (wgt <= 0.0) { continue; }
    let dx = xi - atoms[n].posI * p.h;
    let dy = yj - atoms[n].posJ * p.h;
    let dz = zk - atoms[n].posK * p.h;
    let r = sqrt(dx*dx + dy*dy + dz*dz + p.h2);
    val += 0.5 * wgt / r;
  }
  Pdirect[id] = val;
  Pother[id] += val;
}
`;

// LOCAL path: P_total seed over the FULL grid (walls included) = 0.5 * sum_n Z_n / r_n, every electron as a point
// charge at its nucleus. The walls are never updated by the relaxation, so they carry the far-field tail.
const initPtotalWGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read_write> P0: array<f32>;
@group(0) @binding(3) var<storage, read_write> P1: array<f32>;
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NF = p.NN + 1u;
  let cell = cellIdx(gid);
  if (cell >= NF * NF * NF) { return; }
  let k = cell % NF; let j = (cell / NF) % NF; let i = cell / (NF * NF);
  let id = i * p.S2 + j * p.S + k;
  let xi = f32(i) * p.h; let yj = f32(j) * p.h; let zk = f32(k) * p.h;
  var val: f32 = 0.0;
  for (var n: u32 = 0u; n < ${NELEC}u; n++) {
    let Za = atoms[n].Z;
    if (Za <= 0.0) { continue; }
    let dx = xi - atoms[n].posI * p.h; let dy = yj - atoms[n].posJ * p.h; let dz = zk - atoms[n].posK * p.h;
    val += 0.5 * Za / sqrt(dx*dx + dy*dy + dz*dz + p.h2);
  }
  P0[id] = val; P1[id] = val;
}
`;

// LOCAL path, self part. Each self group (a domain, or the lobes of one USER_SPLIT_GROUP) gets a box around its
// cells plus a margin; rho of the group has compact support inside it. P_self of the group is relaxed on the box
// (p5, warm-started) with walls from a strided direct sum over the box's own density, and subtracted inside the
// group's cells: Pother = P_total - frac * P_self (frac 1, or 1/Z for one 2hom domain: it keeps (Z-1)/Z of its own).
// Boxes are packed in one buffer; a thread finds its box by binary search over the offsets.
const localBoxHeadWGSL = `
struct Box { ox: u32, oy: u32, oz: u32, nx: u32, ny: u32, nz: u32, off: u32, _p: u32 }
struct LB { NB: u32, TOT: u32, wstride: u32, faceOnly: u32, base: u32, _a: u32, _b: u32, _c: u32 }
fn findBox(t: u32) -> u32 {
  var lo: u32 = 0u; var hi: u32 = lb.NB - 1u;
  loop { if (lo >= hi) { break; } let mid = (lo + hi + 1u) / 2u; if (boxes[mid].off <= t) { lo = mid; } else { hi = mid - 1u; } }
  return lo;
}
`;
const localBoxRhoWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> boxes: array<Box>;
@group(0) @binding(2) var<uniform> lb: LB;
@group(0) @binding(3) var<storage, read> U: array<f32>;
@group(0) @binding(4) var<storage, read> label: array<u32>;
@group(0) @binding(5) var<storage, read> domBox: array<u32>;
@group(0) @binding(6) var<storage, read_write> rhoBox: array<f32>;
${localBoxHeadWGSL}
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = cellIdx(gid);
  if (t >= lb.TOT) { return; }
  let b = findBox(t); let B = boxes[b]; let l = t - B.off;
  let c = l % B.nz; let bb = (l / B.nz) % B.ny; let a = l / (B.nz * B.ny);
  let id = (B.ox + a) * p.S2 + (B.oy + bb) * p.S + (B.oz + c);
  let d = label[id];
  var r: f32 = 0.0;
  if (d < ${NELEC}u) { if (domBox[d] == b) { let u = U[id]; r = u * u; } }
  rhoBox[t] = r;
}
`;
const localBoxWallWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> boxes: array<Box>;
@group(0) @binding(2) var<uniform> lb: LB;
@group(0) @binding(3) var<storage, read> rhoBox: array<f32>;
@group(0) @binding(4) var<storage, read_write> Pa: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pb: array<f32>;
${localBoxHeadWGSL}
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = cellIdx(gid) + lb.base;   // base: chunked setup sum (2026-12-15)
  if (t >= lb.TOT) { return; }
  let b = findBox(t); let B = boxes[b]; let l = t - B.off;
  let c = l % B.nz; let bb = (l / B.nz) % B.ny; let a = l / (B.nz * B.ny);
  let face = (a == 0u || bb == 0u || c == 0u || a == B.nx - 1u || bb == B.ny - 1u || c == B.nz - 1u);
  if (lb.faceOnly == 1u && !face) { return; }
  // strided direct sum over the box's own density: 0.5 * sum rho dV / r (softened by half a stride)
  let st = lb.wstride; let w = f32(st * st * st) * p.h3;
  let soft = 0.25 * f32(st * st) * p.h2;
  var val: f32 = 0.0;
  for (var a2: u32 = st / 2u; a2 < B.nx; a2 += st) {
    for (var b2: u32 = st / 2u; b2 < B.ny; b2 += st) {
      for (var c2: u32 = st / 2u; c2 < B.nz; c2 += st) {
        let r = rhoBox[B.off + (a2 * B.ny + b2) * B.nz + c2];
        if (r <= 0.0) { continue; }
        let dx = (f32(a2) - f32(a)) * p.h; let dy = (f32(b2) - f32(bb)) * p.h; let dz = (f32(c2) - f32(c)) * p.h;
        val += 0.5 * r * w / sqrt(dx*dx + dy*dy + dz*dz + soft);
      }
    }
  }
  Pa[t] = val; Pb[t] = val;
}
`;
const localBoxRelaxWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> boxes: array<Box>;
@group(0) @binding(2) var<uniform> lb: LB;
@group(0) @binding(3) var<storage, read> rhoBox: array<f32>;
@group(0) @binding(4) var<storage, read> Pin: array<f32>;
@group(0) @binding(5) var<storage, read_write> Pout: array<f32>;
${localBoxHeadWGSL}
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = cellIdx(gid);
  if (t >= lb.TOT) { return; }
  let b = findBox(t); let B = boxes[b]; let l = t - B.off;
  let c = l % B.nz; let bb = (l / B.nz) % B.ny; let a = l / (B.nz * B.ny);
  let Pc = Pin[t];
  if (a == 0u || bb == 0u || c == 0u || a == B.nx - 1u || bb == B.ny - 1u || c == B.nz - 1u) { Pout[t] = Pc; return; }
  let sy = B.nz; let sx = B.nz * B.ny;
  let lap = Pin[t + sx] + Pin[t - sx] + Pin[t + sy] + Pin[t - sy] + Pin[t + 1u] + Pin[t - 1u] - 6.0 * Pc;
  Pout[t] = Pc + ${DTP.toExponential(8)} * (lap * p.inv_h2 + p.TWO_PI * rhoBox[t]);
}
`;
const localScatterWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> boxes: array<Box>;
@group(0) @binding(2) var<uniform> lb: LB;
@group(0) @binding(3) var<storage, read> Ptot: array<f32>;
@group(0) @binding(4) var<storage, read> Pbox: array<f32>;
@group(0) @binding(5) var<storage, read> label: array<u32>;
@group(0) @binding(6) var<storage, read> domBox: array<u32>;
@group(0) @binding(7) var<storage, read> domFrac: array<f32>;
@group(0) @binding(8) var<storage, read_write> Pother: array<f32>;
@group(0) @binding(9) var<storage, read_write> ovf: array<atomic<u32>>;
${localBoxHeadWGSL}
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let cell = cellIdx(gid);
  if (cell >= NM * NM * NM) { return; }
  let k = (cell % NM) + 1u; let j = ((cell / NM) % NM) + 1u; let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  var P = Ptot[id];
  let d = label[id];
  if (d < ${NELEC}u) {
    let b = domBox[d];
    if (b < lb.NB) {
      let B = boxes[b];
      // inside the box but not on its face (the face carries only the wall value)
      if (i > B.ox && j > B.oy && k > B.oz && i < B.ox + B.nx - 1u && j < B.oy + B.ny - 1u && k < B.oz + B.nz - 1u) {
        P -= domFrac[d] * Pbox[B.off + ((i - B.ox) * B.ny + (j - B.oy)) * B.nz + (k - B.oz)];
      } else {
        atomicAdd(&ovf[0], 1u);
      }
    }
  }
  Pother[id] = P;
}
`;

// Copy P_direct[m] to PotherBuf at cells where label == target
const copyPotherForLabelWGSL = `
${paramStructWGSL}
struct DomIdx { idx: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Psrc: array<f32>;
@group(0) @binding(2) var<storage, read_write> Pother: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<uniform> dom: DomIdx;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  if (label[id] == dom.idx) {
    Pother[id] = Psrc[id];
  }
}
`;

// Subtract per-domain self-potential from Pother at points in that domain
// For domain with Z_eff electrons: subtract 1/Z_eff of self-potential
// (keep (Z_eff-1)/Z_eff for intra-domain electron-electron repulsion)
const subtractPselfWGSL = `
${paramStructWGSL}
struct DomIdx { idx: u32, Zeff_bits: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Pm: array<f32>;
@group(0) @binding(2) var<storage, read_write> Pother: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<uniform> dom: DomIdx;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  if (label[id] == dom.idx) {
    let Zeff = bitcast<f32>(dom.Zeff_bits);
    let frac = select(1.0, 1.0 / Zeff, Zeff > 1.0);
    Pother[id] -= Pm[id] * frac;
  }
}
`;

// Jacobi smoother for single-field Poisson: Lap(P) = -2*pi*rho
const jacobiSmoothWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Pin: array<f32>;
@group(0) @binding(2) var<storage, read_write> Pout: array<f32>;
@group(0) @binding(3) var<storage, read> rhoTotal: array<f32>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let Pc = Pin[id];
  let sum_nbr = Pin[id + p.S2] + Pin[id - p.S2]
              + Pin[id + p.S]  + Pin[id - p.S]
              + Pin[id + 1u]   + Pin[id - 1u];
  let rhs = p.h2 * p.TWO_PI * rhoTotal[id];
  // 2026-12-07: was 0.3333 * Pc -- its fixed point solves -lap P + 3e-4 P/h^2 = 2 pi rho, a SCREENED Poisson equation
  // (screening length h/0.0173 = 5.8 bohr at h 0.1). Exact damped Jacobi needs Pc / 3.
  Pout[id] = Pc / 3.0 + (sum_nbr + rhs) / 9.0;
}
`;

// === Multigrid V-cycle shaders ===

// Compute rho_total from single density field + labels
// The p5 relaxation for P, which is the update BOTH correct implementations use
// (h2_p5_original.html and essence_solver.html):
//
//     P += dt * ( lap(P)/h^2 + 2*PI*rho )
//
// i.e. psi and P are advanced by the SAME gradient step, once per iteration, interleaved.
// molecule.js replaced this with ten damped-Jacobi sweeps per psi step -- same fixed point
// in theory, but it drives V_ee from an exact 0.17 down to 0.042 at R=6, and every line of
// it checks out in isolation. This is the algorithm that demonstrably works.
// Bindings are structurally identical to jacobiSmooth, but BOTH pipelines use
// layout:'auto', which mints a UNIQUE layout per pipeline -- bind groups are not
// interchangeable between them. relaxDirectBG is built from this pipeline's own layout.
const relaxPdirectWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Pin: array<f32>;
@group(0) @binding(2) var<storage, read_write> Pout: array<f32>;
@group(0) @binding(3) var<storage, read> rhoTotal: array<f32>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let Pc = Pin[id];
  let lap = Pin[id + p.S2] + Pin[id - p.S2]
          + Pin[id + p.S]  + Pin[id - p.S]
          + Pin[id + 1u]   + Pin[id - 1u] - 6.0 * Pc;
  Pout[id] = Pc + ${DTP.toExponential(8)} * (lap * p.inv_h2 + p.TWO_PI * rhoTotal[id]);
}
`;

// ---------------- WEAK INTERFACE shaders (USER_WEAK_W) ----------------
const weakHeadWGSL = () => `
${paramStructWGSL}
${atomStructWGSL}
${cellIdxWGSL}
const NEL: u32 = ${NELEC}u;
const SS3: u32 = ${S3}u;
fn interior(gid: vec3<u32>) -> vec4<u32> {
  let NM = p.NN - 1u; let cell = cellIdx(gid);
  if (cell >= NM * NM * NM) { return vec4<u32>(0u, 0u, 0u, 0xffffffffu); }
  let k = (cell % NM) + 1u; let j = ((cell / NM) % NM) + 1u; let i = (cell / (NM * NM)) + 1u;
  return vec4<u32>(i, j, k, i * p.S2 + j * p.S + k);
}`;
const weakWinitWGSL = () => `
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> label: array<u32>;
@group(0) @binding(2) var<storage, read_write> W: array<f32>;
${weakHeadWGSL()}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = cellIdx(gid); if (id >= SS3 || p.NN == 0u) { return; }
  let m = gid.z;
  W[m * SS3 + id] = select(0.0, 1.0, label[id] == m);
}`;
const weakBlurWGSL = () => `
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Wi: array<f32>;
@group(0) @binding(2) var<storage, read_write> Wo: array<f32>;
${weakHeadWGSL()}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = cellIdx(gid); if (id >= SS3) { return; }
  let b = gid.z * SS3;
  let k = id % p.S; let j = (id / p.S) % p.S; let i = id / p.S2;
  if (i == 0u || j == 0u || k == 0u || i == p.NN || j == p.NN || k == p.NN) { Wo[b + id] = Wi[b + id]; return; }
  let sn = Wi[b + id + p.S2] + Wi[b + id - p.S2] + Wi[b + id + p.S] + Wi[b + id - p.S] + Wi[b + id + 1u] + Wi[b + id - 1u];
  Wo[b + id] = (6.0 * Wi[b + id] + sn) / 12.0;     // linear: preserves sum_m w_m = 1
}`;
const weakSeedWGSL = () => `
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U0: array<f32>;
@group(0) @binding(2) var<storage, read> label: array<u32>;
@group(0) @binding(3) var<storage, read_write> Uw: array<f32>;
${weakHeadWGSL()}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = cellIdx(gid); if (id >= SS3 || p.NN == 0u) { return; }
  let m = gid.z;
  Uw[m * SS3 + id] = select(0.0, U0[id], label[id] == m);
}`;
const weakUpdateWGSL = () => `
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Ui: array<f32>;
@group(0) @binding(2) var<storage, read_write> Uo: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read> K: array<f32>;
@group(0) @binding(5) var<storage, read> Pd: array<f32>;
@group(0) @binding(6) var<storage, read> atoms: array<Atom>;
${weakHeadWGSL()}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = interior(gid); if (c.w == 0xffffffffu) { return; }
  let id = c.w; let m = gid.z; let b = m * SS3;
  if (atoms[m].Z <= 0.0) { Uo[b + id] = 0.0; return; }
  // pseudo-atom core: u = 0 inside its own r_c
  if (atoms[m].rc > 0.0) {
    let dx = (f32(c.x) - atoms[m].posI) * p.h; let dy = (f32(c.y) - atoms[m].posJ) * p.h; let dz = (f32(c.z) - atoms[m].posK) * p.h;
    if (sqrt(dx*dx + dy*dy + dz*dz) < atoms[m].rc) { Uo[b + id] = 0.0; return; }
  }
  let wc = W[b + id]; let uc = Ui[b + id];
  let wip = W[b + id + p.S2]; let wim = W[b + id - p.S2]; let wjp = W[b + id + p.S];
  let wjm = W[b + id - p.S]; let wkp = W[b + id + 1u]; let wkm = W[b + id - 1u];
  if (max(wc, max(max(max(wip, wim), max(wjp, wjm)), max(wkp, wkm))) < 1e-7) { Uo[b + id] = 0.0; return; }
  let flux = (Ui[b + id + p.S2] - uc) * (wip + wc) + (Ui[b + id - p.S2] - uc) * (wim + wc)
           + (Ui[b + id + p.S]  - uc) * (wjp + wc) + (Ui[b + id - p.S]  - uc) * (wjm + wc)
           + (Ui[b + id + 1u]   - uc) * (wkp + wc) + (Ui[b + id - 1u]   - uc) * (wkm + wc);
  Uo[b + id] = uc + ${HD_C.toFixed(8)} * 0.5 * flux + p.dt * (K[id] - 2.0 * Pd[b + id]) * uc * wc;
}`;
const weakRhoOtherWGSL = () => `
struct DomIdx { idx: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Uw: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> rhoOther: array<f32>;
@group(0) @binding(4) var<uniform> dom: DomIdx;
@group(0) @binding(5) var<storage, read> atoms: array<Atom>;
${weakHeadWGSL()}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = interior(gid); if (c.w == 0xffffffffu) { return; }
  let id = c.w; var r: f32 = 0.0;
  for (var n: u32 = 0u; n < NEL; n++) {
    let u = Uw[n * SS3 + id]; let q = W[n * SS3 + id] * u * u;
    if (n != dom.idx) { r += q; }
    else { let z = atoms[n].Z; if (${MULTI_OCC} && z > 1.0) { r += q * (z - 1.0) / z; } }
  }
  rhoOther[id] = r;
}`;
const weakNormWGSL = () => `
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Uw: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> normAtomic: array<atomic<u32>>;
${weakHeadWGSL()}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = interior(gid); if (c.w == 0xffffffffu) { return; }
  let m = gid.z; let u = Uw[m * SS3 + c.w];
  atomicAdd(&normAtomic[m], u32(W[m * SS3 + c.w] * u * u * p.h3 * ${NORM_SCALE.toFixed(1)} + ${NORM_RND}));
}`;
const weakNormalizeWGSL = () => `
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> Uw: array<f32>;
@group(0) @binding(2) var<storage, read> normFloat: array<f32>;
@group(0) @binding(3) var<storage, read> atoms: array<Atom>;
${weakHeadWGSL()}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = interior(gid); if (c.w == 0xffffffffu) { return; }
  let m = gid.z; let n = normFloat[m]; let z = atoms[m].Z;
  if (n > 0.0 && z > 0.0) { Uw[m * SS3 + c.w] *= sqrt(z / n); }
}`;
const weakAssembleWGSL = () => `
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Uw: array<f32>;
@group(0) @binding(2) var<storage, read> label: array<u32>;
@group(0) @binding(3) var<storage, read_write> U: array<f32>;
${weakHeadWGSL()}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = interior(gid); if (c.w == 0xffffffffu) { return; }
  let l = label[c.w];
  U[c.w] = select(0.0, Uw[l * SS3 + c.w], l < NEL);
}`;
const weakEnergyWGSL = () => `
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Uw: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> K: array<f32>;
@group(0) @binding(4) var<storage, read> Pd: array<f32>;
@group(0) @binding(5) var<storage, read_write> partials: array<f32>;
${weakHeadWGSL()}
var<workgroup> sn: array<f32, ${NRED_E * REDUCE_WG}>;
@compute @workgroup_size(${REDUCE_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wgid: vec3<u32>) {
  let NM = p.NN - 1u; let tot = NM * NM * NM; let stride = ${MAX_REDUCE_WG}u * ${REDUCE_WG}u; let NR = ${NRED_E}u;
  for (var q: u32 = 0u; q < NR; q++) { sn[lid * NR + q] = 0.0; }
  var cell = gid.x;
  loop {
    if (cell >= tot) { break; }
    let k = (cell % NM) + 1u; let j = ((cell / NM) % NM) + 1u; let i = (cell / (NM * NM)) + 1u;
    let id = i * p.S2 + j * p.S + k;
    for (var m: u32 = 0u; m < NEL; m++) {
      let b = m * SS3; let v = Uw[b + id]; let w = W[b + id]; let rho = w * v * v;
      // kinetic: 1/2 sum over the three forward faces of w_face (du)^2 h, w_face = (w_c + w_nb)/2
      let a = Uw[b + id + p.S2] - v; let bb = Uw[b + id + p.S] - v; let cc = Uw[b + id + 1u] - v;
      sn[lid * NR] += 0.5 * (0.5 * (w + W[b + id + p.S2]) * a * a + 0.5 * (w + W[b + id + p.S]) * bb * bb
                           + 0.5 * (w + W[b + id + 1u]) * cc * cc) * p.h;
      sn[lid * NR + 1u] += -K[id] * rho * p.h3;
      sn[lid * NR + 2u] += Pd[b + id] * rho * p.h3;
      sn[lid * NR + 3u] += rho * f32(i) * p.h * p.h3;
      sn[lid * NR + 4u] += rho * f32(j) * p.h * p.h3;
      sn[lid * NR + 5u] += rho * f32(k) * p.h * p.h3;
    }
    cell = cell + stride;
  }
  workgroupBarrier();
  for (var s: u32 = ${REDUCE_WG >> 1}u; s > 0u; s >>= 1u) {
    if (lid < s) { for (var q: u32 = 0u; q < NR; q++) { sn[lid * NR + q] += sn[(lid + s) * NR + q]; } }
    workgroupBarrier();
  }
  if (lid == 0u) { let base = wgid.x * NR; for (var q: u32 = 0u; q < NR; q++) { partials[base + q] = sn[q]; } }
}`;

const computeRhoWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read_write> rhoTotal: array<f32>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  let u = U[id];
  rhoTotal[id] = u * u;
}
`;

// Compute residual: r = -2*pi*rho - lap(P)
const computeResidualWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Pin: array<f32>;
@group(0) @binding(2) var<storage, read_write> Rout: array<f32>;
@group(0) @binding(3) var<storage, read> rhoTotal: array<f32>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let Pc = Pin[id];
  let lap = (Pin[id + p.S2] + Pin[id - p.S2]
           + Pin[id + p.S]  + Pin[id - p.S]
           + Pin[id + 1u]   + Pin[id - 1u]
           - 6.0 * Pc) * p.inv_h2;
  Rout[id] = -p.TWO_PI * rhoTotal[id] - lap;
}
`;

// Full-weighting 3D restriction (27-point stencil) — single field
const restrictWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> fine: array<f32>;
@group(0) @binding(2) var<storage, read_write> coarse: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NCM = ${NC - 1}u;
  let tot = NCM * NCM * NCM;
  if (gid.x >= tot) { return; }
  let K2 = (gid.x % NCM) + 1u;
  let J = ((gid.x / NCM) % NCM) + 1u;
  let I = (gid.x / (NCM * NCM)) + 1u;
  let fi = 2u * I; let fj = 2u * J; let fk = 2u * K2;

  var val: f32 = 8.0 * fine[fi*p.S2 + fj*p.S + fk];
  val += 4.0 * (fine[(fi+1u)*p.S2 + fj*p.S + fk] + fine[(fi-1u)*p.S2 + fj*p.S + fk]
              + fine[fi*p.S2 + (fj+1u)*p.S + fk] + fine[fi*p.S2 + (fj-1u)*p.S + fk]
              + fine[fi*p.S2 + fj*p.S + (fk+1u)] + fine[fi*p.S2 + fj*p.S + (fk-1u)]);
  val += 2.0 * (fine[(fi+1u)*p.S2 + (fj+1u)*p.S + fk] + fine[(fi+1u)*p.S2 + (fj-1u)*p.S + fk]
              + fine[(fi-1u)*p.S2 + (fj+1u)*p.S + fk] + fine[(fi-1u)*p.S2 + (fj-1u)*p.S + fk]
              + fine[(fi+1u)*p.S2 + fj*p.S + (fk+1u)] + fine[(fi+1u)*p.S2 + fj*p.S + (fk-1u)]
              + fine[(fi-1u)*p.S2 + fj*p.S + (fk+1u)] + fine[(fi-1u)*p.S2 + fj*p.S + (fk-1u)]
              + fine[fi*p.S2 + (fj+1u)*p.S + (fk+1u)] + fine[fi*p.S2 + (fj+1u)*p.S + (fk-1u)]
              + fine[fi*p.S2 + (fj-1u)*p.S + (fk+1u)] + fine[fi*p.S2 + (fj-1u)*p.S + (fk-1u)]);
  val += fine[(fi+1u)*p.S2 + (fj+1u)*p.S + (fk+1u)] + fine[(fi+1u)*p.S2 + (fj+1u)*p.S + (fk-1u)]
       + fine[(fi+1u)*p.S2 + (fj-1u)*p.S + (fk+1u)] + fine[(fi+1u)*p.S2 + (fj-1u)*p.S + (fk-1u)]
       + fine[(fi-1u)*p.S2 + (fj+1u)*p.S + (fk+1u)] + fine[(fi-1u)*p.S2 + (fj+1u)*p.S + (fk-1u)]
       + fine[(fi-1u)*p.S2 + (fj-1u)*p.S + (fk+1u)] + fine[(fi-1u)*p.S2 + (fj-1u)*p.S + (fk-1u)];

  coarse[I * ${SC2}u + J * ${SC}u + K2] = val * 0.015625;
}
`;

// Weighted Jacobi on coarse grid — single field
const coarseSmoothWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Ein: array<f32>;
@group(0) @binding(2) var<storage, read_write> Eout: array<f32>;
@group(0) @binding(3) var<storage, read> coarseRhs: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NCM = ${NC - 1}u;
  let tot = NCM * NCM * NCM;
  if (gid.x >= tot) { return; }
  let K2 = (gid.x % NCM) + 1u;
  let J = ((gid.x / NCM) % NCM) + 1u;
  let I = (gid.x / (NCM * NCM)) + 1u;
  let cid = I * ${SC2}u + J * ${SC}u + K2;

  let ec = Ein[cid];
  let sum_nbr = Ein[cid + ${SC2}u] + Ein[cid - ${SC2}u]
              + Ein[cid + ${SC}u]  + Ein[cid - ${SC}u]
              + Ein[cid + 1u]      + Ein[cid - 1u];
  let hc2 = 4.0 * p.h2;
  let f = coarseRhs[cid];
  Eout[cid] = 0.3333 * ec + (sum_nbr + hc2 * f) / 9.0;
}
`;

// Trilinear prolongation + additive correction to P — single field
const prolongCorrectWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Ec: array<f32>;
@group(0) @binding(2) var<storage, read_write> Pf: array<f32>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;

  let ci = i / 2u; let cj = j / 2u; let ck = k / 2u;
  let ci1 = min(ci + (i & 1u), ${NC}u);
  let cj1 = min(cj + (j & 1u), ${NC}u);
  let ck1 = min(ck + (k & 1u), ${NC}u);
  let wi = select(1.0, 0.5, (i & 1u) == 1u);
  let wj = select(1.0, 0.5, (j & 1u) == 1u);
  let wk = select(1.0, 0.5, (k & 1u) == 1u);
  let wi1 = 1.0 - wi; let wj1 = 1.0 - wj; let wk1 = 1.0 - wk;

  var corr: f32 = 0.0;
  corr += wi  * wj  * wk  * Ec[ci  * ${SC2}u + cj  * ${SC}u + ck];
  corr += wi  * wj  * wk1 * Ec[ci  * ${SC2}u + cj  * ${SC}u + ck1];
  corr += wi  * wj1 * wk  * Ec[ci  * ${SC2}u + cj1 * ${SC}u + ck];
  corr += wi  * wj1 * wk1 * Ec[ci  * ${SC2}u + cj1 * ${SC}u + ck1];
  corr += wi1 * wj  * wk  * Ec[ci1 * ${SC2}u + cj  * ${SC}u + ck];
  corr += wi1 * wj  * wk1 * Ec[ci1 * ${SC2}u + cj  * ${SC}u + ck1];
  corr += wi1 * wj1 * wk  * Ec[ci1 * ${SC2}u + cj1 * ${SC}u + ck];
  corr += wi1 * wj1 * wk1 * Ec[ci1 * ${SC2}u + cj1 * ${SC}u + ck1];

  let fid = i * p.S2 + j * p.S + k;
  Pf[fid] += 0.5 * corr;
}
`;
// NOTE 2026-12-07 (read, not yet run-tested): with computeResidualWGSL's r = -2 pi rho - lap P and coarseSmoothWGSL
// solving -lap E = f, this correction has lap E = -r, i.e. the OPPOSITE sign to the one that removes the residual
// (lap(P+E) = -2 pi rho needs lap E = +r). Used only by the old total-Poisson + SIC path (>5 domains without ?pot=),
// whose V_ee was found ~2.5 Ha low in CH4 (2026-11-14). Left as it is; the direct-path V-cycle below has its own shaders.

// ---- 2026-12-07 MULTILEVEL V-CYCLE for the direct-path potentials (?mg=1 -> window.USER_POT_MG) ----
// The direct path relaxes each P_direct[m] (lap P = -2 pi rho_other) by explicit sweeps; the lowest mode decays ~7e-5 per
// sweep on a 260-cell box, so the far field lags by ~10^3 steps and V_ee reads ~1.9 Ha high on the alanine dipeptide
// (hold test 2026-12-07: excess 1.89 -> 0.58 -> 0.29 -> 0.19 Ha over three 1200-step legs with psi held). One V-cycle
// per domain per step (levels NN, NN/2, ... down to 4 cells; damped Jacobi omega = 2/3 on every level; full weighting;
// trilinear prolongation; zero Dirichlet error on coarse boundaries, so the fine boundary values are kept) solves the
// same discrete equation as the sweeps, with every wavelength reduced in one cycle. Same fixed point, no new physics.
const MG_LEVELS = (() => { const L = [NN]; while (L[L.length - 1] >= 8) L.push(Math.floor(L[L.length - 1] / 2)); return L; })();
const mgLvl = (l) => { const N = MG_LEVELS[l], S = N + 1, Hl = hGrid * Math.pow(2, l); return { N, S, S2: S * S, H2: Hl * Hl, NI: (N - 1) * (N - 1) * (N - 1) }; };
const mgHead = (A) => `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = ${A.N - 1}u;
  if (gid.x >= ${A.NI}u) { return; }
  let k = (gid.x % NM) + 1u; let j = ((gid.x / NM) % NM) + 1u; let i = (gid.x / (NM * NM)) + 1u;
  let id = i * ${A.S2}u + j * ${A.S}u + k;`;
const mgLap = (A, u) => `(${u}[id + ${A.S2}u] + ${u}[id - ${A.S2}u] + ${u}[id + ${A.S}u] + ${u}[id - ${A.S}u] + ${u}[id + 1u] + ${u}[id - 1u])`;
// level 0 residual: r = 2 pi rho + lap(P)/h^2   (fine grid, uses the fine dispatch layout)
const mgResid0WGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> rho: array<f32>;
@group(0) @binding(3) var<storage, read_write> r: array<f32>;
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let cell = cellIdx(gid);
  if (cell >= NM * NM * NM) { return; }
  let k = (cell % NM) + 1u; let j = ((cell / NM) % NM) + 1u; let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  let lap = u[id + p.S2] + u[id - p.S2] + u[id + p.S] + u[id - p.S] + u[id + 1u] + u[id - 1u] - 6.0 * u[id];
  r[id] = p.TWO_PI * rho[id] + lap * p.inv_h2;
}`;
// coarse residual on level l: r = f + lap(u)/H^2
const mgResidWGSL = (A) => `
@group(0) @binding(0) var<storage, read> u: array<f32>;
@group(0) @binding(1) var<storage, read> f: array<f32>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
${mgHead(A)}
  r[id] = f[id] + (${mgLap(A, 'u')} - 6.0 * u[id]) * ${(1 / A.H2).toExponential(8)};
}`;
// damped Jacobi (omega 2/3) for -lap u = f on level l
const mgSmoothWGSL = (A) => `
@group(0) @binding(0) var<storage, read> u: array<f32>;
@group(0) @binding(1) var<storage, read_write> uo: array<f32>;
@group(0) @binding(2) var<storage, read> f: array<f32>;
${mgHead(A)}
  uo[id] = u[id] / 3.0 + (${mgLap(A, 'u')} + ${A.H2.toExponential(8)} * f[id]) / 9.0;
}`;
// full weighting, level F -> level C (coarse cell I sits on fine cell 2I)
const mgRestrictWGSL = (F, C) => `
@group(0) @binding(0) var<storage, read> fine: array<f32>;
@group(0) @binding(1) var<storage, read_write> coarse: array<f32>;
${mgHead(C)}
  let fc = (2u * i) * ${F.S2}u + (2u * j) * ${F.S}u + 2u * k;
  var v: f32 = 0.0;
  for (var a: i32 = -1; a <= 1; a++) { for (var b: i32 = -1; b <= 1; b++) { for (var c: i32 = -1; c <= 1; c++) {
    let w = f32((2 - abs(a)) * (2 - abs(b)) * (2 - abs(c)));
    v += w * fine[u32(i32(fc) + a * ${F.S2} + b * ${F.S} + c)];
  } } }
  coarse[id] = v * 0.015625;
}`;
// trilinear prolongation level C -> level F, added to u (fine-level variant uses the fine dispatch layout)
const mgProlongBody = (F, C) => `
  let ci = i / 2u; let cj = j / 2u; let ck = k / 2u;
  let ci1 = min(ci + (i & 1u), ${C.N}u); let cj1 = min(cj + (j & 1u), ${C.N}u); let ck1 = min(ck + (k & 1u), ${C.N}u);
  let wi = select(1.0, 0.5, (i & 1u) == 1u); let wj = select(1.0, 0.5, (j & 1u) == 1u); let wk = select(1.0, 0.5, (k & 1u) == 1u);
  let wi1 = 1.0 - wi; let wj1 = 1.0 - wj; let wk1 = 1.0 - wk;
  let a0 = ci * ${C.S2}u; let a1 = ci1 * ${C.S2}u; let b0 = cj * ${C.S}u; let b1 = cj1 * ${C.S}u;
  let corr = wi * (wj * (wk * e[a0 + b0 + ck] + wk1 * e[a0 + b0 + ck1]) + wj1 * (wk * e[a0 + b1 + ck] + wk1 * e[a0 + b1 + ck1]))
           + wi1 * (wj * (wk * e[a1 + b0 + ck] + wk1 * e[a1 + b0 + ck1]) + wj1 * (wk * e[a1 + b1 + ck] + wk1 * e[a1 + b1 + ck1]));
  u[id] += corr;
}`;
const mgProlongWGSL = (F, C) => `
@group(0) @binding(0) var<storage, read> e: array<f32>;
@group(0) @binding(1) var<storage, read_write> u: array<f32>;
${mgHead(F)}${mgProlongBody(F, C)}`;
const mgProlong0WGSL = (C) => `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> e: array<f32>;
@group(0) @binding(2) var<storage, read_write> u: array<f32>;
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let cell = cellIdx(gid);
  if (cell >= NM * NM * NM) { return; }
  let k = (cell % NM) + 1u; let j = ((cell / NM) % NM) + 1u; let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;${mgProlongBody(null, C)}`;
let MGD = null;   // { PL: {...}, B: {...}, G: {...} } built when USER_POT_MG and the direct path is on

// === Atomic norm accumulation (scales to 1000+ atoms) ===
const accumNormsWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read> label: array<u32>;
@group(0) @binding(3) var<storage, read_write> normAtomic: array<atomic<u32>>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  let v = U[id];
  let contrib = u32(v * v * p.h3 * ${NORM_SCALE.toFixed(1)} + ${NORM_RND});
  atomicAdd(&normAtomic[label[id]], contrib);
}
`;

// Decode atomic u32 norms to f32
const decodeNormsWGSL = `
@group(0) @binding(0) var<storage, read> normAtomic: array<u32>;
@group(0) @binding(1) var<storage, read_write> normFloat: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ${MAX_ATOMS}u) { return; }
  normFloat[gid.x] = f32(normAtomic[gid.x]) * ${NORM_INV_SCALE};
}
`;

// s-NODE projection (USER_SNODE). Shell cell = a domain cell with faces onto core-excluded cells; weight A = that
// face count. Per label: sums of A*u (split +/- for the unsigned atomics) and of A^2; then u -= A * sum(A u)/sum(A^2)
// on the shell cells, which makes the area-weighted mean of u over the label's shell exactly zero.
const snodeCoreWGSL = `
fn snInCore(ci: u32, cj: u32, ck: u32) -> bool {
  for (var n: u32 = 0u; n < ${NELEC}u; n++) {
    if (atoms[n].rc > 0.0 && atoms[n].Z_nuc > 0.0) {
      let dx = (f32(ci) - atoms[n].posI) * p.h;
      let dy = (f32(cj) - atoms[n].posJ) * p.h;
      let dz = (f32(ck) - atoms[n].posK) * p.h;
      if (sqrt(dx*dx + dy*dy + dz*dz) < atoms[n].rc) { return true; }
    }
  }
  return false;
}
fn snShellA(i: u32, j: u32, k: u32) -> f32 {
  if (snInCore(i, j, k)) { return 0.0; }
  var a: f32 = 0.0;
  if (snInCore(i + 1u, j, k)) { a += 1.0; }
  if (snInCore(i - 1u, j, k)) { a += 1.0; }
  if (snInCore(i, j + 1u, k)) { a += 1.0; }
  if (snInCore(i, j - 1u, k)) { a += 1.0; }
  if (snInCore(i, j, k + 1u)) { a += 1.0; }
  if (snInCore(i, j, k - 1u)) { a += 1.0; }
  return a;
}`;
const snodeAccumWGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read> label: array<u32>;
@group(0) @binding(3) var<storage, read> atoms: array<Atom>;
@group(0) @binding(4) var<storage, read_write> snA: array<atomic<u32>>;
${cellIdxWGSL}
${snodeCoreWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let cell = cellIdx(gid);
  if (cell >= NM * NM * NM) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let a = snShellA(i, j, k);
  if (a == 0.0) { return; }
  let id = i * p.S2 + j * p.S + k;
  let lbl = label[id];
  let v = a * U[id];
  if (v > 0.0) { atomicAdd(&snA[lbl], u32(v * ${SN_SCALE.toFixed(1)} + 0.5)); }
  else { atomicAdd(&snA[${MAX_ATOMS}u + lbl], u32(-v * ${SN_SCALE.toFixed(1)} + 0.5)); }
  atomicAdd(&snA[${2 * MAX_ATOMS}u + lbl], u32(a * a * ${SN_SCALE.toFixed(1)} + 0.5));
}
`;
const snodeDecodeWGSL = `
@group(0) @binding(0) var<storage, read> snA: array<u32>;
@group(0) @binding(1) var<storage, read_write> snF: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ${3 * MAX_ATOMS}u) { return; }
  snF[gid.x] = f32(snA[gid.x]) / ${SN_SCALE.toFixed(1)};
}
`;
const snodeApplyWGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> U: array<f32>;
@group(0) @binding(2) var<storage, read> label: array<u32>;
@group(0) @binding(3) var<storage, read> atoms: array<Atom>;
@group(0) @binding(4) var<storage, read> snF: array<f32>;
${cellIdxWGSL}
${snodeCoreWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let cell = cellIdx(gid);
  if (cell >= NM * NM * NM) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let a = snShellA(i, j, k);
  if (a == 0.0) { return; }
  let id = i * p.S2 + j * p.S + k;
  let lbl = label[id];
  let a2 = snF[${2 * MAX_ATOMS}u + lbl];
  if (a2 > 0.0) { U[id] = U[id] - a * (snF[lbl] - snF[${MAX_ATOMS}u + lbl]) / a2; }
}
`;

// Energy-only reduce: just T, V_eK, V_ee (3 values, REDUCE_WG=128)
const MAX_REDUCE_WG = 256;
const reduceEnergyWGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read> Pv: array<f32>;
@group(0) @binding(3) var<storage, read> K: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
@group(0) @binding(5) var<storage, read> label: array<u32>;
@group(0) @binding(6) var<storage, read> atoms: array<Atom>;

fn isInsideExcl(ci: u32, cj: u32, ck: u32, lbl: u32) -> bool {
  let rc = ${ENERGY_INNER ? 'atoms[lbl].rc' : 'max(atoms[lbl].rc, ' + R_SING + ')'};
  let dx = (f32(ci) - atoms[lbl].posI) * p.h;
  let dy = (f32(cj) - atoms[lbl].posJ) * p.h;
  let dz = (f32(ck) - atoms[lbl].posK) * p.h;
  if (sqrt(dx*dx + dy*dy + dz*dz) < rc) { return true; }
  // USER_FULL_RC: every core excludes every domain in the update (isInsideRc), so the readout must too --
  // otherwise a domain bordering ANOTHER atom's core is charged a gradient the solver never saw.
  ${(FULL_RC && CORE_LIST.length) ? `${CORE_ARR}
  for (var t: u32 = 0u; t < ${CORE_LIST.length}u; t++) {
    let nrc = coreIdx[t];
    if (atoms[nrc].rc > 0.0 && atoms[nrc].Z_nuc > 0.0) {
      let ex = (f32(ci) - atoms[nrc].posI) * p.h; let ey = (f32(cj) - atoms[nrc].posJ) * p.h; let ez = (f32(ck) - atoms[nrc].posK) * p.h;
      if (sqrt(ex*ex + ey*ey + ez*ez) < atoms[nrc].rc) { return true; }
    }
  }` : ''}
  return false;
}

var<workgroup> sn: array<f32, ${NRED_E * REDUCE_WG}>;

@compute @workgroup_size(${REDUCE_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wgid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let stride = ${MAX_REDUCE_WG}u * ${REDUCE_WG}u;
  let NR = ${NRED_E}u;

  for (var q: u32 = 0u; q < NR; q++) { sn[lid * NR + q] = 0.0; }

  var cell = gid.x;
  loop {
    if (cell >= tot) { break; }
    let k = (cell % NM) + 1u;
    let j = ((cell / NM) % NM) + 1u;
    let i = (cell / (NM * NM)) + 1u;
    let id = i * p.S2 + j * p.S + k;

    let v = U[id];
    let rho = v * v;
    let myL = label[id];

    // Skip points inside r_c exclusion sphere (pseudopotential atoms only)
    if (isInsideExcl(i, j, k, myL)) { cell = cell + stride; continue; }

    // Gradients: zero if neighbor is inside any exclusion sphere (Neumann BC)
    let sameL_ip = label[id + p.S2] == myL && !isInsideExcl(i+1u, j, k, myL);
    let sameL_jp = label[id + p.S]  == myL && !isInsideExcl(i, j+1u, k, myL);
    let sameL_kp = label[id + 1u]   == myL && !isInsideExcl(i, j, k+1u, myL);
    let a = select(0.0, U[id + p.S2] - v, sameL_ip);
    let b = select(0.0, U[id + p.S]  - v, sameL_jp);
    let c = select(0.0, U[id + 1u]   - v, sameL_kp);
    sn[lid * NR]        += 0.5 * (a * a + b * b + c * c) * p.h;
    // Surface energy (beta/2) INT psi^2 dS. All six faces are counted, so each interface
    // face is paid once from each side, as the functional requires. Folded into the
    // localisation slot because it arises from the same integration by parts.
    if (p.beta != 0.0) {
      var nfaceE: f32 = 0.0;
      let lE_ip = label[id + p.S2]; let fE_ip = betaW(lE_ip, myL, atoms[lE_ip], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
      let lE_im = label[id - p.S2]; let fE_im = betaW(lE_im, myL, atoms[lE_im], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
      let lE_jp = label[id + p.S]; let fE_jp = betaW(lE_jp, myL, atoms[lE_jp], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
      let lE_jm = label[id - p.S]; let fE_jm = betaW(lE_jm, myL, atoms[lE_jm], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
      let lE_kp = label[id + 1u]; let fE_kp = betaW(lE_kp, myL, atoms[lE_kp], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
      let lE_km = label[id - 1u]; let fE_km = betaW(lE_km, myL, atoms[lE_km], atoms[myL], select(p.betaInter, 0.0, p.betaInter > 2.5));
      if (p.betaInter > 1.5) {
        nfaceE = betaArea(select(0.0, 1.0, isInsideExcl(i+1u, j, k, myL)), select(0.0, 1.0, isInsideExcl(i-1u, j, k, myL)),
                          select(0.0, 1.0, isInsideExcl(i, j+1u, k, myL)), select(0.0, 1.0, isInsideExcl(i, j-1u, k, myL)),
                          select(0.0, 1.0, isInsideExcl(i, j, k+1u, myL)), select(0.0, 1.0, isInsideExcl(i, j, k-1u, myL)), p.betaIso);
      } else {
        nfaceE = betaArea(fE_ip, fE_im, fE_jp, fE_jm, fE_kp, fE_km, p.betaIso);
      }
      if (p.betaInter > 2.5) { nfaceE += betaArea(fE_ip, fE_im, fE_jp, fE_jm, fE_kp, fE_km, p.betaIso); }   // core + pair walls (2026-12-03)
      let bLocE = select(atoms[myL].betaD, sqrt(2.0 * max(2.0 * Pv[id] - K[id] + atoms[myL].betaD, 0.0)), p.betaIso > 1.5);   // local WKB (2026-12-03)
      sn[lid * NR]      += 0.5 * bLocE * rho * nfaceE * p.h2;   // per-domain beta (2026-11-25)
    }
    sn[lid * NR + 1u]   += -K[id] * rho * p.h3;
    sn[lid * NR + 2u]   += Pv[id] * rho * p.h3;

    // Electronic dipole: -∫ ρ(r)·r dV  (negative sign applied on CPU)
    let xi = f32(i) * p.h;
    let yj = f32(j) * p.h;
    let zk = f32(k) * p.h;
    sn[lid * NR + 3u]   += rho * xi * p.h3;
    sn[lid * NR + 4u]   += rho * yj * p.h3;
    sn[lid * NR + 5u]   += rho * zk * p.h3;

    cell = cell + stride;
  }

  workgroupBarrier();

  for (var s: u32 = ${REDUCE_WG >> 1}u; s > 0u; s >>= 1u) {
    if (lid < s) {
      for (var q: u32 = 0u; q < NR; q++) {
        sn[lid * NR + q] += sn[(lid + s) * NR + q];
      }
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let base = wgid.x * NR;
    for (var q: u32 = 0u; q < NR; q++) {
      partials[base + q] = sn[q];
    }
  }
}
`;

const finalizeEnergyWGSL = `
struct NWG { count: u32 }
@group(0) @binding(0) var<storage, read> partials: array<f32>;
@group(0) @binding(1) var<storage, read_write> sums: array<f32>;
@group(0) @binding(2) var<uniform> nwg: NWG;

var<workgroup> wg: array<f32, ${NRED_E * REDUCE_WG}>;

@compute @workgroup_size(${REDUCE_WG})
fn main(@builtin(local_invocation_index) lid: u32) {
  let NR = ${NRED_E}u;
  for (var q: u32 = 0u; q < NR; q++) { wg[lid * NR + q] = 0.0; }

  for (var i: u32 = lid; i < nwg.count; i += ${REDUCE_WG}u) {
    for (var q: u32 = 0u; q < NR; q++) {
      wg[lid * NR + q] += partials[i * NR + q];
    }
  }

  workgroupBarrier();

  for (var s: u32 = ${REDUCE_WG >> 1}u; s > 0u; s >>= 1u) {
    if (lid < s) {
      for (var q: u32 = 0u; q < NR; q++) {
        wg[lid * NR + q] += wg[(lid + s) * NR + q];
      }
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    for (var q: u32 = 0u; q < NR; q++) {
      sums[q] = wg[q];
    }
  }
}
`;

// Buffer domains: pin the partition OUTSIDE an interior window, leave it free inside.
//
// FREEZE_BOUNDARY is all-or-nothing, and neither setting is what a corrugation measurement wants.
// Frozen, the free-boundary stationarity condition is never imposed. Free, a finite chain relaxes
// its two terminal domains into the vacuum beyond the end kernels -- worth 2.25 eV on seven atoms,
// six times the corrugation itself, and it does not cancel between registries. (The same effect
// costs a lone H atom ~0.1 Ha; see the note at the evolution gate.)
//
// Restoring the initial labels outside [lo, hi] after each evolution step holds the ends while the
// interior boundaries move, so the measurement region satisfies the condition the model states.
const restoreOuterLabelsWGSL = `
${paramStructWGSL}
struct Win { lo: u32, hi: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> labelInit: array<u32>;
@group(0) @binding(2) var<storage, read_write> label: array<u32>;
@group(0) @binding(3) var<uniform> win: Win;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(g);
  if (cell >= tot) { return; }
  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;
  if (i < win.lo || i > win.hi) { label[id] = labelInit[id]; }
}
`;

const normalizeWGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> U: array<f32>;
@group(0) @binding(2) var<storage, read> normFloat: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<storage, read> atoms: array<Atom>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(g);
  if (cell >= tot) { return; }

  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let lbl = label[id];
  let n = normFloat[lbl];
  let Zeff = atoms[lbl].Z;
  // HOMOGENISED DOMAIN: flatten to a constant here, then let the ordinary scaling set the
  // amplitude. Writing 1.0 and scaling by sqrt(Zeff/n) reaches the correct uniform value
  // sqrt(Zeff/V) within two passes and is a fixed point thereafter, because this scaling
  // PRESERVES uniformity. V is the domain's own volume, which keeps moving -- the outer
  // boundary is free, set by non-overlap with the neighbouring domains, and only r_c is imposed.
  let uh = select(U[id], 1.0, atoms[lbl].homog > 0.5);
  // Normalize so that ∫U² dV = Z_eff
  if (n > 0.0 && Zeff > 0.0) { U[id] = uh * sqrt(Zeff / n); }
}
`;

// Compact extract: 4 slices (density, elementZ, boundary, K line) instead of NELEC slices
const extractWGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read> label: array<u32>;
@group(0) @binding(3) var<storage, read> K: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<storage, read> atoms: array<Atom>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  let j = g.y;
  let SS = p.NN + 1u;
  if (i > p.NN || j > p.NN) { return; }

  let sk = p.sliceK;

  // K line + w(r) cutoff line along j=sliceK axis
  if (j == 0u) {
    let lineIdx = i * p.S2 + sk * p.S + sk;
    out[3u * SS * SS + i] = K[lineIdx];
    // Compute w(r) cutoff analytically
    let w_c = ${W_CUTOFF.toFixed(6)};
    var wVal: f32 = 1.0;
    if (w_c > 0.0) {
      let hw = 2.0 * p.h;
      let lbl = label[lineIdx];
      for (var n: u32 = 0u; n < ${NELEC}u; n++) {
        if (n == lbl) { continue; }
        let dx = (f32(i) - atoms[n].posI) * p.h;
        let dy = (f32(sk) - atoms[n].posJ) * p.h;
        let dz = (f32(sk) - atoms[n].posK) * p.h;
        let d = sqrt(dx*dx + dy*dy + dz*dz);
        let s = clamp((d - w_c + hw) / (2.0 * hw), 0.0, 1.0);
        wVal = min(wVal, s * s * (3.0 - 2.0 * s));
      }
    }
    out[3u * SS * SS + SS + i] = wVal;
  }

  if (i < 1u || i >= p.NN || j < 1u || j >= p.NN) {
    out[i * SS + j] = 0.0;
    out[SS * SS + i * SS + j] = 0.0;
    out[2u * SS * SS + i * SS + j] = 0.0;
    return;
  }

  let idx = i * p.S2 + j * p.S + sk;
  let u = U[idx];
  let lbl = label[idx];
  let Zlbl = atoms[lbl].Z;
  out[i * SS + j] = u * u;
  // Pack both Z and domain label: Z + label/1000 (label recoverable as fract * 1000)
  out[SS * SS + i * SS + j] = f32(lbl) + Zlbl * 1000.0;

  // Boundary detection: 1.0 = active (density present), 2.0 = broken (density ~zero both sides)
  let dens = u * u;
  var bnd = 0.0;
  if (i > 1u && i < p.NN - 1u) {
    let nbIdx = idx + p.S2;
    if (lbl != label[nbIdx]) {
      let nbDens = U[nbIdx] * U[nbIdx];
      if (dens > 1e-6 || nbDens > 1e-6) {
        bnd = 1.0;  // active boundary — bond exists
      } else {
        bnd = 2.0;  // broken boundary — no density on either side
      }
    }
  }
  if (bnd < 1.5 && j > 1u && j < p.NN - 1u) {
    let nbIdx = idx + p.S;
    if (lbl != label[nbIdx]) {
      let nbDens = U[nbIdx] * U[nbIdx];
      if (dens > 1e-6 || nbDens > 1e-6) {
        bnd = max(bnd, 1.0);
      } else {
        bnd = 2.0;
      }
    }
  }
  out[2u * SS * SS + i * SS + j] = bnd;
}
`;

// === Nuclear dynamics shaders ===

// Two force methods: HF integral (small systems) and gradient-of-P (large systems)
const USE_GRADP_FORCE = window.USER_GRADP_FORCE !== undefined ? window.USER_GRADP_FORCE : true;  // default on
const FORCE_RADIUS = USE_GRADP_FORCE ? Math.max(5, Math.round(3.0 / hGrid)) : 0;  // 3 au local sphere

// VOLUME-INTEGRAL NUCLEAR FORCE -- the analytic derivative of the discretised V_eK.
//
// WHY THE POINT GRADIENT IS WRONG.  Differencing grad V at the nucleus samples the WORST-resolved
// point in the problem: truncation error is O(h^2 grad^3 V) and grad^3 V is largest exactly at the
// cusp.  Averaging over a sphere of radius a does not fix it -- <grad V> = grad V(0) +
// (a^2/10) grad(lap V) and lap V = -4 pi rho by Poisson, so the bias is O(a^2 grad rho) with
// grad rho largest at the nucleus too.  Measured on mol_fast's identical scheme at FIXED H2
// geometry, varying only that radius: -0.050 / -0.032 / -0.006 / +0.027 for a = 0.24..0.96 a0.
// No plateau; the SIGN is set by the smoothing radius.
//
// AND THE PHYSICS IS ELSEWHERE.  The force comes from the ASYMMETRY of the density -- charge
// displaced into the bond.  Near the nucleus the density is nearly spherical and a spherical
// distribution exerts zero net force, so the badly-resolved cusp contributes almost nothing to
// the true answer while the well-resolved bonding region contributes nearly all of it.  A point
// gradient weights these exactly the wrong way round.
//
// THE VOLUME FORM.  V_eK = -sum_a Z_a INT rho / r_eff with r_eff = max(r, R_SING) for a bare
// kernel and max(r, rc) for a pseudo-kernel.  Differentiating,
//
//     F_a = Z_a INT rho(r) (r - R_a) / r^3 dV ,   over r > r_clamp ONLY
//
// Inside the clamp the potential is FLAT, so those cells contribute exactly zero -- not a softened
// value, zero.  (Their density is zero anyway: isInsideRc / isInsideAnalytical exclude them.)
// Spread over the whole grid, errors average down instead of concentrating, and because this
// differentiates the SAME discretised energy the solver evaluates, it agrees with -dE/dR by
// construction up to the moving-partition (Pulay) term.
// Positions are used FRACTIONALLY; the gradP path rounds them to a cell, displacing the
// evaluation point by up to half a cell in the steepest part of the field.
// One workgroup per atom, striding the interior, shared-memory reduction.
const volForce_WGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read_write> forceSums: array<f32>;
@group(0) @binding(3) var<storage, read> atoms: array<Atom>;

var<workgroup> sx: array<f32, 256>;
var<workgroup> sy: array<f32, 256>;
var<workgroup> sz: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let atom = wg.x;
  let lid = l.x;
  var ax: f32 = 0.0; var ay: f32 = 0.0; var az: f32 = 0.0;
  let ZA = select(atoms[atom].Z, atoms[atom].Z_nuc, atoms[atom].Z <= 0.0);
  if (ZA > 0.0) {
    let rcA = atoms[atom].rc;
    let rClamp = select(${R_SING}, rcA, rcA > 0.0);
    let NM = p.NN - 1u;
    let tot = NM * NM * NM;
    for (var t: u32 = lid; t < tot; t += 256u) {
      let kk = (t % NM) + 1u;
      let jj = ((t / NM) % NM) + 1u;
      let ii = (t / (NM * NM)) + 1u;
      let id = ii * p.S2 + jj * p.S + kk;
      let u = U[id];
      let rho = u * u;
      if (rho == 0.0) { continue; }
      let dx = (f32(ii) - atoms[atom].posI) * p.h;
      let dy = (f32(jj) - atoms[atom].posJ) * p.h;
      let dz = (f32(kk) - atoms[atom].posK) * p.h;
      let r2 = dx*dx + dy*dy + dz*dz;
      let r = sqrt(r2);
      if (r < rClamp) { continue; }   // potential is FLAT inside: contributes exactly zero
      let g = rho / (r2 * r);
      ax += g * dx; ay += g * dy; az += g * dz;
    }
  }
  sx[lid] = ax; sy[lid] = ay; sz[lid] = az;
  workgroupBarrier();
  var stride: u32 = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) {
      sx[lid] += sx[lid + stride];
      sy[lid] += sy[lid + stride];
      sz[lid] += sz[lid + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (lid == 0u) {
    let c = ZA * p.h3;
    forceSums[atom * 3u] = c * sx[0];
    forceSums[atom * 3u + 1u] = c * sy[0];
    forceSums[atom * 3u + 2u] = c * sz[0];
  }
}
`;

const gradPtotal_WGSL = USE_GRADP_FORCE ? `
// Averaged gradient of total electron potential P in sphere around nucleus
// F_A = 2 * Z_A * <∇P>_R — uses converged P from multigrid V-cycle
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Pt: array<f32>;
@group(0) @binding(2) var<storage, read_write> forceSums: array<f32>;
@group(0) @binding(3) var<storage, read> atoms: array<Atom>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let atom = gid.x;
  if (atom >= ${NELEC}u) { return; }

  let ZA = select(atoms[atom].Z, atoms[atom].Z_nuc, atoms[atom].Z <= 0.0);
  if (ZA <= 0.0) {
    forceSums[atom * 3u] = 0.0;
    forceSums[atom * 3u + 1u] = 0.0;
    forceSums[atom * 3u + 2u] = 0.0;
    return;
  }

  let ci = i32(round(atoms[atom].posI));
  let cj = i32(round(atoms[atom].posJ));
  let ck = i32(round(atoms[atom].posK));
  let R = ${FORCE_RADIUS}i;
  let R2f = f32(R * R);
  let inv2h = 0.5 * p.inv_h;
  let S = i32(p.S);

  var sumFi: f32 = 0.0;
  var sumFj: f32 = 0.0;
  var sumFk: f32 = 0.0;
  var count: f32 = 0.0;

  for (var di: i32 = -R; di <= R; di++) {
    let ii = ci + di;
    if (ii < 1 || ii >= S - 1) { continue; }
    for (var dj: i32 = -R; dj <= R; dj++) {
      let jj = cj + dj;
      if (jj < 1 || jj >= S - 1) { continue; }
      for (var dk: i32 = -R; dk <= R; dk++) {
        let kk = ck + dk;
        if (kk < 1 || kk >= S - 1) { continue; }
        let r2 = f32(di*di + dj*dj + dk*dk);
        if (r2 > R2f) { continue; }

        let ui = u32(ii); let uj = u32(jj); let uk = u32(kk);
        let gI = (Pt[(ui+1u)*p.S2 + uj*p.S + uk] - Pt[(ui-1u)*p.S2 + uj*p.S + uk]) * inv2h;
        let gJ = (Pt[ui*p.S2 + (uj+1u)*p.S + uk] - Pt[ui*p.S2 + (uj-1u)*p.S + uk]) * inv2h;
        let gK = (Pt[ui*p.S2 + uj*p.S + (uk+1u)] - Pt[ui*p.S2 + uj*p.S + (uk-1u)]) * inv2h;
        sumFi += gI;
        sumFj += gJ;
        sumFk += gK;
        count += 1.0;
      }
    }
  }

  if (count > 0.0) {
    sumFi /= count;
    sumFj /= count;
    sumFk /= count;
  }

  forceSums[atom * 3u]      = 2.0 * ZA * sumFi;
  forceSums[atom * 3u + 1u] = 2.0 * ZA * sumFj;
  forceSums[atom * 3u + 2u] = 2.0 * ZA * sumFk;
}
` :
// Direct Coulomb force (HF integral) for small systems
`
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> U: array<f32>;
@group(0) @binding(2) var<storage, read_write> forceSums: array<f32>;
@group(0) @binding(3) var<storage, read> atoms: array<Atom>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let atom = gid.x;
  if (atom >= ${NELEC}u) { return; }

  let ZA = select(atoms[atom].Z, atoms[atom].Z_nuc, atoms[atom].Z <= 0.0);
  if (ZA <= 0.0) {
    forceSums[atom * 3u] = 0.0;
    forceSums[atom * 3u + 1u] = 0.0;
    forceSums[atom * 3u + 2u] = 0.0;
    return;
  }

  let Ri = atoms[atom].posI * p.h;
  let Rj = atoms[atom].posJ * p.h;
  let Rk = atoms[atom].posK * p.h;
  let h3 = p.h * p.h * p.h;
  let soft = ${SOFT_SQ.toFixed(4)} * p.h2;

  var fi: f32 = 0.0;
  var fj: f32 = 0.0;
  var fk: f32 = 0.0;

  let NM = i32(p.NN) - 1;
  for (var i: i32 = 1; i <= NM; i++) {
    let xi = f32(i) * p.h;
    let di = xi - Ri;
    for (var j: i32 = 1; j <= NM; j++) {
      let yj = f32(j) * p.h;
      let dj = yj - Rj;
      for (var k: i32 = 1; k <= NM; k++) {
        let zk = f32(k) * p.h;
        let dk = zk - Rk;
        let r2 = di*di + dj*dj + dk*dk + soft;
        let r = sqrt(r2);
        let inv_r3 = 1.0 / (r * r2);
        let id = u32(i) * p.S2 + u32(j) * p.S + u32(k);
        let rho = U[id] * U[id];
        let w = rho * inv_r3 * h3;
        fi += di * w;
        fj += dj * w;
        fk += dk * w;
      }
    }
  }

  forceSums[atom * 3u]      = ZA * fi;
  forceSums[atom * 3u + 1u] = ZA * fj;
  forceSums[atom * 3u + 2u] = ZA * fk;
}
`;

// Recompute nuclear potential K on GPU after nuclei move — adapted for atomBuf (loop)
// Analytical inner-sphere corrections for H (ψ = exp(-r)/√π, r < R_SING)
// T_inner = 2·[1/4 - exp(-2a)(a²/2 + a/2 + 1/4)]
// V_inner = -4·[1/4 - exp(-2a)(a/2 + 1/4)]
// No analytical inner-sphere corrections
const recomputeK_WGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> K: array<f32>;
@group(0) @binding(2) var<storage, read> atoms: array<Atom>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = cellIdx(gid);
  if (id >= p.S3) { return; }

  let k = id % p.S;
  let j = (id / p.S) % p.S;
  let i = id / p.S2;

  var Kval: f32 = 0.0;
  let soft_k = ${SOFT_SQ.toFixed(4)} * p.h2;  // Coulomb softening: r=sqrt(r²+h²) matching original
  for (var n: u32 = 0u; n < ${NELEC}u; n++) {
    let Za = atoms[n].Z;
    let Zn = select(Za, atoms[n].Z_nuc, atoms[n].Z_nuc > 0.0);
    if (Za <= 0.0 && Zn <= 0.0) { continue; }
    let di = (f32(i) - atoms[n].posI) * p.h;
    let dj = (f32(j) - atoms[n].posJ) * p.h;
    let dk = (f32(k) - atoms[n].posK) * p.h;
    let r2 = di*di + dj*dj + dk*dk;
    // Bare atoms (rc=0): clamp at R_SING. Pseudopotential (rc>0): hard cutoff at rc.
    // 2026-12-02 (review): the rc > 0 branch now matches gpuInitAccum exactly (r2 + 0.04 h^2), so a K rebuilt after a
    // nucleus move or an r_c update (USER_RC_FREE) is the same function as the K the run started with.
    let r_eff = select(max(sqrt(r2), ${R_SING}), max(sqrt(r2 + 0.04 * p.h2), atoms[n].rc), atoms[n].rc > 0.0);
    Kval += Zn / r_eff;
${fcoreTermWGSL('max(sqrt(r2), ' + R_SING + ')')}
${vpauliTermWGSL('sqrt(r2)')}
    // HOMOGENISED SHELL (USER_SHELL_Q / USER_SHELL_R). A charge shellQ spread uniformly over a
    // sphere of radius shellR screens the kernel OUTSIDE shellR and contributes only a CONSTANT
    // inside it -- Newton's theorem. With shellQ == Z_nuc the atom is exactly neutral outside
    // shellR, so binding can only come from charge that PENETRATES the shell. This is not the
    // same as reducing Z_nuc: a reduced point charge gets the monopole right and the interior
    // wrong. Inert when shellR is 0, so every existing run is unaffected.
    if (atoms[n].shellR > 0.0 && atoms[n].shellQ != 0.0) {
      let rsh = max(sqrt(r2), ${R_SING});
      Kval -= select(atoms[n].shellQ / atoms[n].shellR, atoms[n].shellQ / rsh, rsh > atoms[n].shellR);
    }
  }
  K[id] = Kval;
}
`;
const WG_RECOMPUTE_K = Math.ceil(S3 / 256);
// s-node projection, recorded into an encoder before a normalisation (USER_SNODE)
function encodeSnode(enc, c) {
  if (!SNODE) return;
  enc.clearBuffer(snAtomicBuf);
  let q = enc.beginComputePass(); q.setPipeline(snAccumPL); q.setBindGroup(0, snAccumBG[c]); dispatchLinear(q, INTERIOR); q.end();
  q = enc.beginComputePass(); q.setPipeline(snDecodePL); q.setBindGroup(0, snDecodeBG); q.dispatchWorkgroups(Math.ceil(3 * MAX_ATOMS / 256)); q.end();
  q = enc.beginComputePass(); q.setPipeline(snApplyPL); q.setBindGroup(0, snApplyBG[c]); dispatchLinear(q, INTERIOR); q.end();
}

// GPU init: split into two shaders to handle large atom counts
// Phase 1: accumulate K, find dominating atom by highest exp(-Z*r)
// Phase 2: set U from bestU values
const INIT_BATCH = 50;  // atoms per dispatch batch
const gpuInitAccumWGSL = `
${paramStructWGSL}
${atomStructWGSL}
struct Range { start: u32, count: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read_write> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> bestU: array<f32>;
@group(0) @binding(4) var<storage, read_write> label: array<u32>;
@group(0) @binding(5) var<uniform> range: Range;

${cellIdxWGSL}
${inSplitWGSL}
${cylSplitWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = cellIdx(gid);
  if (id >= p.S3) { return; }
  let kk = id % p.S;
  let j = (id / p.S) % p.S;
  let i = id / p.S2;
  let xi = f32(i) * p.h;
  let yj = f32(j) * p.h;
  let zk = f32(kk) * p.h;

  var Kval: f32 = K[id];
  var bU: f32 = bestU[id];
  var bestN: u32 = label[id];
  let soft_k = ${SOFT_SQ.toFixed(4)} * p.h2;  // Coulomb softening for bare atoms, matching original
  let end = range.start + range.count;

  for (var n: u32 = range.start; n < end; n++) {
    let Za = atoms[n].Z;
    let Zn = select(Za, atoms[n].Z_nuc, atoms[n].Z_nuc > 0.0); // nuclear charge (defaults to Z)
    if (Za <= 0.0 && Zn <= 0.0) { continue; }
    let dx = xi - atoms[n].posI * p.h;
    let dy = yj - atoms[n].posJ * p.h;
    let dz = zk - atoms[n].posK * p.h;
    let r2 = dx*dx + dy*dy + dz*dz;
    // Bare atoms (rc=0): clamp at R_SING. Pseudopotential (rc>0): hard cutoff at rc.
    let r = select(max(sqrt(r2), ${R_SING}), max(sqrt(r2 + 0.04 * p.h2), atoms[n].rc), atoms[n].rc > 0.0);
    Kval += Zn / r;
${fcoreTermWGSL('max(sqrt(r2), ' + R_SING + ')')}
${vpauliTermWGSL('sqrt(r2)')}
    // HOMOGENISED SHELL (USER_SHELL_Q / USER_SHELL_R). A charge shellQ spread uniformly over a
    // sphere of radius shellR screens the kernel OUTSIDE shellR and contributes only a CONSTANT
    // inside it -- Newton's theorem. With shellQ == Z_nuc the atom is exactly neutral outside
    // shellR, so binding can only come from charge that PENETRATES the shell. This is not the
    // same as reducing Z_nuc: a reduced point charge gets the monopole right and the interior
    // wrong. Inert when shellR is 0, so every existing run is unaffected.
    if (atoms[n].shellR > 0.0 && atoms[n].shellQ != 0.0) {
      let rsh = max(sqrt(r2), ${R_SING});
      Kval -= select(atoms[n].shellQ / atoms[n].shellR, atoms[n].shellQ / rsh, rsh > atoms[n].shellR);
    }
    // Normalized trial: ∫U²dV = Z_eff analytically (U = Zeff²/√π · exp(-Zeff·r))
    // Domains assigned by highest normalized density
    // Skip wavefunction init for bare protons (Za=0): no electron domain
    let Ze = atoms[n].initZeff;
    let rReal = sqrt(r2);
    let rCutInit = atoms[n].initRcut;
    // cylOK as well: splitType 5 must bind at initialisation, not only once a boundary moves
    let okSplit = inSplitAtom(dx, dy, dz, rReal, n) && cylOK(i, j, kk, n);
    let uTrial = select(Ze * Ze * ${(1/Math.sqrt(Math.PI)).toFixed(10)} * exp(-Ze * r), 0.0, rReal > rCutInit || Za <= 0.0 || !okSplit);
    if (uTrial > bU) { bU = uTrial; bestN = n; }
  }

  K[id] = Kval;
  bestU[id] = bU;
  label[id] = bestN;
}
`;

// Phase 2: set U directly from bestU (= exp(-Z*r) of winning atom)
const gpuInitFinalWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> bestU: array<f32>;
@group(0) @binding(2) var<storage, read_write> U: array<f32>;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = cellIdx(gid);
  if (id >= p.S3) { return; }
  U[id] = bestU[id];
}
`;

// ===== LOBPCG SHADERS =====

// Apply Hamiltonian: HU = -½∇²U/h² + V_eff·U, where V_eff = -K + 2P
// Same domain boundary/exclusion logic as updateU, but outputs H·U instead of time-stepping
const applyH_WGSL = `
${paramStructWGSL}
${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> Ui: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<storage, read> Pi: array<f32>;
@group(0) @binding(5) var<storage, read_write> HU: array<f32>;
@group(0) @binding(6) var<storage, read> atoms: array<Atom>;

fn distToAtom(ci: u32, cj: u32, ck: u32, n: u32) -> f32 {
  let dx = (f32(ci) - atoms[n].posI) * p.h;
  let dy = (f32(cj) - atoms[n].posJ) * p.h;
  let dz = (f32(ck) - atoms[n].posK) * p.h;
  return sqrt(dx*dx + dy*dy + dz*dz);
}

fn isInsideRc(ci: u32, cj: u32, ck: u32, lbl: u32) -> bool {
  let rc = atoms[lbl].rc;
  if (rc > 0.0 && distToAtom(ci, cj, ck, lbl) < rc) { return true; }
${rcAllLoopWGSL}
  return false;
}

fn isInsideAnalytical(ci: u32, cj: u32, ck: u32, lbl: u32) -> bool {
  return false;  // disabled: bare atoms use Coulomb softening
}

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }

  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  let myL = label[id];

  // Inside r_c exclusion: HU = 0
  if (isInsideRc(i, j, k, myL)) {
    HU[id] = 0.0;
    return;
  }

  let uc = Ui[id];

  // Neumann BC at domain boundaries and r_c surfaces
  let l_ip = label[id + p.S2]; let excl_ip = isInsideRc(i+1u, j, k, l_ip);
  let l_im = label[id - p.S2]; let excl_im = isInsideRc(i-1u, j, k, l_im);
  let l_jp = label[id + p.S];  let excl_jp = isInsideRc(i, j+1u, k, l_jp);
  let l_jm = label[id - p.S];  let excl_jm = isInsideRc(i, j-1u, k, l_jm);
  let l_kp = label[id + 1u];   let excl_kp = isInsideRc(i, j, k+1u, l_kp);
  let l_km = label[id - 1u];   let excl_km = isInsideRc(i, j, k-1u, l_km);

  let u_ip = select(${CE_GHOST('excl_ip')}, Ui[id + p.S2], l_ip == myL && !excl_ip);
  let u_im = select(${CE_GHOST('excl_im')}, Ui[id - p.S2], l_im == myL && !excl_im);
  let u_jp = select(${CE_GHOST('excl_jp')}, Ui[id + p.S],  l_jp == myL && !excl_jp);
  let u_jm = select(${CE_GHOST('excl_jm')}, Ui[id - p.S],  l_jm == myL && !excl_jm);
  let u_kp = select(${CE_GHOST('excl_kp')}, Ui[id + 1u],   l_kp == myL && !excl_kp);
  let u_km = select(${CE_GHOST('excl_km')}, Ui[id - 1u],   l_km == myL && !excl_km);

  let lap = u_ip + u_im + u_jp + u_jm + u_kp + u_km - 6.0 * uc;

  // H·U = -½∇²U + V_eff·U where V_eff = -K + 2P
  // toFixed forces a decimal point: JS renders 1.0 as "1", which is an AbstractInt in WGSL and
  // makes the whole expression integer-typed -- the shader then fails to compile in applyH.
  let kco = select(${KIN_C.toFixed(8)}, ${KIN_S.toFixed(8)}, myL >= ${FIRST_SHELL}u);
  HU[id] = -kco * lap * p.inv_h2 + (-K[id] + 2.0 * Pi[id]) * uc;
}
`;

// LOBPCG per-domain inner products: batched reduction
// Computes 6 products per domain for the Ritz problem:
//   <X|X>, <X|HX>, <W|W>, <W|HW>, <X|W>, <X|HW>  (2-vector Ritz)
// Additional 6 for 3-vector Ritz when P is available:
//   <P|P>, <P|HP>, <X|P>, <X|HP>, <W|P>, <W|HP>
const NRED_LOBPCG = 12;  // 12 inner products per domain
const MAX_LOBPCG_WG = Math.min(256, Math.ceil(INTERIOR / REDUCE_WG));
const lobpcgInnerWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> HX: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read> HW: array<f32>;
@group(0) @binding(5) var<storage, read> Pv: array<f32>;
@group(0) @binding(6) var<storage, read> HP: array<f32>;
@group(0) @binding(7) var<storage, read_write> partials: array<f32>;
@group(0) @binding(8) var<storage, read> label: array<u32>;

struct DomIdx { idx: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(9) var<uniform> dom: DomIdx;

var<workgroup> sn: array<f32, ${NRED_LOBPCG * REDUCE_WG}>;

@compute @workgroup_size(${REDUCE_WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wgid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let stride = ${MAX_LOBPCG_WG}u * ${REDUCE_WG}u;
  let NR = ${NRED_LOBPCG}u;

  for (var q: u32 = 0u; q < NR; q++) { sn[lid * NR + q] = 0.0; }

  var cell = gid.x;
  loop {
    if (cell >= tot) { break; }
    let k = (cell % NM) + 1u;
    let j = ((cell / NM) % NM) + 1u;
    let i = (cell / (NM * NM)) + 1u;
    let id = i * p.S2 + j * p.S + k;

    if (label[id] == dom.idx) {
      let x = X[id]; let hx = HX[id]; let w = W[id]; let hw = HW[id];
      let pv = Pv[id]; let hp = HP[id];
      let dV = p.h3;
      sn[lid * NR + 0u]  += x * x * dV;     // <X|X>
      sn[lid * NR + 1u]  += x * hx * dV;    // <X|HX>
      sn[lid * NR + 2u]  += w * w * dV;     // <W|W>
      sn[lid * NR + 3u]  += w * hw * dV;    // <W|HW>
      sn[lid * NR + 4u]  += x * w * dV;     // <X|W>
      sn[lid * NR + 5u]  += x * hw * dV;    // <X|HW>
      sn[lid * NR + 6u]  += pv * pv * dV;   // <P|P>
      sn[lid * NR + 7u]  += pv * hp * dV;   // <P|HP>
      sn[lid * NR + 8u]  += x * pv * dV;    // <X|P>
      sn[lid * NR + 9u]  += x * hp * dV;    // <X|HP>  (= <HX|P> by symmetry)
      sn[lid * NR + 10u] += w * pv * dV;    // <W|P>
      sn[lid * NR + 11u] += w * hp * dV;    // <W|HP>
    }

    cell = cell + stride;
  }

  workgroupBarrier();

  for (var s: u32 = ${REDUCE_WG >> 1}u; s > 0u; s >>= 1u) {
    if (lid < s) {
      for (var q: u32 = 0u; q < NR; q++) {
        sn[lid * NR + q] += sn[(lid + s) * NR + q];
      }
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let base = wgid.x * NR;
    for (var q: u32 = 0u; q < NR; q++) {
      partials[base + q] = sn[q];
    }
  }
}
`;

const lobpcgFinalizeWGSL = `
struct NWG { count: u32 }
@group(0) @binding(0) var<storage, read> partials: array<f32>;
@group(0) @binding(1) var<storage, read_write> sums: array<f32>;
@group(0) @binding(2) var<uniform> nwg: NWG;

var<workgroup> wg: array<f32, ${NRED_LOBPCG * REDUCE_WG}>;

@compute @workgroup_size(${REDUCE_WG})
fn main(@builtin(local_invocation_index) lid: u32) {
  let NR = ${NRED_LOBPCG}u;
  for (var q: u32 = 0u; q < NR; q++) { wg[lid * NR + q] = 0.0; }

  for (var i: u32 = lid; i < nwg.count; i += ${REDUCE_WG}u) {
    for (var q: u32 = 0u; q < NR; q++) {
      wg[lid * NR + q] += partials[i * NR + q];
    }
  }

  workgroupBarrier();

  for (var s: u32 = ${REDUCE_WG >> 1}u; s > 0u; s >>= 1u) {
    if (lid < s) {
      for (var q: u32 = 0u; q < NR; q++) {
        wg[lid * NR + q] += wg[(lid + s) * NR + q];
      }
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    for (var q: u32 = 0u; q < NR; q++) {
      sums[q] = wg[q];
    }
  }
}
`;

// Compute residual W = HX - lambda*X and precondition: W /= (diag(H) + shift)
// lambda is passed via uniform, diag(H) ≈ 3/h² + |V|
const lobpcgResidualWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> HX: array<f32>;
@group(0) @binding(3) var<storage, read_write> W: array<f32>;
@group(0) @binding(4) var<storage, read> label: array<u32>;
@group(0) @binding(5) var<storage, read> K: array<f32>;
@group(0) @binding(6) var<storage, read> Pot: array<f32>;

struct Lambda { val: f32, domIdx: u32, _p0: u32, _p1: u32 }
@group(0) @binding(7) var<uniform> lam: Lambda;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }

  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  if (label[id] != lam.domIdx) {
    W[id] = 0.0;
    return;
  }

  let r = HX[id] - lam.val * X[id];
  // Diagonal preconditioner: diag(H) = 3/h² + |V_eff|
  let vEff = abs(-K[id] + 2.0 * Pot[id]);
  let diagH = 3.0 * p.inv_h2 + vEff + 0.1;  // +0.1 shift for stability
  W[id] = r / diagH;
}
`;

// LOBPCG update: X_new = c0*X + c1*W + c2*P, P_new = c1*W + c2*P
// Coefficients from Ritz solve, passed via uniform buffer
const lobpcgUpdateWGSL = `
${paramStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Pv: array<f32>;
@group(0) @binding(4) var<storage, read> label: array<u32>;

struct Coeff { c0: f32, c1: f32, c2: f32, domIdx: u32 }
@group(0) @binding(5) var<uniform> coeff: Coeff;

${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let NM = p.NN - 1u;
  let tot = NM * NM * NM;
  let cell = cellIdx(gid);
  if (cell >= tot) { return; }

  let k = (cell % NM) + 1u;
  let j = ((cell / NM) % NM) + 1u;
  let i = (cell / (NM * NM)) + 1u;
  let id = i * p.S2 + j * p.S + k;

  if (label[id] != coeff.domIdx) { return; }

  let x = X[id]; let w = W[id]; let pv = Pv[id];
  X[id] = coeff.c0 * x + coeff.c1 * w + coeff.c2 * pv;
  Pv[id] = coeff.c1 * w + coeff.c2 * pv;
}
`;

// ===== GPU STATE =====
let device, paramsBuf, atomBuf, K_buf, sumsBuf, sumsReadBuf, sliceBuf, sliceReadBuf, partialsBuf, numWGBuf;
let normAtomicBuf, normFloatBuf, initOffsetBuf, bestR2Buf, initRangeBuf;
let snAtomicBuf, snFloatBuf, snAccumPL, snDecodePL, snApplyPL, snDecodeBG, snAccumBG = [], snApplyBG = [];   // USER_SNODE
let U_buf = [], P_buf = [], labelBuf, label2Buf, W_buf;
let rhoTotalBuf, residualBuf, Pc_buf = [], coarseRhsBuf;
let PotherBuf, PselfScratchBuf, sicBuf, sicResidualBuf, domainBufs = [], domGroupBuf = null;
let updatePL, evolveBoundaryPL, fixBoundaryUPL, jacobiSmoothPL;
let restoreOuterPL, restoreOuterBG, labelInitBuf, winBuf;
let reduceEnergyPL, finalizeEnergyPL, accumNormsPL, decodeNormsPL, normalizePL, extractPL;
let gpuInitAccumPL, gpuInitFinalPL;
let computeRhoPL, computeResidualPL, restrictPL, coarseSmoothPL, prolongCorrectPL;
let computeRhoSelfPL, subtractPselfPL;
let computeRhoOtherPL, copyPotherForLabelPL, initPdirectPL, relaxPdirectPL;
let initPtotalPL, relaxTotalBG = [], localSeedP = null;
// LOCAL self boxes: pipelines, buffers, bind groups; rebuilt by layoutLocalBoxes() when the labels outgrow them
const LOC = { PL: {}, built: false, need: true, NB: 0, TOT: 0, B: {}, G: {}, frames: 0, relayouts: 0 };
const LOCAL_MARGIN = window.USER_LOCAL_MARGIN || 1.0;      // au of padding around each group's cells
const LOCAL_WSTRIDE = window.USER_LOCAL_WSTRIDE || 2;       // stride of the wall direct sum
const LOCAL_CHECK = window.USER_LOCAL_CHECK || 10;          // frames between overflow checks
const LOCAL_WALL_EVERY = window.USER_LOCAL_WALL_EVERY || 5; // frames between wall updates
// 2026-12-05 COMPACT boxes (?locbox=1 -> USER_LOCAL_COMPACT): a box covers the domain's cells with u^2 > LOCAL_RHO_CUT
// (+ margin), not every labelled cell -- label boxes reach the outer wall (formaldehyde 2.65 x grid; chignolin would
// need hundreds of grids). Interior seeded with the box monopole 0.5 Q / sqrt(r^2 + 1) about the box charge centroid
// (the zero seed left P_self ~1.5 e-folds short at step 1000: V_ee +0.16 Ha on formaldehyde). Overflow judged on
// the CPU by the same cut. Cells of a domain outside its box keep P_total (their charge is below the cut).
const LOCAL_COMPACT = !!window.USER_LOCAL_COMPACT;
const LOCAL_RHO_CUT = window.USER_LOCAL_RHO_CUT !== undefined ? window.USER_LOCAL_RHO_CUT : 1e-6;
let P_directBuf = [], P_directScratchBuf = [];
let computeRhoOtherBG = [], jacobiDirectBG = [], copyPotherForLabelBG = [], initPdirectBG = [], relaxDirectBG = [];
let updateBG = [], evolveBoundaryBG = [], fixBoundaryUBG = [], jacobiFineBG = [];
let reduceEnergyBG = [], finalizeEnergyBG, accumNormsBG = [], decodeNormsBG, normalizeBG = [], extractBG = [];
let gpuInitAccumBG, gpuInitFinalBG;
let computeRhoBG = [], residualBG = [], prolongCorrectBG;
let restrictBG, coarseSmoothBG = [];
let computeRhoSelfBG = [], jacobiSelfBG = [], subtractPselfBG = [];
let sicResidualBG, sicRestrictBG, sicProlongBG;
// Nuclear dynamics GPU state
let forceSumsBuf, forceSumsReadBuf;
// USER_FORCE_VOLUME: use the volume-integral force instead of the point gradient. Default
// OFF so every existing page keeps its current behaviour until the change is measured.
const USE_VOLUME_FORCE = !!window.USER_FORCE_VOLUME;
let volForcePL; const volForceBG = [];
let gradPtotalPL, recomputeK_PL;
let gradPtotalBG = [], recomputeK_BG;
// LOBPCG state
// USER_LOBPCG / USER_CHEB: pick the inner solver AT CONSTRUCTION.  Both were previously
// hardcoded false and reachable only by the 'l' and 'c' keys, so no driver page could ask
// for them and every run in the collection used plain imaginary-time relaxation.  That is
// the expensive choice: dt = dv*h^2, so steps-to-converge goes as (L/h)^2 = n^2 while the
// work per step goes as n^3 -- O(n^5) overall, which is why halving the mesh costs 32x and
// why a 240^3 run does not finish.  Chebyshev damps the slow mode the relaxation is waiting
// on; LOBPCG replaces the relaxation with an eigensolve and has no n^2 factor at all.
// Defaults are unchanged -- unset, both are false and the behaviour is exactly as before --
// and they are set here rather than toggled mid-run because the mid-run keyboard toggle is
// what halted the loop when it was used for nuclear dynamics.
let useLOBPCG = !!(typeof window !== 'undefined' && window.USER_LOBPCG);  // toggle: false = imaginary time, true = LOBPCG
const LOBPCG_ITERS = 10;  // LOBPCG iterations per SCF step
let applyH_PL, lobpcgResidualPL, lobpcgInnerPL, lobpcgFinalizePL, lobpcgUpdatePL;
let applyH_BG_X, applyH_BG_W, applyH_BG_P;
let lobpcgResidualBG, lobpcgUpdateBG;
let lobpcgInnerBG = [], lobpcgFinalizeBG;
let HX_buf, W_lobpcg_buf, HW_buf, P_lobpcg_buf, HP_buf;
let lobpcgPartialsBuf, lobpcgSumsBuf, lobpcgSumsReadBuf;
let lambdaBuf, coeffBuf, lobpcgNumWGBuf;
// Chebyshev state
let useCheb = !!(typeof window !== 'undefined' && window.USER_CHEB) && !useLOBPCG;
let chebOmega = 1.0;  // Chebyshev ω recurrence state
let chebyshevStepPL, chebyshevStepBG = [];
let U_prev_buf, chebParamsBuf;

let cur = 0, gpuReady = false, computing = false, initProgress = 0, computePromise = null;
let tStep = 0, E = 0, lastMs = 0;
let E_T = 0, E_eK = 0, E_ee = 0, E_KK = 0, dipole_au = 0, dipole_D = 0, E_bind = 0;

// Isolated atom energies via 1D variational: U(r) = A·exp(-α·r), r > r_c
// Minimizes E(α) = T + V_eK = ½Zα² - Z·(Z/I₂)·I₁
function isolatedAtomEnergy(Zn, rc) {
  if (Zn <= 0) return 0;
  if (Zn === 1 && rc === 0) return -0.5;  // exact hydrogen
  let bestE = 0;
  const aMax = Zn * 4;
  for (let a = 0.1; a <= aMax; a += 0.005) {
    const c = 2 * a;
    const erc = Math.exp(-c * rc);
    // I₂ = 4π ∫(rc..∞) r² exp(-cr) dr
    const I2 = 4 * Math.PI * erc * (rc * rc / c + 2 * rc / (c * c) + 2 / (c * c * c));
    // I₁ = 4π ∫(rc..∞) r exp(-cr) dr  (for ∫U²/r dV)
    const I1 = 4 * Math.PI * erc * (rc / c + 1 / (c * c));
    if (I2 <= 0) continue;
    const T = 0.5 * Zn * a * a;
    const V = -Zn * (Zn / I2) * I1;
    const E = T + V;
    if (E < bestE) bestE = E;
  }
  return bestE;
}

// Precompute isolated atom energies for all unique (Z, r_c) pairs
const _atomRefE = {};
for (let n = 0; n < NELEC; n++) {
  if (_uz[n] <= 0) continue;
  const key = _uz[n] + '_' + r_cut[n].toFixed(3);
  if (!(key in _atomRefE)) {
    _atomRefE[key] = isolatedAtomEnergy(_uz[n], r_cut[n]);
  }
}
let E_atoms_sum = 0;
for (let n = 0; n < NELEC; n++) {
  if (_uz[n] <= 0) continue;
  const key = _uz[n] + '_' + r_cut[n].toFixed(3);
  E_atoms_sum += _atomRefE[key];
}
console.log("Isolated atom energies:", _atomRefE, "Sum:", E_atoms_sum.toFixed(6));
let gpuError = null;

// Single phase run
let phase = 0, phaseSteps = 0, frameCount = 0;
const TOTAL_STEPS = window.USER_STEPS || 20000;
let addNucRepulsion = window.NO_NUC_REPULSION ? false : true;
let vcycleEnabled = true;
let vcycleCount = 0;

const SLICE_SIZE = (3 * S * S + 2 * S) * 4;  // 3 image slices (density, Z, boundary) + K line + W line
const WG_UPDATE = Math.ceil(INTERIOR / 256);
const WG_REDUCE = Math.min(MAX_REDUCE_WG, Math.ceil(INTERIOR / REDUCE_WG));
const WG_NORM = Math.ceil(INTERIOR / 256);
const WG_EXTRACT = Math.ceil(S / 16);
const WG_COARSE = Math.ceil(INTERIOR_C / 256);
const SUMS_BYTES = NRED_E * 4;  // 24 bytes: T, V_eK, V_ee, dipX, dipY, dipZ

let sliceData = null;
let sliceK = N2;  // z-slice index for visualization (scrollable with arrow keys)

function fillParamsBuf(pb) {
  const pu = new Uint32Array(pb);
  const pf = new Float32Array(pb);
  pu[0] = NN; pu[1] = S; pu[2] = S2; pu[3] = S3;
  pu[4] = N2; pf[5] = boundarySpeed; pf[6] = curvReg; pf[7] = 2 * Math.PI;
  pf[8] = hGrid; pf[9] = h2v; pf[10] = 1 / hGrid; pf[11] = 1 / h2v;
  pf[12] = dtv; pf[13] = half_dv; pf[14] = h3v; pu[15] = sliceK;
  pf[16] = betaSurf;
  pf[18] = window.USER_BETA_CORE_ALL ? 3.0 : (window.USER_BETA_CORE ? 2.0 : (window.USER_BETA_INTER ? 1.0 : 0.0));   // 3 = core sphere + all pair walls (2026-12-03)   // 2 = core sphere only
  pf[19] = window.USER_BETA_WKB ? 2.0 : (window.USER_BETA_ISO ? 1.0 : 0.0);   // 2 = iso area + local WKB beta (2026-12-03)     // was _pad2: wall area from the local normal, not the face count   // was _pad1: beta only on walls between different atoms
  // External uniform E-field along +x: V_ext(x) = E*x, ported from mol_fast.js. Uses a
  // spare pad slot, so PARAM_BYTES stays at 80 -- resizing the params struct is what
  // shifted the ring energies at beta=0, and that is not worth repeating for a field.
  // NOTE: this enters the psi equation only. The reported energy does NOT include the
  // field term, so E is the zero-field energy of a field-driven configuration.
  pf[17] = (window.USER_FIELD_X !== undefined) ? window.USER_FIELD_X : 0.0;
}

// Recompute each split-water's sector frame from its current H positions, so the
// 3 O-sectors (2 bonds + 1 lone pair) rotate/translate with the molecule.
// USER_SPLIT_GROUPS = [{ o:[i0,i1,i2], h:[ih1,ih2] }, ...]. axis = molecular-plane
// normal; rot chosen so the two H's fall in sectors 0,1 and the lone pair in sector 2.
function updateSplitFrames() {
  const groups = window.USER_SPLIT_GROUPS;
  if (!groups) return;
  const P3 = Math.PI / 3;
  for (const g of groups) {
    const o = nucPos[g.o[0]], h1 = nucPos[g.h[0]], h2 = nucPos[g.h[1]];
    let u1x = h1[0]-o[0], u1y = h1[1]-o[1], u1z = h1[2]-o[2];
    let u2x = h2[0]-o[0], u2y = h2[1]-o[1], u2z = h2[2]-o[2];
    const n1 = Math.hypot(u1x,u1y,u1z) || 1, n2 = Math.hypot(u2x,u2y,u2z) || 1;
    u1x/=n1; u1y/=n1; u1z/=n1; u2x/=n2; u2y/=n2; u2z/=n2;
    let ax = u1y*u2z - u1z*u2y, ay = u1z*u2x - u1x*u2z, az = u1x*u2y - u1y*u2x;
    let na = Math.hypot(ax,ay,az);
    if (na < 1e-4) { ax=0; ay=0; az=1; na=1; }   // collinear fallback
    ax/=na; ay/=na; az/=na;
    let bx = u1x+u2x, by = u1y+u2y, bz = u1z+u2z;
    const nb = Math.hypot(bx,by,bz) || 1; bx/=nb; by/=nb; bz/=nb;
    // hemi split: axis = H-bisector (splits bond-side from acceptor-side hemisphere)
    if (g.type === 'hemi') {
      const axis = [bx, by, bz];
      for (const idx of g.o) { SPLIT_AXIS[idx] = axis; SPLIT_ROT[idx] = 0; }
      continue;
    }
    let e1x, e1y, e1z;
    if (Math.abs(az) < 0.9) { e1x=ay; e1y=-ax; e1z=0; } else { e1x=0; e1y=az; e1z=-ay; }
    const ne1 = Math.hypot(e1x,e1y,e1z) || 1; e1x/=ne1; e1y/=ne1; e1z/=ne1;
    const e2x = ay*e1z - az*e1y, e2y = az*e1x - ax*e1z, e2z = ax*e1y - ay*e1x;
    const be1 = bx*e1x + by*e1y + bz*e1z, be2 = bx*e2x + by*e2y + bz*e2z;
    const rot = Math.atan2(be2, be1) + P3;
    const axis = [ax, ay, az];
    for (const idx of g.o) { SPLIT_AXIS[idx] = axis; SPLIT_ROT[idx] = rot; }
  }
}

function updateCoreMask() {   // 2026-12-15: recompute the core mask from the current atoms buffer (queue-ordered after it)
  if (!CORE_MASK || !coreMaskPL || !coreMaskBG) return;
  const e = device.createCommandEncoder(); const cp = e.beginComputePass(); cp.setPipeline(coreMaskPL); cp.setBindGroup(0, coreMaskBG);
  dispatchLinear(cp, S3); cp.end(); device.queue.submit([e.finish()]);
}
function fillAtomBuf() {
  updateSplitFrames();
  const ab = new ArrayBuffer(ATOM_BUF_BYTES);
  const au = new Uint32Array(ab);
  const af = new Float32Array(ab);
  for (let n = 0; n < MAX_ATOMS; n++) {
    const off = n * ATOM_STRIDE;
    // Positions are f32 in the Atom struct: nuclei may sit between cells. They were
    // written through a Uint32Array here, which truncated every coordinate to a whole
    // cell -- so a displacement below one cell did not exist, and the nuclear dynamics
    // moved atoms in integer jumps. That single truncation blocked the Frenkel-Kontorova
    // coupling, the kink barrier, the released polarisability, the depinning threshold,
    // the attempt frequency read from a trajectory, and the Peierls bond alternation of a
    // conjugated chain, all of which are sub-cell displacements.
    af[off] = nucPos[n][0];
    af[off + 1] = nucPos[n][1];
    af[off + 2] = nucPos[n][2];
    af[off + 3] = Z[n];
    af[off + 4] = r_cut[n];
    af[off + 5] = Z_nuc[n]; // nuclear charge (may differ from Z for bare protons)
    // Per-atom init: initZeff controls exp(-Zeff*r), initRcut limits domain radius
    const perZeff = window.USER_INIT_ZEFF;
    const perRcut = window.USER_INIT_RCUT;
    af[off + 6] = perZeff ? perZeff[n] || Z[n] : (window.INIT_ZEFF || Z[n]);
    af[off + 7] = perRcut ? perRcut[n] || 1e6 : (window.INIT_RCUT || 1e6);
    // Shell split (optional): splitType 0/1=sphere, 2=hemi, 3=third; sector idx; axis; rot
    const stCode = { sphere: 0, hemi: 2, third: 3, tetra: 4, cube: 7, antiprism: 8, bond2back: 9, cone: 11, quad: 12, c2v: 13, cells: 14 };
    const stv = SPLIT_TYPE[n];
    au[off + 8] = (typeof stv === 'string') ? (stCode[stv] || 0) : (stv || 0);
    au[off + 9] = SPLIT_IDX[n] || 0;
    const ax = SPLIT_AXIS[n] || [0, 0, 1];
    af[off + 10] = ax[0]; af[off + 11] = ax[1]; af[off + 12] = ax[2];
    af[off + 13] = SPLIT_ROT[n] || 0;
    // Cylinder-axis origin in cells; box centre unless the driver names one per domain.
    const org = SPLIT_CYL_ORG[n];
    af[off + 14] = org ? org[0] : NN * 0.5;
    af[off + 15] = org ? org[1] : NN * 0.5;
    af[off + 16] = org ? org[2] : NN * 0.5;
    // Homogenised shell: charge USER_SHELL_Q[n] smeared over radius USER_SHELL_R[n]. Absent => 0.
    af[off + 17] = (window.USER_SHELL_Q && window.USER_SHELL_Q[n]) || 0;
    af[off + 18] = (window.USER_SHELL_R && window.USER_SHELL_R[n]) || 0;
    // USER_HOMOG[n]: this domain's density is uniform inside its own FREE boundary. Unlike the
    // shell POTENTIAL (shellQ/shellR), which is an external field with no boundary at all and
    // which hydrogen electrons pass straight through, a homogenised DOMAIN tiles against its
    // neighbours -- so the hydrogens meet it and non-overlap excludes them, which is the whole
    // point. Pair it with USER_MULTI_OCC: a uniform domain of charge Z has Z(Z-1)/2 real pairs,
    // not Z^2/2, and the i!=j rule throws away all of it.
    af[off + 19] = (window.USER_HOMOG && window.USER_HOMOG[n]) ? 1 : 0;
    // Per-domain Robin beta (2026-11-25): USER_BETA_D[n] = sqrt(-2 eps_n) from the domain's own eigenvalue; entries
    // left undefined take the global ?beta. The global p.beta still switches the surface terms on (must be != 0).
    const bD = window.USER_BETA_D;
    af[off + 20] = (bD && bD[n] !== undefined && bD[n] !== null) ? bD[n] : betaSurf;
    // USER_BETA_PAIRFAC (2026-12-04, ?betahalf=1 -> 0.5): scale the Pauli beta of every 2hom PAIR domain (Z = 2). A wall between
    // two pairs then costs f*sqrt(-2 eps): spin counting, each electron meets ONE same-spin electron of the other pair.
    if (window.USER_BETA_PAIRFAC !== undefined && Z[n] > 1.5 && Z[n] < 2.5) af[off + 20] *= window.USER_BETA_PAIRFAC;
    // USER_BETA_PF_BOND (2026-12-04, ?betabond=1): the factor only on BOND pairs (USER_BETA_BONDPAIR[n], set by the builder)
    if (window.USER_BETA_PF_BOND !== undefined && window.USER_BETA_BONDPAIR && window.USER_BETA_BONDPAIR[n]) { af[off + 20] *= window.USER_BETA_PF_BOND; if (!window._bpLogged) { window._bpLogged = 1; console.log('BETABOND bond pairs ' + window.USER_BETA_BONDPAIR.map((b, k) => b ? k : -1).filter(k => k >= 0).join(',') + ' factor ' + window.USER_BETA_PF_BOND); } }
    af[off + 21] = window.USER_BETA_NOWALL ? 1 : 0;
    // Pair id (2026-11-25): a 2split singlet pair across two domains (e.g. an X-X bond, one electron on each atom) keeps a
    // FREE wall between its halves while ?betainter puts the Pauli wall on every other wall between the atoms.
    af[off + 22] = (window.USER_PAIR_ID && window.USER_PAIR_ID[n]) ? window.USER_PAIR_ID[n] : 0;
    af[off + 23] = (window.USER_WALL_CLS && window.USER_WALL_CLS[n]) || 0;   // 2026-12-04 C|X wall class
    af[off + 24] = (window.USER_BETA_CX !== undefined) ? window.USER_BETA_CX : 1.0;
  }
  device.queue.writeBuffer(atomBuf, 0, ab);
  updateCoreMask();   // 2026-12-15: core mask follows the atoms (queue-ordered after the write)
}

async function uploadInitialData() {
  console.log("GPU Init: " + NELEC + " atoms, NN=" + NN + " S3=" + S3);

  // If USER_INIT_POS is set, temporarily move atoms to electron positions for wavefunction init
  const initPos = window.USER_INIT_POS;
  const savedPos = [];
  if (initPos) {
    for (let n = 0; n < NELEC; n++) {
      savedPos.push([nucPos[n][0], nucPos[n][1], nucPos[n][2]]);
      if (initPos[n]) {
        nucPos[n][0] = initPos[n][0];
        nucPos[n][1] = initPos[n][1];
        // keep k (z) the same
        console.log("Atom " + n + ": init wavefunction at (" + initPos[n][0] + "," + initPos[n][1] + ") nucleus at (" + savedPos[n][0] + "," + savedPos[n][1] + ")");
      }
    }
  }

  fillAtomBuf(); // upload with electron positions for U init

  const t0 = performance.now();
  const WG_INIT = Math.ceil(S3 / 256);

  // Clear K, labels, and fill bestR2 with large values
  const clrEnc = device.createCommandEncoder();
  clrEnc.clearBuffer(K_buf);
  clrEnc.clearBuffer(labelBuf);
  clrEnc.clearBuffer(U_buf[0]);
  clrEnc.clearBuffer(P_buf[0]);
  device.queue.submit([clrEnc.finish()]);

  // Fill bestU with 0 from CPU (no density initially)
  const bU = new Float32Array(S3);
  bU.fill(0.0);
  device.queue.writeBuffer(bestR2Buf, 0, bU);

  // Batched init: process INIT_BATCH atoms per dispatch
  const nBatches = Math.ceil(NELEC / INIT_BATCH);
  console.log("GPU init: " + nBatches + " batches of " + INIT_BATCH + " atoms, " + WG_INIT + " workgroups");

  for (let b = 0; b < nBatches; b++) {
    const start = b * INIT_BATCH;
    const count = Math.min(INIT_BATCH, NELEC - start);
    device.queue.writeBuffer(initRangeBuf, 0, new Uint32Array([start, count, 0, 0]));
    const enc = device.createCommandEncoder();
    const ip = enc.beginComputePass();
    ip.setPipeline(gpuInitAccumPL);
    ip.setBindGroup(0, gpuInitAccumBG);
    dispatchLinear(ip, S3);
    ip.end();
    device.queue.submit([enc.finish()]);
  }

  // Restore nucleus positions and recompute K potential
  if (initPos && savedPos.length > 0) {
    for (let n = 0; n < NELEC; n++) {
      nucPos[n][0] = savedPos[n][0];
      nucPos[n][1] = savedPos[n][1];
      nucPos[n][2] = savedPos[n][2];
    }
    fillAtomBuf(); // re-upload with true nucleus positions
    // Recompute K with correct nucleus positions
    {
      const kEnc = device.createCommandEncoder();
      kEnc.clearBuffer(K_buf);
      device.queue.submit([kEnc.finish()]);
      const kEnc2 = device.createCommandEncoder();
      const kp = kEnc2.beginComputePass();
      kp.setPipeline(recomputeK_PL);
      kp.setBindGroup(0, recomputeK_BG);
      dispatchLinear(kp, S3);
      kp.end();
      device.queue.submit([kEnc2.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    await addExtK();
    console.log("Restored nucleus positions — K recomputed at proton locations");
  }

  if (!(initPos && savedPos.length > 0)) await addExtK();   // external charges (restore block adds them itself)
  // Final pass: set U and P from bestR2 (labels already set by accum)
  {
    device.pushErrorScope('validation');
    const enc = device.createCommandEncoder();
    const ip = enc.beginComputePass();
    ip.setPipeline(gpuInitFinalPL);
    ip.setBindGroup(0, gpuInitFinalBG);
    dispatchLinear(ip, S3);
    ip.end();
    device.queue.submit([enc.finish()]);
    const initErr = await device.popErrorScope();
    if (initErr) console.error("GPU init error:", initErr.message);
  }

  await device.queue.onSubmittedWorkDone();
  console.log("GPU init dispatched in " + ((performance.now() - t0)).toFixed(0) + "ms");

  // Debug: read back a few U values to verify init worked
  {
    const dbgBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const dbgEnc = device.createCommandEncoder();
    dbgEnc.copyBufferToBuffer(U_buf[0], N2 * S2 * 4, dbgBuf, 0, 256);
    device.queue.submit([dbgEnc.finish()]);
    await dbgBuf.mapAsync(GPUMapMode.READ);
    const dbgData = new Float32Array(dbgBuf.getMappedRange().slice(0));
    dbgBuf.unmap(); dbgBuf.destroy();
    let dbgMax = 0, dbgNonZero = 0;
    for (let i = 0; i < dbgData.length; i++) {
      if (dbgData[i] !== 0) dbgNonZero++;
      if (Math.abs(dbgData[i]) > dbgMax) dbgMax = Math.abs(dbgData[i]);
    }
    console.log("Init U debug: max=" + dbgMax.toExponential(3) + " nonZero=" + dbgNonZero + "/64 sample: " +
      dbgData[0].toExponential(3) + " " + dbgData[32].toExponential(3));
    window._initDebug = "initU: max=" + dbgMax.toExponential(2) + " nz=" + dbgNonZero;
  }

  // Shell-based initialization: override Voronoi with radial shells
  // SHELL_INIT = [ { domains: [0,1], rmax: R, zeff: Z }, { domains: [2], rmin: R, zeff: Z }, ... ]
  if (window.SHELL_INIT) {
    console.log("Shell init: overriding Voronoi with radial shells");
    const uData = new Float32Array(S3);
    const lData = new Uint32Array(S3);
    // Center = average of all atom positions
    let cx = 0, cy = 0, cz = 0;
    for (let a = 0; a < NELEC; a++) {
      cx += nucPos[a][0]; cy += nucPos[a][1]; cz += nucPos[a][2];
    }
    cx /= NELEC; cy /= NELEC; cz /= NELEC;

    for (let i = 0; i < S; i++) {
      for (let j = 0; j < S; j++) {
        for (let k = 0; k < S; k++) {
          const id = i * S2 + j * S + k;
          const r = Math.sqrt(((i - cx) * hGrid) ** 2 + ((j - cy) * hGrid) ** 2 + ((k - cz) * hGrid) ** 2);

          // Find which shell this point belongs to
          let assigned = false;
          for (const shell of window.SHELL_INIT) {
            const rmin = shell.rmin || 0;
            const rmax = shell.rmax || Infinity;
            if (r >= rmin && r < rmax) {
              // Assign to one of the shell's domains based on angular partition
              const doms = shell.domains;
              let domIdx;
              if (doms.length === 1) {
                domIdx = doms[0];
              } else {
                // Split hemisphere: use angle from x-axis for 2, thirds for 3, etc.
                const angle = Math.atan2((j - cy), (i - cx));
                const sector = Math.floor((angle + Math.PI) / (2 * Math.PI) * doms.length);
                domIdx = doms[Math.min(sector, doms.length - 1)];
              }
              lData[id] = domIdx;
              const zeff = shell.zeff || 1;
              uData[id] = zeff * zeff / Math.sqrt(Math.PI) * Math.exp(-zeff * r);
              assigned = true;
              break;
            }
          }
          if (!assigned) {
            lData[id] = 0;
            uData[id] = 0;
          }
        }
      }
    }
    // Apply custom psi modification if provided
    if (window.CUSTOM_PSI_INIT) {
      window.CUSTOM_PSI_INIT(S, hGrid, uData, lData);
    }
    device.queue.writeBuffer(U_buf[0], 0, uData);
    device.queue.writeBuffer(labelBuf, 0, lData);
    console.log("Shell init complete");
  }

  // Custom label initialization: override Voronoi domain assignment
  if (window.CUSTOM_LABEL_INIT) {
    console.log("Custom label init: overriding Voronoi domains");
    const lData = window.CUSTOM_LABEL_INIT(S, hGrid, nucPos, NELEC);
    device.queue.writeBuffer(labelBuf, 0, lData);
    console.log("Custom label init complete");
  }

  // Density-only seed (2026-12-06, h2_beta ?seed=NAME&seedmode=psi): keep the DEFAULT labels just computed on the GPU
  // (the walls start where an unseeded run starts them) and take only psi from the driver, which fills it per default
  // label, e.g. interpolated from a coarse-grid run. Returns Float32Array(S3).
  if (window.CUSTOM_PSI_SEED) {
    const rbL = device.createBuffer({ size: S3 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const eL = device.createCommandEncoder(); eL.copyBufferToBuffer(labelBuf, 0, rbL, 0, S3 * 4); device.queue.submit([eL.finish()]);
    await rbL.mapAsync(GPUMapMode.READ); const labD = new Uint32Array(rbL.getMappedRange().slice(0)); rbL.unmap(); rbL.destroy();
    device.queue.writeBuffer(U_buf[0], 0, window.CUSTOM_PSI_SEED(S, hGrid, labD, NELEC));
    console.log("Density-only seed applied on the default labels");
  }

  // Full custom initialisation: labels AND psi from the driver, e.g. a core domain seeded with a tabulated 1D
  // radial density inside a fixed sphere (h2_beta.html ?core2hom=). Returns { u: Float32Array(S3), l: Uint32Array(S3) }.
  if (window.CUSTOM_INIT_FULL) {
    const ini = window.CUSTOM_INIT_FULL(S, hGrid, nucPos, NELEC);
    device.queue.writeBuffer(U_buf[0], 0, ini.u);
    device.queue.writeBuffer(labelBuf, 0, ini.l);
    console.log("Custom full init (labels + psi) complete");
  }

  // Copy to double-buffered slots
  const cpEnc = device.createCommandEncoder();
  cpEnc.copyBufferToBuffer(U_buf[0], 0, U_buf[1], 0, S3 * 4);
  cpEnc.copyBufferToBuffer(P_buf[0], 0, P_buf[1], 0, S3 * 4);
  cpEnc.copyBufferToBuffer(labelBuf, 0, label2Buf, 0, S3 * 4);
  cpEnc.copyBufferToBuffer(labelBuf, 0, labelInitBuf, 0, S3 * 4);   // buffer-domain reference
  cpEnc.copyBufferToBuffer(P_buf[0], 0, PotherBuf, 0, S3 * 4);
  device.queue.submit([cpEnc.finish()]);
  if (localSeedP) localSeedP();   // LOCAL path: far-field walls back after the clear

  // Fill W with 1.0
  const Wd = new Float32Array(S3); Wd.fill(1.0);
  device.queue.writeBuffer(W_buf, 0, Wd);

  await device.queue.onSubmittedWorkDone();
  console.log("GPU init complete in " + ((performance.now() - t0)).toFixed(0) + "ms");
  cur = 0;
}

function updateParamsBuf() {
  const pb = new ArrayBuffer(PARAM_BYTES);
  fillParamsBuf(pb);
  device.queue.writeBuffer(paramsBuf, 0, pb);
  fillAtomBuf();
}

async function startMolPhase() {
  nucPos = molNucPos.map(p => [...p]);
  Z = [...Z_orig]; Ne = [...Ne_orig];
  R_out = 1.0;
  addNucRepulsion = !window.NO_NUC_REPULSION;
  updateParamsBuf();
  await uploadInitialData();
  tStep = 0;
  phaseSteps = 0;
  frameCount = 0;
  E_min = Infinity;
  cur = 0;
  phase = 0;
  console.log("=== Molecule: " + atomLabels.join("-") + " ===");
}

// External API: update atom positions and restart
window.restartWithPositions = async function(newPositions) {
  // newPositions: array of [i, j, k] per atom
  for (let n = 0; n < newPositions.length && n < NELEC; n++) {
    nucPos[n] = [...newPositions[n]];
    molNucPos[n] = [...newPositions[n]];
  }
  R_out = 1.0;
  addNucRepulsion = !window.NO_NUC_REPULSION;
  updateParamsBuf();
  await uploadInitialData();
  tStep = 0;
  phaseSteps = 0;
  frameCount = 0;
  E_min = Infinity;
  cur = 0;
  phase = 0;
  computing = false;
  gpuError = null;
  window._prevE = undefined;
  window._convCount = 0;
};

// External API: activate first `count` atoms, reinitialize simulation
let _activating = false, _pendingCount = null;
window.activateAtoms = async function(count) {
  if (!gpuReady) { console.warn("activateAtoms: GPU not ready"); return; }
  count = Math.max(1, Math.min(count, NELEC));
  if (_activating) { _pendingCount = count; return; }  // queue latest request
  _activating = true;
  // Wait for any in-flight compute to fully complete (including mapAsync)
  phase = 1;  // prevent new doSteps from starting
  if (computePromise) { await computePromise; }
  computing = false;
  await device.queue.onSubmittedWorkDone();
  for (let n = 0; n < MAX_ATOMS; n++) {
    Z[n] = (n < count) ? Z_orig[n] : 0;
    Ne[n] = (n < count) ? Ne_orig[n] : 0;
  }
  nucVel = Array.from({length: MAX_ATOMS}, () => [0, 0, 0]);
  nucForce = Array.from({length: MAX_ATOMS}, () => [0, 0, 0]);
  nucPos = molNucPos.map(p => [...p]);
  updateParamsBuf();
  await uploadInitialData();
  tStep = 0;
  phaseSteps = 0;
  frameCount = 0;
  E_min = Infinity;
  cur = 0;
  phase = 0;
  computing = false;
  gpuError = null;
  nucStepCount = 0;
  // Preserve dynamicsEnabled — don't reset it so user's D-key toggle persists
  // Recalculate isolated atom energy sum for active atoms
  E_atoms_sum = 0;
  for (let n = 0; n < count; n++) {
    if (Z_orig[n] <= 0) continue;
    const key = Z_orig[n] + '_' + r_cut[n].toFixed(3);
    E_atoms_sum += _atomRefE[key];
  }
  window._activeCount = count;
  _activating = false;
  // If another request came in while we were busy, process it
  if (_pendingCount !== null) {
    const next = _pendingCount;
    _pendingCount = null;
    window.activateAtoms(next);
  }
};
window.isGpuReady = function() { return gpuReady; };

function setup() {
  console.log("setup: NELEC=" + NELEC + " NRED_E=" + NRED_E + " REDUCE_WG=" + REDUCE_WG);
  createCanvas(CANVAS_SIZE, CANVAS_SIZE);
  textSize(9);

  // Control sliders (top-right)
  var ctrl = document.createElement('div');
  ctrl.style.cssText = 'position:fixed;top:10px;right:10px;z-index:100;background:rgba(0,0,0,0.7);padding:6px 10px;border-radius:6px;color:#fff;font:11px monospace';
  ctrl.innerHTML =
    'Force: <input id="forceSlider" type="range" min="0" max="500" value="100" style="width:120px;vertical-align:middle"><span id="forceScaleVal"> 1.0x</span><br>' +
    'Boundary: <input id="bndSlider" type="range" min="0" max="200" value="50" style="width:120px;vertical-align:middle"><span id="bndVal"> 0.50</span><br>' +
    'Curvature: <input id="curvSlider" type="range" min="0" max="100" value="15" style="width:120px;vertical-align:middle"><span id="curvVal"> 0.15</span>';
  document.body.appendChild(ctrl);
  document.getElementById('forceSlider').oninput = function() {
    forceScale = this.value / 100;
    document.getElementById('forceScaleVal').textContent = ' ' + forceScale.toFixed(1) + 'x';
  };
  document.getElementById('bndSlider').oninput = function() {
    boundarySpeed = this.value / 100;
    document.getElementById('bndVal').textContent = ' ' + boundarySpeed.toFixed(2);
    updateParamsBuf();
  };
  document.getElementById('curvSlider').oninput = function() {
    curvReg = this.value / 100;
    document.getElementById('curvVal').textContent = ' ' + curvReg.toFixed(2);
    updateParamsBuf();
  };

  initGPU();
}

async function initGPU() {
  try {
    if (!navigator.gpu) {
      gpuError = "WebGPU not supported. Use Chrome 113+ or Safari 17+.";
      return;
    }

    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      gpuError = "No WebGPU adapter found. Check GPU drivers or try Chrome 113+.";
      return;
    }

    try {
      const info = await adapter.requestAdapterInfo();
    } catch (e) {}

    const maxBuf = S3 * 4;
    if (maxBuf > adapter.limits.maxStorageBufferBindingSize || maxBuf > adapter.limits.maxBufferSize) {
      gpuError = "Grid " + NN + "^3 too large for GPU (" + (maxBuf/1e6).toFixed(0) + "MB needed). Use a smaller grid.";
      return;
    }
    device = await adapter.requestDevice({
      requiredLimits: Object.assign((USE_LOCAL_POT && LOCAL_COMPACT) ? {   // packed self-box buffers can exceed one grid
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize
      } : {
        maxStorageBufferBindingSize: maxBuf,
        maxBufferSize: maxBuf
      }
    , { maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage })   // 2026-12-15: the core mask is a 9th buffer in the PC init kernel
    });
    console.log('storage buffers per stage: ' + device.limits.maxStorageBuffersPerShaderStage);

    device.lost.then((info) => {
      gpuError = "GPU device lost: " + info.message;
      gpuReady = false;
    });

    const bs = S3 * 4;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

    K_buf = device.createBuffer({ size: bs, usage: usage | GPUBufferUsage.COPY_SRC });
    atomBuf = device.createBuffer({ size: ATOM_BUF_BYTES, usage });
    if (CORE_MASK) coreMaskBuf = device.createBuffer({ size: bs, usage: usage | GPUBufferUsage.COPY_SRC });
    for (let i = 0; i < 2; i++) {
      U_buf[i] = device.createBuffer({ size: bs, usage: usage | GPUBufferUsage.COPY_SRC });
      P_buf[i] = device.createBuffer({ size: bs, usage: usage | GPUBufferUsage.COPY_SRC });
    }
    labelBuf = device.createBuffer({ size: bs, usage: usage | GPUBufferUsage.COPY_SRC });
    label2Buf = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    labelInitBuf = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    winBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    // Where each domain actually sits, read back from the partition itself.
    //
    // A barrier obtained by differencing two total energies is hopeless here: the totals carry
    // a discretisation error some twenty-five times the barrier and the errors do not cancel.
    // The way round it is to stop measuring energies and measure a POSITION -- ramp an external
    // field and find where the carrier lets go. That threshold is a geometric event, immune to
    // an error in the absolute energy, and this is the readout it needs.
    //
    // Returns one entry per domain: the centroid of the cells carrying its label, in au relative
    // to the box centre. Unweighted by density on purpose -- what translates in this framework is
    // the partition, so the partition is what is measured.
    // The CHARGE centroid, which is what a polarisability needs. readDomainCentroids returns
    // the partition's geometry; with a frozen boundary that cannot move at all under a field,
    // so it would report zero response. What shifts is the density INSIDE each domain, and
    // rhoTotal holds it.
    //
    //   p = sum_a Z_a x_a  -  integral rho x dV        (nuclei minus electrons, in au)
    //
    // Under a small field, alpha = p / F, and for an atom that is a measured quantity: helium
    // 1.383 a0^3, neon 2.669, argon 11.08. It is the one number in this whole programme with an
    // experimental value waiting on the other side of it.
    window.readChargeDipole = async function () {
      // Read the WAVEFUNCTION, not rhoTotal. rhoTotal is filled by computeRho, which sits in
      // the else branch of the direct-Poisson switch -- so on the verified USER_DIRECT_POTHER
      // path it is never written and integrates to zero. U_buf[cur] holds psi on every path,
      // and rho = psi^2. The returned `charge` is the check: it must come out at NELEC.
      const rb = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(U_buf[cur], 0, rb, 0, bs);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const psi = new Float32Array(rb.getMappedRange().slice(0));
      rb.unmap(); rb.destroy();
      const S2 = S * S, c = (S - 1) / 2, dV = hGrid * hGrid * hGrid;
      let q = 0, px = 0, py = 0, pz = 0, pxx = 0;
      for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) {
        const base = i * S2 + j * S;
        for (let k = 0; k < S; k++) {
          const w = psi[base + k];
          const r = w * w;
          if (!(r > 0)) continue;
          q  += r;
          px += r * (i - c); py += r * (j - c); pz += r * (k - c);
          pxx += r * (i - c) * (i - c);          // second moment along the chain axis
        }
      }
      // electronic contribution, in au; nuclei added by the caller from their known positions
      // rms spread along x: the discriminator between a delocalised density and a
      // self-trapped one. A cloud spread over a chain of length L has rms ~ L/sqrt(12);
      // one bound to a single kernel has rms of order the orbital size.
      const mx = px / (q || 1), mxx = pxx / (q || 1);
      const rmsx = Math.sqrt(Math.max(mxx - mx * mx, 0)) * hGrid;
      return { charge: q * dV, rmsx: rmsx,
               ex: px * dV * hGrid, ey: py * dV * hGrid, ez: pz * dV * hGrid };
    };

    // The Euler-Lagrange residual: whether the equations were actually solved, and to what.
    //
    // Every run in this project has been declared converged on the criterion that the ENERGY
    // stopped changing. That is weak: a stalled iteration and a converged one look identical by
    // it, and it says nothing about how well the stationarity conditions
    //
    //     -1/2 lap psi_i + ( -K + 2 Pother + V_ext ) psi_i = eps_i psi_i     on Omega_i
    //
    // are satisfied. This returns the thing that does say it -- the norm of the defect, per
    // domain, relative to the norm of psi, so it is dimensionless and comparable across runs:
    //
    //     eps_i = <psi_i, H psi_i> / <psi_i, psi_i>,     r_i = ||H psi_i - eps_i psi_i|| / ||psi_i||
    //
    // Computed on the CPU from a readback rather than in a new shader, deliberately: it runs
    // once at convergence, not every step, and a diagnostic that is itself hard to verify is
    // worth nothing.
    //
    // INTERIOR ONLY. Cells whose six neighbours do not all carry the same label are skipped.
    // The equation above holds in the interior of a domain; on the boundary it is the free
    // boundary condition that applies instead, which is a separate check and needs the wall
    // normal. Replicating the shader's exclusion and neighbour logic here would risk reporting
    // a large residual that is an artefact of getting that logic subtly wrong -- the interior
    // is the part where the answer is unambiguous, and it is where a stalled iteration shows.
    // window.dumpState(url): POST the converged psi (one array, every cell), the domain label per cell and the
    // kernel K to `url`, for an energy recomputation independent of this solver (2026-11-14: the total-Poisson
    // + SIC path was found to under-count V_ee by 3 Ha in CH4). Three POSTs: ?part=psi|lab|K, raw little-endian.
    window.dumpState = async function (url) {
      const readB = async function (src) {
        const rb = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(src, 0, rb, 0, bs);
        device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const a = rb.getMappedRange().slice(0); rb.unmap(); rb.destroy(); return a;
      };
      const parts = [['psi', U_buf[cur]], ['lab', labelBuf], ['K', K_buf]];
      for (const [nm, b] of parts) {
        const ab = await readB(b);
        await fetch(url + (url.indexOf('?') >= 0 ? '&' : '?') + 'part=' + nm, { method: 'POST', body: ab });
      }
      // window.DUMP_TAG (2026-12-02): a dump taken BEFORE further work (shift sequence) must not print 'DUMPED' (run.sh stops on it)
      console.log((window.DUMP_TAG || 'DUMPED') + ' ' + parts.map(p => p[0]).join(',') + ' S=' + S + ' to ' + url);
    };
    window.readELResidual = async function () {
      const readBuf = async function (src, asU32) {
        const rb = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(src, 0, rb, 0, bs);
        device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const a = asU32 ? new Uint32Array(rb.getMappedRange().slice(0))
                        : new Float32Array(rb.getMappedRange().slice(0));
        rb.unmap(); rb.destroy();
        return a;
      };
      const psi = await readBuf(U_buf[cur], false);
      const K   = await readBuf(K_buf, false);
      const lab = await readBuf(labelBuf, true);

      // The inter-domain potential must be gathered from the PER-DOMAIN buffers, not from
      // PotherBuf.
      //
      // PotherBuf is scratch: it is rewritten for one domain at a time inside the update loop and
      // holds nothing meaningful once the loop has finished. Reading it here returned exactly zero,
      // which made a two-atom test look as though the solver had run with no electron-electron
      // repulsion at all -- eps came out short by precisely 1/R at R = 8, 12 and 16. It had not:
      // the solver's own total energy was R-independent to 3 mHa across that range, which is what
      // two neutral atoms must give and is impossible without V_ee. The fault was in this readback.
      //
      // P_directBuf[m] is persistent and holds the potential from every electron except m, over the
      // whole grid, so the correct Pother at a cell is P_directBuf[label(cell)] evaluated there.
      // Gathered one domain at a time to avoid holding NELEC full grids at once.
      const Pot = new Float32Array(psi.length);
      if (typeof P_directBuf !== 'undefined' && P_directBuf.length) {
        for (let m = 0; m < NELEC; m++) {
          if (!P_directBuf[m]) continue;
          const Pm = await readBuf(P_directBuf[m], false);
          for (let id = 0; id < Pot.length; id++) if (lab[id] === m) Pot[id] = Pm[id];
        }
      } else {
        const Pf = await readBuf(PotherBuf, false);
        Pot.set(Pf);
      }
      const S2 = S * S, inv_h2 = 1 / (hGrid * hGrid);
      const F = window.USER_FIELD_X || 0;
      const num = {}, den = {}, eps = {}, cnt = {};
      // two passes: eps_i needs <psi,Hpsi> before the defect can be formed
      const Hpsi = new Float32Array(psi.length);
      const interior = new Uint8Array(psi.length);
      // Cells inside a pseudocore are excluded from the domain by the solver, so the stationarity
      // condition does not hold there and neither do the energy integrals. Testing labels alone is
      // not enough: on lithium (r_c = 1.93) that omission put the sums over the core spheres and
      // returned rMax = 2-3 against 0.001-0.02 on every case with r_c = 0, together with
      // corrugations of 10-16 eV. The diagnostic flagged its own invalidity rather than returning
      // plausible numbers, which is the one thing it must do; this makes it correct instead.
      //
      // A cell is interior only if it AND all six neighbours share a label and lie outside the
      // excluded region.
      //
      // Which region that is depends on the exclusion rule, and the diagnostic must use the SAME
      // rule as the solver or it grades cells the solver never solved. Under USER_FULL_RC the
      // shader (see rcAllLoopWGSL) removes a cell lying inside ANY core, not merely its own label's;
      // testing only core L then admitted cells sitting inside a NEIGHBOUR's core, where psi is
      // whatever the exclusion left and the stationarity condition does not hold. That inflated the
      // residual by three orders -- rMax 0.16-1.63 on the r_c = 1.0 chain against 3-9e-4 with
      // own-core exclusion -- and inflated it most at small spacing, falling monotonically with a
      // because that is how the foreign-core overlap falls. The corrugation itself was never in
      // doubt; the grader was.
      const inCoreN = function (ci, cj, ck, n) {
        const rc = r_cut[n] || 0;
        if (rc <= 0) return false;
        const a = _atoms[n];
        if (!a) return false;
        const dx = (ci - a.i) * hGrid, dy = (cj - (a.j !== undefined ? a.j : N2)) * hGrid,
              dz = (ck - (a.k !== undefined ? a.k : N2)) * hGrid;
        return dx * dx + dy * dy + dz * dz < rc * rc;
      };
      const FULL_RC_DIAG = !!window.USER_FULL_RC;
      // Label-independent under full exclusion, so it is built once as a bitmap rather than
      // recomputed per cell per neighbour.
      let exclAny = null;
      if (FULL_RC_DIAG) {
        exclAny = new Uint8Array(psi.length);
        for (let n = 0; n < NELEC; n++) {
          const rc = r_cut[n] || 0;
          if (!(rc > 0 && (Z_nuc[n] || 0) > 0)) continue;
          const a = _atoms[n];
          if (!a) continue;
          const ai = a.i, aj = (a.j !== undefined ? a.j : N2), ak = (a.k !== undefined ? a.k : N2);
          const w = Math.ceil(rc / hGrid) + 1;
          const i0 = Math.max(0, ai - w), i1 = Math.min(S - 1, ai + w);
          const j0 = Math.max(0, aj - w), j1 = Math.min(S - 1, aj + w);
          const k0 = Math.max(0, ak - w), k1 = Math.min(S - 1, ak + w);
          for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) for (let k = k0; k <= k1; k++) {
            const dx = (i - ai) * hGrid, dy = (j - aj) * hGrid, dz = (k - ak) * hGrid;
            if (dx * dx + dy * dy + dz * dz < rc * rc) exclAny[i * S2 + j * S + k] = 1;
          }
        }
      }
      const inCore = function (ci, cj, ck, L) {
        if (FULL_RC_DIAG) return exclAny[ci * S2 + cj * S + ck] === 1;
        return inCoreN(ci, cj, ck, L);
      };
      for (let i = 1; i < S - 1; i++) for (let j = 1; j < S - 1; j++) {
        const base = i * S2 + j * S;
        for (let k = 1; k < S - 1; k++) {
          const id = base + k, L = lab[id];
          if (lab[id + S2] !== L || lab[id - S2] !== L || lab[id + S] !== L ||
              lab[id - S] !== L || lab[id + 1] !== L || lab[id - 1] !== L) continue;
          // 2026-11-25: cells the solver excludes hold psi exactly 0 even where this core test does not see them (sector
          // atoms with ?inner, kernels off-grid); a zero neighbour is an exclusion, not interior. Without this the F2
          // Rayleigh quotient came out +3..+4 (the kinetic jumps to zero cells, ~4x T) where the state is bound.
          if (psi[id] === 0 || psi[id + S2] === 0 || psi[id - S2] === 0 || psi[id + S] === 0 ||
              psi[id - S] === 0 || psi[id + 1] === 0 || psi[id - 1] === 0) continue;
          if (inCore(i, j, k, L) ||
              inCore(i + 1, j, k, L) || inCore(i - 1, j, k, L) ||
              inCore(i, j + 1, k, L) || inCore(i, j - 1, k, L) ||
              inCore(i, j, k + 1, L) || inCore(i, j, k - 1, L)) continue;
          const uc = psi[id];
          const lap = psi[id + S2] + psi[id - S2] + psi[id + S] + psi[id - S]
                    + psi[id + 1] + psi[id - 1] - 6 * uc;
          const vExt = F * (i - S * 0.5) * hGrid;
          const kco = (L >= FIRST_SHELL) ? KIN_S : KIN_C;
          Hpsi[id] = -kco * lap * inv_h2 + (-K[id] + 2 * Pot[id] + vExt) * uc;
          interior[id] = 1;
          eps[L] = (eps[L] || 0) + uc * Hpsi[id];
          den[L] = (den[L] || 0) + uc * uc;
          cnt[L] = (cnt[L] || 0) + 1;
        }
      }
      for (const L of Object.keys(den)) eps[L] /= (den[L] || 1);
      // r is an L2 relative residual and cannot say WHERE the defect sits. A max-cell figure
      // alongside it separates the two failure modes that matter: a residual spread through the
      // domain means the equation is not solved, while one concentrated on a few cells at a
      // boundary means the discrete operator disagrees with the continuum one only there.
      const mx = {};
      for (let id = 0; id < psi.length; id++) {
        if (!interior[id]) continue;
        const L = lab[id], d = Hpsi[id] - eps[L] * psi[id], ad = Math.abs(d);
        num[L] = (num[L] || 0) + d * d;
        if (ad > (mx[L] || 0)) mx[L] = ad;
      }
      const out = [];
      for (const L of Object.keys(den)) {
        const nrm = Math.sqrt((den[L] || 1) / (cnt[L] || 1));   // rms psi, to scale the max
        out.push({ dom: Number(L), eps: eps[L],
                   r: Math.sqrt(num[L] / (den[L] || 1)),
                   rInf: (mx[L] || 0) / (nrm || 1), cells: cnt[L] });
      }
      out.sort((a, b) => a.dom - b.dom);

      // Term-by-term energy, computed here from the same psi rather than taken from the
      // solver's own energy routine. A single reported total can only say that it is wrong;
      // the decomposition says which term is wrong.
      //
      // T_lap and T_grad are equal in the continuum for a decaying psi and differ on a grid by
      // a boundary term plus discretisation error, so their difference is a reference-free
      // measure of how well the kinetic energy is represented -- and if the solver assembles
      // its total using one form where eps above uses the other, that difference IS the
      // discrepancy. V_ee must vanish identically for a single electron; any residue there is
      // unsubtracted self-interaction, which enters with a positive sign.
      // The ENERGY is summed over EVERY cell of every domain, not over the interior subset used
      // for the residual, and the Laplacian uses the solver's own neighbour rule: mirror the
      // centre value whenever the neighbour carries a different label or lies inside a core.
      //
      // Restricting the energy to the interior was wrong and wrong asymmetrically. A seven-atom
      // chain has six internal walls, every wall-adjacent cell fails the interior test, and those
      // cells carry real density -- the norm came out at 4.34 and 5.04 for the two registries of
      // one spacing where it must be 7.000 in both. Normalising by norm/N then applied scalings of
      // 1/0.620 and 1/0.721 to the two energies whose DIFFERENCE is the whole measurement.
      // One-electron systems were unaffected, having no internal walls, which is why this survived
      // every earlier check.
      const dV = hGrid * hGrid * hGrid;
      let norm = 0, Tlap = 0, Tgrad = 0, Ven = 0, Vee = 0;
      // Boundary treatment at domain walls and at core surfaces, exposed separately so the
      // corrugation can be tested against it rather than assumed independent of it. V0 is a
      // difference between two WALL PLACEMENTS, so it is the quantity most exposed to this choice;
      // bulk energies are nearly blind to it. If V0 moves under these variations it is reporting
      // the boundary condition, not the model.
      //   'n' Neumann   -- mirror the centre value, zero normal derivative (the validated default)
      //   'd' Dirichlet -- the density vanishes at the surface
      //   'x' none      -- take the neighbour's value, i.e. no boundary at all
      const BC_WALL = window.USER_BC_WALL || 'n';
      const BC_CORE = window.USER_BC_CORE || 'n';
      const nb = function (id, off, L, ci, cj, ck) {
        const idn = id + off;
        if (lab[idn] !== L) {
          return BC_WALL === 'd' ? 0 : BC_WALL === 'x' ? psi[idn] : psi[id];
        }
        if (inCore(ci, cj, ck, L) || (psi[idn] === 0 && psi[id] !== 0)) {
          return BC_CORE === 'd' ? 0 : BC_CORE === 'x' ? psi[idn] : psi[id];
        }
        return psi[idn];
      };
      for (let i = 1; i < S - 1; i++) for (let j = 1; j < S - 1; j++) {
        const base = i * S2 + j * S;
        for (let k = 1; k < S - 1; k++) {
          const id = base + k, L = lab[id];
          if (inCore(i, j, k, L)) continue;          // no density inside its own core
          const uc = psi[id];
          const xp = nb(id,  S2, L, i + 1, j, k), xm = nb(id, -S2, L, i - 1, j, k);
          const yp = nb(id,   S, L, i, j + 1, k), ym = nb(id,  -S, L, i, j - 1, k);
          const zp = nb(id,   1, L, i, j, k + 1), zm = nb(id,  -1, L, i, j, k - 1);
          const lap = xp + xm + yp + ym + zp + zm - 6 * uc;
          const gx = (xp - xm) * 0.5, gy = (yp - ym) * 0.5, gz = (zp - zm) * 0.5;
          norm  += uc * uc;
          // Third site for the kinetic coefficient: the ENERGY sum. The relaxation step and the
          // H.psi diagnostic each have their own copy, and all three must agree or the reported
          // energy does not belong to the state produced -- scoring a shell relaxed at KIN_S with
          // a coefficient of 0.5 under-counts its kinetic energy and drops the total by hartrees.
          const kcE = (L >= FIRST_SHELL) ? KIN_S : KIN_C;
          Tlap  += -kcE * uc * lap * inv_h2;
          Tgrad +=  0.5 * (gx * gx + gy * gy + gz * gz) * inv_h2;
          Ven   += -K[id] * uc * uc;
          Vee   += 2 * Pot[id] * uc * uc;
        }
      }
      const terms = {
        norm: norm * dV,
        Tlap: Tlap * dV, Tgrad: Tgrad * dV,
        Ven: Ven * dV, Vee: Vee * dV,
        E_lap: (Tlap + Ven + 0.5 * Vee) * dV,
        E_grad: (Tgrad + Ven + 0.5 * Vee) * dV
      };
      return { perDomain: out, rMax: out.reduce((m, o) => Math.max(m, o.r), 0),
               rInfMax: out.reduce((m, o) => Math.max(m, o.rInf), 0),
               interiorFrac: out.reduce((s, o) => s + o.cells, 0) / (S * S * S),
               terms: terms };
    };

    // The wall pattern along the axis, which is what transport looks like in a tiling.
    //
    // Per-domain centroids measured against each domain's OWN kernel become meaningless once a
    // domain moves past a kernel, which is how the depinning readout failed. The walls do not have
    // that defect: they are just the places where the label changes along the axis, and their
    // SPACING is the observable. A rigid slide moves every wall together and leaves the spacings
    // unchanged; a travelling compression shows as a local departure from even spacing that moves
    // along the chain from step to step.
    window.readWallPositions = async function () {
      const rb = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(labelBuf, 0, rb, 0, bs);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const lab = new Uint32Array(rb.getMappedRange().slice(0));
      rb.unmap(); rb.destroy();
      const S2 = S * S, c = Math.round((S - 1) / 2), c0 = (S - 1) / 2;
      const walls = [];
      let prev = lab[1 * S2 + c * S + c];
      for (let i = 2; i < S - 1; i++) {
        const l = lab[i * S2 + c * S + c];
        if (l !== prev) { walls.push((i - 0.5 - c0) * hGrid); prev = l; }
      }
      return walls;
    };

    window.readDomainCentroids = async function () {
      const rb = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(labelBuf, 0, rb, 0, bs);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const lab = new Uint32Array(rb.getMappedRange().slice(0));
      rb.unmap(); rb.destroy();
      const sx = new Float64Array(NELEC), sy = new Float64Array(NELEC),
            sz = new Float64Array(NELEC), cnt = new Float64Array(NELEC);
      const S2 = S * S, c = (S - 1) / 2;
      for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) {
        const base = i * S2 + j * S;
        for (let k = 0; k < S; k++) {
          const d = lab[base + k];
          if (d >= NELEC) continue;
          sx[d] += i; sy[d] += j; sz[d] += k; cnt[d]++;
        }
      }
      const out = [];
      for (let d = 0; d < NELEC; d++) {
        out.push(cnt[d] ? { d: d, n: cnt[d],
                            x: (sx[d] / cnt[d] - c) * hGrid,
                            y: (sy[d] / cnt[d] - c) * hGrid,
                            z: (sz[d] / cnt[d] - c) * hGrid }
                        : { d: d, n: 0, x: NaN, y: NaN, z: NaN });
      }
      return out;
    };
    // DENSITY-WEIGHTED per-domain centroid. readDomainCentroids above returns the centroid of
    // the CELLS carrying each label, unweighted -- the partition's geometry. For a domain shaped
    // as a wedge from r_c out to the box face, that centroid is dominated by the far-field vacuum:
    // measured at 4.1-4.6 au for a 12 au box while the charge itself sat at 1-2 au. Reading
    // partition geometry as charge arrangement is then badly wrong, and it is wrong in a way that
    // looks plausible -- angles come out near 109.5 because four directions summing to zero force
    // a mean cosine of -1/3 whatever the arrangement.
    //
    // This returns, per domain, the centroid of its CHARGE: sum over cells of label d of
    // psi^2 * r, divided by sum of psi^2. psi comes from U_buf[cur], which holds it on every
    // path (rhoTotalBuf does not -- computeRho sits in the else branch of the direct-Poisson
    // switch and so never runs on the verified USER_DIRECT_POTHER path). `q` is returned per
    // domain as the check: each should come out at its USER_Z.
    // Full label grid + amplitude, for the 3D boundary viewer (boundary3d.js). psi^2 is the density of
    // the cell's domain (int psi^2 = USER_Z per domain); labels >= NELEC are excluded (hard core) cells.
    // window.shiftEvalState(entries, dk, nRelax) (2026-12-02): SHIFT-AND-EVALUATE for a finite-difference slope dE/dR.
    // The entries of one molecule (its domains and nuclei) are moved RIGIDLY by dk whole cells: nuclei, labels and psi
    // together, so the molecule keeps its position relative to the grid cells (grid effect identical before and after).
    // The layer it vacates takes the label and psi of the cell behind it (p - dk); cells it moves onto are taken over.
    // Every domain is renormalised to its Z, then psi is HELD (PSI_HOLD, boundary frozen) while the potentials relax
    // for nRelax steps, and the energy of that state is returned. At a converged (stationary) state the first-order
    // energy change needs no psi relaxation, so [E(+h) - E(-h)]/2h is the slope at the start geometry.
    window.shiftEvalState = async function (entries, dk, nRelax, opts) {
      opts = opts || {};   // opts.noBnd: skip the wall-value rewrite (V_ee-lag diagnostic: lag vs wall values)
      const rd = async function (src, u32) {
        const rb = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(src, 0, rb, 0, bs); device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ); const a = rb.getMappedRange().slice(0); rb.unmap(); rb.destroy();
        return u32 ? new Uint32Array(a) : new Float32Array(a);
      };
      const lab = await rd(labelBuf, true), U = await rd(U_buf[cur], false);
      const inB = new Uint8Array(NELEC + 1); for (const n of entries) if (n < NELEC) inB[n] = 1;
      const isB = l => l < NELEC && inB[l] === 1;
      const NL = new Uint32Array(lab), NU = new Float32Array(U), at = (i, j, k) => (i * S + j) * S + k;
      const ok = (i, j, k) => i >= 0 && j >= 0 && k >= 0 && i < S && j < S && k < S;
      for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) for (let k = 0; k < S; k++) {
        const p = at(i, j, k); if (!isB(lab[p])) continue;
        const bi = i - dk[0], bj = j - dk[1], bk = k - dk[2];
        if (ok(bi, bj, bk) && !isB(lab[at(bi, bj, bk)])) { NL[p] = lab[at(bi, bj, bk)]; NU[p] = U[at(bi, bj, bk)]; }
      }
      for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) for (let k = 0; k < S; k++) {
        const p = at(i, j, k); if (!isB(lab[p])) continue;
        const ti = i + dk[0], tj = j + dk[1], tk = k + dk[2];
        if (ok(ti, tj, tk)) { const t = at(ti, tj, tk); NL[t] = lab[p]; NU[t] = U[p]; }
      }
      const nrm = new Float64Array(NELEC), dV = hGrid * hGrid * hGrid;
      for (let p = 0; p < NL.length; p++) if (NL[p] < NELEC) nrm[NL[p]] += NU[p] * NU[p] * dV;
      const sc = new Float32Array(NELEC); for (let n = 0; n < NELEC; n++) sc[n] = (Z[n] > 0 && nrm[n] > 0) ? Math.sqrt(Z[n] / nrm[n]) : 1;
      for (let p = 0; p < NL.length; p++) if (NL[p] < NELEC) NU[p] *= sc[NL[p]];
      for (const n of entries) if (n < NELEC) for (let c = 0; c < 3; c++) { nucPos[n][c] += dk[c]; molNucPos[n][c] += dk[c]; }
      device.queue.writeBuffer(labelBuf, 0, NL); device.queue.writeBuffer(label2Buf, 0, NL);
      device.queue.writeBuffer(U_buf[0], 0, NU); device.queue.writeBuffer(U_buf[1], 0, NU); device.queue.writeBuffer(U_prev_buf, 0, NU);
      fillAtomBuf();
      { const e1 = device.createCommandEncoder(); e1.clearBuffer(K_buf); device.queue.submit([e1.finish()]);
        const e2 = device.createCommandEncoder(); const kp = e2.beginComputePass(); kp.setPipeline(recomputeK_PL); kp.setBindGroup(0, recomputeK_BG);
        dispatchLinear(kp, S3); kp.end(); device.queue.submit([e2.finish()]); await device.queue.onSubmittedWorkDone(); } await addExtK();
      // 2026-12-02 (review): the box-wall values of every P_direct are a Dirichlet condition written once at init from the
      // atom positions; after the move they must be rewritten, else the stale walls act as a uniform field linear in the
      // shift (~ -0.03 Ha/bohr spurious slope in the water dimer, box 18). Both ping-pong buffers; interiors untouched.
      if (USE_DIRECT_POTHER && N_ELECTRONS > 1 && !opts.noBnd) {
        if (!initPdirectBndPL) throw new Error('shiftEvalState: boundary re-init pipeline missing');
        const eb = device.createCommandEncoder(); const bp = eb.beginComputePass(); bp.setPipeline(initPdirectBndPL);
        for (let m = 0; m < NELEC; m++) if (Z[m] !== 0) for (const bg of initPdirectBndBG[m]) { bp.setBindGroup(0, bg); dispatchLinear(bp, S3); }
        bp.end(); device.queue.submit([eb.finish()]); await device.queue.onSubmittedWorkDone();
      } else if (USE_LOCAL_POT && (dk[0] || dk[1] || dk[2])) throw new Error('shiftEvalState: local-potential path not supported for a shift (wall values)');
      // dk = 0 on the local path (2026-12-15): nothing moved, P_total relaxes its own far-field walls -> psi-held V_ee test allowed
      // the self-consistent wall beta must not update during the evaluations (it would re-set beta from the shifted psi)
      if (window._betaScSaved === undefined) window._betaScSaved = window.USER_BETA_SC || 0;
      window.USER_BETA_SC = 0;
      window.PSI_HOLD = true; window.FREEZE_BOUNDARY = true;
      const hist = [];
      for (let r = 0; r < nRelax; r += 50) { await doSteps(50); hist.push(E); }
      console.log('SHIFTEVAL' + (opts.noBnd ? '(noBnd)' : '') + ' dk=' + dk.join(',') + ' E=' + E.toFixed(6) + ' T=' + E_T.toFixed(5) + ' VeK=' + E_eK.toFixed(5) + ' Vee=' + E_ee.toFixed(5) + ' VKK=' + E_KK.toFixed(5)
        + ' norms ' + Array.from(nrm).filter((x, n) => Z[n] > 0).map(x => x.toFixed(4)).join(',') + ' | E over relax ' + hist.slice(-4).map(x => x.toFixed(6)).join(' ') + ' | Vee ' + E_ee.toFixed(5));
      return { E: E, T: E_T, VeK: E_eK, Vee: E_ee, VKK: E_KK };
    };
    // shared by mdRun and relaxRun (2026-12-08): nucleus of an entry, softened nucleus-nucleus force (same 0.04 h^2
    // softening as E_KK), density relaxation in chunks of 50, and the K / box-wall P rewrite after nuclei move
    const _md = (() => {
      const nucOf = a => uniqueNuclei.findIndex(u => u.elecIndices.indexOf(a) >= 0);
      const fNuc = a => {
        const ia = nucOf(a), ea = uniqueNuclei[ia].elecIndices[0], f = [0, 0, 0];
        for (let b = 0; b < uniqueNuclei.length; b++) {
          if (b === ia) continue;
          const eb = uniqueNuclei[b].elecIndices[0];
          const d = [0, 1, 2].map(c => (nucPos[ea][c] - nucPos[eb][c]) * hGrid);
          const r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 0.04 * h2v, w = uniqueNuclei[ia].Z_eff * uniqueNuclei[b].Z_eff / (r2 * Math.sqrt(r2));
          for (let c = 0; c < 3; c++) f[c] += w * d[c];
        }
        return f;
      };
      const relaxAll = async n => { for (let r = 0; r < n; r += 50) await doSteps(Math.min(50, n - r)); };
      const moveK = async () => {
        fillAtomBuf();
        const e1 = device.createCommandEncoder(); e1.clearBuffer(K_buf); device.queue.submit([e1.finish()]);
        const e2 = device.createCommandEncoder(); const kp = e2.beginComputePass(); kp.setPipeline(recomputeK_PL); kp.setBindGroup(0, recomputeK_BG);
        dispatchLinear(kp, S3); kp.end(); device.queue.submit([e2.finish()]); await device.queue.onSubmittedWorkDone(); await addExtK();
        if (USE_DIRECT_POTHER && N_ELECTRONS > 1 && initPdirectBndPL) {
          const eb = device.createCommandEncoder(); const bp = eb.beginComputePass(); bp.setPipeline(initPdirectBndPL);
          for (let m = 0; m < NELEC; m++) if (Z[m] !== 0) for (const bg of initPdirectBndBG[m]) { bp.setBindGroup(0, bg); dispatchLinear(bp, S3); }
          bp.end(); device.queue.submit([eb.finish()]); await device.queue.onSubmittedWorkDone();
        }
      };
      // follow(pend) (2026-12-09): RIGID MOVE of the electron structure with the nuclei. pend[i] = displacement (cells)
      // of unique nucleus i since the last remap; nucPos already holds the NEW positions. Every cell gets the displacement
      // d(x) = sum_i w_i d_i / sum_i w_i, w_i = 1/(|x - R_i|^4 + 1) (cells): near a nucleus it moves with that nucleus, a
      // bond wall between a moving and a fixed atom moves part of the way. Each cell takes the label and psi of the cell
      // nearest to x - d(x) (pull-back; generalises shiftEvalState's whole-molecule shift); every domain is then
      // renormalised to its Z. Returns the old label/psi arrays so a rejected trial can restore them.
      const rdBuf = async (src, u32) => {
        const rb = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(src, 0, rb, 0, bs); device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ); const a = rb.getMappedRange().slice(0); rb.unmap(); rb.destroy();
        return u32 ? new Uint32Array(a) : new Float32Array(a);
      };
      const writeLU = (L, U) => {
        device.queue.writeBuffer(labelBuf, 0, L); device.queue.writeBuffer(label2Buf, 0, L);
        device.queue.writeBuffer(U_buf[0], 0, U); device.queue.writeBuffer(U_buf[1], 0, U); device.queue.writeBuffer(U_prev_buf, 0, U);
      };
      const follow = async pend => {
        const lab = await rdBuf(labelBuf, true), U = await rdBuf(U_buf[cur], false);
        const NL = new Uint32Array(lab.length), NU = new Float32Array(U.length);
        const R = uniqueNuclei.map(u => nucPos[u.elecIndices[0]]), nn = R.length;
        let moved = 0;
        for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) for (let k = 0; k < S; k++) {
          let sw = 0, dx = 0, dy = 0, dz = 0;
          for (let n = 0; n < nn; n++) {
            const ax = i - R[n][0], ay = j - R[n][1], az = k - R[n][2], r2 = ax * ax + ay * ay + az * az, w = 1 / (r2 * r2 + 1);
            sw += w; dx += w * pend[n][0]; dy += w * pend[n][1]; dz += w * pend[n][2];
          }
          const si = Math.min(S - 1, Math.max(0, Math.round(i - dx / sw))), sj = Math.min(S - 1, Math.max(0, Math.round(j - dy / sw))),
                sk = Math.min(S - 1, Math.max(0, Math.round(k - dz / sw)));
          const p = (i * S + j) * S + k, q = (si * S + sj) * S + sk;
          NL[p] = lab[q]; NU[p] = U[q]; if (q !== p) moved++;
        }
        const nrm = new Float64Array(NELEC), dV = hGrid * hGrid * hGrid;
        for (let p = 0; p < NL.length; p++) if (NL[p] < NELEC) nrm[NL[p]] += NU[p] * NU[p] * dV;
        for (let p = 0; p < NL.length; p++) if (NL[p] < NELEC && Z[NL[p]] > 0 && nrm[NL[p]] > 0) NU[p] *= Math.sqrt(Z[NL[p]] / nrm[NL[p]]);
        writeLU(NL, NU);
        return { lab, U, moved };
      };
      return { nucOf, fNuc, relaxAll, moveK, follow, writeLU };
    })();
    // window.mdRun(o) (2026-12-07): BORN-OPPENHEIMER MOLECULAR DYNAMICS prototype, velocity Verlet, no damping.
    // o.move: entries that move (bare protons: rc = 0, one entry per nucleus); everything else stays fixed.
    // Per nuclear step (dt au): half kick, drift (kernels move continuously, never snapped), K recomputed and the
    // box-wall values of P_direct rewritten, then o.relax electronic steps (psi FOLLOWS, not re-solved), force read,
    // half kick. Force = the volume integral Z INT rho (r-R)/r^3 over r > clamp (USER_FORCE_VOLUME: the exact derivative
    // of V_eK with the solver's own clamped kernel) + kernel-kernel repulsion with the SAME softening as E_KK
    // (0.04 h^2), so that E + KE is the conserved quantity when psi is converged and the walls are held. The beta
    // self-consistency is held during the run (as in shiftEvalState). Logs one 'MD ' line per nuclear step.
    window.mdRun = async function (o) {
      if (!USE_VOLUME_FORCE) throw new Error('mdRun needs USER_FORCE_VOLUME (h2_beta default)');
      const mv = o.move, dt = o.dt, relax = o.relax, mass = mv.map(() => o.mass || 1836.15267);
      if (relax % N_MOVE) throw new Error('mdRun: relax must be a multiple of N_MOVE=' + N_MOVE);
      if (window._betaScSaved === undefined) window._betaScSaved = window.USER_BETA_SC || 0;
      window.USER_BETA_SC = 0;
      if (o.freeWalls) window.FREEZE_BOUNDARY = false;
      const { nucOf, fNuc, relaxAll, moveK } = _md;
      const force = () => mv.map(a => { const fn = fNuc(a); return [0, 1, 2].map(c => nucForceElec[a][c] + fn[c]); });
      const posAu = a => nucPos[a].map(x => x * hGrid);
      const line = (n, F, v) => {
        let ke = 0; for (let q = 0; q < mv.length; q++) ke += 0.5 * mass[q] * (v[q][0] ** 2 + v[q][1] ** 2 + v[q][2] ** 2);
        console.log('MD n=' + n + ' t=' + (n * dt).toFixed(2) + 'au(' + (n * dt * 0.0241888).toFixed(4) + 'fs) E=' + E.toFixed(7) + ' KE=' + ke.toFixed(7)
          + ' Etot=' + (E + ke).toFixed(7) + ' mu=' + [window._dip_x, window._dip_y, window._dip_z].map(x => Number(x).toFixed(5)).join(',')
          + ' x=' + mv.map(a => posAu(a).map(x => x.toFixed(5)).join(',')).join(';')
          + ' F=' + F.map(f => f.map(x => x.toFixed(5)).join(',')).join(';') + ' step=' + tStep);
      };
      // o.disp (bohr, 2026-12-08): move each proton along the bond from its nearest other nucleus before the run
      // (negative = shorter), then o.prerelax density steps at the new geometry before the start force
      if (o.disp) {
        for (const a of mv) {
          const ia = nucOf(a); let best = -1, bd = 1e30;
          for (let b = 0; b < uniqueNuclei.length; b++) {
            if (b === ia) continue; const eb = uniqueNuclei[b].elecIndices[0];
            const d2 = [0, 1, 2].reduce((s, c) => s + (nucPos[a][c] - nucPos[eb][c]) ** 2, 0); if (d2 < bd) { bd = d2; best = eb; }
          }
          const u = [0, 1, 2].map(c => (nucPos[a][c] - nucPos[best][c]) / Math.sqrt(bd));
          for (let c = 0; c < 3; c++) { const dx = o.disp * u[c] / hGrid; nucPos[a][c] += dx; molNucPos[a][c] += dx; }
        }
        await moveK();
        console.log('MD displaced protons ' + o.disp + ' bohr along their bonds');
      }
      if (o.prerelax) await relaxAll(o.prerelax);
      // align tStep to N_MOVE so the last step of every relax computes the force, then the start force
      const al = (N_MOVE - (tStep % N_MOVE)) % N_MOVE; if (al) await doSteps(al);
      await relaxAll(relax);
      let F = force(), v = mv.map(a => (o.v0 && o.v0[a]) ? o.v0[a].slice() : [0, 0, 0]);
      line(0, F, v);
      for (let n = 1; n <= o.nsteps; n++) {
        for (let q = 0; q < mv.length; q++) for (let c = 0; c < 3; c++) {
          v[q][c] += 0.5 * dt * F[q][c] / mass[q];
          const dx = v[q][c] * dt / hGrid; nucPos[mv[q]][c] += dx; molNucPos[mv[q]][c] += dx;
        }
        await moveK();
        await relaxAll(relax);
        F = force();
        for (let q = 0; q < mv.length; q++) for (let c = 0; c < 3; c++) v[q][c] += 0.5 * dt * F[q][c] / mass[q];
        line(n, F, v);
        if (!isFinite(E)) throw new Error('mdRun: E not finite at n=' + n);
      }
      return true;
    };
    // window.relaxRun(o) (2026-12-08): GEOMETRY RELAXATION in pseudo-time, force-driven, ENERGY-CHECKED. Each trial
    // moves the listed nuclei by alpha*F (capped at o.maxDisp bohr per nucleus), relaxes the density o.relax steps and
    // accepts only if E + E_rest did not rise by more than o.etol; otherwise the old geometry is restored and alpha
    // halved. Accepted steps grow alpha by 1.2 (up to o.alphaMax). Stops when max|F| < o.ftol or alpha < o.alphaMin.
    // o.move: entries; all entries of the same nucleus move together and their forces add. o.rest: declared restraints
    // [{a, b, target, k}] on entries, flat-bottom E_r = k/2 (d - target)^2 for d > target, logged separately (E_rest),
    // never switching the quantum forces off. Walls and beta_sc held as in mdRun. Logs one 'RX ' line per trial.
    // CAUTION: the solver's heavy-atom force readout lacks the core-sphere and wall terms (tools/wall_force.py);
    // moving nuclei with r_c > 0 is allowed but the energy check is then the only safeguard.
    window.relaxRun = async function (o) {
      if (!USE_VOLUME_FORCE) throw new Error('relaxRun needs USER_FORCE_VOLUME (h2_beta default)');
      const { nucOf, fNuc, relaxAll, moveK, follow, writeLU } = _md;
      // o.follow (2026-12-09): RIGID MOVE THEN RELAX. Nuclear displacements accumulate per nucleus; once one COMPONENT reaches
      // half a cell, labels and psi are moved with the nuclei (_md.follow), then the walls are FREE for o.wallSteps density
      // steps (default 50) and frozen again for the rest of the trial's relaxation. A rejected trial restores them.
      const FOL = !!o.follow, wallSteps = o.wallSteps || 50;
      const pend = uniqueNuclei.map(() => [0, 0, 0]);
      if (FOL) window.FREEZE_BOUNDARY = true;
      const relax = o.relax || 20, maxDisp = o.maxDisp || 0.05, etol = o.etol === undefined ? 1e-5 : o.etol;
      const ftol = o.ftol || 1e-3, alphaMin = o.alphaMin || 0.01, alphaMax = o.alphaMax || 20;
      let alpha = o.alpha || 1.0;
      if (relax % N_MOVE) throw new Error('relaxRun: relax must be a multiple of N_MOVE=' + N_MOVE);
      if (FOL && wallSteps % N_MOVE) throw new Error('relaxRun: wallSteps must be a multiple of N_MOVE=' + N_MOVE);
      if (window._betaScSaved === undefined) window._betaScSaved = window.USER_BETA_SC || 0;
      window.USER_BETA_SC = 0;
      const nucs = [...new Set(o.move.map(nucOf))];
      const ents = nucs.map(i => uniqueNuclei[i].elecIndices);
      if (nucs.some((i, q) => ents[q].some(e => (r_cut[e] || 0) > 0)))
        console.log('RX WARNING: moving nuclei with r_c > 0; heavy-atom force readout not validated, energy check only');
      const rest = o.rest || [];
      const dist = (a, b) => Math.sqrt([0, 1, 2].reduce((s, c) => s + ((nucPos[a][c] - nucPos[b][c]) * hGrid) ** 2, 0));
      const eRest = () => rest.reduce((s, r) => { const d = dist(r.a, r.b); return s + (d > r.target ? 0.5 * r.k * (d - r.target) ** 2 : 0); }, 0);
      const fRest = e => {   // restraint force on entry e (Ha/bohr)
        const f = [0, 0, 0];
        for (const r of rest) {
          if (r.a !== e && r.b !== e) continue;
          const o2 = r.a === e ? r.b : r.a, d = dist(e, o2); if (d <= r.target) continue;
          const g = -r.k * (d - r.target) / d;
          for (let c = 0; c < 3; c++) f[c] += g * (nucPos[e][c] - nucPos[o2][c]) * hGrid;
        }
        return f;
      };
      const force = () => nucs.map((i, q) => {
        const f = fNuc(ents[q][0]);
        for (const e of ents[q]) { const fr = fRest(e); for (let c = 0; c < 3; c++) f[c] += (nucForceElec[e] ? nucForceElec[e][c] : 0) + fr[c]; }
        return f;
      });
      const save = () => ents.map(es => es.map(e => [nucPos[e].slice(), molNucPos[e].slice()]));
      const restore = sv => ents.forEach((es, q) => es.forEach((e, j) => { nucPos[e] = sv[q][j][0].slice(); molNucPos[e] = sv[q][j][1].slice(); }));
      const fmax = F => Math.max(...F.map(f => Math.hypot(f[0], f[1], f[2])));
      const line = (n, tag, Er, F, acc, rej) => console.log('RX n=' + n + ' ' + tag + ' E=' + E.toFixed(7) + ' Erest=' + Er.toFixed(7)
        + ' Etot=' + (E + Er).toFixed(7) + ' alpha=' + alpha.toFixed(4) + ' maxF=' + fmax(F).toFixed(5) + ' acc=' + acc + ' rej=' + rej
        + ' x=' + ents.map(es => nucPos[es[0]].map(x => (x * hGrid).toFixed(5)).join(',')).join(';')
        + (rest.length ? ' d=' + rest.map(r => dist(r.a, r.b).toFixed(4)).join(',') : '') + ' step=' + tStep);
      const al = (N_MOVE - (tStep % N_MOVE)) % N_MOVE; if (al) await doSteps(al);
      await relaxAll(relax);
      let F = force(), Er = eRest(), Eold = E + Er, acc = 0, rej = 0;
      line(0, 'start', Er, F, acc, rej);
      for (let n = 1; n <= o.nsteps; n++) {
        if (fmax(F) < ftol) { console.log('RX converged: max|F| ' + fmax(F).toExponential(3) + ' < ' + ftol); break; }
        if (alpha < alphaMin) { console.log('RX stopped: alpha ' + alpha.toExponential(3) + ' < ' + alphaMin + ' (energy rises along the force)'); break; }
        const sv = save(), pendSv = pend.map(p => p.slice());
        nucs.forEach((i, q) => {
          let dx = F[q].map(f => alpha * f); const m = Math.hypot(dx[0], dx[1], dx[2]); if (m > maxDisp) dx = dx.map(x => x * maxDisp / m);
          for (const e of ents[q]) for (let c = 0; c < 3; c++) { nucPos[e][c] += dx[c] / hGrid; molNucPos[e][c] += dx[c] / hGrid; }
          for (let c = 0; c < 3; c++) pend[i][c] += dx[c] / hGrid;
        });
        await moveK();
        let fol = null;
        if (FOL && Math.max(...pend.map(p => Math.max(Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2])))) >= 0.5) {   // per AXIS: the pull-back rounds each component
          fol = await follow(pend); pend.forEach(p => { p[0] = p[1] = p[2] = 0; });
          window.FREEZE_BOUNDARY = false; await relaxAll(wallSteps); window.FREEZE_BOUNDARY = true;
          console.log('RX follow: labels/psi moved with the nuclei (' + fol.moved + ' cells), walls free ' + wallSteps + ' steps');
        }
        await relaxAll(relax);
        const Fn = force(), Ern = eRest();
        if (E + Ern <= Eold + etol) {
          acc++; F = Fn; Er = Ern; Eold = E + Er; alpha = Math.min(alpha * 1.2, alphaMax);
          line(n, 'acc' + (fol ? '+follow' : ''), Er, F, acc, rej);
        } else {
          rej++; const Etry = E + Ern;
          restore(sv); pendSv.forEach((p, i) => { pend[i] = p; });
          if (fol) writeLU(fol.lab, fol.U);
          await moveK(); await relaxAll(relax);
          F = force(); Er = eRest(); Eold = E + Er; alpha *= 0.5;
          line(n, 'rej(' + (Etry - Eold).toExponential(2) + ')', Er, F, acc, rej);
        }
        if (!isFinite(E)) throw new Error('relaxRun: E not finite at n=' + n);
      }
      return { acc, rej };
    };
    window.readLabelsPsi = async function () {
      const rbL = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const rbU = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(labelBuf,   0, rbL, 0, bs);
      enc.copyBufferToBuffer(U_buf[cur], 0, rbU, 0, bs);
      device.queue.submit([enc.finish()]);
      await rbL.mapAsync(GPUMapMode.READ);
      await rbU.mapAsync(GPUMapMode.READ);
      const lab = new Uint32Array(rbL.getMappedRange().slice(0));
      const psi = new Float32Array(rbU.getMappedRange().slice(0));
      rbL.unmap(); rbL.destroy(); rbU.unmap(); rbU.destroy();
      return { S: S, h: hGrid, NELEC: NELEC, lab: lab, psi: psi };
    };

    window.readDomainChargeCentroids = async function () {
      const rbL = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const rbU = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(labelBuf,   0, rbL, 0, bs);
      enc.copyBufferToBuffer(U_buf[cur], 0, rbU, 0, bs);
      device.queue.submit([enc.finish()]);
      await rbL.mapAsync(GPUMapMode.READ);
      await rbU.mapAsync(GPUMapMode.READ);
      const lab = new Uint32Array(rbL.getMappedRange().slice(0));
      const psi = new Float32Array(rbU.getMappedRange().slice(0));
      rbL.unmap(); rbL.destroy(); rbU.unmap(); rbU.destroy();
      const sx = new Float64Array(NELEC), sy = new Float64Array(NELEC),
            sz = new Float64Array(NELEC), sw = new Float64Array(NELEC);
      const S2 = S * S, c = (S - 1) / 2, h3 = hGrid * hGrid * hGrid;
      for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) {
        const base = i * S2 + j * S;
        for (let k = 0; k < S; k++) {
          const id = base + k, d = lab[id];
          if (d >= NELEC) continue;
          const w = psi[id] * psi[id];
          if (!(w > 0)) continue;
          sx[d] += w * (i - c); sy[d] += w * (j - c); sz[d] += w * (k - c); sw[d] += w;
        }
      }
      const out = [];
      for (let d = 0; d < NELEC; d++) {
        out.push(sw[d] > 0 ? { d: d, q: sw[d] * h3,
                               x: sx[d] / sw[d] * hGrid,
                               y: sy[d] / sw[d] * hGrid,
                               z: sz[d] / sw[d] * hGrid }
                           : { d: d, q: 0, x: NaN, y: NaN, z: NaN });
      }
      return out;
    };
    W_buf = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    PotherBuf = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });  // COPY_SRC: the eps readout reads it on the local path (2026-12-05: without it the copy failed, Pot read 0, beta x3)
    PselfScratchBuf = device.createBuffer({ size: bs, usage });
    sicBuf = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    sicResidualBuf = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    // Shared-SIC group table. USER_SPLIT_GROUP[n] = an integer shared by domains that are angular
    // pieces of ONE physical shell (the three lobes of a 3-split N, say). Members do not feel each
    // other: each is given the potential of every domain OUTSIDE its group, not of every other
    // domain. Without this, splitting one domain of charge Z into Z lobes ADDS their full pairwise
    // repulsion -- measured at 4.94 Ha for a 3-split pyridine nitrogen, against 4.33 estimated for
    // three unit charges 120 deg apart at a lobe radius of 0.4 a0 -- because the unsplit domain's
    // self-repulsion was excluded entirely by i != j while the split lobes' mutual repulsion is not.
    // Unset: every domain is its own group, and the test below reduces EXACTLY to label == m.
    const _splitGroup = (function(){
      const g = window.USER_SPLIT_GROUP;
      const out = new Uint32Array(NELEC);
      for (let n = 0; n < NELEC; n++) out[n] = (g && g[n] !== undefined && g[n] !== null) ? g[n] : n;
      return out;
    })();
    if (!domGroupBuf) {
      domGroupBuf = device.createBuffer({ size: Math.max(16, NELEC*4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(domGroupBuf, 0, _splitGroup);
    }
    // Domain index uniform buffers (needed for SIC and direct Pother)
    for (let m = 0; m < NELEC; m++) {
      if (!domainBufs[m]) {
        domainBufs[m] = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const _zf = new Float32Array([Z[m]]);
        const _zu = new Uint32Array(_zf.buffer);
        device.queue.writeBuffer(domainBufs[m], 0, new Uint32Array([m, _zu[0], _splitGroup[m], 0]));
      }
    }
    if (USE_DIRECT_POTHER) {
      // Per-electron persistent P buffers for direct Pother solve
      // One scratch PER ELECTRON. It used to be a single shared buffer that was created
      // and never seeded, so its boundary held zeros -- and since the smoother ping-pongs
      // between P_direct[m] and the scratch, every odd sweep replaced the correct monopole
      // boundary with zero and dragged P down. That is why V_ee came out 0.048 against an
      // exact 0.1667 with the relaxation on, and 0.17 with it off.
      // Seeding it per electron at init costs memory once rather than a 32 MB copy per
      // electron per step, which stalled the run.
      for (let m = 0; m < NELEC; m++) {
        // COPY_SRC is required: this buffer is the SOURCE of the copy that seeds the
        // ping-pong scratch below. Without it that copy is a validation error that
        // silently does nothing, the scratch keeps its zero boundary, and every odd
        // sweep reads that zero back in -- dragging P to the zero-boundary solution.
        P_directBuf[m] = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        P_directScratchBuf[m] = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      }
    }
    // Multigrid buffers
    const cBufSize = SC3 * 4;
    // COPY_SRC so the rho_other diagnostic can read it back; without it the copy is a
    // validation error and the readback returns an all-zero destination buffer.
    rhoTotalBuf = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    residualBuf = device.createBuffer({ size: bs, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    for (let i = 0; i < 2; i++) {
      Pc_buf[i] = device.createBuffer({ size: cBufSize, usage: usage });
    }
    coarseRhsBuf = device.createBuffer({ size: cBufSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    console.log("Multigrid: fine=" + NN + " coarse=" + NC);

    const partialSize = WG_REDUCE * NRED_E * 4;
    partialsBuf = device.createBuffer({ size: partialSize, usage: GPUBufferUsage.STORAGE });
    normAtomicBuf = device.createBuffer({ size: MAX_ATOMS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    normFloatBuf = device.createBuffer({ size: MAX_ATOMS * 4, usage: GPUBufferUsage.STORAGE });
    if (SNODE) {
      snAtomicBuf = device.createBuffer({ size: 3 * MAX_ATOMS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      snFloatBuf = device.createBuffer({ size: 3 * MAX_ATOMS * 4, usage: GPUBufferUsage.STORAGE });
    }
    sumsBuf = device.createBuffer({ size: SUMS_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    sumsReadBuf = device.createBuffer({ size: SUMS_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    sliceBuf = device.createBuffer({ size: SLICE_SIZE, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    sliceReadBuf = device.createBuffer({ size: SLICE_SIZE, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    numWGBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    initOffsetBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    bestR2Buf = device.createBuffer({ size: S3 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    initRangeBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(numWGBuf, 0, new Uint32Array([WG_REDUCE, 0, 0, 0]));

    // Force buffers for nuclear dynamics
    const forceSumsSize = NELEC * 3 * 4;
    forceSumsBuf = device.createBuffer({ size: forceSumsSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    forceSumsReadBuf = device.createBuffer({ size: forceSumsSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    // LOBPCG buffers
    HX_buf = device.createBuffer({ size: bs, usage });
    W_lobpcg_buf = device.createBuffer({ size: bs, usage });
    HW_buf = device.createBuffer({ size: bs, usage });
    P_lobpcg_buf = device.createBuffer({ size: bs, usage: usage | GPUBufferUsage.COPY_DST });
    HP_buf = device.createBuffer({ size: bs, usage });
    const lobpcgPartialSize = MAX_LOBPCG_WG * NRED_LOBPCG * 4;
    lobpcgPartialsBuf = device.createBuffer({ size: lobpcgPartialSize, usage: GPUBufferUsage.STORAGE });
    const lobpcgSumsSize = NRED_LOBPCG * 4;
    lobpcgSumsBuf = device.createBuffer({ size: lobpcgSumsSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    lobpcgSumsReadBuf = device.createBuffer({ size: lobpcgSumsSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    lambdaBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    coeffBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    lobpcgNumWGBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(lobpcgNumWGBuf, 0, new Uint32Array([MAX_LOBPCG_WG, 0, 0, 0]));

    // Chebyshev buffers
    U_prev_buf = device.createBuffer({ size: bs, usage: usage | GPUBufferUsage.COPY_DST });
    chebParamsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    const pb = new ArrayBuffer(PARAM_BYTES);
    fillParamsBuf(pb);
    paramsBuf = device.createBuffer({ size: PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(paramsBuf, 0, pb);

    async function compileShader(name, code) {
      const module = device.createShaderModule({ code });
      try {
        const getInfo = module.getCompilationInfo || module.compilationInfo;
        if (getInfo) {
          const info = await getInfo.call(module);
          for (const msg of info.messages) {
            if (msg.type === 'error') {
              throw new Error("Shader '" + name + "': " + msg.message + " (line " + msg.lineNum + ")");
            }
          }
        }
      } catch (e) {
        if (e.message.startsWith("Shader '")) throw e;
      }
      return module;
    }

    const updateMod = await compileShader('updateU', updateU_WGSL);
    const evolveBoundaryMod = await compileShader('evolveBoundary', evolveBoundaryWGSL);
    const jacobiSmoothMod = await compileShader('jacobiSmooth', jacobiSmoothWGSL);
    const computeRhoMod = await compileShader('computeRho', computeRhoWGSL);
    const computeResidualMod = await compileShader('computeResidual', computeResidualWGSL);
    const restrictMod = await compileShader('restrict', restrictWGSL);
    const coarseSmoothMod = await compileShader('coarseSmooth', coarseSmoothWGSL);
    const prolongCorrectMod = await compileShader('prolongCorrect', prolongCorrectWGSL);
    const reduceEnergyMod = await compileShader('reduceEnergy', reduceEnergyWGSL);
    const finalizeEnergyMod = await compileShader('finalizeEnergy', finalizeEnergyWGSL);
    const accumNormsMod = await compileShader('accumNorms', accumNormsWGSL);
    const decodeNormsMod = await compileShader('decodeNorms', decodeNormsWGSL);
    if (SNODE) {
      snAccumPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: await compileShader('snodeAccum', snodeAccumWGSL), entryPoint: 'main' } });
      snDecodePL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: await compileShader('snodeDecode', snodeDecodeWGSL), entryPoint: 'main' } });
      snApplyPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: await compileShader('snodeApply', snodeApplyWGSL), entryPoint: 'main' } });
      console.log('s-node ON (USER_SNODE): projection of the l=0 shell mean at every normalisation; frozen-core zeta ' + FCORE_ZETA + ' zval ' + FCORE_ZVAL);
    }
    const normalizeMod = await compileShader('normalize', normalizeWGSL);
    const extractMod = await compileShader('extract', extractWGSL);
    const computeRhoSelfMod = await compileShader('computeRhoSelf', computeRhoSelfWGSL);
    const subtractPselfMod = await compileShader('subtractPself', subtractPselfWGSL);
    // Nuclear dynamics + GPU init shaders
    const gradPtotalMod = await compileShader('gradPtotal', gradPtotal_WGSL);
    const recomputeK_Mod = await compileShader('recomputeK', recomputeK_WGSL);
    const gpuInitAccumMod = await compileShader('gpuInitAccum', gpuInitAccumWGSL);
    const gpuInitFinalMod = await compileShader('gpuInitFinal', gpuInitFinalWGSL);
    // LOBPCG shaders
    const applyH_Mod = await compileShader('applyH', applyH_WGSL);
    const lobpcgResidualMod = await compileShader('lobpcgResidual', lobpcgResidualWGSL);
    const lobpcgInnerMod = await compileShader('lobpcgInner', lobpcgInnerWGSL);
    const lobpcgFinalizeMod = await compileShader('lobpcgFinalize', lobpcgFinalizeWGSL);
    const lobpcgUpdateMod = await compileShader('lobpcgUpdate', lobpcgUpdateWGSL);
    const chebyshevStepMod = await compileShader('chebyshevStep', chebyshevStepWGSL);

    updatePL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: updateMod, entryPoint: 'main' } });
    if (CORE_MASK) {
      const dta = updateU_WGSL.slice(updateU_WGSL.indexOf('fn distToAtom'), updateU_WGSL.indexOf('fn isInsideRc'));
      const cmW = `${paramStructWGSL}\n${atomStructWGSL}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read_write> coreMask: array<u32>;
${dta}
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = cellIdx(gid); if (c >= p.S * p.S * p.S) { return; }
  let ck = c % p.S; let cj = (c / p.S) % p.S; let ci = c / (p.S * p.S);
  var m: u32 = 0u;
  ${CORE_ARR}
  for (var t: u32 = 0u; t < ${CORE_LIST.length}u; t++) {
    let nrc = coreIdx[t];
    if (atoms[nrc].rc > 0.0 && atoms[nrc].Z_nuc > 0.0 && distToAtom(ci, cj, ck, nrc) < atoms[nrc].rc) { m = 1u; break; }
  }
  coreMask[c] = m;
}`;
      coreMaskPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: await compileShader('coreMask', cmW), entryPoint: 'main' } });
      coreMaskBG = device.createBindGroup({ layout: coreMaskPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: atomBuf } }, { binding: 2, resource: { buffer: coreMaskBuf } } ] });
      updateCoreMask();
      console.log('core mask built: ' + CORE_LIST.length + ' cores');
    }
    evolveBoundaryPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: evolveBoundaryMod, entryPoint: 'main' } });
    try {
      localStorage.setItem('__bufstate', 'entered:' + (window.USER_FREE_WINDOW ? JSON.stringify(window.USER_FREE_WINDOW) : 'NO_WINDOW'));
    } catch (e) {}
    if (window.USER_FREE_WINDOW) {
      const restoreOuterMod = await compileShader('restoreOuterLabels', restoreOuterLabelsWGSL);
      restoreOuterPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: restoreOuterMod, entryPoint: 'main' } });
      try { localStorage.setItem('__bufstate', 'PL_OK'); } catch (e) {}
    }
    // fixBoundaryU no longer needed (U stays continuous, normalization handles ∫U²=Z_eff)
    // const fixBoundaryUMod = await compileShader('fixBoundaryU', fixBoundaryU_WGSL);
    // fixBoundaryUPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: fixBoundaryUMod, entryPoint: 'main' } });
    computeRhoSelfPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: computeRhoSelfMod, entryPoint: 'main' } });
    subtractPselfPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: subtractPselfMod, entryPoint: 'main' } });
    if (USE_DIRECT_POTHER) {
      const computeRhoOtherMod = await compileShader('computeRhoOther', computeRhoOtherWGSL);
      const copyPotherForLabelMod = await compileShader('copyPotherForLabel', copyPotherForLabelWGSL);
      const initPdirectMod = await compileShader('initPdirect', initPdirectWGSL);
      computeRhoOtherPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: computeRhoOtherMod, entryPoint: 'main' } });
      copyPotherForLabelPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: copyPotherForLabelMod, entryPoint: 'main' } });
      initPdirectPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: initPdirectMod, entryPoint: 'main' } });
      { const bndWGSL = initPdirectWGSL.replace('let i = cell / (NF * NF);', 'let i = cell / (NF * NF);\n  if (i > 0u && j > 0u && k > 0u && i < p.NN && j < p.NN && k < p.NN) { return; }').replace('Pother[id] += val;', 'Pother[id] += 0.0 * val;');
        if (bndWGSL === initPdirectWGSL) throw new Error('initPdirectBnd: shader patch did not apply');
        initPdirectBndPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: await compileShader('initPdirectBnd', bndWGSL), entryPoint: 'main' } }); }
      const relaxPdirectMod = await compileShader('relaxPdirect', relaxPdirectWGSL);
      relaxPdirectPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: relaxPdirectMod, entryPoint: 'main' } });
    }
    if (USE_LOCAL_POT) {
      const relaxPdirectMod = await compileShader('relaxPdirect', relaxPdirectWGSL);
      relaxPdirectPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: relaxPdirectMod, entryPoint: 'main' } });
      const initPtotalMod = await compileShader('initPtotal', initPtotalWGSL);
      initPtotalPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: initPtotalMod, entryPoint: 'main' } });
      if (LOCAL_SELF) {
        for (const [nm, src] of [['rho', localBoxRhoWGSL], ['wall', localBoxWallWGSL], ['relax', localBoxRelaxWGSL], ['scatter', localScatterWGSL]]) {
          const mod = await compileShader('localBox_' + nm, src);
          LOC.PL[nm] = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
        }
      }
    }
    jacobiSmoothPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: jacobiSmoothMod, entryPoint: 'main' } });
    computeRhoPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: computeRhoMod, entryPoint: 'main' } });
    computeResidualPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: computeResidualMod, entryPoint: 'main' } });
    restrictPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: restrictMod, entryPoint: 'main' } });
    coarseSmoothPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: coarseSmoothMod, entryPoint: 'main' } });
    prolongCorrectPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: prolongCorrectMod, entryPoint: 'main' } });
    reduceEnergyPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: reduceEnergyMod, entryPoint: 'main' } });
    finalizeEnergyPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: finalizeEnergyMod, entryPoint: 'main' } });
    accumNormsPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: accumNormsMod, entryPoint: 'main' } });
    decodeNormsPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: decodeNormsMod, entryPoint: 'main' } });
    normalizePL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: normalizeMod, entryPoint: 'main' } });
    extractPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: extractMod, entryPoint: 'main' } });
    gpuInitAccumPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: gpuInitAccumMod, entryPoint: 'main' } });
    gpuInitFinalPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: gpuInitFinalMod, entryPoint: 'main' } });
    // Nuclear dynamics pipelines
    gradPtotalPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: gradPtotalMod, entryPoint: 'main' } });
    const volForceMod = await compileShader('volForce', volForce_WGSL);
    volForcePL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: volForceMod, entryPoint: 'main' } });
    recomputeK_PL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: recomputeK_Mod, entryPoint: 'main' } });
    // LOBPCG pipelines
    applyH_PL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: applyH_Mod, entryPoint: 'main' } });
    lobpcgResidualPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: lobpcgResidualMod, entryPoint: 'main' } });
    lobpcgInnerPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: lobpcgInnerMod, entryPoint: 'main' } });
    lobpcgFinalizePL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: lobpcgFinalizeMod, entryPoint: 'main' } });
    lobpcgUpdatePL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: lobpcgUpdateMod, entryPoint: 'main' } });
    chebyshevStepPL = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: chebyshevStepMod, entryPoint: 'main' } });

    for (let c = 0; c < 2; c++) {
      const n = 1 - c;
      // U update: label-based Neumann BC
      updateBG[c] = device.createBindGroup({ layout: updatePL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: K_buf } },
        { binding: 2, resource: { buffer: U_buf[c] } },
        { binding: 3, resource: { buffer: labelBuf } },
        { binding: 4, resource: { buffer: PotherBuf } },
        { binding: 5, resource: { buffer: U_buf[n] } },
        { binding: 6, resource: { buffer: atomBuf } },
      ].concat(CORE_MASK ? [{ binding: 7, resource: { buffer: coreMaskBuf } }] : [])});
      // Chebyshev step: same stencil as updateU + Uprev + chebParams
      chebyshevStepBG[c] = device.createBindGroup({ layout: chebyshevStepPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: K_buf } },
        { binding: 2, resource: { buffer: U_buf[c] } },
        { binding: 3, resource: { buffer: labelBuf } },
        { binding: 4, resource: { buffer: PotherBuf } },
        { binding: 5, resource: { buffer: U_buf[n] } },
        { binding: 6, resource: { buffer: atomBuf } },
        { binding: 7, resource: { buffer: U_prev_buf } },
        { binding: 8, resource: { buffer: chebParamsBuf } },
      ]});
      reduceEnergyBG[c] = device.createBindGroup({ layout: reduceEnergyPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: U_buf[c] } },
        { binding: 2, resource: { buffer: PotherBuf } },
        { binding: 3, resource: { buffer: K_buf } },
        { binding: 4, resource: { buffer: partialsBuf } },
        { binding: 5, resource: { buffer: labelBuf } },
        { binding: 6, resource: { buffer: atomBuf } },
      ]});
      if (SNODE) {
        snAccumBG[c] = device.createBindGroup({ layout: snAccumPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: U_buf[c] } },
          { binding: 2, resource: { buffer: labelBuf } }, { binding: 3, resource: { buffer: atomBuf } },
          { binding: 4, resource: { buffer: snAtomicBuf } } ]});
        snApplyBG[c] = device.createBindGroup({ layout: snApplyPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: U_buf[c] } },
          { binding: 2, resource: { buffer: labelBuf } }, { binding: 3, resource: { buffer: atomBuf } },
          { binding: 4, resource: { buffer: snFloatBuf } } ]});
      }
      accumNormsBG[c] = device.createBindGroup({ layout: accumNormsPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: U_buf[c] } },
        { binding: 2, resource: { buffer: labelBuf } },
        { binding: 3, resource: { buffer: normAtomicBuf } },
      ]});
      normalizeBG[c] = device.createBindGroup({ layout: normalizePL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: U_buf[c] } },
        { binding: 2, resource: { buffer: normFloatBuf } },
        { binding: 3, resource: { buffer: labelBuf } },
        { binding: 4, resource: { buffer: atomBuf } },
      ]});
      extractBG[c] = device.createBindGroup({ layout: extractPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: U_buf[c] } },
        { binding: 2, resource: { buffer: labelBuf } },
        { binding: 3, resource: { buffer: K_buf } },
        { binding: 4, resource: { buffer: sliceBuf } },
        { binding: 5, resource: { buffer: atomBuf } },
      ]});
      // Multigrid bind groups (per cur for U dependency)
      computeRhoBG[c] = device.createBindGroup({ layout: computeRhoPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: U_buf[c] } },
        { binding: 2, resource: { buffer: rhoTotalBuf } },
      ]});
    }
    // Boundary evolution: labelBuf -> label2Buf, indexed by U cur
    for (let u = 0; u < 2; u++) {
      evolveBoundaryBG[u] = device.createBindGroup({ layout: evolveBoundaryPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: labelBuf } },
        { binding: 2, resource: { buffer: label2Buf } },
        { binding: 3, resource: { buffer: U_buf[u] } },
        { binding: 4, resource: { buffer: W_buf } },
        { binding: 5, resource: { buffer: atomBuf } },
      ]});
      // fixBoundaryU no longer needed — U stays continuous, normalization handles ∫U²=Z_eff
    }
    if (restoreOuterPL) {
      const fw = window.USER_FREE_WINDOW;
      const wa = new Uint32Array([fw.lo | 0, fw.hi | 0, 0, 0]);
      device.queue.writeBuffer(winBuf, 0, wa);
      restoreOuterBG = device.createBindGroup({ layout: restoreOuterPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: labelInitBuf } },
        { binding: 2, resource: { buffer: labelBuf } },
        { binding: 3, resource: { buffer: winBuf } },
      ]});
      console.log('Buffer domains: partition free for cells i in [' + fw.lo + ', ' + fw.hi + '], pinned outside');
      try { localStorage.setItem('__bufstate', 'BG_OK lo=' + fw.lo + ' hi=' + fw.hi); } catch (e) {}
    }
    // Residual (cur-independent now — single field P)
    residualBG[0] = device.createBindGroup({ layout: computeResidualPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: P_buf[0] } },
      { binding: 2, resource: { buffer: residualBuf } },
      { binding: 3, resource: { buffer: rhoTotalBuf } },
    ]});
    // Jacobi fine-grid smoother: 2 directions (no U dependency)
    jacobiFineBG[0] = device.createBindGroup({ layout: jacobiSmoothPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: P_buf[0] } },
      { binding: 2, resource: { buffer: P_buf[1] } },
      { binding: 3, resource: { buffer: rhoTotalBuf } },
    ]});
    jacobiFineBG[1] = device.createBindGroup({ layout: jacobiSmoothPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: P_buf[1] } },
      { binding: 2, resource: { buffer: P_buf[0] } },
      { binding: 3, resource: { buffer: rhoTotalBuf } },
    ]});
    // Prolongation always corrects P_buf[0]
    prolongCorrectBG = device.createBindGroup({ layout: prolongCorrectPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: Pc_buf[0] } },
      { binding: 2, resource: { buffer: P_buf[0] } },
    ]});
    // Restriction and coarse solve (cur-independent)
    restrictBG = device.createBindGroup({ layout: restrictPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: residualBuf } },
      { binding: 2, resource: { buffer: coarseRhsBuf } },
    ]});
    for (let dir = 0; dir < 2; dir++) {
      coarseSmoothBG[dir] = device.createBindGroup({ layout: coarseSmoothPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: Pc_buf[dir] } },
        { binding: 2, resource: { buffer: Pc_buf[1 - dir] } },
        { binding: 3, resource: { buffer: coarseRhsBuf } },
      ]});
    }

    finalizeEnergyBG = device.createBindGroup({ layout: finalizeEnergyPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: partialsBuf } },
      { binding: 1, resource: { buffer: sumsBuf } },
      { binding: 2, resource: { buffer: numWGBuf } },
    ]});
    if (SNODE) snDecodeBG = device.createBindGroup({ layout: snDecodePL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: snAtomicBuf } }, { binding: 1, resource: { buffer: snFloatBuf } } ]});
    decodeNormsBG = device.createBindGroup({ layout: decodeNormsPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: normAtomicBuf } },
      { binding: 1, resource: { buffer: normFloatBuf } },
    ]});
    gpuInitAccumBG = device.createBindGroup({ layout: gpuInitAccumPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: atomBuf } },
      { binding: 2, resource: { buffer: K_buf } },
      { binding: 3, resource: { buffer: bestR2Buf } },
      { binding: 4, resource: { buffer: labelBuf } },
      { binding: 5, resource: { buffer: initRangeBuf } },
    ]});
    gpuInitFinalBG = device.createBindGroup({ layout: gpuInitFinalPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: bestR2Buf } },
      { binding: 2, resource: { buffer: U_buf[0] } },
    ]});

    // Now run GPU init (must be after gpuInitBG is created)
    await uploadInitialData();

    // Per-domain self-potential bind groups (only if SIC enabled)
    if (SIC_INTERVAL < 999999) {
      for (let m = 0; m < NELEC; m++) {
        computeRhoSelfBG[m] = [];
        for (let c = 0; c < 2; c++) {
          computeRhoSelfBG[m][c] = device.createBindGroup({ layout: computeRhoSelfPL.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: U_buf[c] } },
            { binding: 2, resource: { buffer: residualBuf } },
            { binding: 3, resource: { buffer: labelBuf } },
            { binding: 4, resource: { buffer: domainBufs[m] } },
          ]});
        }
        subtractPselfBG[m] = device.createBindGroup({ layout: subtractPselfPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: sicBuf } },
          { binding: 2, resource: { buffer: PotherBuf } },
          { binding: 3, resource: { buffer: labelBuf } },
          { binding: 4, resource: { buffer: domainBufs[m] } },
        ]});
      }
    }
    // Jacobi for self-potential: sicBuf <-> PselfScratchBuf (NOT P_buf[1] — that's V-cycle scratch)
    jacobiSelfBG[0] = device.createBindGroup({ layout: jacobiSmoothPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: sicBuf } },
      { binding: 2, resource: { buffer: PselfScratchBuf } },
      { binding: 3, resource: { buffer: residualBuf } },
    ]});
    jacobiSelfBG[1] = device.createBindGroup({ layout: jacobiSmoothPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: PselfScratchBuf } },
      { binding: 2, resource: { buffer: sicBuf } },
      { binding: 3, resource: { buffer: residualBuf } },
    ]});
    // SIC V-cycle bind groups: residual, restrict, prolong for self-potential solve
    sicResidualBG = device.createBindGroup({ layout: computeResidualPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: sicBuf } },
      { binding: 2, resource: { buffer: sicResidualBuf } },
      { binding: 3, resource: { buffer: residualBuf } },  // rhoSelf stored here by computeRhoSelf
    ]});
    sicRestrictBG = device.createBindGroup({ layout: restrictPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: sicResidualBuf } },
      { binding: 2, resource: { buffer: coarseRhsBuf } },
    ]});
    sicProlongBG = device.createBindGroup({ layout: prolongCorrectPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: Pc_buf[0] } },
      { binding: 2, resource: { buffer: sicBuf } },
    ]});

    // Direct Pother bind groups (per-electron Poisson, no SIC)
    if (USE_DIRECT_POTHER) {
      for (let m = 0; m < NELEC; m++) {
        // computeRhoOther: same layout as computeRhoSelf (params, U, rhoOut, label, domIdx)
        computeRhoOtherBG[m] = [];
        for (let c = 0; c < 2; c++) {
          computeRhoOtherBG[m][c] = device.createBindGroup({ layout: computeRhoOtherPL.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: U_buf[c] } },
            { binding: 2, resource: { buffer: rhoTotalBuf } },  // reuse as rhoOther output
            { binding: 3, resource: { buffer: labelBuf } },
            { binding: 4, resource: { buffer: domainBufs[m] } },
            { binding: 5, resource: { buffer: domGroupBuf } },
          ]});
        }
        // Jacobi: P_direct[m] <-> P_directScratch, sourced from rhoTotalBuf
        jacobiDirectBG[m] = [
          device.createBindGroup({ layout: jacobiSmoothPL.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: P_directBuf[m] } },
            { binding: 2, resource: { buffer: P_directScratchBuf[m] } },
            { binding: 3, resource: { buffer: rhoTotalBuf } },
          ]}),
          device.createBindGroup({ layout: jacobiSmoothPL.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: P_directScratchBuf[m] } },
            { binding: 2, resource: { buffer: P_directBuf[m] } },
            { binding: 3, resource: { buffer: rhoTotalBuf } },
          ]}),
        ];
        // Same buffers, same ping-pong, but this pipeline's OWN auto layout (see above).
        relaxDirectBG[m] = [
          device.createBindGroup({ layout: relaxPdirectPL.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: P_directBuf[m] } },
            { binding: 2, resource: { buffer: P_directScratchBuf[m] } },
            { binding: 3, resource: { buffer: rhoTotalBuf } },
          ]}),
          device.createBindGroup({ layout: relaxPdirectPL.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: paramsBuf } },
            { binding: 1, resource: { buffer: P_directScratchBuf[m] } },
            { binding: 2, resource: { buffer: P_directBuf[m] } },
            { binding: 3, resource: { buffer: rhoTotalBuf } },
          ]}),
        ];
        // copyPotherForLabel: same layout as subtractPself (params, Psrc, Pother, label, domIdx)
        copyPotherForLabelBG[m] = device.createBindGroup({ layout: copyPotherForLabelPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: P_directBuf[m] } },
          { binding: 2, resource: { buffer: PotherBuf } },
          { binding: 3, resource: { buffer: labelBuf } },
          { binding: 4, resource: { buffer: domainBufs[m] } },
        ]});
        // initPdirect: compute P_direct[m] = sum_{n!=m} 0.5/r on GPU
        initPdirectBG[m] = device.createBindGroup({ layout: initPdirectPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: atomBuf } },
          { binding: 2, resource: { buffer: P_directBuf[m] } },
          { binding: 3, resource: { buffer: PotherBuf } },
          { binding: 4, resource: { buffer: domainBufs[m] } },
        ]});
        if (initPdirectBndPL) for (const pb of [P_directBuf[m], P_directScratchBuf[m]]) (initPdirectBndBG[m] = initPdirectBndBG[m] || []).push(device.createBindGroup({ layout: initPdirectBndPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: atomBuf } },
          { binding: 2, resource: { buffer: pb } },
          { binding: 3, resource: { buffer: PotherBuf } },
          { binding: 4, resource: { buffer: domainBufs[m] } },
        ]}));
      }
    }

    // 2026-12-07 direct-path V-cycle (?mg=1): pipelines per level, shared level buffers, per-domain fine bind groups
    if (USE_DIRECT_POTHER && window.USER_POT_MG && !MGD) {
      const mk = (name, code) => {
        const mod = device.createShaderModule({ code });
        mod.getCompilationInfo().then(ci => { for (const msg of ci.messages) if (msg.type === 'error') console.error('MG shader ' + name + ': ' + msg.message + ' (line ' + msg.lineNum + ')'); });
        return device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
      };
      const NL = MG_LEVELS.length, A = MG_LEVELS.map((_, l) => mgLvl(l));
      const buf = (n) => device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const PL = { resid0: mk('resid0', mgResid0WGSL), prol0: mk('prol0', mgProlong0WGSL(A[1])), resid: [], smooth: [], restr: [], prol: [] };
      const B = { U: [], F: [], R: [] };
      for (let l = 1; l < NL; l++) {
        const n3 = A[l].S * A[l].S * A[l].S;
        B.U[l] = [buf(n3), buf(n3)]; B.F[l] = buf(n3); B.R[l] = buf(n3);
        PL.smooth[l] = mk('smooth' + l, mgSmoothWGSL(A[l]));
        PL.resid[l] = mk('resid' + l, mgResidWGSL(A[l]));
        PL.restr[l] = mk('restr' + l, mgRestrictWGSL(A[l - 1], A[l]));      // level l-1 -> l
        if (l < NL - 1) PL.prol[l] = mk('prol' + l, mgProlongWGSL(A[l], A[l + 1]));   // level l+1 -> l
      }
      const bg = (pl, bufs) => device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
      const G = { resid0: [], prol0: [], restr: [], smooth: [], resid: [], prol: [] };
      for (let m = 0; m < NELEC; m++) {
        G.resid0[m] = bg(PL.resid0, [paramsBuf, P_directBuf[m], rhoTotalBuf, residualBuf]);
        G.prol0[m] = bg(PL.prol0, [paramsBuf, B.U[1][0], P_directBuf[m]]);
      }
      for (let l = 1; l < NL; l++) {
        G.restr[l] = bg(PL.restr[l], [l === 1 ? residualBuf : B.R[l - 1], B.F[l]]);
        G.smooth[l] = [bg(PL.smooth[l], [B.U[l][0], B.U[l][1], B.F[l]]), bg(PL.smooth[l], [B.U[l][1], B.U[l][0], B.F[l]])];
        G.resid[l] = bg(PL.resid[l], [B.U[l][0], B.F[l], B.R[l]]);
        if (l < NL - 1) G.prol[l] = bg(PL.prol[l], [B.U[l + 1][0], B.U[l][0]]);
      }
      const ce = device.createCommandEncoder();
      for (let l = 1; l < NL; l++) { ce.clearBuffer(B.U[l][0]); ce.clearBuffer(B.U[l][1]); }
      device.queue.submit([ce.finish()]);
      MGD = { PL, B, G, A, NL };
      console.log('MG direct potentials: levels ' + MG_LEVELS.join('/') + ', pre ' + (window.USER_MG_PRE ?? 2) + ' post ' + (window.USER_MG_POST ?? 2) + ' cycles ' + (window.USER_MG_CYC ?? 1));
    }

    // Initialize P_direct buffers with 0.5/r on GPU (replaces CPU triple loop that blocked main thread)
    if (USE_DIRECT_POTHER && N_ELECTRONS > 1) {
      const clrEnc2 = device.createCommandEncoder();
      clrEnc2.clearBuffer(PotherBuf);
      device.queue.submit([clrEnc2.finish()]);
      for (let m = 0; m < NELEC; m++) {
        if (Z[m] === 0) continue;
        const initEnc = device.createCommandEncoder();
        const cp = initEnc.beginComputePass();
        cp.setPipeline(initPdirectPL);
        cp.setBindGroup(0, initPdirectBG[m]);
        dispatchLinear(cp, S3);   // FULL grid: the boundary needs the monopole tail too
        cp.end();
        // Seed this electron's ping-pong scratch from its P_direct, ONCE. The smoother
        // alternates between the two buffers, so both need the monopole boundary; the
        // scratch was previously created and never written, and its zero boundary was
        // imposed on every odd sweep. One copy at init, not per step.
        initEnc.copyBufferToBuffer(P_directBuf[m], 0, P_directScratchBuf[m], 0, S3 * 4);
        device.queue.submit([initEnc.finish()]);
      }
      await device.queue.onSubmittedWorkDone();
      console.log("Direct Pother: GPU-initialized P_direct + PotherBuf with 0.5/r, NELEC=" + NELEC);
    }
    if (USE_LOCAL_POT && N_ELECTRONS > 1) {
      for (let c = 0; c < 2; c++)
        relaxTotalBG[c] = device.createBindGroup({ layout: relaxPdirectPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: P_buf[c] } },
          { binding: 2, resource: { buffer: P_buf[1 - c] } },
          { binding: 3, resource: { buffer: rhoTotalBuf } },
        ]});
      // Seed P_total (both ping-pong buffers, walls included). Called here AND from every state (re)initialisation,
      // which clears P_buf[0]: the first version seeded only here, initState then zeroed it, and the walls were 0
      // again -- V_ee 8.82 against an independent 13.23 on CH4 (2026-11-14).
      const seedBG = device.createBindGroup({ layout: initPtotalPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: atomBuf } },
        { binding: 2, resource: { buffer: P_buf[0] } },
        { binding: 3, resource: { buffer: P_buf[1] } },
      ]});
      localSeedP = () => {
        const ie = device.createCommandEncoder();
        const cp = ie.beginComputePass();
        cp.setPipeline(initPtotalPL); cp.setBindGroup(0, seedBG); dispatchLinear(cp, S3); cp.end();
        ie.copyBufferToBuffer(P_buf[0], 0, PotherBuf, 0, S3 * 4);
        device.queue.submit([ie.finish()]);
      };
      localSeedP();
      await device.queue.onSubmittedWorkDone();
      console.log('LOCAL pot: P_total seeded with 0.5*sum Z/r over the full grid; self ' + (LOCAL_SELF ? 'local boxes' : 'NOT removed (step-1 test)'));
    }
    if (WEAK) await setupWeak(compileShader);

    // Nuclear dynamics bind groups
    // gradPtotal: direct Coulomb force from U² density on nuclei
    for (let c = 0; c < 2; c++) {
      // Bind to correct potential buffer:
      // NELEC ≤ 5: PotherBuf (direct per-electron Poisson)
      // NELEC > 5: P_buf[0] (total Poisson from multigrid)
      // HF uses U_buf; gradP uses P_buf (multigrid) or PotherBuf (direct)
      const forceBuf = USE_GRADP_FORCE ? (USE_DIRECT_POTHER ? PotherBuf : P_buf[0]) : U_buf[c];
      gradPtotalBG[c] = device.createBindGroup({ layout: gradPtotalPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: forceBuf } },
        { binding: 2, resource: { buffer: forceSumsBuf } },
        { binding: 3, resource: { buffer: atomBuf } },
      ]});
      // volume force reads the DENSITY (U), never the potential
      volForceBG[c] = device.createBindGroup({ layout: volForcePL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: U_buf[c] } },
        { binding: 2, resource: { buffer: forceSumsBuf } },
        { binding: 3, resource: { buffer: atomBuf } },
      ]});
    }
    // recomputeK
    recomputeK_BG = device.createBindGroup({ layout: recomputeK_PL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: K_buf } },
      { binding: 2, resource: { buffer: atomBuf } },
    ]});

    // LOBPCG bind groups — applyH has same layout as updateU (K, U_in, label, P, HU_out, atoms)
    // We need 3 variants: applyH to X (U_buf[cur]), to W, and to P
    function makeApplyH_BG(inBuf, outBuf) {
      return device.createBindGroup({ layout: applyH_PL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: K_buf } },
        { binding: 2, resource: { buffer: inBuf } },
        { binding: 3, resource: { buffer: labelBuf } },
        { binding: 4, resource: { buffer: PotherBuf } },
        { binding: 5, resource: { buffer: outBuf } },
        { binding: 6, resource: { buffer: atomBuf } },
      ]});
    }
    // These will be recreated per cur flip — for now use U_buf[0]
    applyH_BG_X = [makeApplyH_BG(U_buf[0], HX_buf), makeApplyH_BG(U_buf[1], HX_buf)];
    applyH_BG_W = makeApplyH_BG(W_lobpcg_buf, HW_buf);
    applyH_BG_P = makeApplyH_BG(P_lobpcg_buf, HP_buf);

    // Ensure domainBufs exist for LOBPCG (need one per domain)
    for (let m = 0; m < NELEC; m++) {
      if (!domainBufs[m]) {
        domainBufs[m] = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const _zf = new Float32Array([Z[m]]);
        const _zu = new Uint32Array(_zf.buffer);
        // slot 2 is the shared-SIC group id -- must match the write at the main setup site, or a
        // buffer created here (LOBPCG fallback) would carry group 0 for every domain.
        device.queue.writeBuffer(domainBufs[m], 0, new Uint32Array([m, _zu[0], (window.USER_SPLIT_GROUP && window.USER_SPLIT_GROUP[m] != null) ? window.USER_SPLIT_GROUP[m] : m, 0]));
      }
    }

    // Inner product bind groups: [cur][domain] — cur=0 uses U_buf[0], cur=1 uses U_buf[1]
    {
      const bg0 = [], bg1 = [];
      for (let m = 0; m < NELEC; m++) {
        bg0[m] = device.createBindGroup({ layout: lobpcgInnerPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: U_buf[0] } },
          { binding: 2, resource: { buffer: HX_buf } },
          { binding: 3, resource: { buffer: W_lobpcg_buf } },
          { binding: 4, resource: { buffer: HW_buf } },
          { binding: 5, resource: { buffer: P_lobpcg_buf } },
          { binding: 6, resource: { buffer: HP_buf } },
          { binding: 7, resource: { buffer: lobpcgPartialsBuf } },
          { binding: 8, resource: { buffer: labelBuf } },
          { binding: 9, resource: { buffer: domainBufs[m] } },
        ]});
        bg1[m] = device.createBindGroup({ layout: lobpcgInnerPL.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: U_buf[1] } },
          { binding: 2, resource: { buffer: HX_buf } },
          { binding: 3, resource: { buffer: W_lobpcg_buf } },
          { binding: 4, resource: { buffer: HW_buf } },
          { binding: 5, resource: { buffer: P_lobpcg_buf } },
          { binding: 6, resource: { buffer: HP_buf } },
          { binding: 7, resource: { buffer: lobpcgPartialsBuf } },
          { binding: 8, resource: { buffer: labelBuf } },
          { binding: 9, resource: { buffer: domainBufs[m] } },
        ]});
      }
      lobpcgInnerBG = [bg0, bg1];
    }

    lobpcgFinalizeBG = device.createBindGroup({ layout: lobpcgFinalizePL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: lobpcgPartialsBuf } },
      { binding: 1, resource: { buffer: lobpcgSumsBuf } },
      { binding: 2, resource: { buffer: lobpcgNumWGBuf } },
    ]});

    // Residual bind groups (one per U_buf)
    lobpcgResidualBG = [];
    for (let c = 0; c < 2; c++) {
      lobpcgResidualBG[c] = device.createBindGroup({ layout: lobpcgResidualPL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: U_buf[c] } },
        { binding: 2, resource: { buffer: HX_buf } },
        { binding: 3, resource: { buffer: W_lobpcg_buf } },
        { binding: 4, resource: { buffer: labelBuf } },
        { binding: 5, resource: { buffer: K_buf } },
        { binding: 6, resource: { buffer: PotherBuf } },
        { binding: 7, resource: { buffer: lambdaBuf } },
      ]});
    }

    // Update bind groups (one per U_buf since X is read_write)
    lobpcgUpdateBG = [];
    for (let c = 0; c < 2; c++) {
      lobpcgUpdateBG[c] = device.createBindGroup({ layout: lobpcgUpdatePL.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: U_buf[c] } },
        { binding: 2, resource: { buffer: W_lobpcg_buf } },
        { binding: 3, resource: { buffer: P_lobpcg_buf } },
        { binding: 4, resource: { buffer: labelBuf } },
        { binding: 5, resource: { buffer: coeffBuf } },
      ]});
    }

    console.log("Ready! dispatch(" + WG_UPDATE + ") " + NELEC + " domains + multigrid V-cycle + SIC + dynamics + LOBPCG");
    await startMolPhase();
    gpuReady = true;

  } catch (e) {
    gpuError = e.message || String(e);
    console.error("GPU init failed:", e);
  }
}

// ---------------- WEAK INTERFACE: setup and encoders ----------------
let weak = null;
function weakDispatch(pass, total) {
  const wg = Math.ceil(total / 256);
  if (wg <= 65535) pass.dispatchWorkgroups(wg, 1, NELEC);
  else pass.dispatchWorkgroups(DISPATCH_X, Math.ceil(wg / DISPATCH_X), NELEC);
}
async function setupWeak(compileShader) {
  useCheb = false; useLOBPCG = false;
  const big = NELEC * S3 * 4, st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const mk = () => device.createBuffer({ size: big, usage: st });
  const B = { Uw: [mk(), mk()], W: mk(), Wt: mk(), Pd: mk() };
  const pl = async (name, code) => device.createComputePipelineAsync({ layout: 'auto',
    compute: { module: await compileShader(name, code), entryPoint: 'main' } });
  const P = {
    winit: await pl('weakWinit', weakWinitWGSL()), blur: await pl('weakBlur', weakBlurWGSL()),
    seed: await pl('weakSeed', weakSeedWGSL()), upd: await pl('weakUpdate', weakUpdateWGSL()),
    rho: await pl('weakRhoOther', weakRhoOtherWGSL()), norm: await pl('weakNorm', weakNormWGSL()),
    nrm: await pl('weakNormalize', weakNormalizeWGSL()), asm: await pl('weakAssemble', weakAssembleWGSL()),
    en: await pl('weakEnergy', weakEnergyWGSL()),
  };
  const bg = (pipe, bufs) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
    entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
  const dom = [];
  for (let m = 0; m < NELEC; m++) {
    const d = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(d, 0, new Uint32Array([m, 0, 0, 0])); dom.push(d);
  }
  const G = {
    winit: bg(P.winit, [paramsBuf, labelBuf, B.W]),
    blur: [bg(P.blur, [paramsBuf, B.W, B.Wt]), bg(P.blur, [paramsBuf, B.Wt, B.W])],
    seed: bg(P.seed, [paramsBuf, U_buf[cur], labelBuf, B.Uw[0]]),
    upd: [0, 1].map(c => bg(P.upd, [paramsBuf, B.Uw[c], B.Uw[1 - c], B.W, K_buf, B.Pd, atomBuf])),
    rho: [0, 1].map(c => dom.map(d => bg(P.rho, [paramsBuf, B.Uw[c], B.W, rhoTotalBuf, d, atomBuf]))),
    norm: [0, 1].map(c => bg(P.norm, [paramsBuf, B.Uw[c], B.W, normAtomicBuf])),
    nrm: [0, 1].map(c => bg(P.nrm, [paramsBuf, B.Uw[c], normFloatBuf, atomBuf])),
    asm: [0, 1].map(c => bg(P.asm, [paramsBuf, B.Uw[c], labelBuf, U_buf[c]])),
    en: [0, 1].map(c => bg(P.en, [paramsBuf, B.Uw[c], B.W, K_buf, B.Pd, partialsBuf])),
  };
  weak = { B, P, G };
  // seed: u_m = U where label == m (zero elsewhere), both ping-pong copies; weights from the labels
  const enc = device.createCommandEncoder();
  let cp = enc.beginComputePass(); cp.setPipeline(P.seed); cp.setBindGroup(0, G.seed); weakDispatch(cp, S3); cp.end();
  enc.copyBufferToBuffer(B.Uw[0], 0, B.Uw[1], 0, big);
  encodeWeakW(enc);
  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
  weak.cur0 = cur;
  console.log('WEAK interface set up: ' + NELEC + ' electron fields, ' + (5 * big / 1048576).toFixed(0) + ' MB');
}
function encodeWeakW(enc) {
  let cp = enc.beginComputePass(); cp.setPipeline(weak.P.winit); cp.setBindGroup(0, weak.G.winit); weakDispatch(cp, S3); cp.end();
  for (let q = 0; q < WEAK_W; q++) {
    cp = enc.beginComputePass(); cp.setPipeline(weak.P.blur); cp.setBindGroup(0, weak.G.blur[q % 2]); weakDispatch(cp, S3); cp.end();
  }
  if (WEAK_W % 2 === 1) enc.copyBufferToBuffer(weak.B.Wt, 0, weak.B.W, 0, NELEC * S3 * 4);
}

// Read the labels, build one box per self group (bounding box of its cells + LOCAL_MARGIN, clipped to the grid),
// allocate the packed buffers, seed P_self over every box cell by the direct sum (faceOnly 0), keep it warm after.
async function layoutLocalBoxes() {
  const bs = S3 * 4;
  const rb = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let e = device.createCommandEncoder(); e.copyBufferToBuffer(labelBuf, 0, rb, 0, bs); device.queue.submit([e.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const lab = new Uint32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy();
  let Uc = null;
  if (LOCAL_COMPACT) {
    const ru = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    e = device.createCommandEncoder(); e.copyBufferToBuffer(U_buf[cur], 0, ru, 0, bs); device.queue.submit([e.finish()]);
    await ru.mapAsync(GPUMapMode.READ); Uc = new Float32Array(ru.getMappedRange().slice(0)); ru.unmap(); ru.destroy();
  }
  const g = window.USER_SPLIT_GROUP;
  const grpOf = n => (g && g[n] !== undefined && g[n] !== null) ? 'g' + g[n] : 'd' + n;
  const keys = [], boxOfKey = {}, members = [];
  for (let n = 0; n < NELEC; n++) {
    if (!(Z[n] > 0)) continue;
    const kk = grpOf(n);
    if (boxOfKey[kk] === undefined) { boxOfKey[kk] = keys.length; keys.push(kk); members.push([]); }
    members[boxOfKey[kk]].push(n);
  }
  const NB = keys.length;
  const lo = Array.from({ length: NB }, () => [S, S, S]), hi = Array.from({ length: NB }, () => [-1, -1, -1]);
  const domBox = new Uint32Array(NELEC).fill(0xffffffff), domFrac = new Float32Array(NELEC);
  for (let b = 0; b < NB; b++) for (const n of members[b]) {
    domBox[n] = b;
    domFrac[n] = (members[b].length === 1 && MULTI_OCC && Z[n] > 1) ? 1 / Z[n] : 1;
  }
  const Qb = new Float64Array(NB), Cb = Array.from({ length: NB }, () => [0, 0, 0]);
  for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) {
    const base = i * S * S + j * S;
    for (let k = 0; k < S; k++) {
      const d = lab[base + k]; if (d >= NELEC) continue;
      const b = domBox[d]; if (b === 0xffffffff) continue;
      if (Uc) { const u2 = Uc[base + k] * Uc[base + k]; Qb[b] += u2; Cb[b][0] += u2 * i; Cb[b][1] += u2 * j; Cb[b][2] += u2 * k;
                if (!(u2 > LOCAL_RHO_CUT) || i === 0 || j === 0 || k === 0 || i >= S - 1 || j >= S - 1 || k >= S - 1) continue; }
      const L = lo[b], H = hi[b];
      if (i < L[0]) L[0] = i; if (j < L[1]) L[1] = j; if (k < L[2]) L[2] = k;
      if (i > H[0]) H[0] = i; if (j > H[1]) H[1] = j; if (k > H[2]) H[2] = k;
    }
  }
  const M = Math.max(2, Math.round(LOCAL_MARGIN / hGrid));
  const tbl = new Uint32Array(NB * 8); let off = 0;
  for (let b = 0; b < NB; b++) {
    if (hi[b][0] < 0) { lo[b] = [1, 1, 1]; hi[b] = [1, 1, 1]; }   // empty group: a 3x3x3 dummy box
    const o = [0, 1, 2].map(q => Math.max(0, lo[b][q] - M)), e2 = [0, 1, 2].map(q => Math.min(S - 1, hi[b][q] + M));
    const nx = e2[0] - o[0] + 1, ny = e2[1] - o[1] + 1, nz = e2[2] - o[2] + 1;
    tbl.set([o[0], o[1], o[2], nx, ny, nz, off, 0], b * 8); off += nx * ny * nz;
  }
  const TOT = off;
  if (TOT * 4 > device.limits.maxStorageBufferBindingSize || TOT * 4 > device.limits.maxBufferSize) {
    const msg = 'LOCAL boxes: ' + TOT + ' cells (' + (TOT * 4 / 1e9).toFixed(2) + ' GB) exceed the GPU buffer limit ' +
                (device.limits.maxStorageBufferBindingSize / 1e9).toFixed(2) + ' GB -- use ?locbox=1 / a larger ?locrhocut';
    console.log('ERROR ' + msg); gpuError = msg; throw new Error(msg);
  }
  LOC.tbl = tbl;
  for (const k of Object.keys(LOC.B)) LOC.B[k].destroy();
  const ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  LOC.B.boxes = device.createBuffer({ size: tbl.byteLength, usage: ST }); device.queue.writeBuffer(LOC.B.boxes, 0, tbl);
  LOC.B.domBox = device.createBuffer({ size: Math.max(16, NELEC * 4), usage: ST }); device.queue.writeBuffer(LOC.B.domBox, 0, domBox);
  LOC.B.domFrac = device.createBuffer({ size: Math.max(16, NELEC * 4), usage: ST }); device.queue.writeBuffer(LOC.B.domFrac, 0, domFrac);
  LOC.B.rho = device.createBuffer({ size: TOT * 4, usage: ST });
  LOC.B.Pa = device.createBuffer({ size: TOT * 4, usage: ST });
  LOC.B.Pb = device.createBuffer({ size: TOT * 4, usage: ST });
  LOC.B.ovf = device.createBuffer({ size: 16, usage: ST });
  LOC.B.ovfRb = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  LOC.B.lbFace = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  LOC.B.lbAll = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  LOC.B.lbChunk = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(LOC.B.lbFace, 0, new Uint32Array([NB, TOT, LOCAL_WSTRIDE, 1, 0, 0, 0, 0]));
  device.queue.writeBuffer(LOC.B.lbAll, 0, new Uint32Array([NB, TOT, LOCAL_WSTRIDE, 0, 0, 0, 0, 0]));
  const BG = (pl, ents) => device.createBindGroup({ layout: LOC.PL[pl].getBindGroupLayout(0),
    entries: ents.map((b, q) => ({ binding: q, resource: { buffer: b } })) });
  LOC.G.rho = [0, 1].map(c => BG('rho', [paramsBuf, LOC.B.boxes, LOC.B.lbFace, U_buf[c], labelBuf, LOC.B.domBox, LOC.B.rho]));
  LOC.G.wallFace = BG('wall', [paramsBuf, LOC.B.boxes, LOC.B.lbFace, LOC.B.rho, LOC.B.Pa, LOC.B.Pb]);
  LOC.G.wallAll = BG('wall', [paramsBuf, LOC.B.boxes, LOC.B.lbAll, LOC.B.rho, LOC.B.Pa, LOC.B.Pb]);
  LOC.G.wallChunk = BG('wall', [paramsBuf, LOC.B.boxes, LOC.B.lbChunk, LOC.B.rho, LOC.B.Pa, LOC.B.Pb]);
  LOC.G.relax = [BG('relax', [paramsBuf, LOC.B.boxes, LOC.B.lbFace, LOC.B.rho, LOC.B.Pa, LOC.B.Pb]),
                 BG('relax', [paramsBuf, LOC.B.boxes, LOC.B.lbFace, LOC.B.rho, LOC.B.Pb, LOC.B.Pa])];
  LOC.G.scatter = BG('scatter', [paramsBuf, LOC.B.boxes, LOC.B.lbFace, P_buf[0], LOC.B.Pa, labelBuf, LOC.B.domBox, LOC.B.domFrac, PotherBuf, LOC.B.ovf]);
  LOC.NB = NB; LOC.TOT = TOT; LOC.built = true; LOC.need = false; LOC.relayouts++;
  // seed: density, then the direct sum at every box cell
  e = device.createCommandEncoder();
  let cp = e.beginComputePass(); cp.setPipeline(LOC.PL.rho); cp.setBindGroup(0, LOC.G.rho[cur]); dispatchLinear(cp, TOT); cp.end();
  // walls by the direct sum, interior from zero, then LOCAL_SEED_SWEEPS box sweeps (a direct sum at every box cell
  // costs box x box / stride^3 -- tens of seconds at h = 0.1 -- so the interior is relaxed instead)
  let qOut = 0, qAll = 0;
  if (Uc) {
    // monopole seed per box about its charge centroid (cell units), Q in electrons of rhoBox (u^2 h^3)
    for (let b = 0; b < NB; b++) {
      const [ox, oy, oz, nx, ny, nz, o0] = tbl.subarray(b * 8, b * 8 + 7), Q = Qb[b] * hGrid * hGrid * hGrid;
      const c = Qb[b] > 0 ? Cb[b].map(v => v / Qb[b]) : [ox + nx / 2, oy + ny / 2, oz + nz / 2];
      const seed = new Float32Array(nx * ny * nz); let t = 0;
      for (let a = 0; a < nx; a++) for (let bb = 0; bb < ny; bb++) for (let cc = 0; cc < nz; cc++) {
        const dx = (ox + a - c[0]) * hGrid, dy = (oy + bb - c[1]) * hGrid, dz = (oz + cc - c[2]) * hGrid;
        seed[t++] = 0.5 * Q / Math.sqrt(dx * dx + dy * dy + dz * dz + 1.0);
      }
      device.queue.writeBuffer(LOC.B.Pa, o0 * 4, seed); device.queue.writeBuffer(LOC.B.Pb, o0 * 4, seed);
    }
    // charge of each domain lying outside its box interior (kept with full P_total): the price of the cut
    for (let id = 0; id < S3; id++) { const d = lab[id]; if (d >= NELEC || domBox[d] === 0xffffffff) continue;
      const u2 = Uc[id] * Uc[id]; qAll += u2; const b = domBox[d], i = Math.floor(id / (S * S)), j = Math.floor(id / S) % S, k = id % S;
      if (!(i > tbl[b*8] && j > tbl[b*8+1] && k > tbl[b*8+2] && i < tbl[b*8] + tbl[b*8+3] - 1 && j < tbl[b*8+1] + tbl[b*8+4] - 1 && k < tbl[b*8+2] + tbl[b*8+5] - 1)) qOut += u2; }
  } else {
    device.queue.writeBuffer(LOC.B.Pa, 0, new Float32Array(TOT)); device.queue.writeBuffer(LOC.B.Pb, 0, new Float32Array(TOT));
  }
  // 2026-12-15: log the box size BEFORE the seed work, and submit the seed sweeps in chunks: on whole chignolin (369 domains,
  // NN 300) one command buffer with the wall sum + 1000 sweeps over all boxes ran past the GPU watchdog -> device lost at step 0.
  console.log('LOCAL boxes layout: ' + NB + ' groups, ' + TOT + ' cells (' + (TOT / S3).toFixed(2) + ' x grid, ' + (TOT * 12 / 1e9).toFixed(2) + ' GB in rho/Pa/Pb)');
  // 2026-12-15: the wall direct sum in ~128 chunks of cells, each its own submit (~0.3 s): one 30-60 s submit froze the screen
  device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone();
  { const tw = performance.now(), NCH = 128, CS = Math.ceil(TOT / NCH);
    for (let b0 = 0; b0 < TOT; b0 += CS) {
      device.queue.writeBuffer(LOC.B.lbChunk, 0, new Uint32Array([NB, Math.min(TOT, b0 + CS), LOCAL_WSTRIDE, 1, b0, 0, 0, 0]));
      e = device.createCommandEncoder(); cp = e.beginComputePass(); cp.setPipeline(LOC.PL.wall); cp.setBindGroup(0, LOC.G.wallChunk);
      dispatchLinear(cp, Math.min(CS, TOT - b0)); cp.end(); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone();
    }
    console.log('LOCAL boxes: wall direct sum done in ' + ((performance.now() - tw) / 1000).toFixed(1) + ' s'); }
  const NSEED = 2 * Math.round((window.USER_LOCAL_SEED_SWEEPS || 1000) / 2);
  const CH = Math.max(2, 2 * Math.round(Math.min(100, 2e9 / Math.max(TOT, 1)) / 2));   // ~2e9 cell-sweeps per submit
  for (let q0 = 0; q0 < NSEED; q0 += CH) {
    e = device.createCommandEncoder();
    for (let q = q0; q < Math.min(NSEED, q0 + CH); q++) {
      cp = e.beginComputePass(); cp.setPipeline(LOC.PL.relax); cp.setBindGroup(0, LOC.G.relax[q % 2]); dispatchLinear(cp, TOT); cp.end();
    }
    device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone();
  }
  console.log('LOCAL boxes #' + LOC.relayouts + ': ' + NB + ' groups, ' + TOT + ' cells (' + (TOT / S3).toFixed(2) + ' x grid), margin ' + M + ' cells, wall stride ' + LOCAL_WSTRIDE +
              (Uc ? ', COMPACT cut ' + LOCAL_RHO_CUT + ' monopole seed, charge outside boxes ' + (qAll > 0 ? qOut / qAll : 0).toExponential(2) : ''));
}

// ---- EXTERNAL POINT CHARGES (2026-12-05): window.USER_EXT_Q = [[gi, gj, gk, q], ...] (grid coordinates, charge in e),
// e.g. the rest of a protein around a cut-out region (cluster model). Their potential, added to K (which holds +Z/r),
// +sum q / sqrt(r^2 + h^2) (softened like the kernels), is computed once on the GPU into EXT.K and added to K_buf
// every time K is rebuilt (addExtK). The charges are NOT entries: they stay out of the dipole, V_KK, forces and dumps.
// V_eK therefore includes the electron-external energy; the external-nuclear energy (constant at fixed geometry) is
// not in E. Positions may lie outside the box.
const EXT = { K: null, PL: null, BG: null, n: 0 };
async function addExtK() {
  const Q = window.USER_EXT_Q; if (!Q || !Q.length) return;
  if (!EXT.K) {
    EXT.n = Q.length;
    EXT.K = device.createBuffer({ size: S3 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const qa = new Float32Array(Q.length * 4); Q.forEach((c, i) => qa.set([c[0], c[1], c[2], c[3]], 4 * i));
    const qb = device.createBuffer({ size: Math.max(16, qa.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(qb, 0, qa);
    const ub = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const accMod = device.createShaderModule({ code: `
struct U { first: u32, count: u32, S: u32, pad: u32, h: f32, p1: f32, p2: f32, p3: f32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ek: array<f32>;
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = cellIdx(gid); let S3 = u.S * u.S * u.S; if (id >= S3) { return; }
  let i = f32(id / (u.S * u.S)); let j = f32((id / u.S) % u.S); let k = f32(id % u.S);
  var v: f32 = 0.0;
  for (var c: u32 = u.first; c < u.first + u.count; c++) {
    let Q = q[c]; let dx = (i - Q.x) * u.h; let dy = (j - Q.y) * u.h; let dz = (k - Q.z) * u.h;
    v += Q.w / sqrt(dx * dx + dy * dy + dz * dz + u.h * u.h);   // K holds +Z/r (attraction): a positive charge attracts
  }
  ek[id] += v;
}` });
    const accPL = device.createComputePipeline({ layout: 'auto', compute: { module: accMod, entryPoint: 'main' } });
    const ub2 = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const accBG = device.createBindGroup({ layout: accPL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: ub2 } }, { binding: 1, resource: { buffer: qb } }, { binding: 2, resource: { buffer: EXT.K } }] });
    { const e0 = device.createCommandEncoder(); e0.clearBuffer(EXT.K); device.queue.submit([e0.finish()]); }
    const CH = 64;
    for (let f = 0; f < Q.length; f += CH) {
      const b = new ArrayBuffer(32); new Uint32Array(b, 0, 4).set([f, Math.min(CH, Q.length - f), S, 0]); new Float32Array(b, 16, 4).set([hGrid, 0, 0, 0]);
      device.queue.writeBuffer(ub2, 0, b);
      const e = device.createCommandEncoder(); const cp = e.beginComputePass(); cp.setPipeline(accPL); cp.setBindGroup(0, accBG);
      dispatchLinear(cp, S3); cp.end(); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone();
    }
    const addMod = device.createShaderModule({ code: `
@group(0) @binding(0) var<storage, read> ek: array<f32>;
@group(0) @binding(1) var<storage, read_write> K: array<f32>;
${cellIdxWGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let id = cellIdx(gid); if (id >= ${S3}u) { return; } K[id] += ek[id]; }` });
    EXT.PL = device.createComputePipeline({ layout: 'auto', compute: { module: addMod, entryPoint: 'main' } });
    EXT.BG = device.createBindGroup({ layout: EXT.PL.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: EXT.K } }, { binding: 1, resource: { buffer: K_buf } }] });
    const qs = Q.reduce((s, c) => s + c[3], 0);
    console.log('EXT charges: ' + Q.length + ' point charges, total ' + qs.toFixed(3) + ' e, potential added to K (V_eK includes the electron-external energy)');
  }
  const e = device.createCommandEncoder(); const cp = e.beginComputePass(); cp.setPipeline(EXT.PL); cp.setBindGroup(0, EXT.BG);
  dispatchLinear(cp, S3); cp.end(); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone();
}

// PRECONDITIONED DENSITY UPDATE (2026-12-06, window.USER_PC = K, ?pc=K; use with a larger ?dv).
// The explicit step dt = dv h^2 is capped near dv = 1/6 by the KINETIC term alone: the checkerboard mode is multiplied by
// 1 - 6 dv, which turns negative above 1/6 (sign flips cell to cell; labels and walls break). The potential is
// irrelevant (dt |V| ~ 0.02). Preconditioned step, per domain m:
//     psi <- psi - M^{-1} dt (H - sigma_m) psi,     M = 1 + dt T = 1 + a L   (a = HD_C = 0.5 dv, L = graph Laplacian
// over same-label, non-excluded neighbours: the Neumann walls of the solver). Every mode then gets a positive factor
// 1/(1 + dt lambda_T) at the high end, for any dv. The SHIFT sigma_m keeps the fixed point exact: (H - sigma)psi = 0 is
// the eigenproblem of H whatever M is (without it the iteration would converge to H x = mu M x instead). sigma_m is
// driven by the norm growth between normalisations, sigma += -GAMMA ln(N/Z) / (2 I dt), so at convergence (no growth)
// sigma_m = eps_m. M^{-1} by K Chebyshev sweeps on the known spectrum [1, 1 + 12 a] (rate ~0.45 per sweep at dv = 1);
// plain Jacobi was rejected: it converges worst exactly on the checkerboard mode and a few sweeps are unstable at dv = 1.
// Standard update path only (not WEAK, Chebyshev-ITP, LOBPCG); the explicit update still runs first and supplies -dt H psi.
const PC_K = Math.max(0, (window.USER_PC | 0));
const PC_GAMMA = window.USER_PC_GAMMA !== undefined ? window.USER_PC_GAMMA : 0.5;
let PC = null, pcSinceNorm = 0, pcFrameStart = true;
function buildPC() {
  if (WEAK || useCheb) console.warn('PC: ?pc is IGNORED on the ' + (WEAK ? 'WEAK' : 'Chebyshev-ITP') + ' path -- the bare update runs at dv ' + dv);
  const A = HD_C, TH = 1 + 6 * A, DL = 6 * A;               // spectrum of M in [1, 1 + 12 A]: centre TH, half-width DL
  const ST = GPUBufferUsage.STORAGE, bsz = S3 * 4;
  const mk = () => device.createBuffer({ size: bsz, usage: ST });
  const B = { b: mk(), x: [mk(), mk()], d: [mk(), mk()], mask: device.createBuffer({ size: bsz, usage: ST }),
    sigma: device.createBuffer({ size: MAX_ATOMS * 4, usage: ST | GPUBufferUsage.COPY_DST }),
    istep: device.createBuffer({ size: 16, usage: ST | GPUBufferUsage.COPY_DST }),
    iconst: device.createBuffer({ size: 4 * (NORM_INTERVAL + 2), usage: ST | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }) };
  device.queue.writeBuffer(B.iconst, 0, new Float32Array(Array.from({ length: NORM_INTERVAL + 2 }, (_, i) => i)));
  const s0 = window.USER_PC_SIGMA0 !== undefined ? window.USER_PC_SIGMA0 : -0.5;
  device.queue.writeBuffer(B.sigma, 0, new Float32Array(MAX_ATOMS).fill(s0));
  const rcFns = updateU_WGSL.slice(updateU_WGSL.indexOf('fn distToAtom'), updateU_WGSL.indexOf('fn isInsideAnalytical'));
  const head = (b) => `${paramStructWGSL}\n${atomStructWGSL}\n@group(0) @binding(0) var<uniform> p: P;\n${b}\n${cellIdxWGSL}`;
  const cellIJK = `let NM = p.NN - 1u; let cell = cellIdx(gid); if (cell >= NM * NM * NM) { return; }
  let k = (cell % NM) + 1u; let j = ((cell / NM) % NM) + 1u; let i = (cell / (NM * NM)) + 1u; let id = i * p.S2 + j * p.S + k;`;
  const initW = head(`@group(0) @binding(1) var<storage, read> Uc: array<f32>;
@group(0) @binding(2) var<storage, read> Un: array<f32>;
@group(0) @binding(3) var<storage, read> label: array<u32>;
@group(0) @binding(4) var<storage, read> atoms: array<Atom>;
@group(0) @binding(5) var<storage, read> sigma: array<f32>;
@group(0) @binding(6) var<storage, read_write> bb: array<f32>;
@group(0) @binding(7) var<storage, read_write> x0: array<f32>;
@group(0) @binding(8) var<storage, read_write> mask: array<u32>;
${coreMaskDeclWGSL(9)}
${rcFns}`) + `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${cellIJK}
  let myL = label[id];
  if (isInsideRc(i, j, k, myL)) { bb[id] = 0.0; x0[id] = 0.0; mask[id] = 0u; return; }
  var m: u32 = 64u;
  let l0 = label[id + p.S2]; if (l0 == myL && !isInsideRc(i+1u, j, k, l0)) { m |= 1u; }
  let l1 = label[id - p.S2]; if (l1 == myL && !isInsideRc(i-1u, j, k, l1)) { m |= 2u; }
  let l2 = label[id + p.S];  if (l2 == myL && !isInsideRc(i, j+1u, k, l2)) { m |= 4u; }
  let l3 = label[id - p.S];  if (l3 == myL && !isInsideRc(i, j-1u, k, l3)) { m |= 8u; }
  let l4 = label[id + 1u];   if (l4 == myL && !isInsideRc(i, j, k+1u, l4)) { m |= 16u; }
  let l5 = label[id - 1u];   if (l5 == myL && !isInsideRc(i, j, k-1u, l5)) { m |= 32u; }
  mask[id] = m;
  let r = Un[id] - Uc[id] + p.dt * sigma[myL] * Uc[id];      // -dt (H - sigma) psi
  bb[id] = r; x0[id] = r / ${TH.toFixed(8)};                 // x_1 = d_0 = r / theta (d_0 read from x0: 8-buffer limit)
}`;
  const iterW = head(`override ALPHA: f32; override BETA: f32;
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read> bb: array<f32>;
@group(0) @binding(3) var<storage, read> xi: array<f32>;
@group(0) @binding(4) var<storage, read> di: array<f32>;
@group(0) @binding(5) var<storage, read_write> xo: array<f32>;
@group(0) @binding(6) var<storage, read_write> dout: array<f32>;`) + `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${cellIJK}
  let m = mask[id];
  if ((m & 64u) == 0u) { xo[id] = 0.0; dout[id] = 0.0; return; }
  var s: f32 = 0.0;
  if ((m & 1u) != 0u) { s += xi[id + p.S2]; }  if ((m & 2u) != 0u) { s += xi[id - p.S2]; }
  if ((m & 4u) != 0u) { s += xi[id + p.S]; }   if ((m & 8u) != 0u) { s += xi[id - p.S]; }
  if ((m & 16u) != 0u) { s += xi[id + 1u]; }   if ((m & 32u) != 0u) { s += xi[id - 1u]; }
  let nc = f32(countOneBits(m & 63u));
  let Ax = (1.0 + ${A.toFixed(8)} * nc) * xi[id] - ${A.toFixed(8)} * s;
  let d = ALPHA * di[id] + BETA * (bb[id] - Ax);
  dout[id] = d; xo[id] = xi[id] + d;
}`;
  const finW = head(`@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read> Uc: array<f32>;
@group(0) @binding(3) var<storage, read> xx: array<f32>;
@group(0) @binding(4) var<storage, read_write> Un: array<f32>;`) + `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${cellIJK}
  if ((mask[id] & 64u) != 0u) { Un[id] = Uc[id] + xx[id]; }
}`;
  const sigW = `${atomStructWGSL}
@group(0) @binding(0) var<storage, read> normFloat: array<f32>;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read_write> sigma: array<f32>;
@group(0) @binding(3) var<storage, read> istep: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x; if (n >= ${MAX_ATOMS}u) { return; }
  let Z = atoms[n].Z; let N = normFloat[n]; let I = max(istep[0], 1.0);
  if (Z <= 0.0 || N <= 0.0) { return; }
  let ds = -${PC_GAMMA.toFixed(4)} * log(N / Z) / (2.0 * I * ${dtv.toExponential(8)});
  sigma[n] = sigma[n] + clamp(ds, -0.5, 0.5);
}`;
  const mod = (c, nm) => { const m = device.createShaderModule({ code: c, label: nm }); m.getCompilationInfo().then(ci => { for (const msg of ci.messages) if (msg.type === 'error') console.error('PC shader ' + nm + ': ' + msg.message + ' (line ' + msg.lineNum + ')'); }); return m; };
  const P = { init: device.createComputePipeline({ layout: 'auto', compute: { module: mod(initW, 'pcInit'), entryPoint: 'main' } }),
    fin: device.createComputePipeline({ layout: 'auto', compute: { module: mod(finW, 'pcFin'), entryPoint: 'main' } }),
    sig: device.createComputePipeline({ layout: 'auto', compute: { module: mod(sigW, 'pcSig'), entryPoint: 'main' } }), it: [] };
  const iterMod = mod(iterW, 'pcIter');
  let rho = DL / TH;                                          // Chebyshev (Saad, Alg. 12.1): rho_0 = 1/sigma_1 = delta/theta
  for (let q = 1; q < PC_K; q++) {
    const rn = 1 / (2 * TH / DL - rho);
    P.it.push(device.createComputePipeline({ layout: 'auto', compute: { module: iterMod, entryPoint: 'main', constants: { ALPHA: rn * rho, BETA: 2 * rn / DL } } }));
    rho = rn;
  }
  const G = { init: [], fin: [], it: [] };
  const e = (bufs) => bufs.map((b, i) => ({ binding: i, resource: { buffer: b } }));
  for (let c = 0; c < 2; c++) {
    const nx = 1 - c, xf = B.x[(PC_K - 1) % 2];
    G.init[c] = device.createBindGroup({ layout: P.init.getBindGroupLayout(0), entries: e([paramsBuf, U_buf[c], U_buf[nx], labelBuf, atomBuf, B.sigma, B.b, B.x[0], B.mask].concat(CORE_MASK ? [coreMaskBuf] : [])) });
    G.fin[c] = device.createBindGroup({ layout: P.fin.getBindGroupLayout(0), entries: e([paramsBuf, B.mask, U_buf[c], xf, U_buf[nx]]) });
  }
  for (let q = 1; q < PC_K; q++) {
    const a = (q - 1) % 2, b = q % 2;
    G.it.push(device.createBindGroup({ layout: P.it[q - 1].getBindGroupLayout(0), entries: e([paramsBuf, B.mask, B.b, B.x[a], q === 1 ? B.x[0] : B.d[a], B.x[b], B.d[b]]) }));
  }
  G.sig = device.createBindGroup({ layout: P.sig.getBindGroupLayout(0), entries: e([normFloatBuf, atomBuf, B.sigma, B.istep]) });
  // ---- 2026-12-10 MULTIGRID PRECONDITIONER (window.USER_PC_MG, ?pcmg=1; needs ?pc>0, which supplies init/fin/sigma) ----
  // M^{-1} b by ONE V-cycle instead of the Chebyshev sweeps. The shift sigma keeps the fixed point (H - sigma) psi = 0 exact
  // for ANY positive-definite M, so M^{-1} may be approximate: fine level = damped Jacobi on M = 1 + A L_mask (same-label,
  // non-core neighbours: the walls, exactly the operator the Chebyshev sweeps invert); coarse levels = 1 + (A/4^l) L over
  // the whole box (no walls; zero Dirichlet on coarse boundaries), own buffers (not shared with the ?mg=1 potential
  // V-cycle). Restriction/prolongation reuse the full-weighting and trilinear shaders of that V-cycle. CPU prototype:
  // runs_cc/dv_mg_test.py (H atom h 0.1: 1603 steps at dv 1.2 -> 27 at dv 100; with a wall the useful dv is ~20).
  let MG = null;
  if (window.USER_PC_MG) {
    const W = window.USER_PC_MG_OMEGA ?? 0.8;
    const NL = MG_LEVELS.length, AL = MG_LEVELS.map((_, l) => mgLvl(l));
    const mkp = (name, code) => {
      const m = device.createShaderModule({ code, label: name });
      m.getCompilationInfo().then(ci => { for (const msg of ci.messages) if (msg.type === 'error') console.error('PCMG shader ' + name + ': ' + msg.message + ' (line ' + msg.lineNum + ')'); });
      return device.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: 'main' } });
    };
    // fine level: masked damped Jacobi and residual for (1 + A L_mask) x = b
    const fineNb = `var s: f32 = 0.0;
  if ((m & 1u) != 0u) { s += xi[id + p.S2]; }  if ((m & 2u) != 0u) { s += xi[id - p.S2]; }
  if ((m & 4u) != 0u) { s += xi[id + p.S]; }   if ((m & 8u) != 0u) { s += xi[id - p.S]; }
  if ((m & 16u) != 0u) { s += xi[id + 1u]; }   if ((m & 32u) != 0u) { s += xi[id - 1u]; }
  let dg = 1.0 + ${A.toFixed(8)} * f32(countOneBits(m & 63u)) + wd[id];   // + dt*vBeta: Pauli wall term implicit
  let Ax = dg * xi[id] - ${A.toFixed(8)} * s;`;
    // 2026-12-11: the Pauli (Robin) wall term dt*vBeta = dt * 0.5 * beta * nface / h is applied EXPLICITLY in the update and
    // grows as 1/h; on many-wall systems it, not the Laplacian, limited dv (chignolin piece: dv 10 diverged, beta=0 ran).
    // It goes onto M's diagonal here (betaW/betaArea as in the update; WKB and core-only variants approximated by atoms.betaD
    // and the pair walls -- M only has to be a good positive-definite approximation, the shift sigma keeps the fixed point).
    const diagW = head(`@group(0) @binding(1) var<storage, read> label: array<u32>;
@group(0) @binding(2) var<storage, read> atoms: array<Atom>;
@group(0) @binding(3) var<storage, read_write> wd: array<f32>;
${coreMaskDeclWGSL(4)}
${rcFns}`) + `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${cellIJK}
  let myL = label[id];
  if (p.beta == 0.0 || isInsideRc(i, j, k, myL)) { wd[id] = 0.0; return; }
  let bi = select(p.betaInter, 0.0, p.betaInter > 2.5);
  let A0 = atoms[myL];
  let f_ip = betaW(label[id + p.S2], myL, atoms[label[id + p.S2]], A0, bi);
  let f_im = betaW(label[id - p.S2], myL, atoms[label[id - p.S2]], A0, bi);
  let f_jp = betaW(label[id + p.S], myL, atoms[label[id + p.S]], A0, bi);
  let f_jm = betaW(label[id - p.S], myL, atoms[label[id - p.S]], A0, bi);
  let f_kp = betaW(label[id + 1u], myL, atoms[label[id + 1u]], A0, bi);
  let f_km = betaW(label[id - 1u], myL, atoms[label[id - 1u]], A0, bi);
  let nface = betaArea(f_ip, f_im, f_jp, f_jm, f_kp, f_km, select(p.betaIso, 1.0, p.betaIso > 1.5));
  wd[id] = p.dt * 0.5 * max(A0.betaD, 0.0) * nface * p.inv_h;
}`;
    const smooth0W = head(`@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read> bb: array<f32>;
@group(0) @binding(3) var<storage, read> xi: array<f32>;
@group(0) @binding(4) var<storage, read_write> xo: array<f32>;
@group(0) @binding(5) var<storage, read> wd: array<f32>;`) + `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${cellIJK}
  let m = mask[id];
  if ((m & 64u) == 0u) { xo[id] = 0.0; return; }
  ${fineNb}
  xo[id] = xi[id] + ${W.toFixed(6)} * (bb[id] - Ax) / dg;
}`;
    const resid0W = head(`@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read> bb: array<f32>;
@group(0) @binding(3) var<storage, read> xi: array<f32>;
@group(0) @binding(4) var<storage, read_write> r: array<f32>;
@group(0) @binding(5) var<storage, read> wd: array<f32>;`) + `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${cellIJK}
  let m = mask[id];
  if ((m & 64u) == 0u) { r[id] = 0.0; return; }
  ${fineNb}
  r[id] = bb[id] - Ax;
}`;
    // coarse level l: (1 + a 6) x - a sum_nb x = f, a = A / 4^l (spacing 2^l h), whole box
    const cSmoothW = (L, a) => `
@group(0) @binding(0) var<storage, read> u: array<f32>;
@group(0) @binding(1) var<storage, read_write> uo: array<f32>;
@group(0) @binding(2) var<storage, read> f: array<f32>;
${mgHead(L)}
  let dg = ${(1 + 6 * a).toExponential(8)};
  uo[id] = u[id] + ${W.toFixed(6)} * (f[id] - (dg * u[id] - ${a.toExponential(8)} * ${mgLap(L, 'u')})) / dg;
}`;
    const cResidW = (L, a) => `
@group(0) @binding(0) var<storage, read> u: array<f32>;
@group(0) @binding(1) var<storage, read> f: array<f32>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
${mgHead(L)}
  r[id] = f[id] - (${(1 + 6 * a).toExponential(8)} * u[id] - ${a.toExponential(8)} * ${mgLap(L, 'u')});
}`;
    const buf = (n) => device.createBuffer({ size: n * 4, usage: ST | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const PLm = { dgw: mkp('pcmgDiag', diagW), s0: mkp('pcmgSmooth0', smooth0W), r0: mkp('pcmgResid0', resid0W), p0: mkp('pcmgProl0', mgProlong0WGSL(AL[1])), s: [], r: [], restr: [], prol: [] };
    const Bm = { U: [], F: [], R: [], r0: buf(S3), wd: buf(S3) };
    for (let l = 1; l < NL; l++) {
      const n3 = AL[l].S * AL[l].S * AL[l].S, a = A / Math.pow(4, l);
      Bm.U[l] = [buf(n3), buf(n3)]; Bm.F[l] = buf(n3); Bm.R[l] = buf(n3);
      PLm.s[l] = mkp('pcmgSmooth' + l, cSmoothW(AL[l], a));
      PLm.r[l] = mkp('pcmgResid' + l, cResidW(AL[l], a));
      PLm.restr[l] = mkp('pcmgRestr' + l, mgRestrictWGSL(AL[l - 1], AL[l]));
      if (l < NL - 1) PLm.prol[l] = mkp('pcmgProl' + l, mgProlongWGSL(AL[l], AL[l + 1]));
    }
    const bgm = (pl, bufs) => device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: e(bufs) });
    const Gm = {
      s0: [bgm(PLm.s0, [paramsBuf, B.mask, B.b, B.x[0], B.x[1], Bm.wd]), bgm(PLm.s0, [paramsBuf, B.mask, B.b, B.x[1], B.x[0], Bm.wd])],
      r0: bgm(PLm.r0, [paramsBuf, B.mask, B.b, B.x[0], Bm.r0, Bm.wd]),
      dgw: bgm(PLm.dgw, [paramsBuf, labelBuf, atomBuf, Bm.wd].concat(CORE_MASK ? [coreMaskBuf] : [])),
      p0: bgm(PLm.p0, [paramsBuf, Bm.U[1][0], B.x[0]]),
      fin: [0, 1].map(c => bgm(P.fin, [paramsBuf, B.mask, U_buf[c], B.x[0], U_buf[1 - c]])),
      s: [], r: [], restr: [], prol: [] };
    for (let l = 1; l < NL; l++) {
      Gm.restr[l] = bgm(PLm.restr[l], [l === 1 ? Bm.r0 : Bm.R[l - 1], Bm.F[l]]);
      Gm.s[l] = [bgm(PLm.s[l], [Bm.U[l][0], Bm.U[l][1], Bm.F[l]]), bgm(PLm.s[l], [Bm.U[l][1], Bm.U[l][0], Bm.F[l]])];
      Gm.r[l] = bgm(PLm.r[l], [Bm.U[l][0], Bm.F[l], Bm.R[l]]);
      if (l < NL - 1) Gm.prol[l] = bgm(PLm.prol[l], [Bm.U[l + 1][0], Bm.U[l][0]]);
    }
    const ce = device.createCommandEncoder();
    for (let l = 1; l < NL; l++) for (const b of [...Bm.U[l], Bm.F[l], Bm.R[l]]) ce.clearBuffer(b);
    ce.clearBuffer(Bm.r0); device.queue.submit([ce.finish()]);
    const pre = 2 * Math.max(1, Math.round((window.USER_PC_MG_PRE ?? 2) / 2)), post = 2 * Math.max(1, Math.round((window.USER_PC_MG_POST ?? 2) / 2));
    MG = { PL: PLm, B: Bm, G: Gm, A: AL, NL, pre, post, coarse: window.USER_PC_MG_COARSE ?? 40 };
    console.log('PCMG: multigrid preconditioner, levels ' + MG_LEVELS.join('/') + ', omega ' + W + ', pre ' + pre + ' post ' + post +
      ', coarsest sweeps ' + MG.coarse + ' (replaces the ' + PC_K + ' Chebyshev sweeps; dv ' + dv + ', a = ' + A.toFixed(4) + ')');
  }
  PC = { B, P, G, U0: U_buf[0], U1: U_buf[1], MG };
  console.log('PC: preconditioned density update, ' + PC_K + ' Chebyshev sweeps, a = ' + A.toFixed(4) + ' (dv ' + dv + '), M spectrum [1, ' + (1 + 12 * A).toFixed(3) + '], gamma ' + PC_GAMMA + ', sigma0 ' + s0);
}
function encodePC(enc, c) {
  if (PC.MG) return encodePCMG(enc, c);
  let cp = enc.beginComputePass(); cp.setPipeline(PC.P.init); cp.setBindGroup(0, PC.G.init[c]); dispatchLinear(cp, INTERIOR); cp.end();
  for (let q = 0; q < PC.P.it.length; q++) {
    cp = enc.beginComputePass(); cp.setPipeline(PC.P.it[q]); cp.setBindGroup(0, PC.G.it[q]); dispatchLinear(cp, INTERIOR); cp.end();
  }
  cp = enc.beginComputePass(); cp.setPipeline(PC.P.fin); cp.setBindGroup(0, PC.G.fin[c]); dispatchLinear(cp, INTERIOR); cp.end();
}
function encodePCMG(enc, c) {                                  // init (b, mask, x0 = b/theta) -> one V-cycle -> fin
  const MG = PC.MG, G = MG.G, PL = MG.PL, NL = MG.NL;
  for (let l = 1; l < NL; l++) enc.clearBuffer(MG.B.U[l][0]);     // coarse corrections start from zero
  const cp = enc.beginComputePass();
  const lin = (L) => cp.dispatchWorkgroups(Math.ceil(L.NI / 256));
  cp.setPipeline(PL.dgw); cp.setBindGroup(0, G.dgw); dispatchLinear(cp, INTERIOR);   // dt*vBeta for M's diagonal
  cp.setPipeline(PC.P.init); cp.setBindGroup(0, PC.G.init[c]); dispatchLinear(cp, INTERIOR);
  const fine = (n) => { for (let s = 0; s < n; s++) { cp.setPipeline(PL.s0); cp.setBindGroup(0, G.s0[s % 2]); dispatchLinear(cp, INTERIOR); } };
  fine(MG.pre);                                                  // even count: ends in x[0]
  cp.setPipeline(PL.r0); cp.setBindGroup(0, G.r0); dispatchLinear(cp, INTERIOR);
  cp.setPipeline(PL.restr[1]); cp.setBindGroup(0, G.restr[1]); lin(MG.A[1]);
  for (let l = 1; l < NL - 1; l++) {                             // down: smooth, residual, restrict
    for (let s = 0; s < 2; s++) { cp.setPipeline(PL.s[l]); cp.setBindGroup(0, G.s[l][s % 2]); lin(MG.A[l]); }
    cp.setPipeline(PL.r[l]); cp.setBindGroup(0, G.r[l]); lin(MG.A[l]);
    cp.setPipeline(PL.restr[l + 1]); cp.setBindGroup(0, G.restr[l + 1]); lin(MG.A[l + 1]);
  }
  const nc = 2 * Math.round(MG.coarse / 2);
  for (let s = 0; s < nc; s++) { cp.setPipeline(PL.s[NL - 1]); cp.setBindGroup(0, G.s[NL - 1][s % 2]); lin(MG.A[NL - 1]); }
  for (let l = NL - 2; l >= 1; l--) {                            // up: prolong, smooth
    cp.setPipeline(PL.prol[l]); cp.setBindGroup(0, G.prol[l]); lin(MG.A[l]);
    for (let s = 0; s < 2; s++) { cp.setPipeline(PL.s[l]); cp.setBindGroup(0, G.s[l][s % 2]); lin(MG.A[l]); }
  }
  cp.setPipeline(PL.p0); cp.setBindGroup(0, G.p0); dispatchLinear(cp, INTERIOR);
  fine(MG.post);
  cp.setPipeline(PC.P.fin); cp.setBindGroup(0, G.fin[c]); dispatchLinear(cp, INTERIOR);
  cp.end();
}
function encodePCSigma(enc) {                                   // after decodeNorms: normFloat = norms after pcSinceNorm steps
  const I = Math.min(Math.max(pcSinceNorm, 1), NORM_INTERVAL + 1);
  enc.copyBufferToBuffer(PC.B.iconst, 4 * I, PC.B.istep, 0, 4);
  // the first normalisation of a frame follows evolveBoundary (labels flipped at the end of the last frame): the mass that
  // moved with the flipped cells is not eigenvalue error, so that interval is skipped (review 2026-12-06)
  if (!pcFrameStart) { const cp = enc.beginComputePass(); cp.setPipeline(PC.P.sig); cp.setBindGroup(0, PC.G.sig); cp.dispatchWorkgroups(Math.ceil(MAX_ATOMS / 64)); cp.end(); }
  pcFrameStart = false; pcSinceNorm = 0;
}
window.readPCSigma = async function () {
  if (!PC) return null;
  const rb = device.createBuffer({ size: MAX_ATOMS * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const en = device.createCommandEncoder(); en.copyBufferToBuffer(PC.B.sigma, 0, rb, 0, MAX_ATOMS * 4); device.queue.submit([en.finish()]);
  await rb.mapAsync(GPUMapMode.READ); const a = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy(); return a;
};

async function doSteps(n) {
  if (PC_K > 0 && (!PC || PC.U0 !== U_buf[0] || PC.U1 !== U_buf[1])) buildPC();
  pcFrameStart = true;
  if (USE_LOCAL_POT && LOCAL_SELF && N_ELECTRONS > 1 && LOC.need) await layoutLocalBoxes();
  const t0 = performance.now();
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  const enc = device.createCommandEncoder();
  let needForceReadback = false;
  if (WEAK) encodeWeakW(enc);     // per-electron weights from the current labels, once per frame
  if (USE_LOCAL_POT && LOCAL_SELF && LOC.built && LOC.frames % LOCAL_WALL_EVERY === 0) {
    // every LOCAL_WALL_EVERY frames: fresh walls for the self boxes from the current densities
    let lp = enc.beginComputePass(); lp.setPipeline(LOC.PL.rho); lp.setBindGroup(0, LOC.G.rho[cur]); dispatchLinear(lp, LOC.TOT); lp.end();
    lp = enc.beginComputePass(); lp.setPipeline(LOC.PL.wall); lp.setBindGroup(0, LOC.G.wallFace); dispatchLinear(lp, LOC.TOT); lp.end();
  }

  for (let s = 0; s < n; s++) {
    const next = 1 - cur;
    // --- Poisson solve (skip for single-electron systems or NO_VEE) ---
    let vp;
    if (N_ELECTRONS > 1 && !window.NO_VEE && USE_DIRECT_POTHER) {
    // --- Direct per-electron Pother: solve ∇²P_m = -2π·ρ_other_m for each electron ---
    // Jacobi sweeps per step on the per-electron Poisson solve for P_other.
    //
    // *** THE WARNING BELOW IS STALE -- MEASURED AGAIN AND V_ee IS NOW CORRECT. ***
    //
    // Two clamped-kernel H atoms, r0 = 0.30, h = 0.143, read through the per-domain P_direct
    // buffers (see readELResidual -- reading PotherBuf instead returns zero and makes it look as
    // though V_ee were missing entirely):
    //
    //     R = 12   V_ee 0.16947  vs  0.16667 exact     1.7% high
    //     R = 16   V_ee 0.12676  vs  0.12500 exact     1.4% high
    //
    // and the excess is the normalisation defect propagating, not a V_ee error: with the density
    // 0.91% high per electron and V_ee ~ rho_1 rho_2, 1.8% is expected. The eigenvalues recover
    // the isolated-atom value to 0.5-0.8 mHa at the same time. The shortfall described below --
    // and in particular its GROWING with separation -- is the opposite of what is now measured,
    // so it belongs to a state of the code that the p5 relaxation has since fixed. Kept for the
    // record rather than deleted, because the reasoning about Jacobi propagation is still the
    // right way to think about the short-separation regime, which has not been re-measured.
    //
    // *** HISTORICAL, NO LONGER OBSERVED: ***
    //
    // Jacobi propagates information about one cell per sweep, so building P across a
    // separation of many cells takes hundreds of sweeps. The iteration is persistent across
    // frames, but the convergence test watches the TOTAL ENERGY, which settles while P is
    // still slowly growing -- so the run is declared converged with V_ee short. Measured
    // against exact values, at h=0.08:
    //
    //     R = 2   V_ee 0.206  vs  0.448   54% short
    //     R = 6   V_ee 0.048  vs  0.167   71% short   (exact: 1/R at this separation)
    //
    // The shortfall GROWS with separation, which is the signature of a propagation-limited
    // relaxation rather than a convention error. Consequence: every molecule is over-bound,
    // worse as the atoms separate, so binding curves are too deep AND the wrong shape.
    //
    // Raise it with window.USER_JACOBI_DIRECT until V_ee stops moving.
    // NOTE: 0 must be allowed -- it is the diagnostic that isolates the relaxation.
    // The direct initialisation alone, P = sum 0.5/r with the other electron as a point
    // charge at its nucleus, already gives Int P rho = 0.5/R per domain and 1/R over both,
    // which is the exact answer at large separation. So if V_ee is right at JACOBI_DIRECT=0
    // and wrong at 10, the relaxation is degrading a correct starting value and the fault
    // is in its right-hand side, not in the boundary.
    const JACOBI_DIRECT = (window.USER_JACOBI_DIRECT !== undefined)
                          ? window.USER_JACOBI_DIRECT : 10;
    // RE-ANCHOR P_direct to the direct sum every step.
    //
    // The relaxation drags P away from the correct answer rather than refining it -- at
    // R=6, exact V_ee 0.1667, the direct sum alone gives 0.17 and ten sweeps give 0.042.
    // The chain has been checked line by line (initPdirect, computeRhoOther, jacobiSmooth,
    // copyPotherForLabel, the energy sum, every bind group and the dispatch order) and each
    // is correct in isolation, so the fault is in runtime state and is not yet found.
    //
    // Until it is, this bounds the damage. P = sum 0.5/r is the exact long-range solution,
    // so re-seeding each step keeps the long range right and leaves the sweeps to supply
    // only the short-range correction where densities overlap. The relaxation can perturb
    // that; it can no longer walk away from it.
    //
    // The two loops must stay separate: initPdirect ACCUMULATES into PotherBuf at every
    // cell, so interleaving it with copyPotherForLabel would leave earlier domains holding
    // P_m + P_n. Seeding all electrons first, then relaxing and copying each, is correct
    // because copyPotherForLabel then overwrites every cell.
    // A per-step re-anchor (initPdirect for every electron, every step) lived here as a
    // stopgap while the V_ee fault was unlocated. It is gone: initPdirect is a direct sum
    // over all electrons at every cell of the FULL grid, so running it per step added
    // NELEC full-grid direct-sum dispatches to every iteration and locked the page on a
    // fine mesh. The p5 relaxation removes the need for it.
    // USER_POT_EVERY = k: solve the per-electron potentials only every k-th step. They hold ~85% of the step cost
    // (NELEC x (1 + JACOBI_DIRECT) full-grid passes against ONE for the u update) and change little per step; in
    // between, PotherBuf keeps the last solve. Default 1 = every step, exactly as before.
    const POT_EVERY = Math.max(1, window.USER_POT_EVERY | 0 || 1);
    if ((tStep + s) % POT_EVERY === 0)
    for (let m = 0; m < NELEC; m++) {
      if (Z[m] === 0) continue;
      // Compute rhoOther (density of all electrons except m) into rhoTotalBuf
      vp = enc.beginComputePass();
      if (WEAK) { vp.setPipeline(weak.P.rho); vp.setBindGroup(0, weak.G.rho[cur][m]); }
      else { vp.setPipeline(computeRhoOtherPL); vp.setBindGroup(0, computeRhoOtherBG[m][cur]); }
      dispatchLinear(vp, INTERIOR);
      vp.end();
      // Jacobi iterations on P_direct[m] (persistent, accumulates across frames)
      // USER_P5_RELAX = false falls back to the damped-Jacobi sweeps
      const _p5 = (window.USER_P5_RELAX !== false);
      if (MGD) {
        // 2026-12-07 ?mg=1: V-cycle(s) on P_direct[m] instead of JACOBI_DIRECT explicit sweeps. Fine smoother = jacobiSmooth
        // (omega 2/3, same equation, even counts so the result ends in P_directBuf[m]); coarse levels as built above.
        const pre = 2 * Math.round((window.USER_MG_PRE ?? 2) / 2), post = 2 * Math.round((window.USER_MG_POST ?? 2) / 2);
        const NCYC = window.USER_MG_CYC ?? 1, NL = MGD.NL, G = MGD.G, PL = MGD.PL;
        const fineSweeps = (n) => { for (let js = 0; js < n; js++) { vp.setPipeline(jacobiSmoothPL); vp.setBindGroup(0, jacobiDirectBG[m][js % 2]); dispatchLinear(vp, INTERIOR); } };
        const lin = (A) => vp.dispatchWorkgroups(Math.ceil(A.NI / 256));
        for (let cy = 0; cy < NCYC; cy++) {
          for (let l = 1; l < NL; l++) enc.clearBuffer(MGD.B.U[l][0]);
          vp = enc.beginComputePass();
          fineSweeps(pre);
          vp.setPipeline(PL.resid0); vp.setBindGroup(0, G.resid0[m]); dispatchLinear(vp, INTERIOR);
          vp.setPipeline(PL.restr[1]); vp.setBindGroup(0, G.restr[1]); lin(MGD.A[1]);
          for (let l = 1; l < NL - 1; l++) {                        // down: smooth, residual, restrict
            for (let s = 0; s < 2; s++) { vp.setPipeline(PL.smooth[l]); vp.setBindGroup(0, G.smooth[l][s % 2]); lin(MGD.A[l]); }
            vp.setPipeline(PL.resid[l]); vp.setBindGroup(0, G.resid[l]); lin(MGD.A[l]);
            vp.setPipeline(PL.restr[l + 1]); vp.setBindGroup(0, G.restr[l + 1]); lin(MGD.A[l + 1]);
          }
          for (let s = 0; s < 40; s++) { vp.setPipeline(PL.smooth[NL - 1]); vp.setBindGroup(0, G.smooth[NL - 1][s % 2]); lin(MGD.A[NL - 1]); }
          for (let l = NL - 2; l >= 1; l--) {                       // up: prolong, smooth
            vp.setPipeline(PL.prol[l]); vp.setBindGroup(0, G.prol[l]); lin(MGD.A[l]);
            for (let s = 0; s < 2; s++) { vp.setPipeline(PL.smooth[l]); vp.setBindGroup(0, G.smooth[l][s % 2]); lin(MGD.A[l]); }
          }
          vp.setPipeline(PL.prol0); vp.setBindGroup(0, G.prol0[m]); dispatchLinear(vp, INTERIOR);
          fineSweeps(post);
          vp.end();
        }
      } else
      for (let js = 0; js < JACOBI_DIRECT; js++) {
        vp = enc.beginComputePass();
        vp.setPipeline(_p5 ? relaxPdirectPL : jacobiSmoothPL);
        vp.setBindGroup(0, (_p5 ? relaxDirectBG : jacobiDirectBG)[m][js % 2]);
        dispatchLinear(vp, INTERIOR);
        vp.end();
      }
      // Copy P_direct[m] to PotherBuf where label == m
      vp = enc.beginComputePass();
      vp.setPipeline(copyPotherForLabelPL);
      vp.setBindGroup(0, copyPotherForLabelBG[m]);
      dispatchLinear(vp, INTERIOR);
      vp.end();
      if (WEAK) enc.copyBufferToBuffer(P_directBuf[m], 0, weak.B.Pd, m * S3 * 4, S3 * 4);
    }

    } else if (N_ELECTRONS > 1 && !window.NO_VEE && USE_LOCAL_POT) {
    // --- LOCAL path: P_total by p5 relaxation (even sweep count: ends in P_buf[0]) ---
    vp = enc.beginComputePass();
    vp.setPipeline(computeRhoPL);
    vp.setBindGroup(0, computeRhoBG[cur]);
    dispatchLinear(vp, INTERIOR);
    vp.end();
    const JL = 2 * Math.max(1, Math.round((window.USER_JACOBI_DIRECT !== undefined ? window.USER_JACOBI_DIRECT : 10) / 2));
    for (let js = 0; js < JL; js++) {
      vp = enc.beginComputePass();
      vp.setPipeline(relaxPdirectPL);
      vp.setBindGroup(0, relaxTotalBG[js % 2]);
      dispatchLinear(vp, INTERIOR);
      vp.end();
    }
    if (LOCAL_SELF && LOC.built) {
      vp = enc.beginComputePass(); vp.setPipeline(LOC.PL.rho); vp.setBindGroup(0, LOC.G.rho[cur]); dispatchLinear(vp, LOC.TOT); vp.end();
      for (let js = 0; js < JL; js++) {
        vp = enc.beginComputePass(); vp.setPipeline(LOC.PL.relax); vp.setBindGroup(0, LOC.G.relax[js % 2]); dispatchLinear(vp, LOC.TOT); vp.end();
      }
      vp = enc.beginComputePass(); vp.setPipeline(LOC.PL.scatter); vp.setBindGroup(0, LOC.G.scatter); dispatchLinear(vp, INTERIOR); vp.end();
    } else {
      enc.copyBufferToBuffer(P_buf[0], 0, PotherBuf, 0, S3 * 4);
    }
    } else if (N_ELECTRONS > 1 && !window.NO_VEE) {
    // --- Total Poisson + SIC path (for larger systems) ---
    // Compute rho_total from U[cur] + labels
    vp = enc.beginComputePass();
    vp.setPipeline(computeRhoPL);
    vp.setBindGroup(0, computeRhoBG[cur]);
    dispatchLinear(vp, INTERIOR);
    vp.end();
    // Jacobi smooth P every step
    const JACOBI_PER_STEP = window.USER_JACOBI_PER_STEP || 2;
    for (let js = 0; js < JACOBI_PER_STEP; js++) {
      vp = enc.beginComputePass();
      vp.setPipeline(jacobiSmoothPL);
      vp.setBindGroup(0, jacobiFineBG[js % 2]);
      dispatchLinear(vp, INTERIOR);
      vp.end();
    }

    // --- V-cycle coarse correction every POISSON_INTERVAL steps ---
    if (vcycleEnabled && s > 0 && s % POISSON_INTERVAL === 0) {
      vcycleCount++;
      // Residual from P[0]
      vp = enc.beginComputePass();
      vp.setPipeline(computeResidualPL);
      vp.setBindGroup(0, residualBG[0]);
      dispatchLinear(vp, INTERIOR);
      vp.end();
      // Restrict to coarse
      vp = enc.beginComputePass();
      vp.setPipeline(restrictPL);
      vp.setBindGroup(0, restrictBG);
      vp.dispatchWorkgroups(WG_COARSE);
      vp.end();
      // Zero coarse error + 10 coarse Jacobi sweeps
      enc.clearBuffer(Pc_buf[0]);
      for (let cs = 0; cs < 10; cs++) {
        vp = enc.beginComputePass();
        vp.setPipeline(coarseSmoothPL);
        vp.setBindGroup(0, coarseSmoothBG[cs % 2]);
        vp.dispatchWorkgroups(WG_COARSE);
        vp.end();
      }
      // Prolongate correction with damping
      vp = enc.beginComputePass();
      vp.setPipeline(prolongCorrectPL);
      vp.setBindGroup(0, prolongCorrectBG);
      dispatchLinear(vp, INTERIOR);
      vp.end();
    }

    } // end Poisson block

    // --- U update ---
    let cp;
    if (window.PSI_HOLD) {
      // 2026-12-02 PSI_HOLD (shiftEvalState): psi held fixed -- carried over unchanged, no normalisation below; only the
      // potentials keep relaxing, so the energy read is that of a given state.
      enc.copyBufferToBuffer(U_buf[cur], 0, U_buf[next], 0, S3 * 4);
    } else if (WEAK) {
      cp = enc.beginComputePass(); cp.setPipeline(weak.P.upd); cp.setBindGroup(0, weak.G.upd[cur]);
      weakDispatch(cp, INTERIOR); cp.end();
    } else if (useCheb) {
      // Chebyshev semi-iterative acceleration of ITP
      // ψ_{n+1} = ω_n * (ITP step of ψ_n) + (1-ω_n) * ψ_{n-1}
      // Spectral radius of iteration matrix G = I - dt·H:
      //   eigenvalues of G: 1 - dt·λ_H, where λ_H ∈ [λ_min, λ_max]
      //   dt = dv*h², λ_max(H) ≈ 6/h², so dt·λ_max = 6*dv ≈ 0.72
      //   dt·λ_min ≈ dt*E ≈ small negative
      // Spectral radius ρ of G: max(|1-dt·λ_min|, |1-dt·λ_max|)
      // ρ_G ≈ 1 - dt·λ_min(H) for the "slow" eigenvalue (ground state)
      // Chebyshev ω recurrence accelerates convergence of the slow component.
      const dtLmax = 6.0 * dv;  // dt·λ_max ≈ 0.72
      const dtLmin = dtv * (isFinite(E) ? Math.max(-100, E) : -10);
      // Eigenvalues of G: gMax = 1 - dtLmin, gMin = 1 - dtLmax
      const gMax = 1 - dtLmin;  // close to 1 (slow convergence direction)
      const gMin = 1 - dtLmax;  // close to 0.28
      // Spectral radius ratio for Chebyshev: ρ² = ((gMax-gMin)/(gMax+gMin))²
      const rhoSq = ((gMax - gMin) / (gMax + gMin)) ** 2;

      // ω recurrence: ω_0 = 1, ω_1 = 1/(1-ρ²/2), ω_{n+1} = 1/(1-ρ²·ω_n/4)
      // Persists across frames — only resets when Chebyshev is toggled on
      let omega;
      if (chebOmega <= 1.0) {
        // First step after enable: no momentum
        omega = 1.0;
        chebOmega = 1.001;  // signal that step 0 is done
      } else if (chebOmega < 1.01) {
        // Second step: start recurrence
        omega = 1.0 / (1.0 - rhoSq / 2.0);
        chebOmega = omega;
      } else {
        // Steady state: continue recurrence (converges quickly to ω_∞)
        omega = 1.0 / (1.0 - rhoSq * chebOmega / 4.0);
        chebOmega = omega;
      }
      // Clamp for safety
      omega = Math.min(1.95, Math.max(1.0, omega));

      device.queue.writeBuffer(chebParamsBuf, 0, new Float32Array([omega, 0, 0, 0]));

      // Chebyshev step reads U[cur] and U_prev, writes U[next]
      // U_prev holds ψ_{n-1} from 2 steps ago (or garbage for step 0, but omega=1 so ignored)
      cp = enc.beginComputePass();
      cp.setPipeline(chebyshevStepPL);
      cp.setBindGroup(0, chebyshevStepBG[cur]);
      dispatchLinear(cp, INTERIOR);
      cp.end();

      // AFTER compute: save current ψ_n = U[cur] as ψ_{n-1} for next step
      enc.copyBufferToBuffer(U_buf[cur], 0, U_prev_buf, 0, S3 * 4);
    } else {
      // Original imaginary time propagation
      cp = enc.beginComputePass();
      cp.setPipeline(updatePL);
      cp.setBindGroup(0, updateBG[cur]);
      dispatchLinear(cp, INTERIOR);
      cp.end();
      if (PC_K > 0 && !window.PSI_HOLD) { encodePC(enc, cur); pcSinceNorm++; }   // preconditioned step (2026-12-06)
    }

    if (window.PSI_HOLD) { /* held: no normalisation */ }
    else if (WEAK) {
      if ((s + 1) % NORM_INTERVAL === 0 || s === n - 1) {
        enc.clearBuffer(normAtomicBuf);
        cp = enc.beginComputePass(); cp.setPipeline(weak.P.norm); cp.setBindGroup(0, weak.G.norm[next]); weakDispatch(cp, INTERIOR); cp.end();
        cp = enc.beginComputePass(); cp.setPipeline(decodeNormsPL); cp.setBindGroup(0, decodeNormsBG);
        cp.dispatchWorkgroups(Math.ceil(NELEC / 64)); cp.end();
        cp = enc.beginComputePass(); cp.setPipeline(weak.P.nrm); cp.setBindGroup(0, weak.G.nrm[next]); weakDispatch(cp, INTERIOR); cp.end();
      }
      // owner field U = u_label, for the label flips, the viewer and every readout
      cp = enc.beginComputePass(); cp.setPipeline(weak.P.asm); cp.setBindGroup(0, weak.G.asm[next]); dispatchLinear(cp, INTERIOR); cp.end();
    } else if ((s + 1) % NORM_INTERVAL === 0 || s === n - 1) {
      // Atomic norm accumulation: clear → accumulate → decode → normalize
      encodeSnode(enc, next);
      enc.clearBuffer(normAtomicBuf);
      cp = enc.beginComputePass();
      cp.setPipeline(accumNormsPL);
      cp.setBindGroup(0, accumNormsBG[next]);
      dispatchLinear(cp, INTERIOR);
      cp.end();

      cp = enc.beginComputePass();
      cp.setPipeline(decodeNormsPL);
      cp.setBindGroup(0, decodeNormsBG);
      cp.dispatchWorkgroups(Math.ceil(NELEC / 64));
      cp.end();
      if (PC_K > 0 && PC && pcSinceNorm > 0) encodePCSigma(enc);   // sigma_m from the norm growth

      cp = enc.beginComputePass();
      cp.setPipeline(normalizePL);
      cp.setBindGroup(0, normalizeBG[next]);
      dispatchLinear(cp, INTERIOR);
      cp.end();

    }

    cur = next;

    // Nuclear force computation at N_MOVE intervals — gradient of P directly
    if ((tStep + s + 1) % N_MOVE === 0) {
      cp = enc.beginComputePass();
      cp.setPipeline(USE_VOLUME_FORCE ? volForcePL : gradPtotalPL);
      cp.setBindGroup(0, USE_VOLUME_FORCE ? volForceBG[cur] : gradPtotalBG[cur]);
      cp.dispatchWorkgroups(NELEC);
      cp.end();
      needForceReadback = true;
    }

  }

  // --- Compute Pother = P_total - P_self (remove self-repulsion) ---
  if (N_ELECTRONS <= 1 || window.NO_VEE) {
    enc.clearBuffer(PotherBuf);  // no V_ee
  } else if (USE_DIRECT_POTHER || USE_LOCAL_POT) {
    // PotherBuf already built per-step in the direct (or local) Poisson loop above
  } else {
  enc.copyBufferToBuffer(P_buf[0], 0, PotherBuf, 0, S3 * 4);
  // Only run SIC periodically to avoid GPU timeout with many atoms
  if (frameCount > 0 && frameCount % SIC_INTERVAL === 0) {
    for (let m = 0; m < NELEC; m++) {
      if (Z[m] === 0) continue;
      let sp = enc.beginComputePass();
      sp.setPipeline(computeRhoSelfPL);
      sp.setBindGroup(0, computeRhoSelfBG[m][cur]);
      dispatchLinear(sp, INTERIOR);
      sp.end();
      enc.clearBuffer(sicBuf);
      // SIC V-cycle: pre-smooth, restrict, coarse solve, prolongate, post-smooth
      for (let js = 0; js < 4; js++) {
        sp = enc.beginComputePass();
        sp.setPipeline(jacobiSmoothPL);
        sp.setBindGroup(0, jacobiSelfBG[js % 2]);
        dispatchLinear(sp, INTERIOR);
        sp.end();
      }
      // Compute residual of SIC Poisson
      sp = enc.beginComputePass();
      sp.setPipeline(computeResidualPL);
      sp.setBindGroup(0, sicResidualBG);
      dispatchLinear(sp, INTERIOR);
      sp.end();
      // Restrict residual to coarse grid
      sp = enc.beginComputePass();
      sp.setPipeline(restrictPL);
      sp.setBindGroup(0, sicRestrictBG);
      sp.dispatchWorkgroups(WG_COARSE);
      sp.end();
      // Coarse solve (10 Jacobi sweeps)
      enc.clearBuffer(Pc_buf[0]);
      for (let cs = 0; cs < 10; cs++) {
        sp = enc.beginComputePass();
        sp.setPipeline(coarseSmoothPL);
        sp.setBindGroup(0, coarseSmoothBG[cs % 2]);
        sp.dispatchWorkgroups(WG_COARSE);
        sp.end();
      }
      // Prolongate correction back to sicBuf
      sp = enc.beginComputePass();
      sp.setPipeline(prolongCorrectPL);
      sp.setBindGroup(0, sicProlongBG);
      dispatchLinear(sp, INTERIOR);
      sp.end();
      // Post-smooth
      for (let js = 0; js < 4; js++) {
        sp = enc.beginComputePass();
        sp.setPipeline(jacobiSmoothPL);
        sp.setBindGroup(0, jacobiSelfBG[js % 2]);
        dispatchLinear(sp, INTERIOR);
        sp.end();
      }
      sp = enc.beginComputePass();
      sp.setPipeline(subtractPselfPL);
      sp.setBindGroup(0, subtractPselfBG[m]);
      dispatchLinear(sp, INTERIOR);
      sp.end();
    }
  }
  } // end Pother block

  // --- Energy reduce (after SIC so V_ee uses current frame's PotherBuf) ---
  {
    let cp = enc.beginComputePass();
    if (WEAK) { cp.setPipeline(weak.P.en); cp.setBindGroup(0, weak.G.en[cur]); }
    else { cp.setPipeline(reduceEnergyPL); cp.setBindGroup(0, reduceEnergyBG[cur]); }
    cp.dispatchWorkgroups(WG_REDUCE);
    cp.end();

    cp = enc.beginComputePass();
    cp.setPipeline(finalizeEnergyPL);
    cp.setBindGroup(0, finalizeEnergyBG);
    cp.dispatchWorkgroups(1);
    cp.end();
  }

  // --- Evolve level set W + flip labels where W < 0 ---
  frameCount++;
  // FREEZE_BOUNDARY pins the domains at their INITIAL labels. Note what those are: the
  // Voronoi assignment is made from trial functions cut off at initRcut, so it is a pair of
  // spheres plus a default-labelled far field, NOT a clean midplane partition of the box.
  // Freezing therefore confines each electron, which costs real energy -- a lone H atom
  // goes from -0.49861 free to -0.40 frozen, ~0.1 Ha, because a single atom has no
  // interface and its domain SHOULD expand to fill the box.
  //
  // For a symmetric molecule the confinement is paid equally by both electrons and largely
  // cancels in E(R) differences, and freezing does remove a degree of freedom that at
  // beta=0 has no restoring force (the C=0 defect -- a free interface carries no
  // confinement energy), which is what caused 0.3 Ha of run-to-run scatter at R=6.
  // But E_bind must then be taken against a molecule at large R with the SAME flags, never
  // against a separately-run free atom: that mismatch fabricates ~0.18 Ha of underbinding. H2 at R=6 scattered over
  // 0.3 Ha across repeat runs with the boundary free, while E(H), which has no interface,
  // was stable to 1e-3. With the plane fixed, h2_template.py gives a smooth binding curve:
  // R_e = 1.72, D_e = 0.204 Ha (experiment 1.401, 0.174) at h = 0.1875.
  //
  // NOT valid for asymmetric systems: a heteronuclear interface genuinely sits off-centre,
  // and freezing it at the Voronoi split imposes the wrong answer. There beta must supply
  // the restoring force instead.
  if (window.FREEZE_BOUNDARY) { /* skip boundary evolution */ }
  else for (let s = 0; s < W_STEPS_PER_FRAME; s++) {
    let bp = enc.beginComputePass();
    bp.setPipeline(evolveBoundaryPL);
    bp.setBindGroup(0, evolveBoundaryBG[cur]);
    dispatchLinear(bp, INTERIOR);
    bp.end();
    // U stays continuous at domain flips — normalization handles ∫U²=Z_eff
    enc.copyBufferToBuffer(label2Buf, 0, labelBuf, 0, S3 * 4);
    if (restoreOuterBG) {
      if (!window.__rc) { window.__rc = 0; }
      if ((++window.__rc % 200) === 1) { try { localStorage.setItem('__bufdispatch', String(window.__rc)); } catch (e) {} }
      let rp = enc.beginComputePass();
      rp.setPipeline(restoreOuterPL);
      rp.setBindGroup(0, restoreOuterBG);
      dispatchLinear(rp, INTERIOR);
      rp.end();
      enc.copyBufferToBuffer(labelBuf, 0, label2Buf, 0, S3 * 4);
    }
  }

  const ep = enc.beginComputePass();
  ep.setPipeline(extractPL);
  ep.setBindGroup(0, extractBG[cur]);
  ep.dispatchWorkgroups(WG_EXTRACT, WG_EXTRACT);
  ep.end();

  enc.copyBufferToBuffer(sumsBuf, 0, sumsReadBuf, 0, SUMS_BYTES);
  enc.copyBufferToBuffer(sliceBuf, 0, sliceReadBuf, 0, SLICE_SIZE);
  if (needForceReadback) {
    enc.copyBufferToBuffer(forceSumsBuf, 0, forceSumsReadBuf, 0, NELEC * 3 * 4);
  }
  device.queue.submit([enc.finish()]);

  // LOCAL self boxes: every LOCAL_CHECK frames, count domain cells that fell outside their box; any -> relayout
  if (USE_LOCAL_POT && LOCAL_SELF && LOC.built && (++LOC.frames % LOCAL_CHECK === 0)) {
    const e2 = device.createCommandEncoder();
    e2.copyBufferToBuffer(LOC.B.ovf, 0, LOC.B.ovfRb, 0, 16); e2.clearBuffer(LOC.B.ovf);
    device.queue.submit([e2.finish()]);
    await LOC.B.ovfRb.mapAsync(GPUMapMode.READ);
    const nOut = new Uint32Array(LOC.B.ovfRb.getMappedRange().slice(0))[0]; LOC.B.ovfRb.unmap();
    if (LOCAL_COMPACT) {
      // cells below the cut lie outside by design: relayout only if a cell with u^2 > cut left its box interior
      if (nOut > 0) {
        const bs = S3 * 4, rl = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
              ru = device.createBuffer({ size: bs, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const e3 = device.createCommandEncoder(); e3.copyBufferToBuffer(labelBuf, 0, rl, 0, bs); e3.copyBufferToBuffer(U_buf[cur], 0, ru, 0, bs);
        device.queue.submit([e3.finish()]);
        await rl.mapAsync(GPUMapMode.READ); await ru.mapAsync(GPUMapMode.READ);
        const lab = new Uint32Array(rl.getMappedRange()), Uc = new Float32Array(ru.getMappedRange());
        const db = new Uint32Array(NELEC).fill(0xffffffff), g = window.USER_SPLIT_GROUP, kb = {}; let nb = 0;
        for (let n = 0; n < NELEC; n++) { if (!(Z[n] > 0)) continue; const kk = (g && g[n] !== undefined && g[n] !== null) ? 'g' + g[n] : 'd' + n;
          if (kb[kk] === undefined) kb[kk] = nb++; db[n] = kb[kk]; }
        const T = LOC.tbl; let bad = 0;
        for (let id = 0; id < S3 && bad === 0; id++) { const d = lab[id]; if (d >= NELEC || db[d] === 0xffffffff) continue;
          if (!(Uc[id] * Uc[id] > LOCAL_RHO_CUT)) continue; const b = db[d] * 8, i = Math.floor(id / (S * S)), j = Math.floor(id / S) % S, k = id % S;
          if (i === 0 || j === 0 || k === 0 || i >= S - 1 || j >= S - 1 || k >= S - 1) continue;   // grid boundary layer: never solved, never in a box interior (2026-12-05: NMA relayout loop)
          if (!(i > T[b] && j > T[b+1] && k > T[b+2] && i < T[b] + T[b+3] - 1 && j < T[b+1] + T[b+4] - 1 && k < T[b+2] + T[b+5] - 1)) bad++; }
        rl.unmap(); ru.unmap(); rl.destroy(); ru.destroy();
        if (bad > 0) { LOC.need = true; console.log('LOCAL boxes: a cell above the cut left its box -> relayout'); }
      }
    } else
    if (nOut > 0) { LOC.need = true; console.log('LOCAL boxes: ' + nOut + ' cell-steps outside their box -> relayout'); }
  }

  // One-shot diagnostic: integral of rho_other over the interior, which MUST be 1.0 (one
  // other electron). At this point in the frame rhoTotalBuf holds rho_other for the last
  // electron of the direct loop. Result goes to document.title so it can be read off the
  // browser tab without opening devtools.
  //
  // Why: at R=6 the direct sum alone gives the exact V_ee = 1/R = 0.1667, and ANY
  // relaxation walks it DOWN (p5 gradient step 0.0712, damped Jacobi 0.042 -- ordered by
  // how fast each converges). Starting from the point-charge solution lap(P) is ~0 in the
  // interior, so the residual is ~ +2*PI*rho_other, which would make P GROW. It shrinks
  // instead, which is what happens when rho_other is ~0: P relaxes to a harmonic
  // interpolation of its frozen boundary and the 0.5/r peak decays away.
  window._rhoDiagN = (window._rhoDiagN || 0) + 1;
  if (window.USER_RHO_DIAG) {
    // Self-validating: U_buf is a CONTROL. It is certainly nonzero and already carries
    // COPY_SRC, so it goes through the identical readback path. If the control also reads
    // zero the instrument is broken, not the source. v4 tags the build so a stale page is
    // visible rather than being reported as an unchanged result.
    const _rdBuf = async (src) => {
      const rb = device.createBuffer({ size: S3 * 4, usage: GPUMapMode.READ ? (GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST) : 0 });
      const e2 = device.createCommandEncoder();
      e2.copyBufferToBuffer(src, 0, rb, 0, S3 * 4);
      device.queue.submit([e2.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const a = new Float32Array(rb.getMappedRange().slice(0));
      rb.unmap(); rb.destroy();
      let tot = 0.0, mx = 0.0, nz = 0;
      for (let i = 0; i < a.length; i++) { tot += a[i]; if (a[i] > mx) mx = a[i]; if (a[i] !== 0) nz++; }
      return { tot, mx, nz, n: a.length };
    };
    const rr = await _rdBuf(rhoTotalBuf);
    const uu = await _rdBuf(U_buf[0]);
    // The decisive read. On the direct path computeRho never runs (it is the else branch),
    // so rhoTotalBuf legitimately holds rho_other for the LAST electron. A genuine zero
    // there means label[id] == dom.idx everywhere for that electron -- one domain owning
    // the whole grid, which would starve its Poisson source and leave the other electron
    // self-interacting. labelBuf carries COPY_SRC, so this read is trustworthy.
    const lb = device.createBuffer({ size: S3 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e3 = device.createCommandEncoder();
    e3.copyBufferToBuffer(labelBuf, 0, lb, 0, S3 * 4);
    device.queue.submit([e3.finish()]);
    await lb.mapAsync(GPUMapMode.READ);
    const la = new Uint32Array(lb.getMappedRange().slice(0));
    const hist = {};
    for (let i = 0; i < la.length; i++) { hist[la[i]] = (hist[la[i]] || 0) + 1; }
    lb.unmap(); lb.destroy();
    const hs = Object.keys(hist).sort((a, b) => hist[b] - hist[a]).slice(0, 4)
                     .map(k => 'L' + k + ':' + hist[k]).join(' ');
    window._rhoOther = rr.tot * h3v; window._rhoOtherMax = rr.mx;
    window._rhoDiagText = 'v5  rho_other(last elec): sum=' + (rr.tot * h3v).toFixed(4)
      + ' nonzero=' + rr.nz + '/' + rr.n
      + '  |  U ctrl nonzero=' + uu.nz
      + '  |  LABELS ' + hs;
    document.title = window._rhoDiagText;
    console.log('RHO DIAG ' + window._rhoDiagText);
  }

  const oomErr = await device.popErrorScope();
  const valErr = await device.popErrorScope();
  if (oomErr) { console.error("GPU OOM:", oomErr.message); window._gpuValErr = "OOM: " + oomErr.message; }
  if (valErr) { console.error("GPU Validation:", valErr.message); window._gpuValErr = "VAL: " + valErr.message; }

  await sumsReadBuf.mapAsync(GPUMapMode.READ);
  const sumsData = new Float32Array(sumsReadBuf.getMappedRange().slice(0));
  sumsReadBuf.unmap();
  E_T = sumsData[0];
  E_eK = sumsData[1];
  E_ee = sumsData[2];  // SIC already removed self-interaction from PotherBuf
  // Per-H correction: exclusion sphere around each nucleus clips T and V_eK
  // This is a per-nucleus artifact independent of bonding
  // DISABLED when ENERGY_INNER (the default): this hand-tuned patch for the OLD readout (inner spheres skipped)
  // added +0.025 Ha per bare H on every grid except NN = 100 and 300 -- the whole of the "box dependence" of
  // E(H) (h=0.1: -0.4911 at NN=100, -0.4661 at NN=80/110/128; 2026-11-11). With the spheres counted it is wrong.
  if (!ENERGY_INNER) {
    const H_RAW = { 100: [0.5, -1.0], 200: [0.503, -1.028], 300: [0.5, -1.0] };
    const raw = H_RAW[NN] || H_RAW[200];
    let nH = 0;
    for (let a = 0; a < NELEC; a++) { if (Z[a] === 1 && r_cut[a] === 0) nH++; }
    E_T  += nH * (0.5 - raw[0]);
    E_eK += nH * (-1.0 - raw[1]);
  }

  // Dipole moment: μ = Σ Z_a·R_a - ∫ ρ(r)·r dV
  // sumsData[3..5] = electronic part ∫ ρ·r dV (positive, negate for electron charge)
  {
    let dip_x = 0, dip_y = 0, dip_z = 0;
    // Nuclear contribution: Σ Z_a · R_a  (in grid coords * h = au)
    // KERNEL charge, not the domain's electron count. Using Z[a] understated any nucleus whose
    // kernel differs from its occupancy (N with a -2 domain contributed +2, not +3) and the
    // `Z[a] === 0` test skipped BARE PROTONS altogether. Both made the nuclear total match the
    // electron total, so the code returned the dipole of a fictitious NEUTRAL molecule -- a
    // well-defined number for the wrong system, which is why the T_d control read 3.96 D.
    let zSum = 0, r0x = 0, r0y = 0, r0z = 0;
    for (let a = 0; a < NELEC; a++) {
      const zk = Z_nuc[a] || 0;   // strictly the kernel charge; 0 means no kernel on this entry
      if (!(zk > 0)) continue;
      dip_x += zk * nucPos[a][0] * hGrid;
      dip_y += zk * nucPos[a][1] * hGrid;
      dip_z += zk * nucPos[a][2] * hGrid;
      zSum += zk;
      r0x += zk * nucPos[a][0] * hGrid; r0y += zk * nucPos[a][1] * hGrid; r0z += zk * nucPos[a][2] * hGrid;
    }
    // An ION's dipole is origin-dependent. Report it about the centre of nuclear charge, which
    // leaves neutral molecules unchanged (there the dipole is origin-independent) and makes the
    // T_d control meaningful: a symmetric NH4+ about that centre must give exactly zero.
    if (zSum > 0) { r0x /= zSum; r0y /= zSum; r0z /= zSum; }
    const _netQ = zSum - N_ELECTRONS;
    // Electronic contribution (negative charge)
    dip_x -= sumsData[3];
    dip_y -= sumsData[4];
    dip_z -= sumsData[5];
    dip_x -= _netQ * r0x; dip_y -= _netQ * r0y; dip_z -= _netQ * r0z;
    dipole_au = Math.sqrt(dip_x * dip_x + dip_y * dip_y + dip_z * dip_z);
    dipole_D = dipole_au * 2.5417;  // au to Debye
    window._dip_x = dip_x;
    window._dip_y = dip_y;
    window._dip_z = dip_z;
  }

  await sliceReadBuf.mapAsync(GPUMapMode.READ);
  sliceData = new Float32Array(sliceReadBuf.getMappedRange().slice(0));
  sliceReadBuf.unmap();
  // Expose the density slice. RealQM's primary output is a DENSITY, and a density is what X-ray
  // form factors measure -- so comparing rho(r) against experiment needs no ions, no stripping,
  // and no energy differences, which are the quantities this framework does worst. Layout:
  // [0 .. S*S-1] density image on the plane j = sliceK, then elementZ, then boundary, then lines.
  window._sliceData = sliceData;
  // ONE-TIME READBACK of the total electron potential, for frozen-field work: converge the
  // electrons once, then integrate a probe in the stored field instead of re-solving at every
  // position. A released-proton run costs ~500 GPU steps per nuclear move; this costs none.
  // Call window.readPot() after convergence. The caller MUST verify the sign convention by
  // comparing -grad V at the probe's own position against window._nucForceTotal there --
  // K is the kernel potential (positive) and the electron term enters the electron Hamiltonian
  // as +2P, so a unit POSITIVE charge sees K_others - 2P, but that should be checked, not assumed.
  // SOURCE BUFFER. P_buf[0] is the multigrid total and is correct ONLY on the multigrid path.
  // With USER_DIRECT_POTHER the solver never fills it and it reads back ALL ZEROS -- a probe built
  // on it then sees the kernels with no electron screening at all, which looks like a plausible
  // repulsive field rather than an empty one. This is the same trap documented at the residual
  // diagnostic above ("Reading it here returned exactly zero"); it bit this readback too.
  // P_directBuf[m] is persistent and holds the potential from every electron EXCEPT m, so it is
  // short of the total by exactly one electron. Pass farFrom:[i,j,k] to pick the m whose kernel is
  // furthest from the point of interest: the omitted term is then a single distant 0.5/r, smooth
  // and slowly varying, contributing ~0.5/d^2 to the gradient there. Two different far choices
  // should give the same force -- that difference is the error bar, and the caller should check it.
  window.readPot = async function(opts) {
    const o = opts || {};
    let src = P_buf[0], srcName = 'P_buf[0]';
    if (P_directBuf && P_directBuf.length) {
      let m = 0;
      if (o.farFrom) {
        let best = -1;
        for (let a = 0; a < NELEC; a++) {
          if (!P_directBuf[a]) continue;
          const dx = nucPos[a][0] - o.farFrom[0], dy = nucPos[a][1] - o.farFrom[1],
                dz = nucPos[a][2] - o.farFrom[2];
          const d2 = dx*dx + dy*dy + dz*dz;
          if (d2 > best) { best = d2; m = a; }
        }
      }
      if (typeof o.m === 'number') m = o.m;
      if (P_directBuf[m]) { src = P_directBuf[m]; srcName = 'P_directBuf[' + m + ']'; }
    }
    window._PdataSrc = srcName;
    const rb = device.createBuffer({ size: S3 * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, rb, 0, S3 * 4);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    window._Pdata = out; window._PdataS = S;
    return out;
  };

  // TOTAL electron potential, exactly. P_directBuf[m] holds the potential from every electron
  // EXCEPT m, so summing over all m counts each electron (NELEC-1) times:
  //     sum_m P_directBuf[m] = (NELEC-1) * Phi_total
  // Dividing recovers what a bare test charge actually sees. readPot({m}) is short by one
  // electron -- ~1.6% at NELEC=63, but 25% at NELEC=4, which is useless for a small molecule.
  // Cost is NELEC full-grid readbacks, done one at a time so only one extra grid is resident.
  window.readPotTotal = async function() {
    if (!P_directBuf || !P_directBuf.length) {      // multigrid path: P_buf[0] already IS the total
      const out = await window.readPot();
      window._PdataSrc = 'P_buf[0] (multigrid total)';
      return out;
    }
    const acc = new Float64Array(S3);
    let used = 0;
    for (let m = 0; m < NELEC; m++) {
      if (!P_directBuf[m]) continue;
      const rb = device.createBuffer({ size: S3 * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(P_directBuf[m], 0, rb, 0, S3 * 4);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const chunk = new Float32Array(rb.getMappedRange());
      for (let id = 0; id < S3; id++) acc[id] += chunk[id];
      rb.unmap(); rb.destroy();
      used++;
    }
    const denom = Math.max(1, used - 1);
    const out = new Float32Array(S3);
    for (let id = 0; id < S3; id++) out[id] = acc[id] / denom;
    window._Pdata = out; window._PdataS = S;
    window._PdataSrc = 'sum P_directBuf[0..' + (used-1) + '] / ' + denom + ' (exact total)';
    return out;
  };
  // DENSITY readback, for work on the MOLECULAR BOUNDARY. The grid is partitioned into
  // non-overlapping domains and U is normalised so that the integral of U^2 over a domain is its
  // electron count, so rho = U^2 cell by cell -- the same identity the direct-Coulomb force
  // shader uses (`let rho = U[id] * U[id]`).
  // Why the boundary is the right place to differentiate V: every difficulty with forces lives AT
  // a nucleus -- the Coulomb singularity, the density cusp, the r_c / R_SING clamp, the egg-box
  // dependence on sub-cell position. None of them is present on the outer surface, where V is
  // smooth, so grad V there is well conditioned. It is also where V is chemically meaningful:
  // the convention is to map the electrostatic potential on the rho = 0.001 a.u. isosurface.
  window.readDensity = async function() {
    const rb = device.createBuffer({ size: S3 * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(U_buf[cur], 0, rb, 0, S3 * 4);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const u = new Float32Array(rb.getMappedRange());
    const out = new Float32Array(S3);
    for (let id = 0; id < S3; id++) out[id] = u[id] * u[id];
    rb.unmap(); rb.destroy();
    window._rhoData = out; window._rhoDataS = S;
    return out;
  };

  window._sliceS = S;

  tStep += n;
  lastMs = performance.now() - t0;

  // USER_SPLIT_RELEASE = [n,...] with USER_SPLIT_RELEASE_STEP: those domains are SEEDED by their split sector
  // (co-located siblings otherwise tie at initialisation and one comes up empty) and their sector constraint is
  // dropped at that step, so the boundary between them becomes free (density continuity) from then on.
  if (window.USER_SPLIT_RELEASE && !window._splitReleased && tStep >= (window.USER_SPLIT_RELEASE_STEP || 500)) {
    for (const idx of window.USER_SPLIT_RELEASE) SPLIT_TYPE[idx] = 0;
    fillAtomBuf();
    window._splitReleased = true;
    console.log('SPLIT RELEASED at step ' + tStep + ': domains ' + window.USER_SPLIT_RELEASE.join(',') + ' now free');
  }

  E_KK = 0;
  if (addNucRepulsion) {
    const soft_nuc = 0.04 * h2v;
    // SHELL SELF-ENERGY. The homogenised shell enters everywhere else as an external potential,
    // so the mutual repulsion of the charge WITHIN it is never counted. That is a constant for a
    // given (q, R) and cancels between two runs sharing the same shell -- but NOT between runs
    // with different shell charges, where it is q(q-1)/2R and the q=3 vs q=2 difference is 2.2 Ha
    // (1400 kcal/mol). Omitting it would silently wreck any comparison across shell charges, the
    // same way the Z-dependent self-repulsion exclusion wrecks the sym booking.
    // q(q-1)/2R, not q^2/2R: q smeared electrons have q(q-1)/2 real pairs, not q^2/2.
    for (let a = 0; a < uniqueNuclei.length; a++) {
      const q = uniqueNuclei[a].shQ, R = uniqueNuclei[a].shR;
      if (R > 0 && q > 0) E_KK += q * (q - 1) / (2 * R);
    }
    for (let a = 0; a < uniqueNuclei.length; a++) {
      const ea = uniqueNuclei[a].elecIndices[0]; // representative electron index for position
      for (let b = a + 1; b < uniqueNuclei.length; b++) {
        const eb = uniqueNuclei[b].elecIndices[0];
        const d = Math.sqrt(
          ((nucPos[ea][0]-nucPos[eb][0])*hGrid)**2 +
          ((nucPos[ea][1]-nucPos[eb][1])*hGrid)**2 +
          ((nucPos[ea][2]-nucPos[eb][2])*hGrid)**2 + soft_nuc);
        E_KK += uniqueNuclei[a].Z_eff * uniqueNuclei[b].Z_eff / d;
        // shell of a against kernel of b, and vice versa (negative: shells carry electron charge)
        E_KK -= _shellPot(uniqueNuclei[a].shQ, uniqueNuclei[a].shR, d) * uniqueNuclei[b].Z_eff;
        E_KK -= _shellPot(uniqueNuclei[b].shQ, uniqueNuclei[b].shR, d) * uniqueNuclei[a].Z_eff;
        // shell against shell. Zero in every run here (only one atom is shelled); the point-shell
        // form is used rather than the exact sphere-sphere overlap integral, so if two shells ever
        // come within R of each other this term is approximate. Flagged rather than assumed.
        if (uniqueNuclei[a].shR > 0 && uniqueNuclei[b].shR > 0) {
          E_KK += _shellPot(uniqueNuclei[a].shQ, Math.max(uniqueNuclei[a].shR, uniqueNuclei[b].shR), d) * uniqueNuclei[b].shQ;
        }
      }
    }
  }
  E = E_T + E_eK + E_ee + E_KK;
  E_bind = E - E_atoms_sum;
  window._E = E; window._tStep = tStep;
  window._E_bind = E_bind;
  window._E_atoms_sum = E_atoms_sum;
  window._E_T = E_T;
  window._E_eK = E_eK;
  window._E_ee = E_ee;
  window._E_KK = E_KK;
  window._dipole_au = dipole_au;
  window._dipole_D = dipole_D;
  // (window._dip_x/y/z already set inside the dipole block above)

  if (!isFinite(E)) {
    gpuError = "Numerical instability at step " + tStep;
    return;
  }

  console.log("Step " + tStep + ": E=" + E.toFixed(6) + " T=" + E_T.toFixed(4) + " V_eK=" + E_eK.toFixed(4) + " V_ee=" + E_ee.toFixed(4) + " V_KK=" + E_KK.toFixed(4) + " (" + lastMs.toFixed(0) + "ms/" + n + "steps)");
  // SELF-CONSISTENT PAULI-WALL BETA (2026-11-25, window.USER_BETA_SC = every-N-steps): each domain's Robin beta is set to
  // sqrt(-2 eps_n), eps_n its own eigenvalue read from the interior Rayleigh quotient of readELResidual (cells away from
  // walls and cores), and the atom buffer is re-uploaded. Which walls carry beta is unchanged (betaW: ?betainter etc.);
  // the global ?beta must be != 0 to switch the surface terms on. eps_n >= 0 (unbound) gives beta 0.
  if (window.USER_BETA_SC > 0 && window.readELResidual && tStep - (window._betaScStep || 0) >= window.USER_BETA_SC) {
    window._betaScStep = tStep;
    const rr = await window.readELResidual();
    const bD = (window.USER_BETA_D || []).slice();
    // USER_BETA_WKB (2026-12-03): carry -eps itself; the shaders form the local beta sqrt(2 max(V_eff - eps, 0)) per cell
    // USER_BETA_SC_MIX (2026-12-04, ?betamix=m): damped update beta <- (1-m) beta_old + m beta_new. The fixed point is unchanged;
    // it stops the two-cycle seen in formamide (one domain's eps flipping bound/unbound every update, beta 1.48 <-> 0, never converging).
    const bOld = window.USER_BETA_D || [], mixB = window.USER_BETA_SC_MIX;
    for (const o of rr.perDomain) { const bn = (isFinite(o.eps) && o.eps < 0) ? (window.USER_BETA_WKB ? -o.eps : Math.sqrt(-2 * o.eps)) : 0;
      bD[o.dom] = (mixB !== undefined && bOld[o.dom] !== undefined && bOld[o.dom] !== null) ? (1 - mixB) * bOld[o.dom] + mixB * bn : bn; }
    window.USER_BETA_D = bD; window._betaSC = rr.perDomain.map(o => [o.dom, o.eps]);
    fillAtomBuf();
    console.log('BETASC step ' + tStep + ' eps ' + rr.perDomain.map(o => o.dom + ':' + o.eps.toFixed(4)).join(' ') +
                ' beta ' + rr.perDomain.map(o => bD[o.dom].toFixed(3)).join(',') +
                (rr.terms ? ' | readout norm ' + rr.terms.norm.toFixed(3) + ' T ' + rr.terms.Tgrad.toFixed(4) + ' VeK ' + rr.terms.Ven.toFixed(4) + ' Vee ' + rr.terms.Vee.toFixed(4) : ''));
  }
  // CHANGE MONITOR (2026-12-06, window.USER_CHG_EVERY = N, ?chg=N): every N steps, relative change since the last report of
  //   drho = int |rho - rho_prev| / int rho   (rho = psi^2 over domain cells; = fraction of the charge that moved)
  //   dlab = fraction of domain cells whose label changed (wall motion)
  //   dbeta = max_n |beta_n - beta_n,prev| / beta_n,prev   (the wall cost; 0 when no beta update happened)
  //   dE = |E - E_prev| / |E|
  // so the β update and the density/wall relaxation can be compared on one scale. Diagnostic only; reads back 2 buffers.
  if (window.USER_CHG_EVERY > 0 && window.readLabelsPsi && tStep - (window._chgStep || 0) >= window.USER_CHG_EVERY) {
    window._chgStep = tStep;
    const rl = await window.readLabelsPsi(), lab = rl.lab, psi = rl.psi, NE = rl.NELEC, prev = window._chgPrev;
    const bNow = (window.USER_BETA_D || []).slice();
    if (prev) {
      let num = 0, den = 0, flips = 0, cells = 0;
      for (let c = 0; c < psi.length; c++) {
        const inN = lab[c] < NE, inP = prev.lab[c] < NE;
        if (!inN && !inP) continue;
        const r = inN ? psi[c] * psi[c] : 0, rp = inP ? prev.psi[c] * prev.psi[c] : 0;
        num += Math.abs(r - rp); den += r; cells++;
        if (lab[c] !== prev.lab[c]) flips++;
      }
      let db = 0;
      for (let n = 0; n < bNow.length; n++) {
        const a = bNow[n], b = prev.beta[n];
        if (a !== undefined && a !== null && b !== undefined && b !== null && b > 0) db = Math.max(db, Math.abs(a - b) / b);
      }
      // ?stopdrho=tol (USER_STOP_DRHO, 2026-12-06): stop when the charge moved per unit pseudo-time, drho / (steps * dt),
      // stays below tol for two reports with the walls frozen (or never freed). Independent of the step size, unlike the
      // energy window, which counts steps. Plain dv 0.12 formaldehyde: 3.3e-4 at step ~4500 (dipole within 0.007 D).
      // ?stopref=dvref (USER_STOP_DTREF, 2026-12-13): measure the change per step against a FIXED reference step dvref*h^2
      // instead of the run's own dt. Per unit pseudo-time a large-dt run looks converged early (the same per-step change is
      // divided by a 10x larger dt): queue86 chignolin piece stopped 84-178 mHa high. At dv = dvref the test is unchanged.
      const rate = (num / den) / ((tStep - prev.step) * (window.USER_STOP_DTREF ? window.USER_STOP_DTREF * h2v : dtv));
      if (window.USER_STOP_DRHO > 0 && (window._frozenAt || !window.FREEZE_AT_STEP) && flips === 0) {
        window._stopDrhoCount = rate < window.USER_STOP_DRHO ? (window._stopDrhoCount || 0) + 1 : 0;
        if (window._stopDrhoCount >= 2) window._stopDrhoHit = true;
      }
      // ?stopfrz=N (USER_STOP_AFTER_FREEZE, 2026-12-14): end the phase N steps after the walls froze, whatever the rate --
      // phase 1 of the two-phase multigrid only has to settle the WALLS; the density is converged afterwards with them held.
      if (window.USER_STOP_AFTER_FREEZE > 0 && window._frozenAt && tStep - window._frozenAt >= window.USER_STOP_AFTER_FREEZE) window._stopDrhoHit = true;
      console.log('CHG step ' + tStep + ' (' + (tStep - prev.step) + ' steps) rate ' + rate.toExponential(2) + ' drho ' + (num / den).toExponential(2)
        + ' dlab ' + (flips / Math.max(cells, 1)).toExponential(2) + ' dbeta ' + db.toExponential(2)
        + ' dE ' + (Math.abs(E - prev.E) / Math.abs(E)).toExponential(2) + (window._frozenAt ? ' [walls frozen]' : ''));
    }
    window._chgPrev = { step: tStep, lab: lab, psi: psi, beta: bNow, E: E };
  }
  // FREE r_c BY DENSITY CONTINUITY WITH A COMPUTED CORE (2026-12-02, window.USER_RC_FREE = {every, from, gain, rmin, rmax,
  // cores: [{entries: [n...], r: [...], rho: [...]}]}). The pseudo-kernel's cut-off sphere is a wall like any other: it is
  // moved until the valence density on it equals the density of RealQM's own 1s^2 core at that radius (core table from
  // runs_cc/pauli_walls/realcore.py), the same continuity law as the walls between domains. Nothing fitted. Every entry
  // of one heavy atom (its cells all carry the kernel share and the same r_c) moves together. Valence density = mean
  // psi^2 over the first shell rc < d < rc + 1.5h. Step: rc -= gain * clamp(ln(rho_val/rho_core), -1, 1). Stops with the
  // walls (FREEZE_AT_STEP).
  if (window.USER_RC_FREE && !window._frozenAt && !window.PSI_HOLD && tStep >= (window.USER_RC_FREE.from || 0)
      && tStep - (window._rcFreeStep || 0) >= (window.USER_RC_FREE.every || 100)) {
    window._rcFreeStep = tStep;
    const cf = window.USER_RC_FREE, rl = await window.readLabelsPsi(), msg = [];
    for (const c of cf.cores) {
      const a0 = c.entries[0], rc = r_cut[a0], P = nucPos[a0], h = hGrid;
      const lo = rc / h, hi = (rc + 1.5 * h) / h, i0 = Math.max(0, Math.floor(P[0] - hi - 1)), i1 = Math.min(S - 1, Math.ceil(P[0] + hi + 1));
      const j0 = Math.max(0, Math.floor(P[1] - hi - 1)), j1 = Math.min(S - 1, Math.ceil(P[1] + hi + 1));
      const k0 = Math.max(0, Math.floor(P[2] - hi - 1)), k1 = Math.min(S - 1, Math.ceil(P[2] + hi + 1));
      let sw = 0, sn = 0;
      for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) for (let k = k0; k <= k1; k++) {
        const d = Math.hypot(i - P[0], j - P[1], k - P[2]); if (d <= lo || d >= hi) continue;
        const id = (i * S + j) * S + k; if (rl.lab[id] >= NELEC) continue;
        const w = rl.psi[id] * rl.psi[id]; if (!(w > 0)) continue; sw += w; sn++;
      }
      if (!sn) { msg.push('core ' + a0 + ' empty shell'); continue; }
      const rv = sw / sn; let q = 0; while (q < c.r.length - 2 && c.r[q + 1] < rc) q++;
      const t = Math.min(1, Math.max(0, (rc - c.r[q]) / (c.r[q + 1] - c.r[q]))), rcore = c.rho[q] * (1 - t) + c.rho[q + 1] * t;
      const L = Math.log(rv / rcore), nr = Math.min(cf.rmax ?? 2, Math.max(cf.rmin ?? 0.2, rc - (cf.gain ?? 0.01) * Math.max(-1, Math.min(1, L))));
      for (const n of c.entries) r_cut[n] = nr;
      const edge = (nr <= (cf.rmin ?? 0.2) + 1e-9 || nr >= (cf.rmax ?? 2) - 1e-9) ? ' AT-BOUND(no fixed point)' : '';
      msg.push('atom ' + a0 + ' rc ' + rc.toFixed(4) + '->' + nr.toFixed(4) + ' rho_val ' + rv.toFixed(4) + ' rho_core ' + rcore.toFixed(4) + ' ratio ' + (rv / rcore).toFixed(3) + edge);
    }
    fillAtomBuf();
    { const e1 = device.createCommandEncoder(); e1.clearBuffer(K_buf); device.queue.submit([e1.finish()]);
      const e2 = device.createCommandEncoder(); const kp = e2.beginComputePass(); kp.setPipeline(recomputeK_PL); kp.setBindGroup(0, recomputeK_BG);
      dispatchLinear(kp, S3); kp.end(); device.queue.submit([e2.finish()]); await device.queue.onSubmittedWorkDone(); await addExtK(); }
    console.log('RCFREE step ' + tStep + ' ' + msg.join(' | '));
    window._rcFreeLast = 'step ' + tStep + ' ' + msg.join(' | ');
  }
  {
    const _dq = new URLSearchParams(location.search), _da = +_dq.get('dumpat');
    if (_da > 0 && _dq.get('dump') && tStep >= _da && !window._dumpAtDone && window.dumpState) {
      window._dumpAtDone = true;
      const DU = 'http://127.0.0.1:' + (_dq.get('dumpport') || '8767') + '/dump?name=' + encodeURIComponent(_dq.get('dump'));
      const meta = { NN: NN, h: hGrid, E: E, T: E_T, VeK: E_eK, Vee: E_ee, VKK: E_KK,
        atoms: _atoms.map((a, q) => ({ i: nucPos[q][0], j: nucPos[q][1], k: nucPos[q][2], Z: Z[q], Znuc: Z_nuc[q], rc: r_cut[q] || 0, el: a.el || '' })) };
      console.log('CONVERGED dumpat step ' + tStep + ' E=' + E.toFixed(5) + ' T=' + E_T.toFixed(5) + ' V_eK=' + E_eK.toFixed(5) + ' V_ee=' + E_ee.toFixed(5) + ' V_KK=' + E_KK.toFixed(5));
      fetch(DU + '&part=meta', { method: 'POST', body: JSON.stringify(meta) }).then(() => window.dumpState(DU)).catch(e => console.log('DUMP failed: ' + e));
    }
  }

  // Force readback and nuclear dynamics
  if (needForceReadback) {
    await forceSumsReadBuf.mapAsync(GPUMapMode.READ);
    const forceData = new Float32Array(forceSumsReadBuf.getMappedRange().slice(0));
    forceSumsReadBuf.unmap();
    // Store electronic forces (HF integral from GPU)
    for (let a = 0; a < NELEC; a++) {
      if (Z[a] === 0 && Z_nuc[a] === 0) { nucForceElec[a] = [0,0,0]; nucForceNuc[a] = [0,0,0]; nucForceTotal[a] = [0,0,0]; continue; }
      nucForceElec[a] = (Z[a] > 0 || Z_nuc[a] > 0) ? [forceData[a*3], forceData[a*3+1], forceData[a*3+2]] : [0,0,0];
      nucForceNuc[a] = [0, 0, 0];
    }


    // Compute nuclear-nuclear Coulomb repulsion forces
    if (!addNucRepulsion) {
      // Skip nuc-nuc forces (e.g. He internal entries)
      for (let a = 0; a < NELEC; a++) nucForceNuc[a] = [0, 0, 0];
    }
    for (let a = 0; addNucRepulsion && a < uniqueNuclei.length; a++) {
      const ea = uniqueNuclei[a].elecIndices[0];
      let fx = 0, fy = 0, fz = 0;
      for (let b = 0; b < uniqueNuclei.length; b++) {
        if (b === a) continue;
        const eb = uniqueNuclei[b].elecIndices[0];
        const dx = (nucPos[ea][0] - nucPos[eb][0]) * hGrid;
        const dy = (nucPos[ea][1] - nucPos[eb][1]) * hGrid;
        const dz = (nucPos[ea][2] - nucPos[eb][2]) * hGrid;
        const r2 = dx*dx + dy*dy + dz*dz + hGrid*hGrid;
        const r = Math.sqrt(r2);
        const inv_r3 = 1.0 / (r * r2);
        fx += uniqueNuclei[a].Z_eff * uniqueNuclei[b].Z_eff * dx * inv_r3;
        fy += uniqueNuclei[a].Z_eff * uniqueNuclei[b].Z_eff * dy * inv_r3;
        fz += uniqueNuclei[a].Z_eff * uniqueNuclei[b].Z_eff * dz * inv_r3;
      }
      for (const e of uniqueNuclei[a].elecIndices) {
        nucForceNuc[e] = [fx, fy, fz];
      }
    }
    // Compute total forces
    for (let a = 0; a < NELEC; a++) {
      if (Z[a] === 0 && Z_nuc[a] === 0) continue;
      nucForceTotal[a] = [
        nucForceElec[a][0] + nucForceNuc[a][0],
        nucForceElec[a][1] + nucForceNuc[a][1],
        nucForceElec[a][2] + nucForceNuc[a][2]
      ];
    }
    // (External forces for display are added later when nucForce is updated for dynamics.)
    // Zero display forces on hinge atoms
    if (window.USER_HINGE_ATOMS) {
      for (const a of window.USER_HINGE_ATOMS) {
        if (a < NELEC) nucForceTotal[a] = [0, 0, 0];
      }
    }
    if (dynamicsEnabled) await moveNuclei(forceData);
  }
}

// Solve 2×2 or 3×3 generalized eigenproblem on CPU: H_sub * c = λ * S_sub * c
// Returns {lambda, coeffs: [c0, c1, c2]} for lowest eigenvalue
function solveRitz2x2(ip) {
  // ip: {xx, xhx, ww, whw, xw, xhw}
  // S = [[xx, xw], [xw, ww]], H = [[xhx, xhw], [xhw, whw]]
  // Generalized eigenproblem: (H - λS)c = 0
  // det(H - λS) = 0 → quadratic in λ
  const a11 = ip.xhx, a12 = ip.xhw, a22 = ip.whw;
  const s11 = ip.xx, s12 = ip.xw, s22 = ip.ww;
  // (a11 - λ*s11)*(a22 - λ*s22) - (a12 - λ*s12)² = 0
  const A = s11*s22 - s12*s12;
  const B = -(a11*s22 + a22*s11 - 2*a12*s12);
  const C = a11*a22 - a12*a12;
  const disc = B*B - 4*A*C;
  const sqrtDisc = Math.sqrt(Math.max(0, disc));
  const lam1 = (-B - sqrtDisc) / (2*A);
  const lam2 = (-B + sqrtDisc) / (2*A);
  const lam = Math.min(lam1, lam2);
  // Eigenvector: (H - λS)c = 0 → c1*(a11-λ*s11) + c2*(a12-λ*s12) = 0
  const r1 = a11 - lam*s11, r2 = a12 - lam*s12;
  let c0, c1;
  if (Math.abs(r1) > Math.abs(r2)) {
    c1 = 1; c0 = -r2/r1;
  } else if (Math.abs(r2) > 1e-15) {
    c0 = 1; c1 = -r1/r2;
  } else {
    c0 = 1; c1 = 0;
  }
  // Normalize so that c'*S*c = 1
  const norm2 = c0*c0*s11 + 2*c0*c1*s12 + c1*c1*s22;
  const inv = 1/Math.sqrt(Math.max(1e-30, norm2));
  return { lambda: lam, coeffs: [c0*inv, c1*inv, 0] };
}

function solveRitz3x3(ip) {
  // ip has: xx, xhx, ww, whw, xw, xhw, pp, php, xp, xhp, wp, whp
  // Matrices S and H (symmetric 3×3)
  const S = [
    [ip.xx, ip.xw, ip.xp],
    [ip.xw, ip.ww, ip.wp],
    [ip.xp, ip.wp, ip.pp]
  ];
  const H = [
    [ip.xhx, ip.xhw, ip.xhp],
    [ip.xhw, ip.whw, ip.whp],
    [ip.xhp, ip.whp, ip.php]
  ];
  // Cholesky of S: S = L*L^T, then solve L^{-1}*H*L^{-T} * y = λ*y
  const L = [[0,0,0],[0,0,0],[0,0,0]];
  L[0][0] = Math.sqrt(Math.max(1e-30, S[0][0]));
  L[1][0] = S[1][0] / L[0][0];
  L[2][0] = S[2][0] / L[0][0];
  L[1][1] = Math.sqrt(Math.max(1e-30, S[1][1] - L[1][0]*L[1][0]));
  L[2][1] = (S[2][1] - L[2][0]*L[1][0]) / L[1][1];
  L[2][2] = Math.sqrt(Math.max(1e-30, S[2][2] - L[2][0]*L[2][0] - L[2][1]*L[2][1]));

  // If Cholesky fails (S not positive definite), fall back to 2×2
  if (!isFinite(L[2][2]) || L[0][0] < 1e-15 || L[1][1] < 1e-15 || L[2][2] < 1e-15) {
    return solveRitz2x2(ip);
  }

  // L^{-1}
  const Li = [[1/L[0][0],0,0],[0,1/L[1][1],0],[0,0,1/L[2][2]]];
  Li[1][0] = -L[1][0]*Li[0][0]*Li[1][1];
  Li[2][0] = -(L[2][0]*Li[0][0] + L[2][1]*Li[1][0])*Li[2][2];
  Li[2][1] = -L[2][1]*Li[1][1]*Li[2][2];

  // A = Li * H * Li^T (standard eigenproblem)
  // First B = H * Li^T
  const B = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    let s = 0;
    for (let k = 0; k < 3; k++) s += H[i][k] * Li[j][k];  // Li^T[k][j] = Li[j][k]
    B[i][j] = s;
  }
  const A = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    let s = 0;
    for (let k = 0; k < 3; k++) s += Li[i][k] * B[k][j];
    A[i][j] = s;
  }

  // 3×3 symmetric eigenvalue via Jacobi rotations (small matrix, few iterations)
  const V = [[1,0,0],[0,1,0],[0,0,1]];
  const D = [A[0][0], A[1][1], A[2][2]];
  const offD = [A[0][1], A[0][2], A[1][2]]; // (0,1), (0,2), (1,2)
  for (let sweep = 0; sweep < 20; sweep++) {
    const pairs = [[0,1],[0,2],[1,2]];
    for (const [p, q] of pairs) {
      const apq = A[p][q];
      if (Math.abs(apq) < 1e-15) continue;
      const tau = (A[q][q] - A[p][p]) / (2*apq);
      const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau*tau));
      const c = 1/Math.sqrt(1 + t*t);
      const s = t*c;
      // Rotate A
      const app = A[p][p], aqq = A[q][q];
      A[p][p] = c*c*app - 2*s*c*apq + s*s*aqq;
      A[q][q] = s*s*app + 2*s*c*apq + c*c*aqq;
      A[p][q] = 0; A[q][p] = 0;
      for (let r = 0; r < 3; r++) {
        if (r === p || r === q) continue;
        const arp = A[r][p], arq = A[r][q];
        A[r][p] = c*arp - s*arq; A[p][r] = A[r][p];
        A[r][q] = s*arp + c*arq; A[q][r] = A[r][q];
      }
      // Rotate V
      for (let r = 0; r < 3; r++) {
        const vrp = V[r][p], vrq = V[r][q];
        V[r][p] = c*vrp - s*vrq;
        V[r][q] = s*vrp + c*vrq;
      }
    }
  }

  // Find smallest eigenvalue
  let minIdx = 0;
  if (A[1][1] < A[minIdx][minIdx]) minIdx = 1;
  if (A[2][2] < A[minIdx][minIdx]) minIdx = 2;
  const lam = A[minIdx][minIdx];
  const y = [V[0][minIdx], V[1][minIdx], V[2][minIdx]];
  // Transform back: c = Li^T * y
  const c = [
    Li[0][0]*y[0] + Li[1][0]*y[1] + Li[2][0]*y[2],
    Li[1][1]*y[1] + Li[2][1]*y[2],
    Li[2][2]*y[2]
  ];
  return { lambda: lam, coeffs: c };
}

async function doLOBPCGStep() {
  const t0 = performance.now();
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');

  // Phase 1: Compute rho + Poisson + SIC (same as doSteps but single iteration)
  {
    const enc = device.createCommandEncoder();
    let vp;

    if (N_ELECTRONS > 1 && USE_DIRECT_POTHER) {
      // Direct per-electron Pother
      for (let m = 0; m < NELEC; m++) {
        if (Z[m] === 0) continue;
        vp = enc.beginComputePass(); vp.setPipeline(computeRhoOtherPL); vp.setBindGroup(0, computeRhoOtherBG[m][cur]); dispatchLinear(vp, INTERIOR); vp.end();
        for (let js = 0; js < 10; js++) { vp = enc.beginComputePass(); vp.setPipeline(jacobiSmoothPL); vp.setBindGroup(0, jacobiDirectBG[m][js % 2]); dispatchLinear(vp, INTERIOR); vp.end(); }
        vp = enc.beginComputePass(); vp.setPipeline(copyPotherForLabelPL); vp.setBindGroup(0, copyPotherForLabelBG[m]); dispatchLinear(vp, INTERIOR); vp.end();
      }
    } else if (N_ELECTRONS > 1) {
      // Compute rho
      vp = enc.beginComputePass(); vp.setPipeline(computeRhoPL); vp.setBindGroup(0, computeRhoBG[cur]); dispatchLinear(vp, INTERIOR); vp.end();
      // Poisson solve
      for (let js = 0; js < 4; js++) { vp = enc.beginComputePass(); vp.setPipeline(jacobiSmoothPL); vp.setBindGroup(0, jacobiFineBG[js % 2]); dispatchLinear(vp, INTERIOR); vp.end(); }
      if (vcycleEnabled) {
        vp = enc.beginComputePass(); vp.setPipeline(computeResidualPL); vp.setBindGroup(0, residualBG[0]); dispatchLinear(vp, INTERIOR); vp.end();
        vp = enc.beginComputePass(); vp.setPipeline(restrictPL); vp.setBindGroup(0, restrictBG); vp.dispatchWorkgroups(WG_COARSE); vp.end();
        enc.clearBuffer(Pc_buf[0]);
        for (let cs = 0; cs < 10; cs++) { vp = enc.beginComputePass(); vp.setPipeline(coarseSmoothPL); vp.setBindGroup(0, coarseSmoothBG[cs % 2]); vp.dispatchWorkgroups(WG_COARSE); vp.end(); }
        vp = enc.beginComputePass(); vp.setPipeline(prolongCorrectPL); vp.setBindGroup(0, prolongCorrectBG); dispatchLinear(vp, INTERIOR); vp.end();
      }
    }

    // SIC (only for non-direct path)
    if (N_ELECTRONS <= 1 || window.NO_VEE) {
      enc.clearBuffer(PotherBuf);
    } else if (USE_DIRECT_POTHER) {
      // already built above
    } else {
      enc.copyBufferToBuffer(P_buf[0], 0, PotherBuf, 0, S3 * 4);
      for (let m = 0; m < NELEC; m++) {
        if (Z[m] === 0) continue;
        let sp = enc.beginComputePass(); sp.setPipeline(computeRhoSelfPL); sp.setBindGroup(0, computeRhoSelfBG[m][cur]); dispatchLinear(sp, INTERIOR); sp.end();
        enc.clearBuffer(sicBuf);
        for (let js = 0; js < 4; js++) { sp = enc.beginComputePass(); sp.setPipeline(jacobiSmoothPL); sp.setBindGroup(0, jacobiSelfBG[js % 2]); dispatchLinear(sp, INTERIOR); sp.end(); }
        sp = enc.beginComputePass(); sp.setPipeline(computeResidualPL); sp.setBindGroup(0, sicResidualBG); dispatchLinear(sp, INTERIOR); sp.end();
        sp = enc.beginComputePass(); sp.setPipeline(restrictPL); sp.setBindGroup(0, sicRestrictBG); sp.dispatchWorkgroups(WG_COARSE); sp.end();
        enc.clearBuffer(Pc_buf[0]);
        for (let cs = 0; cs < 10; cs++) { sp = enc.beginComputePass(); sp.setPipeline(coarseSmoothPL); sp.setBindGroup(0, coarseSmoothBG[cs % 2]); sp.dispatchWorkgroups(WG_COARSE); sp.end(); }
        sp = enc.beginComputePass(); sp.setPipeline(prolongCorrectPL); sp.setBindGroup(0, sicProlongBG); dispatchLinear(sp, INTERIOR); sp.end();
        for (let js = 0; js < 4; js++) { sp = enc.beginComputePass(); sp.setPipeline(jacobiSmoothPL); sp.setBindGroup(0, jacobiSelfBG[js % 2]); dispatchLinear(sp, INTERIOR); sp.end(); }
        sp = enc.beginComputePass(); sp.setPipeline(subtractPselfPL); sp.setBindGroup(0, subtractPselfBG[m]); dispatchLinear(sp, INTERIOR); sp.end();
      }
    }

    device.queue.submit([enc.finish()]);
  }

  // Phase 2: LOBPCG iterations per domain
  // Clear P buffer on first call (no conjugate direction yet)
  if (frameCount === 0) {
    const enc = device.createCommandEncoder();
    enc.clearBuffer(P_lobpcg_buf);
    enc.clearBuffer(HP_buf);
    device.queue.submit([enc.finish()]);
  }

  const _HOMOG = window.USER_HOMOG || [];
  for (let m = 0; m < NELEC; m++) {
    if (Z[m] === 0) continue;
    // Homogenised domains are never reshaped by the eigensolver: their density is uniform by
    // construction. Their LABEL still competes for cells every step, so the boundary is free.
    if (_HOMOG[m]) continue;

    for (let iter = 0; iter < LOBPCG_ITERS; iter++) {
      const hasP = frameCount > 0 || iter > 0;

      // Step 1: Apply H to X → HX
      {
        const enc = device.createCommandEncoder();
        let cp = enc.beginComputePass();
        cp.setPipeline(applyH_PL);
        cp.setBindGroup(0, applyH_BG_X[cur]);
        dispatchLinear(cp, INTERIOR);
        cp.end();

        // Step 2: Compute inner products (just <X|X> and <X|HX> for lambda)
        // We compute all 12 at once for the Ritz problem
        // But first need W and HW — compute after we know lambda
        // For first pass: compute <X|X>, <X|HX> via inner product shader
        // (W and P contributions will be zero on first pass)
        if (iter === 0 && !hasP) {
          // Clear W and P so inner products are clean
          enc.clearBuffer(W_lobpcg_buf);
          enc.clearBuffer(HW_buf);
        }

        cp = enc.beginComputePass();
        cp.setPipeline(lobpcgInnerPL);
        cp.setBindGroup(0, lobpcgInnerBG[cur][m]);
        cp.dispatchWorkgroups(MAX_LOBPCG_WG);
        cp.end();

        cp = enc.beginComputePass();
        cp.setPipeline(lobpcgFinalizePL);
        cp.setBindGroup(0, lobpcgFinalizeBG);
        cp.dispatchWorkgroups(1);
        cp.end();

        enc.copyBufferToBuffer(lobpcgSumsBuf, 0, lobpcgSumsReadBuf, 0, NRED_LOBPCG * 4);
        device.queue.submit([enc.finish()]);
      }

      // Read back inner products
      await lobpcgSumsReadBuf.mapAsync(GPUMapMode.READ);
      const ipData = new Float32Array(lobpcgSumsReadBuf.getMappedRange().slice(0));
      lobpcgSumsReadBuf.unmap();

      const ip = {
        xx: ipData[0], xhx: ipData[1], ww: ipData[2], whw: ipData[3],
        xw: ipData[4], xhw: ipData[5], pp: ipData[6], php: ipData[7],
        xp: ipData[8], xhp: ipData[9], wp: ipData[10], whp: ipData[11]
      };

      const lambda = ip.xx > 0 ? ip.xhx / ip.xx : 0;

      // Step 3: Compute residual W = (HX - λX) / diag(H) (preconditioned)
      {
        const enc = device.createCommandEncoder();
        device.queue.writeBuffer(lambdaBuf, 0, new Float32Array([lambda]));
        device.queue.writeBuffer(lambdaBuf, 4, new Uint32Array([m]));

        let cp = enc.beginComputePass();
        cp.setPipeline(lobpcgResidualPL);
        cp.setBindGroup(0, lobpcgResidualBG[cur]);
        dispatchLinear(cp, INTERIOR);
        cp.end();

        // Step 4: Apply H to W → HW
        cp = enc.beginComputePass();
        cp.setPipeline(applyH_PL);
        cp.setBindGroup(0, applyH_BG_W);
        dispatchLinear(cp, INTERIOR);
        cp.end();

        // Step 5: Apply H to P → HP (if we have P)
        if (hasP) {
          cp = enc.beginComputePass();
          cp.setPipeline(applyH_PL);
          cp.setBindGroup(0, applyH_BG_P);
          dispatchLinear(cp, INTERIOR);
          cp.end();
        }

        // Step 6: Recompute all inner products with updated W (and P)
        cp = enc.beginComputePass();
        cp.setPipeline(lobpcgInnerPL);
        cp.setBindGroup(0, lobpcgInnerBG[cur][m]);
        cp.dispatchWorkgroups(MAX_LOBPCG_WG);
        cp.end();

        cp = enc.beginComputePass();
        cp.setPipeline(lobpcgFinalizePL);
        cp.setBindGroup(0, lobpcgFinalizeBG);
        cp.dispatchWorkgroups(1);
        cp.end();

        enc.copyBufferToBuffer(lobpcgSumsBuf, 0, lobpcgSumsReadBuf, 0, NRED_LOBPCG * 4);
        device.queue.submit([enc.finish()]);
      }

      // Read updated inner products
      await lobpcgSumsReadBuf.mapAsync(GPUMapMode.READ);
      const ipData2 = new Float32Array(lobpcgSumsReadBuf.getMappedRange().slice(0));
      lobpcgSumsReadBuf.unmap();

      const ip2 = {
        xx: ipData2[0], xhx: ipData2[1], ww: ipData2[2], whw: ipData2[3],
        xw: ipData2[4], xhw: ipData2[5], pp: ipData2[6], php: ipData2[7],
        xp: ipData2[8], xhp: ipData2[9], wp: ipData2[10], whp: ipData2[11]
      };

      // Step 7: Solve Ritz problem
      let ritz;
      if (hasP && ip2.pp > 1e-20) {
        ritz = solveRitz3x3(ip2);
      } else {
        ritz = solveRitz2x2(ip2);
      }

      // Step 8: Update X and P
      {
        const enc = device.createCommandEncoder();
        device.queue.writeBuffer(coeffBuf, 0, new Float32Array([ritz.coeffs[0], ritz.coeffs[1], ritz.coeffs[2]]));
        device.queue.writeBuffer(coeffBuf, 12, new Uint32Array([m]));

        let cp = enc.beginComputePass();
        cp.setPipeline(lobpcgUpdatePL);
        cp.setBindGroup(0, lobpcgUpdateBG[cur]);
        dispatchLinear(cp, INTERIOR);
        cp.end();

        device.queue.submit([enc.finish()]);
      }
    }
  }

  // Phase 3: Normalize + energy reduce + boundary evolution + extract (same as doSteps)
  {
    const enc = device.createCommandEncoder();

    // Normalize all domains
    encodeSnode(enc, cur);
    enc.clearBuffer(normAtomicBuf);
    let cp = enc.beginComputePass();
    cp.setPipeline(accumNormsPL);
    cp.setBindGroup(0, accumNormsBG[cur]);
    dispatchLinear(cp, INTERIOR);
    cp.end();

    cp = enc.beginComputePass();
    cp.setPipeline(decodeNormsPL);
    cp.setBindGroup(0, decodeNormsBG);
    cp.dispatchWorkgroups(Math.ceil(NELEC / 64));
    cp.end();

    cp = enc.beginComputePass();
    cp.setPipeline(normalizePL);
    cp.setBindGroup(0, normalizeBG[cur]);
    dispatchLinear(cp, INTERIOR);
    cp.end();

    // Handle analytical inside for bare atoms (same as updateU)
    // The updateU shader handles this — run one update step to fix analytical region
    const next = 1 - cur;
    cp = enc.beginComputePass();
    cp.setPipeline(updatePL);
    cp.setBindGroup(0, updateBG[cur]);
    dispatchLinear(cp, INTERIOR);
    cp.end();

    // Energy reduce
    cp = enc.beginComputePass();
    cp.setPipeline(reduceEnergyPL);
    cp.setBindGroup(0, reduceEnergyBG[next]);
    cp.dispatchWorkgroups(WG_REDUCE);
    cp.end();

    cp = enc.beginComputePass();
    cp.setPipeline(finalizeEnergyPL);
    cp.setBindGroup(0, finalizeEnergyBG);
    cp.dispatchWorkgroups(1);
    cp.end();

    // Boundary evolution
    frameCount++;
    if (!window.FREEZE_BOUNDARY) {
    for (let s = 0; s < W_STEPS_PER_FRAME; s++) {
      let bp = enc.beginComputePass();
      bp.setPipeline(evolveBoundaryPL);
      bp.setBindGroup(0, evolveBoundaryBG[next]);
      dispatchLinear(bp, INTERIOR);
      bp.end();
      enc.copyBufferToBuffer(label2Buf, 0, labelBuf, 0, S3 * 4);
      // The buffer restore must run on BOTH evolution paths. It was added only to the doSteps
      // loop, so this one silently undid it every frame: the instrumentation showed the pipeline
      // built, the window correct and the dispatch firing, while walls outside the window moved
      // regardless.
      if (restoreOuterBG) {
        let rp2 = enc.beginComputePass();
        rp2.setPipeline(restoreOuterPL);
        rp2.setBindGroup(0, restoreOuterBG);
        dispatchLinear(rp2, INTERIOR);
        rp2.end();
        enc.copyBufferToBuffer(labelBuf, 0, label2Buf, 0, S3 * 4);
      }
    }
    }

    // Extract slice
    const ep = enc.beginComputePass();
    ep.setPipeline(extractPL);
    ep.setBindGroup(0, extractBG[next]);
    ep.dispatchWorkgroups(WG_EXTRACT, WG_EXTRACT);
    ep.end();

    enc.copyBufferToBuffer(sumsBuf, 0, sumsReadBuf, 0, SUMS_BYTES);
    enc.copyBufferToBuffer(sliceBuf, 0, sliceReadBuf, 0, SLICE_SIZE);
    device.queue.submit([enc.finish()]);

    cur = next;
  }

  const oomErr = await device.popErrorScope();
  const valErr = await device.popErrorScope();
  if (oomErr) { console.error("GPU OOM:", oomErr.message); }
  if (valErr) { console.error("GPU Validation:", valErr.message); }

  await sumsReadBuf.mapAsync(GPUMapMode.READ);
  const sumsData = new Float32Array(sumsReadBuf.getMappedRange().slice(0));
  sumsReadBuf.unmap();
  E_T = sumsData[0];
  E_eK = sumsData[1];
  E_ee = sumsData[2];
  // Per-H correction (same as ITP path)
  // DISABLED when ENERGY_INNER (the default): this hand-tuned patch for the OLD readout (inner spheres skipped)
  // added +0.025 Ha per bare H on every grid except NN = 100 and 300 -- the whole of the "box dependence" of
  // E(H) (h=0.1: -0.4911 at NN=100, -0.4661 at NN=80/110/128; 2026-11-11). With the spheres counted it is wrong.
  if (!ENERGY_INNER) {
    const H_RAW = { 100: [0.5, -1.0], 200: [0.503, -1.028], 300: [0.5, -1.0] };
    const raw = H_RAW[NN] || H_RAW[200];
    let nH = 0;
    for (let a = 0; a < NELEC; a++) { if (Z[a] === 1 && r_cut[a] === 0) nH++; }
    E_T  += nH * (0.5 - raw[0]);
    E_eK += nH * (-1.0 - raw[1]);
  }
  {
    let dip_x = 0, dip_y = 0, dip_z = 0;
    // KERNEL charge, not the domain's electron count. Using Z[a] understated any nucleus whose
    // kernel differs from its occupancy (N with a -2 domain contributed +2, not +3) and the
    // `Z[a] === 0` test skipped BARE PROTONS altogether. Both made the nuclear total match the
    // electron total, so the code returned the dipole of a fictitious NEUTRAL molecule -- a
    // well-defined number for the wrong system, which is why the T_d control read 3.96 D.
    let zSum = 0, r0x = 0, r0y = 0, r0z = 0;
    for (let a = 0; a < NELEC; a++) {
      const zk = Z_nuc[a] || 0;   // strictly the kernel charge; 0 means no kernel on this entry
      if (!(zk > 0)) continue;
      dip_x += zk * nucPos[a][0] * hGrid;
      dip_y += zk * nucPos[a][1] * hGrid;
      dip_z += zk * nucPos[a][2] * hGrid;
      zSum += zk;
      r0x += zk * nucPos[a][0] * hGrid; r0y += zk * nucPos[a][1] * hGrid; r0z += zk * nucPos[a][2] * hGrid;
    }
    // An ION's dipole is origin-dependent. Report it about the centre of nuclear charge, which
    // leaves neutral molecules unchanged (there the dipole is origin-independent) and makes the
    // T_d control meaningful: a symmetric NH4+ about that centre must give exactly zero.
    if (zSum > 0) { r0x /= zSum; r0y /= zSum; r0z /= zSum; }
    const _netQ = zSum - N_ELECTRONS;
    dip_x -= sumsData[3]; dip_y -= sumsData[4]; dip_z -= sumsData[5];
    dip_x -= _netQ * r0x; dip_y -= _netQ * r0y; dip_z -= _netQ * r0z;
    dipole_au = Math.sqrt(dip_x*dip_x + dip_y*dip_y + dip_z*dip_z);
    dipole_D = dipole_au * 2.5417;
    window._dip_x = dip_x;
    window._dip_y = dip_y;
    window._dip_z = dip_z;
  }

  await sliceReadBuf.mapAsync(GPUMapMode.READ);
  sliceData = new Float32Array(sliceReadBuf.getMappedRange().slice(0));
  sliceReadBuf.unmap();

  tStep += LOBPCG_ITERS;
  lastMs = performance.now() - t0;

  E_KK = 0;
  if (addNucRepulsion) {
    const soft_nuc = 0.04 * h2v;
    // SHELL SELF-ENERGY. The homogenised shell enters everywhere else as an external potential,
    // so the mutual repulsion of the charge WITHIN it is never counted. That is a constant for a
    // given (q, R) and cancels between two runs sharing the same shell -- but NOT between runs
    // with different shell charges, where it is q(q-1)/2R and the q=3 vs q=2 difference is 2.2 Ha
    // (1400 kcal/mol). Omitting it would silently wreck any comparison across shell charges, the
    // same way the Z-dependent self-repulsion exclusion wrecks the sym booking.
    // q(q-1)/2R, not q^2/2R: q smeared electrons have q(q-1)/2 real pairs, not q^2/2.
    for (let a = 0; a < uniqueNuclei.length; a++) {
      const q = uniqueNuclei[a].shQ, R = uniqueNuclei[a].shR;
      if (R > 0 && q > 0) E_KK += q * (q - 1) / (2 * R);
    }
    for (let a = 0; a < uniqueNuclei.length; a++) {
      const ea = uniqueNuclei[a].elecIndices[0];
      for (let b = a + 1; b < uniqueNuclei.length; b++) {
        const eb = uniqueNuclei[b].elecIndices[0];
        const d = Math.sqrt(
          ((nucPos[ea][0]-nucPos[eb][0])*hGrid)**2 +
          ((nucPos[ea][1]-nucPos[eb][1])*hGrid)**2 +
          ((nucPos[ea][2]-nucPos[eb][2])*hGrid)**2 + soft_nuc);
        E_KK += uniqueNuclei[a].Z_eff * uniqueNuclei[b].Z_eff / d;
        // shell of a against kernel of b, and vice versa (negative: shells carry electron charge)
        E_KK -= _shellPot(uniqueNuclei[a].shQ, uniqueNuclei[a].shR, d) * uniqueNuclei[b].Z_eff;
        E_KK -= _shellPot(uniqueNuclei[b].shQ, uniqueNuclei[b].shR, d) * uniqueNuclei[a].Z_eff;
        // shell against shell. Zero in every run here (only one atom is shelled); the point-shell
        // form is used rather than the exact sphere-sphere overlap integral, so if two shells ever
        // come within R of each other this term is approximate. Flagged rather than assumed.
        if (uniqueNuclei[a].shR > 0 && uniqueNuclei[b].shR > 0) {
          E_KK += _shellPot(uniqueNuclei[a].shQ, Math.max(uniqueNuclei[a].shR, uniqueNuclei[b].shR), d) * uniqueNuclei[b].shQ;
        }
      }
    }
  }
  E = E_T + E_eK + E_ee + E_KK;
  E_bind = E - E_atoms_sum;
  window._E = E; window._tStep = tStep;
  window._E_bind = E_bind;
  window._E_atoms_sum = E_atoms_sum;
  window._E_T = E_T;
  window._E_eK = E_eK;
  window._E_ee = E_ee;
  window._E_KK = E_KK;
  window._dipole_au = dipole_au;
  window._dipole_D = dipole_D;

  if (!isFinite(E)) { gpuError = "LOBPCG instability"; return; }
  console.log("LOBPCG step " + tStep + ": E=" + E.toFixed(6) + " (" + lastMs.toFixed(0) + "ms)");
}

async function moveNuclei(gpuForces) {
  // Start with electron density gradient forces from GPU
  for (let a = 0; a < NELEC; a++) {
    // A BARE NUCLEUS (Z=0, Z_nuc>0) is a real object here -- proton_transfer.html models H+ exactly
    // that way -- and it must feel a force. Testing Z alone zeroed it, so a bare proton released
    // under dynamics never moved: force identically [0,0,0] through 100 nuclear steps. The force
    // readback path at 4255 already uses the correct test, (Z>0 || Z_nuc>0); these two disagreed.
    if (Z[a] === 0 && !(window.USER_BARE_NUCLEI_MOVE && (Z_nuc[a] || 0) > 0)) {
      nucForce[a] = [0,0,0]; nucForceElec[a] = [0,0,0]; continue;
    }
    nucForce[a] = [gpuForces[a*3], gpuForces[a*3+1], gpuForces[a*3+2]];
    nucForceElec[a] = [gpuForces[a*3], gpuForces[a*3+1], gpuForces[a*3+2]];
  }

  // Add nuclear-nuclear (kernel-kernel) Coulomb repulsion forces using unique nuclei
  // F_A += sum_{B≠A} Z_eff_A * Z_eff_B * (R_A - R_B) / |R_A - R_B|^3
  for (let a = 0; a < uniqueNuclei.length; a++) {
    const ea = uniqueNuclei[a].elecIndices[0];
    let fx = 0, fy = 0, fz = 0;
    for (let b = 0; b < uniqueNuclei.length; b++) {
      if (b === a) continue;
      const eb = uniqueNuclei[b].elecIndices[0];
      const dx = (nucPos[ea][0] - nucPos[eb][0]) * hGrid;
      const dy = (nucPos[ea][1] - nucPos[eb][1]) * hGrid;
      const dz = (nucPos[ea][2] - nucPos[eb][2]) * hGrid;
      const r2 = dx*dx + dy*dy + dz*dz + hGrid*hGrid;
      const r = Math.sqrt(r2);
      const inv_r3 = 1.0 / (r * r2);
      fx += uniqueNuclei[a].Z_eff * uniqueNuclei[b].Z_eff * dx * inv_r3;
      fy += uniqueNuclei[a].Z_eff * uniqueNuclei[b].Z_eff * dy * inv_r3;
      fz += uniqueNuclei[a].Z_eff * uniqueNuclei[b].Z_eff * dz * inv_r3;
    }
    // Apply same force to all electrons of this nucleus
    for (const e of uniqueNuclei[a].elecIndices) {
      nucForce[e][0] += fx;
      nucForce[e][1] += fy;
      nucForce[e][2] += fz;
    }
  }

  // Add user-supplied external forces per atom (in atomic units, Ha/Bohr).
  // window.USER_EXTERNAL_FORCE = [[Fx, Fy, Fz], ...] indexed by atom.
  // null/undefined entries leave that atom unchanged. Applied to BOTH nucForce
  // (used by the integrator) and nucForceTotal (used for display readout).
  if (window.USER_EXTERNAL_FORCE) {
    const extF = window.USER_EXTERNAL_FORCE;
    let countApplied = 0, sumFxApplied = 0, firstExtIdx = -1;
    for (let a = 0; a < extF.length && a < NELEC; a++) {
      const f = extF[a];
      if (f && nucForce[a]) {
        nucForce[a][0] += f[0] || 0;
        nucForce[a][1] += f[1] || 0;
        nucForce[a][2] += f[2] || 0;
        if (f[0] || f[1] || f[2]) {
          countApplied++; sumFxApplied += f[0] || 0;
          if (firstExtIdx < 0) firstExtIdx = a;
        }
      }
      if (f && nucForceTotal[a]) {
        nucForceTotal[a][0] += f[0] || 0;
        nucForceTotal[a][1] += f[1] || 0;
        nucForceTotal[a][2] += f[2] || 0;
      }
    }
    // Expose for diagnostic readout
    window._extForceApplied = { count: countApplied, sumFx: sumFxApplied };
    // Debug snapshot of first force-loaded atom — captured BEFORE dynamics step
    if (firstExtIdx >= 0) {
      window._extDebug = {
        idx: firstExtIdx,
        F: [nucForce[firstExtIdx][0], nucForce[firstExtIdx][1], nucForce[firstExtIdx][2]],
        Vbefore: [nucVel[firstExtIdx][0], nucVel[firstExtIdx][1], nucVel[firstExtIdx][2]],
        Pbefore: [nucPos[firstExtIdx][0], nucPos[firstExtIdx][1], nucPos[firstExtIdx][2]],
        Z: Z[firstExtIdx],
        Z_nuc: Z_nuc[firstExtIdx],
        frozen: (window.USER_FROZEN_ATOMS || []).indexOf(firstExtIdx) >= 0,
      };
    }
  }

  // Zero out forces on hinge atoms (free pivot)
  if (window.USER_HINGE_ATOMS) {
    for (const a of window.USER_HINGE_ATOMS) {
      if (a < NELEC) nucForce[a] = [0, 0, 0];
    }
  }

  console.log("Forces (elec+nuc): " + nucForce.filter((_,i) => Z[i]>0).map((f,i) =>
    atomLabels[i]+"=("+f.map(x=>x.toExponential(3)).join(",")+")").join(" "));

  // Log net force on each branch for fold analysis (before elastic update)
  if (window.USER_FOLD_ATOMS) {
    const fa = window.USER_FOLD_ATOMS;
    const hingeAtom = fa[1];
    let s1fx=0, s1fy=0, s2fx=0, s2fy=0;
    let s1n=0, s2n=0;
    for (let a = 0; a < NELEC; a++) {
      if (Z[a] === 0) continue;
      if (a < hingeAtom) { s1fx += nucForce[a][0]; s1fy += nucForce[a][1]; s1n++; }
      else { s2fx += nucForce[a][0]; s2fy += nucForce[a][1]; s2n++; }
    }
    let s1cx=0, s1cy=0, s2cx=0, s2cy=0;
    for (let a = 0; a < NELEC; a++) {
      if (Z[a] === 0) continue;
      if (a < hingeAtom) { s1cx += nucPos[a][0]; s1cy += nucPos[a][1]; }
      else { s2cx += nucPos[a][0]; s2cy += nucPos[a][1]; }
    }
    s1cx /= s1n; s1cy /= s1n; s2cx /= s2n; s2cy /= s2n;
    const dx12 = s2cx - s1cx, dy12 = s2cy - s1cy;
    const d12 = Math.sqrt(dx12*dx12 + dy12*dy12);
    const s1proj = (s1fx * (-dx12) + s1fy * (-dy12)) / d12;
    const s2proj = (s2fx * dx12 + s2fy * dy12) / d12;
    const netUnfold = s1proj + s2proj;
    window._foldNetUnfold = netUnfold;
    window._foldS1proj = s1proj;
    window._foldS2proj = s2proj;
    console.log("FOLD FORCES: NET=" + netUnfold.toExponential(3) + (netUnfold > 0 ? " UNFOLDING" : " FOLDING"));
  }

  // Classical MD: bonds + angles + quantum forces, then full restart
  const cmd = window.USER_CLASSICAL_MD;
  const eb = window.USER_ELASTIC_BACKBONE; // keep for backward compat
  if (cmd && cmd.caIndices) {
    const mdSteps = cmd.mdSteps;
    const mdDt = cmd.mdDt;

    // Coarse-grained approach: move Ca atoms by per-residue net quantum force
    // then SHAKE Ca-Ca distances, then rebuild all atoms from Ca + offsets

    // Need residue groups and Ca indices — reuse from config or detect
    const caIdx = cmd.caIndices;
    const groups = cmd.groups;
    const offsets = cmd.offsets;
    const nRes = caIdx.length;

    // 1. Sum quantum forces per residue
    const resFx = new Array(nRes).fill(0);
    const resFy = new Array(nRes).fill(0);
    const resFz = new Array(nRes).fill(0);
    for (let g = 0; g < nRes; g++) {
      for (const a of groups[g]) {
        if (a < NELEC && Z[a] > 0) {
          resFx[g] += nucForce[a][0];
          resFy[g] += nucForce[a][1];
          resFz[g] += nucForce[a][2];
        }
      }
    }

    // SASA hydrophobic pressure: exposed residues get inward force toward centroid
    const sasa = window.USER_SASA;
    if (sasa) {
      const probeR = sasa.probeRadius || 15.0;  // neighbor cutoff in grid units
      const gamma = sasa.gamma || 0.5;           // surface tension (force scale)
      const maxNeighbors = sasa.maxNeighbors || 6; // fully buried threshold

      // Protein centroid (Ca atoms only)
      let cx = 0, cy = 0, cz = 0;
      for (let g = 0; g < nRes; g++) {
        cx += nucPos[caIdx[g]][0];
        cy += nucPos[caIdx[g]][1];
        cz += nucPos[caIdx[g]][2];
      }
      cx /= nRes; cy /= nRes; cz /= nRes;

      // Per-residue: count neighbors, compute exposure, add inward force
      for (let g = 0; g < nRes; g++) {
        let neighbors = 0;
        const px = nucPos[caIdx[g]][0], py = nucPos[caIdx[g]][1], pz = nucPos[caIdx[g]][2];
        for (let h = 0; h < nRes; h++) {
          if (h === g) continue;
          const dx = nucPos[caIdx[h]][0] - px;
          const dy = nucPos[caIdx[h]][1] - py;
          const dz = nucPos[caIdx[h]][2] - pz;
          if (dx*dx + dy*dy + dz*dz < probeR * probeR) neighbors++;
        }
        // Exposure: 1 = fully exposed, 0 = fully buried
        const exposure = Math.max(0, 1 - neighbors / maxNeighbors);
        if (exposure > 0) {
          // Force toward centroid, proportional to exposure
          const dx = cx - px, dy = cy - py, dz = cz - pz;
          const d = Math.sqrt(dx*dx + dy*dy + dz*dz) + 0.01;
          resFx[g] += gamma * exposure * dx / d;
          resFy[g] += gamma * exposure * dy / d;
          resFz[g] += gamma * exposure * dz / d;
        }
      }
      if (phaseSteps % 500 === 0) {
        console.log("SASA: gamma=" + gamma + " probeR=" + probeR);
      }
    }

    // 2. Move residues — mode-dependent
    if (cmd.mode === 'translate') {
      // Per-residue rigid translation: each residue group moves by its net force (3D)
      // Pin first residue only — chain can compress from free end
      const pinEnds = cmd.pinEnds !== false; // default true
      const maxDisp = 1.0; // max displacement per step (grid cells)
      // During contact-driven folding, dampen quantum repulsion so biases can work
      let qDamp = 1.0;
      if (cmd.contactBias) {
        // Check if any contacts are far from target — if so, dampen quantum forces
        const cb = cmd.contactBias;
        let maxExcess = 0;
        const allPairs = [].concat(cb.hbonds || [], cb.contacts || []);
        for (const p of allPairs) {
          let dx = nucPos[p.b][0]-nucPos[p.a][0], dy = nucPos[p.b][1]-nucPos[p.a][1], dz = nucPos[p.b][2]-nucPos[p.a][2];
          let distAu = Math.sqrt(dx*dx+dy*dy+dz*dz) * hGrid;
          let excess = (distAu - p.target) / p.target;
          if (excess > maxExcess) maxExcess = excess;
        }
        // Scale: if worst contact is >2x target, zero quantum; if >1.5x, 10%; etc.
        if (maxExcess > 1.0) qDamp = 0.0;
        else if (maxExcess > 0.5) qDamp = 0.1;
        else if (maxExcess > 0.2) qDamp = 0.5;
        // else full quantum forces (contacts nearly formed)
      }
      for (let g = 0; g < nRes; g++) {
        // End damping: scale down forces on terminal residues instead of freezing
        const pinN = (typeof pinEnds === 'number') ? pinEnds : (pinEnds === true ? 2 : 0);
        let endDamp = 1.0;
        if (pinN > 0) {
          const distFromEnd = Math.min(g, nRes - 1 - g);
          if (distFromEnd < pinN) endDamp = (distFromEnd + 1) / (pinN + 1); // gradual: 0.25, 0.5, 0.75...
        }
        let dx = resFx[g] * forceScale * mdDt * 0.01 * endDamp * qDamp;
        let dy = resFy[g] * forceScale * mdDt * 0.01 * endDamp * qDamp;
        let dz = resFz[g] * forceScale * mdDt * 0.01 * endDamp * qDamp;
        let mag = Math.sqrt(dx*dx + dy*dy + dz*dz);
        if (mag > maxDisp) { dx *= maxDisp/mag; dy *= maxDisp/mag; dz *= maxDisp/mag; }
        for (const a of groups[g]) {
          if (a >= NELEC || Z[a] === 0) continue;
          nucPos[a][0] += dx;
          nucPos[a][1] += dy;
          nucPos[a][2] += dz;
        }
      }
      // C-term OH follows last residue
      if (groups.length > nRes) {
        let dx = resFx[nRes-1] * forceScale * mdDt * 0.01;
        let dy = resFy[nRes-1] * forceScale * mdDt * 0.01;
        let dz = resFz[nRes-1] * forceScale * mdDt * 0.01;
        let mag = Math.sqrt(dx*dx + dy*dy + dz*dz);
        if (mag > maxDisp) { dx *= maxDisp/mag; dy *= maxDisp/mag; dz *= maxDisp/mag; }
        for (const a of groups[nRes]) {
          if (a >= NELEC || Z[a] === 0) continue;
          nucPos[a][0] += dx;
          nucPos[a][1] += dy;
          nucPos[a][2] += dz;
        }
      }
      // Helical constraint: as chain compresses, rotate residues around axis
      // Alpha helix: 100° per residue around z-axis
      if (cmd.helicalBias) {
        // Find chain axis (first Ca to last Ca)
        const ca0 = nucPos[caIdx[0]], caL = nucPos[caIdx[nRes-1]];
        let hax = caL[0]-ca0[0], hay = caL[1]-ca0[1], haz = caL[2]-ca0[2];
        let haLen = Math.sqrt(hax*hax+hay*hay+haz*haz) + 1e-10;
        hax /= haLen; hay /= haLen; haz /= haLen;
        // Centroid of chain
        let ccx=0, ccy=0, ccz=0;
        for (let g = 0; g < nRes; g++) {
          ccx += nucPos[caIdx[g]][0]; ccy += nucPos[caIdx[g]][1]; ccz += nucPos[caIdx[g]][2];
        }
        ccx /= nRes; ccy /= nRes; ccz /= nRes;

        const idealAnglePerRes = (2 * Math.PI / 3.6); // 100° in radians
        const idealRadiusGrid = (cmd.helicalBias.idealRadius || 4.35) / hGrid;
        const biasStrength = cmd.helicalBias.strength || 0.02;

        for (let g = 1; g < nRes; g++) { // skip pinned res 0
          const ca = nucPos[caIdx[g]];
          // Project Ca onto axis to get axial position
          let rx = ca[0]-ccx, ry = ca[1]-ccy, rz = ca[2]-ccz;
          let axialProj = rx*hax + ry*hay + rz*haz;
          // Perpendicular vector from axis to Ca
          let px = rx - axialProj*hax;
          let py = ry - axialProj*hay;
          let pz = rz - axialProj*haz;
          let pLen = Math.sqrt(px*px + py*py + pz*pz) + 1e-10;

          // Target angle for this residue
          let targetAngle = g * idealAnglePerRes;
          // Target position: on helix at idealRadius from axis
          // Use axis-perpendicular plane basis vectors
          // e1 = initial perp direction of res 1, e2 = axis × e1
          // Simplified: nudge radially outward if too close to axis
          let radialForce = (idealRadiusGrid - pLen) * biasStrength;
          let nudgeX = (px / pLen) * radialForce;
          let nudgeY = (py / pLen) * radialForce;
          let nudgeZ = (pz / pLen) * radialForce;

          for (const a of groups[g]) {
            if (a >= NELEC || Z[a] === 0) continue;
            nucPos[a][0] += nudgeX;
            nucPos[a][1] += nudgeY;
            nucPos[a][2] += nudgeZ;
          }
        }
      }

      // SHAKE: enforce min/max Ca-Ca distance to prevent over-compression
      // Target Ca-Ca ~ 3.8 A = 7.18 au; allow ±30%
      const targetCaCa = (cmd.targetCaCa || 7.18) / hGrid; // in grid cells
      const shakeTol = cmd.shakeTolerance || 0.15; // ±15% default
      const minCaCa = targetCaCa * (1 - shakeTol);
      const maxCaCa = targetCaCa * (1 + shakeTol);
      for (let iter = 0; iter < 5; iter++) {
        for (let g = 0; g < nRes - 1; g++) {
          const a1 = caIdx[g], a2 = caIdx[g+1];
          let dx = nucPos[a2][0] - nucPos[a1][0];
          let dy = nucPos[a2][1] - nucPos[a1][1];
          let dz = nucPos[a2][2] - nucPos[a1][2];
          let dist = Math.sqrt(dx*dx + dy*dy + dz*dz);
          if (dist < minCaCa || dist > maxCaCa) {
            let target = dist < minCaCa ? minCaCa : maxCaCa;
            let corr = (target - dist) / (2 * dist + 1e-10);
            let cx = dx * corr, cy = dy * corr, cz = dz * corr;
            // Move both Ca and their entire residue groups
            for (const a of groups[g]) {
              if (a >= NELEC || Z[a] === 0) continue;
              nucPos[a][0] -= cx; nucPos[a][1] -= cy; nucPos[a][2] -= cz;
            }
            for (const a of groups[g+1]) {
              if (a >= NELEC || Z[a] === 0) continue;
              nucPos[a][0] += cx; nucPos[a][1] += cy; nucPos[a][2] += cz;
            }
          }
        }
      }

      // Steric repulsion: prevent non-bonded Ca atoms from getting too close
      // Mimics van der Waals excluded volume — pushes apart residues closer than minNB
      {
        const minNB_au = 3.0;  // minimum non-bonded Ca-Ca distance in Å
        const minNB = minNB_au * 1.8897 / hGrid;  // in grid cells
        const stericStr = 0.5;  // grid cells per step repulsion
        for (let g1 = 0; g1 < nRes; g1++) {
          for (let g2 = g1 + 2; g2 < nRes; g2++) {  // skip bonded neighbors (g1±1)
            const a1 = caIdx[g1], a2 = caIdx[g2];
            let dx = nucPos[a2][0] - nucPos[a1][0];
            let dy = nucPos[a2][1] - nucPos[a1][1];
            let dz = nucPos[a2][2] - nucPos[a1][2];
            let dist = Math.sqrt(dx*dx + dy*dy + dz*dz) + 1e-10;
            if (dist < minNB) {
              let push = stericStr * (minNB - dist) / dist;
              let px = dx * push * 0.5, py = dy * push * 0.5, pz = dz * push * 0.5;
              for (const a of groups[g1]) {
                if (a >= NELEC || Z[a] === 0) continue;
                nucPos[a][0] -= px; nucPos[a][1] -= py; nucPos[a][2] -= pz;
              }
              for (const a of groups[g2]) {
                if (a >= NELEC || Z[a] === 0) continue;
                nucPos[a][0] += px; nucPos[a][1] += py; nucPos[a][2] += pz;
              }
            }
          }
        }
      }

      // Contact bias: targeted attractions for H-bonds and hydrophobic contacts
      if (cmd.contactBias) {
        const cb = cmd.contactBias;
        const hbStr = (cb.hbondStrength || 0.5) ;
        const ctStr = (cb.contactStrength || 1.0);

        // Helper: apply pairwise attractive bias between two atoms
        // Moves the residue groups containing each atom toward each other
        function applyPairBias(atomA, atomB, targetAu, strength) {
          let dx = nucPos[atomB][0] - nucPos[atomA][0];
          let dy = nucPos[atomB][1] - nucPos[atomA][1];
          let dz = nucPos[atomB][2] - nucPos[atomA][2];
          let distGrid = Math.sqrt(dx*dx + dy*dy + dz*dz) + 1e-10;
          let distAu = distGrid * hGrid;
          if (distAu <= targetAu) return distAu; // already close enough
          let excess = (distAu - targetAu) / distAu;
          let nudge = strength * excess;
          let nx = dx / distGrid * nudge, ny = dy / distGrid * nudge, nz = dz / distGrid * nudge;
          // Find which residue groups these atoms belong to
          let gA = -1, gB = -1;
          for (let g = 0; g < groups.length; g++) {
            if (groups[g].indexOf(atomA) >= 0) gA = g;
            if (groups[g].indexOf(atomB) >= 0) gB = g;
          }
          if (gA >= 0) {
            for (const a of groups[gA]) {
              if (a >= NELEC || Z[a] === 0) continue;
              nucPos[a][0] += nx * 0.5; nucPos[a][1] += ny * 0.5; nucPos[a][2] += nz * 0.5;
            }
          }
          if (gB >= 0) {
            for (const a of groups[gB]) {
              if (a >= NELEC || Z[a] === 0) continue;
              nucPos[a][0] -= nx * 0.5; nucPos[a][1] -= ny * 0.5; nucPos[a][2] -= nz * 0.5;
            }
          }
          return distAu;
        }

        // H-bond biases
        let hbLog = [];
        if (cb.hbonds) {
          for (const hb of cb.hbonds) {
            let d = applyPairBias(hb.a, hb.b, hb.target, hbStr);
            hbLog.push(hb.label + "=" + (d * 0.529177).toFixed(1));
          }
        }
        // Hydrophobic contact biases
        let ctLog = [];
        if (cb.contacts) {
          for (const ct of cb.contacts) {
            let d = applyPairBias(ct.a, ct.b, ct.target, ctStr);
            ctLog.push(ct.label + "=" + (d * 0.529177).toFixed(1));
          }
        }

        // Compute and report Rg
        let cmx = 0, cmy = 0, cmz = 0;
        for (let g = 0; g < nRes; g++) { cmx += nucPos[caIdx[g]][0]; cmy += nucPos[caIdx[g]][1]; cmz += nucPos[caIdx[g]][2]; }
        cmx /= nRes; cmy /= nRes; cmz /= nRes;
        let rg2 = 0;
        for (let g = 0; g < nRes; g++) { let ddx = nucPos[caIdx[g]][0]-cmx, ddy = nucPos[caIdx[g]][1]-cmy, ddz = nucPos[caIdx[g]][2]-cmz; rg2 += ddx*ddx+ddy*ddy+ddz*ddz; }
        let rgAu = Math.sqrt(rg2 / nRes) * hGrid;
        window._compactRg = rgAu;
        window._compactTargetRg = 0; // no global target, contact-driven

        if (nucStepCount % 5 === 0) console.log("CONTACTS: Rg=" + (rgAu*0.529177).toFixed(1) + "A  HB:[" + hbLog.join(" ") + "]  CT:[" + ctLog.join(" ") + "]");
      }

      console.log("TRANSLATE MD: " + nRes + " residues, forces=" +
        resFx.map((f,i) => "(" + f.toExponential(1) + "," + resFy[i].toExponential(1) + "," + resFz[i].toExponential(1) + ")").join(" "));
    } else {
      // Default: Two rigid strands pivoting at hinge (for hairpin folding)
      const hingeRes = cmd.hingeRes || Math.floor(nRes/2);
      const hingeX = (nucPos[caIdx[hingeRes-1]][0] + nucPos[caIdx[hingeRes]][0]) / 2;
      const hingeY = (nucPos[caIdx[hingeRes-1]][1] + nucPos[caIdx[hingeRes]][1]) / 2;

      let torque1 = 0, torque2 = 0;
      for (let g = 0; g < hingeRes; g++) {
        const rx = nucPos[caIdx[g]][0] - hingeX;
        const ry = nucPos[caIdx[g]][1] - hingeY;
        torque1 += rx * resFy[g] - ry * resFx[g];
      }
      for (let g = hingeRes; g < nRes; g++) {
        const rx = nucPos[caIdx[g]][0] - hingeX;
        const ry = nucPos[caIdx[g]][1] - hingeY;
        torque2 += rx * resFy[g] - ry * resFx[g];
      }

      const maxAngle = 0.02;
      let dTheta1 = torque1 * forceScale * mdDt * 0.0001;
      let dTheta2 = torque2 * forceScale * mdDt * 0.0001;
      dTheta1 = Math.max(-maxAngle, Math.min(maxAngle, dTheta1));
      dTheta2 = Math.max(-maxAngle, Math.min(maxAngle, dTheta2));

      const cos1 = Math.cos(dTheta1), sin1 = Math.sin(dTheta1);
      for (let g = 0; g < hingeRes; g++) {
        for (const a of groups[g]) {
          if (a >= NELEC || Z[a] === 0) continue;
          const rx = nucPos[a][0] - hingeX;
          const ry = nucPos[a][1] - hingeY;
          nucPos[a][0] = hingeX + rx * cos1 - ry * sin1;
          nucPos[a][1] = hingeY + rx * sin1 + ry * cos1;
        }
      }
      const cos2 = Math.cos(dTheta2), sin2 = Math.sin(dTheta2);
      for (let g = hingeRes; g < nRes; g++) {
        for (const a of groups[g]) {
          if (a >= NELEC || Z[a] === 0) continue;
          const rx = nucPos[a][0] - hingeX;
          const ry = nucPos[a][1] - hingeY;
          nucPos[a][0] = hingeX + rx * cos2 - ry * sin2;
          nucPos[a][1] = hingeY + rx * sin2 + ry * cos2;
        }
      }
      if (groups.length > nRes) {
        for (const a of groups[nRes]) {
          if (a >= NELEC || Z[a] === 0) continue;
          const rx = nucPos[a][0] - hingeX;
          const ry = nucPos[a][1] - hingeY;
          nucPos[a][0] = hingeX + rx * cos2 - ry * sin2;
          nucPos[a][1] = hingeY + rx * sin2 + ry * cos2;
        }
      }
      console.log("RIGID STRANDS: torque1=" + torque1.toExponential(2) +
        " torque2=" + torque2.toExponential(2) +
        " dTheta1=" + (dTheta1*180/Math.PI).toFixed(3) + "° dTheta2=" + (dTheta2*180/Math.PI).toFixed(3) + "°");
    }

    // Boundary clamp (3D)
    for (let a = 0; a < NELEC; a++) {
      if (Z[a] === 0) continue;
      nucPos[a][0] = Math.max(5, Math.min(NN - 5, nucPos[a][0]));
      nucPos[a][1] = Math.max(5, Math.min(NN - 5, nucPos[a][1]));
      nucPos[a][2] = Math.max(5, Math.min(NN - 5, nucPos[a][2]));
    }

    console.log("CLASSICAL MD: SHAKE + offsets, " + nRes + " residues — FULL RESTART");
    nucStepCount++;

    // Full restart: re-initialize wavefunctions, labels, K, P from scratch
    fillAtomBuf();

    // Clear K, labels, U, P
    const clrEnc = device.createCommandEncoder();
    clrEnc.clearBuffer(K_buf);
    clrEnc.clearBuffer(labelBuf);
    clrEnc.clearBuffer(U_buf[0]);
    clrEnc.clearBuffer(P_buf[0]);
    device.queue.submit([clrEnc.finish()]);
    if (localSeedP) { localSeedP(); LOC.need = true; }   // LOCAL path: re-seed with the moved nuclei, new boxes

    // Clear bestR2
    const bU = new Float32Array(S3);
    bU.fill(0.0);
    device.queue.writeBuffer(bestR2Buf, 0, bU);

    // Batched init: recompute K and assign labels
    const nBatches = Math.ceil(NELEC / INIT_BATCH);
    for (let b = 0; b < nBatches; b++) {
      const start = b * INIT_BATCH;
      const count = Math.min(INIT_BATCH, NELEC - start);
      device.queue.writeBuffer(initRangeBuf, 0, new Uint32Array([start, count, 0, 0]));
      const enc = device.createCommandEncoder();
      const ip = enc.beginComputePass();
      ip.setPipeline(gpuInitAccumPL);
      ip.setBindGroup(0, gpuInitAccumBG);
      dispatchLinear(ip, S3);
      ip.end();
      device.queue.submit([enc.finish()]);
    }

    await addExtK();
    // Final pass: set U and P from bestR2
    {
      const enc = device.createCommandEncoder();
      const ip = enc.beginComputePass();
      ip.setPipeline(gpuInitFinalPL);
      ip.setBindGroup(0, gpuInitFinalBG);
      dispatchLinear(ip, S3);
      ip.end();
      device.queue.submit([enc.finish()]);
    }

    // Copy U[0] to U[1]
    {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(U_buf[0], 0, U_buf[1], 0, S3 * 4);
      device.queue.submit([enc.finish()]);
    }

    await device.queue.onSubmittedWorkDone();

    // Reset step counter so it runs N_MOVE steps before next force computation
    tStep = 0;
    phaseSteps = 0;

    return; // skip normal per-atom dynamics
  }

  // Log net force on each branch for fold analysis
  if (window.USER_FOLD_ATOMS) {
    const fa = window.USER_FOLD_ATOMS; // [strand1_end, hinge, strand2_end]
    // Strand1 atoms: indices 0..44 (residues 0-5), Strand2: 45..86 (residues 6-11)
    const hingeAtom = fa[1]; // atom 45
    let s1fx=0, s1fy=0, s2fx=0, s2fy=0;
    let s1n=0, s2n=0;
    for (let a = 0; a < NELEC; a++) {
      if (Z[a] === 0) continue;
      if (a < hingeAtom) { s1fx += nucForce[a][0]; s1fy += nucForce[a][1]; s1n++; }
      else { s2fx += nucForce[a][0]; s2fy += nucForce[a][1]; s2n++; }
    }
    // Compute center of mass of each strand
    let s1cx=0, s1cy=0, s2cx=0, s2cy=0;
    for (let a = 0; a < NELEC; a++) {
      if (Z[a] === 0) continue;
      if (a < hingeAtom) { s1cx += nucPos[a][0]; s1cy += nucPos[a][1]; s1n; }
      else { s2cx += nucPos[a][0]; s2cy += nucPos[a][1]; s2n; }
    }
    s1cx /= s1n; s1cy /= s1n; s2cx /= s2n; s2cy /= s2n;
    // Vector from strand1 COM to strand2 COM
    const dx12 = s2cx - s1cx, dy12 = s2cy - s1cy;
    const d12 = Math.sqrt(dx12*dx12 + dy12*dy12);
    // Project net forces along inter-strand axis (positive = strands moving apart = unfolding)
    const s1proj = (s1fx * (-dx12) + s1fy * (-dy12)) / d12; // strand1 force away from strand2
    const s2proj = (s2fx * dx12 + s2fy * dy12) / d12;       // strand2 force away from strand1
    const netUnfold = s1proj + s2proj; // positive = unfolding, negative = folding
    window._foldNetUnfold = netUnfold;
    window._foldS1proj = s1proj;
    window._foldS2proj = s2proj;
    console.log("FOLD FORCES: strand1=(" + s1fx.toExponential(3) + "," + s1fy.toExponential(3) +
      ") strand2=(" + s2fx.toExponential(3) + "," + s2fy.toExponential(3) +
      ") | along axis: s1=" + s1proj.toExponential(3) + " s2=" + s2proj.toExponential(3) +
      " | NET=" + netUnfold.toExponential(3) + (netUnfold > 0 ? " UNFOLDING" : " FOLDING"));
  }

  // If USER_RIGID_GROUPS defined, move each group as rigid body (average force)
  // Format: [[a0,a1,...], [a2,a3,...], ...] — atom indices per group
  const rigidGroups = window.USER_RIGID_GROUPS;

  // Harmonic bond-length constraints: V = ½·k·(r-r0)² for each [i, j, r0, k].
  // USER_BOND_CONSTRAINTS = [[i, j, r0_au, k_Ha/au²], ...]
  const bondConstraints = window.USER_BOND_CONSTRAINTS;
  if (bondConstraints && bondConstraints.length > 0) {
    for (let bc = 0; bc < bondConstraints.length; bc++) {
      const i1 = bondConstraints[bc][0], i2 = bondConstraints[bc][1];
      const r0 = bondConstraints[bc][2], kBond = bondConstraints[bc][3];
      const rx = (nucPos[i1][0] - nucPos[i2][0]) * hGrid;
      const ry = (nucPos[i1][1] - nucPos[i2][1]) * hGrid;
      const rz = (nucPos[i1][2] - nucPos[i2][2]) * hGrid;
      const r = Math.sqrt(rx*rx + ry*ry + rz*rz);
      if (r < 1e-8) continue;
      const ux = rx/r, uy = ry/r, uz = rz/r;
      const f = -kBond * (r - r0);  // restoring magnitude (negative if stretched)
      nucForce[i1][0] += f * ux; nucForce[i1][1] += f * uy; nucForce[i1][2] += f * uz;
      nucForce[i2][0] -= f * ux; nucForce[i2][1] -= f * uy; nucForce[i2][2] -= f * uz;
    }
  }

  // Harmonic H-O-H angle restoring force: V = ½·k·(θ−θ0)² per water triplet.
  // Prevents drift of water's bend angle away from 104.5° in reduced-O models.
  const triplets = window.USER_WATER_TRIPLETS;
  if (triplets && triplets.length > 0) {
    const theta0 = (window.USER_HOH_EQ || 104.5) * Math.PI / 180;
    const kBend = window.USER_BEND_K !== undefined ? window.USER_BEND_K : 1.5;  // Ha/rad²
    for (let t = 0; t < triplets.length; t++) {
      const o = triplets[t][0], h1 = triplets[t][1], h2 = triplets[t][2];
      const r1x = (nucPos[h1][0] - nucPos[o][0]) * hGrid;
      const r1y = (nucPos[h1][1] - nucPos[o][1]) * hGrid;
      const r1z = (nucPos[h1][2] - nucPos[o][2]) * hGrid;
      const r3x = (nucPos[h2][0] - nucPos[o][0]) * hGrid;
      const r3y = (nucPos[h2][1] - nucPos[o][1]) * hGrid;
      const r3z = (nucPos[h2][2] - nucPos[o][2]) * hGrid;
      const d1 = Math.sqrt(r1x*r1x + r1y*r1y + r1z*r1z);
      const d3 = Math.sqrt(r3x*r3x + r3y*r3y + r3z*r3z);
      if (d1 < 1e-6 || d3 < 1e-6) continue;
      const u1x = r1x/d1, u1y = r1y/d1, u1z = r1z/d1;
      const u3x = r3x/d3, u3y = r3y/d3, u3z = r3z/d3;
      let cos = u1x*u3x + u1y*u3y + u1z*u3z;
      if (cos > 0.9999) cos = 0.9999;
      if (cos < -0.9999) cos = -0.9999;
      const theta = Math.acos(cos);
      const sinT = Math.sin(theta);
      if (sinT < 1e-6) continue;
      const coeff = kBend * (theta - theta0) / sinT;
      const f1x = coeff * (u3x - cos*u1x) / d1;
      const f1y = coeff * (u3y - cos*u1y) / d1;
      const f1z = coeff * (u3z - cos*u1z) / d1;
      const f3x = coeff * (u1x - cos*u3x) / d3;
      const f3y = coeff * (u1y - cos*u3y) / d3;
      const f3z = coeff * (u1z - cos*u3z) / d3;
      nucForce[h1][0] += f1x; nucForce[h1][1] += f1y; nucForce[h1][2] += f1z;
      nucForce[h2][0] += f3x; nucForce[h2][1] += f3y; nucForce[h2][2] += f3z;
      nucForce[o][0]  -= (f1x + f3x);
      nucForce[o][1]  -= (f1y + f3y);
      nucForce[o][2]  -= (f1z + f3z);
    }
  }

  // Coincident groups (split siblings sharing one nucleus): sum member forces onto
  // the first member so the shared site feels the total force; others are snapped
  // back to it after integration. No-op unless USER_COINCIDENT_GROUPS is set.
  const coincGroups = window.USER_COINCIDENT_GROUPS;
  if (coincGroups) {
    for (const grp of coincGroups) {
      const g0 = grp[0];
      for (let gi = 1; gi < grp.length; gi++) {
        const gm = grp[gi];
        nucForce[g0][0] += nucForce[gm][0];
        nucForce[g0][1] += nucForce[gm][1];
        nucForce[g0][2] += nucForce[gm][2];
        nucForce[gm][0] = 0; nucForce[gm][1] = 0; nucForce[gm][2] = 0;
      }
    }
  }

  for (let sub = 0; sub < NUC_SUBSTEPS; sub++) {
    if (rigidGroups) {
      // Rigid group dynamics: average force over group, move all atoms together
      for (const group of rigidGroups) {
        let gfx = 0, gfy = 0, gfz = 0, totalMass = 0;
        for (const a of group) {
          if (a >= NELEC || Z[a] === 0) continue;
          gfx += nucForce[a][0];
          gfy += nucForce[a][1];
          gfz += nucForce[a][2];
          totalMass += nucMass(Z[a]);
        }
        if (totalMass === 0) continue;
        // Shared velocity for the group (use first atom's velocity as group velocity)
        const g0 = group[0];
        for (let d = 0; d < 3; d++) {
          const gf = d === 0 ? gfx : d === 1 ? gfy : gfz;
          nucVel[g0][d] += gf / totalMass * DT_NUC * forceScale;
          if (langevinKT <= 0) nucVel[g0][d] *= DAMPING;
          nucVel[g0][d] = Math.max(-MAX_VEL, Math.min(MAX_VEL, nucVel[g0][d]));
        }
        // Move all atoms in group by same displacement
        for (const a of group) {
          if (a >= NELEC || Z[a] === 0) continue;
          for (let d = 0; d < 3; d++) {
            nucPos[a][d] += nucVel[g0][d] * DT_NUC / hGrid;
            nucPos[a][d] = Math.max(5, Math.min(NN - 5, nucPos[a][d]));
          }
        }
      }
    } else {
      // Per-atom dynamics with optional thermostat
      const frozenAtoms = window.USER_FROZEN_ATOMS || [];
      // Optional shear body force: F_x = m · shearRate · (y - y_center).
      // Produces steady-state v_x ∝ (y - y_center) under Langevin damping.
      const shearRate = window.USER_SHEAR_RATE || 0;
      let shearYC = 0;
      if (shearRate !== 0) {
        let yS = 0, nS = 0;
        for (let a = 0; a < NELEC; a++) {
          if (Z[a] === 0 && Z_nuc[a] === 0) continue;
          if (frozenAtoms.indexOf(a) >= 0) continue;
          yS += nucPos[a][1]; nS++;
        }
        shearYC = nS > 0 ? yS / nS : 0;
        window._shearYC = shearYC;
      }
      for (let a = 0; a < NELEC; a++) {
        if (Z[a] === 0 && Z_nuc[a] === 0) continue;
        if (frozenAtoms.indexOf(a) >= 0) continue;
        const m = nucMass(Z_nuc[a] || Z[a]);
        if (shearRate !== 0) {
          // nucPos is in grid cells; multiply by hGrid to get au. F in Ha/au.
          const yA_au = (nucPos[a][1] - shearYC) * hGrid;
          const fShear = m * shearRate * yA_au;
          nucForce[a][0] += fShear;
          if (nucForceTotal[a]) nucForceTotal[a][0] += fShear;  // make visible in arrows
          // Work done by TOTAL force (electronic + nuclear + shear) this substep: F · v · dt.
          const dt_au = DT_NUC;
          const wDx = nucForce[a][0] * nucVel[a][0] * dt_au;
          const wDy = nucForce[a][1] * nucVel[a][1] * dt_au;
          const wDz = nucForce[a][2] * nucVel[a][2] * dt_au;
          window._shearWork = (window._shearWork || 0) + wDx + wDy + wDz;
        }
        if (window.USER_BROWNIAN) {
          // Overdamped Langevin: x_new = x + F·dt/γ + √(2 kT dt/γ)·gaussRand()
          const gammaBD = window.USER_BROWNIAN_GAMMA || 1.0;
          const driftCoeff = DT_NUC * forceScale / gammaBD;
          const noiseCoeff = Math.sqrt(2 * Math.max(langevinKT, 0) * DT_NUC / gammaBD);
          function gR_BD() { let u1 = Math.random(), u2 = Math.random(); return Math.sqrt(-2*Math.log(u1)) * Math.cos(2*Math.PI*u2); }
          for (let d = 0; d < 3; d++) {
            const dx = (nucForce[a][d] * driftCoeff + noiseCoeff * gR_BD()) / hGrid;
            nucPos[a][d] += dx;
            nucPos[a][d] = Math.max(5, Math.min(NN - 5, nucPos[a][d]));
          }
        } else {
          for (let d = 0; d < 3; d++) {
            nucVel[a][d] += nucForce[a][d] / m * DT_NUC * forceScale;
            if (langevinKT <= 0) nucVel[a][d] *= DAMPING;
            nucVel[a][d] = Math.max(-MAX_VEL, Math.min(MAX_VEL, nucVel[a][d]));
            nucPos[a][d] += nucVel[a][d] * DT_NUC / hGrid;
            nucPos[a][d] = Math.max(5, Math.min(NN - 5, nucPos[a][d]));
          }
        }
      }
      // Andersen thermostat: random velocity + position kicks (skipped when Brownian active)
      if (langevinKT > 0 && !window.USER_BROWNIAN) {
        function gaussRand() {
          let u1 = Math.random(), u2 = Math.random();
          return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        }
        const collisionRate = LANGEVIN_GAMMA;
        for (let a = 0; a < NELEC; a++) {
          if (Z[a] === 0 && Z_nuc[a] === 0) continue;
          if (frozenAtoms.indexOf(a) >= 0) continue;
          if (Math.random() < collisionRate) {
            const m = nucMass(Z_nuc[a] || Z[a]);
            const sigma_v = Math.sqrt(langevinKT / m);
            nucVel[a][0] = sigma_v * gaussRand();
            nucVel[a][1] = sigma_v * gaussRand();
            nucVel[a][2] = sigma_v * gaussRand();
            // Position kick: scale by USER_THERMAL_DISPLACEMENT (grid cells) if set,
            // otherwise use sigma_v * DT_NUC / hGrid (physically correct but tiny)
            const sigma_x = window.USER_THERMAL_KICK || (sigma_v * DT_NUC / hGrid);
            nucPos[a][0] += sigma_x * gaussRand();
            nucPos[a][1] += sigma_x * gaussRand();
            nucPos[a][2] += sigma_x * gaussRand();
            nucPos[a][0] = Math.max(5, Math.min(NN - 5, nucPos[a][0]));
            nucPos[a][1] = Math.max(5, Math.min(NN - 5, nucPos[a][1]));
            nucPos[a][2] = Math.max(5, Math.min(NN - 5, nucPos[a][2]));
          }
        }
      }
    }
  }

  // Snap coincident-group members back onto the shared site after integration.
  if (coincGroups) {
    for (const grp of coincGroups) {
      const g0 = grp[0];
      for (let gi = 1; gi < grp.length; gi++) {
        const gm = grp[gi];
        nucPos[gm][0] = nucPos[g0][0];
        nucPos[gm][1] = nucPos[g0][1];
        nucPos[gm][2] = nucPos[g0][2];
      }
    }
  }

  nucStepCount++;
  // Report temperature if thermostat active
  if (langevinKT > 0) {
    let _ke = 0, _na = 0;
    const _frozen = window.USER_FROZEN_ATOMS || [];
    for (let a = 0; a < NELEC; a++) {
      if (Z[a] === 0 && Z_nuc[a] === 0) continue;
      if (_frozen.indexOf(a) >= 0) continue;
      const _m = nucMass(Z_nuc[a] || Z[a]);
      _ke += 0.5 * _m * (nucVel[a][0]**2 + nucVel[a][1]**2 + nucVel[a][2]**2);
      _na++;
    }
    const _T = _na > 0 && _ke > 0 ? (2 * _ke / (3 * _na) * 315775) : 0;
    window._thermoT = _T;
    console.log("Nuc step " + nucStepCount + " T=" + _T.toFixed(0) + " K (target " + (langevinKT*315775).toFixed(0) + " K) KE=" + _ke.toExponential(3) + " nAtoms=" + _na + " NELEC=" + NELEC);
  } else {
    console.log("Nuc step " + nucStepCount + ": " +
      nucPos.filter((_, i) => Z[i] > 0).map(p => "(" + p.map(x => x.toFixed(2)).join(",") + ")").join(" "));
  }

  // Flag that atom positions changed — draw() will capture frame after rendering
  window._nucUpdated = true;
  window._nucPos = nucPos;   // expose current centre positions (grid coords) for readout

  // Update atomBuf with new positions, recompute K on GPU (batched, keep converged U, labels, P)
  fillAtomBuf();
  // Clear K, then re-accumulate in batches (single-pass 1000-atom shader times out on GPU)
  const clrEnc = device.createCommandEncoder();
  clrEnc.clearBuffer(K_buf);
  device.queue.submit([clrEnc.finish()]);
  const nBatches = Math.ceil(NELEC / INIT_BATCH);
  for (let b = 0; b < nBatches; b++) {
    const start = b * INIT_BATCH;
    const count = Math.min(INIT_BATCH, NELEC - start);
    device.queue.writeBuffer(initRangeBuf, 0, new Uint32Array([start, count, 0, 0]));
    const enc = device.createCommandEncoder();
    const kp = enc.beginComputePass();
    kp.setPipeline(gpuInitAccumPL);
    kp.setBindGroup(0, gpuInitAccumBG);
    dispatchLinear(kp, S3);
    kp.end();
    device.queue.submit([enc.finish()]);
  }
  await addExtK();
}

function draw() {
  background(0);
  noStroke();

  if (gpuError) {
    // Mirror it to localStorage as well as the canvas. The error is currently reachable ONLY as
    // canvas text, which an AppleScript driver cannot read -- AppleScript JS sees the DOM and
    // localStorage, never canvas pixels or page globals -- so a scripted run shows a frozen step
    // count and nothing else, which is exactly how the silent dynamics halt has presented. Done
    // here rather than in the catch at 6181 so it also covers the other routes that set gpuError:
    // numerical instability (4648), LOBPCG instability (5238), device lost (2924).
    // Same idiom as the existing __bufstate / __bufdispatch probes.
    try {
      if (localStorage.getItem('__gpuerror') !== gpuError) {
        localStorage.setItem('__gpuerror', gpuError);
        localStorage.setItem('__gpuerror_step', String(window._phaseSteps));
      }
    } catch (_) {}
    fill(200, 0, 0);
    textSize(11);
    text("GPU Error:", 10, 180);
    textSize(9);
    const lines = gpuError.match(/.{1,55}/g) || [gpuError];
    for (let i = 0; i < Math.min(lines.length, 8); i++) {
      text(lines[i], 10, 198 + i * 14);
    }
    return;
  }

  if (!gpuReady) {
    fill(255);
    if (initProgress > 0 && initProgress < 1) {
      text("Initializing " + NELEC + " atoms... " + Math.round(initProgress * 100) + "%", 10, 200);
      noFill(); stroke(255); rect(10, 210, 380, 10);
      fill(0, 255, 0); noStroke(); rect(10, 210, 380 * initProgress, 10);
    } else {
      text("Initializing WebGPU...", 10, 200);
    }
    return;
  }

  if (!computing && phase === 0) {
    computing = true;
    computePromise = (useLOBPCG ? doLOBPCGStep() : doSteps(STEPS_PER_FRAME)).then(() => {
      computing = false;
      phaseSteps += useLOBPCG ? LOBPCG_ITERS : STEPS_PER_FRAME;
      if (isFinite(E) && E < E_min) E_min = E;


      // Unfreeze boundary and perturb Z at specified step
      if (window.FREEZE_BOUNDARY && window.UNLOCK_AT_STEP && phaseSteps >= window.UNLOCK_AT_STEP) {
        window.FREEZE_BOUNDARY = false;
        console.log("=== Boundary unfrozen at step " + phaseSteps + " ===");
      }
      // FREEZE_AT_STEP (2026-12-02): free walls flicker cell by cell forever, and each flip throws the energy off by
      // ~0.01 Ha before psi re-relaxes (water, free O walls: sd 0.012 Ha). Freeze-then-converge: the walls move by
      // their rule (density continuity) up to this step, then the partition they reached is held fixed and psi is
      // converged on it, so energy and forces of that partition can be read without the flip transients.
      if (window.FREEZE_AT_STEP && !window._frozenAt && phaseSteps >= window.FREEZE_AT_STEP) {
        window.FREEZE_BOUNDARY = true; window._frozenAt = phaseSteps; window._cwin = [];
        if (window.USER_RC_FREE) console.log('RCFREE FINAL (r_c frozen with the walls) ' + (window._rcFreeLast || 'no update'));
        console.log("=== Boundary FROZEN at step " + phaseSteps + " (FREEZE_AT_STEP) ===");
      }
      if (window.PERTURB_Z_AT_STEP && phaseSteps >= window.PERTURB_Z_AT_STEP) {
        Z[0] = 1.01; Z[1] = 0.99;
        updateParamsBuf();
        console.log("=== Z perturbed to [1.01, 0.99] at step " + phaseSteps + " ===");
        delete window.PERTURB_Z_AT_STEP;
      }
      if (window.RESTORE_Z_AT_STEP && phaseSteps >= window.RESTORE_Z_AT_STEP) {
        Z[0] = 1; Z[1] = 1;
        updateParamsBuf();
        console.log("=== Z restored to [1, 1] at step " + phaseSteps + " ===");
        delete window.RESTORE_Z_AT_STEP;
      }

      // Auto-enable dynamics after convergence (skip if adaptive sweep)
      if (!dynamicsEnabled && !window.CONVERGENCE_THRESHOLD && !window.NO_AUTO_DYNAMICS && !(_MQ.get('nodyn') === '1') && phaseSteps >= 10000) {
        dynamicsEnabled = true;
        console.log("=== Dynamics auto-enabled at step " + phaseSteps + " ===");
      }

      if (!dynamicsEnabled && window._stopDrhoHit && phase === 0) {
        window._stopDrhoHit = false;
        console.log("=== CONVERGED (density rate < " + window.USER_STOP_DRHO + ") at step " + phaseSteps + ": <E>=" + E.toFixed(6)
          + " ===  T=" + E_T.toFixed(5) + " V_eK=" + E_eK.toFixed(5) + " V_ee=" + E_ee.toFixed(5) + " V_KK=" + E_KK.toFixed(5));
        phase = 1; window._cwin = [];
        if (window.onSweepDone) window.onSweepDone(E, phaseSteps, E_T, E_eK, E_ee, E_KK);
      } else
      // WINDOWED convergence (opt-in: window.CONVERGENCE_WINDOW = W steps). A free boundary never stops
      // flickering -- cells flip back and forth at the interface -- so E jumps ~1e-3 Ha every ~1000 steps
      // forever (H2 R=2 h=0.1: -1.1437..-1.1457 over 73k steps). The step-to-step test below then either
      // never fires (tight threshold) or fires early while T and V_eK still drift by 0.03 Ha (2e-4 stopped H2
      // at step 1450, E=-1.137, against -1.1362 fixed / -1.1445 free when truly settled). This compares the
      // MEAN over the last W steps with the mean over the W before, and reports the windowed means.
      // A boundary held frozen until UNLOCK_AT_STEP must not be declared converged before it has been released
      // and a full window has passed since (the frozen-phase plateau would stop the run).
      if (!dynamicsEnabled && window.CONVERGENCE_THRESHOLD && window.CONVERGENCE_WINDOW && phaseSteps > 200
          && !(window.UNLOCK_AT_STEP && phaseSteps < window.UNLOCK_AT_STEP + window.CONVERGENCE_WINDOW)
          && !(window.FREEZE_AT_STEP && phaseSteps < window.FREEZE_AT_STEP + window.CONVERGENCE_WINDOW)) {
        const W = window.CONVERGENCE_WINDOW;
        if (!window._cwin) window._cwin = [];
        window._cwin.push([phaseSteps, E, E_T, E_eK, E_ee, E_KK]);
        while (window._cwin.length && window._cwin[0][0] < phaseSteps - 2 * W) window._cwin.shift();
        const a = window._cwin.filter(x => x[0] <= phaseSteps - W), b = window._cwin.filter(x => x[0] > phaseSteps - W);
        if (a.length >= 4 && b.length >= 4 && window._cwin[0][0] <= phaseSteps - 2 * W + 100 && isFinite(E)) {
          const mean = (arr, c) => arr.reduce((t, x) => t + x[c], 0) / arr.length;
          const mA = mean(a, 1), mB = mean(b, 1);
          const sd = Math.sqrt(b.reduce((t, x) => t + (x[1] - mB) ** 2, 0) / b.length);
          if (Math.abs(mB - mA) < window.CONVERGENCE_THRESHOLD) {
            const Tm = mean(b, 2), Km = mean(b, 3), Em = mean(b, 4), Nm = mean(b, 5);
            console.log("=== CONVERGED (window " + W + ") at step " + phaseSteps + ": <E>=" + mB.toFixed(6)
              + " sd=" + sd.toFixed(6) + " d<E>=" + Math.abs(mB - mA).toFixed(6) + " ==="
              + "  T=" + Tm.toFixed(5) + " V_eK=" + Km.toFixed(5) + " V_ee=" + Em.toFixed(5) + " V_KK=" + Nm.toFixed(5));
            phase = 1; window._cwin = [];
            if (window.onSweepDone) window.onSweepDone(mB, phaseSteps, Tm, Km, Em, Nm);
          }
        }
      }
      // Adaptive convergence check (step-to-step; the default)
      // 2026-12-02: not when a window is set -- otherwise, while the window test is gated (UNLOCK_AT_STEP / FREEZE_AT_STEP),
      // this step-to-step test ran instead and stopped a frozen run 400 steps after the freeze.
      else if (!dynamicsEnabled && window.CONVERGENCE_THRESHOLD && !window.CONVERGENCE_WINDOW && phaseSteps > 200) {
        if (window._prevE !== undefined && Math.abs(E - window._prevE) < window.CONVERGENCE_THRESHOLD && isFinite(E)) {
          if (!window._convCount) window._convCount = 0;
          window._convCount++;
          if (window._convCount >= 3) {  // 3 consecutive frames within threshold
            // V_ee is reported alongside E because it is the term that has been wrong in
            // every build of this solver, and the only way to catch it is to look at it.
            // For two well-separated electrons it must equal 1/R; see the note at NRED_E.
            console.log("=== CONVERGED at step " + phaseSteps + ": E=" + E.toFixed(6)
              + " (dE=" + Math.abs(E - window._prevE).toFixed(6) + ") ==="
              + "  T=" + E_T.toFixed(5) + " V_eK=" + E_eK.toFixed(5)
              + " V_ee=" + E_ee.toFixed(5) + " V_KK=" + E_KK.toFixed(5)
              + "   [V_ee check: two charges a distance R apart give 1/R]");
            phase = 1;
            window._convCount = 0;
            if (window.onSweepDone) window.onSweepDone(E, phaseSteps, E_T, E_eK, E_ee, E_KK);
          }
        } else {
          window._convCount = 0;
        }
        window._prevE = E;
      }

      window._phaseSteps = phaseSteps;
      if (!dynamicsEnabled && phaseSteps >= TOTAL_STEPS) {
        console.log("=== DONE: E=" + E.toFixed(6) + " ===");
        phase = 1;  // done
        if (window.onSweepDone) window.onSweepDone(E, phaseSteps, E_T, E_eK, E_ee, E_KK);
      }
    }).catch((e) => {
      gpuError = e.message || String(e);
      console.error("GPU step failed:", e);
      computing = false;
    }).finally(() => { computePromise = null; });
  }

  if (sliceData) {
    const SS = S;
    const SS2 = SS * SS;
    // Diagnostic: check density values
    {
      let maxD = 0, nanCount = 0, posCount = 0, negCount = 0;
      for (let i = 1; i < NN; i++) {
        for (let j = 1; j < NN; j++) {
          const v = sliceData[i * SS + j];
          if (isNaN(v)) nanCount++;
          else if (v > 0) { posCount++; if (v > maxD) maxD = v; }
          else if (v < 0) negCount++;
        }
      }
      window._diagMaxD = maxD;
      window._diagPos = posCount;
      window._diagNan = nanCount;
      window._diagNeg = negCount;
      if (frameCount <= 3 || frameCount % 100 === 0) {
        console.log("frame=" + frameCount + " maxDens=" + maxD.toExponential(3) +
          " posCount=" + posCount + " nanCount=" + nanCount + " negCount=" + negCount +
          " E_T=" + E_T.toExponential(3) + " E_eK=" + E_eK.toExponential(3));
      }
    }
    // Skip 2D density rendering when in 3D view mode
    if (!window._view3D) {
    loadPixels();
    const d = pixelDensity();
    const W = CANVAS_SIZE * d, H = CANVAS_SIZE * d;
    for (let p = 0; p < W * H * 4; p += 4) {
      pixels[p] = 0; pixels[p+1] = 0; pixels[p+2] = 0; pixels[p+3] = 255;
    }
    // Per-domain colors: cycle through distinct hues
    const domainRGB = [
      [1,0.3,0.3], [0.3,0.6,1], [0.3,1,0.3], [1,1,0],
      [1,0.5,0], [0.6,0.3,1], [0,1,1], [1,0.3,0.7],
      [0.5,1,0.5], [1,0.7,0.3], [0.3,1,0.8], [0.8,0.5,1],
    ];
    // Element colors fallback: H=yellow, O=red, N=blue, C=green
    const zRGB = {1:[1,1,0], 2:[1,0,0], 3:[0,0.5,1], 4:[0,1,0]};
    // Auto-scale: use 99th percentile to avoid nuclear spikes dominating
    const densVals = [];
    for (let i = 1; i < NN; i++) {
      for (let j = 1; j < NN; j++) {
        const v = sliceData[i * SS + j];
        if (v > 0) densVals.push(v);
      }
    }
    densVals.sort((a, b) => a - b);
    const p99 = densVals.length > 0 ? densVals[Math.floor(densVals.length * 0.99)] : 1;
    const invMax = p99 > 0 ? 1.0 / p99 : 1.0;
    for (let i = 1; i < NN; i++) {
      const px0 = Math.floor(PX * i * d);
      const px1 = Math.floor(PX * (i + 1) * d);
      for (let j = 1; j < NN; j++) {
        const py0 = Math.floor(PX * j * d);
        const py1 = Math.floor(PX * (j + 1) * d);
        const b = i * SS + j;
        const dens = sliceData[b];              // slot 0: total density
        const packed = sliceData[SS2 + b];       // slot 1: label + Z*1000
        const domLabel = Math.round(packed % 1000);
        const Zel = Math.round(packed / 1000);
        const bnd = sliceData[2 * SS2 + b];     // slot 2: boundary
        const norm = Math.min(1.0, dens * invMax);
        const brightness = 255 * Math.sqrt(norm);
        // Use domain color if multiple atoms share same element, else element color
        const rgb = domainRGB[domLabel % domainRGB.length] || zRGB[Zel] || [0.5, 0.5, 0.5];
        let ri = Math.min(255, Math.floor(brightness * rgb[0]));
        let gi = Math.min(255, Math.floor(brightness * rgb[1]));
        let bi = Math.min(255, Math.floor(brightness * rgb[2]));
        // Boundary overlay: active=brighten, broken=bright white
        if (bnd > 1.5) {
          // Broken boundary — no density on either side — bright white
          ri = 255; gi = 255; bi = 255;
        } else if (bnd > 0.5) {
          // Active boundary — density present — brighten slightly
          ri = Math.min(255, ri + 40);
          gi = Math.min(255, gi + 40);
          bi = Math.min(255, bi + 40);
        }
        for (let py = py0; py < py1 && py < H; py++) {
          for (let px = px0; px < px1 && px < W; px++) {
            const idx = (py * W + px) * 4;
            pixels[idx] = ri;
            pixels[idx + 1] = gi;
            pixels[idx + 2] = bi;
            pixels[idx + 3] = 255;
          }
        }
      }
    }
    updatePixels();

    // Density line plots: up to 5 lines evenly spaced through atom region
    const kernelJs = [];
    for (let n = 0; n < NELEC; n++) {
      if (Z[n] > 0) kernelJs.push(Math.round(nucPos[n][1]));
    }
    kernelJs.sort((a,b) => a - b);
    const jLo = kernelJs.length > 0 ? kernelJs[0] : N2;
    const jHi = kernelJs.length > 0 ? kernelJs[kernelJs.length - 1] : N2;
    const maxLines = 5;
    const lineRows = [];
    for (let li = 0; li < maxLines; li++) {
      lineRows.push(Math.round(jLo + (jHi - jLo) * li / (maxLines - 1)));
    }
    const nLines = lineRows.length;
    let globalMax = 0;
    for (let li = 0; li < nLines; li++) {
      for (let i = 1; i < NN; i++) {
        const v = sliceData[i * SS + lineRows[li]];
        if (v > globalMax) globalMax = v;
      }
    }
    if (globalMax > 0) {
      const domRGBplot = domainRGB.map(c => [Math.round(c[0]*255), Math.round(c[1]*255), Math.round(c[2]*255)]);
      const lineH = 60;
      const sc = lineH / globalMax;
      for (let li = 0; li < nLines; li++) {
        const row = lineRows[li];
        const rowY = PX * row;
        stroke(255, 255, 255, 40); strokeWeight(1);
        line(0, rowY, CANVAS_SIZE, rowY);
        strokeWeight(2); noFill();
        for (let i = 1; i < NN - 1; i++) {
          const v1 = sliceData[i * SS + row];
          const v2 = sliceData[(i+1) * SS + row];
          if (v1 < 1e-12 && v2 < 1e-12) continue;
          const pk = sliceData[SS2 + i * SS + row];
          const dl = Math.round(pk % 1000);
          const c = domRGBplot[dl % domRGBplot.length] || [180,180,180];
          stroke(c[0], c[1], c[2], 220);
          line(PX * i, rowY - v1 * sc, PX * (i+1), rowY - v2 * sc);
        }
      }
    }

    // W line plot along the slice axis (through nuclei)
    const kBase = 3 * SS * SS;
    const wBase = kBase + SS;
    if (sliceData.length > wBase + NN) {
      // Plot W as cyan line at bottom
      const wPlotY = CANVAS_SIZE - 80;
      const wPlotH = 60;
      stroke(0, 255, 255, 180); strokeWeight(2); noFill();
      for (let i = 1; i < NN - 1; i++) {
        const w1 = sliceData[wBase + i];
        const w2 = sliceData[wBase + i + 1];
        line(PX * i, wPlotY - w1 * wPlotH, PX * (i+1), wPlotY - w2 * wPlotH);
      }
      fill(0, 255, 255); noStroke(); textSize(10);
      text("W (domain weight)", 5, wPlotY - wPlotH - 2);
    }
  }
  } // end skip 2D when _view3D

  // 3D view mode: press '3' to toggle
  if (window._view3D) {
    background(0); // clear to black — no 2D heatmap underneath
    // Draw all atoms as 3D projection with auto-rotation
    const fixedYrot = window.USER_VIEW_YROT !== undefined ? window.USER_VIEW_YROT : Math.PI/2;
    const fixedTilt = window.USER_VIEW_TILT !== undefined ? window.USER_VIEW_TILT : Math.PI/4;
    if (window._view3D_yrot === undefined) window._view3D_yrot = fixedYrot;
    if (window._view3D_tilt === undefined) window._view3D_tilt = fixedTilt;
    const t3d = window._view3D_fixed ? window._view3D_yrot : (frameCount || 0) * (window.USER_ROT_SPEED || 0.02);
    const tilt = window._view3D_fixed ? window._view3D_tilt : 0.3;
    const cosT = Math.cos(t3d), sinT = Math.sin(t3d);
    const cosT2 = Math.cos(tilt), sinT2 = Math.sin(tilt); // tilt
    const cx3 = NN / 2, cy3 = NN / 2, cz3 = NN / 2;
    const scale3 = PX * 0.8;
    const canvMid = CANVAS_SIZE / 2;

    // Element colors
    const elCol = {1:[255,255,255], 2:[255,50,50], 3:[50,50,255], 4:[100,255,100]};

    // Draw bonds: covalent (solid) and H-bonds (colored by distance)
    // Helper to project a point
    function proj3D(n) {
      let ax = nucPos[n][0]-cx3, ay = nucPos[n][1]-cy3, az = nucPos[n][2]-cz3;
      let rx = ax*cosT + az*sinT, rz = -ax*sinT + az*cosT;
      let ry = ay*cosT2 - rz*sinT2;
      return { x: canvMid + rx*scale3, y: canvMid + ry*scale3 };
    }
    const ANG = 0.529177;  // bohr to angstrom
    const _hidden = window.USER_HIDDEN_ATOMS || [];
    // USER_BONDS_ONLY: draw only the driver's USER_BOND_PAIRS, not this distance rule (which classifies by electron count)
    for (let a = 0; a < (window.USER_BONDS_ONLY ? 0 : NELEC); a++) {
      if (Z[a] === 0 || _hidden.indexOf(a) >= 0) continue;
      for (let b = a+1; b < NELEC; b++) {
        if (Z[b] === 0 || _hidden.indexOf(b) >= 0) continue;
        const dx = (nucPos[a][0]-nucPos[b][0])*hGrid;
        const dy = (nucPos[a][1]-nucPos[b][1])*hGrid;
        const dz = (nucPos[a][2]-nucPos[b][2])*hGrid;
        const d = Math.sqrt(dx*dx+dy*dy+dz*dz);
        const dAng = d * ANG;
        // Classify bond type
        const isHO = (Z[a] === 1 && Z[b] === 2) || (Z[a] === 2 && Z[b] === 1);
        const isOO = (Z[a] === 2 && Z[b] === 2);
        if (isHO && dAng < 1.3) {
          // Covalent O-H bond — solid white
          stroke(200); strokeWeight(2);
          const pa = proj3D(a), pb = proj3D(b);
          line(pa.x, pa.y, pb.x, pb.y);
        } else if (isHO && dAng >= 1.3 && dAng < 2.8) {
          // H-bond: green < 2.2, yellow 2.2-2.5, red > 2.5
          let r, g, bl;
          if (dAng < 2.2) { r = 0; g = 255; bl = 100; }        // intact — green
          else if (dAng < 2.5) { r = 255; g = 255; bl = 0; }    // stretched — yellow
          else { r = 255; g = 60; bl = 60; }                     // breaking — red
          stroke(r, g, bl, 180); strokeWeight(1);
          const pa = proj3D(a), pb = proj3D(b);
          // Dashed appearance: draw shorter line
          const mx = (pa.x + pb.x) / 2, my = (pa.y + pb.y) / 2;
          line(pa.x, pa.y, mx, my);
          // gap then second half
          const qx = (mx + pb.x) / 2, qy = (my + pb.y) / 2;
          line(qx, qy, pb.x, pb.y);
        } else if (!isHO && !isOO && d < 5.5) {
          // Other covalent bonds (C-N, C-C, N-H etc)
          stroke(80); strokeWeight(1);
          const pa = proj3D(a), pb = proj3D(b);
          line(pa.x, pa.y, pb.x, pb.y);
        }
      }
    }

    // Draw atoms (sorted by depth for proper overlap)
    let atomList = [];
    for (let n = 0; n < NELEC; n++) {
      if (Z[n] === 0 && Z_nuc[n] === 0) continue;  // skip empty
      if (Z[n] > 0 && Z_nuc[n] === 0) continue;  // skip electron-only (no kernel)
      if (_hidden.indexOf(n) >= 0) continue;  // skip hidden atoms
      let ax = nucPos[n][0]-cx3, ay = nucPos[n][1]-cy3, az = nucPos[n][2]-cz3;
      let rx = ax*cosT + az*sinT, rz = -ax*sinT + az*cosT;
      let ry = ay*cosT2 - rz*sinT2, rz2 = ay*sinT2 + rz*cosT2;
      atomList.push({n:n, sx: canvMid + rx*scale3, sy: canvMid + ry*scale3, depth: rz2, z: Z[n]});
    }
    atomList.sort((a,b) => a.depth - b.depth); // back to front

    noStroke();
    for (const at of atomList) {
      const col = at.z === 0 ? [255,80,80] : (elCol[at.z] || [200,200,200]);
      const sz = at.z <= 1 ? 5 : 10;
      fill(col[0], col[1], col[2], 200);
      circle(at.sx, at.sy, sz);
    }

    // Named atom markers, for figures that need a specific atom called out:
    //   window.USER_MARK_ATOMS = [{ i: 15, label: 'Ca', col: [255,220,0] }]
    // Drawn after the atoms so the ring sits on top; hidden atoms are skipped with them.
    if (window.USER_MARK_ATOMS) {
      for (const mk of window.USER_MARK_ATOMS) {
        const at = atomList.find(a => a.n === mk.i);
        if (!at) continue;                               // hidden, or index out of range
        const c = mk.col || [255, 220, 0];
        noFill(); stroke(c[0], c[1], c[2], 235); strokeWeight(2);
        circle(at.sx, at.sy, (at.z <= 1 ? 5 : 10) + 11);
        noStroke(); fill(c[0], c[1], c[2], 245);
        textSize(13); textAlign(LEFT, CENTER);
        text(mk.label !== undefined ? mk.label : ('#' + mk.i), at.sx + 13, at.sy - 11);
      }
      noStroke();
    }

    // Draw highlighted bond pair lines in 3D
    if (window.USER_BOND_PAIRS) {
      const bp = window.USER_BOND_PAIRS;
      const _hid = window.USER_HIDDEN_ATOMS || [];
      function proj3D(n) {
        let ax = nucPos[n][0]-cx3, ay = nucPos[n][1]-cy3, az = nucPos[n][2]-cz3;
        let rx = ax*cosT + az*sinT, rz = -ax*sinT + az*cosT;
        let ry = ay*cosT2 - rz*sinT2;
        return { sx: canvMid + rx*scale3, sy: canvMid + ry*scale3 };
      }
      stroke(255, 255, 0, 200); strokeWeight(2);
      const bondMaxAu = window.USER_BOND_MAX_AU || 4.0;  // hide line when distance > this (au)
      for (let b = 0; b < bp.length; b++) {
        const a1 = bp[b][0], a2 = bp[b][1];
        if (_hid.indexOf(a1) >= 0 || _hid.indexOf(a2) >= 0) continue;
        // Measure actual distance — if bond is broken (distance large), skip the line
        const dx = (nucPos[a1][0] - nucPos[a2][0]) * hGrid;
        const dy = (nucPos[a1][1] - nucPos[a2][1]) * hGrid;
        const dz = (nucPos[a1][2] - nucPos[a2][2]) * hGrid;
        const dAu = Math.sqrt(dx*dx + dy*dy + dz*dz);
        if (dAu > bondMaxAu) continue;
        const p1 = proj3D(a1), p2 = proj3D(a2);
        line(p1.sx, p1.sy, p2.sx, p2.sy);
      }
      noStroke();
    }

    // Ribbon overlay: colored backbone trace through Ca atoms
    const cmd3 = window.USER_CLASSICAL_MD;
    if (cmd3 && cmd3.caIndices && cmd3.caIndices.length > 2) {
      const caIdx = cmd3.caIndices;
      const nCa = caIdx.length;

      // Project all Ca positions
      const caProj = [];
      for (let g = 0; g < nCa; g++) {
        const a = caIdx[g];
        let ax = nucPos[a][0]-cx3, ay = nucPos[a][1]-cy3, az = nucPos[a][2]-cz3;
        let rx = ax*cosT + az*sinT, rz = -ax*sinT + az*cosT;
        let ry = ay*cosT2 - rz*sinT2;
        caProj.push({ x: canvMid + rx*scale3, y: canvMid + ry*scale3 });
      }

      // Classify secondary structure from local geometry
      // Helix: Ca[i-1]-Ca[i]-Ca[i+1] angle < 100° AND Ca[i]-Ca[i+2] distance < 6 Å
      // Sheet: angle > 115° AND Ca[i]-Ca[i+2] distance > 6.5 Å
      const ssType = new Array(nCa).fill(0); // 0=coil, 1=helix, 2=sheet
      const bohrToAng = 0.529177;
      for (let g = 1; g < nCa - 1; g++) {
        const a0 = caIdx[g-1], a1 = caIdx[g], a2 = caIdx[g+1];
        const bax = nucPos[a0][0]-nucPos[a1][0], bay = nucPos[a0][1]-nucPos[a1][1], baz = nucPos[a0][2]-nucPos[a1][2];
        const bcx = nucPos[a2][0]-nucPos[a1][0], bcy = nucPos[a2][1]-nucPos[a1][1], bcz = nucPos[a2][2]-nucPos[a1][2];
        const magBA = Math.sqrt(bax*bax+bay*bay+baz*baz);
        const magBC = Math.sqrt(bcx*bcx+bcy*bcy+bcz*bcz);
        const dot = bax*bcx + bay*bcy + baz*bcz;
        const ang = Math.acos(Math.max(-1, Math.min(1, dot / (magBA * magBC + 1e-10)))) * 180 / Math.PI;

        // Ca[i] to Ca[i+2] distance
        let d_i2 = 999;
        if (g + 1 < nCa) {
          const a3 = caIdx[g+1];
          const dx = (nucPos[a1][0]-nucPos[a3][0]) * hGrid * bohrToAng;
          const dy = (nucPos[a1][1]-nucPos[a3][1]) * hGrid * bohrToAng;
          const dz = (nucPos[a1][2]-nucPos[a3][2]) * hGrid * bohrToAng;
          d_i2 = Math.sqrt(dx*dx+dy*dy+dz*dz);
        }

        if (ang < 105 && d_i2 < 6.0) {
          ssType[g] = 1; // helix
        } else if (ang > 115 && d_i2 > 6.0) {
          ssType[g] = 2; // sheet
        }
      }
      // Extend assignments to neighbors (smooth out isolated assignments)
      for (let pass = 0; pass < 2; pass++) {
        for (let g = 1; g < nCa - 1; g++) {
          if (ssType[g] === 0 && ssType[g-1] === ssType[g+1] && ssType[g-1] !== 0) {
            ssType[g] = ssType[g-1];
          }
        }
      }

      // Draw ribbon
      const ssCol = {0: [150,150,150], 1: [255,50,100], 2: [255,220,50]};
      const ssWidth = {0: 1, 1: 4, 2: 3};
      for (let g = 0; g < nCa - 1; g++) {
        const ss = ssType[g] || ssType[g+1] || 0;
        const col = ssCol[ss];
        stroke(col[0], col[1], col[2], 200);
        strokeWeight(ssWidth[ss]);
        line(caProj[g].x, caProj[g].y, caProj[g+1].x, caProj[g+1].y);
      }

      // Helix: add sine wave ribbon for visual effect
      for (let g = 0; g < nCa - 1; g++) {
        if (ssType[g] === 1 && ssType[g+1] === 1) {
          stroke(255, 80, 150, 120);
          strokeWeight(1);
          const steps = 8;
          for (let s = 0; s < steps; s++) {
            const t1 = s / steps, t2 = (s+1) / steps;
            const x1 = caProj[g].x + (caProj[g+1].x - caProj[g].x) * t1;
            const y1 = caProj[g].y + (caProj[g+1].y - caProj[g].y) * t1 + Math.sin(t1 * Math.PI * 2 + g * 1.7) * 4;
            const x2 = caProj[g].x + (caProj[g+1].x - caProj[g].x) * t2;
            const y2 = caProj[g].y + (caProj[g+1].y - caProj[g].y) * t2 + Math.sin(t2 * Math.PI * 2 + g * 1.7) * 4;
            line(x1, y1, x2, y2);
          }
        }
      }

      // Legend
      noStroke(); textSize(10);
      fill(255, 50, 100); text("\u2588 helix", CANVAS_SIZE - 120, 15);
      fill(255, 220, 50); text("\u2588 sheet", CANVAS_SIZE - 120, 27);
      fill(150, 150, 150); text("\u2588 coil", CANVAS_SIZE - 120, 39);
    }

    // Label
    fill(255, 255, 0);
    noStroke();
    textSize(11);
    text("3D VIEW (3=toggle) H=white C=green N=blue O=red  R=record D=dynamics", 5, 15);

    // Fold angle in 3D view
    if (window.USER_FOLD_ATOMS) {
      const fa = window.USER_FOLD_ATOMS;
      const a3 = nucPos[fa[0]], b3 = nucPos[fa[1]], c3 = nucPos[fa[2]];
      const ba3 = [a3[0]-b3[0], a3[1]-b3[1], a3[2]-b3[2]];
      const bc3 = [c3[0]-b3[0], c3[1]-b3[1], c3[2]-b3[2]];
      const dot3 = ba3[0]*bc3[0] + ba3[1]*bc3[1] + ba3[2]*bc3[2];
      const magBA3 = Math.sqrt(ba3[0]*ba3[0]+ba3[1]*ba3[1]+ba3[2]*ba3[2]);
      const magBC3 = Math.sqrt(bc3[0]*bc3[0]+bc3[1]*bc3[1]+bc3[2]*bc3[2]);
      const foldAngle3 = Math.acos(Math.max(-1, Math.min(1, dot3 / (magBA3 * magBC3)))) * 180 / Math.PI;
      const foldPct3 = (1 - foldAngle3 / 180) * 100;
      fill(255, 255, 0);
      text("Fold: " + foldAngle3.toFixed(1) + "\u00B0 (" + foldPct3.toFixed(0) + "%)  [180\u00B0=open, 0\u00B0=folded]", 5, 30);
    }

    // Bond distances in 3D view
    if (window.USER_BOND_PAIRS) {
      fill(200, 200, 255);
      const bp3 = window.USER_BOND_PAIRS;
      const bohrToAng3 = 0.529177;
      let bondY3 = 45;
      for (let b = 0; b < bp3.length; b++) {
        const a1 = bp3[b][0], a2 = bp3[b][1], label = bp3[b][2] || "";
        const dx = nucPos[a1][0] - nucPos[a2][0];
        const dy = nucPos[a1][1] - nucPos[a2][1];
        const dz = nucPos[a1][2] - nucPos[a2][2];
        const dAu = Math.sqrt(dx*dx + dy*dy + dz*dz) * hGrid;
        const dAng = dAu * bohrToAng3;
        text(label + " " + dAng.toFixed(2) + "\u00C5", 5, bondY3);
        bondY3 += 13;
      }
    }

    // Helix progress in 3D view
    if (window.USER_HELIX_PROGRESS) {
      fill(0, 255, 200);
      text("Helix: " + (window._helixPct || 0).toFixed(1) + "%  R=" + ((window._helixRadius || 0)*0.529177).toFixed(2) +
        "\u00C5  rise=" + ((window._helixRise || 0)*0.529177).toFixed(2) + "\u00C5  H-bonds=" + (window._helixHbonds || 0), 5, CANVAS_SIZE - 20);
    }

    // Energy display
    fill(255, 255, 255);
    text("E=" + E.toFixed(2) + " Ha  T=" + E_T.toFixed(2) + "  V_eK=" + E_eK.toFixed(2) + "  V_ee=" + E_ee.toFixed(2) + "  V_KK=" + E_KK.toFixed(2), 5, CANVAS_SIZE - 20);

    // Binding energy display (if atom reference energies available)
    const atomERef = window._atomEnergies || (function() {
      try {
        const s = localStorage.getItem('realqm_atom_energies');
        if (s) { window._atomEnergies = JSON.parse(s); return window._atomEnergies; }
      } catch(e) {}
      return null;
    })();
    if (atomERef) {
      let Edis = 0, countMissing = 0;
      for (let n = 0; n < NELEC; n++) {
        if (Z_orig[n] === 0 && (Z_nuc[n] === undefined || Z_nuc[n] === 0)) continue;
        const el = (atomLabels[n] || '').charAt(0).toUpperCase();
        if (atomERef[el] !== undefined) {
          Edis += atomERef[el];
        } else {
          countMissing++;
        }
      }
      if (countMissing === 0) {
        const eBind = E - Edis;
        fill(100, 255, 200);
        text("E_disassembled=" + Edis.toFixed(2) + "  E_bind=" + eBind.toFixed(3) + " Ha = " + (eBind*27.211).toFixed(2) + " eV",
             5, CANVAS_SIZE - 50);
      }
    }
    if (langevinKT > 0 && window._thermoT !== undefined) {
      text("T=" + window._thermoT.toFixed(0) + " K (target " + (langevinKT*315775).toFixed(0) + " K)  kick=" + (window.USER_THERMAL_KICK || 0), 5, CANVAS_SIZE - 35);
    }

    // Dynamics status
    fill(dynamicsEnabled ? [0,255,255] : [150,150,150]);
    text("Dynamics: " + (dynamicsEnabled ? "ON" : "OFF") + "  nucStep=" + nucStepCount + "  Force=" + forceScale.toFixed(1) + "x", 5, CANVAS_SIZE - 5);

    // Rg display (above dynamics line)
    if (window._compactRg !== undefined) {
      fill(255, 200, 50);
      text("Rg=" + (window._compactRg * 0.529177).toFixed(1) + "\u00C5", 5, CANVAS_SIZE - 35);
    }

    return; // skip normal 2D draw
  }

  // Draw nuclear positions with force arrows
  fill(255); stroke(255); strokeWeight(1);
  for (let n = 0; n < NELEC; n++) {
    // Draw bare protons (Z=0, Z_nuc>0) as white dots like other nuclei
    if (Z[n] === 0 && Z_nuc[n] > 0) {
      const nx = nucPos[n][0] * PX, ny = nucPos[n][1] * PX;
      fill(255); noStroke();
      circle(nx, ny, 6);
      stroke(255); strokeWeight(1);
    }
    if (Z_nuc[n] > 0) {  // draw all kernels (including bare nuclei)
      const nx = nucPos[n][0] * PX, ny = nucPos[n][1] * PX;
      circle(nx, ny, 6);
      const _frozen = window.USER_FROZEN_ATOMS || [];
      if (nucForceTotal[n] && _frozen.indexOf(n) < 0) {
        const arrowScale = (window.USER_ARROW_SCALE || (NELEC > 100 ? 6.25 : 250)) * forceScale;   // 2026-12-15: 1/40 above 100 entries (protein arrows too long; second cut x10)
        const ft = nucForceTotal[n];
        const fx = ft[0], fy = ft[1];
        if (fx*fx + fy*fy > 1e-16) {
          stroke(255, 255, 0); strokeWeight(NELEC > 100 ? 0.5 : 2);
          line(nx, ny, nx + fx * arrowScale, ny + fy * arrowScale);
        }
        stroke(255); strokeWeight(1);
      }
    }
  }


  // Screen boundary
  noFill(); stroke(100); strokeWeight(1);
  rect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  noStroke();

  fill(255);
  const labels = atomLabels.map((el, i) => [el, Z_orig[i]]).filter(x => x[1] > 0).map(x => x[0] + "(Z=" + x[1] + ")").join(" ");
  const pLabel = phase === 0 ? "running" : "DONE";
  text("Molecule: " + labels + " | " + screenAu + " au | " + pLabel + " | " + NN + "^3", 5, 20);
  text("step " + tStep + " (" + phaseSteps + "/" + TOTAL_STEPS + ")  E=" + (E_T + E_eK + E_ee + E_KK).toFixed(6) + "  E_min=" + E_min.toFixed(6), 5, 35);
  if (lastMs > 0) text((lastMs / STEPS_PER_FRAME).toFixed(1) + "ms/step", CANVAS_SIZE - 120, 35);

  fill(200);
  text("T=" + E_T.toFixed(4) + " V_eK=" + E_eK.toFixed(4) + " V_ee=" + E_ee.toFixed(4) + " V_KK=" + E_KK.toFixed(4) + "  Dipole=" + dipole_D.toFixed(3) + " D  E_bind=" + E_bind.toFixed(4) + " Ha", 5, 50);
  fill(vcycleEnabled ? [0,255,0] : [255,100,0]);
  const solverName = useLOBPCG ? "LOBPCG" : useCheb ? "Chebyshev" : "ITP";
  text("V-cycle: " + (vcycleEnabled ? "ON" : "OFF") + " (" + vcycleCount + ")  Solver: " + solverName + " [L=LOBPCG C=Cheb]", 5, 65);
  if (window._hohStats) {
    fill(180, 255, 180); textSize(13);
    text(window._hohStats, 5, 95);
  }
  if (window._hbStats) {
    fill(255, 200, 100); textSize(13);
    text(window._hbStats, 5, 140);
  }
  if (window._ooDist) {
    fill(255, 200, 100); textSize(13);
    text(window._ooDist, 5, 320);
  }
  if (window.USER_SHEAR_RATE) {
    fill(0, 230, 255); textSize(14);
    text("W_total = " + (window._shearWork || 0).toExponential(3) + " Ha  (shear rate=" + window.USER_SHEAR_RATE.toExponential(2) + ")", 5, 80);
  }

  // Fold angle measurement
  if (window.USER_FOLD_ATOMS) {
    const fa = window.USER_FOLD_ATOMS;  // [strand1_idx, hinge_idx, strand2_idx]
    const a = nucPos[fa[0]], b = nucPos[fa[1]], c = nucPos[fa[2]];
    const ba = [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
    const bc = [c[0]-b[0], c[1]-b[1], c[2]-b[2]];
    const dot = ba[0]*bc[0] + ba[1]*bc[1] + ba[2]*bc[2];
    const magBA = Math.sqrt(ba[0]*ba[0]+ba[1]*ba[1]+ba[2]*ba[2]);
    const magBC = Math.sqrt(bc[0]*bc[0]+bc[1]*bc[1]+bc[2]*bc[2]);
    const foldAngle = Math.acos(Math.max(-1, Math.min(1, dot / (magBA * magBC)))) * 180 / Math.PI;
    const foldPct = (1 - foldAngle / 180) * 100;  // 0%=straight(180°), 100%=folded(0°)
    fill(255, 255, 0);
    text("Fold: " + foldAngle.toFixed(1) + "\u00B0  (" + foldPct.toFixed(1) + "%)  [180\u00B0=open, 0\u00B0=folded]", 5, 80);
    window._foldAngle = foldAngle;
    window._foldPct = foldPct;
  }

  // Helix progress measurement
  if (window.USER_HELIX_PROGRESS) {
    const hp = window.USER_HELIX_PROGRESS;
    const caIdx = hp.caIndices;        // Ca atom indices
    const oIdx = hp.oIndices;          // carbonyl O indices
    const hIdx = hp.hIndices;          // amide H indices
    const idealRadius = hp.idealRadius || 4.35; // 2.3 A in au
    const idealRise = hp.idealRise || 2.83;     // 1.5 A in au
    const hbondCutoff = hp.hbondCutoff || 4.72; // 2.5 A in au
    const bohrToAng = 0.529177;

    // 1. Average Ca radius from helix axis
    // Convert all Ca positions to au first
    let caAu = [];
    for (let i = 0; i < caIdx.length; i++) {
      caAu.push([
        nucPos[caIdx[i]][0] * hGrid,
        nucPos[caIdx[i]][1] * hGrid,
        nucPos[caIdx[i]][2] * hGrid
      ]);
    }
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < caAu.length; i++) {
      cx += caAu[i][0]; cy += caAu[i][1]; cz += caAu[i][2];
    }
    cx /= caAu.length; cy /= caAu.length; cz /= caAu.length;
    // Helix axis ~ line from first Ca to last Ca (in au)
    let ax = caAu[caAu.length-1][0] - caAu[0][0];
    let ay = caAu[caAu.length-1][1] - caAu[0][1];
    let az = caAu[caAu.length-1][2] - caAu[0][2];
    let aLen = Math.sqrt(ax*ax + ay*ay + az*az) + 1e-10;
    ax /= aLen; ay /= aLen; az /= aLen;
    // Average perpendicular distance from axis
    let avgRadius = 0;
    for (let i = 0; i < caAu.length; i++) {
      let dx = caAu[i][0] - cx;
      let dy = caAu[i][1] - cy;
      let dz = caAu[i][2] - cz;
      let proj = dx*ax + dy*ay + dz*az;
      let perpSq = dx*dx + dy*dy + dz*dz - proj*proj;
      avgRadius += Math.sqrt(Math.max(0, perpSq));
    }
    avgRadius /= caAu.length;
    let radiusScore = Math.min(1, avgRadius / idealRadius);

    // 2. Average rise per residue (end-to-end along axis / nRes)
    let risePerRes = aLen / (caAu.length - 1);
    // Score: 1.0 when rise = ideal, decreasing as it deviates
    let riseScore = 1 - Math.min(1, Math.abs(risePerRes - idealRise) / idealRise);

    // 3. i→i+4 H-bond formation (O[i]···H[i+4] distance)
    let nHbonds = 0, totalHbonds = 0, avgHbondDist = 0;
    if (oIdx && hIdx) {
      for (let i = 0; i + 4 < oIdx.length && i + 4 < hIdx.length; i++) {
        let dx = (nucPos[oIdx[i]][0] - nucPos[hIdx[i+4]][0]) * hGrid;
        let dy = (nucPos[oIdx[i]][1] - nucPos[hIdx[i+4]][1]) * hGrid;
        let dz = (nucPos[oIdx[i]][2] - nucPos[hIdx[i+4]][2]) * hGrid;
        let d = Math.sqrt(dx*dx + dy*dy + dz*dz);
        avgHbondDist += d;
        if (d < hbondCutoff) nHbonds++;
        totalHbonds++;
      }
      avgHbondDist /= Math.max(1, totalHbonds);
    }
    let hbondScore = totalHbonds > 0 ? nHbonds / totalHbonds : 0;

    // Composite score (weighted)
    let helixPct = (radiusScore * 0.3 + riseScore * 0.3 + hbondScore * 0.4) * 100;

    fill(0, 255, 200);
    text("Helix: " + helixPct.toFixed(1) + "%  R=" + (avgRadius*bohrToAng).toFixed(2) +
      "\u00C5/" + (idealRadius*bohrToAng).toFixed(1) + "  rise=" + (risePerRes*bohrToAng).toFixed(2) +
      "\u00C5/" + (idealRise*bohrToAng).toFixed(1) + "  H-bonds=" + nHbonds + "/" + totalHbonds +
      " (avg " + (avgHbondDist*bohrToAng).toFixed(2) + "\u00C5)", 5, 80);
    window._helixPct = helixPct;
    window._helixRadius = avgRadius;
    window._helixRise = risePerRes;
    window._helixHbonds = nHbonds;
  }

  // Rg display
  if (window._compactRg !== undefined) {
    fill(255, 200, 50);
    text("Rg=" + (window._compactRg * 0.529177).toFixed(1) + "\u00C5 (" + window._compactRg.toFixed(0) + "au)  target=" + (window._compactTargetRg * 0.529177).toFixed(1) + "\u00C5", 5, 95);
  }

  // Dynamics status
  fill(dynamicsEnabled ? [0,255,255] : [150,150,150]);
  text("Dynamics: " + (dynamicsEnabled ? "ON" : "OFF") + " (nucStep=" + nucStepCount + ")  Force=" + forceScale.toFixed(1) + "x  [D toggle, +/- force]", 5, 110);
  fill(255, 255, 0); text("yellow=net force", 5, 125);


  // Display net fold forces on screen
  if (window.USER_FOLD_ATOMS && window._foldNetUnfold !== undefined) {
    fill(window._foldNetUnfold > 0 ? [255, 100, 100] : [100, 255, 100]);
    text("Net fold force: " + window._foldNetUnfold.toExponential(2) +
      (window._foldNetUnfold > 0 ? " UNFOLDING" : " FOLDING") +
      "  s1=" + window._foldS1proj.toExponential(2) +
      " s2=" + window._foldS2proj.toExponential(2), 5, 155);
  }

  // r_c values
  fill(200, 180, 255);
  var rcInfo = atomLabels.map((el, i) => [el, Z_orig[i], r_cut[i]]).filter(x => x[1] > 0);
  var rcSeen = {};
  rcInfo.forEach(x => { rcSeen[x[0]] = x[2]; });
  text("r_c: " + Object.keys(rcSeen).map(k => k + "=" + rcSeen[k]).join(" "), 5, 170);

  // Bond length display (after r_c to avoid overlap)
  if (window.USER_BOND_PAIRS) {
    fill(200, 200, 255);
    const bp = window.USER_BOND_PAIRS;
    const bohrToAng = 0.529177;
    var bondY = 215;
    let bondStr = "Calc:  ";
    var ref = window.USER_REFERENCE;
    var refStr = (ref && ref.bonds) ? "Ref:   " : null;
    for (let b = 0; b < bp.length; b++) {
      const a1 = bp[b][0], a2 = bp[b][1], label = bp[b][2] || "";
      const dx = nucPos[a1][0] - nucPos[a2][0];
      const dy = nucPos[a1][1] - nucPos[a2][1];
      const dz = nucPos[a1][2] - nucPos[a2][2];
      const dAu = Math.sqrt(dx*dx + dy*dy + dz*dz) * hGrid;
      const dAng = dAu * bohrToAng;
      bondStr += label + dAng.toFixed(2) + "\u00C5 ";
      if (refStr !== null) { var rv = ref.bonds[label.replace(":", "")]; refStr += label + (rv || "?") + "\u00C5 "; }
      if (b === 6) {
        text(bondStr, 5, bondY); bondY += 15; bondStr = "      ";
        if (refStr !== null) { fill(150, 255, 150); text(refStr, 5, bondY); bondY += 15; refStr = "      "; fill(200, 200, 255); }
      }
    }
    if (bondStr.trim()) { text(bondStr, 5, bondY); bondY += 15; }
    if (refStr !== null && refStr.trim()) { fill(150, 255, 150); text(refStr, 5, bondY); bondY += 15; }

    // Show reference energy and binding
    if (window.USER_REFERENCE) {
      fill(150, 255, 150);
      if (window.USER_REFERENCE.energy) {
        text("Ref: " + window.USER_REFERENCE.energy, 5, bondY); bondY += 15;
      }
      if (window.USER_REFERENCE.binding) {
        text("Binding: " + window.USER_REFERENCE.binding, 5, bondY);
      }
    }
  }

  // Diagnostics
  fill(255, 255, 0);
  text("maxDens=" + (window._diagMaxD || 0).toExponential(2) +
    " pos=" + (window._diagPos || 0) + " nan=" + (window._diagNan || 0) +
    " neg=" + (window._diagNeg || 0), 5, 195);
  if (window._initDebug) {
    fill(0, 255, 255);
    text(window._initDebug, 300, 195);
  }
  if (window._gpuValErr) {
    fill(255, 0, 0);
    var errLines = (window._gpuValErr).match(/.{1,80}/g) || [window._gpuValErr];
    for (var ei = 0; ei < Math.min(errLines.length, 5); ei++) {
      text(errLines[ei], 5, 128 + ei * 13);
    }
  }

  // Slice position
  fill(180, 180, 255);
  text("Slice k=" + sliceK + "/" + NN + "  [Up/Down to scroll]", 5, 185);

  // Capture video frame after canvas is fully rendered with updated atom positions
  if (window._nucUpdated && window._recStreamTrack) {
    try { window._recStreamTrack.requestFrame(); } catch(e) {}
    window._nucUpdated = false;
  }
}

// Auto-video: set window.USER_AUTO_VIDEO = { steps: 5000, interval: 200, fps: 15, filename: 'fold.webm' }
// Captures snapshots during dynamics, stitches video when step limit reached
(function() {
  var av = window.USER_AUTO_VIDEO;
  if (!av) return;
  var interval = av.interval || 200;
  var fps = av.fps || 15;
  var maxSteps = av.steps || 5000;
  var filename = av.filename || 'fold.webm';
  var frames = [];
  var done = false;
  var dynamicsStartStep = -1;

  setInterval(function() {
    if (done) return;
    var canvas = document.querySelector('canvas');
    if (!canvas || typeof phaseSteps === 'undefined' || typeof dynamicsEnabled === 'undefined') return;
    if (!dynamicsEnabled) return;
    if (dynamicsStartStep < 0) {
      dynamicsStartStep = phaseSteps;
      console.log('AUTO-VIDEO: recording started at step ' + phaseSteps);
    }
    var dynSteps = phaseSteps - dynamicsStartStep;
    if (dynSteps > 0 && dynSteps % interval === 0) {
      canvas.toBlob(function(blob) {
        if (blob) frames.push(blob);
      }, 'image/webp', 0.85);
    }
    if (dynSteps >= maxSteps && frames.length > 0) {
      done = true;
      console.log('AUTO-VIDEO: stitching ' + frames.length + ' frames...');
      var w = canvas.width, h = canvas.height;
      var off = document.createElement('canvas');
      off.width = w; off.height = h;
      var ctx = off.getContext('2d');
      var stream = off.captureStream(0);
      var track = stream.getVideoTracks()[0];
      var mime = MediaRecorder.isTypeSupported('video/webm; codecs=vp9')
        ? 'video/webm; codecs=vp9' : 'video/webm';
      var rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 5000000 });
      var chunks = [];
      rec.ondataavailable = function(ev) { if (ev.data.size > 0) chunks.push(ev.data); };
      rec.onstop = function() {
        var blob = new Blob(chunks, { type: mime });
        var url = URL.createObjectURL(blob);
        var a = document.createElement('a');
        a.href = url; a.download = filename; a.click();
        URL.revokeObjectURL(url);
        console.log('AUTO-VIDEO: saved ' + filename + ' (' + frames.length + ' frames)');
      };
      rec.start();
      var idx = 0;
      var frameDur = 1000 / fps;
      (function drawNext() {
        if (idx >= frames.length) { rec.stop(); return; }
        var img = new Image();
        img.onload = function() {
          ctx.drawImage(img, 0, 0, w, h);
          if (track.requestFrame) track.requestFrame();
          idx++;
          setTimeout(drawNext, frameDur);
        };
        img.src = URL.createObjectURL(frames[idx]);
      })();
    }
  }, 100);
})();

function keyPressed() {
  if (key === '3') {
    window._view3D = !window._view3D;
    console.log("3D view " + (window._view3D ? "ON" : "OFF"));
  }
  if (key === 'f' || key === 'F') {
    window._view3D_fixed = !window._view3D_fixed;
    console.log("3D rotation " + (window._view3D_fixed ? "FIXED" : "rotating"));
  }
  if (key === 'v' || key === 'V') {
    vcycleEnabled = !vcycleEnabled;
    vcycleCount = 0;
    console.log("V-cycle " + (vcycleEnabled ? "ENABLED" : "DISABLED"));
  }
  if (key === 'r' || key === 'R') {
    if (window._toggleRecording) window._toggleRecording();
  }
  if (key === 'd' || key === 'D') {
    dynamicsEnabled = !dynamicsEnabled;
    console.log("Dynamics " + (dynamicsEnabled ? "ENABLED" : "DISABLED"));
  }
  if (key === 'l' || key === 'L') {
    useLOBPCG = !useLOBPCG;
    if (useLOBPCG) useCheb = false;
    console.log("LOBPCG " + (useLOBPCG ? "ENABLED" : "DISABLED"));
  }
  if (key === 'c' || key === 'C') {
    useCheb = !useCheb;
    if (useCheb) useLOBPCG = false;
    console.log("Chebyshev " + (useCheb ? "ENABLED" : "DISABLED"));
    if (useCheb) chebOmega = 1.0;  // reset recurrence
  }
  if (key === '+' || key === '=') {
    forceScale = Math.min(5.0, forceScale + 0.1);
    var sl = document.getElementById('forceSlider');
    if (sl) sl.value = Math.round(forceScale * 100);
    var el = document.getElementById('forceScaleVal');
    if (el) el.textContent = ' ' + forceScale.toFixed(1) + 'x';
  }
  if (key === '-' || key === '_') {
    forceScale = Math.max(0.0, forceScale - 0.1);
    var sl = document.getElementById('forceSlider');
    if (sl) sl.value = Math.round(forceScale * 100);
    var el = document.getElementById('forceScaleVal');
    if (el) el.textContent = ' ' + forceScale.toFixed(1) + 'x';
  }
  // In 3D fixed mode, arrow keys rotate the view; otherwise scroll slice (UP/DOWN only)
  if (window._view3D && window._view3D_fixed) {
    const rotStep = Math.PI / 36;  // 5 degrees
    if (keyCode === LEFT_ARROW) {
      window._view3D_yrot = (window._view3D_yrot || Math.PI/2) - rotStep;
    }
    if (keyCode === RIGHT_ARROW) {
      window._view3D_yrot = (window._view3D_yrot || Math.PI/2) + rotStep;
    }
    if (keyCode === UP_ARROW) {
      window._view3D_tilt = (window._view3D_tilt || Math.PI/4) - rotStep;
    }
    if (keyCode === DOWN_ARROW) {
      window._view3D_tilt = (window._view3D_tilt || Math.PI/4) + rotStep;
    }
  } else {
    const scrollStep = Math.max(1, Math.round(NN / 60));
    if (keyCode === UP_ARROW) {
      sliceK = Math.min(NN - 1, sliceK + scrollStep);
      updateParamsBuf();
    }
    if (keyCode === DOWN_ARROW) {
      sliceK = Math.max(1, sliceK - scrollStep);
      updateParamsBuf();
    }
  }
}
