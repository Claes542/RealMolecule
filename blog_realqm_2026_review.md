# RealQM in 2026: from a browser sketch to a measured model

*Claes Johnson · 31 December 2026*

Ten months, 2221 commits, 774 pages, one model whose boundaries are now known
rather than guessed. This is a review of where the RealQM computational programme
started in 2026, what it established, what it had to withdraw, and what 2027 is
positioned to decide.

---

## 1. The starting point: 2 March 2026

The repository's first commit is dated **2 March 2026**: *"Quantum simulations: H2,
Li, LiH, Li+, H3 molecules"* — a browser p5.js sketch. Within three days it had a
molecule builder for five atoms, water, ethanol, and a (promptly reverted)
multigrid Poisson solver. The entire apparatus the year ends with did not exist:
no GPU solver, no axisymmetric 2D check, no force computation, no partition rule,
no Pauli walls, no validation against Hartree–Fock or coupled cluster.

What *did* exist at the start was the model's premise, unchanged all year and worth
restating because everything below depends on it:

> N real one-electron functions on **non-overlapping** 3D regions; the one-electron
> Schrödinger kinetic energy for each; Coulomb pairs counted once. No determinant,
> no antisymmetry, no basis set, no spin. **Electrons have identity.**

Pauli exclusion is not a symmetry postulate here — it is the non-overlap of the
regions. That single substitution is the whole wager, and 2026 was the year it was
put under instruments.

---

## 2. What the year built

| | |
|---|---|
| Driver pages | 774 HTML, incl. 42 blog/essay pages |
| Core solver | `molecule.js`, 9321 lines (WebGPU, direct and local potential paths) |
| Python tools | 118, incl. the axisymmetric 2D solvers and independent energy checkers |
| Run queues | 251 batch scripts under `runs_cc/` |
| Book | *Real Quantum Mechanics* (Body & Soul Vol. VI), 45 chapters |
| Research record | 151 topic files, continuously cross-checked |

Three instruments mattered more than the rest:

- **`molecule.js`** — the faithful 3D solver, non-overlapping domains, GPU.
- **The axisymmetric 2D solvers** (`tools/axisym_*.py`) — exact for one electron,
  cheap enough to run a mesh ladder, which is where nearly every quantitative
  verdict of the second half of the year was settled.
- **Independent energy recomputation** (`tools/check_energy.py`) — the habit of
  never quoting a solver energy without recomputing it from the dumped state. This
  caught a 2.5 Ha under-reported electron repulsion in the >5-domain path in
  November, which had been silently inflating a whole class of results.

The shape of the year's effort shows in the commit distribution: a build phase
(March–June), a writing and submission phase (July–October, peaking at 413
commits in October), and then a **measurement phase** (November–December) in
which the rate of new code fell and the rate of *verdicts* rose.

---

## 3. What was established

### The model works where it was claimed to work

- **Atoms.** Nothing fitted to observation: Li–Ne within ±2 % (mean 0.9 %),
  He–Kr within 4.1 % (mean 2.2 %) at a converged mesh, from one construction —
  pairs and octets with Pauli walls on the radial boundaries.
- **The periodic table as packing.** Shell capacities 2, 8, 18 follow from the
  geometry of packing electron densities, with parity closing each row. This
  replaced the ionisation energies that had been the soft spot of the atoms paper.
- **Geometry, at two centres.** Bond lengths come out 2–9 % short across hydrides
  and diatomics; the pattern is consistent, not scattered.
- **Molecular recognition at short range.** H-bond geometry (water dimer
  H···O 1.87 Å, O–O 2.95 Å), cyclic tetramer, ion solvation (Na⁺(H₂O)₆ at
  2.37 Å vs 2.40 Å observed), proton transfer, acid dissociation.
- **The H₂ bond has a mechanism.** Standard quantum mechanics offers several
  accounts of what binds H₂ and has decided among none of them. RealQM's account
  is the model itself, and it is checkable — which is the point of the comparison,
  not the energies.
- **Nuclear extension.** Binding as dual Coulomb confinement reproduces the alpha
  particle at 103 % and the ladder at 107–108 % with one scale, against a QCD
  programme that after 53 years still has no parameter-free nuclear binding.
- **Forces are conservative** with frozen continuity walls — a necessary condition
  for any future dynamics, and it holds.

### The partition rule, settled

The year's main *structural* result is the pair rule, arrived at empirically and
now fixed: **a 3D domain holds one electron or a two-electron homogeneous pair
(2hom), never three or four.** Radial 3-fold and 4-fold shells survive only as
spherical averages of a split into ≤2-electron domains. Shared pairs — core, lone,
bonding — are 2hom; electrons that must avoid each other are 2split.

Two long-standing ambiguities collapsed into this in December:

- **2hom *is* restricted Hartree–Fock**, exactly, at two electrons (matching to
  5 × 10⁻⁵ on H₂). It is not a separate construction but a limit.
- **2hom is reachable from 2split by a wall cost.** What looked like a discrete
  choice between two constructions is a value of one boundary coefficient.

### The decision of 31 December: the basic model is the basic Pauli model

For most of the year the "basic model" meant *all walls free* — Neumann, no cost —
with Pauli walls presented as an extension. **That is now inverted, and the reason
is qualitative, not quantitative:** free walls bind helium dimer by 0.55 Ha where
the truth is repulsive, and bind the H₂ triplet at −0.277 where same-spin electrons
must repel. A baseline that predicts helium dimerises is not a baseline.

The basic model now has three rules and nothing fitted:

1. Inside a pair, the wall is **free** (∂u/∂n = 0).
2. At core|valence, an **s-node constraint**, radius from the atom's ionisation energy.
3. Between closed shells or same-spin groups, an **evanescent Robin condition**,
   β = √(2 max(V − ε, 0)).

Nothing computed changes. The book and articles, which present the free-wall
version as the model, need rewriting around this.

---

## 4. What was withdrawn

A research record is worth what its retractions are worth. 2026 withdrew a great
deal, nearly always because a control was run that had not been run before:

- **A 555 meV hopping barrier** — withdrawn in August when the mesh ladder showed
  it does not converge. The verdict had rested on a 10 % margin it could not support.
- **A 20 %-low helium polarisability** — withdrawn; it came from a blob model with
  no electron repulsion.
- **The proton–electron cloud nucleus** — withdrawn and replaced.
- **The no-neutrino claim** in beta decay — killed; the phase-coincidence half-life
  survived.
- **Neon's ionisation energy from the 3D octet** — failed outright (89–108 eV
  against 21.56), and said so.
- **The β programme itself** — closed in December **by measurement**, which is the
  cleanest result of the year and is described in §5.
- **Several of my own intermediate numbers**, including a reference FCI set that was
  systematically low by up to 20 % and had been carried across a session boundary
  unverified. Everything resting on it was rescored.

The working rules that now govern the repository — step ladder, mesh ladder, print
the geometry actually built, suspect the instrument before redesigning the model,
never retype a number between messages — were each written after one of these cost
a day or more.

---

## 5. The sharpest result of the year: β is a coefficient, the defect is an exponent

The extended model's one adjustable ingredient is β, the Robin coefficient on a
wall between domains. Through the autumn it looked like the lever that could carry
the model from geometry to energetics. December closed that off, in five steps:

1. A β that varies freely per molecule is **vacuous** — one free function matching
   one curve.
2. The non-vacuous forms are a constant per wall class, or a universal function of
   one local variable. The first fails: β drifts 0.142 → 0.307 where the physics
   permits 15.7 %, seven times more than the rule allows. The second fails: the
   required β **reverses sign** between H₂ and Li₂, and a negative β means the
   function grows into the wall — an attraction, not an exclusion. No wall law
   produces that.
3. The *derived* geometric field β(x) = κ·cos θ, run self-consistently with nothing
   fitted, cuts the worst dissociation error from 826 % to 156 % — a genuine
   improvement, and still not a solution.
4. With one fitted number either way, uniform and field β are a wash.
5. **The reason is an exponent.** The wall gain is a one-electron quantity decaying
   as e^{−κR}; true covalent binding decays as e^{−2κR}. The measured tail exponent
   is 0.74 /bohr against 1.40 for full configuration interaction, and a ninefold
   mesh refinement moves it only to 0.77 — converged physics, not numerics.

**A coefficient cannot change an exponent.** No β — constant, field, or any
function of local geometry — can reach bond breaking. That is a limit of the
construction, located precisely, and it is more useful than another fitted curve
would have been.

---

## 6. Publication record

Four submissions are out and the rest are held. The year's publishing lesson was
mostly about venues:

- **Foundations of Physics** — desk-rejected the RealQM flagship, no review, no
  argument. Gatekeeping, not a scientific verdict, but it closes that venue.
- **Progress in Physics** — rejected on a **blanket ban on any AI involvement**,
  triggered by the honest disclosure line. The disclosure stays; the venue is
  closed to this programme.
- **IJQC** — the atoms paper went to review, both referees reported, major
  revision was submitted 3 October, **rejected 15 December**.
- **Physics Essays** holds RealNucleus4 and QCDBinding; **Annales de la Fondation
  Louis de Broglie** holds the foundational formulation.

**Decision of 11 December: hold new submissions and Zenodo deposits while the
model is under development.** Given what December then established about β and the
basic model, that was the right call — two of the papers in the queue describe a
basic model that no longer is one.

An AI-disclosure principle was also settled and is worth stating publicly:
**computational assistance is verifiable against experiment and is disclosed as
such; the prose and the argument are the author's own.** That makes the disclosure
literally accurate, and it is why the record above can be audited.

---

## 7. Present state, 31 December 2026

What the basic model is measured to do, stated as bluntly as the record allows:

| | |
|---|---|
| One electron | **Exact** |
| Inside a 2hom pair | **Exactly right** (it is RHF there) |
| Atoms | **±2 % row 2, 4.1 % to Kr**, nothing fitted — partly by cancellation |
| Bond lengths | **2–9 % short**, consistently |
| Binding energies | **Over-bound**, systematically |
| Closed-shell repulsion | **Right sign** under Pauli walls, 1.3–3× too strong |
| Dissociation | **Wrong exponent** — the one defect no coefficient fixes |
| Torsion | Right sign, over-stiff by ~50 % (ethene barrier 150 % of observed) |
| Amide / peptide plane | **Wrong sign** — the twisted form comes out 19.6 kcal/mol *below* planar, against +18 observed |
| Dispersion, three centres, polarity | Out of reach |

The pattern, visible only once the whole table is assembled: **everything the model
gets right beyond one electron, it gets right at the observed geometry.** Relaxed
geometries, dissociation curves and barrier heights are where it drifts, and they
drift in a way now traced to a single cause — the wall energy carries the wrong
distance dependence.

Against that, one principle makes the model immediately usable:

> **Differences within one composition cancel their errors; differences across
> compositions do not.**

The ethene torsion run shows this starkly: 3.7 Ha of absolute energy difference
between two wall treatments, and a meaningful barrier in both. Energy
*differences* at fixed pair inventory — conformers, hydrogen-bonded dimers,
isodesmic comparisons — are where the model's errors subtract. Atomisation
energies are where they add.

---

## 8. Prospects for 2027

**Three things are positioned to be decided, and one is positioned to be built.**

### Decidable in 2027

1. **The exponent.** This is now the central question of the programme, and it is
   sharp enough to attack. The wall effect decays as e^{−κR} because it is a
   one-electron quantity; genuine covalent binding is two-electron. Either RealQM
   produces a two-electron interface mechanism *without* importing
   indistinguishability — which would be the real advance — or dissociation stays
   out of reach and the model's domain is permanently the neighbourhood of the
   observed geometry. Generalised valence bond was examined as the measuring stick
   and does reach the right exponent, but it reaches it through exchange, which is
   not a legitimate ingredient here. **Either outcome is publishable**; what is not
   publishable is leaving it ambiguous.

2. **The peptide plane.** Found inverted on 31 December in runs that had been
   sitting unscored since 30 November. For a programme whose stated application is
   proteins, this is the gate. The amide barrier is the constraint that makes a
   backbone a backbone; a model that prefers the twisted amide cannot fold
   anything. Diagnosing it — construction, wall class, or the exponent again —
   is the first task of January.

3. **Conformational energy differences at fixed composition.** The one use of the
   basic model that its own error structure endorses. The machinery is largely in
   place; ethane staggered-versus-eclipsed is the one missing piece, and it is a
   single parameter in an existing builder. A clean isodesmic or conformer set,
   scored on ΔE with the ~50 % torsional over-stiffness as the characterised
   leading error, is both the fairest test and the most honest advertisement.

### Buildable in 2027

4. **A 100-residue protein on a laptop, parameter-free.** The goal set in December,
   and the only part of the programme that is a *computing* problem rather than a
   physics one. The local-potential path is the route (capacity roughly 470
   residues at h = 0.2 in 10 GB, against N² for the direct path); villin's 596
   atoms already run on a 300³ grid at 3.4 s/step. The deliverable is the
   electrostatic picture at a given geometry — which is exactly what the model is
   good at — not folding, which needs forces the model does not yet score correctly.

### What should not be attempted

Dispersion. Absolute atomisation energies. Blind folding. Anything that needs the
dissociation limit before the exponent question is answered. Each has been tested
and each failed for a reason now understood, and attempting them again before the
cause is removed would only re-derive the same verdict at the same cost.

---

## Closing

The honest summary of 2026 is that the model did not get much better, and the
knowledge of it got enormously better. In March there was a sketch that produced
plausible pictures. In December there is a construction with three rules, no
fitted parameters, a measured accuracy on every class of system it has been put
to, and — more valuable than any of that — a **located defect**: the wall energy
carries the wrong power of distance, which explains the over-binding, the short
bonds, the over-stiff torsions and the failed dissociation as one fault rather
than four.

A model with one known defect is in better shape than a model with four unexplained
successes. 2027 either removes that defect or accepts the domain it implies, and
both are real outcomes.
