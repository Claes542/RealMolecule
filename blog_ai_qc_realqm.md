# Quantum Chemistry with AI, and the Restart that Was Never Made

Machine learning is now everywhere in quantum chemistry. DeepMind and Microsoft learn exchange–correlation functionals, neural networks serve as trial wave functions, "universal" force fields are trained across the periodic table, and AlphaFold predicts protein structures from sequence. A position paper argues that AI should be the main route forward: if the many-electron problem is truly hard, only learned approximations can make progress; if it merely lacks closed forms, learning will find them.

I have written a note setting these developments beside RealQM: [Quantum Chemistry with AI, and RealQM](https://claes542.github.io/RealMolecule/realqm_ai_qc.pdf) (also on the [Gallery](https://claes542.github.io/RealMolecule/gallery.html#news-ai-qc)). Here is the gist.

## AI on top of the standard model

Standard quantum mechanics describes N electrons by a linear Schrödinger equation in 3N-dimensional configuration space. Beyond a few electrons it cannot be computed as it stands. Chemistry has therefore always worked with reduced forms: Hartree–Fock, density functional theory with fitted functionals, coupled-cluster theory.

AI is the latest reduction. Look at the four main uses:

- **Learned functionals** (DM21, Skala) are trained on coupled-cluster reference energies.
- **Neural-network wave functions** (FermiNet, PauliNet) solve the 3N-dimensional equation with a new trial function, at a cost still steep in N.
- **Machine-learned force fields** are trained on DFT energies and forces.
- **AlphaFold** is trained on observed structures in the Protein Data Bank.

None of them changes the model. What AI changes is the cost of evaluating it, and where the approximation sits: in a learned function instead of a hand-made one.

Two consequences follow, and the critics of each area point to them:

1. **A learned method cannot be more accurate than its data**, except by chance. A functional trained on coupled-cluster energies reproduces coupled-cluster theory; a potential trained on DFT reproduces DFT, errors included.
2. **A good test score does not show what was learned.** A comment on DM21 separated the two meanings of a test: in physics it measures agreement with reality, in machine learning generalisation from training to test data. On protein folding, one study found current predictors do no better on experimental folding data than a trivial classifier based on chain length. Another reported that such tools often disregard physical rules of folding and overrate their own accuracy.

This is no criticism of machine learning as such. It follows from its role, which is to make a given model cheaper to use.

## Why there is no restart

The obvious question is whether anyone has tried the other branch: a new many-electron model in ordinary three-dimensional space, computable as it stands. Searching for one, I found almost nothing. The history explains why.

Schrödinger's first reading of his equation was physical: |ψ|² is a real charge density in space. The objection came at once. Einstein raised it with Lorentz on 1 May 1926, and Lorentz put it to Schrödinger on 27 May: for more than one particle the wave lives in 3N dimensions and cannot be a real wave in ours. Schrödinger replied on 6 June. That objection is exactly the point where RealQM begins.

In October 1926 Schrödinger visited Bohr in Copenhagen. In Heisenberg's recollection they argued for days, until Schrödinger exclaimed that if this damned quantum jumping were really to stay, he was sorry he had ever got involved with quantum theory.

Then came the shoot-out: the fifth Solvay conference, Brussels, October 1927. Born and Heisenberg ended their report on quantum mechanics with a declaration:

> *"We consider quantum mechanics to be a closed theory, whose fundamental physical and mathematical assumptions are no longer susceptible of any modification."*

De Broglie's pilot wave, the other realist proposal, met an objection from Pauli. Bacciagaluppi and Valentini argue that it was set aside without being refuted, a reading the standard account disputes. De Broglie gave it up soon afterwards, in Valentini's account largely because of misgivings about a physics grounded in configuration space. In 1928 Schrödinger publicly gave up the reality of the configuration-space wave function, though he stayed a critic for life, from the cat of 1935 to *Are there quantum jumps?* in 1952.

So both realist readings fell, and both over the same thing: the 3N dimensions. From then on one model was taught and computed, the linear equation in configuration space with its probability meaning, declared closed.

The alternatives that survived kept that equation. Bohmian mechanics adds trajectories to the same wave function. DFT moved the working variable to a three-dimensional density, but defines its functional through the configuration-space theory. Hartree's method of 1928 came closest to a three-dimensional model, and was absorbed into Hartree–Fock as the first step of a reduction. All the computational effort since has gone into reducing the configuration-space model, and AI is the latest form of that effort. Work on discovering theory with machine learning recovers the textbook model.

For a century the field has been held to one model. Whether a restart could reach chemistry has not been asked, because the question had no place to be asked.

## RealQM: taking up what was dropped in 1927

RealQM takes the other branch at the first step. It extends the hydrogen model to many electrons in ordinary three-dimensional space:

- Each electron is a charge density on its own domain; the domains do not overlap and together fill space.
- Each density satisfies the hydrogen Schrödinger equation on its domain, in the potential of the kernels and the other electrons.
- At a wall the homogeneous Neumann condition holds, and the position of the wall is a free boundary set by continuity of the density.

The model is non-linear but lives in three dimensions, so the cost grows with electrons times mesh, not exponentially. It is computed as it stands. Its basic form has no parameters beyond those of the hydrogen model.

What it reaches so far, with nothing fitted to the system computed:

- atoms from helium to krypton, total energies within about 4%, mean about 2%, with ionisation energies of the right size;
- X–H bond lengths from LiH to H₂O and the C₂ hydrocarbons, short by 2–6%;
- polarity of the right sign wherever lone pairs are domains of their own.

What it does not yet reach is stated just as plainly. Binding energies of the hydrides are 40–65% too strong with Neumann walls alone. Molecular shape is imposed, not produced. Carbon–carbon bonds are off by about ten per cent. These are results of the model, not repaired by fitted terms. A disagreement with experiment says something about the model, and the next step is a change of the model: stated in advance, the same for all systems, judged against experiment. A learned method in the same position has only one remedy, more data.

## Where AI and a three-dimensional model meet

There is one point of contact. Orbital-free DFT works with one density in three dimensions. Its kinetic energy is the von Weizsäcker term plus a Pauli term that keeps groups of electrons apart, and the Pauli term is its bottleneck. Several groups now learn it from Kohn–Sham data.

RealQM with Neumann walls has *exactly* the von Weizsäcker kinetic energy of the total density, because the domains do not overlap and the density is continuous across every wall. The binding it over-estimates is about the missing Pauli kinetic energy. So the two programmes address the same missing term. AI learns it from standard-QM data. RealQM supplies it by a rule fixed in advance, a wall cost √(−2ε) between electrons of different pairs, set by each domain's own eigenvalue and fitted to nothing, and tests the rule against experiment.

## The bottom line

Where reference data are good and a system lies within them, a learned method delivers that accuracy at low cost, and in protein structure AI has gone beyond what physics-based methods achieved. But it makes a closed theory cheaper to use, and leaves it closed.

RealQM reopens what Born and Heisenberg declared closed at Solvay in 1927. It is, as far as I can find, the only restart of the many-electron model in three dimensions since then. The aim is to find how far such a model reaches in chemistry, with proteins as a possible main application, and what it needs to reach further.
