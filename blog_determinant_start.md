# What Does Quantum Chemistry Start From?

Every quantum chemistry method in major use today starts from the same mathematical object: a **determinant of one-electron wave functions**. Kohn–Sham DFT, by far the most used method, starts from one. Hartree–Fock is one. The correlated methods of the accuracy standard, MP2 and coupled cluster CCSD(T), start from the Hartree–Fock determinant and add corrections. Multi-reference methods start from several. So do quantum Monte Carlo, the semi-empirical methods and the algorithms written for quantum computers.

I have added a section and a table on this to my article [Hartree–Fock, DFT and RealQM: Mathematical Forms and Codes](https://claes542.github.io/RealMolecule/realqm_vs_hf.pdf).

## Why the determinant

A determinant of N one-electron functions changes sign when two electrons are exchanged, as the theory requires, and vanishes when two functions coincide: the exclusion principle comes for free. Its energy reduces to integrals over one and two electrons, which can be computed. And determinants are complete: every antisymmetric N-electron function can be written as a sum of them.

The theory does not require it. Hylleraas's helium function of 1929 contains the distance between the two electrons directly and converges far faster than any sum of determinants. Pair functions, correlation factors and learned many-electron orbitals are all allowed. What every one of them shares is antisymmetry imposed on **one function in 3N dimensions**.

## The two lists

**Start from determinants of one-electron functions:**
Kohn–Sham DFT and TDDFT · Hartree–Fock · MP2 · coupled cluster CCSD, CCSD(T), DLPNO · configuration interaction · CASSCF, CASPT2, MRCI · DMRG · quantum Monte Carlo · F12 methods · valence bond · semi-empirical and tight-binding methods · quantum-computer algorithms.

**Do not:**
- *not quantum at all:* force fields (AMBER, CHARMM), machine-learned potentials, Poisson–Boltzmann electrostatics;
- *quantum, but niche:* orbital-free DFT, Hylleraas-type functions, density-matrix methods, neural-network wave functions;
- RealQM.

## What the lists say

Every quantum method in major use starts from the determinant. The methods that do not are either not quantum, and they are fitted or trained on calculations that are (force-field charges are fitted to Hartree–Fock, machine-learned potentials are trained on DFT or coupled cluster), or they are confined to few electrons or special regimes.

So the practice of quantum chemistry rests on one construction, chosen in 1929–1930 by Slater and Fock because it made Hartree's three-dimensional orbitals antisymmetric. It works, and it is computable, but it places the electrons in 3N dimensions and pays for that with every method's cost and every functional's approximation.

Orbital-free DFT is the one method in wide use that computes electrons in three dimensions without orbitals, and it is held back by its kinetic-energy functional. RealQM computes them in three dimensions too, with each electron, or pair, on its own region of space and the kinetic energy of Schrödinger's equation for one electron. It is not a determinant method and not a fitted one. Whether a model of that kind can match what the determinant has done for chemistry is the question the work on the [Gallery](https://claes542.github.io/RealMolecule/gallery.html) is testing, with its successes and its failures stated.
