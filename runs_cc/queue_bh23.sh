#!/bin/bash
# 2026-12-29: BORON AS 2+3 -- three ONE-ELECTRON valence cells (splitType 14), nothing fitted but r_c.
# frame14 makes the atom's sectors type-14 cells; lpsplit splits the 2e lone-pair sector into two one-electron
# halves; ld=60 is the value that makes the three cells EQUIVALENT (the LP sector sits opposite the only bond,
# so halves at 180 +- 60 land at 120 and 240) -- geometry, not a fit. betawkb=1: per-cell Pauli wall
# sqrt(2 max(V-eps,0)); betanowall=1: walls move by density continuity, the adopted law.
R=/Users/cgjoh/Development/H2O/runs_cc
while pgrep -f "run.sh mode=" >/dev/null; do sleep 30; done
CC() { echo "inner=1&win=2000&conv=0.00003&blog=120&nmax=400&reset&box=$2&h=$1&beta=1&betasc=1000&betaiso=1"; }
rep() { echo "== $1 $(grep -E 'CONVERGED [a-z]' $R/$1.log | grep -o 'E=[-0-9.]*' | head -1) | $(grep 'CONVERGED h2_' $R/$1.log | grep -o 'mu_z=[-0-9.]*au' | tail -1)"; grep -h -i -o '"[^"]*rror[^"]*' $R/$1.log | head -3; }
run() { $R/run.sh "$1&$(CC $3 $4)&dump=$2" $R/$2.log $5; rep $2; }
K="betawkb=1&betasc=500&betanowall=1&freezeat=10000"
# the three-cell construction, and frame14 alone (one 2hom lone pair) as the matched control
run "mode=gen&$K&frame14=1&lpsplit=1&ld=60&mol=bh&rcB=1.08" bh23_split 0.1 16 40000
run "mode=gen&$K&frame14=1&mol=bh&rcB=1.08"                  bh23_ctrl  0.1 16 40000
echo BH23DONE
