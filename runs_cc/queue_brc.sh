#!/bin/bash
# r_c refit for the THREE-SECTOR boron atom (2026-12-29), mode=cells&mol=B: kernel B+3, three one-electron
# cells at 120 deg in the xy-plane, two of them partners. This is the dissociation limit of the BH
# construction whose dipole came out 1.324 D against the measured 1.27-1.385 D.
# Target: -(IE1+IE2+IE3) = -2.6233. r_c = 1.08 is carried from the PLANE partition and is not valid here.
# Protocol identical to queue_boron.sh so the atom and the molecule may be subtracted.
R=/Users/cgjoh/Development/H2O/runs_cc
CC() { echo "inner=1&win=2000&conv=0.00003&blog=120&nmax=400&reset&box=16&h=0.1&beta=1&betasc=250&betamix=0.5&betaiso=1&betanowall=1&freezeat=250&mg=1&dv=1.2&pc=5&normint=1&pot=direct"; }
rep() { grep -o "CONVERGED.*" $R/$1.log | tail -1 | sed 's/CONVERGED//' | awk '{printf "== %s %s\n", "'$1'", $0}'; }
run() { echo "-- starting $2"; $R/run.sh "$1&$(CC)&dump=$2" $R/$2.log $3; rep $2; }
for rc in "$@"; do
  run "mode=cells&mol=B&rcB=$rc" brc_$rc 6000
done
echo "-- done; target -2.6233"
