#!/bin/bash
# 2026-12-29: BORON, three constructions at one protocol. A plane (1/2:1/2, lone pair 2hom), B cone
# (1/3:2/3, lone pair 2hom), C three sectors (1/3 each, the two non-bonding electrons SPLIT). B and C share
# the bond's solid angle and differ only in whether those two electrons share a domain -- the 2hom-vs-split
# question for a lone pair, asked where the geometry is held fixed. Constant Pauli wall beta = sqrt(-2 eps)
# per domain (the per-cell form was refuted on water, ammonia and CH4 today); walls by density continuity;
# normint=1 and pc against the known V_ee lag. r_c 1.11 (cone) / 1.08 (plane) are the recorded fitted values;
# the three-sector partition needs its own refit against -(IE1+IE2+IE3) = -2.6233 before its ENERGY is quoted.
R=/Users/cgjoh/Development/H2O/runs_cc
CC() { echo "inner=1&win=2000&conv=0.00003&blog=120&nmax=400&reset&box=16&h=0.1&beta=1&betasc=250&betamix=0.5&betaiso=1&betanowall=1&freezeat=250&mg=1&dv=1.2&pc=5&normint=1&pot=direct"; }
rep() { echo "== $1 $(grep -E 'CONVERGED [a-z]' $R/$1.log | grep -o 'E=[-0-9.]*' | head -1) | $(grep 'CONVERGED h2_' $R/$1.log | grep -oE 'mu_x=[^\"]*' | tail -1)"; grep -h -i -o '"[^"]*rror[^"]*' $R/$1.log | head -2; }
run() { echo "-- starting $2"; $R/run.sh "$1&$(CC)&dump=$2" $R/$2.log $3; rep $2; }
X="el=B&bb=2,1&rcX=1.11&cone=0.33333333"
# gen mode FIRST: it is the mode that ran today (ch4, water, nh3). mode=xh loaded and never stepped
# (Chrome at 0 % CPU, run.sh relaunched it once after a 600 s stall), so the cone rows follow and will say
# whether that is mode=xh, the cone, or the protocol.
run "mode=gen&betanowall=1&frame14=1&lpsplit=1&ld=60&mol=bh&rcB=1.08" bh23_split 20000   # C: three sectors
run "mode=gen&betanowall=1&frame14=1&mol=bh&rcB=1.08"    bh23_ctrl   20000   # A: plane (hemispheres)
run "mode=xh&$X&Hbare=1&bpair=1&R=2.3"                   bcone_R2.3  20000   # B: cone, at the measured R
run "mode=x&$X"                                          bcone_atom  20000   # the cone B atom
for Rv in 2.1 2.2 2.4 2.5; do
  run "mode=xh&$X&Hbare=1&bpair=1&R=$Rv"                 bcone_R$Rv  20000   # the rest of the cone scan
done
echo BORONDONE
