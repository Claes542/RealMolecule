#!/bin/bash
# 2026-12-29: BH with the CONE partition and the CONSTANT Pauli wall. The recorded cone numbers (mu 1.09 D
# against ~1.27-1.39 D measured, R_e 2.17, D_e 0.224; project_bh_cone_beh2) were taken with FREE walls, the
# regime now known to be wrong for a lone|bond interface. The cone gives the single electron one third of the
# solid angle (cos half-angle 1/3), which is what three equivalent cells would give by symmetry; bb=2,1 with
# bpair=1 makes the bond cell a 2hom pair over a bare proton. r_c 1.11 is the recorded cone value, fitted so
# the B atom sits on -(IE1+IE2+IE3) = -2.6233. Protocol carries normint=1 and pc (project_vee_lag_psi_hold:
# without them the direct-path V_ee sits ~1 % high at convergence).
R=/Users/cgjoh/Development/H2O/runs_cc
# wait for EVERY other queue to finish, not just for a gap between two of its runs
while pgrep -f "queue6.sh" >/dev/null || pgrep -f "run.sh mode=" >/dev/null; do sleep 30; done
CC() { echo "inner=1&win=2000&conv=0.00003&blog=120&nmax=400&reset&box=16&h=0.1&beta=1&betasc=250&betamix=0.5&betaiso=1&betanowall=1&freezeat=250&mg=1&dv=1.2&pc=5&normint=1&pot=direct"; }
rep() { echo "== $1 $(grep -E 'CONVERGED [a-z]' $R/$1.log | grep -o 'E=[-0-9.]*' | head -1) | $(grep 'CONVERGED h2_' $R/$1.log | grep -oE 'mu_x=[^\"]*' | tail -1)"; grep -h -i -o '"[^"]*rror[^"]*' $R/$1.log | head -2; }
run() { $R/run.sh "$1&$(CC)&dump=$2" $R/$2.log $3; rep $2; }
X="el=B&bb=2,1&rcX=1.11&cone=0.33333333"
# the B atom in the SAME cone construction -- the dissociation reference
run "mode=x&$X"                            bcone_atom 20000
# the R scan
for Rv in 2.1 2.2 2.3 2.4 2.5; do
  run "mode=xh&$X&Hbare=1&bpair=1&R=$Rv"   bcone_R$Rv 20000
done
echo BCONEDONE
