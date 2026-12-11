#!/bin/bash
# 85 (2026-12-10): WALL RULE TEST -- is the solver's density-continuity wall position the ENERGY minimum, and does the energy
# minimum give the right polarity? Water (wg_water_c), production gen protocol; walls of the converged w78_water_c moved by
# tools/wall_shift_seed.py (bond domains +T, lone pairs -T, nothing imported) and HELD (?fixed=1). T = 0 is the continuity
# position. Measured: independent E (the minimum over T), dipole (exp 1.857, CCSD(T) 1.839 D), quadrupole. After queue84.
R=/Users/cgjoh/Development/H2O/runs_cc
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
until grep -q Q84DONE $R/queue84.out 2>/dev/null; do sleep 60; done
A="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&h=0.1&box=20&beta=1&betaiso=1&betasc=250&betamix=0.5&chg=250&win=100000&dv=1.2&pc=5&stopdrho=3e-5&normint=1&pot=direct&mg=1&fixed=1&mol=wgen/wg_water_c"
cd /Users/cgjoh/Development/H2O
for T in 0 -0.1 0.1 -0.2 0.2 -0.3 0.3; do n=w85_T$T; sd=ws85_T$T
  python3 tools/wall_shift_seed.py $S/dumps w78_water_c $T $R/seeds/$sd | head -1 | cut -c1-160
  rm -f $R/$n.log*; t0=$(date +%s)
  $R/run.sh "$A&seed=$sd&dump=$n" $R/$n.log 6000
  e=$(python3 tools/check_energy.py $n $S/dumps --iso --log=$R/$n.log 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== T $T: $(( $(date +%s) - t0 ))s $(grep -oE 'CONVERGED[^\"]* at step [0-9]+: <E>=[-0-9.]+' $R/$n.log | tail -1 | grep -oE 'step [0-9]+: <E>=[-0-9.]+') indep $e | $(grep -o 'mu_z=[^ \"]*' $R/$n.log | tail -1)"
  (cd $R; python3 water_quadrupole.py $S/dumps $n 2>&1 | grep -E "mu_z|Theta" | head -2)
done
echo Q85DONE
