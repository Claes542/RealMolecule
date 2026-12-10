#!/bin/bash
# 83 (2026-12-10): IS A COARSER MESH ENOUGH FOR THE CHARGE GEOMETRY? fa_cap_r04_05 (queue75: h 0.1, box 18 -> 180^3, production
# protocol pc=5 dv=1.2, AMBER embedding; step 2750 <E> -40.210770, indep -39.66065, mu (-0.6907,-0.6706,2.9712) au, 721 s) rerun
# UNCHANGED except h: 0.15 (120^3) and 0.2 (90^3). Compare dipole (the charge geometry), energy, time. After queue82.
R=/Users/cgjoh/Development/H2O/runs_cc
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
until grep -q Q82DONE $R/queue82.out 2>/dev/null; do sleep 60; done
A="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&beta=1&betaiso=1&betasc=250&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&pc=5&stopdrho=3e-5&normint=1&pot=direct&mg=1&box=18&mol=frag_chig/cap_r04_05&extq=frag_chig/cap_r04_05_envamb"
cd /Users/cgjoh/Development/H2O
for hh in 0.2 0.15; do n=q83_cap0405_h$hh; rm -f $R/$n.log*; t0=$(date +%s)
  $R/run.sh "$A&h=$hh&dump=$n" $R/$n.log 6000
  e=$(python3 tools/check_energy.py $n $S/dumps --iso --log=$R/$n.log 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== h $hh: $(( $(date +%s) - t0 ))s $(grep -oE 'CONVERGED[^\"]* at step [0-9]+: <E>=[-0-9.]+' $R/$n.log | tail -1 | grep -oE 'step [0-9]+: <E>=[-0-9.]+') indep $e | $(grep -o 'mu_x=[^ ]* mu_y=[^ ]* mu_z=[^ \"]*' $R/$n.log | tail -1)"
done
echo "== reference h 0.1 (queue75): 721 s, step 2750 <E>=-40.210770 indep -39.66065 | mu (-0.6907, -0.6706, 2.9712) au"
echo Q83DONE
