#!/bin/bash
# 81 (2026-12-10): MULTIGRID PRECONDITIONER ON CHIGNOLIN PIECES (many walls). queue75's embedded pieces (fa_cap_r04_05 box 18,
# fa_frag_r05 box 22; pc=5 dv=1.2, betasc=chg=freezeat=250) rerun with ?pcmg=1&dv=10&betasc=30&chg=30 (queue80's optimum on water:
# exact, 3.7x). Same molecule files, embedding, h, box. Compare solver E, independent E, dipole, steps, time.
R=/Users/cgjoh/Development/H2O/runs_cc
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
A="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&beta=1&betaiso=1&betasc=30&betamix=0.5&chg=30&freezeat=250&win=100000&dv=10&pc=5&pcmg=1&stopdrho=3e-5&normint=1&pot=direct&mg=1"
cd /Users/cgjoh/Development/H2O
for pb in "cap_r04_05 18" "frag_r05 22"; do set -- $pb; p=$1; box=$2; n=fp_$p; rm -f $R/$n.log*; t0=$(date +%s)
  $R/run.sh "$A&h=0.1&box=$box&mol=frag_chig/$p&extq=frag_chig/${p}_envamb&dump=$n" $R/$n.log 20000
  e=$(python3 tools/check_energy.py $n $S/dumps --iso --log=$R/$n.log 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== $n  $(( $(date +%s) - t0 ))s  $(grep -oE 'CONVERGED[^"]* at step [0-9]+: <E>=[-0-9.]+' $R/$n.log | tail -1 | grep -oE 'step [0-9]+: <E>=[-0-9.]+')  indep $e | $(grep -o 'mu_x=[^ ]* mu_y=[^ ]* mu_z=[^ "]*' $R/$n.log | tail -1) | $(grep -ciE 'PCMG shader|GPU init failed' $R/$n.log) err"
done
echo Q81DONE
