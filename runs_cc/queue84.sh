#!/bin/bash
# 84 (2026-12-10): LOCAL PATH VALIDATION (plan memory project_local_path_plan, step 1). Production protocol, identical except
# pot=direct vs pot=local&locbox=1 (one total potential + compact self boxes). Pass: indep E within ~2 mHa, dipole within 1%.
# formaldehyde (box 16) and alanine dipeptide C7eq (box 20): both paths fresh. Chignolin pieces (AMBER embedding): local only,
# against queue75's direct fa_ runs (cap_r04_05 box 18, frag_r05 box 22, Trp9 frag_r09 h0.12 box 28 -- local 'sawtoothed' before).
R=/Users/cgjoh/Development/H2O/runs_cc
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
until grep -q Q83DONE $R/queue83.out 2>/dev/null; do sleep 60; done
A="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&beta=1&betaiso=1&betasc=250&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&pc=5&stopdrho=3e-5&normint=1&mg=1"
cd /Users/cgjoh/Development/H2O
rep() { local n=$1; local e=$(python3 tools/check_energy.py $n $S/dumps --iso --log=$R/$n.log 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== $n $2 $(grep -oE 'CONVERGED[^\"]* at step [0-9]+: <E>=[-0-9.]+' $R/$n.log | tail -1 | grep -oE 'step [0-9]+: <E>=[-0-9.]+') indep $e | $(grep -o 'mu_x=[^ ]* mu_y=[^ ]* mu_z=[^ \"]*' $R/$n.log | tail -1)"; }
run() { local n=$1 q=$2; rm -f $R/$n.log*; local t0=$(date +%s); $R/run.sh "$A&$q&dump=$n" $R/$n.log 12000; rep $n "$(( $(date +%s) - t0 ))s"; }
for m in "formaldehyde formaldehyde 16" "ala ala_conf/ala_c7eq 20"; do set -- $m
  run v84_${1}_direct "h=0.1&box=$3&mol=$2&pot=direct"
  run v84_${1}_local  "h=0.1&box=$3&mol=$2&pot=local&locbox=1"
done
for pb in "cap_r04_05 18 0.1" "frag_r05 22 0.1" "frag_r09 28 0.12"; do set -- $pb
  run v84_${1}_local "h=$3&box=$2&mol=frag_chig/$1&extq=frag_chig/${1}_envamb&pot=local&locbox=1"
  rep fa_$1 "(queue75 direct baseline)"
done
echo Q84DONE
