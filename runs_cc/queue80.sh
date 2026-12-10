#!/bin/bash
# 80 (2026-12-10): OPTIMAL dv AGAINST THE FREE-BOUNDARY / OUTER-LOOP SCHEDULE, multigrid preconditioner (?pcmg=1), water
# (wgen/wg_water_c, production gen protocol). Baseline pc=5 dv=1.2 (queue78 w78_water_c: indep -17.61561, mu_z 1.3751, 2500 steps)
# and schedule A (everything in steps: freezeat/betasc/chg 250) at dv 5/20 were run 2026-12-10 (tmp pcmg_w_dv*). The walls move
# a fixed amount PER STEP, beta updates and the stop test (stopdrho, per unit pseudo-time) run every chg/betasc steps. Here:
#   B = all three scaled to equal pseudo-time: n = 250*1.2/dv (walls get only n moves);
#   C = walls frozen at 250 STEPS (full wall motion), beta update and change monitor every n steps (pseudo-time).
R=/Users/cgjoh/Development/H2O/runs_cc
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
A0="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&h=0.1&box=20&beta=1&betaiso=1&betamix=0.5&win=100000&pc=5&pcmg=1&stopdrho=3e-5&normint=1&pot=direct&mg=1&mol=wgen/wg_water_c"
run() { local tag=$1 dv=$2 frz=$3 n=$4; local nm=w80_${tag}_dv$dv; rm -f $R/$nm.log*; local t0=$(date +%s)
  $R/run.sh "$A0&dv=$dv&freezeat=$frz&betasc=$n&chg=$n&dump=$nm" $R/$nm.log 5400
  local e=$(python3 /Users/cgjoh/Development/H2O/tools/check_energy.py $nm $S/dumps --iso --log=$R/$nm.log 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== $tag dv $dv freezeat $frz betasc/chg $n  $(( $(date +%s) - t0 ))s  $(grep -oE 'CONVERGED[^"]* at step [0-9]+' $R/$nm.log | tail -1 | grep -oE 'step [0-9]+')  solver $(grep -oE '<E>=[-0-9.]+' $R/$nm.log | tail -1)  indep $e | $(grep -o 'mu_z=[^ "]*' $R/$nm.log | tail -1)"; }
cd /Users/cgjoh/Development/H2O
run B 5 60 60
run B 20 15 15
run C 5 250 60
run C 10 250 30
run C 20 250 15
echo Q80DONE
