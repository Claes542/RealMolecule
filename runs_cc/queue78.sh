#!/bin/bash
# 78 (2026-12-09): WATER MONOMER/DIMER TEST of the PRODUCTION construction (mode=gen, the chignolin/GAD/Zundel protocol of
# queue77, unchanged) before any new Water Simulator. Questions: (1) placement: the same water centred in two orientations
# (wg_water_c standard, wg_donor_c donor orientation) and in place (wg_donor, wg_acc) -- the old free-wall cells model moved
# by up to 45%; (2) monomer dipole vs 1.857 D and quadrupole vs Verhoeven-Dymanus (water_quadrupole.py); (3) dimer
# polarisation mu_ind = mu(dimer) - mu(donor) - mu(acc), same grid frame (center:false), vs CCSD(T)/aug-cc-pVTZ counterpoise
# (runs_cc/wdimer_ref.py -> ref_wdimer/). Geometry: wd_dimer_R5.5 (R(OO) 5.5 bohr, O-H 0.9572 A, HOH 104.52). After queue77.
R=/Users/cgjoh/Development/H2O/runs_cc
S=/private/tmp/claude-501/-Users-cgjoh-Development-H2O/ec531292-9ff8-4ec4-877b-d412946b52fd/scratchpad
until grep -q Q77DONE $R/queue77.out 2>/dev/null; do sleep 60; done
A="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&h=0.1&box=20&beta=1&betaiso=1&betasc=250&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&pc=5&stopdrho=3e-5&normint=1&pot=direct&mg=1"
for f in wg_water_c wg_donor_c wg_donor wg_acc wg_dimer; do n=w78_${f#wg_}; rm -f $R/$n.log*
  $R/run.sh "$A&mol=wgen/$f&dump=$n" $R/$n.log 8000
  e=$(cd /Users/cgjoh/Development/H2O; python3 tools/check_energy.py $n $S/dumps --iso --log=$R/$n.log 2>&1 | grep "E independent" | sed 's/.*K) //')
  echo "== $f solver $(grep -oE '<E>=[-0-9.]+' $R/$n.log | tail -1) indep $e | $(grep -o 'mu_x=[^ ]* mu_y=[^ ]* mu_z=[^ "]*' $R/$n.log | tail -1)"
  [ $f != wg_dimer ] && (cd $R; python3 water_quadrupole.py $S/dumps $n 2>&1 | tail -4)
done
echo Q78DONE
