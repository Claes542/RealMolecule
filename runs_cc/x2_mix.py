"""DOES THE FITTED MIXING WIDTH TRANSFER FROM H2 TO Li2 AND Na2? (2026-12-30, Claes' question)

Partial mixing (hom <-> split) is the knob for a bond pair, as beta is the knob for a non-partner wall: two atoms
with ONE valence electron each give exactly one bond pair and NO non-partner valence wall, so beta has nothing to
act on there and the mix is the whole law (the valence-count ladder, 2026-12-30).

The mix was fitted on H2 ALONE: l = 0.5820 bohr, chosen so the Numerov fundamental on RealQM's own mixed curve
equals the MEASURED 4158.53 cm^-1, which then predicted the overtone to +0.7 %, B_0 to -2.5 % and R_e to +1.5 %
(project_partial_mixing_phasefield). Whether one width carries to another element has never been tested. This is
the exact analogue of today's beta transfer, which FAILED across wall classes (He2's beta = 1.4 on H2's own wall
leaves H2 unbound by 54 kcal/mol).

GATE FIRST. Linear(iface='weak', wmix=l) must reproduce runs_cc/h2_phasefield.py on H2 before any Li2/Na2 number
is worth reading: same ramp, same weights, different assembly. l -> 0 must also return the sharp 2split energy.

usage: python3 x2_mix.py gate <h>              reproduce h2_phasefield on H2 (l = 0, 0.582, 4.0)
       python3 x2_mix.py run  <h> <l>          D_e for H2, Li2, Na2 at ONE width, nothing refitted
"""
import sys, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, '/Users/cgjoh/Development/H2O/tools')
from axisym_linear import Linear, preset, H_atom

MODE = sys.argv[1]; h = float(sys.argv[2]); L = 12.0
# exact D_e (Ha): H2 Kolos-Wolniewicz (a CALCULATION); Li2/Na2 experimental, FROM THE PRESET NOTES WHICH SAY VERIFY
SYS = [('h2', None, 0.17447, 1.401), ('li2_split', ('Li', -0.19814, (1.0, 3.0)), 0.0381, 5.051),
       ('na2_split', ('Na', -0.18886, (1.0, 3.5)), 0.0276, 5.818)]


def point(name, pse, R, l):
    """E(molecule) - E(fragments) at one R and one mixing width."""
    p = preset(name, {'R': str(R)})
    m = Linear(p['nuclei'], p['domains'], p['planes'], h=h, L=L, hfix=p['hfix'], name=name,
               hface=p.get('hface', False), iface='weak' if l is not None else 'hard', wmix=l)
    r = m.scf()
    Es = 0.0
    for f in p['frags']:
        lab, cnt, nuc, dom, pl = f
        a = Linear(nuc, dom, pl, h=m.h, L=m.L, hfix=0.0, name=lab); a.h = m.h; Es += cnt * a.scf()['E']
    for n in [n for n in m.nuclei if n['Z'] == 1 and n['rc'] == 0]:
        Es += H_atom(m.h, m.L, 0.0, z0=round((n['z'] - m.g.zmin) % m.h, 9)).scf()['E']
    return r['E'], Es - r['E'], m.h


if MODE == 'gate':
    print('GATE: Linear(weak, wmix=l) against runs_cc/h2_phasefield.py, H2 at R = 1.4, h = %.3f' % h)
    print('  h2_phasefield reference (its own header/log): l=0 -> -1.27426 (2split), l=30 -> -1.13417 (RHF)')
    for l in (0.0, 0.5820, 4.0, 30.0):
        E, D, hh = point('h2', None, 1.4, l)
        print('  l = %-7.4f  E(H2) = %-12.6f  D_e = %-10.6f  (h realised %.4f)' % (l, E, D, hh), flush=True)
    E, D, hh = point('h2', None, 1.4, None)
    print('  iface=hard (sharp 2split control)  E = %.6f  D_e = %.6f' % (E, D), flush=True)
    sys.exit()

l = float(sys.argv[3])
print('ONE mixing width l = %.4f bohr, fitted on H2 ALONE, applied unchanged. h = %.3f' % (l, h))
print('%-11s %-9s %-11s %-11s %-9s' % ('system', 'R', 'D_e', 'exact', 'err'))
for name, pse, Dex, Re in SYS:
    for R in (Re - 0.4, Re, Re + 0.4):
        Rc = round(R, 3)
        try:
            E, D, hh = point(name, pse, Rc, l)
            print('%-11s %-9.3f %-11.6f %-11.6f %+7.1f%%' % (name, Rc, D, Dex, 100*(D/Dex - 1)), flush=True)
        except Exception as e:
            print('%-11s %-9.3f FAILED: %s' % (name, Rc, e), flush=True)
