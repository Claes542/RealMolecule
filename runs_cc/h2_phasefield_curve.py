"""H2 phase-field curve (2026-12-06): per R the RULE energy (l = 1/sqrt(-2 eps)) and the width l* that reproduces the exact
energy (bisection in log l between the 2split and full-overlap ends). If l* is a simple function of R or eps, a stated
rule may exist; if it scatters, the width is not a one-length law.  usage: python3 h2_phasefield_curve.py [h]"""
import sys, numpy as np
h = sys.argv[1] if len(sys.argv) > 1 else '0.1'; sys.argv = ['x', h]
exec(open('/Users/cgjoh/Development/H2O/runs_cc/h2_phasefield.py').read().split("if len(sys.argv) > 2:")[0])
print(f'H2 phase field, h={h}: rule and l* (exact) per R')
print(f'{"R":>4} {"exact":>10} {"2split":>10} {"full":>10} | {"rule E":>10} {"l_rule":>6} | {"l*":>6} {"eps(l*)":>8} {"l*.sqrt(-2eps)":>14}')
for R in [1.0, 1.4, 2.0, 3.0, 4.0, 6.0]:
    s = run(R, l_fixed=0)['E']; f = run(R, l_fixed=30.0)['E']; r = run(R); ex = EXACT[R]
    if not (min(s, f) <= ex <= max(s, f)):
        print(f'{R:4.1f} {ex:10.6f} {s:10.6f} {f:10.6f} | {r["E"]:10.6f} {r["l"]:6.3f} | exact outside [2split, full]', flush=True); continue
    lo, hi = np.log(0.05), np.log(30.0)
    for _ in range(14):
        mid = 0.5 * (lo + hi); e = run(R, l_fixed=float(np.exp(mid)))
        if (e['E'] - ex) * (s - ex) > 0: lo = mid
        else: hi = mid
    ls = float(np.exp(0.5 * (lo + hi))); e = run(R, l_fixed=ls)
    print(f'{R:4.1f} {ex:10.6f} {s:10.6f} {f:10.6f} | {r["E"]:10.6f} {r["l"]:6.3f} | {ls:6.3f} {e["eps"]:8.4f} {ls*np.sqrt(-2*e["eps"]):14.3f}', flush=True)
