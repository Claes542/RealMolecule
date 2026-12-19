"""regress_summary.py LOGDIR BASELINE.json -- reads logs_regress/rg_*.log (+ .chk) from regress_molecule.sh, prints
PASS / FAIL / DIAG per check, and compares every converged energy with the baseline (written if absent)."""
import sys, re, os, json, glob
L, B = sys.argv[1], sys.argv[2]
E, CHK, F = {}, {}, {}
for f in glob.glob(os.path.join(L, 'rg_*.log')):
    n = os.path.basename(f)[3:-4]; t = open(f, errors='ignore').read()
    m = re.findall(r'<E>=([-0-9.]+)', t)
    if m and 'DUMPED' in t: E[n] = float(m[-1])
    fm = re.findall(r'[Ff]orce[^"\n]{0,120}', t)
    if fm: F[n] = fm[-1]
    c = f[:-4] + '.chk'
    if os.path.exists(c):
        mm = re.search(r'diff ([-+0-9.]+)', open(c).read())
        if mm: CHK[n] = float(mm.group(1))
out = []
def res(tag, ok, msg): out.append('%-5s %s' % ('PASS' if ok is True else 'FAIL' if ok is False else 'DIAG', msg))
def g(n): return E.get(n)
# 1 H atom -> -0.5, error shrinking with h
hs = [h for h in ['0.1', '0.07', '0.05'] if g('h_h' + h) is not None]
errs = [abs(g('h_h' + h) + 0.5) for h in hs]
if errs:
    res('', all(errs[i + 1] < errs[i] for i in range(len(errs) - 1)) and errs[-1] < 0.01,
        'H atom -> -0.5: ' + ', '.join('h %s %.5f (err %.5f)' % (h, g('h_h' + h), e) for h, e in zip(hs, errs)))
# 2 He diagnostic against HF
hs2 = [h for h in ['0.1', '0.07', '0.05'] if g('he_h' + h) is not None]
if hs2: res('', None, 'He one pair vs HF -2.8617: ' + ', '.join('h %s %.5f' % (h, g('he_h' + h)) for h in hs2))
# 3 size consistency
for a, b, k in [('he2_R10', 'he_box22', 'He2(R10) - 2 He'), ('h2_R10', 'h_box22', 'H2(R10) - 2 H')]:
    if g(a) is not None and g(b) is not None:
        d = g(a) - 2 * g(b); res('', abs(d) < 3e-3, '%s = %+.5f (|.| < 0.003)' % (k, d))
# 4 formaldehyde reproducibility, invariance, two paths
if g('fa_ref') is not None:
    res('', abs(g('fa_ref') + 22.518502) < 1e-4, 'formaldehyde E %.6f vs bench -22.518502' % g('fa_ref'))
    for n, tol, k in [('fa_shift', 1e-3, 'shift off grid'), ('fa_rot', 2e-3, 'rotation 37 deg'), ('fa_local', 1e-3, 'pot=local vs direct')]:
        if g(n) is not None: d = g(n) - g('fa_ref'); res('', abs(d) < tol, 'formaldehyde %s: dE %+.6f (|.| < %g)' % (k, d, tol))
# 5 independent energy check
for n, d in sorted(CHK.items()):
    res('', abs(d) < (0.015 if n.startswith('fa') else 0.002), 'check_energy %-12s independent - solver %+.5f' % (n, d))
# 6 E(R) slope
if g('h2_R1.35_h0.1') is None and g('h2_R1.35') is not None:
    sl = (g('h2_R1.45') - g('h2_R1.35')) / 0.1
    res('', None, 'H2 2split dE/dR at R 1.4 (h 0.1) %+.5f Ha/bohr; force readout: %s' % (sl, F.get('h2_R1.4_h0.1', 'none printed')))
# 7 baseline
if os.path.exists(B):
    base = json.load(open(B))
    for n in sorted(E):
        if n in base:
            d = E[n] - base[n]; res('', abs(d) < 2e-5, 'baseline %-14s %.6f (was %.6f, %+.1e)' % (n, E[n], base[n], d))
        else: res('', None, 'baseline %-14s %.6f (new)' % (n, E[n]))
else:
    json.dump(E, open(B, 'w'), indent=1, sort_keys=True); out.append('baseline written: %d energies -> %s' % (len(E), B))
missing = [n for n in ['h_h0.1', 'he_h0.1', 'h2_R1.4_h0.1', 'fa_ref'] if n not in E]
if missing: out.append('FAIL  no converged dump for: ' + ', '.join(missing))
print('\n'.join(out))
print('%d PASS, %d FAIL, %d DIAG' % tuple(sum(l.startswith(k) for l in out) for k in ('PASS', 'FAIL', 'DIAG')))
