"""Phosphate effect on the SH2 encounter rate, RealQM charges against HF (2026-12-27): reads queue165.out (hf, none) and
queue167.out (rq) and prints the ratio phospho/plain with its counting error, per charge set, salt and contact distance.
usage: python3 runs_cc/sh2_ratio.py [n] [d ...]"""
import sys, re, math
R = {}
for f in ('queue165.out', 'queue167.out'):
    cur = None
    for l in open('/Users/cgjoh/Development/H2O/runs_cc/' + f):
        m = re.match(r'bd/sh2_(\w+?)_(\w+)\.txt I ([\d.]+)', l)
        if m: cur = (m[1], m[2], float(m[3])); continue
        m = re.match(r'n(\d) (.*)', l)
        if m and cur:
            for d, k, h in re.findall(r'([\d.]+):([\d.e+]+)\((\d+)\)', m[2]): R[cur + (int(m[1]), float(d))] = (float(k), int(h))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2; ds = [float(x) for x in sys.argv[2:]] or [5.0, 6.5, 8.0, 10.0]
print(f'phospho/plain, {n} contacts within d, 20000 trajectories per set; rate in 1e8 M-1 s-1')
for I in (0.15, 0.05):
    print(f'  salt {I} M' + ''.join(f'{"d %.1f A" % d:>26s}' for d in ds))
    for s in ('hf', 'rq', 'none'):
        row = ''
        for d in ds:
            try: (a, ha), (b, hb) = R[('ptr', s, I, n, d)], R[('tyr', s, I, n, d)]
            except KeyError: row += f'{"-":>26s}'; continue
            r = a / b; e = r * math.hypot(ha**-.5, hb**-.5); row += f'{"%6.2f/%-6.2f %.2f+-%.2f" % (a/1e8, b/1e8, r, e):>26s}'
        print(f'    {s:5s}' + row)
