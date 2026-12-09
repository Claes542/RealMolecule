"""H-C-H angles of the CH4 release relaxation (?rx=1, queue79). Only the protons move (bare, r_c = 0); C is fixed. The start
(molecules/chiral/ch4_rel) is D2d, so the centroid of the four H in the FIRST 'RX n=' line is the carbon; it is held for
the LAST line. x= is in bohr (nucPos * hGrid). Prints angles, spread about 109.47 (0 = regular tetrahedron), max deviation.
usage: python3 rx_angles.py LOG"""
import sys, re, itertools, numpy as np
xs = re.findall(r'RX n=\d+[^"]*? x=([-0-9.,;]+)', open(sys.argv[1]).read())
P = [np.array([[float(v) for v in p.split(',')] for p in x.split(';')]) for x in (xs[0], xs[-1])]
C = P[0].mean(0)
for tag, H in zip(('first', 'last'), P):
    v = H - C; L = np.linalg.norm(v, axis=1)
    ang = np.array([np.degrees(np.arccos(v[i] @ v[j] / L[i] / L[j])) for i, j in itertools.combinations(range(len(v)), 2)])
    print(f'{tag:5s} ({len(xs)} RX lines) angles {np.round(np.sort(ang), 2)}  sd about 109.47 {np.sqrt(np.mean((ang - 109.4712) ** 2)):.2f}'
          f'  max dev {np.abs(ang - 109.4712).max():.2f}  C-H bohr {np.round(L, 4)}  H-centroid shift {np.linalg.norm(H.mean(0) - C):.4f}')
