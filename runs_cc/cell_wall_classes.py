"""WHICH walls of a shell are the partner walls -- and when the answer matters.  (2027-01-01)

THE OPEN ITEM.  The octet model charges every wall of a shell of n one-electron cells a Pauli cost
sqrt(-2 eps_shell) EXCEPT floor(n/2) PARTNER walls, which are free (Neumann).  CELLDATA in
atom_simulator.html stores only the two counts -- "walls": E, "partners": floor(n/2) -- and never says
WHICH walls are the partners.  Only the length-weighted beta_eff enters the radial term, so the
question has always been whether the choice can change an answer.

WHAT THIS SCRIPT MEASURES.  The individual Voronoi wall lengths of each shell, by the same band-count
as cell_multipoles8.py, and then whether the walls fall into one symmetry class or several.  The
partner set must pair up all n cells, i.e. be a PERFECT MATCHING of the adjacency graph, so it also
counts the matchings and the spread of their total length.

THE RESULT (2 x 10^6 samples, delta = 0.004):
  n = 8, the OCTET, is the CUBE: 12 walls = the 12 cube edges, ALL ONE CLASS at pi/2 = 1.5708 (measured
  1.5606..1.5787, the spread being sampling noise).  The cube graph has 9 perfect matchings, 3 along a
  single axis and 6 mixed, and every one of them removes the same total length 4 x pi/2 = 2pi, one
  third of L = 18.84.  THE UNDECIDED CHOICE IS VACUOUS FOR THE OCTET.
  n = 5, the trigonal bipyramid, is the opposite: TWO classes -- six axial-equatorial walls at ~1.77
  and three equatorial-equatorial at ~0.93 -- so two partner walls remove 1.85, 2.70 or 3.55 depending
  on the choice, a factor 1.9.  THERE THE CHOICE IS REAL.

So the open item is narrower than it looked: not a hole in the octet, only in the shells whose walls
are inequivalent.  Among the light atoms those are n = 5 and n = 7.

usage: python3 cell_wall_classes.py [ns=2,3,4,5,6,7,8] [M=2000000]
"""
import sys, itertools
import numpy as np

o = dict(a.split('=') for a in sys.argv[1:])
NS = [int(v) for v in o.get('ns', '2,3,4,5,6,7,8').split(',')]
M = int(float(o.get('M', 2e6)))
DELTA = float(o.get('delta', 0.004))
TOL = float(o.get('tol', 0.02))          # fractional spread below which walls count as one class


def fib(m):
    i = np.arange(m) + 0.5
    z = 1 - 2 * i / m
    phi = np.pi * (1 + 5 ** 0.5) * i
    s = np.sqrt(1 - z * z)
    return np.stack([s * np.cos(phi), s * np.sin(phi), z], 1)


def ring(k, z=0.0):
    a = 2 * np.pi * np.arange(k) / k
    return np.stack([np.cos(a), np.sin(a), np.full(k, z)], 1)


POLES = np.array([[0, 0, 1.0], [0, 0, -1.0]])
GEN = {2: POLES, 3: ring(3),
       4: np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / 3 ** 0.5,
       5: np.vstack([POLES, ring(3)]), 6: np.vstack([POLES, ring(4)]),
       7: np.vstack([POLES, ring(5)]),
       8: np.array([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)], float) / 3 ** 0.5}


def wall_lengths(n):
    """Length of each Voronoi wall, as a band count on the unit sphere (cell_multipoles8.py's rule)."""
    p = fib(M); gen = GEN[n]
    d = p @ gen.T
    order = np.argsort(-d, 1)
    a, b = order[:, 0], order[:, 1]
    ga, gb = gen[a], gen[b]
    dist = np.abs(np.einsum('ij,ij->i', p, ga - gb)) / np.linalg.norm(ga - gb, axis=1)
    band = dist < np.sin(DELTA)
    key = np.sort(np.stack([a[band], b[band]], 1), 1)
    cnt = {}
    for t in map(tuple, key):
        cnt[t] = cnt.get(t, 0) + 1
    tot = sum(cnt.values())
    scale = 4 * np.pi / M / (2 * DELTA)
    # drop the spurious pairs: at a 4-valent vertex a few samples name the diagonal
    return {k: v * scale for k, v in cnt.items() if v > 0.05 * tot / len(cnt)}


def matchings(n, edges):
    return [c for c in itertools.combinations(edges, n // 2)
            if len({x for e in c for x in e}) == 2 * (n // 2)]


print(f'Voronoi wall lengths per shell.  M={M} delta={DELTA}\n', flush=True)
for n in NS:
    w = wall_lengths(n)
    edges = sorted(w)
    lens = np.array([w[e] for e in edges])
    L = lens.sum()
    spread = (lens.max() - lens.min()) / lens.mean()
    nclass = 1 if spread < TOL else len(set(np.round(lens, 2)))
    print(f'n={n}: {len(edges)} walls, L {L:.4f}, partners {n//2}, '
          f'lengths {lens.min():.4f}..{lens.max():.4f} (spread {100*spread:.1f} %) '
          f'-> {"ONE class" if nclass == 1 else f"{nclass} classes"}', flush=True)
    for e in sorted(edges, key=lambda k: -w[k]):
        print(f'      {e}  {w[e]:.4f}', flush=True)
    ms = matchings(n, edges)
    if ms:
        tl = np.array([sum(w[e] for e in c) for c in ms])
        vac = (tl.max() - tl.min()) / tl.mean() < TOL
        print(f'      {len(ms)} perfect matchings, partner length {tl.min():.4f}..{tl.max():.4f}'
              f'  -> the choice is {"VACUOUS" if vac else "REAL"} for beta_eff', flush=True)
    else:
        print(f'      no perfect matching: {n} is odd, one cell is left without a partner', flush=True)
    print('', flush=True)
