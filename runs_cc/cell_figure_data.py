"""EXACT spherical Voronoi geometry of a shell of n one-electron cells, n = 1..8, as figure data.

cell_wall_classes.py measured the wall lengths by a Monte-Carlo band count; this computes them exactly
as great-circle arcs, which both checks that result and gives the arcs themselves for drawing.

  vertices   a Voronoi vertex is a unit p equidistant from three or more generators and nearer to them
             than to any other: p ∝ ±cross(g_j - g_i, g_k - g_i), kept when its own nearest set is that
             triple (or a larger tie, where four cells meet as on the octahedron).
  walls      the wall between adjacent cells i, j lies on the great circle with normal g_i - g_j.  Its
             endpoints are the vertices incident to both.  WHICH of the two arcs between them is the
             wall is decided by testing the midpoint's nearest generators -- for n = 3 the endpoints are
             antipodal and "the shorter arc" is meaningless.
  length     the arc's angular extent, which on the unit sphere IS its length.

Writes cell_figure_data.json: generators, arcs (3D polylines), exact lengths, length classes, the
perfect matchings of the adjacency graph and whether the partner choice can move beta_eff.

usage: python3 cell_figure_data.py [out=cell_figure_data.json]
"""
import sys, json, itertools
import numpy as np

o = dict(a.split('=') for a in sys.argv[1:])
OUT = o.get('out', 'cell_figure_data.json')
TOL = 1e-7
NSEG = 48


def ring(k, z=0.0):
    a = 2 * np.pi * np.arange(k) / k
    return np.stack([np.cos(a), np.sin(a), np.full(k, z)], 1)


POLES = np.array([[0, 0, 1.0], [0, 0, -1.0]])
GEN = {1: np.array([[0, 0, 1.0]]), 2: POLES, 3: ring(3),
       4: np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / 3 ** 0.5,
       5: np.vstack([POLES, ring(3)]), 6: np.vstack([POLES, ring(4)]),
       7: np.vstack([POLES, ring(5)]),
       8: np.array([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)], float) / 3 ** 0.5}
NAME = {1: 'whole sphere', 2: 'two hemispheres', 3: 'three lunes', 4: 'tetrahedron',
        5: 'trigonal bipyramid', 6: 'octahedron', 7: 'pentagonal bipyramid', 8: 'cube'}
ELEM = {1: 'H', 2: 'He / Be-like pair', 3: 'B', 4: 'C', 5: 'N', 6: 'O', 7: 'F', 8: 'Ne (the octet)'}


def nearest(gen, p):
    d = gen @ p
    m = d.max()
    return frozenset(np.where(d > m - TOL)[0].tolist())


def vertices(gen):
    n = len(gen)
    out = []
    for i, j, k in itertools.combinations(range(n), 3):
        v = np.cross(gen[j] - gen[i], gen[k] - gen[i])
        nv = np.linalg.norm(v)
        if nv < 1e-9:
            continue
        v = v / nv
        for p in (v, -v):
            s = nearest(gen, p)
            if {i, j, k} <= s:
                if not any(np.allclose(p, q, atol=1e-7) for q, _ in out):
                    out.append((p, s))
    return out


def arc_points(a, b, nrm, gen, i, j):
    """Points along the arc from a to b on the great circle with normal nrm, choosing the half that
    actually separates cells i and j (tested at the midpoint)."""
    e1 = a / np.linalg.norm(a)
    e2 = np.cross(nrm, e1)
    e2 = e2 / np.linalg.norm(e2)
    th = np.arctan2(float(b @ e2), float(b @ e1)) % (2 * np.pi)
    for lo, hi in ((0.0, th), (th, 2 * np.pi)):
        mid = 0.5 * (lo + hi)
        pm = np.cos(mid) * e1 + np.sin(mid) * e2
        if {i, j} <= nearest(gen, pm):
            ts = np.linspace(lo, hi, NSEG)
            pts = np.cos(ts)[:, None] * e1 + np.sin(ts)[:, None] * e2
            return pts, abs(hi - lo)
    return None, 0.0


def build(n):
    gen = GEN[n]
    verts = vertices(gen)
    walls = []
    for i, j in itertools.combinations(range(n), 2):
        nrm = gen[i] - gen[j]
        nn = np.linalg.norm(nrm)
        if nn < 1e-9:
            continue
        nrm = nrm / nn
        inc = [p for p, s in verts if {i, j} <= s]
        if n == 2 or (n > 1 and not inc):
            # no vertices: the wall is a whole great circle (two antipodal cells)
            e1 = np.cross(nrm, [0, 0, 1.0])
            if np.linalg.norm(e1) < 1e-9:
                e1 = np.cross(nrm, [0, 1.0, 0])
            e1 = e1 / np.linalg.norm(e1)
            e2 = np.cross(nrm, e1)
            mid = e1
            if not {i, j} <= nearest(gen, mid):
                continue
            ts = np.linspace(0, 2 * np.pi, 4 * NSEG)
            pts = np.cos(ts)[:, None] * e1 + np.sin(ts)[:, None] * e2
            walls.append(dict(cells=[i, j], pts=pts.tolist(), length=2 * np.pi))
            continue
        if len(inc) < 2:
            continue
        # the wall's endpoints are the two incident vertices farthest apart on that circle
        best = None
        for a, b in itertools.combinations(inc, 2):
            pts, ln = arc_points(a, b, nrm, gen, i, j)
            if pts is None:
                continue
            if best is None or ln > best[1]:
                best = (pts, ln)
        if best is not None and best[1] > 1e-6:
            walls.append(dict(cells=[i, j], pts=best[0].tolist(), length=float(best[1])))
    return gen, walls


def classes(lengths):
    cl, reps = [], []
    for L in lengths:
        for t, r in enumerate(reps):
            if abs(L - r) < 1e-6:
                cl.append(t)
                break
        else:
            reps.append(L)
            cl.append(len(reps) - 1)
    return cl, reps


data = []
for n in range(1, 9):
    gen, walls = build(n)
    lens = [w['length'] for w in walls]
    cl, reps = classes(lens)
    for w, c in zip(walls, cl):
        w['cls'] = c
    edges = [tuple(w['cells']) for w in walls]
    wl = {tuple(w['cells']): w['length'] for w in walls}
    npair = n // 2
    ms = [c for c in itertools.combinations(edges, npair)
          if len({x for e in c for x in e}) == 2 * npair] if npair else []
    tot = [sum(wl[e] for e in c) for c in ms]
    real = bool(tot) and bool((max(tot) - min(tot)) / np.mean(tot) > 1e-6)
    data.append(dict(n=n, name=NAME[n], elem=ELEM[n], gen=gen.tolist(), walls=walls,
                     L=float(sum(lens)), reps=[float(r) for r in sorted(reps, reverse=True)],
                     nclass=len(reps), partners=npair, nmatch=len(ms),
                     tmin=float(min(tot)) if tot else 0.0, tmax=float(max(tot)) if tot else 0.0,
                     real=real))
    print(f'n={n} {NAME[n]:20s} walls {len(walls):2d}  L {sum(lens):7.4f}  classes {len(reps)} '
          f'{[round(float(r),4) for r in sorted(reps, reverse=True)]}  partners {npair}  '
          f'matchings {len(ms)}  partner length {min(tot) if tot else 0:.4f}..{max(tot) if tot else 0:.4f}'
          f'  -> {"REAL" if real else "vacuous"}', flush=True)

json.dump(data, open(OUT, 'w'))
print(f'\nwrote {OUT}', flush=True)
