// pairrule_gen.js (2026-11-30): PAIR-RULE DOMAIN GENERATOR. From a molecule given as atoms (element, position in bohr)
// and bonds (with bond orders), build the molecule.js entries of the house construction, by rules fixed in advance and
// the same for every molecule. Pure JS: runs in the browser (window.PairRuleGen) and in node (module.exports).
//
// RULES
//  kernels     heavy atom = pseudo-kernel with the 1s^2 core inside r_c: C +4, N +5, O +6 (r_c 1.0, 0.82, 0.71, the
//              observed-IE radii used so far); H = bare proton (no electron of its own, Z_nuc 1).
//  pairs       every bond is one electron pair per bond order (a double bond = two bent pairs); every lone pair one
//              pair. Lone pairs per atom L = (valence - sum of bond orders - formal charge) / 2.
//  ownership   a pair is an entry (domain) of ONE atom: X-H pairs belong to X; a heavy-heavy pair to the LESS
//              electronegative end (Pauling: C 2.55 < N 3.04 < O 3.44), ties to the lower atom index. The other end
//              keeps a sector facing the bond with no electrons and its kernel share (the pair's domain is confined
//              to its owner's sector near the owner and free toward the partner).
//  frames      each heavy atom's four sectors are a molecule.js splitType-13 frame (nearest of four directions:
//              idx 0,1 = cos(hb) a +- sin(hb) U1, idx 2,3 = -cos(hl) a +- sin(hl) U2), set from the geometry:
//               - an atom in one double bond: a = the double-bond axis, idx 0,1 = the two bent pairs (hb = 54.7356,
//                 tetrahedral), U1 = the plane normal; idx 2,3 in the plane, hl = mean angle of the two in-plane
//                 directions from -a (lone pairs with no neighbour to fix them: hl = 54.7356);
//               - an sp3 atom: the four directions are its bonds plus lone pairs completing the tetrahedron, fitted
//                 by the pairing (idx 0,1) with the smallest worst-case angular residual;
//               - RESONANCE RULE (opts.conj = 'planar', default): an N with one lone pair and single bonds only, bonded
//                 to an sp2 carbon (a carbon in a double bond: amide N, ring N of Trp/His, aniline-type N), is PLANAR:
//                 a = N -> that carbon (a carbonyl carbon first, then the lowest index), idx 0,1 = the lone pair split
//                 above and below the plane, one electron each, partners (pairId: free wall between them); idx 2,3 =
//                 its other two bonds in the plane. The N-C sigma pair is the carbon's (ownership rule), so N has no
//                 sector facing it. opts.conj = 'none': such an N is treated as sp3.
//               - an O with one single bond and three lone pairs (carboxylate O-, one Lewis form): sp3, the three lone
//                 pairs completing the tetrahedron about the bond, oriented by the plane of the bonded atom.
//  shares      kernel share per sector: owned or facing bond sector 1, lone pair 2 (1 per half); any remainder of the
//              kernel charge is spread equally over the atom's four sectors.
//
// OUTPUT  { entries: [...heavy-atom sectors..., ...bare protons...], pairIds, eTot, kTot, residual, log }
//   entry: { el, atom, p:[x,y,z] bohr, Z: electrons, Znuc: kernel share, rc, spt: 13|0, idx, ax, hb, hl, tw, pairId, kind }
//          opts.amideN = 'tbp' (2026-12-03): a planar N gives five entries with spt: 14, dir (its cell direction),
//          first (entry index of the group's first sibling), m: 5 -- see the resonance-rule branch.
(function (root) {
  'use strict';
  const HTF = Math.acos(1 / Math.sqrt(3));                 // 54.7356 deg: half the tetrahedral angle
  // S (2026-12-05): +6 kernel over the 1s2 2s2 2p6 core, r_c 0.888 = core|valence wall of the 1D atom 2+8+6 (base walls,
  // NG 8000; 0.900/0.894 at NG 2000/4000), the rule that gives C 0.684, N 0.549, O 0.453; Pauling EN 2.58
  // P (2026-12-16, nucleic acids): +5 kernel over the 1s2 2s2 2p6 core, r_c 1.002 = core|valence wall of the 1D atom
  // 2+8+5 by the same rule as S (runs_cc/p_rc_1d.py: 1.020/1.008/1.002/1.001 at NG 2000/4000/8000/16000); Pauling EN 2.19.
  // A phosphate enters in its octet form (P+ with four single bonds, non-bridging O-), so P has no lone pair.
  // Mg (2026-12-17, kinases): Mg2+ is a BARE ION -- +2 kernel over the 1s2 2s2 2p6 core, no valence electrons, no bonds
  // (its contacts to O are ionic: the O lone pairs stay the oxygens'). r_c 1.65 = core|valence wall of the 1D atom 2+8+2
  // by the S/P rule (runs_cc/mg_rc_1d.py: 1.668/1.671/1.658/1.655 at NG 2000/4000/8000/16000). Pauling EN 1.31.
  // Any atom with no bonds and no electrons left (VAL = formal charge) becomes such an entry: Z 0, Znuc VAL, rc > 0,
  // which molecule.js already treats as a bare nucleus whose r_c excludes EVERY domain (isInsideRc bare-nuclei loop).
  // B added 2026-12-29: valence 3 (kernel B+3, 1s^2 frozen), EN 2.04 (Pauling), rc 1.08 -- the value that put the
  // plane-split B atom on its target -(IE1+IE2+IE3) = -2.6233 (project_bh_cone_beh2). The 3-cell partition differs,
  // so rc must be REFITTED against that same target before any B number is quoted.
  const VAL = { B: 3, C: 4, N: 5, O: 6, S: 6, P: 5, Mg: 2 }, EN = { H: 2.20, B: 2.04, C: 2.55, N: 3.04, O: 3.44, S: 2.58, P: 2.19, Mg: 1.31 }, RC = { B: 1.08, C: 1.0, N: 0.82, O: 0.71, S: 0.888, P: 1.002, Mg: 1.65 };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const scl = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const crs = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const nrm = v => { const L = Math.hypot(v[0], v[1], v[2]); if (L < 1e-12) throw new Error('zero vector'); return scl(v, 1 / L); };
  const ang = (u, v) => Math.acos(Math.max(-1, Math.min(1, dot(nrm(u), nrm(v)))));
  // molecule.js splitType-13 frame vectors (g1, g2 exactly as the shader builds them from the axis)
  function g12(a) { let g1 = Math.abs(a[2]) < 0.9 ? [a[1], -a[0], 0] : [0, a[2], -a[1]]; g1 = nrm(g1); return [g1, crs(a, g1)]; }
  // the four sector directions molecule.js uses for a type-13 entry
  function dirs13(a, hb, hl, tw) {
    const [g1, g2] = g12(a), c = Math.cos(tw), s = Math.sin(tw);
    const U1 = add(scl(g1, c), scl(g2, s)), U2 = add(scl(g1, -s), scl(g2, c));
    return [add(scl(a, Math.cos(hb)), scl(U1, Math.sin(hb))), add(scl(a, Math.cos(hb)), scl(U1, -Math.sin(hb))),
            add(scl(a, -Math.cos(hl)), scl(U2, Math.sin(hl))), add(scl(a, -Math.cos(hl)), scl(U2, -Math.sin(hl)))];
  }
  // frame from a chosen pair (D0,D1 -> idx 0,1) and the other two (D2,D3 -> idx 2,3, order decided here)
  function fitPair(D0, D1, D2, D3, hbFix, hlFix) {
    const a = nrm(add(D0, D1)), hb = hbFix !== undefined ? hbFix : ang(D0, D1) / 2;
    const U1 = nrm(sub(D0, D1)), [g1, g2] = g12(a), tw = Math.atan2(dot(U1, g2), dot(U1, g1)), U2 = crs(a, U1);
    const ma = scl(a, -1), hl = hlFix !== undefined ? hlFix : (ang(D2, ma) + ang(D3, ma)) / 2;
    const swap = dot(D2, U2) < dot(D3, U2);
    const ideal = dirs13(a, hb, hl, tw), got = swap ? [D0, D1, D3, D2] : [D0, D1, D2, D3];
    const res = Math.max.apply(null, got.map((d, k) => ang(d, ideal[k])));
    return { ax: a, hb, hl, tw, order: swap ? [0, 1, 3, 2] : [0, 1, 2, 3], res };
  }
  function build(mol, opts) {
    opts = opts || {}; const conj = opts.conj || 'planar', rcT = Object.assign({}, RC, opts.rc || {});
    const A = mol.atoms, n = A.length, nb = A.map(() => []), log = [];
    (mol.bonds || []).forEach(([i, j, o]) => { nb[i].push({ j, o: o || 1 }); nb[j].push({ j: i, o: o || 1 }); });
    const chg = mol.charges || A.map(() => 0);
    const owns = (i, j) => A[j].el === 'H' ? true : A[i].el === 'H' ? false
      : (EN[A[i].el] < EN[A[j].el]) || (EN[A[i].el] === EN[A[j].el] && i < j);
    const dbl = i => nb[i].filter(b => b.o === 2);
    const sp2C = j => A[j].el === 'C' && nb[j].some(c => c.o === 2);
    const carbonylC = j => A[j].el === 'C' && nb[j].some(c => c.o === 2 && A[c.j].el === 'O');
    const isAmideN = i => A[i].el === 'N' && conj === 'planar' && nb[i].every(b => b.o === 1) &&
      (VAL.N - nb[i].length - chg[i]) === 2 && nb[i].some(b => sp2C(b.j));
    const entries = [], pairIds = []; let nextPair = 1, eTot = 0, kTot = 0, resMax = 0;
    for (let i = 0; i < n; i++) {
      const el = A[i].el; if (el === 'H') continue;
      if (!(el in VAL)) throw new Error('element ' + el + ' not in the rule table (atom ' + i + ')');
      if (nb[i].length === 0 && VAL[el] === chg[i]) {             // bare ion (Mg2+): kernel only, excludes every domain
        entries.push({ el, atom: i, p: A[i].p, Z: 0, Znuc: VAL[el], rc: rcT[el], spt: 0, idx: 0, pairId: 0, kind: 'bare ion' });
        pairIds.push(0); kTot += VAL[el];
        log.push('atom ' + i + ' ' + el + ': bare ion +' + VAL[el] + ', no electrons, r_c ' + rcT[el]); continue;
      }
      if (nb[i].some(b => b.o > 2)) throw new Error('triple bonds not covered (atom ' + i + ')');
      const so = nb[i].reduce((s, b) => s + b.o, 0), L2 = VAL[el] - so - chg[i];
      if (L2 < 0 || L2 % 2) throw new Error('atom ' + i + ' ' + el + ': valence ' + VAL[el] + ', bond orders ' + so + ', charge ' + chg[i] + ' -> odd or negative lone electrons');
      const L = L2 / 2, P = A[i].p, dir = j => nrm(sub(A[j].p, P));
      // sector payloads: {d: direction, e: electrons, s: base share, kind, pair}
      let S = [], fr;
      const bondSec = (b, d) => ({ d: d || dir(b.j), e: owns(i, b.j) ? 2 : 0, s: 1, kind: (A[b.j].el === 'H' ? 'XH' : (owns(i, b.j) ? 'own ' : 'face ') + el + '-' + A[b.j].el) });
      const D = dbl(i);
      if (D.length > 1) throw new Error('atom ' + i + ': more than one double bond (cumulene/aromatic) not covered');
      if (D.length === 1 && opts.sp2 === 'tbp') {
        // 2026-12-03, opts.sp2 = 'tbp': an atom in one double bond as FIVE cells (molecule.js splitType 14, nearest of
        // five directions): equatorial = sigma to the partner (owner 2e, else 0e facing), its other bonds at their
        // geometric directions, in-plane lone pairs at 120 deg from the double bond (trigonal); axial = +-normal of the
        // plane, the pi CELLS: the owner's pi pair split into two halves, 1e each, partners (free wall between them);
        // the non-owner's pi cells are empty and receive them. Shares: sigma bond 1, lone pair 2, pi half 0.5.
        // Purpose: the pi charge lives in its own one-electron domains above and below the plane, so that in a
        // conjugated group (amide: N lone-pair halves next to the C=O pi halves) the charge shift between them is set
        // by where the Pauli wall between the domains settles, not by the frame. Nothing fitted.
        const p = D[0].j, a = dir(p), others = nb[i].filter(b => b.j !== p);
        const ref = others.length ? others[0].j : nb[p].find(b => b.j !== i).j;
        const nrmv = nrm(crs(a, sub(A[ref].p, P))), w = nrm(crs(nrmv, a)), ow = owns(i, p);
        if (others.length + L !== 2) throw new Error('atom ' + i + ': sp2 atom needs 2 in-plane directions, has ' + (others.length + L));
        const pidPi = ow ? nextPair++ : 0;
        const S5 = [{ d: a, e: ow ? 2 : 0, s: 1, kind: (ow ? 'own ' : 'face ') + el + '=' + A[p].el + ' sigma' }].concat(
          others.map(b => bondSec(b)),
          Array.from({ length: L }, (_, k) => ({ d: add(scl(a, -0.5), scl(w, (k ? -1 : 1) * Math.sqrt(3) / 2)), e: 2, s: 2, kind: 'LP ' + el })),
          [1, -1].map(sg => ({ d: scl(nrmv, sg), e: ow ? 1 : 0, s: 0.5, kind: (ow ? 'pi/2 ' : 'face pi ') + el + '=' + A[p].el, pair: pidPi })));
        const extra5 = (VAL[el] - S5.reduce((s, x) => s + x.s, 0)) / 5, first5 = entries.length;
        S5.forEach((x, k) => {
          const e = { el, atom: i, p: P, Z: x.e, Znuc: x.s + extra5, rc: rcT[el], spt: 14, idx: k, dir: x.d, first: first5, m: 5, pairId: x.pair || 0, kind: x.kind };
          entries.push(e); pairIds.push(e.pairId); eTot += e.Z; kTot += e.Znuc;
        });
        log.push('atom ' + i + ' ' + el + ': sp2, FIVE cells (splitType 14): ' + S5.map(x => x.kind + ' ' + x.e + 'e').join(' | ') + '  kernel ' + VAL[el]);
        continue;
      }
      if (D.length === 1) {                                   // sp2, in one double bond: bent frame along it
        const p = D[0].j, a = dir(p), others = nb[i].filter(b => b.j !== p);
        const ref = others.length ? others[0].j : nb[p].find(b => b.j !== i).j;   // a third atom fixes the plane
        const nrmv = nrm(crs(a, sub(A[ref].p, P)));
        const B0 = add(scl(a, Math.cos(HTF)), scl(nrmv, Math.sin(HTF))), B1 = add(scl(a, Math.cos(HTF)), scl(nrmv, -Math.sin(HTF)));
        const ow = owns(i, p), bk = (ow ? 'own ' : 'face ') + el + '=' + A[p].el;
        if (others.length + L !== 2) throw new Error('atom ' + i + ': sp2 atom needs 2 in-plane directions, has ' + (others.length + L));
        const w = nrm(crs(nrmv, a));                          // in-plane, perpendicular to a
        let inpl = others.map(b => bondSec(b));
        // 2026-12-16 FIX: w points TOWARD the other in-plane bond (ref = others[0]), so with one other bond and one lone
        // pair (imine / pyridine-type N: His, purine N3/N7, cytosine N3) the lone pair must take the -w side; it used to
        // take +w, on top of the bond (fit residual ~120 deg). Two lone pairs (carbonyl O) take +-w as before.
        const lpSide = others.length === 1 ? -1 : 1;
        for (let k = 0; k < L; k++) inpl.push({ d: add(scl(a, -Math.cos(HTF)), scl(w, (k ? -1 : 1) * lpSide * Math.sin(HTF))), e: 2, s: 2, kind: 'LP ' + el });
        fr = fitPair(B0, B1, inpl[0].d, inpl[1].d, HTF, others.length === 2 ? undefined : (others.length === 0 ? HTF : undefined));
        S = [{ d: B0, e: ow ? 2 : 0, s: 1, kind: bk }, { d: B1, e: ow ? 2 : 0, s: 1, kind: bk }, inpl[0], inpl[1]];
      } else if (isAmideN(i)) {                               // resonance rule: planar N, split lone pair
        const cb = nb[i].find(b => carbonylC(b.j)) || nb[i].filter(b => sp2C(b.j)).sort((x, y) => x.j - y.j)[0];
        const a = dir(cb.j), others = nb[i].filter(b => b.j !== cb.j);
        if (owns(i, cb.j)) throw new Error('amide N ' + i + ' would own its C-N pair');
        const nrmv = nrm(crs(dir(others[0].j), dir(others[1].j)));
        const B0 = add(scl(a, Math.cos(HTF)), scl(nrmv, Math.sin(HTF))), B1 = add(scl(a, Math.cos(HTF)), scl(nrmv, -Math.sin(HTF)));
        const pid = nextPair++;
        const inpl = others.map(b => bondSec(b));
        fr = fitPair(B0, B1, inpl[0].d, inpl[1].d, HTF);
        const tag = carbonylC(cb.j) ? 'amide' : 'conjugated';
        if (opts.amideN === 'tbp') {
          // 2026-12-03, opts.amideN = 'tbp': the planar N as the atom's own FIVE valence cells (molecule.js splitType 14,
          // nearest of five directions; the trigonal bipyramid of the cells model's N 2+5), oriented by the bonds:
          // equatorial = the three actual bond directions (N->C facing, empty: the C-N pair is C's and enters it, as a
          // double-bond pair enters O's facing sectors; plus the two other bonds), axial = +-normal of the plane of the
          // three bonds, one electron each, partners. Nothing fitted. Reason: in the four-direction frame N has no sector
          // facing C, so its C side goes to the lone-pair halves and the C-N pair is pushed onto C (formamide 7.88 D).
          const d0 = dir(others[0].j), d1 = dir(others[1].j), nrm5 = nrm(add(add(crs(a, d0), crs(d0, d1)), crs(d1, a)));   // normal of the three bonds
          const S5 = [{ d: a, e: 0, s: 1, kind: 'face N-C (' + tag + ')' }].concat(others.map(b => bondSec(b)),
            [{ d: nrm5, e: 1, s: 1, kind: 'LP/2 N axial (' + tag + ')', pair: pid }, { d: scl(nrm5, -1), e: 1, s: 1, kind: 'LP/2 N axial (' + tag + ')', pair: pid }]);
          const extra5 = (VAL[el] - S5.reduce((s, x) => s + x.s, 0)) / 5, first5 = entries.length;
          S5.forEach((x, k) => {
            const e = { el, atom: i, p: P, Z: x.e, Znuc: x.s + extra5, rc: rcT[el], spt: 14, idx: k, dir: x.d, first: first5, m: 5, pairId: x.pair || 0, kind: x.kind };
            entries.push(e); pairIds.push(e.pairId); eTot += e.Z; kTot += e.Znuc;
          });
          log.push('atom ' + i + ' N: ' + tag + ', planar, FIVE cells (splitType 14): ' + S5.map(x => x.kind + ' ' + x.e + 'e').join(' | ') + '; C-N pair owned by C' + cb.j);
          continue;
        }
        S = [{ d: B0, e: 1, s: 1, kind: 'LP/2 N (' + tag + ')', pair: pid }, { d: B1, e: 1, s: 1, kind: 'LP/2 N (' + tag + ')', pair: pid }, inpl[0], inpl[1]];
        log.push('atom ' + i + ' N: ' + tag + ', planar, lone pair split (pair ' + pid + '); C-N pair owned by C' + cb.j);
      } else {                                                // sp3: bonds + lone pairs completing the tetrahedron
        let secs = nb[i].map(b => bondSec(b));
        const ds = secs.map(x => x.d);
        if (L === 1) {
          // 2026-12-13: with three COPLANAR bonds (planar NH3, the inversion transition state) the bond sum vanishes and the lone
          // pair has no defined side: take the normal of the bond plane (either side; both are equivalent there).
          const sm = ds.reduce(add, [0, 0, 0]);
          secs.push({ d: Math.hypot(sm[0], sm[1], sm[2]) > 1e-6 ? nrm(scl(sm, -1)) : nrm(crs(ds[0], ds[1])), e: 2, s: 2, kind: 'LP ' + el });
        }
        else if (L === 2) {
          if (ds.length !== 2) throw new Error('atom ' + i + ': two lone pairs need two bonds');
          const bis = nrm(add(ds[0], ds[1])), nv = nrm(crs(ds[0], ds[1]));
          [1, -1].forEach(sg => secs.push({ d: add(scl(bis, -Math.cos(HTF)), scl(nv, sg * Math.sin(HTF))), e: 2, s: 2, kind: 'LP ' + el }));
        } else if (L === 3) {
          if (ds.length !== 1) throw new Error('atom ' + i + ': three lone pairs need one bond');
          const d = ds[0], j0 = nb[i][0].j, refN = nb[j0].find(b => b.j !== i);
          let e1 = refN ? sub(A[refN.j].p, A[j0].p) : (Math.abs(d[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]);
          e1 = nrm(sub(e1, scl(d, dot(e1, d)))); const e2 = crs(d, e1);
          [0, 1, 2].forEach(k => { const ph = 2 * Math.PI * k / 3;
            secs.push({ d: add(scl(d, -1 / 3), scl(add(scl(e1, Math.cos(ph)), scl(e2, Math.sin(ph))), Math.sqrt(8) / 3)), e: 2, s: 2, kind: 'LP ' + el }); });
        } else if (L > 3) throw new Error('atom ' + i + ': more than three lone pairs not covered');
        // 2026-12-29: the type-13 frame fit below needs exactly four directions (an sp3 centre). frame14 does not
        // use that frame -- each type-14 cell carries its own direction -- so for a centre with a different number
        // of sectors (B: one bond + one lone pair = 2) skip the fit and keep the sectors in the order built.
        // Every four-sector centre still goes through the fit exactly as before.
        if (secs.length !== 4) {
          if (!opts.frame14) throw new Error('atom ' + i + ': sp3 atom has ' + secs.length + ' directions, needs 4');
          fr = { order: secs.map((_, k) => k), res: 0 }; S = secs.slice();
        } else {
        let best = null;
        for (const [p0, p1] of [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]) {
          const rest = [0, 1, 2, 3].filter(k => k !== p0 && k !== p1);
          const f = fitPair(secs[p0].d, secs[p1].d, secs[rest[0]].d, secs[rest[1]].d);
          if (!best || f.res < best.f.res - 1e-9) best = { f, ord: [p0, p1, rest[0], rest[1]] };
        }
        fr = best.f; S = best.ord.map(k => secs[k]);
        }
      }
      S = fr.order.map(k => S[k]);                            // idx 2,3 in the order the frame assigns them
      resMax = Math.max(resMax, fr.res);
      // opts.frame14 / opts.lpsplit (2026-12-11): the atom's sectors as cells of molecule.js splitType 14 (nearest of n
      // directions, each cell at its sector's direction) instead of the type-13 frame. frame14 alone keeps the payloads
      // (the control); lpsplit also replaces every lone pair (2e) by two one-electron halves, partners (free wall
      // between them), at d cos(ld) +- x sin(ld) (opts.ld degrees, default 10, as mode=cells ?ld=): x is the normal of
      // the plane of this lone pair and another of the atom's lone pairs (water: in the molecular plane, as lay=tet), or
      // for a single lone pair the normal of the plane of the lone pair and the atom's first sector that is not one.
      // Shares: a half carries 1 (lone pair 2 -> 1 per half). Nothing fitted; the energy decides 2hom vs split.
      if (opts.frame14 || opts.lpsplit || opts.lpaxial) {
        const LPs = S.filter(x => x.e === 2 && x.kind.startsWith('LP'));
        const tl = (opts.ld !== undefined ? opts.ld : 10) * Math.PI / 180;
        let C = [];
        S.forEach(x => {
          if (opts.lpaxial && LPs.includes(x)) {
            // opts.lpaxial (2026-12-13): the lone pair as two one-electron partner halves on OPPOSITE sides, +d and -d (planar NH3:
            // one above, one below the plane, the p-like pair). Same construction along an inversion path so errors can cancel.
            const pid = nextPair++, dd = nrm(x.d);
            C.push({ d: dd, e: 1, s: 1, kind: 'LP/2ax ' + el, pair: pid }); C.push({ d: scl(dd, -1), e: 1, s: 1, kind: 'LP/2ax ' + el, pair: pid });
          } else if (opts.lpsplit && LPs.includes(x)) {
            const other = LPs.find(y => y !== x) || S.find(y => !LPs.includes(y));
            // opts.lprot (deg, 2026-12-12): turn the cut about the lone-pair axis (x -> x cos + (d x x) sin). Water: 0 =
            // halves on either side of the plane of the two lone pairs (each leaning toward one H's side); 90 = halves
            // within that plane, one leaning outward (away from the H-O-H plane), one inward (toward the other lone
            // pair). Default 0 = the rule above.
            const dd = nrm(x.d), pid = nextPair++, rot = (opts.lprot || 0) * Math.PI / 180;
            // 2026-12-29: a LINEAR centre (BH: the lone-pair sector is antiparallel to the only bond) makes
            // crs(d, other.d) vanish and the split axis undefined. Fall back to any unit vector perpendicular to d,
            // by the same guard the shader uses for type-4 frames: cross with whichever axis d is least aligned to.
            let x0 = crs(x.d, other.d);
            if (Math.hypot(x0[0], x0[1], x0[2]) < 1e-8) x0 = crs(dd, Math.abs(dd[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]);
            x0 = nrm(x0);
            const xv = nrm(add(scl(x0, Math.cos(rot)), scl(crs(dd, x0), Math.sin(rot))));
            [1, -1].forEach(sg => C.push({ d: nrm(add(scl(dd, Math.cos(tl)), scl(xv, sg * Math.sin(tl)))), e: 1, s: 1, kind: 'LP/2 ' + el, pair: pid }));
          } else C.push(x);
        });
        const m = C.length, extraM = (VAL[el] - C.reduce((s, x) => s + x.s, 0)) / m, firstM = entries.length;
        C.forEach((x, k) => {
          const e = { el, atom: i, p: P, Z: x.e, Znuc: x.s + extraM, rc: rcT[el], spt: 14, idx: k, dir: nrm(x.d), first: firstM, m, pairId: x.pair || 0, kind: x.kind };
          entries.push(e); pairIds.push(e.pairId); eTot += e.Z; kTot += e.Znuc;
        });
        log.push('atom ' + i + ' ' + el + ': ' + m + ' cells (splitType 14' + (opts.lpsplit ? ', lone pairs split' : '') + '): ' + C.map(x => x.kind + ' ' + x.e + 'e').join(' | ') + '  kernel ' + VAL[el]);
        continue;
      }
      const base = S.reduce((s, x) => s + x.s, 0), extra = (VAL[el] - base) / 4;
      S.forEach((x, k) => {
        const e = { el, atom: i, p: P, Z: x.e, Znuc: x.s + extra, rc: rcT[el], spt: 13, idx: k, ax: fr.ax, hb: fr.hb, hl: fr.hl, tw: fr.tw, pairId: x.pair || 0, kind: x.kind };
        entries.push(e); pairIds.push(e.pairId); eTot += e.Z; kTot += e.Znuc;
      });
      log.push('atom ' + i + ' ' + el + ': ' + S.map(x => x.kind + ' ' + x.e + 'e').join(' | ') + '  kernel ' + VAL[el] + (extra ? ' (spread ' + extra.toFixed(3) + ')' : '') + '  fit residual ' + (fr.res * 180 / Math.PI).toFixed(2) + ' deg');
    }
    for (let i = 0; i < n; i++) if (A[i].el === 'H') {
      if (nb[i].length !== 1 || A[nb[i][0].j].el === 'H') throw new Error('H ' + i + ' must have exactly one heavy neighbour');
      entries.push({ el: 'H+', atom: i, p: A[i].p, Z: 0, Znuc: 1, rc: 0, spt: 0, idx: 0, pairId: 0, kind: 'bare proton' });
      pairIds.push(0); kTot += 1;
    }
    return { entries, pairIds, eTot, kTot, net: kTot - eTot, residual: resMax, log };
  }
  const api = { build, dirs13, HTF };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PairRuleGen = api;
})(typeof window !== 'undefined' ? window : this);
