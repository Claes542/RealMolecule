// molinput.js (2026-12-05): free molecule input for molecule_simulator.html. Turns pasted XYZ or MOL/SDF text (or a
// PubChem 3D SDF) into the molecule JSON of molecules/*.json -- { name, atoms:[{el, xyz:[x,y,z]}] (angstrom),
// bonds:[[i,j,order]], charges:[...], units:'angstrom', center:true } -- which h2_beta.html ?mode=gen&mol=@user reads
// from localStorage 'realqm_user_mol' and hands to the pair-rule generator (pairrule_gen.js).
//
// SDF/MOL (V2000): atoms, bonds with their orders and formal charges as given (M  CHG lines, else the atom-block field).
// XYZ: bonds by distance (covalent radii x 1.25), orders by filling valences (C 4, N 3, O 2, H 1): a bond between two
// atoms that both lack valence is raised to a double bond, the most constrained atom first. Leftover: an N with four
// bonds is N+ ; an O with one bond and one missing valence is O- ; anything else is reported, and an SDF with bond
// orders should be pasted instead. Pure JS: browser (window.MolInput) and jsc/node.
(function (root) {
  'use strict';
  const RCOV = { H: 0.31, C: 0.76, N: 0.71, O: 0.66, S: 1.05 }, VALENCE = { H: 1, C: 4, N: 3, O: 2, S: 2 };
  const cap = s => s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();

  function parseSDF(text) {
    const L = text.replace(/\r/g, '').split('\n');
    const ci = L.findIndex(l => /V2000/.test(l));
    if (ci < 0) throw new Error('MOL/SDF: no V2000 counts line (V3000 is not read; export as V2000)');
    const na = parseInt(L[ci].substr(0, 3)), nb = parseInt(L[ci].substr(3, 3));
    const atoms = [], bonds = [], chgField = [];
    for (let a = 0; a < na; a++) {
      const l = L[ci + 1 + a];
      atoms.push({ el: cap(l.substr(31, 3).trim()), xyz: [parseFloat(l.substr(0, 10)), parseFloat(l.substr(10, 10)), parseFloat(l.substr(20, 10))] });
      const c = parseInt(l.substr(36, 3)) || 0; chgField.push(c ? 4 - c : 0);
    }
    for (let b = 0; b < nb; b++) {
      const l = L[ci + 1 + na + b];
      bonds.push([parseInt(l.substr(0, 3)) - 1, parseInt(l.substr(3, 3)) - 1, parseInt(l.substr(6, 3))]);
    }
    let charges = null;
    for (let k = ci + 1 + na + nb; k < L.length; k++) {
      if (/^M {2}END/.test(L[k])) break;
      if (/^M {2}CHG/.test(L[k])) {
        charges = charges || atoms.map(() => 0);
        const f = L[k].trim().split(/\s+/).slice(3).map(Number);
        for (let q = 0; q + 1 < f.length; q += 2) charges[f[q] - 1] = f[q + 1];
      }
    }
    const name = (L[0] || '').trim();
    return { name: name || 'molecule', atoms, bonds, charges: charges || chgField, warnings: [] };
  }

  function parseXYZ(text) {
    const L = text.replace(/\r/g, '').split('\n').map(l => l.trim()).filter(l => l.length);
    let name = 'molecule', start = 0;
    if (/^\d+$/.test(L[0])) { start = 2; if (L[1] && !/^[A-Za-z]{1,2}\s+[-0-9.]/.test(L[1])) name = L[1]; else start = 1; }
    const atoms = [];
    for (let k = start; k < L.length; k++) {
      const f = L[k].split(/[\s,]+/);
      if (f.length < 4 || !/^[A-Za-z]{1,2}$/.test(f[0])) throw new Error('XYZ line ' + (k + 1) + ' not "El x y z": ' + L[k]);
      atoms.push({ el: cap(f[0]), xyz: [parseFloat(f[1]), parseFloat(f[2]), parseFloat(f[3])] });
    }
    const r = inferBonds(atoms);
    return { name, atoms, bonds: r.bonds, charges: r.charges, warnings: r.warnings };
  }

  function inferBonds(atoms) {
    const n = atoms.length, bonds = [], warnings = [];
    atoms.forEach((a, i) => { if (!(a.el in RCOV)) throw new Error('element ' + a.el + ' (atom ' + (i + 1) + '): only H, C, N, O, S are covered'); });
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const d = Math.hypot(atoms[i].xyz[0] - atoms[j].xyz[0], atoms[i].xyz[1] - atoms[j].xyz[1], atoms[i].xyz[2] - atoms[j].xyz[2]);
      if (d < 1.25 * (RCOV[atoms[i].el] + RCOV[atoms[j].el]) && !(atoms[i].el === 'H' && atoms[j].el === 'H')) bonds.push([i, j, 1]);
    }
    const sum = i => bonds.reduce((s, b) => s + (b[0] === i || b[1] === i ? b[2] : 0), 0);
    const deficit = i => VALENCE[atoms[i].el] - sum(i);
    // raise bonds between two deficient heavy atoms, most constrained atom (fewest deficient partners) first
    for (let guard = 0; guard < 4 * n; guard++) {
      const cand = [];
      for (let i = 0; i < n; i++) if (atoms[i].el !== 'H' && deficit(i) > 0) {
        const opts = bonds.filter(b => (b[0] === i || b[1] === i) && b[2] < 2 && deficit(b[0] === i ? b[1] : b[0]) > 0 && atoms[b[0] === i ? b[1] : b[0]].el !== 'H');
        if (opts.length) cand.push({ i, opts });
      }
      if (!cand.length) break;
      cand.sort((a, b) => a.opts.length - b.opts.length);
      cand[0].opts[0][2] = 2;
    }
    const charges = atoms.map(() => 0);
    for (let i = 0; i < n; i++) {
      const d = deficit(i), el = atoms[i].el;
      if (d === 0) continue;
      if (el === 'N' && d === -1) { charges[i] = 1; warnings.push('N ' + (i + 1) + ' has four bonds: taken as N+'); continue; }
      if ((el === 'O' || el === 'S') && d === 1 && sum(i) === 1) { charges[i] = -1; warnings.push(el + ' ' + (i + 1) + ' has one bond: taken as ' + el + '-'); continue; }
      throw new Error(el + ' ' + (i + 1) + ': bonds by distance leave valence ' + (VALENCE[el] - d) + ' of ' + VALENCE[el] +
                      ' -- check the geometry, or paste an SDF/MOL with bond orders');
    }
    return { bonds, charges, warnings };
  }

  function parse(text) {
    const t = text.trim();
    if (!t) throw new Error('nothing entered');
    return /V2000|V3000|M {2}END/.test(t) ? parseSDF(t) : parseXYZ(t);
  }

  // grid for a browser run: box = extent + 8 bohr margin (min 16), h 0.1 up to 300 cells, coarser above, refused past 0.13
  function grid(mol) {
    const U = 1.8897259886, ext = [0, 1, 2].map(c => {
      const v = mol.atoms.map(a => a.xyz[c] * U); return Math.max.apply(null, v) - Math.min.apply(null, v); });
    const box = Math.max(16, 2 * Math.ceil((Math.max.apply(null, ext) + 8) / 2));
    const h = Math.max(0.1, Math.ceil(box / 300 * 1000) / 1000);
    return { box, h, cells: Math.round(box / h), ok: h <= 0.13 };
  }

  const api = { parse, parseSDF, parseXYZ, inferBonds, grid };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.MolInput = api;
})(typeof window !== 'undefined' ? window : this);
