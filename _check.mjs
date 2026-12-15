import { readFileSync } from 'fs';

const html = readFileSync('index.html', 'utf8');
const main = readFileSync('js/main.js', 'utf8');

const htmlIds = new Set([...html.matchAll(/id="([^"]+)"/g)].map(m => m[1]));
const used = new Set();
for (const m of main.matchAll(/getElementById\(['"]([^'"]+)['"]\)/g)) used.add(m[1]);
for (const m of main.matchAll(/querySelector\(['"]#([A-Za-z0-9_-]+)['"]\)/g)) used.add(m[1]);

console.log('html ids  :', [...htmlIds].join(' '));
console.log('main uses :', [...used].join(' '));
const missing = [...used].filter(id => !htmlIds.has(id));
console.log('MISSING in html:', missing.length ? missing.join(' ') : 'none');
const unused = [...htmlIds].filter(id => !used.has(id));
console.log('html ids not referenced by main.js:', unused.length ? unused.join(' ') : 'none');

// registry / kit API sanity: check every module imports only real exports
const mods = ['js/core/math.js', 'js/core/canvas.js', 'js/core/viz3d.js', 'js/core/ui.js', 'js/core/scaffold.js'];
const exportsOf = {};
for (const p of mods) {
  const s = readFileSync(p, 'utf8');
  const names = new Set();
  for (const m of s.matchAll(/export\s+(?:async\s+)?(?:function|class|const|let|var)\s+([A-Za-z0-9_$]+)/g)) names.add(m[1]);
  for (const m of s.matchAll(/export\s*\{([^}]*)\}/g)) m[1].split(',').forEach(x => names.add(x.trim().split(/\s+as\s+/).pop()));
  exportsOf[p] = names;
}
const fileOf = { math: 'js/core/math.js', canvas: 'js/core/canvas.js', viz3d: 'js/core/viz3d.js', ui: 'js/core/ui.js', scaffold: 'js/core/scaffold.js' };
let badImport = 0;
import { readdirSync } from 'fs';
for (const f of readdirSync('js/modules')) {
  const s = readFileSync('js/modules/' + f, 'utf8');
  for (const m of s.matchAll(/import\s*\{([^}]+)\}\s*from\s*'\.\.\/core\/([a-z0-9]+)\.js'/g)) {
    const names = m[1].split(',').map(x => x.trim().split(/\s+as\s+/)[0]).filter(Boolean);
    const target = fileOf[m[2]];
    if (!target) { console.log(`${f}: unknown core file ${m[2]}`); badImport++; continue; }
    for (const n of names) {
      if (!exportsOf[target].has(n)) { console.log(`${f}: '${n}' not exported by ${target}`); badImport++; }
    }
  }
}
console.log('bad imports:', badImport);
