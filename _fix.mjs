import { readdirSync, readFileSync, writeFileSync } from 'fs';

const BS = String.fromCharCode(92);
const bad = BS + BS + "'";
const good = BS + "'";

const dirs = ['js', 'js/core', 'js/modules'];
let total = 0;
for (const d of dirs) {
  for (const f of readdirSync(d)) {
    if (!f.endsWith('.js')) continue;
    const p = d + '/' + f;
    const s = readFileSync(p, 'utf8');
    if (!s.includes(bad)) continue;
    const n = s.split(bad).length - 1;
    writeFileSync(p, s.split(bad).join(good), 'utf8');
    console.log(`${p}: fixed ${n}`);
    total += n;
  }
}
console.log('total fixed', total);
