import { readFileSync } from 'fs';
const L = readFileSync('js/modules/parallelism.js', 'utf8').split('\n');
const from = Math.max(0, 200);
console.log(L.slice(from, 250).map((l, i) => (from + 1 + i) + ': ' + l).join('\n'));
