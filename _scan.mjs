import { readFileSync, readdirSync } from 'fs';

const dirs = ['js', 'js/core', 'js/modules', '.'];
const seen = new Set();
let bad = 0, todo = 0, undef = 0;
for (const d of dirs) {
  for (const f of readdirSync(d)) {
    if (!/\.(js|css|html)$/.test(f)) continue;
    const p = d === '.' ? f : d + '/' + f;
    if (seen.has(p) || p.startsWith('_')) continue;
    seen.add(p);
    const s = readFileSync(p, 'utf8');
    const n = (s.match(/\uFFFD/g) || []).length;
    const td = (s.match(/TODO|FIXME|XXX|PLACEHOLDER/g) || []).length;
    const ud = (s.match(/undefined(?!['"`\w])/g) || []).length;
    if (n || td) console.log(`${p}: replacement=${n} todo=${td}`);
    bad += n; todo += td; undef += ud;
  }
}
console.log(`checked ${seen.size} files · replacement chars: ${bad} · TODO markers: ${todo}`);

// exam-critical numbers
const all = readdirSync('js/modules').map(f => readFileSync('js/modules/' + f, 'utf8')).join('\n');
const checks = [
  ['VGG16 total 137,177,896', /137[,\s]?177[,\s]?896|137\.2\s?M|137M|138M/],
  ['fc6 102.8M', /102[,\s]?764[,\s]?544|102\.8\s?M/],
  ['LeNet 61,706', /61[,\s]?706/],
  ['AlexNet 62,378,344', /62[,\s]?378[,\s]?344|62\.4\s?M/],
  ['ResNet50 25,636,712', /25[,\s]?636[,\s]?712|25\.6\s?M/],
  ['EfficientNet-B0 5.3M', /5[,\s]?288[,\s]?548|5\.3\s?M/],
  ['64 filters first VGG conv → 1,792', /1[,\s]?792/],
  ['FP16 min normal 6.1e-5', /6\.1\s?[eE]?[−-]?5|6\.1e-5/],
];
for (const [label, re] of checks) console.log((re.test(all) ? 'ok   ' : 'MISS ') + label);

// suspicious: 5^4 written wrongly
const wrong = all.match(/54\s*=\s*625|5\^?4\s*=\s*625/g) || [];
console.log('5^4 mentions:', wrong.length ? wrong.join(' | ') : 'none');
