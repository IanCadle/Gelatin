// Rules that no type checker or test holds up:
//   private   a field whose name starts with _ is used only by the module (folder of src) that owns it
//   exports   a public name is used by something other than a test, or described in a document
//   catch     an empty catch says why nothing has to be done
//   imports   a module does nothing when it is imported, because package.json says "sideEffects": false
// Breaks that were there before the rule are in check-rules.json. That list only gets shorter: a new break fails,
// and so does an entry that is no longer needed. --shrink takes those out.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), LIST = path.join(ROOT, 'scripts/check-rules.json');
const files = execFileSync('git', ['ls-files', '--cached', '--others', '--exclude-standard'], { cwd: ROOT, encoding: 'utf8' }).trim().split('\n').filter((f) => /\.(mjs|html|txt|md|ts)$/.test(f) && fs.existsSync(path.join(ROOT, f)));
const text = Object.fromEntries(files.map((f) => [f, fs.readFileSync(path.join(ROOT, f), 'utf8')]));
const isCode = (f) => /^(src|examples|scripts|bench)\/.*\.(mjs|html)$/.test(f) || f === 'gelatin.mjs';
/** `kernels/*.wasm` in a text does not start a comment. */
const withoutComments = (s) => s.replace(/(?<!\w)\/\*[\s\S]*?\*\/|(?<=^|\s)\/\/.*$/gm, '');
const found = []; // [rule, what]

// --- private ---
const moduleOf = (f) => (f.startsWith('src/') ? f.split('/').slice(0, 2).join('/') : f), owners = new Map(), uses = [];
for (const f of files.filter(isCode)) {
  const s = withoutComments(text[f]), own = (name) => owners.set(name, (owners.get(name) ?? new Set()).add(moduleOf(f)));
  for (const [, name] of s.matchAll(/this\.(_\w+)/g)) own(name);
  for (const [, name] of s.matchAll(/(?:[{,]\s*|^\s+(?:async |get |set |static )*)(_\w+)(?=\s*[:(]|\s*[,}])/gm)) own(name);
  for (const [, who, name] of s.matchAll(/([\w$)\]]+)\??\.(_\w+)/g)) if (who !== 'this' && !s.includes(`function ${who}(`)) uses.push([f, name]);
}
for (const [f, name] of uses) if (owners.has(name) && !owners.get(name).has(moduleOf(f))) found.push(['private', `${f}: ${name}`]);

// --- exports ---
const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8')), names = new Set();
for (const e of Object.values(pkg.exports)) if (e.import) for (const k of Object.keys(await import(pathToFileURL(path.join(ROOT, e.import))))) names.add(k);
const bodies = files.filter((f) => isCode(f) || /\.(md|txt)$/.test(f)).map((f) => (f.startsWith('src/') ? withoutComments(text[f]).replace(/^(import|export) \{[\s\S]*?\}.*$/gm, '').replace(/^export \* .*$/gm, '') : text[f]));
const count = new Map();
for (const s of bodies) for (const [w] of s.matchAll(/[\w$]+/g)) if (names.has(w)) count.set(w, (count.get(w) ?? 0) + 1);
for (const k of names) if ((count.get(k) ?? 0) <= 1) found.push(['exports', k]); // once is where it is made

// --- catch ---
for (const f of files.filter(isCode)) for (const _ of text[f].matchAll(/catch\s*(\(\w+\)\s*)?\{\s*\}|\.catch\(\(\w*\) => \{\s*\}\)/g)) found.push(['catch', f]);

// --- imports ---
for (const f of files.filter((n) => n.startsWith('src/'))) for (const [line] of withoutComments(text[f]).matchAll(/^(import\s*['"].*|(?!export|import|async|function|const|let|class|if|for|return)[\w$.]+\(.*)$/gm)) if (!insideText(f, line)) found.push(['imports', `${f}: ${line.slice(0, 60)}`]);
/** Shader code is kept in text that also starts at the beginning of a line. */
function insideText(f, line) { const before = text[f].slice(0, text[f].indexOf(line)); return (before.match(/(?<!\\)`/g)?.length ?? 0) % 2 === 1; }

// --- worker-safe ---
// Pure worker-compatible modules must never import renderer/DOM modules (`src/gpu`, `src/viewer`).
const WORKER_SAFE_DIRS = new Set(['core', 'geom', 'constraints', 'ir', 'sim', 'wasm', 'anim', 'gltf', 'bake']);
for (const f of files.filter((n) => /^src\/[^/]+\/.*\.mjs$/.test(n))) {
  const dir = f.split('/')[1];
  if (!WORKER_SAFE_DIRS.has(dir)) continue;
  const s = withoutComments(text[f]);
  for (const [, spec] of s.matchAll(/\b(?:import|export)\b[^'"]*from\s*['"]([^'"]+)['"]/g)) {
    if (/(?:^|\/)(?:gpu|viewer)(?:\/|$)/.test(spec)) found.push(['workerSafe', `${f} -> ${spec}`]);
  }
}

// --- doc-paths ---
// Every repo-relative source/script/type/crate path cited in root docs must exist on disk.
for (const f of ['README.md', 'AGENTS.md', 'NOTICE', 'llms.txt', 'llms-cookbook.txt', '.agents/skills/gelatin/SKILL.md']) {
  if (!text[f]) continue;
  for (const [, rel] of text[f].matchAll(/`((?:src|crates|scripts|types|bench|examples)\/[A-Za-z0-9_./-]+)`/g)) {
    if (/[*{}]|\.\.\./.test(rel)) continue;
    if (!fs.existsSync(path.join(ROOT, rel))) found.push(['docPaths', `${f}: ${rel}`]);
  }
}

const tally = {};
for (const [rule, what] of found) (tally[rule] ??= {})[what] = (tally[rule]?.[what] ?? 0) + 1;
const allowed = JSON.parse(fs.readFileSync(LIST, 'utf8')), wrong = [], stale = [], WHY = {
  private: 'uses a field that belongs to another module', exports: 'is public, but nothing uses it and no document names it',
  catch: 'has an empty catch; say in it why nothing has to be done', imports: 'does something when it is imported',
  workerSafe: 'imports a GPU/DOM module from a worker-safe package', docPaths: 'names a file path that does not exist',
};
for (const rule of Object.keys(WHY)) for (const what of new Set([...Object.keys(tally[rule] ?? {}), ...Object.keys(allowed[rule] ?? {})])) {
  const is = tally[rule]?.[what] ?? 0, may = allowed[rule]?.[what] ?? 0;
  if (is > may) wrong.push(`${what} ${WHY[rule]}${may ? ` (${is} times, ${may} allowed)` : ''}`);
  else if (is < may) { stale.push(`${rule}: ${what}${is ? ` (now ${is})` : ''}`); if (is) allowed[rule][what] = is; else delete allowed[rule][what]; }
}
if (process.argv.includes('--shrink') && stale.length) { fs.writeFileSync(LIST, `${JSON.stringify(allowed, null, 1)}\n`); console.log(`Took out of ${path.basename(LIST)}:\n  ${stale.join('\n  ')}`); stale.length = 0; }
for (const w of wrong) console.error(`RULE  ${w}`);
for (const s of stale) console.error(`FIXED ${s}. Take it off the list: node scripts/check-rules.mjs --shrink`);
const left = Object.values(allowed).flatMap(Object.values).reduce((a, b) => a + b, 0);
if (wrong.length || stale.length) process.exitCode = 1; else console.log(`Rules hold. ${left} old breaks left on the list.`);
