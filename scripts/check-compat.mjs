// Automated SemVer & Public API / Binary ABI Backwards-Compatibility Guard.
// Locks every public package.json subpath, runtime JS export (+ typeof), TypeScript public symbol,
// interface/class member contract, and binary format / WASM ABI version against scripts/api-surface.json.
//
// Usage:
//   node scripts/check-compat.mjs                # verify 100% backwards compatibility against baseline
//   node scripts/check-compat.mjs --update       # record additive-only changes on the SAME major (refuses breaks!)
//   node scripts/check-compat.mjs --update-major # reset baseline ONLY after bumping package.json major + CHANGELOG.md

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DEFAULT_BASELINE = path.join(ROOT, 'scripts', 'api-surface.json');
const INPUT_TYPE_RE = /(?:Options|Input|Desc|Pose|Config|Settings|Edit|Patch)$/;
const IGNORED_MEMBERS = new Set(['constructor', 'private', 'protected', 'public', 'return', 'if', 'else', 'for', 'while', 'switch', 'case', 'typeof', 'extends', 'implements']);

/** Parse `major.minor.patch` (with optional prerelease/build suffix) into numeric parts. */
export function parseSemver(version) {
  const m = /^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/.exec(String(version ?? '').trim());
  if (!m) return null;
  return { major: Number(m[1]), minor: Number(m[2]), patch: Number(m[3]), raw: m[0] };
}

function stripTsComments(src) {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, ' '))
    .replace(/\/\/[^\n]*/g, '');
}

/**
 * Extract exported declaration names and top-level member maps (`{ name: { optional: boolean } }`)
 * from a `.d.ts` file without external AST dependencies.
 */
export function extractDtsSurface(source) {
  const clean = stripTsComments(source);
  const symbols = new Set();
  const types = {};

  // 1. Named declaration exports
  for (const m of clean.matchAll(/^\s*export\s+(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?(?:function|class|interface|type|const|let|var|enum)\s+([A-Za-z_$][\w$]*)/gm)) {
    symbols.add(m[1]);
  }
  // 2. Named re-export lists: `export { a, b as c } ...` or `export type { ... }`
  for (const m of clean.matchAll(/^\s*export\s+(?:type\s+)?\{([^}]+)\}/gm)) {
    for (const part of m[1].split(',')) {
      const trimmed = part.trim().replace(/^type\s+/, '');
      if (!trimmed) continue;
      const alias = /\bas\s+([A-Za-z_$][\w$]*)$/.exec(trimmed);
      const name = alias ? alias[1] : /^([A-Za-z_$][\w$]*)/.exec(trimmed)?.[1];
      if (name) symbols.add(name);
    }
  }

  // 3. Brace-balanced member extraction for `export (declare) (interface|class) Name ... { ... }`
  const declRe = /^\s*export\s+(?:declare\s+)?(?:abstract\s+)?(interface|class)\s+([A-Za-z_$][\w$]*)[^{;\n]*\{/gm;
  let match;
  while ((match = declRe.exec(clean)) !== null) {
    const name = match[2];
    const openIdx = match.index + match[0].length - 1;
    let depth = 1;
    let i = openIdx + 1;
    let inStr = null;
    while (i < clean.length && depth > 0) {
      const ch = clean[i];
      if (inStr) {
        if (ch === '\\') { i += 2; continue; }
        if (ch === inStr) inStr = null;
      } else if (ch === '\'' || ch === '"' || ch === '`') {
        inStr = ch;
      } else if (ch === '{') {
        depth++;
      } else if (ch === '}') {
        depth--;
      }
      i++;
    }
    const body = clean.slice(openIdx + 1, Math.max(openIdx + 1, i - 1));
    const members = (types[name] ??= {});
    // Scan only depth-0 lines inside the interface/class body so nested object literal fields aren't misread
    let nested = 0;
    let paren = 0;
    for (const rawLine of body.split('\n')) {
      const line = rawLine.trim();
      if (nested === 0 && paren === 0 && line) {
        const mem = /^(?:public\s+|protected\s+)?(?:static\s+)?(?:readonly\s+)?(?:get\s+|set\s+)?([A-Za-z_$][\w$]*)(\?)?\s*(?:<[^>]*>)?\s*[:(]/.exec(line);
        if (mem) {
          const memberName = mem[1];
          const optional = Boolean(mem[2]);
          if (!IGNORED_MEMBERS.has(memberName) && !memberName.startsWith('_')) {
            if (!(memberName in members)) members[memberName] = { optional };
            else if (optional) members[memberName].optional = true;
          }
        }
      }
      for (const ch of line) {
        if (ch === '{') nested++;
        else if (ch === '}') nested = Math.max(0, nested - 1);
        else if (ch === '(') paren++;
        else if (ch === ')') paren = Math.max(0, paren - 1);
      }
    }
  }

  // Sort deterministically as compact `"name"` / `"name?"` arrays for clean git diffs.
  const sortedTypes = {};
  for (const typeName of Object.keys(types).sort()) {
    sortedTypes[typeName] = Object.keys(types[typeName])
      .sort()
      .map((mName) => (types[typeName][mName].optional ? `${mName}?` : mName));
  }

  return {
    symbols: [...symbols].sort(),
    types: sortedTypes,
  };
}

function memberMap(listOrObj) {
  const out = {};
  if (Array.isArray(listOrObj)) {
    for (const raw of listOrObj) {
      const optional = raw.endsWith('?');
      const name = optional ? raw.slice(0, -1) : raw;
      out[name] = { optional };
    }
    return out;
  }
  return listOrObj ?? {};
}

/** Collect the live public API & binary ABI surface of `@gelatin/engine` at `rootDir`. */
export async function collectApiSurface(rootDir = ROOT) {
  const pkgPath = path.join(rootDir, 'package.json');
  const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
  const semver = parseSemver(pkg.version);
  if (!semver) throw new Error(`Invalid package.json version "${pkg.version}" (expected SemVer X.Y.Z).`);

  const subpaths = Object.keys(pkg.exports ?? {}).sort();
  const runtimeExports = {};
  const dtsFiles = new Set();

  for (const key of subpaths) {
    const entry = pkg.exports[key];
    const importRel = typeof entry === 'string' ? entry : entry?.import ?? entry?.default;
    const typesRel = typeof entry === 'object' ? entry?.types : null;
    if (typesRel && typesRel.endsWith('.d.ts')) dtsFiles.add(typesRel.replace(/^\.\//, ''));
    if (importRel && importRel.endsWith('.mjs')) {
      const mod = await import(pathToFileURL(path.join(rootDir, importRel)).href);
      const map = {};
      for (const expName of Object.keys(mod).sort()) {
        map[expName] = typeof mod[expName];
      }
      runtimeExports[key] = map;
    }
  }

  const dts = {};
  for (const rel of [...dtsFiles].sort()) {
    const full = path.join(rootDir, rel);
    if (!fs.existsSync(full)) {
      dts[rel] = { missing: true, symbols: [], types: {} };
    } else {
      dts[rel] = extractDtsSurface(fs.readFileSync(full, 'utf8'));
    }
  }

  // Binary format & WASM ABI constants
  const wasmMod = await import(pathToFileURL(path.join(rootDir, 'src/wasm/index.mjs')).href);
  const bakeMod = await import(pathToFileURL(path.join(rootDir, 'src/bake/index.mjs')).href);
  const abi = {
    WASM_ABI_VERSION: wasmMod.WASM_ABI_VERSION,
    G4PACK_MAGIC: bakeMod.G4PACK_MAGIC,
    G4PACK_VERSION: bakeMod.G4PACK_VERSION,
    IMPOSTOR_MAGIC: bakeMod.IMPOSTOR_MAGIC,
  };

  // Changelog presence for current version
  const changelogPath = path.join(rootDir, 'CHANGELOG.md');
  const changelogText = fs.existsSync(changelogPath) ? fs.readFileSync(changelogPath, 'utf8') : '';
  const hasChangelogForVersion = new RegExp(`^##\\s+v?${semver.raw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'm').test(changelogText);

  return {
    schemaVersion: 1,
    major: semver.major,
    version: semver.raw,
    subpaths,
    runtimeExports,
    dts,
    abi,
    hasChangelogForVersion,
  };
}

/**
 * Compare `current` public surface against locked `baseline` under SemVer rules.
 * Returns `{ ok, breaking, additions, warnings }`.
 */
export function compareApiSurfaces(baseline, current) {
  const breaking = [];
  const additions = [];
  const warnings = [];

  const curSemver = parseSemver(current.version);
  if (!curSemver) breaking.push(`Invalid package.json SemVer version: "${current.version}".`);
  if (!current.hasChangelogForVersion) {
    breaking.push(`CHANGELOG.md is missing a "## v${current.version}" heading for the current package.json version.`);
  }

  if (curSemver && curSemver.major < baseline.major) {
    breaking.push(`package.json major version regressed (${curSemver.major} < locked major ${baseline.major}).`);
  }

  // When on a NEW major (> baseline.major), breaking changes are intentional — only remind to refresh lockfile.
  const sameMajor = !curSemver || curSemver.major === baseline.major;

  // 1. Subpath exports
  const curSubpaths = new Set(current.subpaths);
  const baseSubpaths = new Set(baseline.subpaths);
  for (const sp of baseline.subpaths) {
    if (!curSubpaths.has(sp)) breaking.push(`Removed package.json subpath export "${sp}".`);
  }
  for (const sp of current.subpaths) {
    if (!baseSubpaths.has(sp)) additions.push(`Added package.json subpath export "${sp}".`);
  }

  // 2. Runtime JS exports + typeof contract
  for (const [subpath, baseMap] of Object.entries(baseline.runtimeExports ?? {})) {
    const curMap = current.runtimeExports?.[subpath];
    if (!curMap) {
      if (curSubpaths.has(subpath)) breaking.push(`Subpath "${subpath}" no longer resolves to an ESM module.`);
      continue;
    }
    for (const [name, baseType] of Object.entries(baseMap)) {
      if (!(name in curMap)) {
        breaking.push(`Removed runtime export "${name}" from "${subpath}".`);
      } else if (curMap[name] !== baseType) {
        breaking.push(`Changed runtime export "${name}" in "${subpath}" typeof from "${baseType}" to "${curMap[name]}".`);
      }
    }
    for (const name of Object.keys(curMap)) {
      if (!(name in baseMap)) additions.push(`Added runtime export "${name}" to "${subpath}".`);
    }
  }
  for (const subpath of Object.keys(current.runtimeExports ?? {})) {
    if (!(subpath in (baseline.runtimeExports ?? {}))) {
      additions.push(`Added runtime exports for new subpath "${subpath}".`);
    }
  }

  // 3. TypeScript declaration files, exported symbols, and interface/class member contracts
  for (const [file, baseDts] of Object.entries(baseline.dts ?? {})) {
    const curDts = current.dts?.[file];
    if (!curDts || curDts.missing) {
      breaking.push(`Removed or missing TypeScript declaration file "${file}".`);
      continue;
    }
    const curSyms = new Set(curDts.symbols);
    const baseSyms = new Set(baseDts.symbols);
    for (const sym of baseDts.symbols) {
      if (!curSyms.has(sym)) breaking.push(`Removed exported TypeScript symbol "${sym}" from "${file}".`);
    }
    for (const sym of curDts.symbols) {
      if (!baseSyms.has(sym)) additions.push(`Added exported TypeScript symbol "${sym}" to "${file}".`);
    }

    for (const [typeName, baseRaw] of Object.entries(baseDts.types ?? {})) {
      const curRaw = curDts.types?.[typeName];
      if (!curRaw) {
        breaking.push(`Removed exported TypeScript interface/class "${typeName}" from "${file}".`);
        continue;
      }
      const baseMembers = memberMap(baseRaw);
      const curMembers = memberMap(curRaw);
      const isInputType = INPUT_TYPE_RE.test(typeName);
      for (const [mName, baseMeta] of Object.entries(baseMembers)) {
        if (!(mName in curMembers)) {
          breaking.push(`Removed member "${typeName}.${mName}" in "${file}".`);
        } else if (baseMeta.optional && !curMembers[mName].optional) {
          breaking.push(`Made optional member "${typeName}.${mName}" required in "${file}".`);
        }
      }
      for (const [mName, curMeta] of Object.entries(curMembers)) {
        if (!(mName in baseMembers)) {
          if (isInputType && !curMeta.optional) {
            breaking.push(`Added new REQUIRED input property "${typeName}.${mName}" in "${file}" (must be optional "${mName}?" on major v${baseline.major}).`);
          } else {
            additions.push(`Added member "${typeName}.${mName}${curMeta.optional ? '?' : ''}" in "${file}".`);
          }
        }
      }
    }
  }

  // 4. Binary format & WASM ABI constants
  for (const [k, baseVal] of Object.entries(baseline.abi ?? {})) {
    const curVal = current.abi?.[k];
    if (curVal !== baseVal) {
      breaking.push(`Changed ABI constant "${k}" from ${JSON.stringify(baseVal)} to ${JSON.stringify(curVal)}.`);
    }
  }

  if (!sameMajor) {
    warnings.push(`package.json bumped to major v${curSemver.major} (baseline locked at v${baseline.major}). Run "node scripts/check-compat.mjs --update-major" to lock the v${curSemver.major} API baseline.`);
  }

  const effectiveBreaking = sameMajor ? breaking : (current.hasChangelogForVersion ? [] : breaking.filter((b) => b.includes('CHANGELOG.md')));
  return {
    ok: effectiveBreaking.length === 0,
    sameMajor,
    breaking: effectiveBreaking,
    allBreakingIfSameMajor: breaking,
    additions,
    warnings,
  };
}

function serializeBaseline(surface, prevBaseline = null) {
  return {
    schemaVersion: surface.schemaVersion,
    major: surface.major,
    sinceVersion: prevBaseline && prevBaseline.major === surface.major ? prevBaseline.sinceVersion : surface.version,
    lockedAtVersion: surface.version,
    abi: surface.abi,
    subpaths: surface.subpaths,
    runtimeExports: surface.runtimeExports,
    dts: surface.dts,
  };
}

export async function runCompatCli(argv = process.argv.slice(2), { rootDir = ROOT, baselinePath = DEFAULT_BASELINE } = {}) {
  const updateAdditive = argv.includes('--update');
  const updateMajor = argv.includes('--update-major');
  const current = await collectApiSurface(rootDir);

  if (!fs.existsSync(baselinePath)) {
    if (updateAdditive || updateMajor) {
      fs.writeFileSync(baselinePath, `${JSON.stringify(serializeBaseline(current), null, 2)}\n`, 'utf8');
      console.log(`Compat baseline initialized at v${current.version} (${path.relative(rootDir, baselinePath)}).`);
      return { exitCode: 0 };
    }
    console.error(`COMPAT ERROR: Missing baseline file ${path.relative(rootDir, baselinePath)}. Run "node scripts/check-compat.mjs --update" to initialize.`);
    return { exitCode: 1 };
  }

  const baseline = JSON.parse(fs.readFileSync(baselinePath, 'utf8'));
  const report = compareApiSurfaces(baseline, current);

  if (updateAdditive) {
    if (!report.ok) {
      console.error(`REFUSED --update: ${report.breaking.length} breaking change(s) detected on major v${baseline.major}!`);
      console.error('--update only accepts backwards-compatible additive changes on the same major.');
      for (const b of report.breaking) console.error(`  BREAK  ${b}`);
      console.error(`Either restore backwards compatibility (with a warnOnce deprecation shim) OR bump package.json to v${baseline.major + 1}.0.0, add a CHANGELOG.md section, and run --update-major.`);
      return { exitCode: 1, report };
    }
    if (!report.sameMajor) {
      console.error(`REFUSED --update: package.json major (${current.major}) != baseline major (${baseline.major}). Use --update-major for major releases.`);
      return { exitCode: 1, report };
    }
    fs.writeFileSync(baselinePath, `${JSON.stringify(serializeBaseline(current, baseline), null, 2)}\n`, 'utf8');
    console.log(`Compat baseline updated additively for v${current.version} (+${report.additions.length} additive change(s), 0 breaks).`);
    return { exitCode: 0, report };
  }

  if (updateMajor) {
    if (current.major <= baseline.major) {
      console.error(`REFUSED --update-major: package.json major (${current.major}) must be greater than locked major (${baseline.major}).`);
      return { exitCode: 1, report };
    }
    if (!current.hasChangelogForVersion) {
      console.error(`REFUSED --update-major: CHANGELOG.md must contain a "## v${current.version}" migration section before locking a new major baseline.`);
      return { exitCode: 1, report };
    }
    fs.writeFileSync(baselinePath, `${JSON.stringify(serializeBaseline(current), null, 2)}\n`, 'utf8');
    console.log(`Compat baseline reset for new major v${current.version} (previous major v${baseline.major}).`);
    return { exitCode: 0, report };
  }

  if (!report.ok) {
    console.error(`\nCOMPAT FAIL — ${report.breaking.length} breaking SemVer violation(s) on major v${baseline.major} (locked since v${baseline.sinceVersion}):`);
    for (const b of report.breaking) console.error(`  BREAK  ${b}`);
    console.error(`\nFix: restore backwards compatibility (keep the old API with a warnOnce deprecation shim), OR intentionally bump package.json to v${baseline.major + 1}.0.0, document the migration in CHANGELOG.md, and run "node scripts/check-compat.mjs --update-major".`);
    return { exitCode: 1, report };
  }

  for (const w of report.warnings) console.warn(`COMPAT NOTE: ${w}`);
  const addNote = report.additions.length
    ? ` (+${report.additions.length} backwards-compatible addition(s); run "npm run check:compat -- --update" before tagging next minor)`
    : '';
  console.log(`Compat holds for v${current.version} (major v${baseline.major} baseline since v${baseline.sinceVersion}: ${current.subpaths.length} subpaths, ${Object.keys(current.dts).length} .d.ts files, 0 breaks)${addNote}.`);
  return { exitCode: 0, report };
}

const invoked = process.argv[1] ? pathToFileURL(path.resolve(process.argv[1])).href : '';
if (import.meta.url === invoked) {
  const { exitCode } = await runCompatCli();
  process.exitCode = exitCode;
}
