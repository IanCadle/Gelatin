// Type checks every JavaScript block in the docs as strict TypeScript against types/, the way an editor would show it to a reader.
// TypeScript is not a dependency of this package, so it comes from npx, as in the check of the declarations themselves.
// Version 6 is the first whose DOM types have WebGPU, which a recipe uses; the declarations are also checked with 5, where they are `any`.
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { blocks, PACKAGE, ROOT } from '../test/helpers/doc-blocks.mjs';

const dir = fs.mkdtempSync(fileURLToPath(new URL('.doc-types-', ROOT)));
try {
  const recipes = blocks.filter((b) => b.language === 'js');
  recipes.forEach(({ code }, i) => fs.writeFileSync(`${dir}/recipe-${i}.ts`, `${code}\nexport {};\n`));
  // What a recipe may use without making it, as test/docs.test.mjs gives it when it runs the recipe.
  // TypeScript 7.1+ includes WebGPU GPUBufferUsage/GPUShaderStage in lib.dom.d.ts (as `declare const`); only shim on older 7.0 caches.
  const baseGiven = `declare const viewer: import('@gelatin/engine').ViewerHandle;
declare const scene: import('@gelatin/engine').GelatinScene;
declare module 'node:fs/promises' { export const readFile: any, writeFile: any; }
`;
  const webgpuShim = `declare const GPUBufferUsage: Record<string, number>, GPUShaderStage: Record<string, number>;\n`;
  fs.writeFileSync(`${dir}/given.d.ts`, baseGiven);
  const paths = Object.fromEntries(Object.entries(PACKAGE.exports).filter(([, e]) => e.types).map(([name, e]) => [`@gelatin/engine${name.slice(1)}`, [`../${e.types}`]]));
  const { compilerOptions } = JSON.parse(fs.readFileSync(new URL('tsconfig.json', ROOT), 'utf8'));
  // Rapier's own declarations use Symbol.dispose.
  const lib = [...compilerOptions.lib, 'ESNext.Disposable'];
  fs.writeFileSync(`${dir}/tsconfig.json`, JSON.stringify({ compilerOptions: { ...compilerOptions, lib, types: [], paths }, include: ['*.ts'] }));
  const runTsc = () => execSync('npx --yes --package=typescript@7 tsc --project tsconfig.json --pretty false', { cwd: dir, encoding: 'utf8' });
  try {
    try {
      runTsc();
    } catch (firstErr) {
      if (!/Cannot find name '(?:GPUBufferUsage|GPUShaderStage)'/.test(String(firstErr.stdout || ''))) throw firstErr;
      fs.writeFileSync(`${dir}/given.d.ts`, baseGiven + webgpuShim);
      runTsc();
    }
    console.log(`${recipes.length} recipes type check.`);
  } catch (error) {
    console.error((error.stdout || String(error)).replace(/^recipe-(\d+)\.ts\((\d+),\d+\)/gm, (_, i, line) => `${recipes[i].where} (line ${line} of the block)`));
    process.exitCode = 1;
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}
