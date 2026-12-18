import fs from 'node:fs';

export const ROOT = new URL('../../', import.meta.url);
export const DOCS = ['llms.txt', 'llms-cookbook.txt', 'README.md', 'AGENTS.md', '.agents/skills/gelatin/SKILL.md'];
export const PACKAGE = JSON.parse(fs.readFileSync(new URL('package.json', ROOT), 'utf8'));
export const read = (file) => fs.readFileSync(new URL(file, ROOT), 'utf8').replaceAll('\r\n', '\n');

/** Every fenced block in the docs: { file, language, code, where }, where `where` is the file, line and heading. */
export const blocks = DOCS.flatMap((file) => [...read(file).matchAll(/^ *```(\w+)\n([\s\S]*?)^ *```/gm)].map((m) => {
  const above = m.input.slice(0, m.index), title = above.match(/^#+ .*$/gm)?.at(-1) ?? '';
  return { file, language: m[1], code: m[2], where: `${file}:${above.split('\n').length} ${title}` };
}));
