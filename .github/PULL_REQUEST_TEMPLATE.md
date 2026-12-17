## Summary

- What changed and why:

## SemVer & Backwards Compatibility

- [ ] **Patch / Minor (non-breaking):** Existing `1.x` code continues to work without edits (`npm run check:compat` passes).
- [ ] **New public APIs (if any):** Documented in `types/*.d.ts`, `llms.txt`, and `CHANGELOG.md` (`npm run check:compat -- --update` run before release).
- [ ] **Breaking change (Major only):** `package.json` major version bumped, migration notes added to `CHANGELOG.md`, and `node scripts/check-compat.mjs --update-major` run.
- [ ] **Companion repos:** Checked whether `gelatin-native` (WGSL / `WASM_ABI_VERSION`) or `gelatin-three-bridge` needs a synced update.

## Verification

- [ ] `npm run check:rules`
- [ ] `npm run check:compat`
- [ ] `npm run check:types`
- [ ] `npm test`
- [ ] `npm run build`
