// @gelatin/engine/viewer/msdf-text — Wave 6 B7 World-Space MSDF + Runtime Unicode EDT Text Renderer
// Supports BOTH pre-baked 3-channel MSDF atlases (`msdf-atlas-gen`/`bmfont`) AND zero-asset runtime Unicode/CJK/emoji SDF
// via 1D-separable Felzenszwalb-Huttenlocher (2012) Euclidean Distance Transform (`0 B` in eager `/viewer` bundle).
import { clamp, mat4, parseColorLinear, warnOnce } from '../core/index.mjs';
import { COMMON_WGSL, G0_F } from '../gpu/shaders-core.mjs';

const INF = 1e20;
const DEFAULT_ATLAS_SIZE = 1024;
const CELL_PAD = 8;
const RASTER_PX = 48;

// ============================================================================
// 1. Exact O(W*H) 1D-Separable Felzenszwalb-Huttenlocher (2012) EDT
// ============================================================================
function edt1d(f, n, d, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]));
    while (s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]));
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    d[q] = dx * dx + f[v[k]];
  }
}

/**
 * Compute exact 2D signed Euclidean distance field (`0..255` Uint8Array, `128 = edge`, `>128 = inside`)
 * from an alpha mask (`0..255` Uint8Array, `w * h`) using Felzenszwalb-Huttenlocher separable EDT.
 */
export function computeEdt2D(alpha, w, h, spread = CELL_PAD) {
  const n = w * h;
  const maxDim = Math.max(w, h);
  const f = new Float64Array(maxDim);
  const d = new Float64Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);
  const gridOut = new Float64Array(n);
  const gridIn = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const a = alpha[i] / 255;
    if (a >= 1) { gridOut[i] = 0; gridIn[i] = INF; }
    else if (a <= 0) { gridOut[i] = INF; gridIn[i] = 0; }
    else {
      // Sub-pixel anti-aliased edge initialization for crisp curved stems
      const df = 0.5 - a;
      gridOut[i] = df > 0 ? df * df : 0;
      gridIn[i] = df < 0 ? df * df : 0;
    }
  }

  const run2D = (grid) => {
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) f[y] = grid[y * w + x];
      edt1d(f, h, d, v, z);
      for (let y = 0; y < h; y++) grid[y * w + x] = d[y];
    }
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) f[x] = grid[row + x];
      edt1d(f, w, d, v, z);
      for (let x = 0; x < w; x++) grid[row + x] = d[x];
    }
  };
  run2D(gridOut);
  run2D(gridIn);

  const out = new Uint8Array(n);
  const invSpread = 1 / Math.max(1e-3, spread);
  for (let i = 0; i < n; i++) {
    const sd = (Math.sqrt(gridIn[i]) - Math.sqrt(gridOut[i])) * invSpread;
    out[i] = Math.round(clamp(0.5 + 0.5 * sd, 0, 1) * 255);
  }
  return out;
}

// ============================================================================
// 2. Pre-Baked MSDF Font Parser (`msdf-atlas-gen` + `bmfont`) & Runtime Unicode Atlas
// ============================================================================
export function parseMsdfFont(metrics) {
  if (!metrics || typeof metrics !== 'object') throw new TypeError('parseMsdfFont: expected JSON font metrics object');
  const glyphs = new Map();
  const kerning = new Map();
  // Format A: msdf-atlas-gen JSON (`{ atlas, metrics, glyphs, kerning? }`)
  if (Array.isArray(metrics.glyphs)) {
    const a = metrics.atlas ?? {};
    const m = metrics.metrics ?? {};
    const atlasW = Math.max(1, Number(a.width) || 512);
    const atlasH = Math.max(1, Number(a.height) || 512);
    const distanceRange = Math.max(1, Number(a.distanceRange) || 4);
    const yBottom = a.yOrigin === 'bottom';
    const lineHeight = Number(m.lineHeight) || 1.2;
    const ascender = Number(m.ascender) || 0.9;
    const descender = Number(m.descender) || -0.25;
    for (const g of metrics.glyphs) {
      const ch = g.char ?? (g.unicode != null ? String.fromCodePoint(g.unicode) : null);
      if (!ch) continue;
      const pb = g.planeBounds;
      const ab = g.atlasBounds;
      let u0 = 0, v0 = 0, u1 = 0, v1 = 0, x0 = 0, y0 = 0, w = 0, h = 0;
      if (pb && ab) {
        x0 = Number(pb.left) || 0;
        y0 = Number(pb.bottom) || 0;
        w = (Number(pb.right) || 0) - x0;
        h = (Number(pb.top) || 0) - y0;
        u0 = (Number(ab.left) || 0) / atlasW;
        u1 = (Number(ab.right) || 0) / atlasW;
        if (yBottom) {
          v0 = 1 - (Number(ab.top) || 0) / atlasH;
          v1 = 1 - (Number(ab.bottom) || 0) / atlasH;
        } else {
          v0 = (Number(ab.top) || 0) / atlasH;
          v1 = (Number(ab.bottom) || 0) / atlasH;
        }
      }
      glyphs.set(ch, { x0, y0, w, h, u0, v0, u1, v1, advance: Number(g.advance) || 0.5 });
    }
    for (const k of metrics.kerning ?? []) {
      const aCh = k.unicode1 != null ? String.fromCodePoint(k.unicode1) : k.first;
      const bCh = k.unicode2 != null ? String.fromCodePoint(k.unicode2) : k.second;
      if (aCh && bCh && Number.isFinite(k.advance)) kerning.set(`${aCh}\0${bCh}`, Number(k.advance));
    }
    return { atlasW, atlasH, distanceRange, lineHeight, ascender, descender, isMsdf: true, glyphs, kerning };
  }
  // Format B: BMFont JSON (`{ common, chars, info, distanceField, kernings? }`)
  const c = metrics.common ?? {};
  const atlasW = Math.max(1, Number(c.scaleW) || 512);
  const atlasH = Math.max(1, Number(c.scaleH) || 512);
  const basePx = Math.max(1, Math.abs(Number(metrics.info?.size) || Number(c.lineHeight) || 48));
  const distanceRange = Math.max(1, Number(metrics.distanceField?.distanceRange) || 4);
  const baseLine = Number(c.base ?? basePx * 0.8);
  const lineHeight = (Number(c.lineHeight) || basePx * 1.2) / basePx;
  const ascender = baseLine / basePx;
  const descender = ascender - lineHeight;
  for (const g of metrics.chars ?? []) {
    const ch = g.char ?? (g.id != null ? String.fromCodePoint(g.id) : null);
    if (!ch) continue;
    const gw = Number(g.width) || 0, gh = Number(g.height) || 0;
    const gx = Number(g.x) || 0, gy = Number(g.y) || 0;
    const x0 = (Number(g.xoffset) || 0) / basePx;
    const topY = (baseLine - (Number(g.yoffset) || 0)) / basePx;
    const h = gh / basePx;
    glyphs.set(ch, {
      x0, y0: topY - h, w: gw / basePx, h,
      u0: gx / atlasW, v0: gy / atlasH, u1: (gx + gw) / atlasW, v1: (gy + gh) / atlasH,
      advance: (Number(g.xadvance) || basePx * 0.5) / basePx,
    });
  }
  for (const k of metrics.kernings ?? []) {
    const aCh = k.first != null ? String.fromCodePoint(k.first) : null;
    const bCh = k.second != null ? String.fromCodePoint(k.second) : null;
    if (aCh && bCh && Number.isFinite(k.amount)) kerning.set(`${aCh}\0${bCh}`, Number(k.amount) / basePx);
  }
  return { atlasW, atlasH, distanceRange, lineHeight, ascender, descender, isMsdf: true, glyphs, kerning };
}

function splitGraphemes(str) {
  if (typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function') {
    const seg = new Intl.Segmenter(undefined, { granularity: 'grapheme' });
    const out = [];
    for (const s of seg.segment(str)) out.push(s.segment);
    return out;
  }
  return [...str];
}

/** Deterministic procedural glyph alpha fallback when running headlessly in Node without Canvas 2D. */
function rasterizeFallbackGlyph(ch, size, pad) {
  const cw = size + pad * 2, chH = size + pad * 2;
  const alpha = new Uint8Array(cw * chH);
  if (ch.trim().length === 0) return { alpha, w: cw, h: chH, advance: 0.35, inkW: size * 0.35, inkH: size * 0.7, left: 0, baseline: pad + Math.round(size * 0.78) };
  const cp = ch.codePointAt(0) ?? 65;
  const thick = Math.max(2, Math.round(size * 0.14));
  const x0 = pad + Math.round(size * 0.15), x1 = pad + Math.round(size * 0.85);
  const y0 = pad + Math.round(size * 0.12), y1 = pad + Math.round(size * 0.85);
  const ym = (y0 + y1) >> 1;
  const fillRect = (ax, ay, bx, by) => {
    for (let y = Math.max(0, ay); y < Math.min(chH, by); y++) {
      for (let x = Math.max(0, ax); x < Math.min(cw, bx); x++) alpha[y * cw + x] = 255;
    }
  };
  // Deterministic distinctive stroke pattern per codepoint for crisp SDF edges in headless tests
  fillRect(x0, y0, x0 + thick, y1);
  if ((cp & 1) === 0 || cp > 127) fillRect(x1 - thick, y0, x1, y1);
  if ((cp & 2) === 0 || cp > 127) fillRect(x0, y0, x1, y0 + thick);
  if ((cp & 4) === 0) fillRect(x0, ym - (thick >> 1), x1, ym + (thick >> 1) + 1);
  if ((cp & 8) === 0 || cp > 127) fillRect(x0, y1 - thick, x1, y1);
  return { alpha, w: cw, h: chH, advance: cp > 0x2e80 ? 0.95 : 0.62, inkW: x1 - x0, inkH: y1 - y0, left: 0, baseline: y1 };
}

const MAX_ATLAS_SIZE = 4096;

function sdfToCoverageAlpha(r, g, b, isMsdf) {
  const d = (isMsdf ? Math.max(Math.min(r, g), Math.min(Math.max(r, g), b)) : r) / 255;
  const t = clamp((d - 0.46) / 0.08, 0, 1);
  return Math.round(t * t * (3 - 2 * t) * 255);
}

function buildCoverageRgba(sdfRgba, isMsdf) {
  const out = new Uint8Array(sdfRgba.length);
  for (let i = 0; i < sdfRgba.length; i += 4) {
    out[i] = 255;
    out[i + 1] = 255;
    out[i + 2] = 255;
    out[i + 3] = sdfToCoverageAlpha(sdfRgba[i], sdfRgba[i + 1], sdfRgba[i + 2], isMsdf);
  }
  return out;
}

/** Dynamic shelf-packed runtime Unicode/CJK/emoji SDF atlas (`1024x1024 rgba8unorm`, grows up to `4096x4096`). */
export class RuntimeSdfAtlas {
  constructor(fontFamilyOrOpts = 'Inter, system-ui, sans-serif', size = DEFAULT_ATLAS_SIZE) {
    const isObj = fontFamilyOrOpts && typeof fontFamilyOrOpts === 'object';
    const sz = Math.max(64, ((isObj ? fontFamilyOrOpts.size : size) ?? DEFAULT_ATLAS_SIZE) | 0);
    this.fontFamily = String((isObj ? fontFamilyOrOpts.fontFamily : fontFamilyOrOpts) || 'Inter, system-ui, sans-serif');
    this.rasterPx = Math.max(12, ((isObj ? fontFamilyOrOpts.fontSize : RASTER_PX) ?? RASTER_PX) | 0);
    this.spread = Math.max(2, ((isObj ? fontFamilyOrOpts.spread : CELL_PAD) ?? CELL_PAD) | 0);
    this.atlasW = sz;
    this.atlasH = sz;
    this.maxAtlasSize = Math.max(sz, ((isObj ? fontFamilyOrOpts.maxSize : null) ?? MAX_ATLAS_SIZE) | 0);
    this.distanceRange = this.spread * 2;
    this.lineHeight = 1.2;
    this.ascender = 0.85;
    this.descender = -0.25;
    this.isMsdf = false;
    this.glyphs = new Map();
    this.rgba = new Uint8Array(sz * sz * 4);
    this._covRgba = null;
    this._covTex = null;
    this._covTexVersion = -1;
    this.version = 0;
    this.resizeVersion = 0;
    this._shelfX = 1;
    this._shelfY = 1;
    this._shelfH = 0;
    this._dirtyRects = [];
    this._scratch = null;
    this._ctx = null;
    this._gpuTex = null;
    this._gpuView = null;
    this._gpuDevice = null;
    this._gpuVersion = -1;
  }

  get dirtyRects() { return this._dirtyRects; }

  _ensureCanvas(w, h) {
    if (!this._scratch) {
      if (typeof OffscreenCanvas !== 'undefined') {
        this._scratch = new OffscreenCanvas(w, h);
        this._ctx = this._scratch.getContext('2d', { willReadFrequently: true });
      } else if (typeof document !== 'undefined') {
        this._scratch = document.createElement('canvas');
        this._scratch.width = w; this._scratch.height = h;
        this._ctx = this._scratch.getContext('2d', { willReadFrequently: true });
      }
    }
    if (this._scratch && (this._scratch.width < w || this._scratch.height < h)) {
      this._scratch.width = Math.max(this._scratch.width, w);
      this._scratch.height = Math.max(this._scratch.height, h);
    }
    return this._ctx;
  }

  _grow() {
    if (this.atlasW >= this.maxAtlasSize && this.atlasH >= this.maxAtlasSize) return false;
    const oldW = this.atlasW, oldH = this.atlasH;
    const newW = Math.min(this.maxAtlasSize, oldW * 2);
    const newH = Math.min(this.maxAtlasSize, oldH * 2);
    const copyBlock = (src) => {
      const dst = new Uint8Array(newW * newH * 4);
      const rowBytes = oldW * 4;
      for (let y = 0; y < oldH; y++) {
        dst.set(src.subarray(y * rowBytes, (y + 1) * rowBytes), y * newW * 4);
      }
      return dst;
    };
    this.rgba = copyBlock(this.rgba);
    if (this._covRgba) this._covRgba = copyBlock(this._covRgba);
    this._covTex = null;
    this._covTexVersion = -1;
    const sx = oldW / newW, sy = oldH / newH;
    for (const g of this.glyphs.values()) {
      g.u0 *= sx; g.u1 *= sx;
      g.v0 *= sy; g.v1 *= sy;
    }
    this.atlasW = newW;
    this.atlasH = newH;
    this._shelfX = 1;
    this._shelfY = oldH + 1;
    this._shelfH = 0;
    this._dirtyRects.length = 0;
    try { this._gpuTex?.destroy(); } catch { /* gone with device */ }
    this._gpuTex = null;
    this._gpuView = null;
    this.resizeVersion++;
    this.version++;
    return true;
  }

  /** Coverage RGBA texture (`white RGB, alpha = smoothstep(0.46, 0.54, sdf)`) for WebGL 2 / Software fallback quads. */
  getCoverageTexture() {
    if (!this._covRgba) this._covRgba = buildCoverageRgba(this.rgba, false);
    if (!this._covTex || this._covTexVersion !== this.version) {
      this._covTex = { rgba: new Uint8Array(this._covRgba), width: this.atlasW, height: this.atlasH };
      this._covTexVersion = this.version;
    }
    return this._covTex;
  }

  ensureGlyph(ch) {
    const existing = this.glyphs.get(ch);
    if (existing) return existing;
    const pad = this.spread;
    const px = this.rasterPx;
    let cw = px + pad * 2, chH = px + pad * 2, alpha, advance = 0.5, x0 = 0, y0 = -0.15;

    const ctx = this._ensureCanvas(px * 2 + pad * 2, px * 2 + pad * 2);
    if (ctx && typeof ctx.measureText === 'function' && typeof ctx.fillText === 'function' && typeof ctx.getImageData === 'function') {
      ctx.font = `${px}px ${this.fontFamily}`;
      ctx.textBaseline = 'alphabetic';
      ctx.textAlign = 'left';
      const m = ctx.measureText(ch);
      advance = (m.width || px * 0.5) / px;
      if (ch.trim().length === 0) {
        const blank = { x0: 0, y0: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 0, v1: 0, advance };
        this.glyphs.set(ch, blank);
        return blank;
      }
      const leftB = Math.ceil(Math.max(0, m.actualBoundingBoxLeft ?? 0));
      const rightB = Math.ceil(Math.max(m.width, m.actualBoundingBoxRight ?? m.width));
      const ascB = Math.ceil(Math.max(px * 0.75, m.actualBoundingBoxAscent ?? px * 0.8));
      const descB = Math.ceil(Math.max(px * 0.2, m.actualBoundingBoxDescent ?? px * 0.25));
      cw = Math.min(256, Math.max(pad * 2 + 4, leftB + rightB + pad * 2 + 2));
      chH = Math.min(256, Math.max(pad * 2 + 4, ascB + descB + pad * 2 + 2));
      this._ensureCanvas(cw, chH);
      ctx.clearRect(0, 0, cw, chH);
      ctx.font = `${px}px ${this.fontFamily}`;
      ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = '#ffffff';
      const drawX = pad + leftB + 1;
      const drawY = pad + ascB + 1;
      ctx.fillText(ch, drawX, drawY);
      const img = ctx.getImageData(0, 0, cw, chH).data;
      alpha = new Uint8Array(cw * chH);
      for (let i = 0; i < cw * chH; i++) alpha[i] = img[i * 4 + 3];
      x0 = -drawX / px;
      y0 = -(chH - drawY) / px;
    } else {
      const fb = rasterizeFallbackGlyph(ch, px, pad);
      if (ch.trim().length === 0) {
        const blank = { x0: 0, y0: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 0, v1: 0, advance: fb.advance };
        this.glyphs.set(ch, blank);
        return blank;
      }
      cw = fb.w; chH = fb.h; alpha = fb.alpha; advance = fb.advance;
      x0 = -pad / px;
      y0 = -(chH - fb.baseline) / px;
    }

    const sdf = computeEdt2D(alpha, cw, chH, pad);
    if (this._shelfX + cw + 1 > this.atlasW) {
      this._shelfX = 1;
      this._shelfY += this._shelfH + 1;
      this._shelfH = 0;
    }
    if (this._shelfY + chH + 1 > this.atlasH) {
      if (!this._grow() || this._shelfY + chH + 1 > this.atlasH) {
        warnOnce(`RuntimeSdfAtlas ("${this.fontFamily}"): ${this.atlasW}x${this.atlasH} glyph atlas is full (${this.glyphs.size} glyphs). Pass a prebuilt MSDF font or a larger atlas size.`);
        const fallback = { x0: 0, y0: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 0, v1: 0, advance };
        this.glyphs.set(ch, fallback);
        return fallback;
      }
    }
    const ax = this._shelfX, ay = this._shelfY;
    this._shelfX += cw + 1;
    if (chH > this._shelfH) this._shelfH = chH;

    const patch = new Uint8Array(cw * chH * 4);
    const cov = this._covRgba;
    for (let y = 0; y < chH; y++) {
      for (let x = 0; x < cw; x++) {
        const s = sdf[y * cw + x];
        const po = (y * cw + x) * 4;
        patch[po] = s; patch[po + 1] = s; patch[po + 2] = s; patch[po + 3] = 255;
        const ao = ((ay + y) * this.atlasW + (ax + x)) * 4;
        this.rgba[ao] = s; this.rgba[ao + 1] = s; this.rgba[ao + 2] = s; this.rgba[ao + 3] = 255;
        if (cov) {
          cov[ao] = 255; cov[ao + 1] = 255; cov[ao + 2] = 255; cov[ao + 3] = sdfToCoverageAlpha(s, s, s, false);
        }
      }
    }
    this._dirtyRects.push({ x: ax, y: ay, w: cw, h: chH, data: patch });
    this.version++;

    const rec = {
      x0, y0, w: cw / px, h: chH / px,
      u0: ax / this.atlasW, v0: ay / this.atlasH, u1: (ax + cw) / this.atlasW, v1: (ay + chH) / this.atlasH,
      advance,
    };
    this.glyphs.set(ch, rec);
    return rec;
  }

  syncGpu(device) {
    if (!device) return null;
    if (this._gpuDevice !== device || !this._gpuTex) {
      try { this._gpuTex?.destroy(); } catch { /* gone with device */ }
      this._gpuDevice = device;
      this._gpuTex = device.createTexture({
        label: 'msdf-runtime-sdf-atlas',
        size: [this.atlasW, this.atlasH, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this._gpuView = this._gpuTex.createView({ dimension: '2d' });
      device.queue.writeTexture(
        { texture: this._gpuTex },
        this.rgba,
        { bytesPerRow: this.atlasW * 4, rowsPerImage: this.atlasH },
        [this.atlasW, this.atlasH, 1],
      );
      this._dirtyRects.length = 0;
      this._gpuVersion = this.version;
      return this._gpuView;
    }
    if (this._dirtyRects.length > 0) {
      for (const r of this._dirtyRects) {
        device.queue.writeTexture(
          { texture: this._gpuTex, origin: [r.x, r.y, 0] },
          r.data,
          { bytesPerRow: r.w * 4, rowsPerImage: r.h },
          [r.w, r.h, 1],
        );
      }
      this._dirtyRects.length = 0;
      this._gpuVersion = this.version;
    }
    return this._gpuView;
  }

  destroy() {
    try { this._gpuTex?.destroy(); } catch { /* gone with device */ }
    this._gpuTex = null;
    this._gpuView = null;
    this._gpuDevice = null;
  }
}

const RUNTIME_ATLAS_CACHE = /* @__PURE__ */ new Map();
function getRuntimeAtlas(fontFamily) {
  const key = String(fontFamily || 'Inter, system-ui, sans-serif');
  let a = RUNTIME_ATLAS_CACHE.get(key);
  if (!a) { a = new RuntimeSdfAtlas(key); RUNTIME_ATLAS_CACHE.set(key, a); }
  return a;
}

// ============================================================================
// 3. Multi-Line Unicode Glyph Layout Engine
// ============================================================================
export function layoutTextGlyphs(text, font, opts = {}) {
  const str = String(text ?? '');
  const fontSize = Math.max(1e-4, Number(opts.fontSize ?? 0.25));
  const lineHeight = (Number(opts.lineHeight ?? font.lineHeight ?? 1.2)) * fontSize;
  const letterSpacing = Number(opts.letterSpacing ?? 0) * fontSize;
  const maxWidth = opts.maxWidth != null && Number.isFinite(opts.maxWidth) && opts.maxWidth > 0 ? Number(opts.maxWidth) : Infinity;
  const align = opts.align ?? 'left';
  const anchorX = opts.anchorX ?? 'center';
  const anchorY = opts.anchorY ?? 'middle';

  const lookup = (ch) => (typeof font.ensureGlyph === 'function' ? font.ensureGlyph(ch) : (font.glyphs?.get(ch) ?? font.glyphs?.get(' ') ?? { x0: 0, y0: 0, w: 0, h: 0, u0: 0, v0: 0, u1: 0, v1: 0, advance: 0.4 }));

  const rawLines = str.split(/\r?\n/);
  const lines = [];
  // Spaces at the end of a line are not seen, so they neither count for its width nor start a new line.
  const blank = (ch) => ch === ' ' || ch === '\t';
  const endLine = (items) => {
    let end = items.length;
    while (end > 0 && blank(items[end - 1].ch)) end--;
    lines.push({ items, width: items.slice(0, end).reduce((sum, it) => sum + it.adv, 0) });
  };
  for (const raw of rawLines) {
    const clusters = splitGraphemes(raw);
    let cur = [], curW = 0, lastBreak = -1;
    for (let i = 0; i < clusters.length; i++) {
      const ch = clusters[i];
      const gm = lookup(ch);
      const kern = cur.length > 0 && font.kerning ? (font.kerning.get(`${cur[cur.length - 1].ch}\0${ch}`) ?? 0) * fontSize : 0;
      const adv = gm.advance * fontSize + kern + (cur.length > 0 ? letterSpacing : 0);
      if (curW + adv > maxWidth && cur.length > 0 && !blank(ch)) {
        if (lastBreak >= 0) {
          endLine(cur.slice(0, lastBreak));
          const tail = cur.slice(lastBreak + 1);
          cur = tail;
          curW = tail.reduce((a, b) => a + b.adv, 0);
          lastBreak = -1;
        } else {
          endLine(cur);
          cur = []; curW = 0; lastBreak = -1;
        }
      }
      if (blank(ch)) lastBreak = cur.length;
      cur.push({ ch, gm, adv });
      curW += adv;
    }
    endLine(cur);
  }

  let blockW = 0;
  for (const l of lines) if (l.width > blockW) blockW = l.width;
  const blockH = Math.max(lineHeight, lines.length * lineHeight);
  const shiftX = anchorX === 'left' ? 0 : anchorX === 'right' ? -blockW : -blockW * 0.5;
  const shiftY = anchorY === 'top' ? -fontSize * (font.ascender ?? 0.85) : anchorY === 'bottom' ? (lines.length - 1) * lineHeight - fontSize * (font.descender ?? -0.2) : ((lines.length - 1) * 0.5) * lineHeight - fontSize * 0.3;

  const glyphs = [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li];
    const alignOff = align === 'center' ? (blockW - line.width) * 0.5 : align === 'right' ? (blockW - line.width) : 0;
    let penX = shiftX + alignOff;
    const penY = shiftY - li * lineHeight;
    for (const { gm, adv } of line.items) {
      if (gm.w > 0 && gm.h > 0) {
        const gx = penX + gm.x0 * fontSize;
        const gy = penY + gm.y0 * fontSize;
        const gw = gm.w * fontSize;
        const gh = gm.h * fontSize;
        glyphs.push({ x: gx, y: gy, w: gw, h: gh, u0: gm.u0, v0: gm.v0, u1: gm.u1, v1: gm.v1 });
        if (gx < minX) minX = gx; if (gx + gw > maxX) maxX = gx + gw;
        if (gy < minY) minY = gy; if (gy + gh > maxY) maxY = gy + gh;
      }
      penX += adv;
    }
  }
  if (!Number.isFinite(minX)) { minX = 0; minY = 0; maxX = 0; maxY = 0; }
  return {
    glyphs,
    count: glyphs.length,
    lineCount: lines.length,
    width: blockW,
    height: blockH,
    bounds: {
      min: [minX, minY, -0.001],
      max: [maxX, maxY, 0.001],
      center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, 0],
      size: [maxX - minX, maxY - minY, 0.002],
      radius: Math.hypot((maxX - minX) * 0.5, (maxY - minY) * 0.5, 0.001),
    },
  };
}

// ============================================================================
// 4. WebGPU 1.0 Naga-Validated MSDF / SDF Text Shaders (`fwidth` AA + Outline + Shadow + Billboard)
// ============================================================================
const MSDF_COMMON = `${COMMON_WGSL}${G0_F}
struct TextParams {
  modelMat: mat4x4f,
  color: vec4f,
  outlineColor: vec4f,
  shadowColor: vec4f,
  params: vec4f,     // x=pxRange, y=outlineWidth(0..0.45), z=shadowOffU, w=shadowOffV
  flags: vec4u,      // x=billboard(0/1), y=sizeAttenuation(1=world,0=screenPx), z=pickId, w=isMsdf
  atlasSize: vec4f,  // x=atlasW, y=atlasH, z=opacity, w=0
};
struct GlyphGpu {
  posRect: vec4f,    // x, y, w, h in text local space
  uvRect: vec4f,     // u0, v0, u1, v1
};
@group(1) @binding(0) var<uniform> u_text: TextParams;
@group(1) @binding(1) var<storage, read> glyphs: array<GlyphGpu>;
@group(1) @binding(2) var atlasTex: texture_2d<f32>;
@group(1) @binding(3) var atlasSmp: sampler;

struct TextVsOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
};

fn msdfMedian(r: f32, g: f32, b: f32) -> f32 {
  return max(min(r, g), min(max(r, g), b));
}

@vertex fn vs_msdf_text(@builtin(vertex_index) vi: u32) -> TextVsOut {
  let gi = vi / 6u;
  let ci = vi % 6u;
  var corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0),
    vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0)
  );
  let q = corners[ci];
  let g = glyphs[gi];
  let lp = vec2f(g.posRect.x + q.x * g.posRect.z, g.posRect.y + q.y * g.posRect.w);
  // v0 is top of glyph (q.y = 1), v1 is bottom (q.y = 0)
  let uv = vec2f(mix(g.uvRect.x, g.uvRect.z, q.x), mix(g.uvRect.w, g.uvRect.y, q.y));

  var clip: vec4f;
  if (u_text.flags.x != 0u) {
    let origin = u_text.modelMat[3].xyz;
    let sx = length(u_text.modelMat[0].xyz);
    let sy = length(u_text.modelMat[1].xyz);
    if (u_text.flags.y == 0u) {
      let c0 = u_frame.viewProj * vec4f(origin, 1.0);
      let pxScale = vec2f(2.0 * u_frame.viewport.z, 2.0 * u_frame.viewport.w) * c0.w;
      clip = vec4f(c0.xy + vec2f(lp.x * sx, lp.y * sy) * pxScale, c0.z, c0.w);
    } else {
      let rDir = safeNormalize(u_frame.camRightNear.xyz, vec3f(1.0, 0.0, 0.0));
      let uDir = safeNormalize(u_frame.camUpFar.xyz, vec3f(0.0, 1.0, 0.0));
      let wp = origin + rDir * (lp.x * sx) + uDir * (lp.y * sy);
      clip = u_frame.viewProj * vec4f(wp, 1.0);
    }
  } else {
    let wp = (u_text.modelMat * vec4f(lp.x, lp.y, 0.0, 1.0)).xyz;
    clip = u_frame.viewProj * vec4f(wp, 1.0);
  }
  return TextVsOut(clip, uv);
}
`;

export const MSDF_TEXT_WGSL = `${MSDF_COMMON}
@fragment fn fs_msdf_text(i: TextVsOut) -> @location(0) vec4f {
  let unitRange = vec2f(u_text.params.x) / max(u_text.atlasSize.xy, vec2f(1.0));
  let fw = max(fwidth(i.uv), vec2f(1e-6));
  let screenPxRange = max(0.5 * dot(unitRange, vec2f(1.0) / fw), 1.0);

  let s = textureSample(atlasTex, atlasSmp, i.uv);
  let sd = msdfMedian(s.r, s.g, s.b) - 0.5;
  let fillAlpha = clamp(sd * screenPxRange + 0.5, 0.0, 1.0);

  let olW = clamp(u_text.params.y, 0.0, 0.45);
  let olAlpha = select(0.0, clamp((sd + olW) * screenPxRange + 0.5, 0.0, 1.0), olW > 0.001);

  var shAlpha = 0.0;
  let hasShadow = abs(u_text.params.z) + abs(u_text.params.w) > 1e-5;
  if (hasShadow) {
    let ss = textureSample(atlasTex, atlasSmp, i.uv - u_text.params.zw);
    let ssd = msdfMedian(ss.r, ss.g, ss.b) - 0.5;
    shAlpha = clamp(ssd * screenPxRange + 0.5, 0.0, 1.0) * u_text.shadowColor.a;
  }

  var rgb = u_text.color.rgb;
  var a = fillAlpha * u_text.color.a;
  if (olW > 0.001) {
    let oA = olAlpha * u_text.outlineColor.a;
    rgb = mix(u_text.outlineColor.rgb, u_text.color.rgb, fillAlpha);
    a = max(a, oA);
  }
  if (hasShadow && shAlpha > 0.001) {
    let outA = a + shAlpha * (1.0 - a);
    rgb = (rgb * a + u_text.shadowColor.rgb * shAlpha * (1.0 - a)) / max(outA, 1e-5);
    a = outA;
  }
  let finalA = clamp(a * u_text.atlasSize.z, 0.0, 1.0);
  if (finalA < 0.01) { discard; }
  return vec4f(rgb, finalA);
}
`;

export const MSDF_TEXT_PICK_WGSL = `${MSDF_COMMON}
@fragment fn fs_msdf_text_pick(i: TextVsOut) -> @location(0) u32 {
  let s = textureSample(atlasTex, atlasSmp, i.uv);
  let sd = msdfMedian(s.r, s.g, s.b) - 0.5;
  if (sd < 0.0) { discard; }
  return u_text.flags.z;
}
`;

// ============================================================================
// 5. Per-Viewer Shared Text Manager (WebGPU Native Pass + WebGL2/SW Mesh Fallback)
// ============================================================================
const VIEWER_TEXT_MANAGERS = /* @__PURE__ */ new WeakMap();
const TEXT_BGL_ENTRIES = /* @__PURE__ */ Object.freeze([
  { binding: 0, visibility: 3 /* VERTEX | FRAGMENT */, buffer: { type: 'uniform' } },
  { binding: 1, visibility: 1 /* VERTEX */, buffer: { type: 'read-only-storage' } },
  { binding: 2, visibility: 2 /* FRAGMENT */, texture: { sampleType: 'float', viewDimension: '2d' } },
  { binding: 3, visibility: 2 /* FRAGMENT */, sampler: { type: 'filtering' } },
]);

function makeModelMatrix(t = {}) {
  const pos = t.pos ?? [0, 0, 0];
  const rot = t.rot ?? null;
  const quat = t.quat ?? null;
  const sc = typeof t.scale === 'number' ? [t.scale, t.scale, t.scale] : (t.scale ?? [1, 1, 1]);
  if (quat) return mat4.fromTRS(pos, quat, sc, new Float32Array(16));
  if (rot) return mat4.fromTRS(pos, rot, sc, new Float32Array(16));
  const m = mat4.identity(new Float32Array(16));
  m[0] = sc[0]; m[5] = sc[1]; m[10] = sc[2];
  m[12] = pos[0]; m[13] = pos[1]; m[14] = pos[2];
  return m;
}

function buildFallbackQuadMesh(glyphs) {
  const n = Math.max(1, glyphs.length);
  const positions = new Float32Array(n * 4 * 3);
  const normals = new Float32Array(n * 4 * 3);
  const uvs = new Float32Array(n * 4 * 2);
  const indices = new Uint32Array(n * 6);
  for (let i = 0; i < glyphs.length; i++) {
    const g = glyphs[i], vb = i * 4, p = vb * 3, u = vb * 2, ix = i * 6;
    positions[p] = g.x; positions[p + 1] = g.y; positions[p + 2] = 0;
    positions[p + 3] = g.x + g.w; positions[p + 4] = g.y; positions[p + 5] = 0;
    positions[p + 6] = g.x + g.w; positions[p + 7] = g.y + g.h; positions[p + 8] = 0;
    positions[p + 9] = g.x; positions[p + 10] = g.y + g.h; positions[p + 11] = 0;
    for (let k = 0; k < 4; k++) normals[p + k * 3 + 2] = 1;
    uvs[u] = g.u0; uvs[u + 1] = g.v1;
    uvs[u + 2] = g.u1; uvs[u + 3] = g.v1;
    uvs[u + 4] = g.u1; uvs[u + 5] = g.v0;
    uvs[u + 6] = g.u0; uvs[u + 7] = g.v0;
    indices[ix] = vb; indices[ix + 1] = vb + 1; indices[ix + 2] = vb + 2;
    indices[ix + 3] = vb; indices[ix + 4] = vb + 2; indices[ix + 5] = vb + 3;
  }
  return { positions, normals, uvs, indices, topology: 'triangle-list' };
}

class ViewerTextManager {
  constructor(viewer) {
    this.viewer = viewer;
    this.blocks = new Map();
    this.nextPickId = 0x7f0000;
    this.depthPassInstalled = false;
    this.overlayPassInstalled = false;
    this.pickPassInstalled = false;
    this.sampler = null;
  }

  get device() { return this.viewer?.renderer?.device ?? null; }
  get isWebGpu() { return Boolean(this.viewer?.backend === 'webgpu' && this.device && typeof this.viewer.addRenderPass === 'function'); }

  _ensurePasses(needDepthTest, needOverlay) {
    if (!this.isWebGpu) return;
    const d = this.device;
    this.sampler ??= d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    const installPass = (passId, overlay) => {
      this.viewer.addRenderPass({
        id: passId,
        stage: 'transparent',
        includeFrameBindGroup: true,
        wgsl: MSDF_TEXT_WGSL,
        vertexEntry: 'vs_msdf_text',
        fragmentEntry: 'fs_msdf_text',
        blend: 'alpha',
        depthWrite: false,
        depthCompare: overlay ? 'always' : 'greater-equal',
        bindGroupLayoutEntries: TEXT_BGL_ENTRIES,
        draw: (pass, ctx) => {
          const bgl = ctx.pipeline?.getBindGroupLayout?.(1);
          if (!bgl) return;
          for (const b of this.blocks.values()) {
            if (!b.visible || b.glyphCount <= 0 || Boolean(b.opts.depthTest === false) !== overlay) continue;
            const bg = b.ensureBindGroup(ctx.device, bgl, this.sampler);
            if (!bg) continue;
            pass.setBindGroup(1, bg);
            pass.draw(b.glyphCount * 6, 1, 0, 0);
          }
        },
      });
    };
    if (needDepthTest && !this.depthPassInstalled) { installPass('__gelatin_msdf_text__', false); this.depthPassInstalled = true; }
    if (needOverlay && !this.overlayPassInstalled) { installPass('__gelatin_msdf_text_overlay__', true); this.overlayPassInstalled = true; }
    if (!this.pickPassInstalled && typeof this.viewer.addPickPass === 'function') {
      this.viewer.addPickPass({
        id: '__gelatin_msdf_text_pick__',
        includeFrameBindGroup: true,
        wgsl: MSDF_TEXT_PICK_WGSL,
        vertexEntry: 'vs_msdf_text',
        fragmentEntry: 'fs_msdf_text_pick',
        bindGroupLayoutEntries: TEXT_BGL_ENTRIES,
        draw: (pass, ctx) => {
          const bgl = ctx.pipeline?.getBindGroupLayout?.(1);
          if (!bgl) return;
          for (const b of this.blocks.values()) {
            if (!b.visible || b.glyphCount <= 0) continue;
            const bg = b.ensureBindGroup(ctx.device, bgl, this.sampler);
            if (!bg) continue;
            pass.setBindGroup(1, bg);
            pass.draw(b.glyphCount * 6, 1, 0, 0);
          }
        },
        resolvePick: (pickId) => {
          for (const b of this.blocks.values()) {
            if (b.pickId === pickId) return { id: b.id, objectId: b.id, name: b.id, layer: 'text', objectIndex: -1 };
          }
          return null;
        },
      });
      this.pickPassInstalled = true;
    }
  }

  cleanupIfEmpty() {
    if (this.blocks.size > 0 || !this.isWebGpu) return;
    if (this.depthPassInstalled) { this.viewer.removeCustomPass?.('render', '__gelatin_msdf_text__'); this.depthPassInstalled = false; }
    if (this.overlayPassInstalled) { this.viewer.removeCustomPass?.('render', '__gelatin_msdf_text_overlay__'); this.overlayPassInstalled = false; }
    if (this.pickPassInstalled) { this.viewer.removePickPass?.('__gelatin_msdf_text_pick__'); this.pickPassInstalled = false; }
  }
}

function getTextManager(viewer) {
  let mgr = VIEWER_TEXT_MANAGERS.get(viewer);
  if (!mgr) { mgr = new ViewerTextManager(viewer); VIEWER_TEXT_MANAGERS.set(viewer, mgr); }
  return mgr;
}

/**
 * Create and attach a crisp 2D world-space MSDF / runtime-Unicode-EDT text label.
 */
export function createMsdfText(viewer, id, text, opts = {}) {
  const textId = String(id ?? `text_${Math.random().toString(36).slice(2, 8)}`);
  const mgr = viewer ? getTextManager(viewer) : null;
  if (mgr?.blocks.has(textId)) mgr.blocks.get(textId).handle.dispose();

  let currentText = String(text ?? '');
  const style = {
    pos: opts.pos ?? [0, 0, 0],
    rot: opts.rot ?? null,
    quat: opts.quat ?? null,
    scale: opts.scale ?? [1, 1, 1],
    fontSize: opts.fontSize ?? 0.25,
    color: opts.color ?? '#ffffff',
    opacity: opts.opacity ?? 1.0,
    outlineWidth: opts.outlineWidth ?? 0,
    outlineColor: opts.outlineColor ?? '#000000',
    shadowOffset: opts.shadowOffset ?? null,
    shadowColor: opts.shadowColor ?? '#000000',
    shadowOpacity: opts.shadowOpacity ?? 0.65,
    maxWidth: opts.maxWidth ?? null,
    align: opts.align ?? 'left',
    anchorX: opts.anchorX ?? 'center',
    anchorY: opts.anchorY ?? 'middle',
    lineHeight: opts.lineHeight ?? 1.2,
    letterSpacing: opts.letterSpacing ?? 0,
    billboard: Boolean(opts.billboard),
    sizeAttenuation: opts.sizeAttenuation !== false,
    depthTest: opts.depthTest !== false,
    font: opts.font ?? null,
  };

  let customFont = null;
  let customAtlasSource = null;
  if (style.font && typeof style.font === 'object' && style.font.metrics) {
    customFont = parseMsdfFont(style.font.metrics);
    customAtlasSource = style.font.atlas ?? null;
  }
  const font = customFont ?? getRuntimeAtlas(typeof style.font === 'string' ? style.font : undefined);
  const pickId = mgr ? ++mgr.nextPickId : 1;

  const block = {
    id: textId,
    pickId,
    opts: style,
    visible: opts.visible !== false,
    glyphCount: 0,
    layout: null,
    uniBuf: null,
    glyphBuf: null,
    glyphCap: 0,
    customTex: null,
    customView: null,
    bg: null,
    bgLayout: null,
    bgTexView: null,
    atlasResizeVersion: font.resizeVersion ?? 0,
    fallbackAdded: false,
    uniF32: new Float32Array(44), // 176 bytes (16-byte aligned)
    ensureBindGroup(device, layout, sampler) {
      if (!device || !this.glyphBuf || !this.uniBuf) return null;
      if (!customFont && this.atlasResizeVersion !== (font.resizeVersion ?? 0)) rebuild();
      let texView = null;
      if (customFont) {
        if (!this.customView) {
          if (customAtlasSource?.createView) {
            this.customView = customAtlasSource.createView({ dimension: '2d' });
          } else {
            this.customTex = device.createTexture({
              label: `msdf-atlas-${textId}`,
              size: [customFont.atlasW, customFont.atlasH, 1],
              format: 'rgba8unorm',
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
            });
            this.customView = this.customTex.createView({ dimension: '2d' });
            if (ArrayBuffer.isView(customAtlasSource)) {
              device.queue.writeTexture({ texture: this.customTex }, customAtlasSource, { bytesPerRow: customFont.atlasW * 4, rowsPerImage: customFont.atlasH }, [customFont.atlasW, customFont.atlasH, 1]);
            } else if (customAtlasSource && typeof device.queue.copyExternalImageToTexture === 'function') {
              device.queue.copyExternalImageToTexture({ source: customAtlasSource }, { texture: this.customTex }, [customFont.atlasW, customFont.atlasH]);
            }
          }
        }
        texView = this.customView;
      } else {
        texView = font.syncGpu(device);
      }
      if (!texView) return null;
      if (!this.bg || this.bgLayout !== layout || this.bgTexView !== texView) {
        this.bg = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: this.uniBuf } },
            { binding: 1, resource: { buffer: this.glyphBuf } },
            { binding: 2, resource: texView },
            { binding: 3, resource: sampler },
          ],
        });
        this.bgLayout = layout;
        this.bgTexView = texView;
      }
      return this.bg;
    },
    handle: null,
  };

  const redraw = () => viewer?.renderer?.opts?.onNeedsFrame?.();
  const unit = (v, dflt) => { const n = parseFloat(v); return clamp(Number.isNaN(n) ? dflt : n, 0, 1); }; // 0 is a value, not a missing one

  const writeUniforms = () => {
    const f = block.uniF32;
    const u = new Uint32Array(f.buffer);
    const model = makeModelMatrix(style);
    f.set(model, 0); // 0..15
    const col = parseColorLinear(style.color);
    const olCol = parseColorLinear(style.outlineColor);
    const shCol = parseColorLinear(style.shadowColor);
    f[16] = col[0]; f[17] = col[1]; f[18] = col[2]; f[19] = 1;
    f[20] = olCol[0]; f[21] = olCol[1]; f[22] = olCol[2]; f[23] = 1;
    f[24] = shCol[0]; f[25] = shCol[1]; f[26] = shCol[2]; f[27] = unit(style.shadowOpacity, 0.65);
    f[28] = font.distanceRange ?? 8;
    f[29] = clamp(Number(style.outlineWidth) || 0, 0, 0.45);
    f[30] = style.shadowOffset ? (Number(style.shadowOffset[0]) || 0) / Math.max(font.atlasW, 1) : 0;
    f[31] = style.shadowOffset ? (Number(style.shadowOffset[1]) || 0) / Math.max(font.atlasH, 1) : 0;
    u[32] = style.billboard ? 1 : 0;
    u[33] = style.sizeAttenuation ? 1 : 0;
    u[34] = block.pickId >>> 0;
    u[35] = font.isMsdf ? 1 : 0;
    f[36] = font.atlasW; f[37] = font.atlasH; f[38] = unit(style.opacity, 1); f[39] = 0;
    if (mgr?.isWebGpu && block.uniBuf) {
      mgr.device.queue.writeBuffer(block.uniBuf, 0, f, 0, 40);
      redraw();
    }
  };

  let customCovTex = null;
  const fallbackTexture = () => {
    if (!customAtlasSource) return font.getCoverageTexture();
    if (customCovTex) return customCovTex;
    if (ArrayBuffer.isView(customAtlasSource)) {
      customCovTex = { rgba: buildCoverageRgba(customAtlasSource, font.isMsdf), width: font.atlasW, height: font.atlasH };
      return customCovTex;
    }
    if (customAtlasSource.rgba && ArrayBuffer.isView(customAtlasSource.rgba)) {
      customCovTex = {
        rgba: buildCoverageRgba(customAtlasSource.rgba, font.isMsdf),
        width: customAtlasSource.width ?? font.atlasW,
        height: customAtlasSource.height ?? font.atlasH,
      };
      return customCovTex;
    }
    return customAtlasSource;
  };

  /** Where the quads of the fallback stand. Every part is named, so a rotation that was taken away does not stay. */
  const placement = () => ({ pos: style.pos ?? [0, 0, 0], ...(style.quat ? { quat: style.quat } : { rot: style.rot ?? [0, 0, 0] }), scale: style.scale ?? [1, 1, 1] });

  const rebuild = () => {
    block.layout = layoutTextGlyphs(currentText, font, style);
    block.atlasResizeVersion = font.resizeVersion ?? 0;
    const glyphs = block.layout.glyphs;
    block.glyphCount = glyphs.length;

    if (mgr?.isWebGpu) {
      const d = mgr.device;
      if (!block.uniBuf) {
        block.uniBuf = d.createBuffer({ label: `msdf-uni-${textId}`, size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      }
      const needCap = Math.max(1, glyphs.length);
      if (!block.glyphBuf || block.glyphCap < needCap) {
        try { block.glyphBuf?.destroy(); } catch { /* gone with device */ }
        block.glyphCap = Math.max(needCap, 32);
        block.glyphBuf = d.createBuffer({ label: `msdf-glyphs-${textId}`, size: block.glyphCap * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        block.bg = null;
      }
      if (glyphs.length > 0) {
        const data = new Float32Array(glyphs.length * 8);
        for (let i = 0; i < glyphs.length; i++) {
          const g = glyphs[i], o = i * 8;
          data[o] = g.x; data[o + 1] = g.y; data[o + 2] = g.w; data[o + 3] = g.h;
          data[o + 4] = g.u0; data[o + 5] = g.v0; data[o + 6] = g.u1; data[o + 7] = g.v1;
        }
        d.queue.writeBuffer(block.glyphBuf, 0, data);
      }
      writeUniforms();
      mgr._ensurePasses(style.depthTest !== false, style.depthTest === false);
    } else if (viewer && typeof viewer.add === 'function') {
      // WebGL 2 / Software fallback: standard quad mesh wearing alpha-coverage texture (white RGB + smoothstepped SDF alpha)
      const mesh = buildFallbackQuadMesh(glyphs);
      const texDesc = fallbackTexture();
      const mat = {
        color: style.color,
        unlit: true,
        doubleSided: true,
        opacity: style.opacity,
        layer: 'wboit',
        depthTest: style.depthTest !== false,
        depthWrite: false,
        baseColorTexture: texDesc,
      };
      if (!block.fallbackAdded) {
        viewer.add({ id: textId, mesh, material: mat, transform: placement(), castShadow: false, visible: block.visible });
        block.fallbackAdded = true;
      } else {
        viewer.setMesh?.(textId, mesh);
        viewer.updateMaterial?.(textId, mat);
        viewer.updateTransform?.(textId, placement());
      }
    }
  };

  let disposed = false;
  const handle = {
    id: textId,
    setText(next) {
      if (disposed) return;
      currentText = String(next ?? '');
      rebuild();
    },
    setStyle(patch = {}) {
      if (disposed || !patch) return;
      const prevDepth = style.depthTest;
      Object.assign(style, patch);
      if (patch.rot && !patch.quat) style.quat = null; // the rotation given last counts, as in setTransform()
      if (patch.visible != null) handle.setVisible(patch.visible);
      if (patch.fontSize != null || patch.maxWidth != null || patch.align != null || patch.anchorX != null || patch.anchorY != null || patch.lineHeight != null || patch.letterSpacing != null || prevDepth !== style.depthTest) {
        rebuild();
      } else {
        writeUniforms();
        if (block.fallbackAdded) {
          viewer?.updateMaterial?.(textId, { color: style.color, opacity: style.opacity, depthTest: style.depthTest !== false });
          if (['pos', 'rot', 'quat', 'scale'].some((k) => k in patch)) viewer?.updateTransform?.(textId, placement());
        }
      }
    },
    setTransform(t = {}) {
      if (disposed || !t) return;
      if (t.pos) style.pos = [...t.pos];
      if (t.rot) { style.rot = [...t.rot]; style.quat = null; }
      if (t.quat) { style.quat = [...t.quat]; style.rot = null; }
      if (t.scale != null) style.scale = typeof t.scale === 'number' ? [t.scale, t.scale, t.scale] : [...t.scale];
      writeUniforms();
      if (block.fallbackAdded) viewer?.updateTransform?.(textId, t);
    },
    setVisible(v) {
      if (disposed) return;
      block.visible = Boolean(v);
      if (block.fallbackAdded) viewer?.setVisible?.(textId, block.visible);
      else redraw();
    },
    getBounds() { return block.layout?.bounds ?? { min: [0, 0, 0], max: [0, 0, 0], center: [0, 0, 0], size: [0, 0, 0], radius: 0 }; },
    getGlyphCount() { return block.glyphCount; },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (mgr) { mgr.blocks.delete(textId); mgr.cleanupIfEmpty(); }
      if (block.fallbackAdded) viewer?.remove?.(textId);
      else redraw();
      for (const r of [block.uniBuf, block.glyphBuf, block.customTex]) {
        try { r?.destroy(); } catch { /* gone with device */ }
      }
      block.uniBuf = block.glyphBuf = block.customTex = block.customView = block.bg = null;
    },
  };

  block.handle = handle;
  if (mgr) mgr.blocks.set(textId, block);
  rebuild();
  return handle;
}

export const addText = createMsdfText;
