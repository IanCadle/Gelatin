// What a texture setting points at: an address, bytes, pixels, an image element or a GPU texture. It is apart from the baker, whose
// shaders a page without WebGPU should not download.
const isDrawable = (v) => (typeof ImageBitmap !== 'undefined' && v instanceof ImageBitmap) || (typeof HTMLImageElement !== 'undefined' && v instanceof HTMLImageElement) || (typeof HTMLCanvasElement !== 'undefined' && v instanceof HTMLCanvasElement) || (typeof OffscreenCanvas !== 'undefined' && v instanceof OffscreenCanvas);
const isGpuTex = (v) => Boolean(v && typeof v === 'object' && typeof v.createView === 'function' && typeof v.width === 'number' && typeof v.height === 'number');
const toU8 = (v) => (v instanceof Uint8Array ? v : v instanceof ArrayBuffer ? new Uint8Array(v) : ArrayBuffer.isView(v) ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : null);

function sniffImageDimensions(bytes) {
  const u = toU8(bytes);
  if (!u || u.length < 12) return { width: 0, height: 0, isKtx2: false };
  // KTX2 magic: AB 4B 54 58 20 32 30 BB 0D 0A 1A 0A
  if (u[0] === 0xab && u[1] === 0x4b && u[2] === 0x54 && u[3] === 0x58 && u[4] === 0x20 && u[5] === 0x32) {
    const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
    return { width: u.length >= 28 ? dv.getUint32(20, true) : 0, height: u.length >= 28 ? dv.getUint32(24, true) : 0, isKtx2: true };
  }
  // PNG: 89 50 4E 47 0D 0A 1A 0A ... IHDR width @ 16, height @ 20 (big endian)
  if (u[0] === 0x89 && u[1] === 0x50 && u[2] === 0x4e && u[3] === 0x47 && u.length >= 24) {
    const dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
    return { width: dv.getUint32(16, false), height: dv.getUint32(20, false), isKtx2: false };
  }
  // JPEG: FF D8
  if (u[0] === 0xff && u[1] === 0xd8) {
    let i = 2;
    while (i + 9 < u.length) {
      if (u[i] !== 0xff) break;
      const m = u[i + 1];
      if (m === 0xd9 || m === 0xda) break;
      const len = (u[i + 2] << 8) | u[i + 3];
      if (len < 2) break;
      if ((m >= 0xc0 && m <= 0xc3) || (m >= 0xc5 && m <= 0xc7) || (m >= 0xc9 && m <= 0xcb)) {
        return { height: (u[i + 5] << 8) | u[i + 6], width: (u[i + 7] << 8) | u[i + 8], isKtx2: false };
      }
      i += 2 + len;
    }
  }
  // WebP: RIFF....WEBP
  if (u[0] === 0x52 && u[1] === 0x49 && u[2] === 0x46 && u[3] === 0x46 && u[8] === 0x57 && u[9] === 0x45 && u[10] === 0x42 && u[11] === 0x50 && u.length >= 30) {
    if (u[12] === 0x56 && u[13] === 0x50 && u[14] === 0x38) {
      if (u[15] === 0x20) return { width: ((u[26] | (u[27] << 8)) & 0x3fff), height: ((u[28] | (u[29] << 8)) & 0x3fff), isKtx2: false };
      if (u[15] === 0x4c) { const b = u[21] | (u[22] << 8) | (u[23] << 16) | (u[24] << 24); return { width: (b & 0x3fff) + 1, height: ((b >> 14) & 0x3fff) + 1, isKtx2: false }; }
      if (u[15] === 0x58) return { width: (u[24] | (u[25] << 8) | (u[26] << 16)) + 1, height: (u[27] | (u[28] << 8) | (u[29] << 16)) + 1, isKtx2: false };
    }
  }
  return { width: 0, height: 0, isKtx2: false };
}

function mergeTexMeta(base, ref) {
  if (!base || !ref || typeof ref !== 'object') return base;
  const out = { ...base };
  if (ref.scale !== undefined) out.scale = ref.scale;
  if (ref.strength !== undefined) out.strength = ref.strength;
  if (ref.srgb !== undefined) out.srgb = ref.srgb;
  if (ref.texCoord !== undefined) out.texCoord = ref.texCoord;
  const wS = ref.wrapS ?? ref.sampler?.wrapS;
  const wT = ref.wrapT ?? ref.sampler?.wrapT;
  if (wS !== undefined && out.wrapS === undefined) out.wrapS = wS;
  if (wT !== undefined && out.wrapT === undefined) out.wrapT = wT;
  return out;
}

export function resolveExternalTexSource(ref, scene) {
  if (ref == null) return null;
  if (typeof ref === 'number') { const s = scene?.textures?.[ref] ?? scene?.images?.[ref]; return s ? resolveExternalTexSource(s, scene) : null; }
  if (typeof ref === 'string') {
    const url = ref.trim();
    return url ? { url, bitmap: null, rgba: null, bytes: null, gpuTexture: null, width: 0, height: 0, key: `url:${url}` } : null;
  }
  if (typeof ref !== 'object') return null;
  if (isDrawable(ref)) {
    const w = (ref.width || ref.naturalWidth || 0) | 0, h = (ref.height || ref.naturalHeight || 0) | 0;
    return { bitmap: ref, rgba: null, bytes: null, gpuTexture: null, url: null, width: w, height: h, key: ref };
  }
  if (isGpuTex(ref)) {
    return { gpuTexture: ref, bitmap: null, rgba: null, bytes: null, url: null, width: ref.width | 0, height: ref.height | 0, key: ref };
  }
  if (ref instanceof ArrayBuffer || ArrayBuffer.isView(ref)) {
    const bytes = toU8(ref);
    const sn = sniffImageDimensions(bytes);
    return { bytes, bitmap: null, rgba: null, gpuTexture: null, url: null, mimeType: 'image/png', width: sn.width, height: sn.height, isKtx2: sn.isKtx2, key: ref };
  }

  if (ref.texture && isGpuTex(ref.texture)) {
    return mergeTexMeta({ gpuTexture: ref.texture, bitmap: null, rgba: null, bytes: null, url: null, width: ref.texture.width | 0, height: ref.texture.height | 0, key: ref.texture }, ref);
  }

  const raw = ref.rgba || ref.bytes || ref.bitmap || ref.image || ref.data || ref.url || ref.uri;
  if (!raw && typeof ref.index === 'number') {
    const e = scene?.textures?.[ref.index] ?? scene?.images?.[ref.index];
    const r = e && e !== ref ? resolveExternalTexSource(e, scene) : null;
    return r ? mergeTexMeta(r, ref) : null;
  }
  if (!raw && typeof ref.imageIndex === 'number') {
    const im = scene?.images?.[ref.imageIndex];
    const r = im && im !== ref ? resolveExternalTexSource(im, scene) : null;
    return r ? mergeTexMeta(r, ref) : null;
  }
  if (ref.image && !ref.rgba && !ref.bytes && !ref.bitmap) {
    const r = resolveExternalTexSource(ref.image, scene);
    return r ? mergeTexMeta(r, ref) : null;
  }

  const rgba = ref.rgba ?? (ref.data && ref.width > 0 && ref.height > 0 ? ref.data : null);
  const rawBytes = ref.bytes ?? (!rgba && ref.data ? ref.data : null);
  const bytes = rawBytes ? toU8(rawBytes) : null;
  const url = typeof ref.url === 'string' ? ref.url.trim() : (typeof ref.uri === 'string' ? ref.uri.trim() : null);

  if (rgba || bytes || ref.bitmap || url) {
    const sn = bytes && !(ref.width > 0 && ref.height > 0) ? sniffImageDimensions(bytes) : { width: 0, height: 0, isKtx2: false };
    const bm = ref.bitmap ?? null;
    const w = (ref.width || (bm ? (bm.width || bm.naturalWidth || 0) : 0) || sn.width || 0) | 0;
    const h = (ref.height || (bm ? (bm.height || bm.naturalHeight || 0) : 0) || sn.height || 0) | 0;
    const key = bm ?? rgba ?? rawBytes ?? (url ? `url:${url}` : ref);
    return mergeTexMeta({
      bitmap: bm, rgba, bytes, gpuTexture: null, url: url || null,
      mimeType: ref.mimeType ?? 'image/png', width: w, height: h,
      isKtx2: sn.isKtx2 || ref.mimeType === 'image/ktx2', key,
    }, ref);
  }
  return null;
}
