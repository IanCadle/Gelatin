// What a texture setting points at: an address, bytes, pixels, compressed KTX2 blocks, an image element or a GPU texture.
// Kept apart from the baker so a page without WebGPU or textures never downloads baker shaders.
import { warnOnce } from '../core/index.mjs';

const isVid = (v) => (typeof HTMLVideoElement !== 'undefined' && v instanceof HTMLVideoElement) || (typeof VideoFrame !== 'undefined' && v instanceof VideoFrame);
const isDrawable = (v) => (typeof ImageBitmap !== 'undefined' && v instanceof ImageBitmap) || (typeof HTMLImageElement !== 'undefined' && v instanceof HTMLImageElement) || (typeof HTMLCanvasElement !== 'undefined' && v instanceof HTMLCanvasElement) || (typeof OffscreenCanvas !== 'undefined' && v instanceof OffscreenCanvas) || isVid(v);
const isGpuTex = (v) => Boolean(v && typeof v === 'object' && typeof v.createView === 'function' && typeof v.width === 'number' && typeof v.height === 'number');
const toU8 = (v) => {
  if (v instanceof Uint8Array) return v;
  if (v instanceof ArrayBuffer || Array.isArray(v)) return new Uint8Array(v);
  return ArrayBuffer.isView(v) && !(v.BYTES_PER_ELEMENT > 1) ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : null;
};
/** Width and height of the picture itself: video/VideoFrame/<img> intrinsic dimensions over CSS box size. */
export const pictureSize = (p) => [(p.videoWidth ?? p.displayWidth ?? p.codedWidth ?? p.naturalWidth ?? p.width) | 0, (p.videoHeight ?? p.displayHeight ?? p.codedHeight ?? p.naturalHeight ?? p.height) | 0];

export function sniffImageDimensions(bytes) {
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

const KTX2_MIN_HEADER = 80;
const KTX2 = 'a KTX2 picture needs a complete .ktx2 file (>= 80 bytes) or loadGLB(file, { ktx2Transcoder })';

/**
 * The picture behind a material's texture slot, in one form for every renderer: pixels (`rgba`), native compressed blocks
 * (`compressed` + `gpuFormat` + `mipLevels`), standalone `.ktx2` (`isKtx2`), a `bitmap` to copy, a `gpuTexture`, or a file (`bytes` or `url`).
 */
export function resolveExternalTexSource(ref, scene, refuse = (why) => warnOnce(`A material's texture is left out: ${why}.`)) {
  const no = (why) => { refuse(why); return null; };
  const source = (key, parts) => ({ bitmap: null, rgba: null, bytes: null, gpuTexture: null, url: null, compressed: false, isKtx2: false, gpuFormat: null, mipLevels: null, width: 0, height: 0, key, ...parts });
  const listed = (entry, name) => (entry && entry !== ref ? resolveExternalTexSource(entry, scene, refuse) : no(`the scene has no ${name}`));
  const textureAt = (i) => listed(scene?.textures?.[i] ?? scene?.images?.[i], `texture ${i}`);
  const web = (url) => {
    if (!url) return no('its URL is empty');
    const isKtx2 = /\.ktx2(?:[?#]|$)/i.test(url);
    return source(`url:${url}`, { url, isKtx2, ...(isKtx2 ? { mimeType: 'image/ktx2' } : null) });
  };
  const drawn = (bitmap) => {
    const [width, height] = pictureSize(bitmap), vid = isVid(bitmap);
    // An <img> or <video> may have 0x0 size until metadata/decode completes.
    return width > 0 && height > 0 || typeof bitmap.decode === 'function' || vid ? source(bitmap, { bitmap, width, height, ...(vid ? { isVideo: true, dynamic: true } : null) }) : no('the picture is 0 pixels wide or high, or was closed');
  };
  const file = (data, type) => {
    if (data instanceof Blob) {
      const ktx = type === 'image/ktx2' || data.type === 'image/ktx2' || /\.ktx2$/i.test(data.name);
      if (ktx) return data.size >= KTX2_MIN_HEADER ? source(data, { bytes: data, mimeType: 'image/ktx2', isKtx2: true }) : no(KTX2);
      return source(data, { bytes: data, mimeType: type ?? (data.type || 'image/png') });
    }
    const bytes = toU8(data), { width, height, isKtx2 } = sniffImageDimensions(bytes);
    if (!bytes?.length) return no('its bytes are not those of a file: give a Blob, an ArrayBuffer or a Uint8Array');
    if (isKtx2 || type === 'image/ktx2') {
      return bytes.length >= KTX2_MIN_HEADER && width > 0 && height > 0
        ? source(data, { bytes, mimeType: 'image/ktx2', isKtx2: true, width, height })
        : no(KTX2);
    }
    return source(data, { bytes, mimeType: type ?? 'image/png', width, height });
  };

  if (typeof ref === 'number') return textureAt(ref);
  if (typeof ref === 'string' || ref instanceof URL) return web(String(ref).trim());
  if (!ref || typeof ref !== 'object') return no(`${ref} is not a picture`);
  if (isDrawable(ref)) return drawn(ref);
  if (isGpuTex(ref)) return source(ref, { gpuTexture: ref, width: ref.width, height: ref.height });
  if (ref instanceof ArrayBuffer || ArrayBuffer.isView(ref) || ref instanceof Blob) return file(ref);

  const pixels = ref.rgba ?? (ref.width > 0 && ref.height > 0 ? ref.data : null), bytes = ref.bytes ?? ref.data, url = ref.url ?? ref.uri;
  const found = () => {
    if (isGpuTex(ref.texture)) return source(ref.texture, { gpuTexture: ref.texture, width: ref.texture.width, height: ref.texture.height });
    // Policy R1 native block-compressed KTX2 passthrough (optional rgba baseline fallback attached when available).
    if (ref.compressed && ref.gpuFormat && Array.isArray(ref.mipLevels) && ref.mipLevels.length > 0 && ref.width > 0 && ref.height > 0) {
      const rgba = pixels ? toU8(pixels) : null;
      return source(ref.mipLevels[0]?.data ?? ref.mipLevels[0] ?? ref, {
        compressed: true, gpuFormat: String(ref.gpuFormat), mipLevels: ref.mipLevels,
        rgba, width: ref.width | 0, height: ref.height | 0,
      });
    }
    if (pixels) {
      const rgba = toU8(pixels), width = ref.width | 0, height = ref.height | 0, needs = width * height * 4;
      if (!rgba) return no('its pixels are not bytes: give a Uint8Array with red, green, blue and alpha from 0 to 255');
      if (!(width > 0 && height > 0)) return no('its pixels need a width and a height');
      return rgba.length < needs ? no(`${width} x ${height} pixels need ${needs} bytes, and it has ${rgba.length}`) : source(pixels, { rgba, width, height });
    }
    if (bytes) return file(bytes, ref.mimeType);
    if (ref.bitmap) return drawn(ref.bitmap);
    if (ref.source && ref.source !== ref) return resolveExternalTexSource(ref.source, scene, refuse);
    if (ref.image || ref.ktx2) return resolveExternalTexSource(ref.image ?? ref.ktx2, scene, refuse);
    if (url) return web(String(url).trim());
    if (typeof ref.index === 'number') return textureAt(ref.index);
    if (typeof ref.imageIndex === 'number') return listed(scene?.images?.[ref.imageIndex], `image ${ref.imageIndex}`);
    return no('it is not a picture: give a URL, a File or Blob, the bytes of a file, { rgba, width, height }, an image, a canvas or a texture');
  };
  const picture = found();
  if (picture) {
    if (ref.srgb !== undefined) picture.srgb = ref.srgb;
    if (ref.dynamic) picture.dynamic = true;
    if (ref.flipY) picture.flipY = true;
  }
  return picture;
}
