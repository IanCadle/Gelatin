// @gelatin/engine/gpu/vram-ledger — Exact WebGPU device-level allocation ledger.
// Wraps `device.createTexture` / `device.createBuffer` and each resource's `.destroy()`
// so Gelatin core, custom passes, meshlets, and world subsystems are all accounted for honestly.

const LEDGER_SYM = Symbol.for('gelatin.gpuVramLedger');

const BYTES_PER_PIXEL = {
  r8unorm: 1, r8snorm: 1, r8uint: 1, r8sint: 1, stencil8: 1,
  r16uint: 2, r16sint: 2, r16float: 2, rg8unorm: 2, rg8snorm: 2, rg8uint: 2, rg8sint: 2, depth16unorm: 2,
  r32uint: 4, r32sint: 4, r32float: 4, rg16uint: 4, rg16sint: 4, rg16float: 4,
  rgba8unorm: 4, 'rgba8unorm-srgb': 4, rgba8snorm: 4, rgba8uint: 4, rgba8sint: 4,
  bgra8unorm: 4, 'bgra8unorm-srgb': 4, rgb9e5ufloat: 4, rgb10a2uint: 4, rgb10a2unorm: 4, rg11b10ufloat: 4,
  depth24plus: 4, 'depth24plus-stencil8': 4, depth32float: 4,
  rg32uint: 8, rg32sint: 8, rg32float: 8, rgba16uint: 8, rgba16sint: 8, rgba16float: 8, 'depth32float-stencil8': 8,
  rgba32uint: 16, rgba32sint: 16, rgba32float: 16,
};

function blockFormatInfo(fmt) {
  if (!fmt) return null;
  if (/^(bc1|bc4|etc2-rgb8|eac-r11)/.test(fmt)) return [4, 4, 8];
  if (/^(bc2|bc3|bc5|bc6h|bc7|etc2-rgba8|eac-rg11)/.test(fmt)) return [4, 4, 16];
  const astc = /^astc-(\d+)x(\d+)-/.exec(fmt);
  if (astc) return [Number(astc[1]), Number(astc[2]), 16];
  return null;
}

function normalizeExtent(size) {
  if (Array.isArray(size)) return [Math.max(1, size[0] | 0), Math.max(1, (size[1] ?? 1) | 0), Math.max(1, (size[2] ?? 1) | 0)];
  if (size && typeof size === 'object') return [Math.max(1, size.width | 0), Math.max(1, (size.height ?? 1) | 0), Math.max(1, (size.depthOrArrayLayers ?? 1) | 0)];
  return [1, 1, 1];
}

/** Exact minimum byte footprint of a `GPUTextureDescriptor` (format, mip chain, layers/3D depth, and MSAA samples). */
export function estimateTextureBytes(desc) {
  if (!desc) return 0;
  const [w0, h0, d0] = normalizeExtent(desc.size);
  const dim = desc.dimension ?? '2d';
  const mips = Math.max(1, desc.mipLevelCount ?? 1);
  const samples = Math.max(1, desc.sampleCount ?? 1);
  const fmt = desc.format ?? 'rgba8unorm';
  const block = blockFormatInfo(fmt);
  const bpp = BYTES_PER_PIXEL[fmt] ?? 4;
  let total = 0;
  for (let m = 0; m < mips; m++) {
    const w = Math.max(1, w0 >> m);
    const h = dim === '1d' ? 1 : Math.max(1, h0 >> m);
    const d = dim === '3d' ? Math.max(1, d0 >> m) : d0;
    if (block) {
      total += Math.ceil(w / block[0]) * Math.ceil(h / block[1]) * block[2] * d;
    } else {
      total += w * h * d * bpp * samples;
    }
  }
  return total;
}

/** Return the installed ledger handle on `device`, or `null` when not installed. */
export function getGpuVramLedger(device) {
  return device?.[LEDGER_SYM] ?? null;
}

/**
 * Idempotently install a device-level WebGPU allocation ledger on `device`.
 * Tracks every `createTexture` and `createBuffer` allocation and its `.destroy()` release.
 */
export function installGpuVramLedger(device) {
  if (!device || typeof device.createBuffer !== 'function' || typeof device.createTexture !== 'function') return null;
  if (device[LEDGER_SYM]) return device[LEDGER_SYM];

  const origCreateBuffer = device.createBuffer.bind(device);
  const origCreateTexture = device.createTexture.bind(device);
  const live = new Map();
  const external = new Map();
  let texturesBytes = 0, buffersBytes = 0, peakBytes = 0;
  let liveTextures = 0, liveBuffers = 0;
  let totalCreated = 0, totalDestroyed = 0;
  let version = 0, cachedVer = -1, cachedTopN = -1, cachedByLabel = null;
  let installed = true;

  const track = (res, entry) => {
    if (!res) return res;
    live.set(res, entry);
    totalCreated++;
    version++;
    if (entry.kind === 'texture') { texturesBytes += entry.bytes; liveTextures++; }
    else { buffersBytes += entry.bytes; liveBuffers++; }
    const total = texturesBytes + buffersBytes;
    if (total > peakBytes) peakBytes = total;

    if (typeof res.destroy === 'function') {
      const origDestroy = res.destroy.bind(res);
      res.destroy = () => {
        const rec = live.get(res);
        if (rec) {
          live.delete(res);
          totalDestroyed++;
          version++;
          if (rec.kind === 'texture') { texturesBytes = Math.max(0, texturesBytes - rec.bytes); liveTextures = Math.max(0, liveTextures - 1); }
          else { buffersBytes = Math.max(0, buffersBytes - rec.bytes); liveBuffers = Math.max(0, liveBuffers - 1); }
        }
        return origDestroy();
      };
    }
    return res;
  };

  device.createBuffer = (desc) => {
    const buf = origCreateBuffer(desc);
    const bytes = Math.max(0, Number(buf?.size ?? desc?.size ?? 0));
    return track(buf, { kind: 'buffer', label: desc?.label || 'unnamed-buffer', bytes });
  };

  device.createTexture = (desc) => {
    const tex = origCreateTexture(desc);
    const bytes = estimateTextureBytes(desc);
    return track(tex, {
      kind: 'texture',
      label: desc?.label || 'unnamed-texture',
      bytes,
      format: desc?.format ?? 'rgba8unorm',
    });
  };

  const toMB = (b) => Number((b / 1048576).toFixed(3));
  const ledger = {
    snapshot(topN = 20) {
      const limit = Math.max(1, topN | 0);
      if (version !== cachedVer || limit !== cachedTopN || !cachedByLabel) {
        const grouped = new Map();
        const addGroup = (rec) => {
          const key = `${rec.kind}:${rec.label}`;
          let g = grouped.get(key);
          if (!g) { g = { label: rec.label, kind: rec.kind, count: 0, bytes: 0 }; grouped.set(key, g); }
          g.count++; g.bytes += rec.bytes;
        };
        for (const rec of live.values()) addGroup(rec);
        for (const rec of external.values()) addGroup(rec);
        cachedByLabel = [...grouped.values()]
          .sort((a, b) => b.bytes - a.bytes)
          .slice(0, limit)
          .map((g) => ({ ...g, mb: toMB(g.bytes) }));
        cachedVer = version;
        cachedTopN = limit;
      }
      const liveBytes = texturesBytes + buffersBytes;
      return {
        liveBytes,
        peakBytes,
        texturesBytes,
        buffersBytes,
        liveMB: toMB(liveBytes),
        peakMB: toMB(peakBytes),
        texturesMB: toMB(texturesBytes),
        buffersMB: toMB(buffersBytes),
        liveTextures,
        liveBuffers,
        totalCreated,
        totalDestroyed,
        byLabel: cachedByLabel.map((g) => ({ ...g })),
      };
    },
    trackExternal(key, label, bytes, kind = 'buffer') {
      if (key == null) return;
      const k = String(key);
      const nextKind = kind === 'texture' ? 'texture' : 'buffer';
      const nextBytes = Math.max(0, Number(bytes) || 0);
      const prev = external.get(k);
      if (prev) {
        if (prev.kind === 'texture') { texturesBytes = Math.max(0, texturesBytes - prev.bytes); liveTextures = Math.max(0, liveTextures - 1); }
        else { buffersBytes = Math.max(0, buffersBytes - prev.bytes); liveBuffers = Math.max(0, liveBuffers - 1); }
      } else {
        totalCreated++;
      }
      external.set(k, { kind: nextKind, label: String(label || 'external'), bytes: nextBytes });
      if (nextKind === 'texture') { texturesBytes += nextBytes; liveTextures++; }
      else { buffersBytes += nextBytes; liveBuffers++; }
      const total = texturesBytes + buffersBytes;
      if (total > peakBytes) peakBytes = total;
      version++;
    },
    untrackExternal(key) {
      if (key == null) return false;
      const k = String(key);
      const prev = external.get(k);
      if (!prev) return false;
      external.delete(k);
      totalDestroyed++;
      if (prev.kind === 'texture') { texturesBytes = Math.max(0, texturesBytes - prev.bytes); liveTextures = Math.max(0, liveTextures - 1); }
      else { buffersBytes = Math.max(0, buffersBytes - prev.bytes); liveBuffers = Math.max(0, liveBuffers - 1); }
      version++;
      return true;
    },
    resetPeak() { peakBytes = texturesBytes + buffersBytes; },
    uninstall() {
      if (!installed) return;
      installed = false;
      device.createBuffer = origCreateBuffer;
      device.createTexture = origCreateTexture;
      delete device[LEDGER_SYM];
    },
  };

  device[LEDGER_SYM] = ledger;
  return ledger;
}
