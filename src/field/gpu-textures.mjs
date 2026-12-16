// @gelatin/engine/compute — Zero-stall async GPU->CPU readback ring & full-mip 2D/3D/Cube/BC GPU texture uploader.
// Baseline WebGPU 1.0 compliant; zero top-level side effects (tree-shakeable, SSR-safe).

const FORMAT_INFO = /* @__PURE__ */ Object.freeze({
  r8unorm: { bw: 1, bh: 1, bpb: 1, compressed: false, feature: null },
  rg8unorm: { bw: 1, bh: 1, bpb: 2, compressed: false, feature: null },
  rgba8unorm: { bw: 1, bh: 1, bpb: 4, compressed: false, feature: null },
  'rgba8unorm-srgb': { bw: 1, bh: 1, bpb: 4, compressed: false, feature: null },
  rgba16float: { bw: 1, bh: 1, bpb: 8, compressed: false, feature: null },
  rg16float: { bw: 1, bh: 1, bpb: 4, compressed: false, feature: null },
  r32float: { bw: 1, bh: 1, bpb: 4, compressed: false, feature: null },
  rg32float: { bw: 1, bh: 1, bpb: 8, compressed: false, feature: null },
  rgba32float: { bw: 1, bh: 1, bpb: 16, compressed: false, feature: null },
  r16float: { bw: 1, bh: 1, bpb: 2, compressed: false, feature: null },
  'bc1-rgba-unorm': { bw: 4, bh: 4, bpb: 8, compressed: true, feature: 'texture-compression-bc' },
  'bc1-rgba-unorm-srgb': { bw: 4, bh: 4, bpb: 8, compressed: true, feature: 'texture-compression-bc' },
  'bc3-rgba-unorm': { bw: 4, bh: 4, bpb: 16, compressed: true, feature: 'texture-compression-bc' },
  'bc3-rgba-unorm-srgb': { bw: 4, bh: 4, bpb: 16, compressed: true, feature: 'texture-compression-bc' },
  'bc4-r-unorm': { bw: 4, bh: 4, bpb: 8, compressed: true, feature: 'texture-compression-bc' },
  'bc5-rg-unorm': { bw: 4, bh: 4, bpb: 16, compressed: true, feature: 'texture-compression-bc' },
  'bc6h-rgb-ufloat': { bw: 4, bh: 4, bpb: 16, compressed: true, feature: 'texture-compression-bc' },
  'bc7-rgba-unorm': { bw: 4, bh: 4, bpb: 16, compressed: true, feature: 'texture-compression-bc' },
  'bc7-rgba-unorm-srgb': { bw: 4, bh: 4, bpb: 16, compressed: true, feature: 'texture-compression-bc' },
});

function align4(n) {
  return Math.max(4, (Math.ceil(n) + 3) & ~3);
}

function asByteView(raw) {
  if (raw instanceof Uint8Array) return raw;
  if (ArrayBuffer.isView(raw)) return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  if (raw instanceof ArrayBuffer) return new Uint8Array(raw);
  return null;
}

/**
 * Create a zero-stall multi-slot GPU->CPU staging buffer ring (`MAP_READ | COPY_DST`).
 *
 * Frame loop usage:
 * 1. Call `ring.encodeCopy(encoder, srcBuffer, srcOffset, size)` before `encoder.finish()`.
 *    If all staging slots are busy mapping, this is a zero-stall no-op returning `false`.
 * 2. Call `ring.onSubmitted()` immediately after `device.queue.submit([...])` to trigger
 *    non-blocking `mapAsync(GPUMapMode.READ)` and copy into the persistent CPU snapshot.
 * 3. Read the most recent resolved snapshot anytime via `ring.latest()` or `ring.latestFloat32()`.
 */
export function createReadbackRing(device, byteSize, opts = {}) {
  if (!device || typeof device.createBuffer !== 'function') {
    throw new TypeError('createReadbackRing: a valid WebGPU GPUDevice is required');
  }
  const requestedBytes = Math.floor(Number(byteSize));
  if (!Number.isFinite(requestedBytes) || requestedBytes <= 0) {
    throw new RangeError(`createReadbackRing: byteSize must be a positive integer (got ${byteSize})`);
  }

  const slotCount = Math.max(1, Math.floor(opts?.slots ?? 3));
  const label = opts?.label ? String(opts.label) : null;
  const alignedBytes = align4(requestedBytes);
  const usage = (globalThis.GPUBufferUsage?.MAP_READ ?? 1) | (globalThis.GPUBufferUsage?.COPY_DST ?? 8);
  const mapReadMode = globalThis.GPUMapMode?.READ ?? 1;

  const slots = new Array(slotCount);
  for (let i = 0; i < slotCount; i++) {
    const desc = { size: alignedBytes, usage };
    if (label) desc.label = `${label}[${i}]`;
    slots[i] = {
      buffer: device.createBuffer(desc),
      state: 'free', // 'free' | 'copied' | 'mapping' | 'disposed'
      copySize: 0,
      gpuCopySize: 0,
      copyFrame: 0,
    };
  }

  const snapshot = new Uint8Array(requestedBytes);
  const f32View = new Float32Array(snapshot.buffer, snapshot.byteOffset, snapshot.byteLength >> 2);
  let nextSlot = 0;
  let encodeSeq = 0;
  let generation = 0;
  let latestFrame = 0;
  let isDisposed = false;

  function encodeCopy(encoder, srcBuffer, srcOffset = 0, size = requestedBytes) {
    if (isDisposed || !encoder || !srcBuffer) return false;
    const req = Math.min(requestedBytes, Math.max(0, Math.floor(size ?? requestedBytes)));
    if (req <= 0) return false;

    let chosenIdx = -1;
    for (let i = 0; i < slotCount; i++) {
      const idx = (nextSlot + i) % slotCount;
      if (slots[idx].state === 'free') {
        chosenIdx = idx;
        break;
      }
    }
    if (chosenIdx < 0) return false;

    const slot = slots[chosenIdx];
    const gpuSize = Math.min(alignedBytes, align4(req));
    encoder.copyBufferToBuffer(srcBuffer, srcOffset, slot.buffer, 0, gpuSize);
    slot.state = 'copied';
    slot.copySize = req;
    slot.gpuCopySize = gpuSize;
    slot.copyFrame = ++encodeSeq;
    nextSlot = (chosenIdx + 1) % slotCount;
    return true;
  }

  function onSubmitted() {
    if (isDisposed) return Promise.resolve(false);
    const pending = [];
    for (let i = 0; i < slotCount; i++) {
      if (slots[i].state === 'copied') pending.push(slots[i]);
    }
    if (pending.length === 0) return Promise.resolve(false);
    pending.sort((a, b) => a.copyFrame - b.copyFrame);

    const tasks = pending.map((slot) => {
      slot.state = 'mapping';
      const reqSize = slot.copySize;
      const gpuSize = slot.gpuCopySize;
      const frame = slot.copyFrame;

      let mapPromise;
      try {
        mapPromise = slot.buffer.mapAsync(mapReadMode);
      } catch {
        // Buffer already destroyed or device lost before mapAsync could be queued
        slot.state = isDisposed ? 'disposed' : 'free';
        return Promise.resolve(false);
      }

      return Promise.resolve(mapPromise).then(
        () => {
          if (isDisposed) {
            try { slot.buffer.unmap(); } catch { /* buffer already destroyed on dispose */ }
            slot.state = 'disposed';
            return false;
          }
          let updated = false;
          try {
            const range = slot.buffer.getMappedRange(0, gpuSize);
            if (frame >= latestFrame) {
              const srcBytes = new Uint8Array(range, 0, Math.min(reqSize, range.byteLength));
              snapshot.set(srcBytes, 0);
              generation++;
              latestFrame = frame;
              updated = true;
            }
          } finally {
            try { slot.buffer.unmap(); } catch { /* buffer already unmapped or destroyed */ }
            slot.state = isDisposed ? 'disposed' : 'free';
          }
          return updated;
        },
        () => {
          try { slot.buffer.unmap(); } catch { /* mapAsync rejected before mapping completed */ }
          slot.state = isDisposed ? 'disposed' : 'free';
          return false;
        },
      );
    });

    return Promise.all(tasks).then((results) => results.some(Boolean));
  }

  function latest() {
    return { bytes: snapshot, generation, frame: latestFrame };
  }

  function latestFloat32() {
    return f32View;
  }

  function dispose() {
    if (isDisposed) return;
    isDisposed = true;
    for (let i = 0; i < slotCount; i++) {
      slots[i].state = 'disposed';
      try { slots[i].buffer.destroy(); } catch { /* staging buffer already destroyed */ }
    }
  }

  return {
    get byteSize() { return requestedBytes; },
    get alignedByteSize() { return alignedBytes; },
    get slotCount() { return slotCount; },
    get pending() {
      let n = 0;
      for (let i = 0; i < slotCount; i++) {
        if (slots[i].state === 'copied' || slots[i].state === 'mapping') n++;
      }
      return n;
    },
    get disposed() { return isDisposed; },
    encodeCopy,
    onSubmitted,
    latest,
    latestFloat32,
    dispose,
  };
}

function validateMipByteCount(byteLength, byteOffset, bytesPerRow, rowsPerImage, blocksX, blocksY, bpb, depth, format, mipLevel) {
  const available = byteLength - byteOffset;
  const minBytes = depth <= 0 || blocksY <= 0
    ? 0
    : (depth - 1) * bytesPerRow * rowsPerImage + (blocksY - 1) * bytesPerRow + blocksX * bpb;
  if (available < minBytes) {
    throw new RangeError(
      `uploadTexture: mip ${mipLevel} (${format}) data too small: need at least ${minBytes} bytes, got ${available}`,
    );
  }
}

/**
 * Upload a full-mip 2D, 3D, or Cube WebGPU texture (uncompressed HDR/LDR or BC1-BC7 compressed)
 * with exact 4x4 block-aligned `bytesPerRow`, `rowsPerImage`, and block-rounded copy extents.
 */
export function uploadTexture(device, desc) {
  if (!device || typeof device.createTexture !== 'function' || !device.queue) {
    throw new TypeError('uploadTexture: a valid WebGPU GPUDevice is required');
  }
  if (!desc || typeof desc !== 'object') {
    throw new TypeError('uploadTexture: texture descriptor object is required');
  }

  const format = desc.format ?? 'rgba8unorm';
  const info = FORMAT_INFO[format];
  if (!info) {
    throw new TypeError(`uploadTexture: unsupported texture format "${format}"`);
  }
  if (desc.checkFeatures && info.feature && !device.features?.has?.(info.feature)) {
    throw new Error(`uploadTexture: format "${format}" requires device feature "${info.feature}"`);
  }

  const dimension = desc.dimension ?? '2d';
  if (dimension !== '2d' && dimension !== '2d-array' && dimension !== '3d' && dimension !== 'cube') {
    throw new TypeError(`uploadTexture: unsupported dimension "${dimension}" (expected '2d', '2d-array', '3d', or 'cube')`);
  }

  const rawWidth = Math.floor(Number(desc.width));
  const rawHeight = Math.floor(Number(desc.height));
  if (!Number.isFinite(rawWidth) || rawWidth <= 0 || !Number.isFinite(rawHeight) || rawHeight <= 0) {
    throw new RangeError(`uploadTexture: width and height must be positive integers (got ${desc.width}x${desc.height})`);
  }

  const gpuDimension = dimension === '3d' ? '3d' : '2d';
  const defaultLayers = dimension === 'cube' ? 6 : 1;
  const depthOrArrayLayers = Math.floor(Number(desc.depthOrArrayLayers ?? desc.depth ?? defaultLayers));
  if (!Number.isFinite(depthOrArrayLayers) || depthOrArrayLayers <= 0) {
    throw new RangeError(`uploadTexture: depthOrArrayLayers must be a positive integer (got ${depthOrArrayLayers})`);
  }
  if (dimension === 'cube' && depthOrArrayLayers % 6 !== 0) {
    throw new RangeError(`uploadTexture: cube dimension requires depthOrArrayLayers to be a multiple of 6 (got ${depthOrArrayLayers})`);
  }

  // WebGPU requires block-compressed base texture extents to be multiples of the block size (4x4).
  const texW = info.compressed ? Math.max(info.bw, Math.ceil(rawWidth / info.bw) * info.bw) : rawWidth;
  const texH = info.compressed ? Math.max(info.bh, Math.ceil(rawHeight / info.bh) * info.bh) : rawHeight;

  let mips = null;
  if (Array.isArray(desc.mipLevels)) {
    if (desc.mipLevels.length === 0 && !desc.mipLevelCount) {
      throw new TypeError('uploadTexture: mipLevels array must not be empty');
    }
    mips = desc.mipLevels;
  } else if (desc.data !== undefined || desc.faces !== undefined) {
    mips = [{
      data: desc.data,
      faces: desc.faces,
      width: rawWidth,
      height: rawHeight,
      depthOrArrayLayers,
      bytesPerRow: desc.bytesPerRow,
      rowsPerImage: desc.rowsPerImage,
      offset: desc.offset,
    }];
  }

  const maxExtent = Math.max(texW, texH, gpuDimension === '3d' ? depthOrArrayLayers : 1);
  const maxPossibleMips = Math.floor(Math.log2(maxExtent)) + 1;
  const requestedMips = desc.mipLevelCount ?? (mips ? mips.length : 1);
  const mipLevelCount = Math.max(1, Math.min(maxPossibleMips, Math.floor(requestedMips)));
  if (mips && mips.length > maxPossibleMips) {
    throw new RangeError(`uploadTexture: ${mips.length} mipLevels exceed max ${maxPossibleMips} for ${texW}x${texH}x${depthOrArrayLayers}`);
  }

  const TEX_BINDING = globalThis.GPUTextureUsage?.TEXTURE_BINDING ?? 4;
  const COPY_DST = globalThis.GPUTextureUsage?.COPY_DST ?? 2;
  const hasUploadData = Boolean(mips && mips.length > 0);
  const usage = desc.usage !== undefined
    ? (hasUploadData ? (desc.usage | COPY_DST) : desc.usage)
    : (TEX_BINDING | COPY_DST);

  const texDesc = {
    size: [texW, texH, depthOrArrayLayers],
    mipLevelCount,
    dimension: gpuDimension,
    format,
    usage,
  };
  if (desc.label) texDesc.label = String(desc.label);
  const texture = device.createTexture(texDesc);

  if (mips) {
    for (let m = 0; m < mips.length; m++) {
      const entry = mips[m];
      if (entry == null) continue;

      const defaultW = Math.max(1, texW >> m);
      const defaultH = Math.max(1, texH >> m);
      const defaultD = gpuDimension === '3d' ? Math.max(1, depthOrArrayLayers >> m) : depthOrArrayLayers;

      const isObj = !ArrayBuffer.isView(entry) && !(entry instanceof ArrayBuffer) && !Array.isArray(entry);
      const mipW = Math.max(1, Math.floor((isObj && entry.width) ? entry.width : defaultW));
      const mipH = Math.max(1, Math.floor((isObj && entry.height) ? entry.height : defaultH));
      const mipD = Math.max(1, Math.floor((isObj && (entry.depthOrArrayLayers ?? entry.depth)) ? (entry.depthOrArrayLayers ?? entry.depth) : defaultD));

      const blocksX = Math.max(1, Math.ceil(mipW / info.bw));
      const blocksY = Math.max(1, Math.ceil(mipH / info.bh));
      const copyW = info.compressed ? blocksX * info.bw : mipW;
      const copyH = info.compressed ? blocksY * info.bh : mipH;
      const bytesPerRow = (isObj && entry.bytesPerRow != null) ? entry.bytesPerRow : blocksX * info.bpb;
      const rowsPerImage = (isObj && entry.rowsPerImage != null) ? entry.rowsPerImage : blocksY;

      const slices = Array.isArray(entry) ? entry : (isObj && Array.isArray(entry.faces) ? entry.faces : null);
      if (slices) {
        if (slices.length !== mipD) {
          throw new RangeError(`uploadTexture: mip ${m} expected ${mipD} faces/slices, got ${slices.length}`);
        }
        for (let z = 0; z < slices.length; z++) {
          const view = asByteView(slices[z]);
          if (!view) throw new TypeError(`uploadTexture: mip ${m} slice ${z} must be an ArrayBufferView or ArrayBuffer`);
          validateMipByteCount(view.byteLength, 0, bytesPerRow, rowsPerImage, blocksX, blocksY, info.bpb, 1, format, m);
          device.queue.writeTexture(
            { texture, mipLevel: m, origin: [0, 0, z] },
            view,
            { offset: 0, bytesPerRow, rowsPerImage },
            [copyW, copyH, 1],
          );
        }
      } else {
        const raw = isObj ? entry.data : entry;
        const view = asByteView(raw);
        if (!view) throw new TypeError(`uploadTexture: mip ${m} data must be an ArrayBufferView or ArrayBuffer`);
        const byteOffset = Math.max(0, Math.floor((isObj && entry.offset) ? entry.offset : 0));
        validateMipByteCount(view.byteLength, byteOffset, bytesPerRow, rowsPerImage, blocksX, blocksY, info.bpb, mipD, format, m);
        device.queue.writeTexture(
          { texture, mipLevel: m, origin: [0, 0, 0] },
          view,
          { offset: byteOffset, bytesPerRow, rowsPerImage },
          [copyW, copyH, mipD],
        );
      }
    }
  }

  const viewDimension = desc.viewDimension ?? (
    dimension === 'cube'
      ? (depthOrArrayLayers > 6 ? 'cube-array' : 'cube')
      : dimension === '3d'
        ? '3d'
        : dimension === '2d-array'
          ? '2d-array'
          : (depthOrArrayLayers > 1 ? '2d-array' : '2d')
  );

  const viewDesc = {
    dimension: viewDimension,
    baseMipLevel: 0,
    mipLevelCount,
    ...(gpuDimension === '3d' ? {} : { baseArrayLayer: 0, arrayLayerCount: depthOrArrayLayers }),
  };
  const view = texture.createView(viewDesc);

  let isDisposed = false;
  return {
    texture,
    view,
    width: texW,
    height: texH,
    depthOrArrayLayers,
    mipLevelCount,
    format,
    dimension,
    viewDimension,
    dispose() {
      if (isDisposed) return;
      isDisposed = true;
      try { texture.destroy(); } catch { /* texture already destroyed */ }
    },
  };
}
