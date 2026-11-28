// PNG lossless recompressor: reads stored RGBA PNGs from MAKEFUN_INPUT_DIR/<id>/image.png
// and writes much smaller lossless PNGs to MAKEFUN_OUTPUT_DIR/<id>/image.png.
// Techniques: colour-type reduction (palette in two orderings / grey / grey+alpha /
// RGB / RGBA / tRNS-keyed RGB or grey), per-row adaptive filter choice by two
// heuristics (minimum sum of absolute signed residuals; fewest distinct byte
// pairs), fixed-filter streams, and zlib level-9 deflate under two strategies,
// keeping the smallest file per image. Deterministic: variants depend only on
// the image bytes, never the clock.
import { deflateSync, inflateSync, constants as Z } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- CRC32 ----------
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(buf, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function chunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  Buffer.from(data).copy(out, 8);
  out.writeUInt32BE(crc32(out, 4, 8 + data.length), 8 + data.length);
  return out;
}
function pngFile(width, height, colourType, extraChunks, idat) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = colourType;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr),
    ...extraChunks,
    chunk('IDAT', idat),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

// ---------- Decode the input PNG (any accepted colour type, all filters) ----------
function decodePng(buf) {
  let pos = 8;
  let width = 0, height = 0, colourType = 6, palette = null, trns = null;
  const idats = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString('ascii', pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') { width = data.readUInt32BE(0); height = data.readUInt32BE(4); colourType = data[9]; }
    else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idats.push(data);
    pos += 12 + len;
    if (type === 'IEND') break;
  }
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[colourType];
  const raw = inflateSync(Buffer.concat(idats));
  const stride = width * ch;
  const out = new Uint8Array(height * stride);
  let p = 0;
  for (let y = 0; y < height; y++) {
    const f = raw[p++];
    const rowOff = y * stride;
    const upOff = rowOff - stride;
    for (let x = 0; x < stride; x++) {
      const v = raw[p++];
      const a = x >= ch ? out[rowOff + x - ch] : 0;
      const b = y > 0 ? out[upOff + x] : 0;
      const c = y > 0 && x >= ch ? out[upOff + x - ch] : 0;
      let r;
      if (f === 0) r = v;
      else if (f === 1) r = (v + a) & 255;
      else if (f === 2) r = (v + b) & 255;
      else if (f === 3) r = (v + ((a + b) >> 1)) & 255;
      else {
        const pp = a + b - c;
        const pa = Math.abs(pp - a), pb = Math.abs(pp - b), pc = Math.abs(pp - c);
        r = (v + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)) & 255;
      }
      out[rowOff + x] = r;
    }
  }
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0, n = width * height; i < n; i++) {
    const o = i * 4;
    if (colourType === 6) { rgba.set(out.subarray(i * 4, i * 4 + 4), o); }
    else if (colourType === 2) { rgba[o] = out[i * 3]; rgba[o + 1] = out[i * 3 + 1]; rgba[o + 2] = out[i * 3 + 2]; rgba[o + 3] = 255; }
    else if (colourType === 0) { const g = out[i]; rgba[o] = g; rgba[o + 1] = g; rgba[o + 2] = g; rgba[o + 3] = trns && g === ((trns[0] << 8) | trns[1]) ? 0 : 255; }
    else if (colourType === 4) { const g = out[i * 2]; rgba[o] = g; rgba[o + 1] = g; rgba[o + 2] = g; rgba[o + 3] = out[i * 2 + 1]; }
    else if (colourType === 3) {
      const idx = out[i];
      rgba[o] = palette[idx * 3]; rgba[o + 1] = palette[idx * 3 + 1]; rgba[o + 2] = palette[idx * 3 + 2];
      rgba[o + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }
  return { rgba, width, height };
}

// ---------- Filtering ----------
function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}
function filterByte(f, v, a, b, c) {
  if (f === 0) return v;
  if (f === 1) return (v - a) & 255;
  if (f === 2) return (v - b) & 255;
  if (f === 3) return (v - ((a + b) >> 1)) & 255;
  return (v - paeth(a, b, c)) & 255;
}
// Per-row adaptive stream. mode 'minsum': cost = sum of |signed residual|.
// mode 'pairs': cost = number of distinct adjacent byte pairs in the filtered row.
function adaptiveStream(data, height, stride, bpp, mode) {
  const out = Buffer.alloc(height * (stride + 1));
  const cand = new Uint8Array(stride);
  const seen = new Int32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const rowOff = y * stride;
    const outOff = y * (stride + 1);
    let bestF = 0, bestScore = Infinity, bestBytes = null;
    for (let f = 0; f <= 4; f++) {
      let score = 0;
      stamp++;
      for (let x = 0; x < stride; x++) {
        const v = data[rowOff + x];
        const a = x >= bpp ? data[rowOff + x - bpp] : 0;
        const b = y > 0 ? data[rowOff - stride + x] : 0;
        const c = y > 0 && x >= bpp ? data[rowOff - stride + x - bpp] : 0;
        const r = filterByte(f, v, a, b, c);
        cand[x] = r;
        if (mode === 'minsum') {
          score += r < 128 ? r : 256 - r;
          if (score >= bestScore) break;
        } else {
          if (x > 0) {
            const pair = (cand[x - 1] << 8) | r;
            if (seen[pair] !== stamp) { seen[pair] = stamp; score++; }
          }
          if (score >= bestScore) break;
        }
      }
      if (score < bestScore) { bestScore = score; bestF = f; bestBytes = Buffer.from(cand); }
    }
    out[outOff] = bestF;
    bestBytes.copy(out, outOff + 1);
  }
  return out;
}
function fixedStream(data, height, stride, bpp, f) {
  const out = Buffer.alloc(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const rowOff = y * stride;
    const outOff = y * (stride + 1);
    out[outOff] = f;
    for (let x = 0; x < stride; x++) {
      const v = data[rowOff + x];
      const a = x >= bpp ? data[rowOff + x - bpp] : 0;
      const b = y > 0 ? data[rowOff - stride + x] : 0;
      const c = y > 0 && x >= bpp ? data[rowOff - stride + x - bpp] : 0;
      out[outOff + 1 + x] = filterByte(f, v, a, b, c);
    }
  }
  return out;
}

function bestPngForEncoding(width, height, colourType, extraChunks, data, stride, bpp) {
  // Fixed filter 0 (None) matters: unfiltered rows keep the exact byte repetitions
  // that deflate's LZ77 matches best on captures with repeated rows and patterns.
  const streams = [
    adaptiveStream(data, height, stride, bpp, 'minsum'),
    adaptiveStream(data, height, stride, bpp, 'pairs'),
    fixedStream(data, height, stride, bpp, 0),
    fixedStream(data, height, stride, bpp, 1),
    fixedStream(data, height, stride, bpp, 2),
    fixedStream(data, height, stride, bpp, 4),
  ];
  // Rank the streams with a fast level-6 deflate, then spend level 9 on the best two.
  const ranked = streams
    .map((s) => ({ s, len: deflateSync(s, { level: 6, memLevel: 8 }).length }))
    .sort((a, b) => a.len - b.len);
  let best = null;
  for (const { s } of ranked.slice(0, 2)) {
    for (const opts of [{ level: 9, memLevel: 9 }, { level: 9, memLevel: 9, strategy: Z.Z_FILTERED }]) {
      const file = pngFile(width, height, colourType, extraChunks, deflateSync(s, opts));
      if (!best || file.length < best.length) best = file;
    }
  }
  return best;
}

// ---------- Per-image compression ----------
function compressImage(rgba, width, height) {
  const n = width * height;
  let allOpaque = true, allGrey = true;
  const colourIndex = new Map();
  const paletteColours = []; // [r,g,b,a,count]
  let paletteOverflow = false;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const r = rgba[o], g = rgba[o + 1], b = rgba[o + 2], a = rgba[o + 3];
    if (a !== 255) allOpaque = false;
    if (r !== g || g !== b) allGrey = false;
    if (!paletteOverflow) {
      const key = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
      const idx = colourIndex.get(key);
      if (idx === undefined) {
        if (colourIndex.size >= 256) paletteOverflow = true;
        else { colourIndex.set(key, paletteColours.length); paletteColours.push([r, g, b, a, 1]); }
      } else paletteColours[idx][4]++;
    }
  }
  // tRNS key: every non-opaque pixel has alpha 0 and one shared RGB (or grey) value
  // that no opaque pixel uses.
  let trnsKey = -1;
  if (!allOpaque) {
    let ok = true;
    for (let i = 0; i < n && ok; i++) {
      const o = i * 4, a = rgba[o + 3];
      if (a === 255) continue;
      if (a !== 0) { ok = false; break; }
      const v = allGrey ? rgba[o] : (rgba[o] << 16) | (rgba[o + 1] << 8) | rgba[o + 2];
      if (trnsKey === -1) trnsKey = v;
      else if (trnsKey !== v) ok = false;
    }
    if (ok && trnsKey !== -1) {
      for (let i = 0; i < n; i++) {
        const o = i * 4;
        if (rgba[o + 3] !== 255) continue;
        const v = allGrey ? rgba[o] : (rgba[o] << 16) | (rgba[o + 1] << 8) | rgba[o + 2];
        if (v === trnsKey) { ok = false; break; }
      }
    }
    if (!ok) trnsKey = -1;
  }

  const candidates = [];
  if (!paletteOverflow) {
    // Two palette orderings: by count, and by luminance; transparent entries first
    // in both so the tRNS chunk stays short.
    const orders = [
      [...paletteColours].sort((x, y) => (x[3] === 255) - (y[3] === 255) || y[4] - x[4]),
      [...paletteColours].sort((x, y) => (x[3] === 255) - (y[3] === 255) ||
        (299 * x[0] + 587 * x[1] + 114 * x[2]) - (299 * y[0] + 587 * y[1] + 114 * y[2])),
    ];
    for (const entries of orders) {
      const index = new Map();
      entries.forEach(([r, g, b, a], i) => index.set(((r << 24) | (g << 16) | (b << 8) | a) >>> 0, i));
      const data = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        const o = i * 4;
        data[i] = index.get(((rgba[o] << 24) | (rgba[o + 1] << 16) | (rgba[o + 2] << 8) | rgba[o + 3]) >>> 0);
      }
      const plte = Buffer.alloc(entries.length * 3);
      entries.forEach(([r, g, b], i) => { plte[i * 3] = r; plte[i * 3 + 1] = g; plte[i * 3 + 2] = b; });
      const extras = [chunk('PLTE', plte)];
      if (!allOpaque) {
        let last = -1;
        entries.forEach(([, , , a], i) => { if (a !== 255) last = i; });
        const trns = Buffer.alloc(last + 1);
        entries.forEach(([, , , a], i) => { if (i <= last) trns[i] = a; });
        extras.push(chunk('tRNS', trns));
      }
      candidates.push(bestPngForEncoding(width, height, 3, extras, data, width, 1));
    }
    if (!allGrey) return pickSmallest(candidates);
  }
  if (allGrey) {
    if (allOpaque || trnsKey !== -1) {
      const data = new Uint8Array(n);
      for (let i = 0; i < n; i++) data[i] = rgba[i * 4];
      const extras = [];
      if (trnsKey !== -1) { const t = Buffer.alloc(2); t[1] = trnsKey; extras.push(chunk('tRNS', t)); }
      candidates.push(bestPngForEncoding(width, height, 0, extras, data, width, 1));
    }
    if (!allOpaque && trnsKey === -1) {
      const data = new Uint8Array(n * 2);
      for (let i = 0; i < n; i++) { data[i * 2] = rgba[i * 4]; data[i * 2 + 1] = rgba[i * 4 + 3]; }
      candidates.push(bestPngForEncoding(width, height, 4, [], data, width * 2, 2));
    }
    return pickSmallest(candidates);
  }
  // Truecolour
  if (allOpaque || trnsKey !== -1) {
    const data = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) data.set(rgba.subarray(i * 4, i * 4 + 3), i * 3);
    const extras = [];
    if (trnsKey !== -1) {
      const t = Buffer.alloc(6);
      t[1] = (trnsKey >> 16) & 255; t[3] = (trnsKey >> 8) & 255; t[5] = trnsKey & 255;
      extras.push(chunk('tRNS', t));
    }
    candidates.push(bestPngForEncoding(width, height, 2, extras, data, width * 3, 3));
  } else {
    candidates.push(bestPngForEncoding(width, height, 6, [], rgba, width * 4, 4));
  }
  return pickSmallest(candidates);
}
function pickSmallest(candidates) {
  let best = candidates[0];
  for (const c of candidates) if (c.length < best.length) best = c;
  return best;
}

for (const id of readdirSync(I).sort()) {
  const { rgba, width, height } = decodePng(readFileSync(join(I, id, 'image.png')));
  const out = compressImage(rgba, width, height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), out);
}
