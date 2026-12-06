// Convert an upstream terrain-diffusion checkpoint to brodiffusion's format.
// Upstream: config.json + {coarse,base,decoder}_model/{config.json,diffusion_pytorch_model.safetensors}
// Output:   config.json + {coarse,base,decoder}.safetensors (pre-folded EDM2 MPConv weights:
//           w_folded = w * (gain / sqrt(fan_in)) / (1e-4 + RMS(w)), with out_gain/emb_gain folded,
//           logvar_* training heads dropped, and MPFourier/MPPositionalEmbedding buffers preserved).
// Usage:    bronze run scripts/convert-terrain-diffusion.js -- [--src DIR] [--dst DIR] [--dump-keys] [--force]

const EPS = 1e-4; // mp_layers.normalize default
const STAGES = [["coarse", "coarse_model"], ["base", "base_model"], ["decoder", "decoder_model"]];
const DTYPE_BYTES = { F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, U8: 1, BOOL: 1 };

const MPCONV_UNIT_GAIN =
  /^(?:noise_linear\.weight|out_conv\.weight|conditional_layers\.\d+\.weight|conditional_layers\.\d+\.1\.weight|(?:enc|dec)\.[0-9x]+_conv\.weight|(?:enc|dec)\.[0-9x]+_\w+\.(?:conv_res0|conv_res1|conv_skip|attn_qkv|attn_proj)\.weight)$/;
const EMB_LINEAR = /^((?:enc|dec)\.[0-9x]+_\w+)\.emb_linear\.weight$/;
const BUFFER = /^(?:noise_fourier\.freqs|conditional_layers\.\d+\.0\.(?:freqs|phases))$/;
const DROP = /^logvar_(?:fourier|linear)\./;
const GAIN_SCALAR = /^(?:out_gain|(?:enc|dec)\.[0-9x]+_\w+\.emb_gain)$/;

function die(msg, code = 1) { console.error(msg); Bronze.exit(code); }

function numel(shape) {
  let n = 1;
  for (let i = 0; i < shape.length; i++) n *= shape[i];
  return n;
}

function readSafetensors(filePath) {
  const buf = Bronze.fs.readBytes(filePath);
  if (buf.byteLength < 8) die(`error: ${filePath}: truncated safetensors header`);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const headerLen = Number(dv.getBigUint64(0, true));
  const dataStart = 8 + headerLen;
  if (headerLen <= 0 || dataStart > buf.byteLength) {
    die(`error: ${filePath}: invalid safetensors header length ${headerLen}`);
  }
  const header = JSON.parse(new TextDecoder().decode(buf.subarray(8, dataStart)));
  const tensors = new Map();
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const itemBytes = DTYPE_BYTES[info.dtype];
    if (!itemBytes) die(`error: ${filePath}: unsupported dtype '${info.dtype}' for '${name}'`);
    const [start, end] = info.data_offsets;
    const expected = numel(info.shape) * itemBytes;
    if (start < 0 || end < start || dataStart + end > buf.byteLength || end - start !== expected) {
      die(`error: ${filePath}: invalid data_offsets for '${name}'`);
    }
    tensors.set(name, {
      dtype: info.dtype,
      shape: info.shape,
      bytes: buf.subarray(dataStart + start, dataStart + end),
    });
  }
  return tensors;
}

function writeSafetensors(filePath, tensors, metadata) {
  const keys = Array.from(tensors.keys()).sort();
  const header = metadata && Object.keys(metadata).length > 0 ? { __metadata__: metadata } : {};
  let offset = 0;
  for (const k of keys) {
    const t = tensors.get(k);
    const itemBytes = DTYPE_BYTES[t.dtype];
    if (!itemBytes) die(`error: unsupported output dtype '${t.dtype}' for '${k}'`);
    const expected = numel(t.shape) * itemBytes;
    if (t.bytes.byteLength !== expected) {
      die(`error: byte length mismatch for '${k}': got ${t.bytes.byteLength}, expected ${expected}`);
    }
    header[k] = { dtype: t.dtype, shape: t.shape, data_offsets: [offset, offset + expected] };
    offset += expected;
  }
  const rawHeader = new TextEncoder().encode(JSON.stringify(header));
  const pad = (8 - (rawHeader.byteLength % 8)) % 8;
  const headerLen = rawHeader.byteLength + pad;
  const out = new Uint8Array(8 + headerLen + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(headerLen), true);
  out.set(rawHeader, 8);
  out.fill(0x20, 8 + rawHeader.byteLength, 8 + headerLen);
  let cursor = 8 + headerLen;
  for (const k of keys) {
    const bytes = tensors.get(k).bytes;
    out.set(bytes, cursor);
    cursor += bytes.byteLength;
  }
  Bronze.fs.writeBytes(filePath, out);
}

function f16BitsToF32Bits(h) {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  let mant = h & 0x03ff;
  if (exp === 0) {
    if (mant === 0) return sign >>> 0;
    let e = 113;
    while ((mant & 0x0400) === 0) { mant <<= 1; e--; }
    return (sign | (e << 23) | ((mant & 0x03ff) << 13)) >>> 0;
  }
  if (exp === 31) return (sign | 0x7f800000 | (mant << 13)) >>> 0;
  return (sign | ((exp + 112) << 23) | (mant << 13)) >>> 0;
}

function toFloat32(t) {
  const n = numel(t.shape);
  const bytes = t.bytes;
  if (t.dtype === "F32") {
    return bytes.byteOffset % 4 === 0
      ? new Float32Array(bytes.buffer, bytes.byteOffset, n)
      : new Float32Array(bytes.slice().buffer, 0, n);
  }
  const out = new Float32Array(n);
  if (t.dtype === "BF16" || t.dtype === "F16") {
    const u32 = new Uint32Array(out.buffer);
    const isF16 = t.dtype === "F16";
    for (let i = 0; i < n; i++) {
      const h = bytes[2 * i] | (bytes[2 * i + 1] << 8);
      u32[i] = isF16 ? f16BitsToF32Bits(h) : ((h << 16) >>> 0);
    }
  } else if (t.dtype === "I32" || t.dtype === "I64") {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (t.dtype === "I32") for (let i = 0; i < n; i++) out[i] = dv.getInt32(i * 4, true);
    else for (let i = 0; i < n; i++) out[i] = Number(dv.getBigInt64(i * 8, true));
  } else if (t.dtype === "U8") {
    for (let i = 0; i < n; i++) out[i] = bytes[i];
  } else if (t.dtype === "BOOL") {
    for (let i = 0; i < n; i++) out[i] = bytes[i] ? 1 : 0;
  } else {
    die(`error: unsupported dtype '${t.dtype}'`);
  }
  return out;
}

function f32Tensor(shape, f32) {
  return { dtype: "F32", shape, bytes: new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength) };
}

function fold(w32, shape, gain) {
  if (shape.length < 1) die("error: cannot fold scalar weight");
  let sumSq = 0;
  for (let i = 0; i < w32.length; i++) sumSq += w32[i] * w32[i];
  const rms = Math.sqrt(sumSq) / Math.sqrt(w32.length);
  let fanIn = 1;
  for (let i = 1; i < shape.length; i++) fanIn *= shape[i];
  const scale = (gain / Math.sqrt(fanIn)) / (EPS + rms);
  const out = new Float32Array(w32.length);
  for (let i = 0; i < w32.length; i++) out[i] = w32[i] * scale;
  return out;
}

function convertModel(sd, stage) {
  const out = new Map();
  const gains = new Map();
  let nFolded = 0, nBuffer = 0, nDropped = 0;

  for (const [k, t] of sd) {
    if (GAIN_SCALAR.test(k)) {
      if (numel(t.shape) !== 1) die(`${stage}: expected scalar gain at ${k}, got shape (${t.shape.join(", ")})`);
      gains.set(k, toFloat32(t)[0]);
    }
  }

  for (const [k, t] of sd) {
    if (DROP.test(k)) { nDropped++; continue; }
    if (GAIN_SCALAR.test(k)) continue;
    if (BUFFER.test(k)) {
      out.set(k, f32Tensor(t.shape, new Float32Array(toFloat32(t))));
      nBuffer++;
      continue;
    }
    const m = EMB_LINEAR.exec(k);
    if (m) {
      const gk = `${m[1]}.emb_gain`;
      if (!gains.has(gk)) die(`${stage}: ${k} has no matching ${gk}`);
      out.set(k, f32Tensor(t.shape, fold(toFloat32(t), t.shape, gains.get(gk))));
      nFolded++;
      continue;
    }
    if (MPCONV_UNIT_GAIN.test(k)) {
      if (k === "out_conv.weight" && !gains.has("out_gain")) {
        die(`${stage}: out_conv.weight has no out_gain (disable_out_gain checkpoints are unsupported)`);
      }
      const gain = k === "out_conv.weight" ? gains.get("out_gain") : 1.0;
      out.set(k, f32Tensor(t.shape, fold(toFloat32(t), t.shape, gain)));
      nFolded++;
      continue;
    }
    die(
      `${stage}: unclassified key '${k}' (shape (${t.shape.join(", ")})).\n` +
      "Refusing to guess — a silently dropped or unfolded weight produces a\n" +
      "model that runs and returns plausible garbage. Classify it explicitly."
    );
  }
  return {
    tensors: out,
    stats: { folded: nFolded, buffers: nBuffer, dropped: nDropped, gains: gains.size, emitted: out.size },
  };
}

function resolveModelConfig(cfg) {
  const mults = cfg.model_channel_mults && cfg.model_channel_mults.length ? cfg.model_channel_mults : [1, 2, 3, 4];
  const ch = cfg.model_channels;
  let emb = cfg.emb_channels || ch * Math.max(...mults);
  const noiseDims = cfg.noise_emb_dims ?? ch;
  let lpb = cfg.layers_per_block ?? 2;
  if (typeof lpb === "number") lpb = mults.map(() => lpb);
  const cond = cfg.conditional_inputs || [];
  if (noiseDims === 0 && cond.length === 0) emb = 0;

  const bk = cfg.block_kwargs || {};
  const imageSize = cfg.image_size;
  const attnRes = cfg.attn_resolutions || [];
  const levels = mults.map((m, i) => {
    const res = Math.floor(imageSize / Math.pow(2, i));
    return { level: i, res, channels: ch * m, layers: lpb[i], attention: attnRes.includes(res) };
  });

  return {
    image_size: imageSize,
    in_channels: cfg.in_channels,
    out_channels: cfg.out_channels || cfg.in_channels,
    model_channels: ch,
    model_channel_mults: mults,
    layers_per_block: lpb,
    emb_channels: emb,
    noise_emb_dims: noiseDims,
    attn_resolutions: attnRes,
    midblock_attention: cfg.midblock_attention ?? true,
    concat_balance: cfg.concat_balance ?? 0.3,
    conditional_inputs: cond,
    conditional_weights: [...(noiseDims > 0 ? [1.0] : []), ...cond.map((c) => c[2])],
    fourier_scale: cfg.fourier_scale ?? 1,
    levels,
    res_balance: bk.res_balance ?? 0.3,
    attn_balance: bk.attn_balance ?? 0.3,
    clip_act: bk.clip_act ?? 256,
    channels_per_head: bk.channels_per_head ?? 64,
    resample_type: bk.resample_type ?? "pooling",
    activation: bk.activation ?? "silu",
    conv_type: bk.conv_type ?? "default",
  };
}

function parseArgs(argv) {
  const opts = { src: "weights/terrain-diffusion-30m", dst: null, dumpKeys: false, force: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--help" || a === "-h") opts.help = true;
    else if (a === "--dump-keys") opts.dumpKeys = true;
    else if (a === "--force") opts.force = true;
    else if (a === "--src") { if (++i >= argv.length) die("error: --src requires an argument", 2); opts.src = argv[i]; }
    else if (a.startsWith("--src=")) opts.src = a.slice(6);
    else if (a === "--dst") { if (++i >= argv.length) die("error: --dst requires an argument", 2); opts.dst = argv[i]; }
    else if (a.startsWith("--dst=")) opts.dst = a.slice(6);
    else die(`error: unknown argument '${a}' (use --help)`, 2);
  }
  return opts;
}

function stripTrailingSlashes(p) {
  let s = p;
  while (s.length > 1 && (s.endsWith("/") || s.endsWith("\\"))) s = s.slice(0, -1);
  return s;
}

function main() {
  const args = parseArgs(Bronze.args || []);
  if (args.help) {
    console.log(
      "Usage: bronze run scripts/convert-terrain-diffusion.js -- [--src DIR] [--dst DIR] [--dump-keys] [--force]\n\n" +
      "Convert an upstream terrain-diffusion checkpoint to brodiffusion's pre-folded format.\n\n" +
      "Options:\n" +
      "  --src DIR     upstream directory (default: weights/terrain-diffusion-30m)\n" +
      "  --dst DIR     output directory   (default: <src>-bro)\n" +
      "  --dump-keys   print every (name, shape, dtype) row per model and exit\n" +
      "  --force       overwrite existing outputs\n" +
      "  -h, --help    show this help message and exit"
    );
    Bronze.exit(0);
  }

  const src = stripTrailingSlashes(args.src);
  const dst = args.dst
    ? stripTrailingSlashes(args.dst)
    : Bronze.path.join(Bronze.path.dirname(src), `${Bronze.path.basename(src)}-bro`);
  if (!Bronze.fs.isDir(src)) {
    die(`error: --src ${src} does not exist (run download-terrain-diffusion.sh first)`);
  }

  if (args.dumpKeys) {
    for (const [stage, sub] of STAGES) {
      const f = Bronze.path.join(src, sub, "diffusion_pytorch_model.safetensors");
      if (!Bronze.fs.exists(f)) { console.log(`== ${stage}: MISSING ${f}`); continue; }
      const sd = readSafetensors(f);
      console.log(`== ${stage} (${sd.size} tensors) ==`);
      for (const k of Array.from(sd.keys()).sort()) {
        const t = sd.get(k);
        const shapeStr = `(${t.shape.join(", ")}${t.shape.length === 1 ? "," : ""})`;
        console.log(`   ${k.padEnd(70)} ${shapeStr.padEnd(22)} ${t.dtype}`);
      }
    }
    return;
  }

  Bronze.fs.mkdir(dst);
  const pipelineCfg = JSON.parse(Bronze.fs.readText(Bronze.path.join(src, "config.json")));
  const pipeline = Object.fromEntries(Object.entries(pipelineCfg).filter(([k]) => !k.startsWith("_")));
  const merged = {
    _class_name: "TerrainWorldPipeline",
    _source: "xandergos/terrain-diffusion (MIT) — weights pre-folded, see convert-terrain-diffusion.js",
    weights_prefolded: true,
    pipeline,
    models: {},
  };

  let totalParams = 0;
  for (const [stage, sub] of STAGES) {
    const wf = Bronze.path.join(src, sub, "diffusion_pytorch_model.safetensors");
    const cf = Bronze.path.join(src, sub, "config.json");
    if (!Bronze.fs.exists(wf) || !Bronze.fs.exists(cf)) die(`error: missing ${sub}/ in ${src}`);
    const outPath = Bronze.path.join(dst, `${stage}.safetensors`);
    if (Bronze.fs.exists(outPath) && !args.force) die(`error: ${outPath} exists (use --force)`);

    const cfg = JSON.parse(Bronze.fs.readText(cf));
    const { tensors, stats } = convertModel(readSafetensors(wf), stage);
    let params = 0;
    for (const t of tensors.values()) params += numel(t.shape);
    totalParams += params;

    writeSafetensors(outPath, tensors, { format: "pt", source: `xandergos/terrain-diffusion ${sub}`, prefolded: "true" });
    merged.models[stage] = resolveModelConfig(cfg);
    console.log(
      `== ${stage.padEnd(8)} ${String(stats.folded).padStart(4)} folded  ` +
      `${String(stats.buffers).padStart(2)} buffers  ${String(stats.dropped).padStart(2)} dropped  ` +
      `${String(stats.gains).padStart(3)} gains  -> ${(params / 1e6).toFixed(2).padStart(7)}M params  ${stage}.safetensors`
    );
  }

  const outCfg = Bronze.path.join(dst, "config.json");
  Bronze.fs.writeText(outCfg, JSON.stringify(merged, null, 2) + "\n");
  console.log(`\nTotal ${(totalParams / 1e6).toFixed(2)}M params -> ${dst}`);
  console.log(`Wrote ${outCfg}`);
}

main();
