#include "host_diffusion_internal.h"
#include <broimage/decode.h>
#include <brotensor/ops.h>
#include <brotensor/runtime.h>
#include <brotensor/safetensors.h>
#include <brovisionml/birefnet.h>
#include <brovisionml/dinov3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>

namespace brodiffusion::api {

HostClass g_tripoSplatClass;

TripoSplatWrapper* unwrapTripoSplat(Value v) {
    void* ptr = g_tripoSplatClass.unwrap(v);
    if (!ptr) return nullptr;
    auto* w = static_cast<TripoSplatWrapper*>(ptr);
    return (w && w->tag == kHostTripoSplatTag) ? w : nullptr;
}

namespace {

// See tripoGenerate / bro.triposplat.cancel().
std::atomic<uint64_t> g_tripoCancelEpoch{0};

constexpr int kCanvas = 1024;

// Stage profiler, enabled with BRO_TRIPOSPLAT_PROFILE=1: one stderr line per
// stage of generate(), then the total. Every GPU stage it times ends in a
// brotensor::sync_all() (the rest is host work), so a delta is that stage's
// real GPU + host cost rather than launch skew.
struct TsProfiler {
    using clock = std::chrono::steady_clock;
    bool on = false;
    clock::time_point t0, tStage;

    TsProfiler() {
        const char* e = std::getenv("BRO_TRIPOSPLAT_PROFILE");
        on = e && e[0] && e[0] != '0';
        if (on) t0 = tStage = clock::now();
    }
    // A GPU stage: drain the device first so the time lands on this stage.
    void gpuStage(const char* name) {
        if (!on) return;
        brotensor::sync_all();
        stage(name);
    }
    void stage(const char* name) {
        if (!on) return;
        const auto now = clock::now();
        std::fprintf(stderr, "[triposplat] %-28s %8.1f ms\n", name,
                     std::chrono::duration<double, std::milli>(now - tStage).count());
        tStage = now;
    }
    void total() {
        if (!on) return;
        std::fprintf(stderr, "[triposplat] %-28s %8.1f ms\n", "TOTAL",
                     std::chrono::duration<double, std::milli>(clock::now() - t0).count());
    }
};

inline float logitf(float p) {
    p = std::clamp(p, 1e-6f, 1.0f - 1e-6f);
    return std::log(p / (1.0f - p));
}

void preprocessImage(const std::vector<uint8_t>& rgba, int w, int h, std::vector<float>& rgb01) {
    rgb01.assign(static_cast<size_t>(kCanvas) * kCanvas * 3, 0.0f);

    const int er = std::max(1, static_cast<int>(std::lround(std::min(w, h) / 1024.0)));
    std::vector<uint8_t> alpha(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t m = 255;
            for (int dy = -er; dy <= er; ++dy) {
                const int yy = std::min(std::max(y + dy, 0), h - 1);
                for (int dx = -er; dx <= er; ++dx) {
                    const int xx = std::min(std::max(x + dx, 0), w - 1);
                    m = std::min(m, rgba[(static_cast<size_t>(yy) * w + xx) * 4 + 3]);
                }
            }
            alpha[static_cast<size_t>(y) * w + x] = m;
        }
    }

    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (alpha[static_cast<size_t>(y) * w + x] > 0) {
                x0 = std::min(x0, x); x1 = std::max(x1, x);
                y0 = std::min(y0, y); y1 = std::max(y1, y);
            }
        }
    }

    float cx = 0.0f, cy = 0.0f, half = 0.0f;
    if (x1 < 0) {
        cx = w * 0.5f; cy = h * 0.5f;
        half = std::min(w, h) * 0.5f;
        std::fill(alpha.begin(), alpha.end(), static_cast<uint8_t>(255));
    } else {
        cx = (x0 + x1) * 0.5f;
        cy = (y0 + y1) * 0.5f;
        half = std::max(x1 - x0, y1 - y0) * 0.5f * 1.2f;
        if (half < 1.0f) half = 1.0f;
    }

    auto px = [&](int x, int y, int c) -> float {
        if (x < 0 || y < 0 || x >= w || y >= h) return 0.0f;
        if (c == 3) return static_cast<float>(alpha[static_cast<size_t>(y) * w + x]);
        return static_cast<float>(rgba[(static_cast<size_t>(y) * w + x) * 4 + c]);
    };

    const float step = 2.0f * half / kCanvas;
    for (int ty = 0; ty < kCanvas; ++ty) {
        for (int tx = 0; tx < kCanvas; ++tx) {
            const float fx = cx - half + (tx + 0.5f) * step - 0.5f;
            const float fy = cy - half + (ty + 0.5f) * step - 0.5f;
            const int ix = static_cast<int>(std::floor(fx));
            const int iy = static_cast<int>(std::floor(fy));
            const float ax = fx - ix;
            const float ay = fy - iy;
            float v[4];
            for (int c = 0; c < 4; ++c) {
                const float c00 = px(ix, iy, c), c10 = px(ix + 1, iy, c);
                const float c01 = px(ix, iy + 1, c), c11 = px(ix + 1, iy + 1, c);
                v[c] = (c00 * (1 - ax) + c10 * ax) * (1 - ay) +
                       (c01 * (1 - ax) + c11 * ax) * ay;
            }
            const float a = v[3] / 255.0f;
            float* o = &rgb01[(static_cast<size_t>(ty) * kCanvas + tx) * 3];
            o[0] = v[0] / 255.0f * a;
            o[1] = v[1] / 255.0f * a;
            o[2] = v[2] / 255.0f * a;
        }
    }
}

brotensor::Tensor uploadCompute(const float* src, int rows, int cols) {
    if (brotensor::compute_dtype() == brotensor::Dtype::FP16) {
        std::vector<uint16_t> bits(static_cast<size_t>(rows) * cols);
        for (size_t i = 0; i < bits.size(); ++i) bits[i] = brotensor::fp32_to_fp16_bits(src[i]);
        return brotensor::Tensor::from_host_fp16(bits.data(), rows, cols);
    }
    return brotensor::Tensor::from_host(src, rows, cols);
}

std::vector<float> downloadF32(const brotensor::Tensor& t) {
    if (t.dtype == brotensor::Dtype::FP16) {
        std::vector<uint16_t> bits = t.to_host_vector_fp16();
        std::vector<float> out(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) out[i] = brotensor::fp16_bits_to_fp32(bits[i]);
        return out;
    }
    return t.to_host_vector();
}

} // namespace

bool readImageInput(Value val, std::vector<uint8_t>& rgba, int& w, int& h, std::string& err) {
    if (ev::isString(val)) {
        std::string path = ev::toUtf8(val);
        broimage::Image img;
        if (!broimage::decode_file(path, img, &err)) {
            if (err.empty()) err = "Failed to decode image file: " + path;
            return false;
        }
        w = img.width;
        h = img.height;
        rgba = std::move(img.pixels);
        return true;
    }

    if (ev::isObject(val)) {
        // Every getProperty allocates: the object is rooted and each read is
        // converted before the next.
        ev::Persistent root(val);
        Value wVal = ev::getProperty(root.get(), "width");
        const bool haveW = !ev::isUndefined(wVal);
        const double wd = haveW ? ev::toDouble(wVal) : 0.0;
        Value hVal = ev::getProperty(root.get(), "height");
        if (haveW && !ev::isUndefined(hVal)) {
            w = static_cast<int>(wd);
            h = static_cast<int>(ev::toDouble(hVal));
        }
        Value dataVal = ev::getProperty(root.get(), "data");
        const uint8_t* u8Data = nullptr;
        size_t u8Count = 0;
        if (readUint8Array(dataVal, u8Data, u8Count) && u8Data) {
            if (w <= 0 || h <= 0) {
                err = "Image { width, height } must be positive";
                return false;
            }
            const size_t need = static_cast<size_t>(w) * h * 4;
            if (u8Count < need) {
                err = "image.data too small for width*height*4 RGBA";
                return false;
            }
            rgba.assign(u8Data, u8Data + need);
            return true;
        }
    }

    err = "image must be a path string or { data, width, height }";
    return false;
}

bool saveSplatPLY(const brodiffusion::triposplat::GaussianSplats& splats, const std::string& path) {
    if (splats.empty()) return false;
    const size_t n = splats.count();
    const int degree = std::min(3, std::max(0, splats.shDegree));
    const int coeffs = (degree + 1) * (degree + 1);
    const int restPerChannel = coeffs - 1;
    const int restTotal = restPerChannel * 3;
    const int stride = splats.shStride();

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;

    std::string header = "ply\nformat binary_little_endian 1.0\n";
    header += "element vertex " + std::to_string(n) + "\n";
    header += "property float x\nproperty float y\nproperty float z\n";
    header += "property float nx\nproperty float ny\nproperty float nz\n";
    header += "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    for (int i = 0; i < restTotal; ++i) {
        header += "property float f_rest_" + std::to_string(i) + "\n";
    }
    header += "property float opacity\n";
    header += "property float scale_0\nproperty float scale_1\nproperty float scale_2\n";
    header += "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n";
    header += "end_header\n";
    std::fwrite(header.c_str(), 1, header.size(), f);

    std::vector<float> rec;
    rec.reserve(static_cast<size_t>(6 + 3 + restTotal + 1 + 3 + 4));
    for (size_t v = 0; v < n; ++v) {
        rec.clear();
        rec.push_back(splats.positions[v * 3 + 0]);
        rec.push_back(splats.positions[v * 3 + 1]);
        rec.push_back(splats.positions[v * 3 + 2]);
        rec.push_back(0.0f); rec.push_back(0.0f); rec.push_back(0.0f);

        const float* sh = splats.sh.data() + v * static_cast<size_t>(stride);
        rec.push_back(sh[0]); rec.push_back(sh[1]); rec.push_back(sh[2]);
        for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < restPerChannel; ++k) {
                rec.push_back(sh[(k + 1) * 3 + c]);
            }
        }

        rec.push_back(logitf(splats.opacities[v]));
        for (int a = 0; a < 3; ++a) {
            float s = splats.scales[v * 3 + a];
            rec.push_back(std::log(std::max(1e-12f, s)));
        }
        rec.push_back(splats.rotations[v * 4 + 3]); // w
        rec.push_back(splats.rotations[v * 4 + 0]); // x
        rec.push_back(splats.rotations[v * 4 + 1]); // y
        rec.push_back(splats.rotations[v * 4 + 2]); // z

        std::fwrite(rec.data(), sizeof(float), rec.size(), f);
    }

    std::fclose(f);
    return true;
}

bool saveSplatBinary(const brodiffusion::triposplat::GaussianSplats& splats, const std::string& path) {
    if (splats.empty()) return false;
    const size_t n = splats.count();
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;

    constexpr float C0 = 0.28209479177387814f;
    const int stride = splats.shStride();

    #pragma pack(push, 1)
    struct SplatRecord {
        float pos[3];
        float scale[3];
        uint8_t rgba[4];
        uint8_t rot[4];
    };
    #pragma pack(pop)
    static_assert(sizeof(SplatRecord) == 32, "SplatRecord size must be exactly 32 bytes");

    std::vector<SplatRecord> records(n);
    for (size_t i = 0; i < n; ++i) {
        auto& r = records[i];
        r.pos[0] = splats.positions[i * 3 + 0];
        r.pos[1] = splats.positions[i * 3 + 1];
        r.pos[2] = splats.positions[i * 3 + 2];

        r.scale[0] = splats.scales[i * 3 + 0];
        r.scale[1] = splats.scales[i * 3 + 1];
        r.scale[2] = splats.scales[i * 3 + 2];

        const float* sh = splats.sh.data() + i * static_cast<size_t>(stride);
        float cr = std::clamp(sh[0] * C0 + 0.5f, 0.0f, 1.0f);
        float cg = std::clamp(sh[1] * C0 + 0.5f, 0.0f, 1.0f);
        float cb = std::clamp(sh[2] * C0 + 0.5f, 0.0f, 1.0f);
        float ca = std::clamp(splats.opacities[i], 0.0f, 1.0f);
        r.rgba[0] = static_cast<uint8_t>(cr * 255.0f + 0.5f);
        r.rgba[1] = static_cast<uint8_t>(cg * 255.0f + 0.5f);
        r.rgba[2] = static_cast<uint8_t>(cb * 255.0f + 0.5f);
        r.rgba[3] = static_cast<uint8_t>(ca * 255.0f + 0.5f);

        for (int q = 0; q < 4; ++q) {
            float v = std::clamp(splats.rotations[i * 4 + q] * 128.0f + 128.0f, 0.0f, 255.0f);
            r.rot[q] = static_cast<uint8_t>(v);
        }
    }

    std::fwrite(records.data(), sizeof(SplatRecord), records.size(), f);
    std::fclose(f);
    return true;
}

namespace {

Value makeSplatsResult(const brodiffusion::triposplat::GaussianSplats& splats) {
    ObjectBuilder res;
    {
        ev::Persistent pos(makeFloat32Array(splats.positions.data(), splats.positions.size()));
        res.set("positions", pos.get());
    }
    {
        ev::Persistent sc(makeFloat32Array(splats.scales.data(), splats.scales.size()));
        res.set("scales", sc.get());
    }
    {
        ev::Persistent rot(makeFloat32Array(splats.rotations.data(), splats.rotations.size()));
        res.set("rotations", rot.get());
    }
    {
        ev::Persistent op(makeFloat32Array(splats.opacities.data(), splats.opacities.size()));
        res.set("opacities", op.get());
    }
    {
        ev::Persistent sh(makeFloat32Array(splats.sh.data(), splats.sh.size()));
        res.set("sh", sh.get());
    }
    res.set("shDegree", static_cast<double>(splats.shDegree));
    res.set("count", static_cast<double>(splats.count()));
    return res.build();
}

bool parseSplatsFromValue(Value val, brodiffusion::triposplat::GaussianSplats& out) {
    if (!ev::isObject(val)) return false;
    // Each getProperty allocates, which moves both `val` and every typed
    // array's bytes: root the object, and copy each array out before the
    // next read.
    ev::Persistent root(val);
    auto copyField = [&](const char* key, std::vector<float>& dst) {
        const float* p = nullptr;
        size_t n = 0;
        if (readFloat32Array(ev::getProperty(root.get(), key), p, n) && p) dst.assign(p, p + n);
    };
    copyField("positions", out.positions);
    if (out.positions.empty()) return false;
    copyField("scales", out.scales);
    copyField("rotations", out.rotations);
    copyField("opacities", out.opacities);
    copyField("sh", out.sh);

    propInt(root.get(), "shDegree", out.shDegree);
    // The exporters index every array by the positions' count: each must be
    // as long as that count says, or they would read past it.
    const size_t n = out.count();
    if (out.positions.size() % 3 != 0 || out.shDegree < 0 || out.shDegree > 3) return false;
    return out.scales.size() >= n * 3 && out.rotations.size() >= n * 4 && out.opacities.size() >= n &&
           out.sh.size() >= n * static_cast<size_t>(out.shStride());
}

Value tripoGenerateImpl(Value thisVal, std::span<const Value> args, bool asTensor) {
    auto* w = unwrapTripoSplat(thisVal);
    if (!w || !w->flow || !w->decoder || !w->vae) {
        return ev::throwTypeError("triposplat: pipeline not loaded");
    }
    if (args.empty()) {
        return ev::throwTypeError("generate(image, opts): image required");
    }
    ev::Persistent arg0P(args[0]);
    ev::Persistent optsP(args.size() > 1 ? args[1] : ev::undefined());
    if (ev::isString(arg0P.get())) {
        if (PathRefusal r = checkReadAccess({ev::toUtf8(arg0P.get())})) return throwRefusal(r);
    }

    w->cancel_requested.store(false, std::memory_order_relaxed);
    // bro.triposplat.cancel() with no argument bumps the process-wide epoch:
    // generate() runs inside a Worker whose handle the main thread cannot
    // reach, so that is how the main thread stops it.
    const uint64_t epoch = g_tripoCancelEpoch.load(std::memory_order_acquire);
    auto cancelled = [w, epoch]() {
        return w->cancel_requested.load(std::memory_order_relaxed) ||
               g_tripoCancelEpoch.load(std::memory_order_acquire) != epoch;
    };

    int seed = 42, steps = 20, numGaussians = 131072;
    float guidance = 3.0f, shift = 3.0f;
    // BiRefNet bg-removal runs whenever the matte model is loaded; opts can
    // turn it off per call (an already-masked input) without a reload.
    bool removeBackground = (w->rmbg != nullptr);
    if (ev::isObject(optsP.get())) {
        Value rbv = ev::getProperty(optsP.get(), "removeBackground");
        if (!ev::isUndefined(rbv)) removeBackground = ev::toBool(rbv);
        propInt(optsP.get(), "seed", seed);
        propInt(optsP.get(), "steps", steps);
        propInt(optsP.get(), "numGaussians", numGaussians);
        propNum(optsP.get(), "guidanceScale", guidance);
        propNum(optsP.get(), "shift", shift);
    }

    TsProfiler prof;

    std::vector<uint8_t> rgba;
    int iw = 0, ih = 0;
    std::string err;
    if (!readImageInput(arg0P.get(), rgba, iw, ih, err)) {
        return ev::throwTypeError(std::string("triposplat: ") + err);
    }
    prof.stage("read image");

    // Replace the image alpha with the predicted matte so the composite over
    // black isolates the subject.
    if (w->rmbg && removeBackground) {
        {
            bool _caught = false;
            std::string _err;
            try {
            const size_t n = static_cast<size_t>(iw) * static_cast<size_t>(ih);
            std::vector<float> rgb(n * 3);
            for (size_t i = 0; i < n; ++i) {
                rgb[i * 3 + 0] = rgba[i * 4 + 0];
                rgb[i * 3 + 1] = rgba[i * 4 + 1];
                rgb[i * 3 + 2] = rgba[i * 4 + 2];
            }
            brovisionml::birefnet::Matte m = w->rmbg->removeBackground(rgb.data(), iw, ih, /*rgbIs255=*/true);
            for (size_t i = 0; i < m.alpha.size() && i < n; ++i) {
                rgba[i * 4 + 3] = static_cast<uint8_t>(std::clamp(m.alpha[i], 0.0f, 1.0f) * 255.0f + 0.5f);
            }
        } catch (const std::exception& e) {
                _caught = true;
                _err = std::string("triposplat: birefnet: ") + e.what();
            }
            if (_caught) return ev::throwTypeError(_err);
        }
        prof.gpuStage("birefnet matte");
    }

    std::vector<float> rgb01;
    preprocessImage(rgba, iw, ih, rgb01);
    prof.stage("preprocess 1024^2 (host)");

    std::string _err;
    try {
        const int HW = kCanvas * kCanvas;
        std::vector<float> vae_in(static_cast<size_t>(3) * HW);
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < HW; ++i) {
                vae_in[static_cast<size_t>(c) * HW + i] =
                    rgb01[static_cast<size_t>(i) * 3 + c] * 2.0f - 1.0f;
            }
        }
        brotensor::Tensor vae_px = uploadCompute(vae_in.data(), 1, 3 * HW);
        prof.stage("vae input prep (host)");
        brotensor::Tensor vae_tok;
        w->vae->encode(vae_px, kCanvas, kCanvas, vae_tok);
        brotensor::sync_all();
        prof.stage("vae encode");

        if (cancelled()) {
            ObjectBuilder b;
            b.set("cancelled", true);
            return b.build();
        }

        const int K = 4101; // 5 prefix + 4096 tokens
        const int D1 = 1280;
        const int D2 = 128;
        brotensor::Tensor feature1;
        if (w->dino) {
            static const float kDinoMean[3] = {0.485f, 0.456f, 0.406f};
            static const float kDinoStd[3]  = {0.229f, 0.224f, 0.225f};
            std::vector<float> dino_in(static_cast<size_t>(3) * HW);
            for (int c = 0; c < 3; ++c) {
                for (int i = 0; i < HW; ++i) {
                    dino_in[static_cast<size_t>(c) * HW + i] =
                        (rgb01[static_cast<size_t>(i) * 3 + c] - kDinoMean[c]) / kDinoStd[c];
                }
            }
            brotensor::Tensor dino_px = brotensor::Tensor::from_host_on(
                w->dino->device(), dino_in.data(), 1, 3 * HW);
            prof.stage("dino input prep (host)");
            auto dino_out = w->dino->encode(dino_px, kCanvas, kCanvas);
            brotensor::sync_all();
            prof.stage("dinov3 encode");

            if (cancelled()) {
                ObjectBuilder b;
                b.set("cancelled", true);
                return b.build();
            }

            // feature1 = an affine-free LayerNorm over the channels of the
            // (already HF-normed) DINOv3 output — the reference's
            // F.layer_norm(dinov3_feat, [-1]). Done on the device in FP32
            // (last_hidden_state is always FP32), then cast to the compute
            // dtype.
            const brotensor::Tensor& hs = dino_out.last_hidden_state;
            if (hs.cols != D1 || hs.rows != K) {
                throw std::runtime_error("DINOv3 features are " + std::to_string(hs.rows) + "x" +
                                         std::to_string(hs.cols) + ", expected " +
                                         std::to_string(K) + "x" + std::to_string(D1));
            }
            std::vector<float> ones(static_cast<size_t>(D1), 1.0f);
            brotensor::Tensor g = brotensor::Tensor::from_host_on(hs.device, ones.data(), D1, 1);
            brotensor::Tensor normed;
            brotensor::layernorm_forward_inference_batched(hs, g, normed, 1e-5f);
            if (brotensor::compute_dtype() == brotensor::Dtype::FP16) {
                brotensor::cast(normed, feature1, brotensor::Dtype::FP16);
            } else {
                feature1 = std::move(normed);
            }
            prof.gpuStage("feature1 layernorm");
        } else {
            std::vector<float> f1(static_cast<size_t>(K) * D1, 0.0f);
            feature1 = uploadCompute(f1.data(), K, D1);
        }

        std::vector<float> vt = downloadF32(vae_tok);
        const int Tvae = vae_tok.rows;
        const int prefix = K - Tvae;
        if (prefix < 0 || vae_tok.cols != D2) {
            throw std::runtime_error("VAE tokens are " + std::to_string(Tvae) + "x" +
                                     std::to_string(vae_tok.cols) + ", expected at most " +
                                     std::to_string(K) + "x" + std::to_string(D2));
        }
        std::vector<float> f2(static_cast<size_t>(K) * D2, 0.0f);
        std::copy(vt.begin(), vt.end(), f2.begin() + static_cast<size_t>(prefix) * D2);
        brotensor::Tensor feature2 = uploadCompute(f2.data(), K, D2);
        prof.stage("feature2 assemble (host)");

        const auto& fc = w->flow->config();
        std::mt19937_64 rng(static_cast<uint64_t>(static_cast<uint32_t>(seed)));
        std::normal_distribution<float> norm(0.0f, 1.0f);
        std::vector<float> nlat(static_cast<size_t>(fc.q_token_length) * fc.in_channels);
        for (float& v : nlat) v = norm(rng);
        std::vector<float> ncam(static_cast<size_t>(fc.cam_channels));
        for (float& v : ncam) v = norm(rng);
        brotensor::Tensor noise_lat = uploadCompute(nlat.data(), fc.q_token_length, fc.in_channels);
        brotensor::Tensor noise_cam = uploadCompute(ncam.data(), 1, fc.cam_channels);

        brodiffusion::triposplat::FlowSampleOptions sopts;
        sopts.steps = steps;
        sopts.guidance_scale = guidance;
        sopts.shift = shift;
        sopts.should_cancel = cancelled;

        brotensor::Tensor latent;
        brodiffusion::triposplat::sample_latent(*w->flow, feature1, feature2, noise_lat, noise_cam, sopts, latent);
        brotensor::sync_all();
        if (prof.on) {
            char label[64];
            std::snprintf(label, sizeof label, "flow sampler (%d steps)", steps);
            prof.stage(label);
        }

        if (cancelled()) {
            ObjectBuilder b;
            b.set("cancelled", true);
            return b.build();
        }

        if (asTensor) {
            Value optsVal = args.size() > 1 ? args[1] : ev::undefined();
            Value tensorRes = tripoDecodeLatentToTensor(
                w, latent, numGaussians, static_cast<uint64_t>(static_cast<uint32_t>(seed)), optsVal);
            prof.gpuStage("octree decode -> (N,16) tensor");
            prof.total();
            return tensorRes;
        }

        brodiffusion::triposplat::GaussianSplats splats =
            w->decoder->decode(latent, numGaussians, static_cast<uint64_t>(static_cast<uint32_t>(seed)));
        prof.gpuStage("octree decode");

        // model space -> scene space (Y-up, subject facing +Z, the default
        // camera side). The model is Z-up with the subject facing +X and the
        // image's left-to-right running along +Y, so the turn is the cyclic
        // (x, y, z) -> (y, z, x): model up (+z) lands on scene +y, the face
        // (+x) on scene +z, and image-left on scene -x. That is a -120 degree
        // turn about (1,1,1); quaternions are pre-multiplied by
        // q = (-1/2, -1/2, -1/2, 1/2).
        float* P = splats.positions.data();
        float* R = splats.rotations.data();
        const size_t n = splats.count();
        for (size_t i = 0; i < n; ++i) {
            const float px = P[i * 3 + 0], py = P[i * 3 + 1], pz = P[i * 3 + 2];
            P[i * 3 + 0] = py;
            P[i * 3 + 1] = pz;
            P[i * 3 + 2] = px;
            const float qx = R[i * 4 + 0], qy = R[i * 4 + 1];
            const float qz = R[i * 4 + 2], qw = R[i * 4 + 3];
            R[i * 4 + 0] = 0.5f * (qx + qy - qz - qw);
            R[i * 4 + 1] = 0.5f * (qy + qz - qx - qw);
            R[i * 4 + 2] = 0.5f * (qz + qx - qy - qw);
            R[i * 4 + 3] = 0.5f * (qw + qx + qy + qz);
        }

        w->lastSplats = splats;
        Value result = makeSplatsResult(splats);
        prof.stage("pack typed arrays");
        prof.total();
        return result;
    } catch (const brodiffusion::triposplat::SampleCancelled&) {
        ObjectBuilder b;
        b.set("cancelled", true);
        return b.build();
    } catch (const std::exception& e) {
        _err = std::string("triposplat.generate failed: ") + e.what();
    }
    return ev::throwError(_err);
}

Value tripoGenerate(Value thisVal, std::span<const Value> args) {
    return tripoGenerateImpl(thisVal, args, false);
}

Value tripoGenerateTensor(Value thisVal, std::span<const Value> args) {
    return tripoGenerateImpl(thisVal, args, true);
}

Value tripoExportPLY(Value thisVal, std::span<const Value> args) {
    auto* w = unwrapTripoSplat(thisVal);
    if (!w) return ev::throwTypeError("TripoSplatPipeline.exportPLY: not a TripoSplatPipeline");
    if (args.empty() || !ev::isString(args[0])) {
        return ev::throwTypeError("exportPLY(path): path string required");
    }
    std::string path = ev::toUtf8(args[0]);
    if (PathRefusal r = checkWriteAccess(path)) return throwRefusal(r);
    if (!saveSplatPLY(w->lastSplats, path)) {
        return ev::throwError("exportPLY: failed to write PLY to " + path);
    }
    return ev::fromBool(true);
}

Value tripoExportSplat(Value thisVal, std::span<const Value> args) {
    auto* w = unwrapTripoSplat(thisVal);
    if (!w) return ev::throwTypeError("TripoSplatPipeline.exportSplat: not a TripoSplatPipeline");
    if (args.empty() || !ev::isString(args[0])) {
        return ev::throwTypeError("exportSplat(path): path string required");
    }
    std::string path = ev::toUtf8(args[0]);
    if (PathRefusal r = checkWriteAccess(path)) return throwRefusal(r);
    if (!saveSplatBinary(w->lastSplats, path)) {
        return ev::throwError("exportSplat: failed to write .splat to " + path);
    }
    return ev::fromBool(true);
}

Value tripoCancel(Value thisVal, std::span<const Value>) {
    auto* w = unwrapTripoSplat(thisVal);
    if (!w) return ev::throwTypeError("TripoSplatPipeline.cancel: not a TripoSplatPipeline");
    w->cancel_requested.store(true, std::memory_order_relaxed);
    return ev::undefined();
}

void decorateTripoSplatProto(ObjectBuilder& proto) {
    proto.def("generate", 2, tripoGenerate);
    proto.def("generateTensor", 2, tripoGenerateTensor);
    proto.def("imageTo3D", 2, tripoGenerate);
    proto.def("exportPLY", 1, tripoExportPLY);
    proto.def("savePly", 1, tripoExportPLY);
    proto.def("exportSplat", 1, tripoExportSplat);
    proto.def("saveSplat", 1, tripoExportSplat);
    proto.def("cancel", 0, tripoCancel);
    proto.accessor("device", [](Value thisVal, std::span<const Value>) -> Value {
        auto* w = unwrapTripoSplat(thisVal);
        if (!w) return ev::fromUtf8("CPU");
        switch (w->device.type) {
            case brotensor::DeviceType::CUDA:  return ev::fromUtf8("CUDA");
            case brotensor::DeviceType::Metal: return ev::fromUtf8("Metal");
            case brotensor::DeviceType::VULKAN: return ev::fromUtf8("Vulkan");
            default:                           return ev::fromUtf8("CPU");
        }
    });
    // True when a BiRefNet matte model was loaded — generate() can isolate
    // the subject. Lets a UI gate its "remove background" control.
    proto.accessor("backgroundRemoval", [](Value thisVal, std::span<const Value>) -> Value {
        auto* w = unwrapTripoSplat(thisVal);
        return ev::fromBool(w && w->rmbg != nullptr);
    });
}

} // namespace

void ensureTriposplatClassesInstalled() {
    g_tripoSplatClass.install("TripoSplatPipeline", 0, nullptr, decorateTripoSplatProto);
}

Value makeTriposplatNamespace() {
    ensureTriposplatClassesInstalled();
    ObjectBuilder tsp;

    tsp.def("init", 0, [](Value, std::span<const Value>) -> Value {
        {
            bool _caught = false;
            std::string _err;
            try {
            brotensor::init();
        } catch (const std::exception& e) {
                _caught = true;
                _err = std::string("triposplat.init failed: ") + e.what();
            }
            if (_caught) return ev::throwError(_err);
        }
        return ev::undefined();
    });

    tsp.def("load", 1, [](Value, std::span<const Value> args) -> Value {
        if (args.empty() || !ev::isObject(args[0])) {
            return ev::throwTypeError("load({ dinov3, vae, flow, decoder }) requires an options object");
        }

        ev::Persistent optsP(args[0]);
        enum class Kind { Absent, String, Other };
        auto readPath = [&](const char* key, std::string& out) -> Kind {
            Value v = ev::getProperty(optsP.get(), key);
            if (ev::isString(v)) {
                out = resolveDiffusionPath(ev::toUtf8(v));
                return Kind::String;
            }
            return (ev::isUndefined(v) || ev::isNull(v)) ? Kind::Absent : Kind::Other;
        };

        std::string p_dino, p_vae, p_flow, p_dec;
        Kind dinoKind = readPath("dinov3", p_dino);
        if (dinoKind == Kind::Absent) dinoKind = readPath("dino", p_dino);
        const bool haveRest = readPath("vae", p_vae) == Kind::String &&
                              readPath("flow", p_flow) == Kind::String &&
                              readPath("decoder", p_dec) == Kind::String;
        if (!haveRest || dinoKind == Kind::Other) {
            return ev::throwTypeError("load: dinov3, vae, flow and decoder paths are all required");
        }
        // Optional BiRefNet matte model for generate()'s background removal.
        std::string p_rmbg;
        const bool haveRmbg = readPath("birefnet", p_rmbg) == Kind::String;
        if (PathRefusal r = checkReadAccess({p_dino, p_vae, p_flow, p_dec, p_rmbg})) return throwRefusal(r);

        if (!p_dino.empty() && !std::filesystem::exists(p_dino)) {
            return ev::throwError("triposplat.load failed: cannot open dinov3 file " + p_dino);
        }
        if (!std::filesystem::exists(p_vae)) {
            return ev::throwError("triposplat.load failed: cannot open vae file " + p_vae);
        }
        if (!std::filesystem::exists(p_flow)) {
            return ev::throwError("triposplat.load failed: cannot open flow file " + p_flow);
        }
        if (!std::filesystem::exists(p_dec)) {
            return ev::throwError("triposplat.load failed: cannot open decoder file " + p_dec);
        }

        {
            bool _caught = false;
            std::string _err;
            try {
            brotensor::init();
            // brotensor's default device: the registered GPU, else the CPU.
            brotensor::Device device = brotensor::default_device();

            Value devVal = ev::getProperty(optsP.get(), "device");
            if (ev::isString(devVal)) {
                std::string dev = ev::toUtf8(devVal);
                if (dev == "cpu") device = brotensor::Device::CPU;
                else if (dev == "cuda") device = brotensor::Device::CUDA;
                else if (dev == "metal") device = brotensor::Device::Metal;
                else if (dev == "vulkan" || dev == "vk") device = brotensor::Device::VULKAN;
            }

            auto w = std::make_unique<TripoSplatWrapper>();
            w->device = device;

            if (!p_dino.empty() && std::filesystem::exists(p_dino)) {
                w->dino = std::make_unique<brovisionml::dinov3::Backbone>(brovisionml::dinov3::Config::vit_h());
                const std::string ext = ".safetensors";
                const bool isFile = std::filesystem::is_regular_file(p_dino) ||
                                    (p_dino.size() >= ext.size() &&
                                     p_dino.compare(p_dino.size() - ext.size(), ext.size(), ext) == 0);
                if (isFile) {
                    w->dino->load_file(p_dino);
                } else {
                    w->dino->load(p_dino);
                }
                w->dino->to(device);
            }

            w->vae = std::make_unique<brodiffusion::triposplat::Flux2VaeEncoder>();
            {
                auto f = brotensor::safetensors::File::open(p_vae);
                w->vae->load_weights(f);
            }

            w->flow = std::make_unique<brodiffusion::triposplat::FlowDiT>();
            {
                auto f = brotensor::safetensors::File::open(p_flow);
                w->flow->load_weights(f);
            }

            w->decoder = std::make_unique<brodiffusion::triposplat::OctreeGaussianDecoder>();
            {
                auto f = brotensor::safetensors::File::open(p_dec);
                w->decoder->load_weights(f);
            }

            if (haveRmbg) {
                if (!p_rmbg.empty()) {
                    if (!std::filesystem::exists(p_rmbg)) {
                        return ev::throwError("triposplat.load failed: cannot open birefnet file " + p_rmbg);
                    }
                    w->rmbg = std::make_unique<brovisionml::birefnet::BiRefNet>();
                    w->rmbg->load(p_rmbg);
                    w->rmbg->to(device);
                }
            }

            return g_tripoSplatClass.createInstance(std::move(w));
        } catch (const std::exception& e) {
                _caught = true;
                _err = std::string("triposplat.load failed: ") + e.what();
            }
            return _caught ? ev::throwError(_err) : ev::undefined();
        }
    });

    // cancel(pipeline?) — that pipeline's run, or with no argument every
    // generate() in flight in the process (the main thread's way to stop a
    // Worker's run, whose handle it cannot hold).
    tsp.def("cancel", 0, [](Value, std::span<const Value> args) -> Value {
        if (!args.empty() && !ev::isUndefined(args[0])) {
            if (auto* w = unwrapTripoSplat(args[0])) {
                w->cancel_requested.store(true, std::memory_order_relaxed);
            }
        } else {
            g_tripoCancelEpoch.fetch_add(1, std::memory_order_acq_rel);
        }
        return ev::undefined();
    });

    tsp.def("exportPLY", 2, [](Value, std::span<const Value> args) -> Value {
        if (args.size() < 2 || !ev::isString(args[1])) {
            return ev::throwTypeError("exportPLY(splats, path): splats object and path string required");
        }
        ev::Persistent arg0P(args[0]);
        std::string path = ev::toUtf8(args[1]);
        brodiffusion::triposplat::GaussianSplats splats;
        if (!parseSplatsFromValue(arg0P.get(), splats)) {
            return ev::throwTypeError("exportPLY: invalid splats object");
        }
        if (PathRefusal r = checkWriteAccess(path)) return throwRefusal(r);
        if (!saveSplatPLY(splats, path)) {
            return ev::throwError("exportPLY: failed to write PLY to " + path);
        }
        return ev::fromBool(true);
    });

    tsp.def("exportSplat", 2, [](Value, std::span<const Value> args) -> Value {
        if (args.size() < 2 || !ev::isString(args[1])) {
            return ev::throwTypeError("exportSplat(splats, path): splats object and path string required");
        }
        ev::Persistent arg0P(args[0]);
        std::string path = ev::toUtf8(args[1]);
        brodiffusion::triposplat::GaussianSplats splats;
        if (!parseSplatsFromValue(arg0P.get(), splats)) {
            return ev::throwTypeError("exportSplat: invalid splats object");
        }
        if (PathRefusal r = checkWriteAccess(path)) return throwRefusal(r);
        if (!saveSplatBinary(splats, path)) {
            return ev::throwError("exportSplat: failed to write .splat to " + path);
        }
        return ev::fromBool(true);
    });

    tsp.def("cloudToTensor", 2, tripoCloudToTensor);
    tsp.set("TripoSplatPipeline", g_tripoSplatClass.constructor());
    return tsp.build();
}

} // namespace brodiffusion::api
