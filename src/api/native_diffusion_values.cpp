// Value translation shared by the diffusion binding's translation units:
// typed-array in/out, the canvas-ready image result, tensor <-> JS object,
// the GenerateOptions option bag, and the PipelineState -> Pipeline link.

#include "host_diffusion_internal.h"
#include "api.h"

#include <brotensor/api.h>
#include <brotensor/ops/elementwise.h>

#include "embed/embed_access.h"

#include <algorithm>
#include <filesystem>
#include <system_error>

namespace brodiffusion::api {

namespace {

// Set once by the host (bro) at install time; empty in a standalone build, in
// which case every path is used exactly as the caller wrote it.
std::function<std::string(const std::string&)>& pathResolver() {
    static std::function<std::string(const std::string&)> r;
    return r;
}

} // namespace

void setPathResolver(std::function<std::string(const std::string&)> resolver) {
    pathResolver() = std::move(resolver);
}

std::string resolveDiffusionPath(const std::string& path) {
    auto& r = pathResolver();
    return r ? r(path) : path;
}

namespace {

std::string gatePath(std::string_view p) {
    std::filesystem::path fp(std::u8string(p.begin(), p.end()));
    std::error_code ec;
    std::filesystem::path abs = std::filesystem::absolute(fp, ec);
    if (ec) abs = fp;
    const std::u8string u = abs.lexically_normal().u8string();
    return std::string(u.begin(), u.end());
}

PathRefusal checkOne(ev::AccessKind kind, std::string_view p) {
    PathRefusal r;
    if (p.empty()) return r;
    r.path = gatePath(p);
    r.message = ev::checkAccess(kind, r.path);
    return r;
}

} // namespace

PathRefusal checkReadAccess(std::initializer_list<std::string_view> paths) {
    if (!ev::accessGateActive()) return {};
    for (std::string_view p : paths) {
        if (PathRefusal r = checkOne(ev::AccessKind::Read, p)) return r;
    }
    return {};
}

PathRefusal checkWriteAccess(std::string_view path) {
    if (!ev::accessGateActive()) return {};
    return checkOne(ev::AccessKind::Write, path);
}

PathRefusal checkImagesAccess(const std::vector<brodiffusion::pipeline::ConditionImage>& images) {
    if (!ev::accessGateActive()) return {};
    for (const auto& ci : images) {
        if (PathRefusal r = checkOne(ev::AccessKind::Read, ci.path)) return r;
    }
    return {};
}

PathRefusal checkImagesAccess(const brodiffusion::pipeline::GenerateOptions& o) {
    if (!ev::accessGateActive()) return {};
    if (PathRefusal r = checkReadAccess({o.init_image_path, o.mask_image_path})) return r;
    for (const auto& c : o.controls) {
        if (PathRefusal r = checkOne(ev::AccessKind::Read, c.image_path)) return r;
    }
    return checkImagesAccess(o.condition_images);
}

Value throwRefusal(const PathRefusal& refusal) {
    return ev::throwAccessError(refusal.message, "EACCES", refusal.path);
}

HostClass g_pipelineClass;
HostClass g_pipelineStateClass;

PipelineWrapper* unwrapPipeline(Value v) {
    void* ptr = g_pipelineClass.unwrap(v);
    if (!ptr) return nullptr;
    auto* w = static_cast<PipelineWrapper*>(ptr);
    return (w && w->tag == kHostPipelineTag) ? w : nullptr;
}

PipelineStateWrapper* unwrapPipelineState(Value v) {
    void* ptr = g_pipelineStateClass.unwrap(v);
    if (!ptr) return nullptr;
    auto* w = static_cast<PipelineStateWrapper*>(ptr);
    return (w && w->tag == kHostPipelineStateTag) ? w : nullptr;
}

Value makeFloat32Array(const float* data, size_t count) {
    Value arr = ev::createTypedArray(ev::elements::Float32, static_cast<uint32_t>(count));
    if (data && count > 0) {
        ev::fillTypedArray(arr, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(data), count * sizeof(float)));
    }
    return arr;
}

Value makeUint8ClampedArray(const uint8_t* data, size_t count) {
    Value arr = ev::createTypedArray(ev::elements::Uint8Clamped, static_cast<uint32_t>(count));
    if (data && count > 0) {
        ev::fillTypedArray(arr, std::span<const uint8_t>(data, count));
    }
    return arr;
}

Value makeImageResult(const std::vector<float>& nchw, int H, int W, bool includeFp32,
                      bool outputTensor) {
    if (H <= 0 || W <= 0 ||
        static_cast<size_t>(H) * static_cast<size_t>(W) > nchw.size() / 3) {
        return ev::throwRangeError("makeImageResult: invalid dimensions or truncated pixel buffer");
    }
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);
    if (outputTensor) {
        std::vector<float> rgba(static_cast<size_t>(4) * plane);
        for (size_t i = 0; i < plane; ++i) {
            for (size_t c = 0; c < 3; ++c) {
                float v = nchw[c * plane + i] * 0.5f + 0.5f;
                if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                rgba[4 * i + c] = v;
            }
            rgba[4 * i + 3] = 1.0f;
        }
        brotensor::Tensor t = brotensor::Tensor::from_host(rgba.data(), H * W, 4);
        return brotensor::api::createGpuTensorValue(std::move(t));
    }
    std::vector<uint8_t> rgba(static_cast<size_t>(4) * plane);
    for (size_t i = 0; i < plane; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            float v = (nchw[c * plane + i] * 0.5f + 0.5f) * 255.0f;
            if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
            else if (v > 255.0f) v = 255.0f;
            rgba[4 * i + c] = static_cast<uint8_t>(v + 0.5f);
        }
        rgba[4 * i + 3] = 255;
    }

    ObjectBuilder res;
    res.set("width", static_cast<double>(W));
    res.set("height", static_cast<double>(H));
    {
        ev::Persistent d(makeUint8ClampedArray(rgba.data(), rgba.size()));
        res.set("data", d.get());
    }
    if (includeFp32) {
        ev::Persistent fp(makeFloat32Array(nchw.data(), nchw.size()));
        res.set("fp32", fp.get());
    }
    return res.build();
}

bool readFloat32Array(Value val, const float*& outData, size_t& outCount) {
    outData = nullptr;
    outCount = 0;
    ev::TypedArrayInfo info = ev::typedArrayInfo(val);
    if (!info || info.elementKind != ev::elements::Float32) return false;
    outData = reinterpret_cast<const float*>(info.data);
    outCount = info.elementCount;
    return true;
}

bool readUint8Array(Value val, const uint8_t*& outData, size_t& outCount) {
    outData = nullptr;
    outCount = 0;
    ev::TypedArrayInfo info = ev::typedArrayInfo(val);
    if (!info || (info.elementKind != ev::elements::Uint8 && info.elementKind != ev::elements::Uint8Clamped)) {
        return false;
    }
    outData = reinterpret_cast<const uint8_t*>(info.data);
    outCount = info.elementCount;
    return true;
}

std::vector<float> downloadTensorFloats(const brotensor::Tensor& t) {
    if (t.dtype == brotensor::Dtype::FP16) {
        std::vector<uint16_t> bits = t.to_host_vector_fp16();
        std::vector<float> out(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) out[i] = brotensor::fp16_bits_to_fp32(bits[i]);
        return out;
    }
    if (t.dtype == brotensor::Dtype::BF16) {
        std::vector<uint16_t> bits = t.to_host_vector_bf16();
        std::vector<float> out(bits.size());
        for (size_t i = 0; i < bits.size(); ++i) out[i] = brotensor::bf16_bits_to_fp32(bits[i]);
        return out;
    }
    return t.to_host_vector();
}

bool tensorFromJs(Value v, brotensor::Tensor& out) {
    if (auto* gt = brotensor::api::getTensorFromHandle(v)) {
        if (!gt->data || gt->size() == 0) return false;
        out = gt->clone();
        return true;
    }
    if (!ev::isObject(v)) return false;
    ev::Persistent root(v);  // each read below allocates
    int rows = 0, cols = 0;
    propInt(root.get(), "rows", rows);
    propInt(root.get(), "cols", cols);
    Value dv = ev::getProperty(root.get(), "data");
    const float* fp = nullptr;
    size_t cnt = 0;
    if (!readFloat32Array(dv, fp, cnt)) return false;
    if (!fp || rows <= 0 || cols <= 0 ||
        cnt != static_cast<size_t>(rows) * static_cast<size_t>(cols)) {
        return false;
    }
    out = brotensor::Tensor::from_host(fp, rows, cols);
    return true;
}

Value tensorToJs(const brotensor::Tensor& t) {
    std::vector<float> host = downloadTensorFloats(t);
    ObjectBuilder o;
    o.set("rows", static_cast<double>(t.rows));
    o.set("cols", static_cast<double>(t.cols));
    ev::Persistent d(makeFloat32Array(host.data(), host.size()));
    o.set("data", d.get());
    return o.build();
}

Value textConditioningToJs(const brodiffusion::krea2::TextConditioning& tc) {
    ObjectBuilder o;
    {
        ev::Persistent e(tensorToJs(tc.prompt_embeds));
        o.set("embeds", e.get());
    }
    {
        ev::Persistent m(tensorToJs(tc.prompt_embeds_mask));
        o.set("mask", m.get());
    }
    return o.build();
}

brodiffusion::pipeline::GenerateOptions parseGenerateOptions(Value v) {
    brodiffusion::pipeline::GenerateOptions o;
    if (!ev::isObject(v)) {
        return o;
    }
    ev::Persistent root(v);

    propInt(root.get(), "width", o.width);
    propInt(root.get(), "height", o.height);
    propInt(root.get(), "steps", o.num_inference_steps);
    propNum(root.get(), "guidanceScale", o.guidance_scale);
    propStr(root.get(), "negativePrompt", o.negative_prompt);
    propSeed(root.get(), "seed", o.seed);

    // img2img / inpaint
    propStr(root.get(), "initImagePath", o.init_image_path);
    propNum(root.get(), "strength", o.strength);
    o.vae_encode_sample = propBool(root.get(), "vaeEncodeSample", o.vae_encode_sample);
    propStr(root.get(), "maskImagePath", o.mask_image_path);

    // noise source: 'internal' (default) or 'torch'
    {
        std::string ns;
        if (propStr(root.get(), "noiseSource", ns)) {
            if (ns == "torch") o.noise_source = brodiffusion::pipeline::NoiseSource::Torch;
            else if (ns == "internal") o.noise_source = brodiffusion::pipeline::NoiseSource::Internal;
        }
    }

    // initNoise: Float32Array of raw N(0,1) values, NCHW flat.
    {
        Value nv = ev::getProperty(root.get(), "initNoise");
        if (auto* gt = brotensor::api::getTensorFromHandle(nv)) {
            if (gt->data && gt->size() > 0) {
                o.init_noise = downloadTensorFloats(*gt);
            }
        } else {
            const float* noiseData = nullptr;
            size_t noiseCount = 0;
            if (readFloat32Array(nv, noiseData, noiseCount) && noiseCount > 0) {
                o.init_noise.assign(noiseData, noiseData + noiseCount);
            }
        }
    }

    // controls: [{ imagePath, scale?, startStep?, endStep? }, ...], one entry
    // per registered ControlNet. brodiffusion validates the count at prime.
    {
        ev::Persistent controls(ev::getProperty(root.get(), "controls"));
        const uint32_t count = arrayLength(controls.get());
        constexpr uint32_t kMaxControls = 256;
        if (count > kMaxControls) {
            ev::throwRangeError("GenerateOptions.controls length exceeds limit (" +
                                std::to_string(kMaxControls) + ")");
        }
        o.controls.reserve(std::min<uint32_t>(count, 64));
        for (uint32_t i = 0; i < count; ++i) {
            Value cEntry = ev::getElement(controls.get(), i);
            brodiffusion::pipeline::ControlNetInput ci;
            if (ev::isObject(cEntry)) {
                ev::Persistent entry(cEntry);
                propStr(entry.get(), "imagePath", ci.image_path);
                propNum(entry.get(), "scale", ci.scale);
                propNum(entry.get(), "startStep", ci.start_step);
                propNum(entry.get(), "endStep", ci.end_step);
            }
            o.controls.push_back(std::move(ci));
        }
    }

    // conditionImages: Qwen-Image 2.1's image-conditioned generation. Each
    // entry is either a path string or { path } / { pixels, width, height,
    // channels? } with pixels a planar CHW Float32Array in [0, 1]. Together
    // with outputResolution these are the whole edit surface on generate():
    // leaving width/height off (or at 0) derives the canvas from the last
    // image's aspect, as the reference pipeline does.
    {
        ev::Persistent images(ev::getProperty(root.get(), "conditionImages"));
        const uint32_t count = arrayLength(images.get());
        constexpr uint32_t kMaxConditionImages = 256;
        if (count > kMaxConditionImages) {
            ev::throwRangeError("GenerateOptions.conditionImages length exceeds limit (" +
                                std::to_string(kMaxConditionImages) + ")");
        }
        o.condition_images.reserve(std::min<uint32_t>(count, 64));
        for (uint32_t i = 0; i < count; ++i) {
            Value entry = ev::getElement(images.get(), i);
            brodiffusion::pipeline::ConditionImage ci;
            if (ev::isString(entry)) {
                ci.path = ev::toUtf8(entry);
            } else if (ev::isObject(entry)) {
                ev::Persistent e(entry);
                propStr(e.get(), "path", ci.path);
                propInt(e.get(), "width", ci.W);
                propInt(e.get(), "height", ci.H);
                propInt(e.get(), "channels", ci.channels);
                Value tv = ev::getProperty(e.get(), "tensor");
                if (auto* gt = brotensor::api::getTensorFromHandle(tv); gt && gt->data && gt->size() > 0) {
                    const auto host = downloadTensorFloats(*gt);
                    if (ci.W > 0 && ci.H > 0) {
                        const size_t plane = static_cast<size_t>(ci.W) * static_cast<size_t>(ci.H);
                        if (gt->cols == 4 && static_cast<size_t>(gt->rows) == plane) {
                            ci.channels = 3;
                            ci.pixels.resize(3 * plane);
                            for (size_t i = 0; i < plane; ++i) {
                                for (int c = 0; c < 3; ++c) {
                                    ci.pixels[static_cast<size_t>(c) * plane + i] = host[i * 4 + c];
                                }
                            }
                        } else if (gt->cols == 3 && static_cast<size_t>(gt->rows) == plane) {
                            ci.channels = 3;
                            ci.pixels.resize(3 * plane);
                            for (size_t i = 0; i < plane; ++i) {
                                for (int c = 0; c < 3; ++c) {
                                    ci.pixels[static_cast<size_t>(c) * plane + i] = host[i * 3 + c];
                                }
                            }
                        } else {
                            if (ci.channels <= 0) ci.channels = 3;
                            ci.pixels = host;
                        }
                    } else {
                        ci.pixels = host;
                    }
                } else {
                    Value pv = ev::getProperty(e.get(), "pixels");
                    const float* px = nullptr;
                    size_t n = 0;
                    if (readFloat32Array(pv, px, n) && n > 0) {
                        ci.pixels.assign(px, px + n);
                    }
                }
            }
            o.condition_images.push_back(std::move(ci));
        }
    }
    propInt(root.get(), "outputResolution", o.output_resolution);
    if (!o.condition_images.empty()) {
        // width/height default to 512 for every other path, which here would
        // silently override the aspect the caller asked to inherit. An
        // explicit number still wins; absent (or 0) means "derive it".
        Value wv = ev::getProperty(root.get(), "width");
        Value hv = ev::getProperty(root.get(), "height");
        if (!ev::isNumber(wv) || !ev::isNumber(hv)) {
            o.width = 0;
            o.height = 0;
        }
    }

    return o;
}

void resolveDerivedSize(brodiffusion::pipeline::Pipeline& p,
                        brodiffusion::pipeline::GenerateOptions& o) {
    if (o.condition_images.empty()) return;
    if (o.width > 0 && o.height > 0) return;
    p.qi21_resolve_size(o, o.width, o.height);
}

Value attachPipelineToState(Value stateVal, Value pipelineVal) {
    ev::Persistent st(stateVal);
    ev::Persistent pipe(pipelineVal);
    st.set(ev::setProperty(st.get(), "__pipeline", pipe.get()));
    return st.get();
}

PipelineWrapper* pipelineWrapperOfState(Value stateVal) {
    if (!ev::isObject(stateVal)) return nullptr;
    return unwrapPipeline(ev::getProperty(stateVal, "__pipeline"));
}

brodiffusion::pipeline::Pipeline* pipelineOfState(Value stateVal) {
    PipelineWrapper* pw = pipelineWrapperOfState(stateVal);
    return pw ? pw->pipeline.get() : nullptr;
}

} // namespace brodiffusion::api
