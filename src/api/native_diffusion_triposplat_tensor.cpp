// GPU-resident canonical (N, 16) splat tensor bindings for `bro.triposplat`:
//   - `brodiffusion::api::setSharedTensorAllocator` (host zero-copy VRAM hook)
//   - `bro.triposplat.cloudToTensor(cloud, opts?)`
//   - `TripoSplatPipeline.prototype.generateTensor` decoder tail

#include "api.h"
#include "host_diffusion_internal.h"

#include <brotensor/api.h>
#include <brotensor/runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace brodiffusion::api {

namespace {

constexpr float kShC0 = 0.28209479177387814f;

std::mutex g_sharedAllocMu;
SharedTensorAllocatorFn g_sharedAlloc;

bool readOptBool(Value obj, const char* key, bool fallback) {
    if (!ev::isObject(obj)) return fallback;
    Value v = ev::getProperty(obj, key);
    if (ev::isUndefined(v) || ev::isNull(v)) return fallback;
    return ev::toBool(v);
}

bool readFloatArray(Value v, std::vector<float>& out) {
    const float* ptr = nullptr;
    size_t n = 0;
    if (readFloat32Array(v, ptr, n)) {
        out.assign(ptr, ptr + n);
        return true;
    }
    if (!ev::isObject(v)) return false;
    Value lenV = ev::getProperty(v, "length");
    if (!ev::isNumber(lenV)) return false;
    const size_t len = static_cast<size_t>(std::max(0.0, ev::toDouble(lenV)));
    out.resize(len);
    ev::Persistent root(v);
    for (size_t i = 0; i < len; ++i) {
        out[i] = static_cast<float>(ev::toDouble(ev::getElement(root.get(), static_cast<uint32_t>(i))));
    }
    return true;
}

brotensor::Tensor* extractOutSplatTensor(Value optsVal, Value& outJsVal) {
    if (!ev::isObject(optsVal)) return nullptr;
    Value ov = ev::getProperty(optsVal, "out");
    if (ev::isUndefined(ov) || ev::isNull(ov)) return nullptr;
    if (auto* t = brotensor::api::getTensorFromHandle(ov)) {
        outJsVal = ov;
        return t;
    }
    if (ev::isObject(ov)) {
        Value tv = ev::getProperty(ov, "tensor");
        if (auto* t = brotensor::api::getTensorFromHandle(tv)) {
            outJsVal = tv;
            return t;
        }
    }
    return nullptr;
}

} // namespace

void setSharedTensorAllocator(SharedTensorAllocatorFn allocator) {
    std::lock_guard<std::mutex> lk(g_sharedAllocMu);
    g_sharedAlloc = std::move(allocator);
}

Value allocateSharedSplatTensor(int rows, int cols, brotensor::Device dev, brotensor::Tensor*& outTensor) {
    outTensor = nullptr;
    SharedTensorAllocatorFn fn;
    {
        std::lock_guard<std::mutex> lk(g_sharedAllocMu);
        fn = g_sharedAlloc;
    }
    if (fn) {
        Value v = fn(rows, cols, static_cast<int>(brotensor::Dtype::FP32),
                     static_cast<int>(dev.type), dev.index);
        if (!ev::isUndefined(v) && !ev::isNull(v)) {
            if (auto* t = brotensor::api::getTensorFromHandle(v)) {
                outTensor = t;
                return v;
            }
        }
    }
    auto t = brotensor::Tensor::zeros_on(dev, rows, cols, brotensor::Dtype::FP32);
    Value v = brotensor::api::createGpuTensorValue(std::move(t));
    outTensor = brotensor::api::getTensorFromHandle(v);
    return v;
}

Value tripoDecodeLatentToTensor(TripoSplatWrapper* w,
                                const brotensor::Tensor& latent,
                                int numGaussians,
                                uint64_t seed,
                                Value optsVal) {
    const int ng = std::max(1, w->decoder->gaussians_per_point());
    const bool sceneSpace = readOptBool(optsVal, "sceneSpace", true);

    Value outJsVal = ev::undefined();
    brotensor::Tensor* outTensor = extractOutSplatTensor(optsVal, outJsVal);
    int targetCount = std::max(1, numGaussians / ng) * ng;

    if (outTensor) {
        if (outTensor->cols != 16 || outTensor->dtype != brotensor::Dtype::FP32 || outTensor->rows < ng) {
            return ev::throwTypeError(
                "triposplat.generateTensor: opts.out must be an (N, 16) FP32 GpuTensor with N >= 32");
        }
        targetCount = (outTensor->rows / ng) * ng;
    } else {
        outJsVal = allocateSharedSplatTensor(targetCount, 16, w->device, outTensor);
        if (!outTensor) {
            return ev::throwError("triposplat.generateTensor: failed to allocate (N, 16) splat tensor");
        }
    }

    ev::Persistent outRoot(outJsVal);
    w->decoder->decode_tensor(latent, targetCount, seed, *outTensor, sceneSpace);
    return outRoot.get();
}

Value tripoCloudToTensor(Value, std::span<const Value> args) {
    if (args.empty() || !ev::isObject(args[0])) {
        return ev::throwTypeError("triposplat.cloudToTensor(cloud, opts?): cloud object required");
    }
    ev::Persistent cloudRoot(args[0]);
    ev::Persistent optsRoot(args.size() > 1 ? args[1] : ev::undefined());

    std::vector<float> pos, scales, rots, opac, sh, colors;
    if (!readFloatArray(ev::getProperty(cloudRoot.get(), "positions"), pos) || pos.size() < 3 || pos.size() % 3 != 0) {
        return ev::throwTypeError("triposplat.cloudToTensor: cloud.positions (length 3*N) required");
    }
    const size_t n = pos.size() / 3;
    const bool hasScales = readFloatArray(ev::getProperty(cloudRoot.get(), "scales"), scales) && scales.size() >= n * 3;
    const bool hasRots = readFloatArray(ev::getProperty(cloudRoot.get(), "rotations"), rots) && rots.size() >= n * 4;
    const bool hasOpac = readFloatArray(ev::getProperty(cloudRoot.get(), "opacities"), opac) && opac.size() >= n;
    const bool hasColors = readFloatArray(ev::getProperty(cloudRoot.get(), "colors"), colors) && colors.size() >= n * 3;
    const bool hasSh = readFloatArray(ev::getProperty(cloudRoot.get(), "sh"), sh) && sh.size() >= n * 3;

    int shDegree = 0;
    {
        Value dv = ev::getProperty(cloudRoot.get(), "shDegree");
        if (ev::isNumber(dv)) shDegree = std::clamp(static_cast<int>(ev::toDouble(dv)), 0, 3);
    }
    const size_t shStride = static_cast<size_t>(3 * (shDegree + 1) * (shDegree + 1));

    const bool rotateToScene = readOptBool(optsRoot.get(), "rotateToScene", false);
    std::vector<float> packed(n * 16u, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float* row = &packed[i * 16u];
        float px = pos[i * 3 + 0], py = pos[i * 3 + 1], pz = pos[i * 3 + 2];
        float qx = hasRots ? rots[i * 4 + 0] : 0.0f;
        float qy = hasRots ? rots[i * 4 + 1] : 0.0f;
        float qz = hasRots ? rots[i * 4 + 2] : 0.0f;
        float qw = hasRots ? rots[i * 4 + 3] : 1.0f;
        const float qlen = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (qlen > 1e-20f) {
            qx /= qlen; qy /= qlen; qz /= qlen; qw /= qlen;
        } else {
            qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
        }
        if (rotateToScene) {
            row[0] = py; row[1] = pz; row[2] = px;
            row[8] = 0.5f * (qx + qy - qz - qw);
            row[9] = 0.5f * (qy + qz - qx - qw);
            row[10] = 0.5f * (qz + qx - qy - qw);
            row[11] = 0.5f * (qw + qx + qy + qz);
        } else {
            row[0] = px; row[1] = py; row[2] = pz;
            row[8] = qx; row[9] = qy; row[10] = qz; row[11] = qw;
        }
        row[3] = hasOpac ? std::clamp(opac[i], 0.0f, 1.0f) : 1.0f;
        row[4] = hasScales ? std::max(scales[i * 3 + 0], 1e-5f) : 0.02f;
        row[5] = hasScales ? std::max(scales[i * 3 + 1], 1e-5f) : 0.02f;
        row[6] = hasScales ? std::max(scales[i * 3 + 2], 1e-5f) : 0.02f;
        row[7] = 0.0f;
        if (hasColors) {
            row[12] = std::max(0.0f, colors[i * 3 + 0]);
            row[13] = std::max(0.0f, colors[i * 3 + 1]);
            row[14] = std::max(0.0f, colors[i * 3 + 2]);
        } else if (hasSh && sh.size() >= (i + 1) * shStride) {
            row[12] = std::max(0.0f, kShC0 * sh[i * shStride + 0] + 0.5f);
            row[13] = std::max(0.0f, kShC0 * sh[i * shStride + 1] + 0.5f);
            row[14] = std::max(0.0f, kShC0 * sh[i * shStride + 2] + 0.5f);
        } else {
            row[12] = 0.5f; row[13] = 0.5f; row[14] = 0.5f;
        }
        row[15] = 0.0f;
    }

    {
        std::string _err;
        try {
        brotensor::init();
        Value outJsVal = ev::undefined();
        brotensor::Tensor* outTensor = extractOutSplatTensor(optsRoot.get(), outJsVal);
        if (outTensor) {
            if (outTensor->rows != static_cast<int>(n) || outTensor->cols != 16 ||
                outTensor->dtype != brotensor::Dtype::FP32) {
                return ev::throwTypeError("triposplat.cloudToTensor: opts.out shape/dtype mismatch");
            }
        } else {
            brotensor::Device dev = brotensor::default_device();
            if (ev::isObject(optsRoot.get())) {
                Value dv = ev::getProperty(optsRoot.get(), "device");
                if (ev::isString(dv)) {
                    const std::string ds = ev::toUtf8(dv);
                    if (ds == "cpu") dev = brotensor::Device::CPU;
                    else if (ds == "vulkan" || ds == "vk") dev = brotensor::Device::vulkan(0);
                    else if (ds == "cuda") dev = brotensor::Device::cuda(0);
                    else if (ds == "metal") dev = brotensor::Device::metal(0);
                }
            }
            outJsVal = allocateSharedSplatTensor(static_cast<int>(n), 16, dev, outTensor);
            if (!outTensor) {
                return ev::throwError("triposplat.cloudToTensor: failed to allocate output tensor");
            }
        }
        ev::Persistent outRoot(outJsVal);
        outTensor->copy_from_host_raw(packed.data(), packed.size() * sizeof(float));
        return outRoot.get();
    } catch (const std::exception& e) {
            _err = std::string("triposplat.cloudToTensor failed: ") + e.what();
        }
        return ev::throwError(_err);
    }
}

} // namespace brodiffusion::api
