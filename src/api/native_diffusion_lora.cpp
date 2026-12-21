// JS bindings for bro.diffusion live UNet LoRA training, PEFT save/load, detach, and merge.

#include "host_diffusion_internal.h"
#include "embed/embed_access.h"
#include <brodiffusion/detail/compute.h>
#include <brodiffusion/unet.h>
#include <brotensor/api.h>
#include <brotensor/ops/elementwise.h>

#include <memory>
#include <string>
#include <vector>

namespace brodiffusion::api {

namespace {

inline constexpr uint32_t kHostUNetTag = 0x554E4554u; // 'UNET'

struct UNetWrapper {
    uint32_t tag = kHostUNetTag;
    std::unique_ptr<brodiffusion::unet::UNet> unet;
    brotensor::Device device = brotensor::Device::CPU;
};

HostClass g_unetClass;

UNetWrapper* unwrapUNet(Value v) {
    if (!ev::isObject(v)) return nullptr;
    auto* w = static_cast<UNetWrapper*>(g_unetClass.unwrap(v));
    return (w && w->tag == kHostUNetTag) ? w : nullptr;
}

brotensor::Tensor* reqTensor(Value v, const char* fn) {
    auto* t = brotensor::api::getTensorFromHandle(v);
    if (!t) ev::throwTypeError(std::string(fn) + ": expected GpuTensor");
    return t;
}

bool readNum(Value obj, const char* key, float& out) {
    Value v = ev::getProperty(obj, key);
    if (!ev::isNumber(v)) return false;
    out = static_cast<float>(ev::toDouble(v));
    return true;
}

void decorateUNet(ObjectBuilder& b) {
    b.accessor("hasLora", [](Value self, std::span<const Value>) {
        auto* w = unwrapUNet(self);
        return ev::fromBool(w && w->unet && w->unet->has_lora());
    });
    b.accessor("loraCount", [](Value self, std::span<const Value>) {
        auto* w = unwrapUNet(self);
        return ev::fromDouble(w && w->unet ? static_cast<double>(w->unet->lora_count()) : 0.0);
    });

    b.def("forward", 5, [](Value self, std::span<const Value> a) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.forward: invalid UNet");
        if (a.size() < 5) return ev::throwTypeError("UNet.forward(sample, H, W, timestep, ctx): 5 args required");
        auto* sample = reqTensor(a[0], "UNet.forward");
        auto* ctx = reqTensor(a[4], "UNet.forward");
        if (!sample || !ctx) return ev::undefined();
        const int H = static_cast<int>(ev::toDouble(a[1]));
        const int W = static_cast<int>(ev::toDouble(a[2]));
        const float t = static_cast<float>(ev::toDouble(a[3]));
        try {
            brotensor::DeviceScope scope(w->device);
            brotensor::Tensor sIn = sample->clone();
            brotensor::Tensor cIn = ctx->clone();
            const auto dt = w->unet->config().quantize_weights ? brotensor::Dtype::FP16 : brodiffusion::compute_dtype();
            if (sIn.dtype != dt) { brotensor::Tensor tmp; brotensor::cast(sIn, tmp, dt); sIn = std::move(tmp); }
            if (cIn.dtype != dt) { brotensor::Tensor tmp; brotensor::cast(cIn, tmp, dt); cIn = std::move(tmp); }
            brotensor::Tensor out;
            w->unet->forward(sIn, H, W, t, cIn, out);
            if (out.dtype != brotensor::Dtype::FP32) {
                brotensor::Tensor f32; brotensor::cast(out, f32, brotensor::Dtype::FP32); out = std::move(f32);
            }
            return brotensor::api::createGpuTensorValue(std::move(out));
        } catch (const std::exception& e) {
            return ev::throwError(std::string("UNet.forward: ") + e.what());
        }
    });

    b.def("attachLora", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.attachLora: invalid UNet");
        brodiffusion::unet::UNet::LoraConfig cfg;
        if (!a.empty() && ev::isObject(a[0])) {
            ev::Persistent o(a[0]);
            propInt(o.get(), "rank", cfg.rank);
            cfg.alpha = static_cast<float>(cfg.rank * 2);
            readNum(o.get(), "alpha", cfg.alpha);
            readNum(o.get(), "initScale", cfg.init_scale);
            propSeed(o.get(), "seed", cfg.seed);
            Value tv = ev::getProperty(o.get(), "targets");
            if (ev::isArray(tv)) {
                Value lenV = ev::getProperty(tv, "length");
                uint32_t n = ev::isNumber(lenV) ? static_cast<uint32_t>(ev::toDouble(lenV)) : 0u;
                for (uint32_t i = 0; i < n; ++i) {
                    Value el = ev::getElement(tv, i);
                    if (ev::isString(el)) cfg.targets.push_back(ev::toUtf8(el));
                }
            }
        }
        try {
            brotensor::DeviceScope scope(w->device);
            int count = w->unet->attach_lora(cfg);
            ObjectBuilder out;
            out.set("adaptedCount", ev::fromDouble(static_cast<double>(count)));
            out.set("rank", ev::fromDouble(static_cast<double>(cfg.rank)));
            out.set("alpha", ev::fromDouble(static_cast<double>(cfg.alpha)));
            return out.build();
        } catch (const std::exception& e) {
            return ev::throwError(std::string("UNet.attachLora: ") + e.what());
        }
    });

    b.def("detachLora", 0, [](Value self, std::span<const Value>) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.detachLora: invalid UNet");
        brotensor::DeviceScope scope(w->device);
        w->unet->detach_lora();
        return ev::undefined();
    });

    b.def("mergeLora", 0, [](Value self, std::span<const Value>) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.mergeLora: invalid UNet");
        brotensor::DeviceScope scope(w->device);
        int n = w->unet->merge_lora();
        ObjectBuilder out;
        out.set("mergedCount", ev::fromDouble(static_cast<double>(n)));
        return out.build();
    });

    b.def("saveLora", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.saveLora: invalid UNet");
        if (a.empty() || !ev::isString(a[0])) return ev::throwTypeError("UNet.saveLora(path): path required");
        const std::string resolved = ev::toUtf8(a[0]);
        if (auto ref = checkWriteAccess(resolved)) return throwRefusal(ref);
        try {
            brotensor::DeviceScope scope(w->device);
            w->unet->save_lora(resolved);
            return ev::fromUtf8(resolved);
        } catch (const std::exception& e) {
            return ev::throwError(std::string("UNet.saveLora: ") + e.what());
        }
    });

    b.def("loadLora", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.loadLora: invalid UNet");
        if (a.empty() || !ev::isString(a[0])) return ev::throwTypeError("UNet.loadLora(path): path required");
        const std::string resolved = ev::toUtf8(a[0]);
        if (auto ref = checkReadAccess({resolved})) return throwRefusal(ref);
        try {
            brotensor::DeviceScope scope(w->device);
            int n = w->unet->load_lora(resolved);
            ObjectBuilder out;
            out.set("loadedCount", ev::fromDouble(static_cast<double>(n)));
            return out.build();
        } catch (const std::exception& e) {
            return ev::throwError(std::string("UNet.loadLora: ") + e.what());
        }
    });

    b.def("trainLoraStep", 7, [](Value self, std::span<const Value> a) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.trainLoraStep: invalid UNet");
        if (a.size() < 6) {
            return ev::throwTypeError("UNet.trainLoraStep(sample, H, W, timestep, ctx, targetNoise, opts?): 6+ args required");
        }
        auto* sample = reqTensor(a[0], "UNet.trainLoraStep");
        auto* ctx = reqTensor(a[4], "UNet.trainLoraStep");
        auto* tgt = reqTensor(a[5], "UNet.trainLoraStep");
        if (!sample || !ctx || !tgt) return ev::undefined();
        const int H = static_cast<int>(ev::toDouble(a[1]));
        const int W = static_cast<int>(ev::toDouble(a[2]));
        const float ts = static_cast<float>(ev::toDouble(a[3]));

        brodiffusion::unet::UNet::LoraTrainOptions opts;
        if (a.size() >= 7 && ev::isObject(a[6])) {
            ev::Persistent o(a[6]);
            readNum(o.get(), "lr", opts.lr);
            readNum(o.get(), "beta1", opts.beta1);
            readNum(o.get(), "beta2", opts.beta2);
            readNum(o.get(), "eps", opts.eps);
            readNum(o.get(), "weightDecay", opts.weight_decay);
            readNum(o.get(), "gradClip", opts.grad_clip);
        }
        try {
            brotensor::DeviceScope scope(w->device);
            auto met = w->unet->train_lora_step(*sample, H, W, ts, *ctx, *tgt, opts);
            ObjectBuilder out;
            out.set("loss", ev::fromDouble(met.loss));
            out.set("gradNorm", ev::fromDouble(static_cast<double>(met.grad_norm)));
            out.set("step", ev::fromDouble(static_cast<double>(met.step)));
            out.set("adaptedCount", ev::fromDouble(static_cast<double>(met.adapted_count)));
            return out.build();
        } catch (const std::exception& e) {
            return ev::throwError(std::string("UNet.trainLoraStep: ") + e.what());
        }
    });

    b.def("trainLoraBatch", 2, [](Value self, std::span<const Value> a) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.trainLoraBatch: invalid UNet");
        if (a.empty() || !ev::isArray(a[0])) {
            return ev::throwTypeError("UNet.trainLoraBatch(samples, opts?): samples array required");
        }
        Value lenV = ev::getProperty(a[0], "length");
        const uint32_t n = ev::isNumber(lenV) ? static_cast<uint32_t>(ev::toDouble(lenV)) : 0u;
        if (n == 0) return ev::throwRangeError("UNet.trainLoraBatch: samples array must be non-empty");
        std::vector<brodiffusion::unet::UNet::LoraBatchSample> batch;
        batch.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            ev::Persistent item(ev::getElement(a[0], i));
            if (!ev::isObject(item.get())) {
                return ev::throwTypeError("UNet.trainLoraBatch: each sample must be { sample, height, width, timestep, ctx, targetNoise }");
            }
            auto* s = reqTensor(ev::getProperty(item.get(), "sample"), "UNet.trainLoraBatch.sample");
            auto* c = reqTensor(ev::getProperty(item.get(), "ctx"), "UNet.trainLoraBatch.ctx");
            auto* t = reqTensor(ev::getProperty(item.get(), "targetNoise"), "UNet.trainLoraBatch.targetNoise");
            if (!s || !c || !t) return ev::undefined();
            int H = 0, W = 0;
            propInt(item.get(), "height", H);
            propInt(item.get(), "width", W);
            float ts = 0.0f;
            readNum(item.get(), "timestep", ts);
            batch.push_back({s, H, W, ts, c, t});
        }
        brodiffusion::unet::UNet::LoraTrainOptions opts;
        if (a.size() >= 2 && ev::isObject(a[1])) {
            ev::Persistent o(a[1]);
            readNum(o.get(), "lr", opts.lr);
            readNum(o.get(), "beta1", opts.beta1);
            readNum(o.get(), "beta2", opts.beta2);
            readNum(o.get(), "eps", opts.eps);
            readNum(o.get(), "weightDecay", opts.weight_decay);
            readNum(o.get(), "gradClip", opts.grad_clip);
        }
        try {
            brotensor::DeviceScope scope(w->device);
            auto met = w->unet->train_lora_batch(batch, opts);
            ObjectBuilder out;
            out.set("loss", ev::fromDouble(met.loss));
            out.set("gradNorm", ev::fromDouble(static_cast<double>(met.grad_norm)));
            out.set("step", ev::fromDouble(static_cast<double>(met.step)));
            out.set("adaptedCount", ev::fromDouble(static_cast<double>(met.adapted_count)));
            out.set("batchSize", ev::fromDouble(static_cast<double>(batch.size())));
            return out.build();
        } catch (const std::exception& e) {
            return ev::throwError(std::string("UNet.trainLoraBatch: ") + e.what());
        }
    });

    b.def("evalLoss", 6, [](Value self, std::span<const Value> a) -> Value {
        auto* w = unwrapUNet(self);
        if (!w || !w->unet) return ev::throwTypeError("UNet.evalLoss: invalid UNet");
        if (a.size() < 6) return ev::throwTypeError("UNet.evalLoss(sample, H, W, timestep, ctx, targetNoise): 6 args required");
        auto* sample = reqTensor(a[0], "UNet.evalLoss");
        auto* ctx = reqTensor(a[4], "UNet.evalLoss");
        auto* tgt = reqTensor(a[5], "UNet.evalLoss");
        if (!sample || !ctx || !tgt) return ev::undefined();
        const int H = static_cast<int>(ev::toDouble(a[1]));
        const int W = static_cast<int>(ev::toDouble(a[2]));
        const float ts = static_cast<float>(ev::toDouble(a[3]));
        try {
            brotensor::DeviceScope scope(w->device);
            return ev::fromDouble(w->unet->eval_lora_loss(*sample, H, W, ts, *ctx, *tgt));
        } catch (const std::exception& e) {
            return ev::throwError(std::string("UNet.evalLoss: ") + e.what());
        }
    });
}

brodiffusion::unet::UNet* getPipelineUnet(Value self, const char* fn, brotensor::Device& devOut) {
    auto* pw = unwrapPipeline(self);
    if (!pw || !pw->pipeline) {
        ev::throwTypeError(std::string("Pipeline.") + fn + ": invalid Pipeline");
        return nullptr;
    }
    if (pw->busy.load(std::memory_order_acquire)) {
        ev::throwError(std::string("Pipeline.") + fn + ": pipeline is busy");
        return nullptr;
    }
    devOut = brotensor::default_device();
    try {
        return &pw->pipeline->unet_mut();
    } catch (const std::exception& e) {
        ev::throwError(std::string("Pipeline.") + fn + ": " + e.what());
        return nullptr;
    }
}

}  // namespace

void decoratePipelineLoraProto(ObjectBuilder& proto) {
    proto.accessor("hasLora", [](Value self, std::span<const Value>) -> Value {
        auto* pw = unwrapPipeline(self);
        if (!pw || !pw->pipeline) return ev::fromBool(false);
        try { return ev::fromBool(pw->pipeline->unet().has_lora()); } catch (...) { return ev::fromBool(false); }
    });
    proto.accessor("loraCount", [](Value self, std::span<const Value>) -> Value {
        auto* pw = unwrapPipeline(self);
        if (!pw || !pw->pipeline) return ev::fromDouble(0.0);
        try { return ev::fromDouble(static_cast<double>(pw->pipeline->unet().lora_count())); } catch (...) { return ev::fromDouble(0.0); }
    });
    proto.def("attachLora", 1, [](Value self, std::span<const Value> a) -> Value {
        brotensor::Device dev;
        auto* u = getPipelineUnet(self, "attachLora", dev);
        if (!u) return ev::undefined();
        brodiffusion::unet::UNet::LoraConfig cfg;
        if (!a.empty() && ev::isObject(a[0])) {
            ev::Persistent o(a[0]);
            propInt(o.get(), "rank", cfg.rank);
            cfg.alpha = static_cast<float>(cfg.rank * 2);
            readNum(o.get(), "alpha", cfg.alpha);
            readNum(o.get(), "initScale", cfg.init_scale);
            propSeed(o.get(), "seed", cfg.seed);
        }
        try {
            brotensor::DeviceScope scope(dev);
            int n = u->attach_lora(cfg);
            ObjectBuilder out;
            out.set("adaptedCount", ev::fromDouble(static_cast<double>(n)));
            out.set("rank", ev::fromDouble(static_cast<double>(cfg.rank)));
            out.set("alpha", ev::fromDouble(static_cast<double>(cfg.alpha)));
            return out.build();
        } catch (const std::exception& e) { return ev::throwError(std::string("Pipeline.attachLora: ") + e.what()); }
    });
    proto.def("detachLora", 0, [](Value self, std::span<const Value>) -> Value {
        brotensor::Device dev;
        auto* u = getPipelineUnet(self, "detachLora", dev);
        if (!u) return ev::undefined();
        brotensor::DeviceScope scope(dev);
        u->detach_lora();
        return ev::undefined();
    });
    proto.def("mergeLora", 0, [](Value self, std::span<const Value>) -> Value {
        brotensor::Device dev;
        auto* u = getPipelineUnet(self, "mergeLora", dev);
        if (!u) return ev::undefined();
        brotensor::DeviceScope scope(dev);
        ObjectBuilder out;
        out.set("mergedCount", ev::fromDouble(static_cast<double>(u->merge_lora())));
        return out.build();
    });
    proto.def("saveLora", 1, [](Value self, std::span<const Value> a) -> Value {
        brotensor::Device dev;
        auto* u = getPipelineUnet(self, "saveLora", dev);
        if (!u) return ev::undefined();
        if (a.empty() || !ev::isString(a[0])) return ev::throwTypeError("Pipeline.saveLora(path): path required");
        const std::string resolved = ev::toUtf8(a[0]);
        if (auto ref = checkWriteAccess(resolved)) return throwRefusal(ref);
        try { brotensor::DeviceScope scope(dev); u->save_lora(resolved); return ev::fromUtf8(resolved); }
        catch (const std::exception& e) { return ev::throwError(std::string("Pipeline.saveLora: ") + e.what()); }
    });
    proto.def("loadLora", 1, [](Value self, std::span<const Value> a) -> Value {
        brotensor::Device dev;
        auto* u = getPipelineUnet(self, "loadLora", dev);
        if (!u) return ev::undefined();
        if (a.empty() || !ev::isString(a[0])) return ev::throwTypeError("Pipeline.loadLora(path): path required");
        const std::string resolved = ev::toUtf8(a[0]);
        if (auto ref = checkReadAccess({resolved})) return throwRefusal(ref);
        try {
            brotensor::DeviceScope scope(dev);
            ObjectBuilder out;
            out.set("loadedCount", ev::fromDouble(static_cast<double>(u->load_lora(resolved))));
            return out.build();
        } catch (const std::exception& e) { return ev::throwError(std::string("Pipeline.loadLora: ") + e.what()); }
    });
    proto.def("trainLoraStep", 7, [](Value self, std::span<const Value> a) -> Value {
        brotensor::Device dev;
        auto* u = getPipelineUnet(self, "trainLoraStep", dev);
        if (!u) return ev::undefined();
        if (a.size() < 6) return ev::throwTypeError("Pipeline.trainLoraStep(sample, H, W, timestep, ctx, targetNoise, opts?)");
        auto* s = reqTensor(a[0], "Pipeline.trainLoraStep");
        auto* c = reqTensor(a[4], "Pipeline.trainLoraStep");
        auto* t = reqTensor(a[5], "Pipeline.trainLoraStep");
        if (!s || !c || !t) return ev::undefined();
        brodiffusion::unet::UNet::LoraTrainOptions opts;
        if (a.size() >= 7 && ev::isObject(a[6])) {
            ev::Persistent o(a[6]);
            readNum(o.get(), "lr", opts.lr);
            readNum(o.get(), "beta1", opts.beta1);
            readNum(o.get(), "beta2", opts.beta2);
            readNum(o.get(), "eps", opts.eps);
            readNum(o.get(), "weightDecay", opts.weight_decay);
            readNum(o.get(), "gradClip", opts.grad_clip);
        }
        try {
            brotensor::DeviceScope scope(dev);
            auto met = u->train_lora_step(*s, static_cast<int>(ev::toDouble(a[1])),
                                          static_cast<int>(ev::toDouble(a[2])),
                                          static_cast<float>(ev::toDouble(a[3])), *c, *t, opts);
            ObjectBuilder out;
            out.set("loss", ev::fromDouble(met.loss));
            out.set("gradNorm", ev::fromDouble(static_cast<double>(met.grad_norm)));
            out.set("step", ev::fromDouble(static_cast<double>(met.step)));
            out.set("adaptedCount", ev::fromDouble(static_cast<double>(met.adapted_count)));
            return out.build();
        } catch (const std::exception& e) { return ev::throwError(std::string("Pipeline.trainLoraStep: ") + e.what()); }
    });
}

void ensureUNetLoraInstalled() {
    g_unetClass.install("UNet", 0, nullptr, decorateUNet);
}

Value unetConstructor() {
    return g_unetClass.constructor();
}

Value js_createSyntheticUNet(Value, std::span<const Value> a) {
    brodiffusion::unet::UNetConfig cfg;
    cfg.in_channels = 4;
    cfg.out_channels = 4;
    cfg.block_out_channels = {16, 32};
    cfg.layers_per_block = 1;
    cfg.norm_num_groups = 4;
    cfg.cross_attention_dim = 16;
    cfg.attention_head_dim = 8;
    cfg.time_embed_dim_mult = 2;
    uint64_t seed = 42;

    if (!a.empty() && ev::isObject(a[0])) {
        ev::Persistent o(a[0]);
        propInt(o.get(), "inChannels", cfg.in_channels);
        propInt(o.get(), "outChannels", cfg.out_channels);
        propInt(o.get(), "layersPerBlock", cfg.layers_per_block);
        propInt(o.get(), "normNumGroups", cfg.norm_num_groups);
        propInt(o.get(), "crossAttentionDim", cfg.cross_attention_dim);
        propInt(o.get(), "attentionHeadDim", cfg.attention_head_dim);
        propInt(o.get(), "timeEmbedMult", cfg.time_embed_dim_mult);
        propSeed(o.get(), "seed", seed);
        Value ch = ev::getProperty(o.get(), "blockOutChannels");
        if (ev::isArray(ch)) {
            cfg.block_out_channels.clear();
            Value lenV = ev::getProperty(ch, "length");
            uint32_t n = ev::isNumber(lenV) ? static_cast<uint32_t>(ev::toDouble(lenV)) : 0u;
            for (uint32_t i = 0; i < n; ++i) {
                cfg.block_out_channels.push_back(static_cast<int>(ev::toDouble(ev::getElement(ch, i))));
            }
        }
    }
    try {
        brotensor::init();
        const brotensor::Device dev = brotensor::default_device();
        auto w = std::make_unique<UNetWrapper>();
        w->device = dev;
        {
            brotensor::DeviceScope scope(dev);
            w->unet = std::make_unique<brodiffusion::unet::UNet>(cfg);
            w->unet->init_synthetic(seed);
        }
        return g_unetClass.createInstance(std::move(w));
    } catch (const std::exception& e) {
        return ev::throwError(std::string("createSyntheticUNet: ") + e.what());
    }
}

}  // namespace brodiffusion::api
