// Single-source Brass MIR GPU kernel (+ CPU fallback) that activates TripoSplat
// OctreeGaussianDecoder raw features (M, 480) directly into canonical (M * 32, 16)
// FP32 splat rows on GPU with zero host download:
//   [center.xyz, opacity, scale.xyz, 0, quat.xyzw, color.rgb, 0]

#include "brodiffusion/detail/splat_pack.h"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/gpu_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/target/msl_target.hpp>
#include <brass/target/ptx_target.hpp>
#include <brass/target/spirv_target.hpp>

#include <brotensor/kernel_interop.h>
#include <brotensor/ops.h>
#include <brotensor/runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace brodiffusion::detail {

namespace {

namespace bt = ::brotensor;
using brass::BasicBlock;
using brass::Builder;
using brass::Function;
using brass::Module;
using brass::Type;
using brass::Value;
using brass::codegen::KernelBuilder;

constexpr float kShC0 = 0.28209479177387814f;
constexpr float kScaleBias = -5.5194602f;    // inverse_softplus(0.004f)
constexpr float kMinKernel = 0.0009f;
constexpr float kOpacityBias = -2.19722458f; // log(0.1f / 0.9f)
constexpr float kHalfPerturbe = 0.75f;       // 0.5f * 1.5f
constexpr float kRotLr = 0.1f;

Value* load_elem(KernelBuilder& kb, Builder& b, Value* ptr, Value* idx64, bool is_fp16) {
    if (!is_fp16) return kb.load_f32_indexed(ptr, idx64);
    Value* byte_off = b.build_shl(idx64, b.build_iconst_i64(1));
    Value* p = b.build_add(ptr, byte_off);
    return kb.f16_to_f32(kb.load_u16(p, 0));
}

Value* emit_exp(Builder& b, Value* x) {
    return b.build_call("expf", Type::f32(), {x});
}

Value* emit_log(Builder& b, Value* x) {
    return b.build_call("logf", Type::f32(), {x});
}

Value* emit_sqrt(Builder& b, Value* x) {
    return b.build_call("sqrtf", Type::f32(), {x});
}

Value* emit_softplus(KernelBuilder& kb, Builder& b, Value* x) {
    auto cf = [&](float v) { return b.build_fconst_f32(v); };
    Value* clamped = kb.clamp_f32(x, cf(-88.0f), cf(20.0f));
    Value* sp = emit_log(b, b.build_add(cf(1.0f), emit_exp(b, clamped)));
    return b.build_select(b.build_sgt(x, cf(20.0f)), x, sp);
}

Value* emit_sigmoid(KernelBuilder& kb, Builder& b, Value* x) {
    auto cf = [&](float v) { return b.build_fconst_f32(v); };
    Value* nx = kb.clamp_f32(b.build_neg(x), cf(-88.0f), cf(88.0f));
    return b.build_sdiv(cf(1.0f), b.build_add(cf(1.0f), emit_exp(b, nx)));
}

Value* emit_tanh(KernelBuilder& kb, Builder& b, Value* x) {
    auto cf = [&](float v) { return b.build_fconst_f32(v); };
    Value* ax = kb.fabs(x);
    Value* neg_2ax = kb.fmax(b.build_mul(cf(-2.0f), ax), cf(-88.0f));
    Value* e = emit_exp(b, neg_2ax);
    Value* mag = b.build_sdiv(b.build_sub(cf(1.0f), e), b.build_add(cf(1.0f), e));
    return b.build_select(b.build_slt(x, cf(0.0f)), b.build_neg(mag), mag);
}

Function* build_splat_pack_mir(Module& mod, bool feats_fp16) {
    const std::string name = feats_fp16 ? "triposplat_pack_f16" : "triposplat_pack_f32";
    // Params:
    //   0: ptr points (M, 3) f32
    //   1: ptr feats  (M, oc) f16/f32
    //   2: ptr perturb (ng, 3) f32
    //   3: ptr out    (M*ng, 16) f32
    //   4: i32 M
    //   5: i32 ng
    //   6: i32 oc
    //   7: i32 base_offset_scale_bits (f32 bitcast)
    //   8: i32 scene_space (0 or 1)
    std::vector<Type> ptypes = {
        Type::ptr(), Type::ptr(), Type::ptr(), Type::ptr(),
        Type::i32(), Type::i32(), Type::i32(), Type::f32(), Type::i32(),
    };
    Function* fn = mod.create_function(name, Type::void_type(), brass::Span<const Type>(ptypes));
    KernelBuilder kb(mod, fn);
    Builder& b = kb.builder();

    BasicBlock* entry = b.append_block("entry");
    BasicBlock* hdr = b.append_block("hdr");
    BasicBlock* body = b.append_block("body");
    BasicBlock* done = b.append_block("done");
    b.position_at_end(entry);

    Value* p_pts = b.add_param(Type::ptr());
    Value* p_feats = b.add_param(Type::ptr());
    Value* p_pert = b.add_param(Type::ptr());
    Value* p_out = b.add_param(Type::ptr());
    Value* p_m = b.add_param(Type::i32());
    Value* p_ng = b.add_param(Type::i32());
    Value* p_oc = b.add_param(Type::i32());
    Value* base_os = b.add_param(Type::f32());
    Value* p_scene = b.add_param(Type::i32());

    auto ci = [&](std::int32_t v) { return b.build_iconst_i32(v); };
    auto cf = [&](float v) { return b.build_fconst_f32(v); };

    Value* total = b.build_mul(p_m, p_ng);
    Value* r_fdc = b.build_mul(p_ng, ci(3));
    Value* r_scale = b.build_mul(p_ng, ci(6));
    Value* r_rot = b.build_mul(p_ng, ci(9));
    Value* r_opac = b.build_add(r_rot, b.build_mul(p_ng, ci(4)));
    Value* r_offs = b.build_add(r_opac, p_ng);

    Value* gid = kb.global_tid_x();
    Value* stride = b.build_mul(kb.nctaid_x(), ci(256));
    b.build_br(hdr, {gid});

    b.position_at_end(hdr);
    Value* phi_i = b.add_param(Type::i32());
    b.build_br_if(b.build_ult(phi_i, total), body, done);

    b.position_at_end(body);
    Value* m = b.build_udiv(phi_i, p_ng);
    Value* g = b.build_sub(phi_i, b.build_mul(m, p_ng));
    Value* fbase = b.build_mul(m, p_oc);
    Value* pbase = b.build_mul(m, ci(3));
    Value* g3 = b.build_mul(g, ci(3));
    Value* g4 = b.build_mul(g, ci(4));

    auto f_at = [&](Value* off) {
        return load_elem(kb, b, p_feats, b.build_zext_i64(b.build_add(fbase, off)), feats_fp16);
    };
    auto pt_at = [&](std::int32_t a) {
        return kb.load_f32_indexed(p_pts, b.build_zext_i64(b.build_add(pbase, ci(a))));
    };
    auto pert_at = [&](std::int32_t a) {
        return kb.load_f32_indexed(p_pert, b.build_zext_i64(b.build_add(g3, ci(a))));
    };

    // Offset scale & model-space position
    Value* raw_offs = f_at(b.build_add(r_offs, g));
    Value* off_scale = b.build_mul(cf(kHalfPerturbe), emit_softplus(kb, b, b.build_add(raw_offs, base_os)));
    Value* pos_m[3];
    for (int a = 0; a < 3; ++a) {
        Value* raw_x = b.build_add(f_at(b.build_add(g3, ci(a))), pert_at(a));
        Value* off_a = b.build_mul(emit_tanh(kb, b, raw_x), off_scale);
        pos_m[a] = b.build_sub(b.build_add(pt_at(a), off_a), cf(0.5f));
    }

    // Scale
    Value* sc[3];
    Value* min_k2 = cf(kMinKernel * kMinKernel);
    for (int a = 0; a < 3; ++a) {
        Value* raw_s = f_at(b.build_add(r_scale, b.build_add(g3, ci(a))));
        Value* s = emit_softplus(kb, b, b.build_add(raw_s, cf(kScaleBias)));
        sc[a] = emit_sqrt(b, b.build_fma_f32(s, s, min_k2));
    }

    // Quaternion (raw wxyz -> normalized xyzw)
    Value* rw = b.build_fma_f32(f_at(b.build_add(r_rot, g4)), cf(kRotLr), cf(1.0f));
    Value* rx = b.build_mul(f_at(b.build_add(r_rot, b.build_add(g4, ci(1)))), cf(kRotLr));
    Value* ry = b.build_mul(f_at(b.build_add(r_rot, b.build_add(g4, ci(2)))), cf(kRotLr));
    Value* rz = b.build_mul(f_at(b.build_add(r_rot, b.build_add(g4, ci(3)))), cf(kRotLr));
    Value* qlen2 = b.build_fma_f32(rw, rw, b.build_fma_f32(rx, rx, b.build_fma_f32(ry, ry, b.build_mul(rz, rz))));
    Value* qlen = kb.fmax(emit_sqrt(b, qlen2), cf(1e-20f));
    Value* qx = b.build_sdiv(rx, qlen);
    Value* qy = b.build_sdiv(ry, qlen);
    Value* qz = b.build_sdiv(rz, qlen);
    Value* qw = b.build_sdiv(rw, qlen);

    // Optional model -> scene cyclic rotation
    Value* do_scene = b.build_ne(p_scene, ci(0));
    Value* px_out = b.build_select(do_scene, pos_m[1], pos_m[0]);
    Value* py_out = b.build_select(do_scene, pos_m[2], pos_m[1]);
    Value* pz_out = b.build_select(do_scene, pos_m[0], pos_m[2]);

    Value* sqx = b.build_mul(cf(0.5f), b.build_sub(b.build_sub(b.build_add(qx, qy), qz), qw));
    Value* sqy = b.build_mul(cf(0.5f), b.build_sub(b.build_sub(b.build_add(qy, qz), qx), qw));
    Value* sqz = b.build_mul(cf(0.5f), b.build_sub(b.build_sub(b.build_add(qz, qx), qy), qw));
    Value* sqw = b.build_mul(cf(0.5f), b.build_add(b.build_add(b.build_add(qw, qx), qy), qz));

    Value* qx_out = b.build_select(do_scene, sqx, qx);
    Value* qy_out = b.build_select(do_scene, sqy, qy);
    Value* qz_out = b.build_select(do_scene, sqz, qz);
    Value* qw_out = b.build_select(do_scene, sqw, qw);

    // Opacity
    Value* op = emit_sigmoid(kb, b, b.build_add(f_at(b.build_add(r_opac, g)), cf(kOpacityBias)));

    // SH DC -> evaluated linear RGB
    Value* col[3];
    for (int c = 0; c < 3; ++c) {
        Value* dc = f_at(b.build_add(r_fdc, b.build_add(g3, ci(c))));
        col[c] = kb.fmax(b.build_fma_f32(dc, cf(kShC0), cf(0.5f)), cf(0.0f));
    }

    // Store 16 floats: [pos.xyz, op, sc.xyz, 0, q.xyzw, col.rgb, 0]
    Value* obase = b.build_shl(b.build_zext_i64(phi_i), b.build_iconst_i64(4));
    auto st_out = [&](std::int64_t lane, Value* v) {
        kb.store_f32_indexed(p_out, b.build_add(obase, b.build_iconst_i64(lane)), v);
    };
    st_out(0, px_out); st_out(1, py_out); st_out(2, pz_out); st_out(3, op);
    st_out(4, sc[0]);  st_out(5, sc[1]);  st_out(6, sc[2]);  st_out(7, cf(0.0f));
    st_out(8, qx_out); st_out(9, qy_out); st_out(10, qz_out); st_out(11, qw_out);
    st_out(12, col[0]); st_out(13, col[1]); st_out(14, col[2]); st_out(15, cf(0.0f));

    b.build_br(hdr, {b.build_add(phi_i, stride)});

    b.position_at_end(done);
    b.build_ret_void();
    return fn;
}

enum class BackendKind : std::uint8_t { Vulkan = 0, Cuda = 1, Metal = 2 };

struct CompiledPack {
    brass::target::SpirvKernel spv;
    std::string ptx;
    std::string ptx_entry;
    brass::target::MslKernel msl;
};

const CompiledPack& get_pack_kernel(bool feats_fp16, BackendKind bk) {
    struct Cache {
        std::mutex mu;
        std::unordered_map<std::uint32_t, CompiledPack> map;
    };
    static auto* cache = new Cache();
    const std::uint32_t key = (static_cast<std::uint32_t>(bk) << 1) | (feats_fp16 ? 1u : 0u);
    {
        std::lock_guard<std::mutex> lk(cache->mu);
        if (auto it = cache->map.find(key); it != cache->map.end()) return it->second;
    }

    Module mod("brodiffusion_splat_pack");
    Function* fn = build_splat_pack_mir(mod, feats_fp16);
    brass::GpuOptOptions gopt;
    gopt.opt_level = 1;
    gopt.enable_fma = true;
    brass::optimize_gpu_function(*fn, mod, gopt);

    CompiledPack cp;
    if (bk == BackendKind::Vulkan) {
        brass::target::SpirvOptions opts;
        opts.stage = brass::target::SpirvStage::Compute;
        opts.local_size_x = 256;
        opts.local_size_spec_constants = false;
        cp.spv = brass::target::SpirvTarget::compile(*fn, opts);
    } else if (bk == BackendKind::Cuda) {
        brass::target::PtxOptions opts;
        opts.sm_arch = "sm_70";
        opts.ptx_version_major = 7;
        opts.ptx_version_minor = 0;
        cp.ptx = brass::target::PtxTarget::emit_function(*fn, opts);
        cp.ptx_entry = std::string(fn->name());
    } else {
        brass::target::MslOptions opts;
        opts.workgroup_x = 256;
        cp.msl = brass::target::MslTarget::compile(*fn, opts);
    }

    std::lock_guard<std::mutex> lk(cache->mu);
    auto [it, _] = cache->map.emplace(key, std::move(cp));
    return it->second;
}

float softplus_cpu(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(std::max(x, -88.0f)));
}

void pack_cpu(const bt::Tensor& points, int n_points, const bt::Tensor& feats,
              const bt::Tensor& perturb, int ng, int oc, float base_offset_scale,
              bool scene_space, bt::Tensor& out) {
    const std::vector<float> h_pts = points.to_host_vector();
    const std::vector<float> h_pert = perturb.to_host_vector();
    std::vector<float> h_feats;
    if (feats.dtype == bt::Dtype::FP16) {
        bt::Tensor f32;
        bt::cast(feats, f32, bt::Dtype::FP32);
        bt::sync_all();
        h_feats = f32.to_host_vector();
    } else {
        h_feats = feats.to_host_vector();
    }

    const int r_fdc = ng * 3, r_scale = ng * 6, r_rot = ng * 9;
    const int r_opac = r_rot + ng * 4, r_offs = r_opac + ng;
    const std::size_t total = static_cast<std::size_t>(n_points) * ng;
    std::vector<float> dst(total * 16u, 0.0f);

    for (int m = 0; m < n_points; ++m) {
        const float* f = &h_feats[static_cast<std::size_t>(m) * oc];
        const float px = h_pts[static_cast<std::size_t>(m) * 3 + 0];
        const float py = h_pts[static_cast<std::size_t>(m) * 3 + 1];
        const float pz = h_pts[static_cast<std::size_t>(m) * 3 + 2];
        for (int g = 0; g < ng; ++g) {
            const std::size_t o = static_cast<std::size_t>(m) * ng + g;
            float* row = &dst[o * 16u];
            const float os = kHalfPerturbe * softplus_cpu(f[r_offs + g] + base_offset_scale);
            float pm[3] = {
                (px + std::tanh(f[g * 3 + 0] + h_pert[g * 3 + 0]) * os) - 0.5f,
                (py + std::tanh(f[g * 3 + 1] + h_pert[g * 3 + 1]) * os) - 0.5f,
                (pz + std::tanh(f[g * 3 + 2] + h_pert[g * 3 + 2]) * os) - 0.5f,
            };
            float sc[3];
            for (int a = 0; a < 3; ++a) {
                const float s = softplus_cpu(f[r_scale + g * 3 + a] + kScaleBias);
                sc[a] = std::sqrt(s * s + kMinKernel * kMinKernel);
            }
            const float rw = f[r_rot + g * 4 + 0] * kRotLr + 1.0f;
            const float rx = f[r_rot + g * 4 + 1] * kRotLr;
            const float ry = f[r_rot + g * 4 + 2] * kRotLr;
            const float rz = f[r_rot + g * 4 + 3] * kRotLr;
            const float qlen = std::max(std::sqrt(rw * rw + rx * rx + ry * ry + rz * rz), 1e-20f);
            float qx = rx / qlen, qy = ry / qlen, qz = rz / qlen, qw = rw / qlen;
            if (scene_space) {
                row[0] = pm[1]; row[1] = pm[2]; row[2] = pm[0];
                row[8] = 0.5f * (qx + qy - qz - qw);
                row[9] = 0.5f * (qy + qz - qx - qw);
                row[10] = 0.5f * (qz + qx - qy - qw);
                row[11] = 0.5f * (qw + qx + qy + qz);
            } else {
                row[0] = pm[0]; row[1] = pm[1]; row[2] = pm[2];
                row[8] = qx; row[9] = qy; row[10] = qz; row[11] = qw;
            }
            row[3] = 1.0f / (1.0f + std::exp(-(f[r_opac + g] + kOpacityBias)));
            row[4] = sc[0]; row[5] = sc[1]; row[6] = sc[2]; row[7] = 0.0f;
            for (int c = 0; c < 3; ++c) {
                row[12 + c] = std::max(0.0f, kShC0 * f[r_fdc + g * 3 + c] + 0.5f);
            }
            row[15] = 0.0f;
        }
    }
    out.copy_from_host_raw(dst.data(), dst.size() * sizeof(float));
}

}  // namespace

void pack_triposplat_gaussians(const bt::Tensor& points,
                               int n_points,
                               const bt::Tensor& feats,
                               const bt::Tensor& perturb,
                               int num_gaussians,
                               int gs_out_channels,
                               float base_offset_scale,
                               bool scene_space,
                               bt::Tensor& out_splats_n16) {
    const int total = n_points * num_gaussians;
    if (total <= 0) return;

    if (out_splats_n16.data == nullptr || out_splats_n16.rows != total ||
        out_splats_n16.cols != 16 || out_splats_n16.dtype != bt::Dtype::FP32) {
        out_splats_n16 = bt::Tensor::zeros_on(feats.device, total, 16, bt::Dtype::FP32);
    }

    if (!out_splats_n16.device.is_gpu() || !feats.device.is_gpu() ||
        points.device != out_splats_n16.device || perturb.device != out_splats_n16.device ||
        feats.device != out_splats_n16.device) {
        pack_cpu(points, n_points, feats, perturb, num_gaussians, gs_out_channels,
                 base_offset_scale, scene_space, out_splats_n16);
        return;
    }

    const bool feats_fp16 = (feats.dtype == bt::Dtype::FP16);
    if (!feats_fp16 && feats.dtype != bt::Dtype::FP32) {
        throw std::runtime_error("pack_triposplat_gaussians: feats must be FP16 or FP32");
    }

    const bt::Device dev = out_splats_n16.device;
    const std::uint64_t a_pts = bt::interop::view(points).device_address;
    const std::uint64_t a_feats = bt::interop::view(feats).device_address;
    const std::uint64_t a_pert = bt::interop::view(perturb).device_address;
    const std::uint64_t a_out = bt::interop::view(out_splats_n16).device_address;

    const std::uint32_t u_m = static_cast<std::uint32_t>(n_points);
    const std::uint32_t u_ng = static_cast<std::uint32_t>(num_gaussians);
    const std::uint32_t u_oc = static_cast<std::uint32_t>(gs_out_channels);
    std::uint32_t u_bos = 0;
    std::memcpy(&u_bos, &base_offset_scale, 4);
    const std::uint32_t u_scene = scene_space ? 1u : 0u;
    const std::uint32_t groups = static_cast<std::uint32_t>(
        std::min<std::uint64_t>((static_cast<std::uint64_t>(total) + 255u) / 256u, 65535u));

    std::string err;
    if (dev.is_vulkan()) {
        const CompiledPack& cp = get_pack_kernel(feats_fp16, BackendKind::Vulkan);
        std::vector<std::uint8_t> push(cp.spv.push_constant_bytes, 0);
        std::memcpy(push.data() + cp.spv.params[0].offset, &a_pts, 8);
        std::memcpy(push.data() + cp.spv.params[1].offset, &a_feats, 8);
        std::memcpy(push.data() + cp.spv.params[2].offset, &a_pert, 8);
        std::memcpy(push.data() + cp.spv.params[3].offset, &a_out, 8);
        std::memcpy(push.data() + cp.spv.params[4].offset, &u_m, 4);
        std::memcpy(push.data() + cp.spv.params[5].offset, &u_ng, 4);
        std::memcpy(push.data() + cp.spv.params[6].offset, &u_oc, 4);
        std::memcpy(push.data() + cp.spv.params[7].offset, &u_bos, 4);
        std::memcpy(push.data() + cp.spv.params[8].offset, &u_scene, 4);

        bt::interop::SpirvDispatchDesc desc;
        desc.words = cp.spv.words.data();
        desc.word_count = cp.spv.words.size();
        desc.entry_name = cp.spv.entry.c_str();
        desc.local_size[0] = 256;
        desc.groups[0] = groups;
        desc.push_data = push.data();
        desc.push_bytes = static_cast<std::uint32_t>(push.size());
        desc.local_size_spec_constants = false;
        if (!bt::interop::dispatch_spirv(dev, desc, &err)) {
            throw std::runtime_error("pack_triposplat_gaussians (Vulkan): " + err);
        }
        return;
    }
    if (dev.is_cuda()) {
        const CompiledPack& cp = get_pack_kernel(feats_fp16, BackendKind::Cuda);
        std::uint64_t p0 = a_pts, p1 = a_feats, p2 = a_pert, p3 = a_out;
        std::uint32_t s0 = u_m, s1 = u_ng, s2 = u_oc, s3 = u_bos, s4 = u_scene;
        void* kparams[9] = {&p0, &p1, &p2, &p3, &s0, &s1, &s2, &s3, &s4};
        bt::interop::PtxDispatchDesc desc;
        desc.ptx = cp.ptx.data();
        desc.ptx_bytes = cp.ptx.size();
        desc.entry_name = cp.ptx_entry.c_str();
        desc.local_size[0] = 256;
        desc.groups[0] = groups;
        desc.kernel_params = kparams;
        if (!bt::interop::dispatch_ptx(dev, desc, &err)) {
            throw std::runtime_error("pack_triposplat_gaussians (CUDA): " + err);
        }
        return;
    }
    if (dev.is_metal()) {
        const CompiledPack& cp = get_pack_kernel(feats_fp16, BackendKind::Metal);
        const void* bufs[4] = {points.data, feats.data, perturb.data, out_splats_n16.data};
        std::array<std::uint8_t, 64> scalars{};
        const std::uint32_t sc[5] = {u_m, u_ng, u_oc, u_bos, u_scene};
        for (std::size_t i = 0; i < 5 && i < cp.msl.scalar_param_offsets.size(); ++i) {
            std::memcpy(scalars.data() + cp.msl.scalar_param_offsets[i], &sc[i], 4);
        }
        bt::interop::MslDispatchDesc desc;
        desc.msl = cp.msl.source.data();
        desc.msl_bytes = cp.msl.source.size();
        desc.entry_name = cp.msl.entry_name.c_str();
        desc.local_size[0] = 256;
        desc.groups[0] = groups;
        desc.buffer_ptrs = bufs;
        desc.buffer_count = 4;
        desc.scalar_data = scalars.data();
        desc.scalar_bytes = static_cast<std::uint32_t>(cp.msl.scalar_params_bytes);
        desc.scalar_buffer_index = static_cast<std::uint32_t>(cp.msl.num_buffers);
        if (!bt::interop::dispatch_msl(dev, desc, &err)) {
            throw std::runtime_error("pack_triposplat_gaussians (Metal): " + err);
        }
        return;
    }
    pack_cpu(points, n_points, feats, perturb, num_gaussians, gs_out_channels,
             base_offset_scale, scene_space, out_splats_n16);
}

}  // namespace brodiffusion::detail
