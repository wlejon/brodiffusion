// Live on-device LoRA training, PEFT/diffusers .safetensors save/load, detach,
// and in-place weight sync/merge for brodiffusion::unet::UNet.

#include "brodiffusion/unet.h"
#include "brodiffusion/detail/compute.h"
#include "brodiffusion/detail/device.h"

#include "brotensor/ops.h"
#include "brotensor/runtime.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace brodiffusion::unet {

namespace bt = ::brotensor;
namespace st = ::brotensor::safetensors;

struct UNet::LoraState {
    struct Entry {
        std::string path;        // diffusers path within UNet
        bt::Tensor* W = nullptr; // non-owning pointer into UNet layer weight
        bt::Tensor base_backup;  // original base weight (at compute dtype)
        bt::Tensor A, B;         // FP32 (rank, in), (out, rank)
        bt::Tensor mA, vA, mB, vB;
        float scale = 1.0f;
        float alpha = 1.0f;
        int rank = 0;
    };
    std::vector<Entry> entries;
    std::unordered_map<const bt::Tensor*, Entry*> by_weight;
    int step = 0;
};

namespace {

[[noreturn]] void fail_lora(const std::string& msg) {
    throw std::runtime_error("unet::UNet(lora): " + msg);
}

const bt::Tensor* to_fp32(const bt::Tensor& T, bt::Tensor& scratch) {
    if (T.dtype == bt::Dtype::FP32) return &T;
    scratch = bt::Tensor::empty_on(T.device, T.rows, T.cols, bt::Dtype::FP32);
    bt::cast(T, scratch, bt::Dtype::FP32);
    return &scratch;
}

struct GradPair { bt::Tensor dA, dB; };

// FP32 forward: Y = X @ W_base^T + b + (entry ? scale * ((X @ A^T) @ B^T) : 0)
void lin_f32_fwd(const bt::Tensor& W, const bt::Tensor* b, const UNet::LoraState::Entry* ent,
                 const bt::Tensor& X, bt::Tensor& Y) {
    bt::Tensor ws, bs, zb;
    const bt::Tensor& Wsrc = ent ? ent->base_backup : W;
    const bt::Tensor* Wf = to_fp32(Wsrc, ws);
    const bt::Tensor* bf = nullptr;
    if (b && b->size() > 0) bf = to_fp32(*b, bs);
    else { zb = bt::Tensor::zeros_on(X.device, Wsrc.rows, 1, bt::Dtype::FP32); bf = &zb; }
    Y = bt::Tensor::empty_on(X.device, X.rows, Wsrc.rows, bt::Dtype::FP32);
    bt::linear_forward_batched(*Wf, *bf, X, Y);
    if (ent) {
        auto zR = bt::Tensor::zeros_on(X.device, ent->rank, 1, bt::Dtype::FP32);
        auto zO = bt::Tensor::zeros_on(X.device, Wsrc.rows, 1, bt::Dtype::FP32);
        auto H = bt::Tensor::empty_on(X.device, X.rows, ent->rank, bt::Dtype::FP32);
        bt::linear_forward_batched(ent->A, zR, X, H);
        auto D = bt::Tensor::empty_on(X.device, X.rows, Wsrc.rows, bt::Dtype::FP32);
        bt::linear_forward_batched(ent->B, zO, H, D);
        bt::axpby_inplace(Y, D, 1.0f, ent->scale);
    }
}

void lin_f32_bwd(const bt::Tensor& W, const UNet::LoraState::Entry* ent,
                 const bt::Tensor& X, const bt::Tensor& dY, bt::Tensor& dX,
                 std::unordered_map<const UNet::LoraState::Entry*, GradPair>& gMap) {
    bt::Tensor ws;
    const bt::Tensor& Wsrc = ent ? ent->base_backup : W;
    const bt::Tensor* Wf = to_fp32(Wsrc, ws);
    dX = bt::Tensor::empty_on(X.device, X.rows, X.cols, bt::Dtype::FP32);
    bt::matmul(dY, *Wf, dX);
    if (ent) {
        auto zR = bt::Tensor::zeros_on(X.device, ent->rank, 1, bt::Dtype::FP32);
        auto H = bt::Tensor::empty_on(X.device, X.rows, ent->rank, bt::Dtype::FP32);
        bt::linear_forward_batched(ent->A, zR, X, H);
        bt::Tensor dYs = dY.clone();
        if (ent->scale != 1.0f) bt::scale_inplace(dYs, ent->scale);
        auto& gp = gMap[ent];
        if (gp.dA.size() == 0) {
            gp.dA = bt::Tensor::zeros_on(X.device, ent->A.rows, ent->A.cols, bt::Dtype::FP32);
            gp.dB = bt::Tensor::zeros_on(X.device, ent->B.rows, ent->B.cols, bt::Dtype::FP32);
        }
        auto dH = bt::Tensor::empty_on(X.device, X.rows, ent->rank, bt::Dtype::FP32);
        auto dBO = bt::Tensor::zeros_on(X.device, Wsrc.rows, 1, bt::Dtype::FP32);
        bt::linear_backward_batched(ent->B, H, dYs, dH, gp.dB, dBO);
        auto dXl = bt::Tensor::empty_on(X.device, X.rows, X.cols, bt::Dtype::FP32);
        auto dBR = bt::Tensor::zeros_on(X.device, ent->rank, 1, bt::Dtype::FP32);
        bt::linear_backward_batched(ent->A, X, dH, dXl, gp.dA, dBR);
        bt::add_inplace(dX, dXl);
    }
}

void sync_entry_to_base(UNet::LoraState::Entry& e) {
    auto delta = bt::Tensor::empty_on(e.W->device, e.B.rows, e.A.cols, bt::Dtype::FP32);
    bt::matmul(e.B, e.A, delta);
    if (e.W->dtype == bt::Dtype::FP32) {
        bt::copy_d2d(e.base_backup, 0, *e.W, 0, e.base_backup.size());
        bt::axpby_inplace(*e.W, delta, 1.0f, e.scale);
    } else {
        auto wf = bt::Tensor::empty_on(e.W->device, e.W->rows, e.W->cols, bt::Dtype::FP32);
        bt::cast(e.base_backup, wf, bt::Dtype::FP32);
        bt::axpby_inplace(wf, delta, 1.0f, e.scale);
        bt::cast(wf, *e.W, e.W->dtype);
    }
}

struct ResAct {
    bt::Tensor xIn, tembProj;
    int H = 0, W = 0;
};

void resnet_f32_fwd(const detail::Resnet& r, const bt::Tensor& tembSiluF32,
                    int H, int W, int ng, float eps,
                    const bt::Tensor& xIn, bt::Tensor& xOut, ResAct& c) {
    c.xIn = xIn; c.H = H; c.W = W;
    bt::Tensor tws, tbs;
    const bt::Tensor* tWf = to_fp32(r.temb_W, tws);
    const bt::Tensor* tbf = to_fp32(r.temb_b, tbs);
    c.tembProj = bt::Tensor::empty_on(xIn.device, 1, r.C_out, bt::Dtype::FP32);
    bt::linear_forward_batched(*tWf, *tbf, tembSiluF32, c.tembProj);
    c.tembProj.rows = r.C_out; c.tembProj.cols = 1;

    bt::Tensor g1s, b1s, w1s, bi1s, g2s, b2s, w2s, bi2s, wss, bss;
    const bt::Tensor* g1 = to_fp32(r.n1g, g1s);
    const bt::Tensor* b1 = to_fp32(r.n1b, b1s);
    const bt::Tensor* w1 = to_fp32(r.W1, w1s);
    const bt::Tensor* bi1 = to_fp32(r.b1, bi1s);
    const bt::Tensor* g2 = to_fp32(r.n2g, g2s);
    const bt::Tensor* b2 = to_fp32(r.n2b, b2s);
    const bt::Tensor* w2 = to_fp32(r.W2, w2s);
    const bt::Tensor* bi2 = to_fp32(r.b2, bi2s);
    const bt::Tensor* ws = r.has_shortcut ? to_fp32(r.Ws, wss) : nullptr;
    const bt::Tensor* bs = r.has_shortcut ? to_fp32(r.bs, bss) : nullptr;

    xOut = bt::Tensor::empty_on(xIn.device, 1, r.C_out * H * W, bt::Dtype::FP32);
    bt::resblock_forward(xIn, *g1, *b1, *w1, bi1, &c.tembProj, *g2, *b2, *w2, bi2, ws, bs,
                         1, r.C_in, r.C_out, H, W, ng, eps, xOut);
}

void resnet_f32_bwd(const detail::Resnet& r, int ng, float eps,
                    const ResAct& c, const bt::Tensor& dOut, bt::Tensor& dX) {
    bt::Tensor g1s, b1s, w1s, bi1s, g2s, b2s, w2s, bi2s, wss, bss;
    const bt::Tensor* g1 = to_fp32(r.n1g, g1s);
    const bt::Tensor* b1 = to_fp32(r.n1b, b1s);
    const bt::Tensor* w1 = to_fp32(r.W1, w1s);
    const bt::Tensor* bi1 = to_fp32(r.b1, bi1s);
    const bt::Tensor* g2 = to_fp32(r.n2g, g2s);
    const bt::Tensor* b2 = to_fp32(r.n2b, b2s);
    const bt::Tensor* w2 = to_fp32(r.W2, w2s);
    const bt::Tensor* bi2 = to_fp32(r.b2, bi2s);
    const bt::Tensor* ws = r.has_shortcut ? to_fp32(r.Ws, wss) : nullptr;
    const bt::Tensor* bs = r.has_shortcut ? to_fp32(r.bs, bss) : nullptr;

    dX = bt::Tensor::zeros_on(dOut.device, c.xIn.rows, c.xIn.cols, bt::Dtype::FP32);
    auto dG1 = bt::Tensor::zeros_on(dOut.device, g1->rows, g1->cols, bt::Dtype::FP32);
    auto dB1 = bt::Tensor::zeros_on(dOut.device, b1->rows, b1->cols, bt::Dtype::FP32);
    auto dW1 = bt::Tensor::zeros_on(dOut.device, w1->rows, w1->cols, bt::Dtype::FP32);
    auto dBi1 = bt::Tensor::zeros_on(dOut.device, bi1->rows, bi1->cols, bt::Dtype::FP32);
    auto dTs = bt::Tensor::zeros_on(dOut.device, c.tembProj.rows, c.tembProj.cols, bt::Dtype::FP32);
    auto dG2 = bt::Tensor::zeros_on(dOut.device, g2->rows, g2->cols, bt::Dtype::FP32);
    auto dB2 = bt::Tensor::zeros_on(dOut.device, b2->rows, b2->cols, bt::Dtype::FP32);
    auto dW2 = bt::Tensor::zeros_on(dOut.device, w2->rows, w2->cols, bt::Dtype::FP32);
    auto dBi2 = bt::Tensor::zeros_on(dOut.device, bi2->rows, bi2->cols, bt::Dtype::FP32);
    bt::Tensor dWs, dBs;
    if (r.has_shortcut) {
        dWs = bt::Tensor::zeros_on(dOut.device, ws->rows, ws->cols, bt::Dtype::FP32);
        dBs = bt::Tensor::zeros_on(dOut.device, bs->rows, bs->cols, bt::Dtype::FP32);
    }
    bt::resblock_backward(c.xIn, *g1, *b1, *w1, bi1, &c.tembProj, *g2, *b2, *w2, bi2, ws, bs,
                          1, r.C_in, r.C_out, c.H, c.W, ng, eps, dOut,
                          dX, dG1, dB1, dW1, &dBi1, &dTs, dG2, dB2, dW2, &dBi2,
                          r.has_shortcut ? &dWs : nullptr, r.has_shortcut ? &dBs : nullptr);
}

struct TransAct {
    bt::Tensor xIn, gn, seq, t0;
    bt::Tensor ln1, ln1Xhat, ln1Rstd, q1, k1, v1, a1, t1;
    bt::Tensor ln2, ln2Xhat, ln2Rstd, q2, k2, v2, a2, t2;
    bt::Tensor ln3, ln3Xhat, ln3Rstd, ff1Out, ffAct, t3;
    int H = 0, W = 0;
};

void trans_f32_fwd(const detail::Transformer2D& t, const bt::Tensor& ctxF32,
                   const UNet::LoraState& ls, int H, int W, int ng, float eps,
                   const bt::Tensor& xIn, bt::Tensor& xOut, TransAct& c) {
    auto findE = [&](const bt::Tensor& w) -> const UNet::LoraState::Entry* {
        auto it = ls.by_weight.find(&w);
        return it == ls.by_weight.end() ? nullptr : it->second;
    };
    c.xIn = xIn; c.H = H; c.W = W;
    bt::Tensor ggs, gbs;
    const bt::Tensor* gg = to_fp32(t.gn_g, ggs);
    const bt::Tensor* gb = to_fp32(t.gn_b, gbs);
    c.gn = bt::Tensor::empty_on(xIn.device, xIn.rows, xIn.cols, bt::Dtype::FP32);
    bt::group_norm_forward(xIn, *gg, *gb, 1, t.C, H, W, ng, 1e-6f, c.gn);
    bt::nchw_to_sequence(c.gn, 1, t.C, H, W, c.seq);
    lin_f32_fwd(t.pi_W, &t.pi_b, findE(t.pi_W), c.seq, c.t0);

    const auto& blk = t.blocks[0];
    bt::Tensor meanR, n1gs, n1bs, n2gs, n2bs, n3gs, n3bs;
    // Self-attention
    bt::layernorm_forward_batched_with_caches(c.t0, *to_fp32(blk.n1g, n1gs), *to_fp32(blk.n1b, n1bs),
                                              c.ln1, c.ln1Xhat, meanR, c.ln1Rstd, eps);
    lin_f32_fwd(blk.Wq1, nullptr, findE(blk.Wq1), c.ln1, c.q1);
    lin_f32_fwd(blk.Wk1, nullptr, findE(blk.Wk1), c.ln1, c.k1);
    lin_f32_fwd(blk.Wv1, nullptr, findE(blk.Wv1), c.ln1, c.v1);
    c.a1 = bt::Tensor::empty_on(xIn.device, c.q1.rows, c.q1.cols, bt::Dtype::FP32);
    bt::flash_attention_forward(c.q1, c.k1, c.v1, nullptr, t.num_heads, false, c.a1);
    bt::Tensor o1;
    lin_f32_fwd(blk.Wo1, &blk.bo1, findE(blk.Wo1), c.a1, o1);
    c.t1 = c.t0.clone(); bt::add_inplace(c.t1, o1);

    // Cross-attention
    bt::layernorm_forward_batched_with_caches(c.t1, *to_fp32(blk.n2g, n2gs), *to_fp32(blk.n2b, n2bs),
                                              c.ln2, c.ln2Xhat, meanR, c.ln2Rstd, eps);
    lin_f32_fwd(blk.Wq2, nullptr, findE(blk.Wq2), c.ln2, c.q2);
    lin_f32_fwd(blk.Wk2, nullptr, findE(blk.Wk2), ctxF32, c.k2);
    lin_f32_fwd(blk.Wv2, nullptr, findE(blk.Wv2), ctxF32, c.v2);
    c.a2 = bt::Tensor::empty_on(xIn.device, c.q2.rows, c.q2.cols, bt::Dtype::FP32);
    bt::flash_attention_forward(c.q2, c.k2, c.v2, nullptr, t.num_heads, false, c.a2);
    bt::Tensor o2;
    lin_f32_fwd(blk.Wo2, &blk.bo2, findE(blk.Wo2), c.a2, o2);
    c.t2 = c.t1.clone(); bt::add_inplace(c.t2, o2);

    // GEGLU FFN
    bt::layernorm_forward_batched_with_caches(c.t2, *to_fp32(blk.n3g, n3gs), *to_fp32(blk.n3b, n3bs),
                                              c.ln3, c.ln3Xhat, meanR, c.ln3Rstd, eps);
    lin_f32_fwd(blk.ff1_W, &blk.ff1_b, findE(blk.ff1_W), c.ln3, c.ff1Out);
    c.ffAct = bt::Tensor::empty_on(xIn.device, c.ff1Out.rows, c.ff1Out.cols / 2, bt::Dtype::FP32);
    bt::geglu_exact_forward(c.ff1Out, c.ffAct);
    bt::Tensor ff2Out;
    lin_f32_fwd(blk.ff2_W, &blk.ff2_b, findE(blk.ff2_W), c.ffAct, ff2Out);
    c.t3 = c.t2.clone(); bt::add_inplace(c.t3, ff2Out);

    bt::Tensor poSeq, poNchw;
    lin_f32_fwd(t.po_W, &t.po_b, findE(t.po_W), c.t3, poSeq);
    bt::sequence_to_nchw(poSeq, 1, t.C, H, W, poNchw);
    xOut = xIn.clone();
    bt::add_inplace(xOut, poNchw);
}

void trans_f32_bwd(const detail::Transformer2D& t, const bt::Tensor& ctxF32,
                   const UNet::LoraState& ls, int ng, float /*eps*/,
                   const TransAct& c, const bt::Tensor& dOut, bt::Tensor& dX,
                   std::unordered_map<const UNet::LoraState::Entry*, GradPair>& gMap) {
    auto findE = [&](const bt::Tensor& w) -> const UNet::LoraState::Entry* {
        auto it = ls.by_weight.find(&w);
        return it == ls.by_weight.end() ? nullptr : it->second;
    };
    const auto& blk = t.blocks[0];
    bt::Tensor dPoSeq;
    bt::nchw_to_sequence(dOut, 1, t.C, c.H, c.W, dPoSeq);
    bt::Tensor dT3;
    lin_f32_bwd(t.po_W, findE(t.po_W), c.t3, dPoSeq, dT3, gMap);

    // GEGLU FFN bwd
    bt::Tensor dFfAct, dFf1Out, dLn3, dT2norm, n3gs;
    lin_f32_bwd(blk.ff2_W, findE(blk.ff2_W), c.ffAct, dT3, dFfAct, gMap);
    dFf1Out = bt::Tensor::empty_on(dOut.device, c.ff1Out.rows, c.ff1Out.cols, bt::Dtype::FP32);
    bt::geglu_exact_backward(c.ff1Out, dFfAct, dFf1Out);
    lin_f32_bwd(blk.ff1_W, findE(blk.ff1_W), c.ln3, dFf1Out, dLn3, gMap);
    const bt::Tensor* g3 = to_fp32(blk.n3g, n3gs);
    auto dG3 = bt::Tensor::zeros_on(dOut.device, g3->rows, g3->cols, bt::Dtype::FP32);
    auto dB3 = bt::Tensor::zeros_on(dOut.device, g3->rows, g3->cols, bt::Dtype::FP32);
    bt::layernorm_backward_batched_with_caches(dLn3, c.ln3Xhat, *g3, c.ln3Rstd, dT2norm, dG3, dB3);
    bt::Tensor dT2 = dT3.clone(); bt::add_inplace(dT2, dT2norm);

    // Cross-attention bwd
    bt::Tensor dA2, dQ2, dK2, dV2, dLn2, dCtxDummyK, dCtxDummyV, dT1norm, n2gs;
    lin_f32_bwd(blk.Wo2, findE(blk.Wo2), c.a2, dT2, dA2, gMap);
    dQ2 = bt::Tensor::empty_on(dOut.device, c.q2.rows, c.q2.cols, bt::Dtype::FP32);
    dK2 = bt::Tensor::empty_on(dOut.device, c.k2.rows, c.k2.cols, bt::Dtype::FP32);
    dV2 = bt::Tensor::empty_on(dOut.device, c.v2.rows, c.v2.cols, bt::Dtype::FP32);
    bt::flash_attention_backward(c.q2, c.k2, c.v2, c.a2, dA2, nullptr, t.num_heads, false, dQ2, dK2, dV2);
    lin_f32_bwd(blk.Wq2, findE(blk.Wq2), c.ln2, dQ2, dLn2, gMap);
    lin_f32_bwd(blk.Wk2, findE(blk.Wk2), ctxF32, dK2, dCtxDummyK, gMap);
    lin_f32_bwd(blk.Wv2, findE(blk.Wv2), ctxF32, dV2, dCtxDummyV, gMap);
    const bt::Tensor* g2 = to_fp32(blk.n2g, n2gs);
    auto dG2 = bt::Tensor::zeros_on(dOut.device, g2->rows, g2->cols, bt::Dtype::FP32);
    auto dB2 = bt::Tensor::zeros_on(dOut.device, g2->rows, g2->cols, bt::Dtype::FP32);
    bt::layernorm_backward_batched_with_caches(dLn2, c.ln2Xhat, *g2, c.ln2Rstd, dT1norm, dG2, dB2);
    bt::Tensor dT1 = dT2.clone(); bt::add_inplace(dT1, dT1norm);

    // Self-attention bwd
    bt::Tensor dA1, dQ1, dK1, dV1, dLn1q, dLn1k, dLn1v, dT0norm, n1gs;
    lin_f32_bwd(blk.Wo1, findE(blk.Wo1), c.a1, dT1, dA1, gMap);
    dQ1 = bt::Tensor::empty_on(dOut.device, c.q1.rows, c.q1.cols, bt::Dtype::FP32);
    dK1 = bt::Tensor::empty_on(dOut.device, c.k1.rows, c.k1.cols, bt::Dtype::FP32);
    dV1 = bt::Tensor::empty_on(dOut.device, c.v1.rows, c.v1.cols, bt::Dtype::FP32);
    bt::flash_attention_backward(c.q1, c.k1, c.v1, c.a1, dA1, nullptr, t.num_heads, false, dQ1, dK1, dV1);
    lin_f32_bwd(blk.Wq1, findE(blk.Wq1), c.ln1, dQ1, dLn1q, gMap);
    lin_f32_bwd(blk.Wk1, findE(blk.Wk1), c.ln1, dK1, dLn1k, gMap);
    lin_f32_bwd(blk.Wv1, findE(blk.Wv1), c.ln1, dV1, dLn1v, gMap);
    bt::add_inplace(dLn1q, dLn1k); bt::add_inplace(dLn1q, dLn1v);
    const bt::Tensor* g1 = to_fp32(blk.n1g, n1gs);
    auto dG1 = bt::Tensor::zeros_on(dOut.device, g1->rows, g1->cols, bt::Dtype::FP32);
    auto dB1 = bt::Tensor::zeros_on(dOut.device, g1->rows, g1->cols, bt::Dtype::FP32);
    bt::layernorm_backward_batched_with_caches(dLn1q, c.ln1Xhat, *g1, c.ln1Rstd, dT0norm, dG1, dB1);
    bt::Tensor dT0 = dT1.clone(); bt::add_inplace(dT0, dT0norm);

    bt::Tensor dSeq, dGn, dXgn, ggs;
    lin_f32_bwd(t.pi_W, findE(t.pi_W), c.seq, dT0, dSeq, gMap);
    bt::sequence_to_nchw(dSeq, 1, t.C, c.H, c.W, dGn);
    const bt::Tensor* gg = to_fp32(t.gn_g, ggs);
    dXgn = bt::Tensor::empty_on(dOut.device, c.xIn.rows, c.xIn.cols, bt::Dtype::FP32);
    auto dGg = bt::Tensor::zeros_on(dOut.device, gg->rows, gg->cols, bt::Dtype::FP32);
    auto dGb = bt::Tensor::zeros_on(dOut.device, gg->rows, gg->cols, bt::Dtype::FP32);
    bt::group_norm_backward(c.xIn, *gg, dGn, 1, t.C, c.H, c.W, ng, 1e-6f, dXgn, dGg, dGb);
    dX = dOut.clone();
    bt::add_inplace(dX, dXgn);
}

void collect_transformer_targets(const std::string& pfx, detail::Transformer2D& tr,
                                 const std::set<std::string>& wanted,
                                 std::vector<std::pair<std::string, bt::Tensor*>>& out) {
    auto add = [&](const char* role, const std::string& path, bt::Tensor& w) {
        if (wanted.count(role) && w.size() > 0) out.emplace_back(path, &w);
    };
    add("proj_in",  pfx + "proj_in",  tr.pi_W);
    add("proj_out", pfx + "proj_out", tr.po_W);
    if (!tr.blocks.empty()) {
        auto& b = tr.blocks[0];
        const std::string bp = pfx + "transformer_blocks.0.";
        add("attn1.q",   bp + "attn1.to_q",     b.Wq1);
        add("attn1.k",   bp + "attn1.to_k",     b.Wk1);
        add("attn1.v",   bp + "attn1.to_v",     b.Wv1);
        add("attn1.out", bp + "attn1.to_out.0", b.Wo1);
        add("attn2.q",   bp + "attn2.to_q",     b.Wq2);
        add("attn2.k",   bp + "attn2.to_k",     b.Wk2);
        add("attn2.v",   bp + "attn2.to_v",     b.Wv2);
        add("attn2.out", bp + "attn2.to_out.0", b.Wo2);
        add("ff1",       bp + "ff.net.0.proj",  b.ff1_W);
        add("ff2",       bp + "ff.net.2",       b.ff2_W);
    }
}

}  // namespace

void UNet::init_synthetic(uint64_t seed) {
    const bt::Device dev = bt::default_device();
    const bt::Dtype dt = brodiffusion::compute_dtype();
    std::mt19937_64 rng(seed);
    auto mkW = [&](int rows, int cols, float scale) -> bt::Tensor {
        std::uniform_real_distribution<float> dist(-scale, scale);
        std::vector<float> h(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (float& v : h) v = dist(rng);
        bt::Tensor t = bt::Tensor::from_host_on(dev, h.data(), rows, cols);
        if (dt != bt::Dtype::FP32) { bt::Tensor c = bt::Tensor::empty_on(dev, rows, cols, dt); bt::cast(t, c, dt); return c; }
        return t;
    };
    auto mkVec = [&](int len, float val) -> bt::Tensor {
        std::vector<float> h(static_cast<size_t>(len), val);
        bt::Tensor t = bt::Tensor::from_host_on(dev, h.data(), len, 1);
        if (dt != bt::Dtype::FP32) { bt::Tensor c = bt::Tensor::empty_on(dev, len, 1, dt); bt::cast(t, c, dt); return c; }
        return t;
    };
    auto initRes = [&](Resnet& r, int Cin, int Cout) {
        r.C_in = Cin; r.C_out = Cout; r.has_shortcut = (Cin != Cout);
        const float s1 = 0.15f / std::sqrt(static_cast<float>(Cin * 9));
        const float s2 = 0.15f / std::sqrt(static_cast<float>(Cout * 9));
        r.n1g = mkVec(Cin, 1.0f); r.n1b = mkVec(Cin, 0.0f);
        r.W1 = mkW(Cout, Cin * 9, s1); r.b1 = mkVec(Cout, 0.0f);
        r.temb_W = mkW(Cout, time_embed_dim_, 0.1f / std::sqrt(static_cast<float>(time_embed_dim_)));
        r.temb_b = mkVec(Cout, 0.0f);
        r.n2g = mkVec(Cout, 1.0f); r.n2b = mkVec(Cout, 0.0f);
        r.W2 = mkW(Cout, Cout * 9, s2); r.b2 = mkVec(Cout, 0.0f);
        if (r.has_shortcut) { r.Ws = mkW(Cout, Cin, 0.15f / std::sqrt(static_cast<float>(Cin))); r.bs = mkVec(Cout, 0.0f); }
    };
    auto initTr = [&](Transformer2D& tr, int C) {
        tr.C = C; tr.num_heads = C / cfg_.attention_head_dim;
        const float sC = 0.2f / std::sqrt(static_cast<float>(C));
        const float sCtx = 0.2f / std::sqrt(static_cast<float>(cfg_.cross_attention_dim));
        tr.gn_g = mkVec(C, 1.0f); tr.gn_b = mkVec(C, 0.0f);
        tr.pi_W = mkW(C, C, sC); tr.pi_b = mkVec(C, 0.0f);
        tr.po_W = mkW(C, C, sC); tr.po_b = mkVec(C, 0.0f);
        tr.blocks.resize(1);
        auto& b = tr.blocks[0];
        b.n1g = mkVec(C, 1.0f); b.n1b = mkVec(C, 0.0f);
        b.Wq1 = mkW(C, C, sC); b.Wk1 = mkW(C, C, sC); b.Wv1 = mkW(C, C, sC);
        b.Wo1 = mkW(C, C, sC); b.bo1 = mkVec(C, 0.0f);
        b.n2g = mkVec(C, 1.0f); b.n2b = mkVec(C, 0.0f);
        b.Wq2 = mkW(C, C, sC); b.Wk2 = mkW(C, cfg_.cross_attention_dim, sCtx);
        b.Wv2 = mkW(C, cfg_.cross_attention_dim, sCtx);
        b.Wo2 = mkW(C, C, sC); b.bo2 = mkVec(C, 0.0f);
        b.n3g = mkVec(C, 1.0f); b.n3b = mkVec(C, 0.0f);
        b.ff1_W = mkW(8 * C, C, sC); b.ff1_b = mkVec(8 * C, 0.0f);
        b.ff2_W = mkW(C, 4 * C, 0.2f / std::sqrt(static_cast<float>(4 * C))); b.ff2_b = mkVec(C, 0.0f);
    };

    const int firstC = cfg_.block_out_channels.front();
    const int nb = static_cast<int>(cfg_.block_out_channels.size());
    conv_in_W_ = mkW(firstC, cfg_.in_channels * 9, 0.2f / std::sqrt(static_cast<float>(cfg_.in_channels * 9)));
    conv_in_b_ = mkVec(firstC, 0.0f);
    te_l1_W_ = mkW(time_embed_dim_, freq_dim_, 0.2f / std::sqrt(static_cast<float>(freq_dim_)));
    te_l1_b_ = mkVec(time_embed_dim_, 0.0f);
    te_l2_W_ = mkW(time_embed_dim_, time_embed_dim_, 0.2f / std::sqrt(static_cast<float>(time_embed_dim_)));
    te_l2_b_ = mkVec(time_embed_dim_, 0.0f);

    std::vector<int> skipCh = {firstC};
    int curC = firstC;
    for (int i = 0; i < nb; ++i) {
        DownBlock& d = down_blocks_[static_cast<size_t>(i)];
        d.resnets.resize(static_cast<size_t>(cfg_.layers_per_block));
        if (d.has_attention) d.transformers.resize(static_cast<size_t>(cfg_.layers_per_block));
        for (int j = 0; j < cfg_.layers_per_block; ++j) {
            initRes(d.resnets[static_cast<size_t>(j)], curC, d.C_out);
            curC = d.C_out;
            if (d.has_attention) initTr(d.transformers[static_cast<size_t>(j)], curC);
            skipCh.push_back(curC);
        }
        if (d.has_downsampler) {
            d.downsampler.W = mkW(curC, curC * 9, 0.15f / std::sqrt(static_cast<float>(curC * 9)));
            d.downsampler.b = mkVec(curC, 0.0f);
            skipCh.push_back(curC);
        }
    }
    initRes(mid_.r0, curC, curC);
    initTr(mid_.t, curC);
    initRes(mid_.r1, curC, curC);

    for (int i = 0; i < nb; ++i) {
        UpBlock& u = up_blocks_[static_cast<size_t>(i)];
        const int layers = cfg_.layers_per_block + 1;
        u.resnets.resize(static_cast<size_t>(layers));
        if (u.has_attention) u.transformers.resize(static_cast<size_t>(layers));
        for (int j = 0; j < layers; ++j) {
            const int sc = skipCh.back(); skipCh.pop_back();
            initRes(u.resnets[static_cast<size_t>(j)], curC + sc, u.C_out);
            curC = u.C_out;
            if (u.has_attention) initTr(u.transformers[static_cast<size_t>(j)], curC);
        }
        if (u.has_upsampler) {
            u.upsampler.W = mkW(curC, curC * 9, 0.15f / std::sqrt(static_cast<float>(curC * 9)));
            u.upsampler.b = mkVec(curC, 0.0f);
        }
    }
    norm_out_g_ = mkVec(firstC, 1.0f); norm_out_b_ = mkVec(firstC, 0.0f);
    conv_out_W_ = mkW(cfg_.out_channels, firstC * 9, 0.15f / std::sqrt(static_cast<float>(firstC * 9)));
    conv_out_b_ = mkVec(cfg_.out_channels, 0.0f);
}

int UNet::attach_lora(const LoraConfig& cfg) {
    if (finalized_) fail_lora("attach_lora: UNet is finalized/quantized");
    if (cfg.rank <= 0) fail_lora("attach_lora: rank must be > 0");
    if (lora_state_) detach_lora();

    std::set<std::string> wanted(cfg.targets.begin(), cfg.targets.end());
    if (wanted.empty()) {
        wanted = {"attn1.q", "attn1.k", "attn1.v", "attn1.out",
                  "attn2.q", "attn2.k", "attn2.v", "attn2.out"};
    }
    std::vector<std::pair<std::string, bt::Tensor*>> found;
    for (size_t i = 0; i < down_blocks_.size(); ++i) {
        if (!down_blocks_[i].has_attention) continue;
        for (size_t j = 0; j < down_blocks_[i].transformers.size(); ++j) {
            collect_transformer_targets("down_blocks." + std::to_string(i) + ".attentions." + std::to_string(j) + ".",
                                        down_blocks_[i].transformers[j], wanted, found);
        }
    }
    collect_transformer_targets("mid_block.attentions.0.", mid_.t, wanted, found);
    for (size_t i = 0; i < up_blocks_.size(); ++i) {
        if (!up_blocks_[i].has_attention) continue;
        for (size_t j = 0; j < up_blocks_[i].transformers.size(); ++j) {
            collect_transformer_targets("up_blocks." + std::to_string(i) + ".attentions." + std::to_string(j) + ".",
                                        up_blocks_[i].transformers[j], wanted, found);
        }
    }

    auto ls = std::make_shared<LoraState>();
    ls->entries.reserve(found.size());
    std::mt19937_64 rng(cfg.seed);
    for (auto& [path, wPtr] : found) {
        LoraState::Entry e;
        e.path = path;
        e.W = wPtr;
        e.base_backup = wPtr->clone();
        e.rank = cfg.rank;
        e.alpha = cfg.alpha;
        e.scale = cfg.alpha / static_cast<float>(cfg.rank);
        const int inD = wPtr->cols, outD = wPtr->rows;
        const float bound = cfg.init_scale * std::sqrt(6.0f / static_cast<float>(inD));
        std::uniform_real_distribution<float> dist(-bound, bound);
        std::vector<float> aHost(static_cast<size_t>(cfg.rank) * static_cast<size_t>(inD));
        for (float& v : aHost) v = dist(rng);
        e.A = bt::Tensor::from_host_on(wPtr->device, aHost.data(), cfg.rank, inD);
        e.B = bt::Tensor::zeros_on(wPtr->device, outD, cfg.rank, bt::Dtype::FP32);
        e.mA = bt::Tensor::zeros_on(wPtr->device, cfg.rank, inD, bt::Dtype::FP32);
        e.vA = bt::Tensor::zeros_on(wPtr->device, cfg.rank, inD, bt::Dtype::FP32);
        e.mB = bt::Tensor::zeros_on(wPtr->device, outD, cfg.rank, bt::Dtype::FP32);
        e.vB = bt::Tensor::zeros_on(wPtr->device, outD, cfg.rank, bt::Dtype::FP32);
        ls->entries.push_back(std::move(e));
    }
    for (auto& e : ls->entries) ls->by_weight[e.W] = &e;
    const int n = static_cast<int>(ls->entries.size());
    lora_state_ = std::move(ls);
    return n;
}

bool UNet::has_lora() const { return lora_state_ && !lora_state_->entries.empty(); }
int UNet::lora_count() const { return lora_state_ ? static_cast<int>(lora_state_->entries.size()) : 0; }

void UNet::detach_lora() {
    if (!lora_state_) return;
    for (auto& e : lora_state_->entries) {
        bt::copy_d2d(e.base_backup, 0, *e.W, 0, e.base_backup.size());
    }
    lora_state_.reset();
}

int UNet::merge_lora() {
    if (!lora_state_) return 0;
    const int n = static_cast<int>(lora_state_->entries.size());
    for (auto& e : lora_state_->entries) sync_entry_to_base(e);
    lora_state_.reset();
    return n;
}

void UNet::save_lora(const std::string& safetensors_path) const {
    if (!has_lora()) fail_lora("save_lora: no LoRA attached");
    bt::sync_all();
    struct Buf { std::vector<float> data; };
    std::vector<Buf> bufs;
    std::vector<st::WriteEntry> entries;
    bufs.reserve(lora_state_->entries.size() * 3);
    for (const auto& e : lora_state_->entries) {
        auto pushT = [&](const std::string& name, const bt::Tensor& t) {
            Buf b;
            b.data.resize(static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols));
            t.copy_to_host_raw(b.data.data(), b.data.size() * sizeof(float));
            bufs.push_back(std::move(b));
            entries.push_back({name, st::Dtype::F32, {t.rows, t.cols},
                               bufs.back().data.data(), bufs.back().data.size() * sizeof(float)});
        };
        pushT("unet." + e.path + ".lora_A.weight", e.A);
        pushT("unet." + e.path + ".lora_B.weight", e.B);
        Buf ab; ab.data = {e.alpha};
        bufs.push_back(std::move(ab));
        entries.push_back({"unet." + e.path + ".alpha", st::Dtype::F32, {1},
                           bufs.back().data.data(), sizeof(float)});
    }
    st::write_file(safetensors_path, entries, {{"format", "diffusers_peft_lora_v1"}});
}

int UNet::load_lora(const std::string& safetensors_path) {
    if (finalized_) fail_lora("load_lora: UNet is finalized/quantized");
    if (lora_state_) detach_lora();
    st::File f = st::File::open(safetensors_path);
    auto ls = std::make_shared<LoraState>();
    for (const auto& tv : f.tensors()) {
        const std::string pfx = "unet.";
        const std::string sfx = ".lora_A.weight";
        if (tv.name.rfind(pfx, 0) != 0 || tv.name.size() <= pfx.size() + sfx.size()) continue;
        if (tv.name.compare(tv.name.size() - sfx.size(), sfx.size(), sfx) != 0) continue;
        const std::string path = tv.name.substr(pfx.size(), tv.name.size() - pfx.size() - sfx.size());
        bt::Tensor* wPtr = lora_target_(path);
        const st::TensorView* vB = f.find("unet." + path + ".lora_B.weight");
        if (!wPtr || !vB || tv.shape.size() != 2 || vB->shape.size() != 2) continue;
        const int r = static_cast<int>(tv.shape[0]);
        float alpha = static_cast<float>(r);
        if (const st::TensorView* vAl = f.find("unet." + path + ".alpha"); vAl && vAl->dtype == st::Dtype::F32 && vAl->nbytes >= 4) {
            std::memcpy(&alpha, vAl->data, sizeof(float));
        }
        LoraState::Entry e;
        e.path = path; e.W = wPtr; e.base_backup = wPtr->clone();
        e.rank = r; e.alpha = alpha; e.scale = alpha / static_cast<float>(r);
        st::upload_as_on(tv, r, wPtr->cols, bt::Dtype::FP32, wPtr->device, e.A);
        st::upload_as_on(*vB, wPtr->rows, r, bt::Dtype::FP32, wPtr->device, e.B);
        e.mA = bt::Tensor::zeros_on(wPtr->device, r, wPtr->cols, bt::Dtype::FP32);
        e.vA = bt::Tensor::zeros_on(wPtr->device, r, wPtr->cols, bt::Dtype::FP32);
        e.mB = bt::Tensor::zeros_on(wPtr->device, wPtr->rows, r, bt::Dtype::FP32);
        e.vB = bt::Tensor::zeros_on(wPtr->device, wPtr->rows, r, bt::Dtype::FP32);
        sync_entry_to_base(e);
        ls->entries.push_back(std::move(e));
    }
    for (auto& e : ls->entries) ls->by_weight[e.W] = &e;
    const int n = static_cast<int>(ls->entries.size());
    lora_state_ = std::move(ls);
    return n;
}

double UNet::eval_lora_loss(const bt::Tensor& sample, int H, int W, float timestep,
                            const bt::Tensor& encoder_hidden_states,
                            const bt::Tensor& target_noise) {
    bt::Tensor pred;
    bt::Tensor sIn = sample.clone();
    bt::Tensor cIn = encoder_hidden_states.clone();
    const auto dt = cfg_.quantize_weights ? bt::Dtype::FP16 : brodiffusion::compute_dtype();
    if (sIn.dtype != dt) { bt::Tensor tmp; bt::cast(sIn, tmp, dt); sIn = std::move(tmp); }
    if (cIn.dtype != dt) { bt::Tensor tmp; bt::cast(cIn, tmp, dt); cIn = std::move(tmp); }
    forward(sIn, H, W, timestep, cIn, pred);
    bt::Tensor predScratch, tgtScratch;
    const bt::Tensor& pF32 = *to_fp32(pred, predScratch);
    const bt::Tensor& tF32 = *to_fp32(target_noise, tgtScratch);
    return static_cast<double>(bt::mse_vec_forward(pF32, tF32));
}

UNet::LoraStepMetrics UNet::train_lora_step(const bt::Tensor& sample, int H, int W, float timestep,
                                            const bt::Tensor& encoder_hidden_states,
                                            const bt::Tensor& target_noise,
                                            const LoraTrainOptions& opts) {
    LoraBatchSample one{&sample, H, W, timestep, &encoder_hidden_states, &target_noise};
    return train_lora_batch({one}, opts);
}

UNet::LoraStepMetrics UNet::train_lora_batch(const std::vector<LoraBatchSample>& batch,
                                             const LoraTrainOptions& opts) {
    if (!has_lora()) fail_lora("train_lora_batch: call attach_lora() first");
    if (batch.empty()) fail_lora("train_lora_batch: batch must be non-empty");
    const int nb = static_cast<int>(cfg_.block_out_channels.size());
    const int firstC = cfg_.block_out_channels.front();
    const int ng = cfg_.norm_num_groups;
    const float eps = cfg_.eps;
    const float batchScale = 1.0f / static_cast<float>(batch.size());
    std::unordered_map<const LoraState::Entry*, GradPair> gMap;
    double totalLoss = 0.0;

    for (const auto& item : batch) {
        if (!item.sample || !item.encoder_hidden_states || !item.target_noise) {
            fail_lora("train_lora_batch: null sample/ctx/target tensor");
        }
        const bt::Tensor& sample = *item.sample;
        const int H = item.H, W = item.W;
        const float timestep = item.timestep;
        const bt::Tensor& encoder_hidden_states = *item.encoder_hidden_states;
        const bt::Tensor& target_noise = *item.target_noise;

    compute_step_inputs_(timestep, nullptr);
    bt::Tensor tsScratch, sampScratch, ctxScratch, tgtScratch;
    const bt::Tensor& tembSiluF32 = *to_fp32(block_scratch_.temb_silu, tsScratch);
    bt::Tensor tembRow = bt::Tensor::view(tembSiluF32.device, tembSiluF32.data, 1, time_embed_dim_, bt::Dtype::FP32);
    const bt::Tensor& ctxF32 = *to_fp32(encoder_hidden_states, ctxScratch);
    const bt::Tensor& tgtF32 = *to_fp32(target_noise, tgtScratch);
    bt::Tensor x = to_fp32(sample, sampScratch)->clone();

    // Forward pass saving per-stage activations for exact reverse sweep
    std::vector<bt::Tensor> skips;
    std::vector<int> skipCh;
    bt::Tensor ciWs, ciBs;
    bt::Tensor y = bt::Tensor::empty_on(x.device, 1, firstC * H * W, bt::Dtype::FP32);
    bt::conv2d_forward(x, *to_fp32(conv_in_W_, ciWs), to_fp32(conv_in_b_, ciBs),
                       1, cfg_.in_channels, H, W, firstC, 3, 3, 1, 1, 1, 1, 1, 1, 1, y);
    x = std::move(y);
    skips.push_back(x.clone()); skipCh.push_back(firstC);

    std::vector<std::vector<ResAct>> downRes(static_cast<size_t>(nb));
    std::vector<std::vector<TransAct>> downTr(static_cast<size_t>(nb));
    std::vector<std::pair<int, int>> downSizes(static_cast<size_t>(nb));
    int Hc = H, Wc = W;
    for (int i = 0; i < nb; ++i) {
        auto& d = down_blocks_[static_cast<size_t>(i)];
        downRes[static_cast<size_t>(i)].resize(static_cast<size_t>(cfg_.layers_per_block));
        if (d.has_attention) downTr[static_cast<size_t>(i)].resize(static_cast<size_t>(cfg_.layers_per_block));
        for (int j = 0; j < cfg_.layers_per_block; ++j) {
            bt::Tensor nx;
            resnet_f32_fwd(d.resnets[static_cast<size_t>(j)], tembRow, Hc, Wc, ng, eps, x, nx,
                           downRes[static_cast<size_t>(i)][static_cast<size_t>(j)]);
            x = std::move(nx);
            if (d.has_attention) {
                bt::Tensor tx;
                trans_f32_fwd(d.transformers[static_cast<size_t>(j)], ctxF32, *lora_state_, Hc, Wc, ng, eps,
                              x, tx, downTr[static_cast<size_t>(i)][static_cast<size_t>(j)]);
                x = std::move(tx);
            }
            skips.push_back(x.clone()); skipCh.push_back(d.C_out);
        }
        downSizes[static_cast<size_t>(i)] = {Hc, Wc};
        if (d.has_downsampler) {
            bt::Tensor dws, dbs;
            bt::Tensor dx = bt::Tensor::empty_on(x.device, 1, d.C_out * (Hc / 2) * (Wc / 2), bt::Dtype::FP32);
            bt::conv2d_forward(x, *to_fp32(d.downsampler.W, dws), to_fp32(d.downsampler.b, dbs),
                               1, d.C_out, Hc, Wc, d.C_out, 3, 3, 2, 2, 1, 1, 1, 1, 1, dx);
            x = std::move(dx);
            Hc /= 2; Wc /= 2;
            skips.push_back(x.clone()); skipCh.push_back(d.C_out);
        }
    }

    ResAct midR0, midR1;
    TransAct midT;
    { bt::Tensor nx; resnet_f32_fwd(mid_.r0, tembRow, Hc, Wc, ng, eps, x, nx, midR0); x = std::move(nx); }
    { bt::Tensor tx; trans_f32_fwd(mid_.t, ctxF32, *lora_state_, Hc, Wc, ng, eps, x, tx, midT); x = std::move(tx); }
    { bt::Tensor nx; resnet_f32_fwd(mid_.r1, tembRow, Hc, Wc, ng, eps, x, nx, midR1); x = std::move(nx); }

    std::vector<std::vector<ResAct>> upRes(static_cast<size_t>(nb));
    std::vector<std::vector<TransAct>> upTr(static_cast<size_t>(nb));
    std::vector<std::vector<std::pair<int, int>>> upCatCh(static_cast<size_t>(nb));
    std::vector<std::pair<int, int>> upSizes(static_cast<size_t>(nb));
    int skipCursor = static_cast<int>(skips.size()) - 1;
    for (int i = 0; i < nb; ++i) {
        auto& u = up_blocks_[static_cast<size_t>(i)];
        const int layers = cfg_.layers_per_block + 1;
        upRes[static_cast<size_t>(i)].resize(static_cast<size_t>(layers));
        if (u.has_attention) upTr[static_cast<size_t>(i)].resize(static_cast<size_t>(layers));
        upCatCh[static_cast<size_t>(i)].resize(static_cast<size_t>(layers));
        for (int j = 0; j < layers; ++j) {
            const bt::Tensor& sk = skips[static_cast<size_t>(skipCursor)];
            const int cX = x.cols / (Hc * Wc);
            const int cS = skipCh[static_cast<size_t>(skipCursor--)];
            upCatCh[static_cast<size_t>(i)][static_cast<size_t>(j)] = {cX, cS};
            bt::Tensor cat;
            bt::concat_nchw_channels({&x, &sk}, 1, Hc, Wc, {cX, cS}, cat);
            bt::Tensor nx;
            resnet_f32_fwd(u.resnets[static_cast<size_t>(j)], tembRow, Hc, Wc, ng, eps, cat, nx,
                           upRes[static_cast<size_t>(i)][static_cast<size_t>(j)]);
            x = std::move(nx);
            if (u.has_attention) {
                bt::Tensor tx;
                trans_f32_fwd(u.transformers[static_cast<size_t>(j)], ctxF32, *lora_state_, Hc, Wc, ng, eps,
                              x, tx, upTr[static_cast<size_t>(i)][static_cast<size_t>(j)]);
                x = std::move(tx);
            }
        }
        upSizes[static_cast<size_t>(i)] = {Hc, Wc};
        if (u.has_upsampler) {
            bt::Tensor us, uws, ubs;
            bt::upsample_nearest_2x(x, 1, u.C_out, Hc, Wc, us);
            bt::Tensor ux = bt::Tensor::empty_on(x.device, 1, u.C_out * (2 * Hc) * (2 * Wc), bt::Dtype::FP32);
            bt::conv2d_forward(us, *to_fp32(u.upsampler.W, uws), to_fp32(u.upsampler.b, ubs),
                               1, u.C_out, 2 * Hc, 2 * Wc, u.C_out, 3, 3, 1, 1, 1, 1, 1, 1, 1, ux);
            x = std::move(ux);
            Hc *= 2; Wc *= 2;
        }
    }

    bt::Tensor xPreOut = x;
    bt::Tensor nogs, nobs, cows, cobs;
    bt::Tensor gnOut = bt::Tensor::empty_on(x.device, x.rows, x.cols, bt::Dtype::FP32);
    bt::group_norm_forward(xPreOut, *to_fp32(norm_out_g_, nogs), *to_fp32(norm_out_b_, nobs),
                           1, firstC, Hc, Wc, ng, eps, gnOut);
    bt::Tensor siluOut = bt::Tensor::empty_on(x.device, gnOut.rows, gnOut.cols, bt::Dtype::FP32);
    bt::silu_forward(gnOut, siluOut);
    bt::Tensor pred = bt::Tensor::empty_on(x.device, 1, cfg_.out_channels * Hc * Wc, bt::Dtype::FP32);
    bt::conv2d_forward(siluOut, *to_fp32(conv_out_W_, cows), to_fp32(conv_out_b_, cobs),
                       1, firstC, Hc, Wc, cfg_.out_channels, 3, 3, 1, 1, 1, 1, 1, 1, 1, pred);

    const float loss = bt::mse_vec_forward(pred, tgtF32);
    totalLoss += static_cast<double>(loss);
    bt::Tensor dPred = bt::Tensor::empty_on(pred.device, pred.rows, pred.cols, bt::Dtype::FP32);
    bt::mse_vec_backward(pred, tgtF32, dPred);
    if (batchScale != 1.0f) bt::scale_inplace(dPred, batchScale);

    // Reverse sweep (accumulates gradients across batch samples into gMap)
    bt::Tensor dSilu = bt::Tensor::zeros_on(x.device, siluOut.rows, siluOut.cols, bt::Dtype::FP32);
    bt::conv2d_backward_input(*to_fp32(conv_out_W_, cows), dPred, 1, firstC, Hc, Wc, cfg_.out_channels,
                              3, 3, 1, 1, 1, 1, 1, 1, 1, dSilu);
    bt::Tensor dGn = bt::Tensor::empty_on(x.device, gnOut.rows, gnOut.cols, bt::Dtype::FP32);
    bt::silu_backward(gnOut, dSilu, dGn);
    bt::Tensor dX = bt::Tensor::empty_on(x.device, xPreOut.rows, xPreOut.cols, bt::Dtype::FP32);
    auto dNoG = bt::Tensor::zeros_on(x.device, firstC, 1, bt::Dtype::FP32);
    auto dNoB = bt::Tensor::zeros_on(x.device, firstC, 1, bt::Dtype::FP32);
    bt::group_norm_backward(xPreOut, *to_fp32(norm_out_g_, nogs), dGn, 1, firstC, Hc, Wc, ng, eps, dX, dNoG, dNoB);

    std::vector<bt::Tensor> dSkips(skips.size());
    int dSkipIdx = 0;
    for (int i = nb - 1; i >= 0; --i) {
        auto& u = up_blocks_[static_cast<size_t>(i)];
        auto [uH, uW] = upSizes[static_cast<size_t>(i)];
        if (u.has_upsampler) {
            bt::Tensor uws;
            bt::Tensor dUs = bt::Tensor::zeros_on(dX.device, 1, u.C_out * (2 * uH) * (2 * uW), bt::Dtype::FP32);
            bt::conv2d_backward_input(*to_fp32(u.upsampler.W, uws), dX, 1, u.C_out, 2 * uH, 2 * uW, u.C_out,
                                      3, 3, 1, 1, 1, 1, 1, 1, 1, dUs);
            bt::Tensor dUpIn;
            bt::upsample_nearest_2x_backward(dUs, 1, u.C_out, uH, uW, dUpIn);
            dX = std::move(dUpIn);
        }
        const int layers = cfg_.layers_per_block + 1;
        for (int j = layers - 1; j >= 0; --j) {
            if (u.has_attention) {
                bt::Tensor dTx;
                trans_f32_bwd(u.transformers[static_cast<size_t>(j)], ctxF32, *lora_state_, ng, eps,
                              upTr[static_cast<size_t>(i)][static_cast<size_t>(j)], dX, dTx, gMap);
                dX = std::move(dTx);
            }
            bt::Tensor dCat;
            resnet_f32_bwd(u.resnets[static_cast<size_t>(j)], ng, eps,
                           upRes[static_cast<size_t>(i)][static_cast<size_t>(j)], dX, dCat);
            auto [cX, cS] = upCatCh[static_cast<size_t>(i)][static_cast<size_t>(j)];
            bt::Tensor dMain, dSk;
            bt::concat_nchw_channels_backward(dCat, 1, uH, uW, {cX, cS}, {&dMain, &dSk});
            dSkips[static_cast<size_t>(dSkipIdx++)] = std::move(dSk);
            dX = std::move(dMain);
        }
    }

    // Mid block backward
    { bt::Tensor nx; resnet_f32_bwd(mid_.r1, ng, eps, midR1, dX, nx); dX = std::move(nx); }
    { bt::Tensor tx; trans_f32_bwd(mid_.t, ctxF32, *lora_state_, ng, eps, midT, dX, tx, gMap); dX = std::move(tx); }
    { bt::Tensor nx; resnet_f32_bwd(mid_.r0, ng, eps, midR0, dX, nx); dX = std::move(nx); }

    // Down blocks backward (popping accumulated skip gradients in reverse push order)
    int popIdx = static_cast<int>(dSkips.size()) - 1;
    for (int i = nb - 1; i >= 0; --i) {
        auto& d = down_blocks_[static_cast<size_t>(i)];
        auto [dH, dW] = downSizes[static_cast<size_t>(i)];
        if (d.has_downsampler) {
            bt::add_inplace(dX, dSkips[static_cast<size_t>(popIdx--)]);
            bt::Tensor dws;
            bt::Tensor dDownIn = bt::Tensor::zeros_on(dX.device, 1, d.C_out * dH * dW, bt::Dtype::FP32);
            bt::conv2d_backward_input(*to_fp32(d.downsampler.W, dws), dX, 1, d.C_out, dH, dW, d.C_out,
                                      3, 3, 2, 2, 1, 1, 1, 1, 1, dDownIn);
            dX = std::move(dDownIn);
        }
        for (int j = cfg_.layers_per_block - 1; j >= 0; --j) {
            bt::add_inplace(dX, dSkips[static_cast<size_t>(popIdx--)]);
            if (d.has_attention) {
                bt::Tensor dTx;
                trans_f32_bwd(d.transformers[static_cast<size_t>(j)], ctxF32, *lora_state_, ng, eps,
                              downTr[static_cast<size_t>(i)][static_cast<size_t>(j)], dX, dTx, gMap);
                dX = std::move(dTx);
            }
            bt::Tensor dRx;
            resnet_f32_bwd(d.resnets[static_cast<size_t>(j)], ng, eps,
                           downRes[static_cast<size_t>(i)][static_cast<size_t>(j)], dX, dRx);
            dX = std::move(dRx);
        }
    }
    } // end for (item : batch)

    // Global L2 grad norm, clipping, AdamW update, and instant inference-weight sync!
    double sumSq = 0.0;
    auto acc = [&](const bt::Tensor& t) {
        std::vector<float> h(static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols));
        t.copy_to_host_raw(h.data(), h.size() * sizeof(float));
        for (float v : h) sumSq += static_cast<double>(v) * static_cast<double>(v);
    };
    for (const auto& [_, gp] : gMap) { acc(gp.dA); acc(gp.dB); }
    const float gNorm = static_cast<float>(std::sqrt(sumSq));
    const float clipScale = (opts.grad_clip > 0.0f && gNorm > opts.grad_clip) ? (opts.grad_clip / gNorm) : 1.0f;

    ++lora_state_->step;
    for (auto& e : lora_state_->entries) {
        auto it = gMap.find(&e);
        if (it == gMap.end()) continue;
        auto& gp = it->second;
        if (clipScale != 1.0f) { bt::scale_inplace(gp.dA, clipScale); bt::scale_inplace(gp.dB, clipScale); }
        if (opts.weight_decay > 0.0f) {
            const float dec = 1.0f - opts.lr * opts.weight_decay;
            bt::scale_inplace(e.A, dec); bt::scale_inplace(e.B, dec);
        }
        bt::adam_step(e.A, gp.dA, e.mA, e.vA, opts.lr, opts.beta1, opts.beta2, opts.eps, lora_state_->step);
        bt::adam_step(e.B, gp.dB, e.mB, e.vB, opts.lr, opts.beta1, opts.beta2, opts.eps, lora_state_->step);
        sync_entry_to_base(e);
    }

    LoraStepMetrics m;
    m.loss = totalLoss / static_cast<double>(batch.size());
    m.grad_norm = gNorm;
    m.step = lora_state_->step;
    m.adapted_count = static_cast<int>(lora_state_->entries.size());
    return m;
}

}  // namespace brodiffusion::unet
