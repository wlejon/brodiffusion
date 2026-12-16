#include "brodiffusion/flow_match_scheduler.h"
#include "brodiffusion/detail/device.h"
#include "brodiffusion/detail/compute.h"
#include "brodiffusion/detail/jit_fusion.h"

#include "brotensor/jit/trace.h"
#include "brotensor/ops.h"
#include "brotensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace brodiffusion::scheduler {

namespace bt = ::brotensor;

namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("scheduler::FlowMatch: " + msg);
}

}  // namespace

FlowMatch::FlowMatch(const FlowMatchConfig& cfg) : cfg_(cfg) {
    if (cfg_.num_train_timesteps <= 0 || cfg_.num_train_timesteps > 10'000'000)
        fail("num_train_timesteps out of range");
    if (!std::isfinite(cfg_.shift) || cfg_.shift <= 0.0f)
        fail("shift must be finite and positive");
    if (!std::isfinite(cfg_.shift_terminal) || cfg_.shift_terminal < 0.0f ||
        cfg_.shift_terminal >= 1.0f)
        fail("shift_terminal must be finite and in [0, 1)");
    if (cfg_.use_dynamic_shifting) {
        if (cfg_.max_image_seq_len == cfg_.base_image_seq_len)
            fail("max_image_seq_len must differ from base_image_seq_len");
        if (!std::isfinite(cfg_.base_shift) || !std::isfinite(cfg_.max_shift))
            fail("base_shift/max_shift must be finite");
    }
}

void FlowMatch::set_timesteps(int num_inference_steps, int image_seq_len) {
    if (num_inference_steps <= 0 || num_inference_steps > 10'000'000)
        fail("num_inference_steps out of range");

    const int N = num_inference_steps;

    // 1. Raw sigmas: linspace(1.0, 1.0/N, N).
    std::vector<float> sigma_raw(static_cast<std::size_t>(N));
    if (N == 1) {
        sigma_raw[0] = 1.0f;
    } else {
        const float lo   = 1.0f / static_cast<float>(N);
        const float span = (1.0f - lo) / static_cast<float>(N - 1);
        for (int i = 0; i < N; ++i) {
            sigma_raw[static_cast<std::size_t>(i)] =
                1.0f - static_cast<float>(i) * span;
        }
    }

    // 2. Apply the resolution shift.
    std::vector<float> sigma(static_cast<std::size_t>(N));
    if (cfg_.use_dynamic_shifting) {
        // flux-dev: resolution-dependent shift mu derived from the image
        // latent token count.
        const float m = (cfg_.max_shift - cfg_.base_shift) /
                        static_cast<float>(cfg_.max_image_seq_len -
                                           cfg_.base_image_seq_len);
        const float b = cfg_.base_shift -
                        m * static_cast<float>(cfg_.base_image_seq_len);
        const float mu = std::clamp(static_cast<float>(image_seq_len) * m + b, -40.0f, 40.0f);
        const float exp_mu = std::exp(mu);
        for (int i = 0; i < N; ++i) {
            const float sr = sigma_raw[static_cast<std::size_t>(i)];
            sigma[static_cast<std::size_t>(i)] =
                exp_mu / (exp_mu + (1.0f / sr - 1.0f));
        }
    } else {
        // Static shift (flux-schnell / SD3).
        for (int i = 0; i < N; ++i) {
            const float sr = sigma_raw[static_cast<std::size_t>(i)];
            sigma[static_cast<std::size_t>(i)] =
                cfg_.shift * sr / (1.0f + (cfg_.shift - 1.0f) * sr);
        }
    }

    // 2b. Optional terminal stretch (diffusers stretch_shift_to_terminal):
    //     one_minus_z = 1 - sigmas; scale = one_minus_z[-1] / (1 - terminal);
    //     sigmas = 1 - one_minus_z / scale.
    if (cfg_.shift_terminal > 0.0f) {
        const float last = 1.0f - sigma[static_cast<std::size_t>(N) - 1];
        const float scale = last / (1.0f - cfg_.shift_terminal);
        if (scale > 0.0f && std::isfinite(scale)) {
            for (int i = 0; i < N; ++i) {
                float& s = sigma[static_cast<std::size_t>(i)];
                s = 1.0f - (1.0f - s) / scale;
            }
        }
    }

    // 3. Continuous timesteps = sigma * num_train_timesteps.
    timesteps_.resize(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        timesteps_[static_cast<std::size_t>(i)] =
            sigma[static_cast<std::size_t>(i)] *
            static_cast<float>(cfg_.num_train_timesteps);
    }

    // 4. sigmas_ of length N+1 with a trailing 0.0 (consumed by step()).
    sigmas_.resize(static_cast<std::size_t>(N) + 1);
    for (int i = 0; i < N; ++i) {
        sigmas_[static_cast<std::size_t>(i)] = sigma[static_cast<std::size_t>(i)];
    }
    sigmas_[static_cast<std::size_t>(N)] = 0.0f;
}

// Uploads sigma[i+1] - sigma[i] for the whole schedule, once, so the Euler
// step can read its coefficient from device memory. Returns false if there is
// nothing to upload, in which case the caller uses the eager path.
bool FlowMatch::device_sigma_deltas_(brotensor::Device dev) const {
    const int n = static_cast<int>(timesteps_.size());
    if (n <= 0 || sigmas_.size() < static_cast<std::size_t>(n) + 1) return false;
    if (d_sigma_dev_.rows == n && d_sigma_dev_.cols == 1 &&
        d_sigma_dev_.device == dev) {
        return true;
    }
    std::vector<float> d(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        d[static_cast<std::size_t>(i)] = sigmas_[static_cast<std::size_t>(i) + 1] -
                                         sigmas_[static_cast<std::size_t>(i)];
    }
    d_sigma_dev_ = bt::Tensor::from_host_on(dev, d.data(), n, 1);
    return true;
}

void FlowMatch::step(const bt::Tensor& v,
                     int step_index,
                     bt::Tensor& sample,
                     bt::Tensor& scratch) const {
    if (timesteps_.empty()) fail("set_timesteps() not called");
    if (step_index < 0 || step_index >= static_cast<int>(timesteps_.size())) {
        fail("step_index out of range");
    }
    if (v.dtype != sample.dtype) {
        fail("v and sample must share a dtype");
    }
    if (v.rows != sample.rows || v.cols != sample.cols) {
        fail("v and sample shape mismatch");
    }

    // Rectified-flow Euler update:  sample += (sigma_next - sigma_t) * v.
    const float sigma_t    = sigmas_[static_cast<std::size_t>(step_index)];
    const float sigma_next = sigmas_[static_cast<std::size_t>(step_index) + 1];
    const float d_sigma    = sigma_next - sigma_t;

    // Fused, this is one kernel over the latent instead of a copy, a scale
    // and an add, and the scratch buffer is never touched.
    //
    // d_sigma goes through a device-resident (1, 1) operand rather than as a
    // literal, and that is the whole point of the schedule tensor below: the
    // tracer bakes a float argument into the PTX, which would make every step
    // of a schedule a separate kernel to compile. As a broadcast operand the
    // expression compiles once and every step of every image replays it.
    if (device_sigma_deltas_(sample.device)) {
        const bt::Tensor ds = bt::Tensor::view(
            d_sigma_dev_.device,
            static_cast<char*>(d_sigma_dev_.data) +
                static_cast<std::size_t>(step_index) * sizeof(float),
            1, 1, bt::Dtype::FP32);
        // The extent is part of the binding: `sample` and `v` are per-run
        // allocations, so two generations at different resolutions in one
        // process can land on the same pair of addresses with different
        // element counts.
        if (detail::try_fused(
                jit_euler_,
                {sample.data, v.data, ds.data,
                 detail::token_of_extent(static_cast<std::size_t>(sample.size()))},
                [&] { sample += v * ds; })) {
            return;
        }
    }

    // Match the operand dtype, not the global compute dtype: Sana runs the
    // velocity + latent in FP32 even on a GPU backend whose compute_dtype() is
    // FP16. (For Flux / SD the two coincide, so this is a no-op there.)
    detail::resize_like(scratch, v.rows, v.cols,
                        v.dtype, v.device);

    bt::copy_d2d(v, 0, scratch, 0, v.size());
    bt::scale_inplace(scratch, d_sigma);
    bt::add_inplace(sample, scratch);
}

void FlowMatch::add_noise(const bt::Tensor& x0,
                          const bt::Tensor& noise,
                          int step_index,
                          bt::Tensor& sample,
                          bt::Tensor& scratch) const {
    if (timesteps_.empty()) fail("add_noise: set_timesteps() not called");
    if (step_index < 0 || step_index >= static_cast<int>(timesteps_.size())) {
        fail("add_noise: step_index out of range");
    }
    if (x0.dtype != noise.dtype) fail("add_noise: x0 and noise must share a dtype");
    if (x0.rows != noise.rows || x0.cols != noise.cols) {
        fail("add_noise: x0 and noise shape mismatch");
    }

    const float sigma_t = sigmas_[static_cast<std::size_t>(step_index)];
    const float one_minus = 1.0f - sigma_t;

    // Match the operand dtype (see step() — FP32 for Sana even on a GPU).
    detail::resize_like(sample, x0.rows, x0.cols, x0.dtype, x0.device);
    if (!detail::try_fused(
            jit_add_noise_,
            {sample.data, x0.data, noise.data,
             detail::token_of_extent(static_cast<std::size_t>(x0.cols)),
             detail::token_of(one_minus), detail::token_of(sigma_t)},
            [&] { bt::store(sample, x0 * one_minus + noise * sigma_t); })) {
        detail::resize_like(scratch, x0.rows, x0.cols, x0.dtype, x0.device);

        bt::copy_d2d(x0,    0, sample,  0, x0.size());
        bt::scale_inplace(sample, one_minus);
        bt::copy_d2d(noise, 0, scratch, 0, noise.size());
        bt::scale_inplace(scratch, sigma_t);
        bt::add_inplace(sample, scratch);
    }
}

}  // namespace brodiffusion::scheduler
