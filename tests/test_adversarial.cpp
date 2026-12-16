#include "brodiffusion/cond_control.h"
#include "brodiffusion/control_schedule.h"
#include "brodiffusion/dpm_solver.h"
#include "brodiffusion/flow_match_scheduler.h"
#include "brodiffusion/image_io.h"
#include "brodiffusion/lcm_scheduler.h"
#include "brodiffusion/lora.h"
#include "brodiffusion/model_config.h"
#include "brodiffusion/scheduler.h"
#include "brodiffusion/scm_scheduler.h"
#include "brotensor/safetensors.h"
#include "brotensor/tensor.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* what) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (expected throw): %s\n", what);
        ++g_fails;
    } catch (const std::exception&) {
    }
}

void test_schedulers_adversarial() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // DDIM
    {
        brodiffusion::scheduler::DDIMConfig c;
        c.num_train_timesteps = 0;
        expect_throws([&] { brodiffusion::scheduler::DDIM s(c); }, "ddim N=0");
        c.num_train_timesteps = 20'000'000;
        expect_throws([&] { brodiffusion::scheduler::DDIM s(c); }, "ddim N huge");
        c.num_train_timesteps = 1000;
        c.beta_end = 1.0f;
        expect_throws([&] { brodiffusion::scheduler::DDIM s(c); }, "ddim beta_end=1");
        c.beta_end = nan;
        expect_throws([&] { brodiffusion::scheduler::DDIM s(c); }, "ddim beta_end=NaN");
        c.beta_end = 0.012f;
        c.steps_offset = 1000;
        expect_throws([&] { brodiffusion::scheduler::DDIM s(c); }, "ddim steps_offset>=N");

        brodiffusion::scheduler::DDIM valid(brodiffusion::scheduler::DDIMConfig{});
        expect_throws([&] { valid.set_timesteps(0); }, "ddim steps=0");
        expect_throws([&] { valid.set_timesteps(-5); }, "ddim steps<0");
        expect_throws([&] { valid.set_timesteps(2000); }, "ddim steps>N");
        valid.set_timesteps(2);
        auto x = brotensor::Tensor::zeros(1, 4);
        auto eps = brotensor::Tensor::zeros(1, 4);
        auto bad = brotensor::Tensor::zeros(1, 8);
        brotensor::Tensor scratch;
        expect_throws([&] { valid.step(eps, -1, x, scratch); }, "ddim step_index<0");
        expect_throws([&] { valid.step(eps, 2, x, scratch); }, "ddim step_index>=N");
        expect_throws([&] { valid.step(bad, 0, x, scratch); }, "ddim shape mismatch");
    }

    // FlowMatch
    {
        brodiffusion::scheduler::FlowMatchConfig c;
        c.shift = nan;
        expect_throws([&] { brodiffusion::scheduler::FlowMatch s(c); }, "fm shift=NaN");
        c.shift = inf;
        expect_throws([&] { brodiffusion::scheduler::FlowMatch s(c); }, "fm shift=Inf");
        c.shift = 3.0f;
        c.shift_terminal = 1.0f;
        expect_throws([&] { brodiffusion::scheduler::FlowMatch s(c); }, "fm shift_terminal=1");
        c.shift_terminal = nan;
        expect_throws([&] { brodiffusion::scheduler::FlowMatch s(c); }, "fm shift_terminal=NaN");
        c.shift_terminal = 0.0f;
        c.use_dynamic_shifting = true;
        c.base_image_seq_len = 256;
        c.max_image_seq_len = 256;
        expect_throws([&] { brodiffusion::scheduler::FlowMatch s(c); }, "fm equal seq_lens");

        // Regression: N=1 with shift_terminal > 0 used to produce 0/0 = NaN.
        brodiffusion::scheduler::FlowMatchConfig ct;
        ct.shift_terminal = 0.02f;
        brodiffusion::scheduler::FlowMatch fm_term(ct);
        fm_term.set_timesteps(1);
        check(std::isfinite(fm_term.sigmas()[0]) && std::isfinite(fm_term.timesteps()[0]),
              "fm N=1 shift_terminal finite");

        // Regression: huge image_seq_len used to overflow exp(mu) -> Inf/Inf = NaN.
        brodiffusion::scheduler::FlowMatchConfig cd;
        cd.use_dynamic_shifting = true;
        brodiffusion::scheduler::FlowMatch fm_dyn(cd);
        fm_dyn.set_timesteps(4, 1'000'000'000);
        for (float s : fm_dyn.sigmas()) {
            check(std::isfinite(s), "fm dynamic extreme seq_len finite");
        }
        expect_throws([&] { fm_dyn.set_timesteps(0); }, "fm steps=0");
        expect_throws([&] { fm_dyn.set_timesteps(20'000'000); }, "fm steps huge");
    }

    // LCM
    {
        brodiffusion::scheduler::LCMConfig c;
        c.beta_end = 1.0f;
        expect_throws([&] { brodiffusion::scheduler::LCM s(c); }, "lcm beta_end=1");
        c.beta_end = 0.012f;
        c.timestep_scaling = nan;
        expect_throws([&] { brodiffusion::scheduler::LCM s(c); }, "lcm scaling=NaN");
        c.timestep_scaling = 10.0f;
        brodiffusion::scheduler::LCM lcm(c);
        expect_throws([&] { lcm.set_timesteps(0); }, "lcm steps=0");
        expect_throws([&] { lcm.set_timesteps(999); }, "lcm steps>orig");
    }

    // SCM
    {
        brodiffusion::scheduler::SCMConfig c;
        c.sigma_data = nan;
        expect_throws([&] { brodiffusion::scheduler::SCM s(c); }, "scm sigma_data=NaN");
        c.sigma_data = 0.5f;
        brodiffusion::scheduler::SCM scm(c);
        expect_throws([&] { scm.set_timesteps(0); }, "scm steps=0");
        expect_throws([&] { scm.set_timesteps(2, nan, 1.0f); }, "scm max=NaN");
        expect_throws([&] { scm.set_timesteps(2, 1.5f, inf); }, "scm inter=Inf");
    }

    // DPM-Solver++
    {
        brodiffusion::scheduler::DPMSolverConfig c;
        c.beta_end = 1.0f;
        expect_throws([&] { brodiffusion::scheduler::DPMSolverMultistep s(c); }, "dpm beta_end=1");
        c.beta_end = 0.02f;
        c.solver_order = 3;
        expect_throws([&] { brodiffusion::scheduler::DPMSolverMultistep s(c); }, "dpm order=3");

        // Regression: duplicate clamped timesteps with steps_offset used to divide by h=0 -> NaN.
        brodiffusion::scheduler::DPMSolverConfig cd;
        cd.num_train_timesteps = 10;
        cd.steps_offset = 10;
        cd.solver_order = 2;
        brodiffusion::scheduler::DPMSolverMultistep dpm(cd);
        dpm.set_timesteps(4);
        auto x = brotensor::Tensor::zeros(1, 8);
        auto eps = brotensor::Tensor::zeros(1, 8);
        brotensor::Tensor scratch;
        for (int i = 0; i < 4; ++i) {
            dpm.step(eps, i, x, scratch);
        }
        auto host = x.to_host_vector();
        for (float v : host) check(std::isfinite(v), "dpm duplicate timesteps stay finite");
    }
}

void test_corrupt_files_and_unaligned_lora() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "brodiffusion_adv_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto write_bytes = [](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };

    // Corrupt BCD1 CondControl files
    {
        const fs::path bad_magic = tmp / "bad_magic.bcd";
        write_bytes(bad_magic, "NOPE\x01\x00\x00\x00\x04\x00\x00\x00");
        brodiffusion::CondControl cc;
        expect_throws([&] { cc.load(bad_magic.string()); }, "bcd bad magic");

        const fs::path trunc = tmp / "trunc.bcd";
        write_bytes(trunc, "BCD1\x01\x00");
        expect_throws([&] { cc.load(trunc.string()); }, "bcd truncated header");

        const fs::path huge = tmp / "huge.bcd";
        std::string hdr = "BCD1";
        int32_t n_axes = 1000000, dim = 4096;
        hdr.append(reinterpret_cast<const char*>(&n_axes), 4);
        hdr.append(reinterpret_cast<const char*>(&dim), 4);
        write_bytes(huge, hdr);
        expect_throws([&] { cc.load(huge.string()); }, "bcd huge header vs file size");
    }

    // Corrupt safetensors / model config
    {
        const fs::path bad_st = tmp / "bad.safetensors";
        write_bytes(bad_st, "\xff\xff\xff\xff\xff\xff\xff\xff{");
        expect_throws([&] { (void)brotensor::safetensors::File::open(bad_st.string()); },
                      "corrupt safetensors");
    }

    // Unaligned F32 alpha tensor in safetensors (offset 1 byte after an odd-length U8 tensor)
    {
        const fs::path unaligned_lora = tmp / "unaligned_lora.safetensors";
        const std::string header =
            R"({"pad":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},)"
            R"("lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[1,17]},)"
            R"("lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[17,33]},)"
            R"("lora_unet_down_blocks_0_attentions_0_proj_in.alpha":{"dtype":"F32","shape":[],"data_offsets":[33,37]}})";
        uint64_t hlen = header.size();
        std::string blob;
        blob.append(reinterpret_cast<const char*>(&hlen), 8);
        blob.append(header);
        blob.push_back('\0');
        float vals[9] = {1, 2, 3, 4, 5, 6, 7, 8, 2.5f};
        blob.append(reinterpret_cast<const char*>(vals), sizeof(vals));
        write_bytes(unaligned_lora, blob);

        auto f = brotensor::safetensors::File::open(unaligned_lora.string());
        auto triples = brodiffusion::lora::enumerate(f);
        check(triples.size() == 1 && std::fabs(triples[0].alpha - 2.5f) < 1e-5f,
              "unaligned lora alpha parsed cleanly under UBSan");
    }

    fs::remove_all(tmp, ec);
}

void test_image_io_and_schedule_bounds() {
    expect_throws([&] { brodiffusion::load_image_as_latent_input("missing.png", 0, 64); },
                  "image_io dst_w=0");
    expect_throws([&] { brodiffusion::load_image_as_latent_input("missing.png", 13, 16); },
                  "image_io non-multiple-of-8");
    expect_throws([&] { brodiffusion::load_image_as_latent_input("missing.png", 40000, 40000); },
                  "image_io dst overflow");
    expect_throws([&] { brodiffusion::load_mask_as_latent("missing.png", 60000, 60000); },
                  "mask_io latent overflow");

    // Truncated HostImage planes buffer
    brodiffusion::HostImage bad;
    bad.channels = 4;
    bad.W = 16;
    bad.H = 16;
    bad.planes = {1.0f, 2.0f};  // truncated!
    expect_throws([&] { (void)brodiffusion::resize_rgba(bad, 8, 8); },
                  "resize_rgba truncated planes");
    expect_throws([&] { (void)brodiffusion::composite_over_white(bad); },
                  "composite_over_white truncated planes");

    // ControlSchedule edge cases
    brodiffusion::ControlSchedule cs;
    brodiffusion::ControlScheduleSlot empty_dir;
    empty_dir.alpha = {1.0f};
    expect_throws([&] { cs.add(empty_dir); }, "schedule empty dir");
    brodiffusion::ControlScheduleSlot empty_alpha;
    empty_alpha.dir = {1.0f, 0.0f};
    expect_throws([&] { cs.add(empty_alpha); }, "schedule empty alpha");
    brodiffusion::ControlScheduleSlot ok;
    ok.dir = {1.0f, 0.0f};
    ok.alpha = {0.5f};
    cs.add(ok);
    brodiffusion::ControlScheduleSlot mismatch;
    mismatch.dir = {1.0f, 0.0f, 0.0f};
    mismatch.alpha = {0.5f};
    expect_throws([&] { cs.add(mismatch); }, "schedule width mismatch");
}

void test_concurrent_schedulers_and_cond_control() {
    std::atomic<int> ok{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            brodiffusion::scheduler::FlowMatch fm;
            fm.set_timesteps(4);
            auto x = brotensor::Tensor::zeros(1, 32);
            auto v = brotensor::Tensor::zeros(1, 32);
            brotensor::Tensor scratch;
            for (int i = 0; i < 4; ++i) fm.step(v, i, x, scratch);

            brodiffusion::CondControl cc;
            cc.set_vector("axis", 0.5f + 0.1f * t, std::vector<float>(16, 1.0f), 1.0f);
            auto emb = brotensor::Tensor::zeros(4, 16);
            cc.apply(emb);
            if (emb.rows == 4 && emb.cols == 16) {
                ok.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    check(ok.load() == 4, "concurrent schedulers and CondControl ok");
}

}  // namespace

int main() {
    test_schedulers_adversarial();
    test_corrupt_files_and_unaligned_lora();
    test_image_io_and_schedule_bounds();
    test_concurrent_schedulers_and_cond_control();
    if (g_fails == 0) {
        std::printf("PASS: brodiffusion_test_adversarial\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: brodiffusion_test_adversarial (%d failures)\n", g_fails);
    return 1;
}
