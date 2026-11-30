// Static SPIR-V verification & memory-safety audit of brodiffusion Brass MIR GPU kernels.

#include "brodiffusion/detail/flow_rope.h"
#include "brodiffusion/detail/flow_rope_contract.h"

#include <brass/target/spirv/spirv_binary_reader.hpp>
#include <brass/target/spirv/spirv_ir.hpp>
#include <brass/verify/gpu_kernel_prover.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

static int g_failures = 0;

#define CHECK(cond) do {                                                    \
    if (!(cond)) {                                                          \
        std::printf("  FAIL  %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        ++g_failures;                                                       \
    }                                                                       \
} while (0)

int main() {
    const auto shaders = brodiffusion::detail::compile_flow_rope_spirv_for_audit();
    const std::size_t n = shaders.size();
    std::printf("Auditing %zu brodiffusion Brass MIR SPIR-V kernels...\n", n);
    CHECK(n == 2);

    for (std::size_t i = 0; i < n; ++i) {
        const auto& info = shaders[i];
        CHECK(!info.words.empty());
        if (info.words.empty()) continue;

        const std::string& name = info.name;
        std::printf("  [%zu/%zu] %s (%zu words)\n", i + 1, n, name.c_str(), info.words.size());

        brass::spirv::Module mod;
        std::string parse_err;
        const bool parsed = brass::spirv::parse_binary(
            std::span<const std::uint32_t>(info.words.data(), info.words.size()), mod, &parse_err);
        if (!parsed) std::printf("    parse error: %s\n", parse_err.c_str());
        CHECK(parsed);
        if (!parsed) continue;

        std::string struct_err;
        const bool struct_ok = brass::spirv::verify_spirv_structural(mod, &struct_err);
        if (!struct_ok) std::printf("    structural error: %s\n", struct_err.c_str());
        CHECK(struct_ok);

        const brass::spirv::ComputeShaderAuditReport rep = brass::verify::prove_spirv_shader_safety(mod);
        CHECK(rep.structural_ok);
        CHECK(rep.dominance_ok);
        CHECK(rep.shared_bounds_ok);
        CHECK(rep.barriers_uniform);
        CHECK(rep.div_sqrt_ok);

        brass::verify::GpuProverOptions opts =
            brodiffusion::detail::flow_rope_kernel_contract(name == "flow_rope_f16")
                .to_prover_options(2, 4000);
        opts.local_size_x = std::max(1u, rep.local_size[0]);

        brass::verify::GpuMemorySafetyResult mem = brass::verify::verify_spirv_memory_safety(mod, opts);
        brass::verify::BarrierUniformityResult bar = brass::verify::verify_spirv_barrier_uniformity(mod, opts);
        std::printf("    %-20s status=%d global=%u align=%u shared=%u bar_ok=%d diag=\"%s\"\n",
                    name.c_str(),
                    static_cast<int>(mem.status),
                    mem.global_accesses_proven,
                    mem.alignments_proven,
                    mem.shared_accesses_proven,
                    bar.is_uniform() ? 1 : 0,
                    mem.diagnostic.c_str());
        const bool mem_ok =
            mem.is_safe() &&
            mem.violations.empty() &&
            bar.is_uniform() &&
            mem.global_accesses_proven >= 4 &&
            mem.alignments_proven >= 4;
        CHECK(mem_ok);
    }

    if (g_failures != 0) {
        std::printf("FAILED (%d checks)\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
