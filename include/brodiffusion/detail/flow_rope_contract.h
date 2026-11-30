#pragma once

#include <brass/verify/gpu_kernel_prover.hpp>

namespace brodiffusion::detail {

/// Shared buffer & parameter verification contract for flow_rope_tables_gpu.
/// Consumed both at GPU dispatch runtime (validate_gpu_dispatch_contract) and
/// in tests/test_vulkan_shader_audit.cpp.
brass::verify::GpuKernelContract flow_rope_kernel_contract(bool is_fp16);

}  // namespace brodiffusion::detail
