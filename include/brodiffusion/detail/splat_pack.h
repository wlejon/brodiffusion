#pragma once

#include "brotensor/tensor.h"

namespace brodiffusion::detail {

// Activate and pack TripoSplat octree decoder features into canonical (M * ng, 16)
// FP32 Gaussians on GPU (Brass MIR -> SPIR-V / PTX / MSL) or CPU:
//   [center.xyz, opacity, scale.xyz, 0, quat.xyzw, color.rgb, 0]
// where color.rgb = max(0, C0 * features_dc + 0.5), C0 = 0.28209479177387814f.
// When `scene_space` is true, applies the cyclic Z-up/+X -> Y-up/+Z rotation.
void pack_triposplat_gaussians(const brotensor::Tensor& points,
                               int n_points,
                               const brotensor::Tensor& feats,
                               const brotensor::Tensor& perturb,
                               int num_gaussians,
                               int gs_out_channels,
                               float base_offset_scale,
                               bool scene_space,
                               brotensor::Tensor& out_splats_n16);

}  // namespace brodiffusion::detail
