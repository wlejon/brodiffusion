#include "brodiffusion/image_io.h"
#include "brodiffusion/detail/compute.h"

#include "broimage/buffer.h"
#include "broimage/color.h"
#include "broimage/decode.h"
#include "broimage/geometric.h"
#include "broimage/preproc.h"
#include "broimage/preproc_jit.h"

#include "brotensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace brodiffusion {

brotensor::Tensor load_image_as_latent_input(const std::string& path,
                                             int dst_w, int dst_h,
                                             PixelRange range) {
    if (dst_w <= 0 || dst_h <= 0) {
        throw std::runtime_error("load_image_as_latent_input: dst_w/dst_h must be positive");
    }
    if (dst_w % 8 != 0 || dst_h % 8 != 0) {
        throw std::runtime_error("load_image_as_latent_input: dst_w/dst_h must be multiples of 8");
    }
    if (static_cast<int64_t>(dst_w) * dst_h > std::numeric_limits<int>::max() / 3) {
        throw std::runtime_error("load_image_as_latent_input: dst dimensions overflow");
    }

    broimage::Image img;
    std::string err;
    if (!broimage::decode_file(path, img, &err)) {
        throw std::runtime_error("load_image_as_latent_input: decode failed for '" +
                                 path + "': " + err);
    }
    if (img.width <= 0 || img.height <= 0) {
        throw std::runtime_error("load_image_as_latent_input: empty image '" + path + "'");
    }
    if (static_cast<int64_t>(img.width) * img.height > std::numeric_limits<int>::max() / 4) {
        throw std::runtime_error("load_image_as_latent_input: source image dimensions overflow");
    }

    // 1. RGBA8 -> RGB8 (drop alpha). decode_file always emits 4 channels.
    const int src_w = img.width;
    const int src_h = img.height;
    const int pixel_count = src_w * src_h;
    std::vector<uint8_t> rgb(static_cast<std::size_t>(pixel_count) * 3);
    broimage::rgba_to_rgb_u8(img.pixels.data(), rgb.data(), pixel_count);

    // 2. Fused bilinear resize + u8 NHWC -> f32 NCHW, scaled to either [-1, 1]
    //    (VAE input: (v/255 - 0.5)/0.5) or [0, 1] (ControlNet conditioning
    //    input: (v/255 - 0.0)/1.0) via broimage's parallel JIT compiler.
    static constexpr float kZeroMean[3] = {0.0f, 0.0f, 0.0f};
    static constexpr float kUnitStd[3]  = {1.0f, 1.0f, 1.0f};
    static constexpr float kHalf[3]     = {0.5f, 0.5f, 0.5f};
    const float* mean = (range == PixelRange::UnsignedUnit) ? kZeroMean : kHalf;
    const float* std_dev = (range == PixelRange::UnsignedUnit) ? kUnitStd : kHalf;
    std::vector<float> f32(
        static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h) * 3);
    broimage::fused_u8_nhwc_to_f32_nchw_normalized(
        rgb.data(), src_w, src_h, f32.data(), dst_w, dst_h, mean, std_dev);

    // 4. Upload at the pipeline compute dtype.
    return detail::upload_host(f32.data(),
                               /*rows=*/1,
                               /*cols=*/3 * dst_h * dst_w);
}

brotensor::Tensor load_mask_as_latent(const std::string& path,
                                      int H_lat, int W_lat,
                                      uint8_t threshold) {
    if (H_lat <= 0 || W_lat <= 0) {
        throw std::runtime_error("load_mask_as_latent: H_lat/W_lat must be positive");
    }
    if (static_cast<int64_t>(H_lat) * W_lat > std::numeric_limits<int>::max()) {
        throw std::runtime_error("load_mask_as_latent: latent dimensions overflow");
    }

    broimage::Image img;
    std::string err;
    if (!broimage::decode_file(path, img, &err)) {
        throw std::runtime_error("load_mask_as_latent: decode failed for '" +
                                 path + "': " + err);
    }
    if (img.width <= 0 || img.height <= 0) {
        throw std::runtime_error("load_mask_as_latent: empty image '" + path + "'");
    }
    if (static_cast<int64_t>(img.width) * img.height > std::numeric_limits<int>::max() / 4) {
        throw std::runtime_error("load_mask_as_latent: source image dimensions overflow");
    }

    const int src_w = img.width;
    const int src_h = img.height;
    const int pixel_count = src_w * src_h;

    // broimage::decode_file always emits RGBA8. Strip alpha, then take
    // luminance to get a single channel — robust to colored masks (a
    // grayscale white-on-black mask hits the same answer either way).
    std::vector<uint8_t> rgb(static_cast<std::size_t>(pixel_count) * 3);
    broimage::rgba_to_rgb_u8(img.pixels.data(), rgb.data(), pixel_count);
    std::vector<uint8_t> gray(static_cast<std::size_t>(pixel_count));
    broimage::rgb_to_gray_u8(rgb.data(), gray.data(), pixel_count);

    // Resize to LATENT dims using NEAREST so the binary mask boundary stays
    // sharp; bilinear would smear it into an in-between gradient.
    std::vector<uint8_t> gray_resized(
        static_cast<std::size_t>(W_lat) * static_cast<std::size_t>(H_lat));
    broimage::resize_hwc_u8(gray.data(), src_w, src_h, /*channels=*/1,
                            gray_resized.data(), W_lat, H_lat,
                            broimage::Filter::Nearest,
                            /*src_stride_bytes=*/0, /*dst_stride_bytes=*/0);

    // Threshold to {0.0, 1.0} FP32.
    const std::size_t n_lat =
        static_cast<std::size_t>(H_lat) * static_cast<std::size_t>(W_lat);
    std::vector<float> mask_f32(n_lat);
    for (std::size_t i = 0; i < n_lat; ++i) {
        mask_f32[i] = (gray_resized[i] >= threshold) ? 1.0f : 0.0f;
    }

    return detail::upload_host(mask_f32.data(),
                               /*rows=*/1,
                               /*cols=*/H_lat * W_lat);
}

HostImage load_image_rgba(const std::string& path) {
    broimage::Image img;
    std::string err;
    if (!broimage::decode_file(path, img, &err)) {
        throw std::runtime_error("load_image_rgba: decode failed for '" + path +
                                 "': " + err);
    }
    if (img.width <= 0 || img.height <= 0) {
        throw std::runtime_error("load_image_rgba: empty image '" + path + "'");
    }
    HostImage out;
    out.channels = 4;
    out.H = img.height;
    out.W = img.width;
    const std::size_t n = out.plane_stride();
    out.planes.resize(4 * n);
    // decode_file always emits interleaved RGBA8; de-interleave to planes and
    // scale to [0, 1] in one pass.
    for (std::size_t p = 0; p < n; ++p) {
        for (int c = 0; c < 4; ++c) {
            out.planes[static_cast<std::size_t>(c) * n + p] =
                static_cast<float>(img.pixels[p * 4 + static_cast<std::size_t>(c)]) *
                (1.0f / 255.0f);
        }
    }
    return out;
}

HostImage resize_rgba(const HostImage& src, int dst_w, int dst_h) {
    if (dst_w <= 0 || dst_h <= 0) {
        throw std::runtime_error("resize_rgba: dst_w/dst_h must be positive");
    }
    if (src.W <= 0 || src.H <= 0 || src.channels <= 0) {
        throw std::runtime_error("resize_rgba: source image is empty");
    }
    const std::size_t need_src =
        static_cast<std::size_t>(src.channels) * src.plane_stride();
    if (src.planes.size() < need_src) {
        throw std::runtime_error("resize_rgba: source planes buffer truncated");
    }
    if (static_cast<int64_t>(dst_w) * dst_h > std::numeric_limits<int>::max() / src.channels) {
        throw std::runtime_error("resize_rgba: dst dimensions overflow");
    }
    if (src.W == dst_w && src.H == dst_h) return src;
    HostImage out;
    out.channels = src.channels;
    out.H = dst_h;
    out.W = dst_w;
    out.planes.resize(static_cast<std::size_t>(src.channels) *
                      out.plane_stride());
    broimage::resize_chw_f32(src.planes.data(), src.W, src.H, src.channels,
                             out.planes.data(), dst_w, dst_h,
                             broimage::Filter::Lanczos3);
    // Lanczos overshoots at edges; alpha outside [0, 1] would make the
    // composite below brighten or darken past white, and the VAE reads the
    // channel directly.
    for (float& v : out.planes) {
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
    }
    return out;
}

std::vector<float> composite_over_white(const HostImage& img) {
    if (img.channels != 3 && img.channels != 4) {
        throw std::runtime_error("composite_over_white: expected 3 or 4 channels");
    }
    if (img.W <= 0 || img.H <= 0) {
        throw std::runtime_error("composite_over_white: empty image");
    }
    const std::size_t n = img.plane_stride();
    if (img.planes.size() < static_cast<std::size_t>(img.channels) * n) {
        throw std::runtime_error("composite_over_white: planes buffer truncated");
    }
    std::vector<float> rgb(3 * n);
    if (img.channels == 3) {
        std::copy(img.planes.begin(), img.planes.begin() + 3 * n, rgb.begin());
        return rgb;
    }
    const float* a = img.planes.data() + 3 * n;
    for (int c = 0; c < 3; ++c) {
        const float* s = img.planes.data() + static_cast<std::size_t>(c) * n;
        float* d = rgb.data() + static_cast<std::size_t>(c) * n;
        for (std::size_t p = 0; p < n; ++p) {
            // PIL's `white.paste(img, mask=alpha)`: src over an opaque white
            // backdrop, with the source colour NOT premultiplied.
            d[p] = s[p] * a[p] + (1.0f - a[p]);
        }
    }
    return rgb;
}

}  // namespace brodiffusion
