#include "pipeline/geometry.hpp"

#include <algorithm>
#include <cmath>

namespace dxpipe {

namespace {

size_t dtype_size(const std::string& t)
{
    if (t == "UINT8" || t == "INT8") return 1;
    if (t == "UINT16" || t == "INT16") return 2;
    if (t == "FLOAT" || t == "INT32" || t == "UINT32") return 4;
    if (t == "INT64" || t == "UINT64") return 8;
    return 0;
}

bool is_channels(int64_t n) { return n == 1 || n == 3 || n == 4; }

}  // namespace

size_t InputSpec::bytes() const
{
    if (width <= 0 || height <= 0 || channels <= 0) return 0;
    return static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(channels) *
           dtype_size(dtype);
}

std::string InputSpec::str() const
{
    return std::to_string(width) + "x" + std::to_string(height) + "x" + std::to_string(channels) + " " + dtype +
           (planar ? " NCHW" : "");
}

bool input_spec_from_shape(const std::vector<int64_t>& shape, const std::string& dtype, InputSpec* out)
{
    if (shape.size() != 4 || shape[0] != 1) return false;
    const bool nhwc = is_channels(shape[3]);
    if (!nhwc && !is_channels(shape[1])) return false;
    out->channels = static_cast<int>(nhwc ? shape[3] : shape[1]);
    out->height = static_cast<int>(nhwc ? shape[1] : shape[2]);
    out->width = static_cast<int>(nhwc ? shape[2] : shape[3]);
    out->dtype = dtype;
    out->planar = !nhwc;
    return true;
}

Letterbox letterbox_params(int orig_w, int orig_h, int in_w, int in_h)
{
    Letterbox lb;
    lb.orig_w = orig_w;
    lb.orig_h = orig_h;
    lb.in_w = in_w;
    lb.in_h = in_h;
    if (orig_w <= 0 || orig_h <= 0 || in_w <= 0 || in_h <= 0) return lb;
    lb.scale = std::min(static_cast<float>(in_w) / static_cast<float>(orig_w),
                        static_cast<float>(in_h) / static_cast<float>(orig_h));
    // round, not truncate: 1080 * (640/1920) must give 360, not 359 from float error
    lb.new_w = std::min(in_w, static_cast<int>(std::lround(static_cast<float>(orig_w) * lb.scale)));
    lb.new_h = std::min(in_h, static_cast<int>(std::lround(static_cast<float>(orig_h) * lb.scale)));
    lb.pad_x = (in_w - lb.new_w) / 2;
    lb.pad_y = (in_h - lb.new_h) / 2;
    return lb;
}

void fit_within(int w, int h, int max_w, int max_h, int* out_w, int* out_h)
{
    double s = 1.0;
    if (max_w > 0 && w > 0) s = std::min(s, static_cast<double>(max_w) / w);
    if (max_h > 0 && h > 0) s = std::min(s, static_cast<double>(max_h) / h);
    if (s >= 1.0) {
        *out_w = w;
        *out_h = h;
        return;
    }
    *out_w = std::max(1, static_cast<int>(std::lround(w * s)));
    *out_h = std::max(1, static_cast<int>(std::lround(h * s)));
}

}  // namespace dxpipe
