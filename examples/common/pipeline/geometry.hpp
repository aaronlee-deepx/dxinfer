// dxpipe geometry: the input format a network expects (InputSpec) and the
// letterbox mapping between an original frame and the network input.
// No OpenCV, no dx-runtime.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dxpipe {

/// What one network wants as input: one H x W x C image of `dtype`, interleaved (NHWC) or planar
/// (NCHW), N = 1.
/// Elements that feed networks negotiate on this (see PreprocessElement / InputSpecProvider).
struct InputSpec {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::string dtype;    ///< dx-runtime type name: "UINT8", "FLOAT" ...
    bool planar = false;  ///< true = NCHW (all of channel 0, then channel 1 ...)

    size_t bytes() const;       ///< 0 for an empty spec or an unknown dtype
    std::string str() const;    ///< "640x640x3 UINT8", "256x256x3 FLOAT NCHW"
    bool operator==(const InputSpec& o) const
    {
        return width == o.width && height == o.height && channels == o.channels && dtype == o.dtype &&
               planar == o.planar;
    }
    bool operator!=(const InputSpec& o) const { return !(*this == o); }
};

/// Spec of a model input tensor. The channel axis is the one of size 1, 3 or 4 (last axis first, so
/// NHWC wins when both fit). False if `shape` is not one image: [1,H,W,C] or [1,C,H,W].
bool input_spec_from_shape(const std::vector<int64_t>& shape, const std::string& dtype, InputSpec* out);

/// Aspect-preserving resize into the network input, centred, remainder padding bottom/right.
struct Letterbox {
    float scale = 1.f;
    int new_w = 0, new_h = 0;  ///< image size inside the network input
    int pad_x = 0, pad_y = 0;  ///< left / top padding
    int orig_w = 0, orig_h = 0;
    int in_w = 0, in_h = 0;

    /// Network-input pixel -> original-frame pixel (not clamped).
    float to_orig_x(float x) const { return (x - static_cast<float>(pad_x)) / scale; }
    float to_orig_y(float y) const { return (y - static_cast<float>(pad_y)) / scale; }
};

Letterbox letterbox_params(int orig_w, int orig_h, int in_w, int in_h);

/// Largest size with the aspect of w x h that fits in max_w x max_h (0 = no limit on that side).
/// Never upscales: a size already inside the box is returned unchanged.
void fit_within(int w, int h, int max_w, int max_h, int* out_w, int* out_h);

}  // namespace dxpipe
