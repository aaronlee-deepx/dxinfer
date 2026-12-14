// dxpipe geometry: the input format a network expects (InputSpec) and the
// letterbox mapping between an original frame and the network input.
// No OpenCV, no dx-runtime.
#pragma once

#include <cstddef>
#include <string>

namespace dxpipe {

/// What one network wants as input: H x W x C of `dtype` (interleaved, NHWC with N = 1).
/// Elements that feed networks negotiate on this (see PreprocessElement / InputSpecProvider).
struct InputSpec {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::string dtype;  ///< dx-runtime type name, e.g. "UINT8"

    size_t bytes() const;       ///< UINT8 / INT8 only (the formats preprocessing produces)
    std::string str() const;    ///< "640x640x3 UINT8"
    bool operator==(const InputSpec& o) const
    {
        return width == o.width && height == o.height && channels == o.channels && dtype == o.dtype;
    }
    bool operator!=(const InputSpec& o) const { return !(*this == o); }
};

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
