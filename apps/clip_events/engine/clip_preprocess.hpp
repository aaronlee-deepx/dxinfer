// Input of the CLIP image encoder: RGB, planar float, CLIP's mean / std.
//
// The whole frame is squeezed to the network's square input (no crop, no letterbox): events near the
// edges stay visible, and the matching rule was tuned that way (README, "How a match is decided").
#pragma once

#include "pipeline/models/model_api.hpp"

#include <string>

namespace clipev {

class ClipPreprocessor : public dxmodels::IPreprocessor {
public:
    ClipPreprocessor();
    std::string kind() const override { return "clip rgb squeeze"; }
    void run(const cv::Mat& bgr, const dxpipe::InputSpec& spec, uint8_t* dst, dxpipe::Letterbox* lb) const override;

private:
    float lut_[3][256];  // [R, G, B][pixel value]
};

}  // namespace clipev
