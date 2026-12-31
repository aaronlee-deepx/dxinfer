#include "engine/clip_preprocess.hpp"

#include <opencv2/imgproc.hpp>

#include <stdexcept>

namespace clipev {

ClipPreprocessor::ClipPreprocessor()
{
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float stddev[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    for (int c = 0; c < 3; ++c)
        for (int v = 0; v < 256; ++v) lut_[c][v] = (static_cast<float>(v) / 255.f - mean[c]) / stddev[c];
}

void ClipPreprocessor::run(const cv::Mat& bgr, const dxpipe::InputSpec& spec, uint8_t* dst,
                           dxpipe::Letterbox* lb) const
{
    if (!spec.planar || spec.channels != 3 || spec.dtype != "FLOAT")
        throw std::invalid_argument("ClipPreprocessor: needs a 3-channel FLOAT NCHW input, network wants " + spec.str());
    if (bgr.empty() || bgr.type() != CV_8UC3) throw std::invalid_argument("ClipPreprocessor: needs a BGR8 frame");
    *lb = dxpipe::Letterbox();

    const bool shrink = bgr.cols >= spec.width && bgr.rows >= spec.height;
    cv::Mat small;
    cv::resize(bgr, small, cv::Size(spec.width, spec.height), 0, 0, shrink ? cv::INTER_AREA : cv::INTER_LINEAR);

    const size_t plane = static_cast<size_t>(spec.width) * static_cast<size_t>(spec.height);
    float* r = reinterpret_cast<float*>(dst);
    float* g = r + plane;
    float* b = g + plane;
    for (int y = 0; y < small.rows; ++y) {
        const uint8_t* s = small.ptr<uint8_t>(y);
        for (int x = 0; x < small.cols; ++x, s += 3) {
            *r++ = lut_[0][s[2]];
            *g++ = lut_[1][s[1]];
            *b++ = lut_[2][s[0]];
        }
    }
}

}  // namespace clipev
