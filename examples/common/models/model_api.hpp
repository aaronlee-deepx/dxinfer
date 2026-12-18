// Model plug-in API for dxpipe examples, in the shape of dx_app's IFactory
// (createPreprocessor / createPostprocessor / createVisualizer / getModelName / getTaskType).
//
// The generic elements (PreprocessElement, PostprocessElement, RenderElement) run these
// objects; a new model = a new factory, no new element. Post-processors and visualizers
// must be stateless (const) because an element may run them on several worker threads.
#pragma once

#include "pipeline/geometry.hpp"
#include "pipeline/packet.hpp"

#include <dxinfer/result.hpp>

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <string>

namespace dxmodels {

/// What an InferElement attaches to a packet: the raw network output (a dxinfer pool block,
/// written directly by dx-runtime) and the letterbox of the input it was computed from.
struct InferOutput {
    dxinfer::Result result;
    dxpipe::Letterbox lb;
};

class IPreprocessor {
public:
    virtual ~IPreprocessor() = default;
    /// Identifies the transform. Networks whose factories return the same kind can share one
    /// preprocessed tensor per input spec.
    virtual std::string kind() const = 0;
    /// Write `bgr` as `spec` into dst (spec.bytes() bytes) and report the letterbox used.
    virtual void run(const cv::Mat& bgr, const dxpipe::InputSpec& spec, uint8_t* dst, dxpipe::Letterbox* lb) const = 0;
};

class IPostprocessor {
public:
    virtual ~IPostprocessor() = default;
    /// Decode `out` and attach the result to `p` as typed metadata (frame coordinates).
    virtual void process(const InferOutput& out, dxpipe::Packet& p) const = 0;
};

class IVisualizer {
public:
    virtual ~IVisualizer() = default;
    /// Draw the packet's metadata on `img`, which is the frame scaled by (sx, sy).
    virtual void draw(cv::Mat& img, const dxpipe::Packet& p, float sx, float sy) const = 0;
};

class IFactory {
public:
    virtual ~IFactory() = default;
    virtual std::shared_ptr<const IPreprocessor> createPreprocessor() const = 0;
    virtual std::shared_ptr<const IPostprocessor> createPostprocessor() const = 0;
    virtual std::shared_ptr<const IVisualizer> createVisualizer() const = 0;
    virtual std::string getModelName() const = 0;
    virtual std::string getTaskType() const = 0;
};

}  // namespace dxmodels
