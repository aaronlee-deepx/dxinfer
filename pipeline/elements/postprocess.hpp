// PostprocessElement: decodes a network output (dxmodels::InferOutput) with the factory's
// IPostprocessor into typed metadata (Detections, Poses, InstanceMasks ...), then drops the
// InferOutput so its dxinfer output block goes back to the pool at once.
// `workers` threads decode in parallel; frames leave in input order.
#pragma once

#include "pipeline/models/model_api.hpp"
#include "pipeline/element.hpp"

#include <memory>
#include <string>

namespace dxelements {

class PostprocessElement : public dxpipe::Element {
public:
    PostprocessElement(std::string name, std::shared_ptr<const dxmodels::IPostprocessor> post, int workers = 1);

protected:
    void process(dxpipe::Packet&& p) override;

private:
    std::shared_ptr<const dxmodels::IPostprocessor> post_;
};

}  // namespace dxelements
