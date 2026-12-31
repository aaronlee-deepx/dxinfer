#include "pipeline/elements/postprocess.hpp"

#include <stdexcept>

namespace dxelements {

PostprocessElement::PostprocessElement(std::string name, std::shared_ptr<const dxmodels::IPostprocessor> post,
                                       int workers)
    : Element(std::move(name), workers, true), post_(std::move(post))
{
    if (!post_) throw std::invalid_argument("PostprocessElement: no postprocessor");
}

void PostprocessElement::process(dxpipe::Packet&& p)
{
    const dxmodels::InferOutput* out = p.meta<dxmodels::InferOutput>();
    if (!out) throw std::runtime_error("packet has no inference output (is an InferElement upstream?)");
    post_->process(*out, p);
    p.erase_meta<dxmodels::InferOutput>();  // output block back to dxinfer's pool
    emit(std::move(p));
}

}  // namespace dxelements
