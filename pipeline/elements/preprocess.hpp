// PreprocessElement: the one shared preprocessing step in front of several networks.
//
// Light caps negotiation: at start it asks every downstream InputSpecProvider (InferElement)
// which input it needs, and makes ONE tensor per distinct InputSpec for each frame. Networks
// with the same input (here: three 640x640x3 UINT8 models) share that tensor: one letterbox
// per frame instead of three. Tensors live in fixed pools (one per spec); the block returns
// as soon as the last network has been fed with it.
#pragma once

#include "pipeline/models/model_api.hpp"
#include "pipeline/element.hpp"

#include <dxinfer/buffer_pool.hpp>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace dxelements {

class PreprocessElement : public dxpipe::Element {
public:
    struct Config {
        std::string name = "preprocess";
        int workers = 1;          ///< parallel letterbox threads (output stays in frame order)
        size_t pool_tensors = 16; ///< tensors per input spec alive at once
    };

    PreprocessElement(Config c, std::shared_ptr<const dxmodels::IPreprocessor> pre);

    /// Negotiated input specs (valid after start).
    const std::vector<dxpipe::InputSpec>& specs() const noexcept { return specs_; }
    void report(std::ostream& os) const override;

protected:
    void on_start() override;
    void process(dxpipe::Packet&& p) override;
    void interrupt() override;

private:
    Config cfg_;
    std::shared_ptr<const dxmodels::IPreprocessor> pre_;
    std::vector<dxpipe::InputSpec> specs_;
    std::vector<std::shared_ptr<dxinfer::BufferPool>> pools_;
    std::atomic<uint64_t> tensors_{0};
};

}  // namespace dxelements
