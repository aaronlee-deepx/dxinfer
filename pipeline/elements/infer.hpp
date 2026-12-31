// InferElement: runs ONE network, generic. Each element owns its own dxinfer::CallbackInference
// loaded with exactly that network, so networks are isolated from each other and can even use
// different exec modes / NPU bindings.
//
//   feeder thread(s) --feed(tensor, user_arg = packet)--> dx-runtime --> dxinfer lane thread
//                                                                       --callback--> emit
//
// - The input format is auto-detected from the model (input_spec(), used by PreprocessElement).
// - The output is attached to the packet as dxmodels::InferOutput: the dxinfer::Result, i.e. the
//   pool block dx-runtime wrote into, moved (not copied) into the packet.
// - The input tensor reference is dropped right after feed() (dxinfer copied it to the device).
// - Output order: always the order frames arrived in, also with infer_threads > 1.
// - Sync: 1 job in flight per feeder thread on the bound core; Async: up to
//   buffer_count x devices jobs in flight, dx-runtime picks cores (bound = NPU_ALL).
#pragma once

#include "pipeline/models/model_api.hpp"
#include "pipeline/element.hpp"
#include "pipeline/sequencer.hpp"

#include <dxinfer/callback_inference.hpp>
#include <dxinfer/types.hpp>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace dxelements {

class InferElement : public dxpipe::Element, public dxpipe::InputSpecProvider {
public:
    struct Config {
        std::string name;                   ///< element + dxinfer network name ("det", "pose", ...)
        std::string model;                  ///< .dxnn path
        dxinfer::ExecMode exec = dxinfer::ExecMode::Async;
        int bound = 0;                      ///< 0 NPU_ALL, 1 NPU_0, 2 NPU_1, 3 NPU_2, 4 NPU_01, 5 NPU_12, 6 NPU_02
        int buffer_count = 0;               ///< dxrt buffers per device; 0 = dx-runtime default
        std::vector<int> devices;           ///< empty = all devices
        dxinfer::OrtMode ort = dxinfer::OrtMode::Auto;
        int infer_threads = 1;              ///< feeder threads (sync: = jobs in flight)
        bool dxinfer_stats = false;         ///< dxinfer per-network statistics (device latency ...)
        int extra_result_buffers = -1;      ///< result blocks held downstream; -1 = dxinfer default
    };

    explicit InferElement(Config c);
    ~InferElement() override;

    dxpipe::InputSpec input_spec() const override { return spec_; }
    const Config& config() const noexcept { return cfg_; }
    /// The model, as loaded (valid after start).
    void print_info(std::ostream& os) const;
    void report(std::ostream& os) const override;

protected:
    void on_start() override;
    void process(dxpipe::Packet&& p) override;
    void on_eos() override;
    void on_stop() override;

private:
    struct Pending;
    void on_result(dxinfer::Result& r);

    Config cfg_;
    dxpipe::InputSpec spec_;
    std::unique_ptr<dxinfer::CallbackInference> inf_;
    dxpipe::Sequencer<dxpipe::Packet> order_;
    std::atomic<uint64_t> fed_{0}, done_{0}, failed_{0};
};

}  // namespace dxelements
