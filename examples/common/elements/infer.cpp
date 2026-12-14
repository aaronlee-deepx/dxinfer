#include "elements/infer.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <ostream>
#include <stdexcept>

namespace dxelements {

using dxpipe::Clock;

/// Travels through dx-runtime as feed()'s user_arg.
struct InferElement::Pending {
    dxpipe::Packet packet;
    uint64_t ticket;
    dxpipe::Letterbox lb;
    Clock::time_point t_feed;
};

InferElement::InferElement(Config c) : Element(c.name, c.infer_threads, false), cfg_(std::move(c))
{
    if (cfg_.name.empty()) throw std::invalid_argument("InferElement: empty name");
    if (cfg_.model.empty()) throw std::invalid_argument("InferElement '" + cfg_.name + "': no model");
    if (cfg_.infer_threads < 1) throw std::invalid_argument("InferElement '" + cfg_.name + "': infer_threads < 1");
    if (cfg_.bound < 0 || cfg_.bound > 6) throw std::invalid_argument("InferElement '" + cfg_.name + "': bound must be 0..6");
}

InferElement::~InferElement() = default;

void InferElement::on_start()
{
    // Order is restored with the pop tickets of the single input; a second upstream would
    // interleave EOS tickets with frames.
    if (upstream().size() != 1) throw std::runtime_error("needs exactly one upstream element");
    if (!std::ifstream(cfg_.model).good()) throw std::runtime_error("model not found: " + cfg_.model);

    dxinfer::NetworkOptions o;
    o.bound = cfg_.bound;
    o.buffer_count = cfg_.buffer_count;
    o.devices = cfg_.devices;
    o.ort = cfg_.ort;
    dxinfer::InferenceConfig ic;
    ic.exec = cfg_.exec;
    ic.enable_stats = cfg_.dxinfer_stats;
    ic.extra_result_buffers = cfg_.extra_result_buffers;
    inf_.reset(new dxinfer::CallbackInference({dxinfer::NetworkSpec(cfg_.name, cfg_.model, o)}, ic));

    // auto-detect the input: one [1, H, W, C] tensor
    const auto& ins = inf_->input_tensors(cfg_.name);
    if (ins.size() != 1) throw std::runtime_error("only single-input models are supported, model has " + std::to_string(ins.size()));
    const auto& t = ins[0];
    if (t.shape.size() != 4 || t.shape[0] != 1) {
        std::string s;
        for (int64_t d : t.shape) s += (s.empty() ? "" : ",") + std::to_string(d);
        throw std::runtime_error("expected an NHWC [1,H,W,C] input, model input '" + t.name + "' is [" + s + "]");
    }
    spec_.height = static_cast<int>(t.shape[1]);
    spec_.width = static_cast<int>(t.shape[2]);
    spec_.channels = static_cast<int>(t.shape[3]);
    spec_.dtype = t.dtype_name;
    if (spec_.bytes() != inf_->input_size(cfg_.name))
        throw std::runtime_error("input " + spec_.str() + " is " + std::to_string(spec_.bytes()) + " bytes, model expects " +
                                 std::to_string(inf_->input_size(cfg_.name)));

    inf_->set_callback(cfg_.name, [this](dxinfer::Result& r) { on_result(r); });
}

void InferElement::process(dxpipe::Packet&& p)
{
    const uint64_t ticket = current_ticket();
    std::shared_ptr<const dxpipe::Tensor> in = p.input_shared(spec_);
    if (!in) {
        order_.put(ticket, dxpipe::Packet(), false);
        order_.drain([this](dxpipe::Packet&& q) { emit(std::move(q)); });
        throw std::runtime_error("packet has no " + spec_.str() + " input (is a PreprocessElement upstream?)");
    }
    std::unique_ptr<Pending> pend(new Pending{std::move(p), ticket, in->lb, Clock::now()});
    pend->packet.clear_inputs();  // this branch no longer needs the tensor once it is fed
    try {
        inf_->feed(cfg_.name, in->data(), in->bytes(), pend.get());
    } catch (...) {
        order_.put(ticket, dxpipe::Packet(), false);
        order_.drain([this](dxpipe::Packet&& q) { emit(std::move(q)); });
        throw;
    }
    pend.release();  // owned by the callback now
    ++fed_;
}

void InferElement::on_result(dxinfer::Result& r)
{
    std::unique_ptr<Pending> pend(static_cast<Pending*>(r.user_arg()));
    if (!pend) return;
    if (!r.ok()) {
        ++failed_;
        order_.put(pend->ticket, dxpipe::Packet(), false);
        order_.drain([this](dxpipe::Packet&& q) { emit(std::move(q)); });
        post_error("inference failed: " + r.status().message());
        return;
    }
    record_latency_us(std::chrono::duration<double, std::micro>(Clock::now() - pend->t_feed).count());
    auto out = std::make_shared<dxmodels::InferOutput>();
    out->result = std::move(r);  // the output block travels on, no copy
    out->lb = pend->lb;
    dxpipe::Packet p = std::move(pend->packet);
    p.set_meta<dxmodels::InferOutput>(std::move(out));
    ++done_;
    order_.put(pend->ticket, std::move(p));
    order_.drain([this](dxpipe::Packet&& q) { emit(std::move(q)); });
}

void InferElement::on_eos()
{
    if (inf_) inf_->wait_idle();  // every result delivered before EOS goes on
}

void InferElement::on_stop()
{
    inf_.reset();  // waits for in-flight jobs; their packets are freed by on_result
}

void InferElement::print_info(std::ostream& os) const
{
    if (inf_) inf_->print_info(cfg_.name, os);
}

void InferElement::report(std::ostream& os) const
{
    static const char* const kBound[] = {"NPU_ALL", "NPU_0", "NPU_1", "NPU_2", "NPU_01", "NPU_12", "NPU_02"};
    char line[256];
    std::snprintf(line, sizeof(line), "[%s] %s, %s, threads %d, input %s  fed %llu, done %llu, failed %llu\n",
                  name().c_str(), cfg_.exec == dxinfer::ExecMode::Sync ? "sync" : "async", kBound[cfg_.bound],
                  cfg_.infer_threads, spec_.str().c_str(), static_cast<unsigned long long>(fed_.load()),
                  static_cast<unsigned long long>(done_.load()), static_cast<unsigned long long>(failed_.load()));
    os << line;
    if (inf_ && inf_->stats_enabled()) inf_->print_stats(cfg_.name, os);
}

}  // namespace dxelements
