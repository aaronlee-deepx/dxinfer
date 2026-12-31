#include "engine/image_encoder.hpp"

#include "pipeline/models/model_api.hpp"

#include <fstream>
#include <stdexcept>
#include <utility>

namespace clipev {

namespace {

const char* const kNet = "clip";

double ms_since(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

// ---------------------------------------------------------------- RecentStats

void RecentStats::trim(Clock::time_point now) const
{
    while (!v_.empty() && now - v_.front().first >= std::chrono::seconds(1)) v_.pop_front();
}

void RecentStats::add(double value)
{
    std::lock_guard<std::mutex> lk(m_);
    const auto now = Clock::now();
    v_.emplace_back(now, value);
    trim(now);
}

double RecentStats::per_second() const
{
    std::lock_guard<std::mutex> lk(m_);
    trim(Clock::now());
    return static_cast<double>(v_.size());
}

double RecentStats::mean() const
{
    std::lock_guard<std::mutex> lk(m_);
    trim(Clock::now());
    double s = 0;
    for (const auto& e : v_) s += e.second;
    return v_.empty() ? 0 : s / static_cast<double>(v_.size());
}

// ---------------------------------------------------------------- ImageEncoder

/// Travels through dx-runtime as feed()'s user_arg.
struct ImageEncoder::Job {
    Done done;
    std::chrono::steady_clock::time_point t_feed;
};

ImageEncoder::ImageEncoder(const std::string& model, int in_flight)
{
    if (!std::ifstream(model).good()) throw std::runtime_error("image encoder not found: " + model);
    dxinfer::NetworkOptions o;
    o.buffer_count = in_flight;
    dxinfer::InferenceConfig c;
    c.exec = dxinfer::ExecMode::Async;  // RunAsync: the next frame is fed while earlier ones are on the NPU
    c.extra_result_buffers = 16;        // results waiting to be scored, all streams
    inf_.reset(new dxinfer::CallbackInference({dxinfer::NetworkSpec(kNet, model, o)}, c));
    const auto& in = inf_->input_tensors(kNet);
    if (in.size() != 1 || !dxpipe::input_spec_from_shape(in[0].shape, in[0].dtype_name, &spec_) ||
        spec_.bytes() != inf_->input_size(kNet))
        throw std::runtime_error("not a CLIP image encoder: " + model);
    inf_->set_callback(kNet, [this](dxinfer::Result& r) {
        const std::unique_ptr<Job> job(static_cast<Job*>(r.user_arg()));
        if (r.ok()) inference.add(ms_since(job->t_feed));
        else failed_ = true;
        job->done(r);
    });
}

void ImageEncoder::feed(const void* input, size_t bytes, Done done)
{
    std::unique_ptr<Job> job(new Job{std::move(done), std::chrono::steady_clock::now()});
    inf_->feed(kNet, input, bytes, job.get());
    job.release();  // owned by the callback now
}

// ---------------------------------------------------------------- EncodeElement

EncodeElement::EncodeElement(std::shared_ptr<ImageEncoder> enc)
    : Element("clip"), enc_(std::move(enc)), pending_(std::make_shared<Pending>())
{
}

void EncodeElement::process(dxpipe::Packet&& p)
{
    const std::shared_ptr<const dxpipe::Tensor> in = p.input_shared(enc_->input_spec());
    if (!in) throw std::runtime_error("packet without a network input");
    auto packet = std::make_shared<dxpipe::Packet>(std::move(p));
    packet->clear_inputs();
    const auto pending = pending_;
    const auto t0 = std::chrono::steady_clock::now();
    const auto finish = [pending] {
        std::lock_guard<std::mutex> lk(pending->m);
        --pending->n;
        pending->cv.notify_all();
    };
    {
        std::lock_guard<std::mutex> lk(pending->m);
        ++pending->n;
    }
    try {
        enc_->feed(in->data(), in->bytes(), [this, packet, finish, t0](dxinfer::Result& r) {
            if (r.ok()) {
                record_latency_us(ms_since(t0) * 1000.0);
                auto out = std::make_shared<dxmodels::InferOutput>();
                out->result = std::move(r);
                packet->set_meta<dxmodels::InferOutput>(std::move(out));
                emit(std::move(*packet));
            } else {
                post_error("inference failed: " + r.status().message());
            }
            finish();  // last: from here on this element may be gone
        });
    } catch (...) {
        finish();
        throw;
    }
}

void EncodeElement::wait_idle()
{
    std::unique_lock<std::mutex> lk(pending_->m);
    pending_->cv.wait(lk, [this] { return pending_->n == 0; });
}

}  // namespace clipev
