#include "engine/engine.hpp"

#include "engine/clip_preprocess.hpp"
#include "pipeline/elements/preprocess.hpp"
#include "pipeline/elements/video_source.hpp"
#include "engine/image_encoder.hpp"
#include "pipeline/models/model_api.hpp"
#include "pipeline/pipeline.hpp"

#include <atomic>
#include <chrono>
#include <stdexcept>

namespace clipev {

namespace {

double unix_now()
{
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

/// Last element: scores the image embedding and keeps the frame it belongs to, so what is shown and
/// what is highlighted always match.
class ScoreSink : public dxpipe::Element {
public:
    ScoreSink(EventScorer& s, std::shared_ptr<ImageEncoder> enc, bool unix_clock, std::function<void(double)> on_scored)
        : Element("score"), scorer_(s), enc_(std::move(enc)), unix_clock_(unix_clock), on_scored_(std::move(on_scored)),
          now_(unix_clock ? unix_now() : 0.0)
    {
    }

    std::shared_ptr<const dxpipe::Frame> latest() const
    {
        std::lock_guard<std::mutex> lk(m_);
        return frame_;
    }
    double now() const { return unix_clock_ ? unix_now() : now_.load(); }
    uint64_t frames() const
    {
        std::lock_guard<std::mutex> lk(m_);
        return frames_;
    }
    double fps() const { return recent_.per_second(); }

protected:
    void process(dxpipe::Packet&& p) override
    {
        const auto* out = p.meta<dxmodels::InferOutput>();
        if (!out) throw std::runtime_error("packet without inference output");
        const auto& tensors = out->result.tensors();
        if (tensors.size() != 1 || tensors[0].bytes == 0 || tensors[0].bytes % sizeof(float) != 0)
            throw std::runtime_error("the model does not return one float embedding: not a CLIP image encoder");
        const double t = unix_clock_ ? unix_now() : static_cast<double>(p.pts_ms) / 1000.0;
        scorer_.update(tensors[0].as<float>(), static_cast<size_t>(tensors[0].bytes / sizeof(float)), t);
        if (on_scored_) on_scored_(t);
        const double ms = std::chrono::duration<double, std::milli>(dxpipe::Clock::now() - p.t_capture).count();
        record_latency_us(ms * 1000.0);
        recent_.add(ms);
        enc_->latency.add(ms);

        std::lock_guard<std::mutex> lk(m_);
        now_ = t;
        frame_ = p.frame_shared();
        ++frames_;
    }
    void on_eos() override { scorer_.finish(now()); }

private:
    EventScorer& scorer_;
    const std::shared_ptr<ImageEncoder> enc_;
    const bool unix_clock_;
    const std::function<void(double)> on_scored_;
    std::atomic<double> now_;
    mutable std::mutex m_;
    std::shared_ptr<const dxpipe::Frame> frame_;
    uint64_t frames_ = 0;
    RecentStats recent_;
};

struct Engine::Run {
    dxpipe::Pipeline pipe;
    dxelements::VideoSource* src = nullptr;
    dxelements::PreprocessElement* prep = nullptr;
    EncodeElement* encode = nullptr;
    ScoreSink* sink = nullptr;
};

Engine::Engine(EngineConfig c, EventScorer& scorer) : cfg_(std::move(c)), scorer_(scorer) {}

Engine::~Engine() { stop(); }

std::shared_ptr<Engine::Run> Engine::run() const
{
    std::lock_guard<std::mutex> lk(m_);
    return run_;
}

void Engine::start(const std::string& source, std::shared_ptr<ImageEncoder> encoder)
{
    stop();
    std::lock_guard<std::mutex> control(control_m_);
    auto r = std::make_shared<Run>();

    dxelements::VideoSource::Config sc;
    sc.uri = source;
    sc.pace_native = cfg_.pace_native;
    sc.loop = cfg_.loop;
    sc.pool_frames = 12;
    sc.camera_api = cfg_.camera_api;
    sc.camera_width = 1280;  // for the picture on screen; the network sees 256x256
    sc.camera_height = 720;
    r->src = &r->pipe.make<dxelements::VideoSource>(sc);
    const bool live = r->src->is_live() || cfg_.loop;

    // Live and looping: newest frame wins, dropped only before the NPU. Files played once: every frame.
    const dxpipe::QueueOptions front = live ? dxpipe::QueueOptions(1, dxpipe::DropPolicy::DropOldest)
                                            : dxpipe::QueueOptions(4, dxpipe::DropPolicy::Block);
    const dxpipe::QueueOptions after(live ? 1 : 4, dxpipe::DropPolicy::Block);

    dxelements::PreprocessElement::Config pc;
    pc.pool_tensors = front.capacity + 4;
    r->prep = &r->pipe.make<dxelements::PreprocessElement>(pc, std::make_shared<ClipPreprocessor>());

    r->encode = &r->pipe.make<EncodeElement>(encoder);
    r->sink = &r->pipe.make<ScoreSink>(scorer_, encoder, live, cfg_.on_scored);

    r->pipe.link(*r->src, *r->prep, front);
    r->pipe.link(*r->prep, *r->encode, front);
    r->pipe.link(*r->encode, *r->sink, after);
    r->pipe.start();  // throws: nothing is left running
    std::lock_guard<std::mutex> lk(m_);
    run_ = std::move(r);
}

void Engine::stop()
{
    std::lock_guard<std::mutex> control(control_m_);
    const auto r = run();
    if (!r) return;
    const double t = r->sink->now();
    r->pipe.stop();
    scorer_.finish(t);
    std::lock_guard<std::mutex> lk(m_);
    run_.reset();
}

Engine::State Engine::state() const
{
    const auto r = run();
    if (!r) return State::Idle;
    if (r->pipe.failed()) return State::Failed;
    return r->pipe.finished() ? State::Finished : State::Running;
}

std::string Engine::error() const
{
    const auto r = run();
    return r ? r->pipe.error() : std::string();
}

std::shared_ptr<const dxpipe::Frame> Engine::latest() const
{
    const auto r = run();
    if (!r) return nullptr;
    return r->sink->latest();
}

double Engine::now() const
{
    const auto r = run();
    return r ? r->sink->now() : unix_now();
}

EngineStats Engine::stats() const
{
    EngineStats s;
    const auto r = run();
    if (!r) return s;
    s.fps = r->sink->fps();
    s.frames = r->sink->frames();
    s.latency_ms = r->sink->stats().latency.p50 / 1000.0;
    s.inference_ms = r->encode->stats().latency.p50 / 1000.0;
    s.dropped = r->prep->stats().input.dropped + r->encode->stats().input.dropped;
    s.width = r->src->width();
    s.height = r->src->height();
    s.source_fps = r->src->fps();
    return s;
}

void Engine::print_stats(std::ostream& os) const
{
    if (const auto r = run()) r->pipe.print_stats(os);
}

}  // namespace clipev
