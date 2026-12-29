// ImageEncoder: the CLIP image encoder on the NPU, loaded once and shared by all streams.
//
//   stream 1: VideoSource -> Preprocess -> EncodeElement --+                +--> ScoreSink 1
//   stream 2: VideoSource -> Preprocess -> EncodeElement --+-- dxinfer --+--> ScoreSink 2
//   ...                                                      (one network, async)
//
// Streams come and go while the others run: each has its own pipeline, and only feeds this network.
#pragma once

#include "pipeline/element.hpp"

#include <dxinfer/callback_inference.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

namespace clipev {

/// Events per second and mean value over the last second. Thread-safe.
class RecentStats {
public:
    void add(double value);
    double per_second() const;
    double mean() const;  ///< 0 when nothing happened in the last second

private:
    using Clock = std::chrono::steady_clock;
    void trim(Clock::time_point now) const;
    mutable std::mutex m_;
    mutable std::deque<std::pair<Clock::time_point, double>> v_;
};

class ImageEncoder {
public:
    using Done = std::function<void(dxinfer::Result&)>;

    /// Loads the model; throws when it cannot be used. in_flight: frames on the device at once.
    explicit ImageEncoder(const std::string& model, int in_flight = 6);

    const dxpipe::InputSpec& input_spec() const noexcept { return spec_; }
    /// Blocks while the device is full. `done` runs on one delivery thread, in feed order, exactly once -
    /// unless this throws, then never.
    void feed(const void* input, size_t bytes, Done done);
    /// An inference failed: the device may be gone, load a new encoder.
    bool failed() const noexcept { return failed_.load(); }

    RecentStats inference;  ///< fed -> result, ms, all streams
    RecentStats latency;    ///< frame captured -> scored, ms, all streams (filled by the streams)

private:
    struct Job;
    dxpipe::InputSpec spec_;
    std::atomic<bool> failed_{false};
    std::unique_ptr<dxinfer::CallbackInference> inf_;  // last: its destructor still delivers results
};

/// Pipeline element of one stream: feeds the shared encoder, sends the packet on with the result.
class EncodeElement : public dxpipe::Element, public dxpipe::InputSpecProvider {
public:
    explicit EncodeElement(std::shared_ptr<ImageEncoder> enc);
    dxpipe::InputSpec input_spec() const override { return enc_->input_spec(); }

protected:
    void process(dxpipe::Packet&& p) override;
    void on_eos() override { wait_idle(); }
    void on_stop() override { wait_idle(); }

private:
    struct Pending {  // outlives the element: the last callback still holds it
        std::mutex m;
        std::condition_variable cv;
        int n = 0;
    };
    void wait_idle();

    std::shared_ptr<ImageEncoder> enc_;
    std::shared_ptr<Pending> pending_;
};

}  // namespace clipev
