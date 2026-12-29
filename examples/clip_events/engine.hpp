// Engine: video source -> CLIP image encoder on the NPU -> EventScorer.
//
//   VideoSource -> PreprocessElement -> InferElement -> ScoreSink
//
// Built on the dxpipe elements of examples/common. One Engine runs one source at a time; start()
// builds a new pipeline (and loads the model), so call it from a worker thread in a GUI.
#pragma once

#include "core/event_scorer.hpp"
#include "pipeline/frame.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <string>

namespace clipev {

class ScoreSink;

struct EngineConfig {
    std::string model;                ///< CLIP image encoder .dxnn
    std::string camera_api = "auto";
    bool pace_native = true;          ///< files: play at their own speed; false = as fast as possible
    std::function<void(double)> on_scored;  ///< after every scored frame, with its event-clock time (engine thread)
};

struct EngineStats {
    double fps = 0;            ///< scored frames per second, last second
    double latency_ms = 0;     ///< frame captured -> scored, median since start
    double npu_ms = 0;         ///< fed -> result, median since start
    uint64_t frames = 0;
    uint64_t dropped = 0;      ///< live sources: older frames replaced by a newer one
    int width = 0, height = 0;
    double source_fps = 0;
};

class Engine {
public:
    enum class State { Idle, Running, Finished, Failed };

    Engine(EngineConfig c, EventScorer& scorer);
    ~Engine();

    /// Camera index ("0"), video file or stream URL. Stops the current source first.
    /// Throws std::exception when the model or the source cannot be opened.
    void start(const std::string& source);
    void stop();

    State state() const;           ///< Finished: end of the file, or the camera went away
    std::string error() const;
    bool live() const noexcept { return live_.load(); }

    /// Latest scored frame (BGR); nullptr before the first one. `seq` changes with every new frame.
    std::shared_ptr<const dxpipe::Frame> latest(uint64_t* seq) const;
    /// Event clock, seconds: position in a file, or Unix time for a live source.
    double now() const;
    EngineStats stats() const;
    void print_stats(std::ostream& os) const;

private:
    struct Run;
    std::shared_ptr<Run> run() const;

    const EngineConfig cfg_;
    EventScorer& scorer_;
    mutable std::mutex m_;       // guards run_
    std::mutex control_m_;       // serialises start / stop
    std::shared_ptr<Run> run_;
    std::atomic<bool> live_{true};
};

}  // namespace clipev
