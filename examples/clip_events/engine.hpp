// Engine: one stream. Video source -> CLIP image encoder on the NPU -> EventScorer.
//
//   VideoSource -> PreprocessElement -> EncodeElement -> ScoreSink
//
// Several Engines share one ImageEncoder. start() opens the source, which can take a second for a
// camera, so call it from a worker thread in a GUI.
#pragma once

#include "core/event_scorer.hpp"
#include "pipeline/frame.hpp"

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <string>

namespace clipev {

class ImageEncoder;
class ScoreSink;

struct EngineConfig {
    std::string camera_api = "auto";
    bool pace_native = true;          ///< files: play at their own speed; false = as fast as possible
    bool loop = false;                ///< files: start again at the end; the event clock is then Unix time
    std::function<void(double)> on_scored;  ///< after every scored frame, with its event-clock time (engine thread)
};

struct EngineStats {
    double fps = 0;            ///< scored frames per second, last second
    double latency_ms = 0;     ///< frame captured -> scored, median since start
    double inference_ms = 0;   ///< fed -> result, median since start
    uint64_t frames = 0;
    uint64_t dropped = 0;      ///< live sources and loops: older frames replaced by a newer one
    int width = 0, height = 0;
    double source_fps = 0;
};

class Engine {
public:
    enum class State { Idle, Running, Finished, Failed };

    Engine(EngineConfig c, EventScorer& scorer);
    ~Engine();

    /// Camera index ("0"), video file or stream URL. Stops the current source first.
    /// Throws std::exception when the source cannot be opened.
    void start(const std::string& source, std::shared_ptr<ImageEncoder> encoder);
    void stop();

    State state() const;           ///< Finished: end of the file, or the camera went away
    std::string error() const;

    /// Latest scored frame (BGR); nullptr before the first one.
    std::shared_ptr<const dxpipe::Frame> latest() const;
    /// Event clock, seconds: position in a file, or Unix time for a live or looping source.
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
};

}  // namespace clipev
