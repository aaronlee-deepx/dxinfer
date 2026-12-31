// DisplaySink: shows every rendered view in its own window, all from ONE GUI thread
// (OpenCV highgui must not be driven from several threads). Fan-in: link any number of
// RenderElements to it; the View meta selects the window.
//   q / ESC / closing a window -> the pipeline stops (sources stop, EOS drains the rest).
// Mode None consumes the frames without a window (benchmarks, headless runs).
// Keeps per-view fps and end-to-end latency (capture -> shown).
//
// GUI cost: imshow only hands the image to the GUI; the windows are painted while the GUI event
// loop runs (cv::waitKey). The loop runs once per ROUND - when every window has a new image - so
// all windows are painted together (EventLoopPacer), instead of a run after every image (each run
// has a fixed cost: Raspberry Pi 5 + Qt, three camera windows ~27 -> ~30 fps). A window that has
// no new image never holds the others back:
// the loop also runs once pump_ms has passed since the end of the previous run.
// The "window closed?" check runs every check_ms.
//
// OpenGL windows (Config::opengl, off by default): the image is uploaded as a texture and the GPU
// draws it. That uses less CPU per image, but on a Raspberry Pi 5 (Qt, Wayland) each imshow then
// waits for the screen, so three camera windows ran at ~24 fps instead of ~30 with normal windows.
// When OpenCV was built without OpenGL, or no GL context can be made, the window falls back to a
// normal one with a one-line note.
#pragma once

#include "pipeline/element.hpp"

#include <dxinfer/stats.hpp>

#include <opencv2/core.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>

namespace dxelements {

/// When to run the GUI event loop: once every window has a new image since the last run, or
/// once max_gap has passed since the END of the last run. No OpenCV: unit-tested on the host.
class EventLoopPacer {
public:
    using Clock = std::chrono::steady_clock;
    explicit EventLoopPacer(Clock::duration max_gap) : max_gap_(max_gap) {}

    /// `window` got a new image at `now` (`windows` open in total). True: run the loop now.
    bool shown(const std::string& window, size_t windows, Clock::time_point now)
    {
        fresh_.insert(window);
        return fresh_.size() >= windows || now - last_end_ >= max_gap_;
    }
    /// The loop finished at `end`.
    void ran(Clock::time_point end)
    {
        fresh_.clear();
        last_end_ = end;
        ++runs_;
    }
    uint64_t runs() const noexcept { return runs_; }

private:
    Clock::duration max_gap_;
    std::set<std::string> fresh_;
    Clock::time_point last_end_{};
    uint64_t runs_ = 0;
};

class DisplaySink : public dxpipe::Element {
public:
    enum class Mode { Windows, None };
    struct Config {
        std::string name = "display";
        Mode mode = Mode::Windows;
        int pump_ms = 16;    ///< run the GUI event loop at least this often (one 60 Hz refresh)
        int check_ms = 250;  ///< look for windows closed by the user this often
        bool opengl = false;  ///< OpenGL windows when available (else normal windows)
    };

    struct ViewStats {
        uint64_t frames = 0;
        double fps = 0;
        dxinfer::LatencySummary latency;  ///< capture -> shown, us
        bool opengl = false;               ///< shown in an OpenGL window
    };

    explicit DisplaySink(Config c);
    std::map<std::string, ViewStats> view_stats() const;
    void report(std::ostream& os) const override;

protected:
    void process(dxpipe::Packet&& p) override;
    void on_stop() override;

private:
    void open_window(const std::string& name);
    void show(const std::string& name, const cv::Mat& img);
    void gl_failed(const char* what);
    void set_gl(const std::string& name, bool gl);
    bool is_gl(const std::string& name) const;

    struct PerView {
        uint64_t frames = 0;
        dxpipe::Clock::time_point first{}, last{};
        dxinfer::LatencyHistogram lat;
        bool window = false;
        bool gl = false;  // OpenGL window
    };
    Config cfg_;
    mutable std::mutex m_;
    std::map<std::string, PerView> views_;
    bool any_window_ = false;
    bool gl_failed_ = false;  // display thread only: OpenGL windows do not work here
    // display thread only
    EventLoopPacer pacer_{std::chrono::milliseconds(16)};
    size_t windows_ = 0;
    dxpipe::Clock::time_point last_check_{};
    std::atomic<uint64_t> loop_runs_{0};
};

}  // namespace dxelements
