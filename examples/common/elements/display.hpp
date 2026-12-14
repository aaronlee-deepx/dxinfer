// DisplaySink: shows every rendered view in its own window, all from ONE GUI thread
// (OpenCV highgui must not be driven from several threads). Fan-in: link any number of
// RenderElements to it; the View meta selects the window.
//   q / ESC / closing a window -> the pipeline stops (sources stop, EOS drains the rest).
// Mode None consumes the frames without a window (benchmarks, headless runs).
// Keeps per-view fps and end-to-end latency (capture -> shown).
#pragma once

#include "pipeline/element.hpp"

#include <dxinfer/stats.hpp>

#include <map>
#include <mutex>
#include <string>

namespace dxelements {

class DisplaySink : public dxpipe::Element {
public:
    enum class Mode { Windows, None };
    struct Config {
        std::string name = "display";
        Mode mode = Mode::Windows;
    };

    struct ViewStats {
        uint64_t frames = 0;
        double fps = 0;
        dxinfer::LatencySummary latency;  ///< capture -> shown, us
    };

    explicit DisplaySink(Config c);
    std::map<std::string, ViewStats> view_stats() const;
    void report(std::ostream& os) const override;

protected:
    void process(dxpipe::Packet&& p) override;
    void on_stop() override;

private:
    struct PerView {
        uint64_t frames = 0;
        dxpipe::Clock::time_point first{}, last{};
        dxinfer::LatencyHistogram lat;
        bool window = false;
    };
    Config cfg_;
    mutable std::mutex m_;
    std::map<std::string, PerView> views_;
    bool any_window_ = false;
};

}  // namespace dxelements
