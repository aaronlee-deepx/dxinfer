// dxpipe RateMeter: events per second over a sliding time window (e.g. the fps shown in a HUD).
//
// rate = (frames in the window - 1) / (time from the oldest to the newest of them). Unlike an
// average of 1/interval, uneven spacing does not inflate it: 24 frames a second read 24 fps
// however they are bunched. Not thread-safe: one meter per thread.
#pragma once

#include <chrono>
#include <deque>

namespace dxpipe {

class RateMeter {
public:
    using Clock = std::chrono::steady_clock;

    explicit RateMeter(Clock::duration window = std::chrono::seconds(1)) : window_(window) {}

    /// Record an event at `t` (non-decreasing) and return the current rate.
    double tick(Clock::time_point t)
    {
        times_.push_back(t);
        while (times_.size() > 1 && t - times_.front() > window_) times_.pop_front();
        if (times_.size() < 2) {
            rate_ = 0.0;
        } else {
            const double span = std::chrono::duration<double>(times_.back() - times_.front()).count();
            rate_ = span > 0 ? static_cast<double>(times_.size() - 1) / span : 0.0;
        }
        return rate_;
    }

    double rate() const noexcept { return rate_; }

private:
    Clock::duration window_;
    std::deque<Clock::time_point> times_;
    double rate_ = 0.0;
};

}  // namespace dxpipe
