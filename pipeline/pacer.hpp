// dxpipe Pacer: release frames of a file at the file's own rate.
//
// Frame `seq` is due at start + seq / fps. When the caller is more than one frame late (the
// pipeline stalled: first inference, windows opening ...), the schedule restarts from now
// instead of catching up, so playback never runs faster than the file: after a stall it just
// continues at the normal rate. Lateness under one frame is absorbed by the schedule.
#pragma once

#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace dxpipe {

class Pacer {
public:
    using Clock = std::chrono::steady_clock;

    Pacer(double fps, Clock::time_point start) : period_(check(fps)), start_(start) {}

    /// When to release frame `seq`, asked at `now` (sleep until the returned time).
    Clock::time_point due(uint64_t seq, Clock::time_point now)
    {
        const Clock::time_point d = start_ + offset(seq);
        if (now > d + offset(1)) {  // more than one frame late: restart the schedule here
            start_ = now - offset(seq);
            ++rebases_;
            return now;
        }
        return d;
    }

    /// How many times the schedule was restarted after a stall.
    uint64_t rebases() const noexcept { return rebases_; }

private:
    static double check(double fps)
    {
        if (!(fps > 0)) throw std::invalid_argument("Pacer: fps must be > 0");
        return 1.0 / fps;
    }
    Clock::duration offset(uint64_t frames) const
    {
        return std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(period_ * static_cast<double>(frames)));
    }

    double period_;  // seconds per frame
    Clock::time_point start_;
    uint64_t rebases_ = 0;
};

}  // namespace dxpipe
