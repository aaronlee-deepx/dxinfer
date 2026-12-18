// Host tests for dxpipe timing helpers (no OpenCV, no NPU):
//  - Pacer: file playback at the file's fps that never catches up with a burst after a stall
//  - RateMeter: fps over a sliding window, stable under uneven frame arrival
//  - fit_within: aspect-preserving size limit (source max size, window size)
#include "test_common.hpp"

#include "pipeline/geometry.hpp"
#include "pipeline/pacer.hpp"
#include "pipeline/rate_meter.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace dxpipe;
using namespace std::chrono;
using Clock = std::chrono::steady_clock;

namespace {

Clock::time_point at_ms(Clock::time_point t0, double ms)
{
    return t0 + duration_cast<Clock::duration>(duration<double, std::milli>(ms));
}
double ms_between(Clock::time_point a, Clock::time_point b) { return duration<double, std::milli>(b - a).count(); }

void pacer_on_time_follows_the_file_rate()
{
    const auto t0 = Clock::now();
    Pacer p(25.0, t0);  // 40 ms per frame
    for (uint64_t s = 0; s < 10; ++s) {
        const auto due = p.due(s, at_ms(t0, 40.0 * s - 5));  // asked a little early each time
        CHECK(std::abs(ms_between(t0, due) - 40.0 * s) < 0.01);
    }
    CHECK(p.rebases() == 0);
}

void pacer_small_lateness_is_absorbed()
{
    const auto t0 = Clock::now();
    Pacer p(25.0, t0);
    // frame 3 is due at 120 ms; asking at 150 ms (late by less than one frame) keeps the schedule
    const auto due = p.due(3, at_ms(t0, 150));
    CHECK(std::abs(ms_between(t0, due) - 120.0) < 0.01);
    CHECK(p.rebases() == 0);
}

void pacer_after_a_stall_resumes_at_the_file_rate_without_a_burst()
{
    const auto t0 = Clock::now();
    Pacer p(25.0, t0);
    for (uint64_t s = 0; s < 5; ++s) p.due(s, at_ms(t0, 40.0 * s));
    // stall: frame 5 (due at 200 ms) is asked for at 2000 ms
    const auto now = at_ms(t0, 2000);
    const auto d5 = p.due(5, now);
    CHECK(d5 == now);  // released now, not "1.8 s ago"
    CHECK(p.rebases() == 1);
    // the following frames are spaced one period apart again: no back-to-back catch-up
    Clock::time_point prev = d5;
    for (uint64_t s = 6; s < 12; ++s) {
        const auto d = p.due(s, prev);  // asked right after the previous release
        CHECK(std::abs(ms_between(prev, d) - 40.0) < 0.01);
        prev = d;
    }
    CHECK(p.rebases() == 1);
}

void pacer_rejects_bad_fps()
{
    CHECK_THROWS(Pacer(0.0, Clock::now()), std::invalid_argument);
    CHECK_THROWS(Pacer(-1.0, Clock::now()), std::invalid_argument);
}

// Uneven arrival at an average 24 fps: 20 ms and 63.33 ms gaps alternate (mean 41.67 ms).
std::vector<Clock::time_point> jittered_24fps(Clock::time_point t0, int frames)
{
    std::vector<Clock::time_point> t;
    double ms = 0;
    for (int i = 0; i < frames; ++i) {
        t.push_back(at_ms(t0, ms));
        ms += (i % 2 == 0) ? 20.0 : 63.333;
    }
    return t;
}

/// The formula RenderElement's HUD used before: EMA of 1/dt.
double old_hud_formula(const std::vector<Clock::time_point>& t)
{
    double fps = 0;
    for (size_t i = 1; i < t.size(); ++i) {
        const double dt = duration<double>(t[i] - t[i - 1]).count();
        fps = fps > 0 ? 0.9 * fps + 0.1 / dt : 1.0 / dt;
    }
    return fps;
}

void rate_meter_reads_the_true_rate_under_jitter()
{
    const auto t = jittered_24fps(Clock::now(), 24 * 4);
    RateMeter m(seconds(1));
    double r = 0;
    for (const auto& x : t) r = m.tick(x);
    std::printf("  jittered 24 fps: RateMeter %.2f, old HUD formula %.2f\n", r, old_hud_formula(t));
    CHECK(r > 23.0 && r < 25.0);
    CHECK(old_hud_formula(t) > 26.0);  // why the HUD read 25-30 on a 24 fps stream
    CHECK(std::abs(m.rate() - r) < 1e-9);
}

void rate_meter_edges()
{
    const auto t0 = Clock::now();
    RateMeter m(seconds(1));
    CHECK(m.rate() == 0.0);
    CHECK(m.tick(t0) == 0.0);  // one frame: no rate yet
    CHECK(std::abs(m.tick(at_ms(t0, 100)) - 10.0) < 1e-6);
    // a long pause leaves only the newest frames in the window
    m.tick(at_ms(t0, 5000));
    const double r = m.tick(at_ms(t0, 5050));
    CHECK(std::abs(r - 20.0) < 1e-6);
}

void fit_within_keeps_aspect()
{
    int w = 0, h = 0;
    fit_within(2048, 1080, 1280, 720, &w, &h);
    CHECK(w == 1280 && h == 675);
    fit_within(1920, 1080, 1280, 720, &w, &h);
    CHECK(w == 1280 && h == 720);
    fit_within(1080, 1920, 1280, 720, &w, &h);  // portrait
    CHECK(w == 405 && h == 720);
    fit_within(640, 480, 1280, 720, &w, &h);  // smaller: unchanged (never upscales)
    CHECK(w == 640 && h == 480);
    fit_within(3840, 2160, 0, 0, &w, &h);  // 0 = no limit
    CHECK(w == 3840 && h == 2160);
    fit_within(3840, 2160, 0, 540, &w, &h);  // height limit only
    CHECK(w == 960 && h == 540);
}

}  // namespace

int main()
{
    RUN(pacer_on_time_follows_the_file_rate);
    RUN(pacer_small_lateness_is_absorbed);
    RUN(pacer_after_a_stall_resumes_at_the_file_rate_without_a_burst);
    RUN(pacer_rejects_bad_fps);
    RUN(rate_meter_reads_the_true_rate_under_jitter);
    RUN(rate_meter_edges);
    RUN(fit_within_keeps_aspect);
    return report("test_pipeline_timing");
}
