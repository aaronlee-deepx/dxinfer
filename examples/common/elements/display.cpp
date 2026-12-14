#include "elements/display.hpp"

#include "elements/render.hpp"

#include <opencv2/highgui.hpp>

#include <chrono>
#include <cstdio>
#include <ostream>

namespace dxelements {

using dxpipe::Clock;

DisplaySink::DisplaySink(Config c) : Element(c.name, 1, true), cfg_(std::move(c)) {}

void DisplaySink::process(dxpipe::Packet&& p)
{
    const dxpipe::Frame* f = p.frame();
    const View* v = p.meta<View>();
    if (!f) return;
    const std::string name = v ? v->name : std::string("view");
    const auto now = Clock::now();
    bool new_window = false;
    {
        std::lock_guard<std::mutex> lk(m_);
        PerView& pv = views_[name];
        if (pv.frames == 0) pv.first = now;
        pv.last = now;
        ++pv.frames;
        if (p.t_capture != Clock::time_point{})
            pv.lat.add(std::chrono::duration<double, std::micro>(now - p.t_capture).count());
        if (cfg_.mode == Mode::Windows && !pv.window) {
            pv.window = true;
            new_window = true;
        }
    }
    if (cfg_.mode != Mode::Windows) return;

    if (new_window) {
        cv::namedWindow(name, cv::WINDOW_AUTOSIZE);
        any_window_ = true;
    }
    const cv::Mat img(f->height(), f->width(), CV_8UC3, const_cast<uint8_t*>(f->data()), f->stride());
    cv::imshow(name, img);
    const int key = cv::waitKey(1);
    if (key == 'q' || key == 'Q' || key == 27) {
        request_pipeline_stop();
        return;
    }
    // a window closed by the user
    if (!new_window && cv::getWindowProperty(name, cv::WND_PROP_VISIBLE) < 1) request_pipeline_stop();
}

void DisplaySink::on_stop()
{
    if (any_window_) cv::destroyAllWindows();
}

std::map<std::string, DisplaySink::ViewStats> DisplaySink::view_stats() const
{
    std::map<std::string, ViewStats> out;
    std::lock_guard<std::mutex> lk(m_);
    for (const auto& kv : views_) {
        ViewStats s;
        s.frames = kv.second.frames;
        const double sec = std::chrono::duration<double>(kv.second.last - kv.second.first).count();
        s.fps = (s.frames > 1 && sec > 0) ? static_cast<double>(s.frames - 1) / sec : 0.0;
        s.latency = dxinfer::LatencySummary::from(kv.second.lat);
        out[kv.first] = s;
    }
    return out;
}

void DisplaySink::report(std::ostream& os) const
{
    for (const auto& kv : view_stats()) {
        char line[256];
        std::snprintf(line, sizeof(line),
                      "[%s] %-10s frames %6llu  %6.1f fps  capture->shown ms: mean %6.1f  p50 %6.1f  p99 %6.1f\n",
                      name().c_str(), kv.first.c_str(), static_cast<unsigned long long>(kv.second.frames), kv.second.fps,
                      kv.second.latency.mean / 1000.0, kv.second.latency.p50 / 1000.0, kv.second.latency.p99 / 1000.0);
        os << line;
    }
}

}  // namespace dxelements
