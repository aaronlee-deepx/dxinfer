#include "pipeline/elements/display.hpp"

#include "pipeline/elements/render.hpp"

#include <opencv2/highgui.hpp>

#include <chrono>
#include <cstdio>
#include <ostream>
#include <vector>

namespace dxelements {

using dxpipe::Clock;

DisplaySink::DisplaySink(Config c)
    : Element(c.name, 1, true), cfg_(std::move(c)), pacer_(std::chrono::milliseconds(cfg_.pump_ms > 0 ? cfg_.pump_ms : 16))
{
}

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

    if (new_window) open_window(name);
    const cv::Mat img(f->height(), f->width(), CV_8UC3, const_cast<uint8_t*>(f->data()), f->stride());
    show(name, img);

    // GUI event loop, once per round of windows: paints every window updated since the last run, reads keys
    const auto t = Clock::now();
    if (pacer_.shown(name, windows_, t) || new_window) {
        const int key = cv::waitKey(1);
        pacer_.ran(Clock::now());
        ++loop_runs_;
        if (key == 'q' || key == 'Q' || key == 27) {
            request_pipeline_stop();
            return;
        }
    }
    // windows closed by the user
    if (t - last_check_ >= std::chrono::milliseconds(cfg_.check_ms)) {
        const bool first = last_check_ == Clock::time_point{};
        last_check_ = t;
        if (!first) {
            std::vector<std::string> names;
            {
                std::lock_guard<std::mutex> lk(m_);
                for (const auto& kv : views_)
                    if (kv.second.window) names.push_back(kv.first);
            }
            for (const std::string& n : names)
                if (cv::getWindowProperty(n, cv::WND_PROP_VISIBLE) < 1) {
                    request_pipeline_stop();
                    return;
                }
        }
    }
}

void DisplaySink::set_gl(const std::string& name, bool gl)
{
    std::lock_guard<std::mutex> lk(m_);
    views_[name].gl = gl;
}

bool DisplaySink::is_gl(const std::string& name) const
{
    std::lock_guard<std::mutex> lk(m_);
    const auto it = views_.find(name);
    return it != views_.end() && it->second.gl;
}

void DisplaySink::gl_failed(const char* what)
{
    if (gl_failed_) return;
    gl_failed_ = true;
    std::string why = what ? what : "";
    const size_t nl = why.find_first_of("\r\n", why.find_first_not_of("\r\n"));
    if (nl != std::string::npos) why.resize(nl);
    std::fprintf(stderr, "[%s] OpenGL windows not available here, using normal windows (%s)\n", name().c_str(),
                 why.c_str());
}

void DisplaySink::open_window(const std::string& name)
{
    any_window_ = true;
    ++windows_;
    if (cfg_.opengl && !gl_failed_) {
        try {
            cv::namedWindow(name, cv::WINDOW_AUTOSIZE | cv::WINDOW_OPENGL);
            set_gl(name, true);
            return;
        } catch (const cv::Exception& e) {
            gl_failed(e.what());  // e.g. OpenCV built without OpenGL
        }
    }
    cv::namedWindow(name, cv::WINDOW_AUTOSIZE);
    set_gl(name, false);
}

void DisplaySink::show(const std::string& name, const cv::Mat& img)
{
    if (is_gl(name)) {
        if (!gl_failed_) {
            try {
                cv::imshow(name, img);
                return;
            } catch (const cv::Exception& e) {
                gl_failed(e.what());  // e.g. no GL context (offscreen)
            }
        }
        cv::destroyWindow(name);  // OpenGL does not work here: same window, without OpenGL
        cv::namedWindow(name, cv::WINDOW_AUTOSIZE);
        set_gl(name, false);
    }
    cv::imshow(name, img);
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
        s.opengl = kv.second.gl;
        out[kv.first] = s;
    }
    return out;
}

void DisplaySink::report(std::ostream& os) const
{
    for (const auto& kv : view_stats()) {
        const char* window = cfg_.mode != Mode::Windows ? "" : kv.second.opengl ? "  [OpenGL window]" : "  [normal window]";
        char line[288];
        std::snprintf(line, sizeof(line),
                      "[%s] %-10s frames %6llu  %6.1f fps  capture->shown ms: mean %6.1f  p50 %6.1f  p99 %6.1f%s\n",
                      name().c_str(), kv.first.c_str(), static_cast<unsigned long long>(kv.second.frames), kv.second.fps,
                      kv.second.latency.mean / 1000.0, kv.second.latency.p50 / 1000.0, kv.second.latency.p99 / 1000.0,
                      window);
        os << line;
    }
    if (cfg_.mode == Mode::Windows) {
        uint64_t images = 0;
        for (const auto& kv : view_stats()) images += kv.second.frames;
        const uint64_t runs = loop_runs_.load();
        os << "[" << name() << "] GUI event loop runs " << runs << " for " << images << " images ("
           << (runs ? static_cast<double>(images) / static_cast<double>(runs) : 0.0) << " images per run)\n";
    }
}

}  // namespace dxelements
