#include "pipeline/elements/render.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ostream>
#include <stdexcept>

namespace dxelements {

using dxpipe::Clock;

RenderElement::RenderElement(Config c, std::shared_ptr<const dxmodels::IVisualizer> vis)
    : Element(c.name, 1, true), cfg_(std::move(c)), vis_(std::move(vis))
{
    if (!vis_) throw std::invalid_argument("RenderElement: no visualizer");
    if (cfg_.view.empty()) cfg_.view = cfg_.name;
    if (cfg_.pool < 2) cfg_.pool = 2;
    view_ = std::make_shared<const View>(View{cfg_.view});
}

void RenderElement::process(dxpipe::Packet&& p)
{
    const dxpipe::Frame* src = p.frame();
    if (!src) throw std::runtime_error("packet without a frame");
    const int fw = src->width(), fh = src->height();
    int tw = 0, th = 0;
    dxpipe::fit_within(fw, fh, cfg_.max_w, cfg_.max_h, &tw, &th);

    cv::Mat img;
    dxpipe::Frame* own = (tw == fw && th == fh) ? p.writable_frame() : nullptr;
    if (own) {  // sole holder: draw on the original frame
        img = cv::Mat(fh, fw, CV_8UC3, own->data(), own->stride());
        ++in_place_;
    } else {    // shared (or resized): draw on our own canvas
        std::shared_ptr<dxinfer::BufferPool> pool;
        {
            std::lock_guard<std::mutex> lk(pool_m_);
            if (!pool_ || pool_w_ != tw || pool_h_ != th) {
                pool_ = dxinfer::BufferPool::create(static_cast<size_t>(tw) * static_cast<size_t>(th) * 3, cfg_.pool);
                pool_w_ = tw;
                pool_h_ = th;
                if (interrupted_) pool_->shutdown();
            }
            pool = pool_;
        }
        dxinfer::PooledBuffer b = pool->acquire();
        if (!b) return;  // stopping
        std::shared_ptr<dxpipe::Frame> canvas = dxpipe::Frame::wrap(std::move(b), tw, th, src->format());
        const cv::Mat in(fh, fw, CV_8UC3, const_cast<uint8_t*>(src->data()), src->stride());
        img = cv::Mat(th, tw, CV_8UC3, canvas->data(), canvas->stride());
        if (tw == fw && th == fh) in.copyTo(img);
        else cv::resize(in, img, img.size(), 0, 0, cv::INTER_AREA);
        p.set_frame(std::move(canvas));  // our reference to the shared frame is dropped here
        ++copied_;
    }
    const uint8_t* const drawn = img.data;
    vis_->draw(img, p, static_cast<float>(tw) / static_cast<float>(fw), static_cast<float>(th) / static_cast<float>(fh));
    if (img.data != drawn) throw std::logic_error("visualizer reallocated the image");

    if (cfg_.hud) {
        const auto now = Clock::now();
        const double fps = rate_.tick(now);  // frames in the last second (an average of 1/dt over-reads)
        const double lat_ms = std::chrono::duration<double, std::milli>(now - p.t_capture).count();
        char text[160];
        std::snprintf(text, sizeof(text), "%s  %.1f fps  %.0f ms  #%llu", cfg_.view.c_str(), fps, lat_ms,
                      static_cast<unsigned long long>(p.seq));
        const double fs = std::max(0.5, img.rows / 900.0);
        const int thick = std::max(1, static_cast<int>(fs * 2));
        int base = 0;
        const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, fs, thick, &base);
        cv::rectangle(img, cv::Rect(0, 0, std::min(img.cols, ts.width + 16), std::min(img.rows, ts.height + base + 12)),
                      cv::Scalar(0, 0, 0), cv::FILLED);
        cv::putText(img, text, cv::Point(8, ts.height + 6), cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar(255, 255, 255),
                    thick, cv::LINE_AA);
    }
    p.set_meta<View>(view_);
    emit(std::move(p));
}

void RenderElement::interrupt()
{
    std::lock_guard<std::mutex> lk(pool_m_);
    interrupted_ = true;
    if (pool_) pool_->shutdown();
}

void RenderElement::report(std::ostream& os) const
{
    os << "[" << name() << "] view '" << cfg_.view << "'  drawn in place " << in_place_.load() << ", copied "
       << copied_.load() << "\n";
}

}  // namespace dxelements
