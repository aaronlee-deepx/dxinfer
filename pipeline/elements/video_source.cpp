#include "pipeline/elements/video_source.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <ostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace dxelements {

using dxpipe::Clock;

VideoSource::Kind VideoSource::classify(const std::string& uri)
{
    if (!uri.empty() && std::all_of(uri.begin(), uri.end(), [](unsigned char c) { return std::isdigit(c) != 0; }))
        return Kind::Camera;
    if (uri.find("://") != std::string::npos) return Kind::Network;
    return Kind::File;
}

std::vector<int> VideoSource::camera_apis(const std::string& camera_api)
{
    if (camera_api == "auto") {
#if defined(__linux__)
        return {cv::CAP_V4L2, cv::CAP_ANY};  // V4L2: the kernel camera API, no extra layer
#else
        return {cv::CAP_ANY};  // Windows: OpenCV picks Media Foundation (MSMF) first
#endif
    }
    if (camera_api == "any") return {cv::CAP_ANY};
    if (camera_api == "v4l2") return {cv::CAP_V4L2};
    if (camera_api == "gstreamer") return {cv::CAP_GSTREAMER};
    if (camera_api == "msmf") return {cv::CAP_MSMF};
    if (camera_api == "dshow") return {cv::CAP_DSHOW};
    throw std::invalid_argument("camera_api must be auto, v4l2, gstreamer, msmf, dshow or any, got '" + camera_api +
                                "'");
}

VideoSource::VideoSource(Config c) : SourceElement(c.name), cfg_(std::move(c)), kind_(classify(cfg_.uri))
{
    if (cfg_.uri.empty()) throw std::invalid_argument("VideoSource: empty source");
    (void)camera_apis(cfg_.camera_api);  // validate now, not at start
    if (cfg_.pool_frames < 2) cfg_.pool_frames = 2;
}

bool VideoSource::open()
{
    cap_.release();
    switch (kind_) {
    case Kind::Camera: {
        // No CAP_PROP_BUFFERSIZE: this element reads the camera continuously on its own thread
        // (live sources never wait for the pipeline), so the driver queue does not build up, and
        // a 1-buffer queue can make some V4L2 drivers drop frames while that buffer is held.
        const int index = std::stoi(cfg_.uri);
        for (int api : camera_apis(cfg_.camera_api))
            if (cap_.open(index, api)) break;
        if (cap_.isOpened() && cfg_.camera_width > 0 && cfg_.camera_height > 0) {
            cap_.set(cv::CAP_PROP_FRAME_WIDTH, cfg_.camera_width);
            cap_.set(cv::CAP_PROP_FRAME_HEIGHT, cfg_.camera_height);
        }
        break;
    }
    case Kind::Network:
        cap_.open(cfg_.uri, cv::CAP_FFMPEG, std::vector<int>{cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                             cv::CAP_PROP_READ_TIMEOUT_MSEC, 5000});
        break;
    case Kind::File:
        cap_.open(cfg_.uri, cv::CAP_ANY);
        break;
    }
    if (!cap_.isOpened()) return false;
    try {
        backend_ = cap_.getBackendName();
    } catch (const cv::Exception&) {
        backend_ = "?";
    }
    return true;
}

void VideoSource::on_start()
{
    if (kind_ == Kind::File && !std::ifstream(cfg_.uri).good())
        throw std::runtime_error("video file not found: " + cfg_.uri);
    if (!open()) throw std::runtime_error("cannot open video source: " + cfg_.uri);
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    if (!(fps_ > 0 && fps_ < 1000)) fps_ = 30.0;
    in_w_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH));
    in_h_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT));
    if (in_w_ > 0 && in_h_ > 0) ensure_pool();
    t0_ = Clock::now();
    pacer_.reset(new dxpipe::Pacer(fps_, t0_));
}

void VideoSource::ensure_pool()
{
    int w = 0, h = 0;
    dxpipe::fit_within(in_w_, in_h_, cfg_.max_width, cfg_.max_height, &w, &h);
    if (pool_ && w == w_ && h == h_) return;
    w_ = w;
    h_ = h;
    pool_ = dxinfer::BufferPool::create(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, cfg_.pool_frames);
    if (interrupted_) pool_->shutdown();
}

bool VideoSource::read_into_pool(dxpipe::Packet& p)
{
    // 1. the pool frame to fill (once the size is known)
    dxinfer::PooledBuffer b;
    if (pool_) {
        b = is_live() ? pool_->try_acquire() : pool_->acquire();
        if (!b) {
            if (interrupted_) return false;
            // live and every frame is still in use downstream: read anyway (keep the device drained), drop
            if (!cap_.read(scratch_) || scratch_.empty()) return false;
            ++read_;
            ++dropped_;
            p = dxpipe::Packet();
            return true;
        }
    }

    // 2. decode: straight into the pool frame when no resize is needed, otherwise into scratch_
    const bool direct = b && w_ == in_w_ && h_ == in_h_;
    cv::Mat direct_mat;
    if (direct) direct_mat = cv::Mat(h_, w_, CV_8UC3, b.data());
    cv::Mat& target = direct ? direct_mat : scratch_;
    if (!cap_.read(target) || target.empty()) return false;
    if (target.type() != CV_8UC3) throw std::runtime_error("VideoSource: decoder did not produce BGR8 frames");
    if (direct && target.data == b.data() && target.cols == w_ && target.rows == h_) {
        p.set_frame(dxpipe::Frame::wrap(std::move(b), w_, h_, dxpipe::PixelFormat::BGR8));
        return true;  // zero-copy: the decoder wrote into our frame
    }
    const cv::Mat frame = target;  // the decoded image (the backend's buffer or scratch_)

    // 3. first frame of an unknown-size source, or the stream changed size: (re)size the pool
    if (!pool_ || frame.cols != in_w_ || frame.rows != in_h_) {
        in_w_ = frame.cols;
        in_h_ = frame.rows;
        b.reset();
        ensure_pool();
        b = pool_->acquire();
        if (!b) return false;
    }

    // 4. into the pool frame: the size limit's resize, or a copy when the backend kept its buffer
    cv::Mat out(h_, w_, CV_8UC3, b.data());
    if (frame.cols == w_ && frame.rows == h_) {
        frame.copyTo(out);
        ++decoder_copies_;
    } else {
        cv::resize(frame, out, out.size(), 0, 0, cv::INTER_AREA);
        if (out.data != b.data()) throw std::logic_error("VideoSource: resize reallocated the pool frame");
        ++resized_;
    }
    p.set_frame(dxpipe::Frame::wrap(std::move(b), w_, h_, dxpipe::PixelFormat::BGR8));
    return true;
}

/// Back to the first frame of a file. False when the last round had no frame at all (unreadable file).
bool VideoSource::rewind()
{
    if (seq_ == round_start_) return false;
    loop_base_ms_ += static_cast<int64_t>(static_cast<double>(seq_ - round_start_) * 1000.0 / fps_);
    round_start_ = seq_;
    return cap_.set(cv::CAP_PROP_POS_FRAMES, 0) || open();
}

bool VideoSource::produce()
{
    if (cfg_.max_frames && seq_ >= cfg_.max_frames) return false;
    if (kind_ == Kind::File && cfg_.pace_native)  // the file's own rate; no catch-up burst after a stall
        std::this_thread::sleep_until(pacer_->due(seq_, Clock::now()));
    dxpipe::Packet p;
    for (int attempt = 0;; ++attempt) {
        if (stop_requested() || interrupted_) return false;
        if (read_into_pool(p)) break;
        if (cfg_.loop && kind_ == Kind::File && !interrupted_ && !stop_requested() && rewind()) continue;
        if (interrupted_ || kind_ != Kind::Network || attempt >= cfg_.reconnect) return false;  // end of stream
        std::fprintf(stderr, "[%s] read failed, reconnecting (%d/%d): %s\n", name().c_str(), attempt + 1, cfg_.reconnect,
                     cfg_.uri.c_str());
        ++reconnects_;
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (!open()) continue;
    }
    if (!p.frame()) return true;  // live frame dropped (pool empty)
    ++read_;
    p.seq = seq_++;
    p.t_capture = Clock::now();
    p.pts_ms = kind_ == Kind::File
                   ? loop_base_ms_ + static_cast<int64_t>(cap_.get(cv::CAP_PROP_POS_MSEC))
                   : std::chrono::duration_cast<std::chrono::milliseconds>(p.t_capture - t0_).count();
    emit(std::move(p));
    return true;
}

void VideoSource::interrupt()
{
    interrupted_ = true;
    if (pool_) pool_->shutdown();
}

void VideoSource::on_stop() { cap_.release(); }

void VideoSource::report(std::ostream& os) const
{
    const char* k = kind_ == Kind::Camera ? "camera" : kind_ == Kind::File ? "file" : "network";
    char line[400];
    std::snprintf(line, sizeof(line),
                  "[%s] %s %s (%s)  %dx%d -> %dx%d @ %.2f fps  read %llu, emitted %llu, dropped (pool empty) %llu, "
                  "resized %llu, decoder copies %llu, reconnects %llu, pacing restarts %llu\n",
                  name().c_str(), k, cfg_.uri.c_str(), backend_.c_str(), in_w_, in_h_, w_, h_, fps_,
                  static_cast<unsigned long long>(read_.load()), static_cast<unsigned long long>(seq_),
                  static_cast<unsigned long long>(dropped_.load()), static_cast<unsigned long long>(resized_.load()),
                  static_cast<unsigned long long>(decoder_copies_.load()),
                  static_cast<unsigned long long>(reconnects_.load()),
                  static_cast<unsigned long long>(pacer_ ? pacer_->rebases() : 0));
    os << line;
}

}  // namespace dxelements
