// VideoSource: camera index, video file or network stream (rtsp://, http://, ...) via cv::VideoCapture.
//
// Frames are decoded straight into blocks of a fixed frame pool (bounded memory).
//  - file: paced at its own fps (or as fast as possible), blocks when the pool is empty
//    (back-pressure), EOS at the end of the file. After a stall the pacing restarts instead of
//    catching up, so a file never plays faster than its fps (dxpipe::Pacer).
//  - live (camera / network): never waits for the pipeline. When no pool block is free the
//    frame is still read (so the device buffer never fills) and dropped, and counted.
//    Network streams are reopened up to `reconnect` times when a read fails.
//
// Size limit (Config::max_width x max_height, default 1280x720): larger frames are scaled down,
// aspect kept, straight into the pool frame (INTER_AREA). That frame is the pipeline's original:
// preprocessing and rendering work on it, so one resize here replaces one per later stage.
// 0 x 0 keeps the native size.
//
// Camera backend (Config::camera_api): "auto" tries the platform's native backend first and
// falls back to OpenCV's own choice (CAP_ANY):
//    Linux: V4L2, then CAP_ANY        Windows / other: CAP_ANY (Media Foundation on Windows)
// "v4l2", "gstreamer", "msmf", "dshow" or "any" force one backend (no fallback), e.g. to compare
// them. backend() names the one that opened.
#pragma once

#include "pipeline/element.hpp"
#include "pipeline/pacer.hpp"

#include <dxinfer/buffer_pool.hpp>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dxelements {

class VideoSource : public dxpipe::SourceElement {
public:
    enum class Kind { Camera, File, Network };

    struct Config {
        std::string name = "source";
        std::string uri;            ///< "0" (camera index), a file path, or rtsp://...
        bool pace_native = true;    ///< files: play at the file's fps; false = as fast as possible
        bool loop = false;          ///< files: start again at the end, without EOS; pts keeps rising
        uint64_t max_frames = 0;    ///< stop after this many frames (0 = until the end)
        int reconnect = 3;          ///< network streams: reopen attempts after a read failure
        size_t pool_frames = 24;    ///< frames in the pool (decoded frames alive at once)
        std::string camera_api = "auto";  ///< auto | v4l2 | gstreamer | msmf | dshow | any
        int camera_width = 0;       ///< size to ask a camera for (it may choose another one); 0 = its default
        int camera_height = 0;
        int max_width = 1280;       ///< frames larger than max_width x max_height are scaled down
        int max_height = 720;       ///< (aspect kept); 0 = no limit on that side
    };

    explicit VideoSource(Config c);

    Kind kind() const noexcept { return kind_; }
    bool is_live() const noexcept { return kind_ != Kind::File; }
    static Kind classify(const std::string& uri);
    /// OpenCV backend ids tried, in order, for a camera_api value; throws std::invalid_argument.
    static std::vector<int> camera_apis(const std::string& camera_api);
    // valid after start
    double fps() const noexcept { return fps_; }
    int width() const noexcept { return w_; }    ///< frames emitted (after the size limit)
    int height() const noexcept { return h_; }
    int input_width() const noexcept { return in_w_; }   ///< frames decoded
    int input_height() const noexcept { return in_h_; }
    const std::string& backend() const noexcept { return backend_; }  ///< e.g. "V4L2", "FFMPEG"

    void report(std::ostream& os) const override;

protected:
    void on_start() override;
    bool produce() override;
    void interrupt() override;
    void on_stop() override;

private:
    bool open();
    bool read_into_pool(dxpipe::Packet& p);
    bool rewind();
    void ensure_pool();  // sizes the pool from in_w_ x in_h_ and the size limit

    Config cfg_;
    Kind kind_;
    cv::VideoCapture cap_;
    std::shared_ptr<dxinfer::BufferPool> pool_;
    cv::Mat scratch_;
    double fps_ = 0;
    int w_ = 0, h_ = 0;        // emitted frame size
    int in_w_ = 0, in_h_ = 0;  // decoded frame size
    std::string backend_;
    uint64_t seq_ = 0;
    int64_t loop_base_ms_ = 0;    // pts of the current round's first frame
    uint64_t round_start_ = 0;    // seq_ at the last rewind
    dxpipe::Clock::time_point t0_;
    std::unique_ptr<dxpipe::Pacer> pacer_;
    std::atomic<bool> interrupted_{false};
    std::atomic<uint64_t> read_{0}, dropped_{0}, decoder_copies_{0}, reconnects_{0}, resized_{0};
};

}  // namespace dxelements
