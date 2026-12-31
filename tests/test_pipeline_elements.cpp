// Host tests for the OpenCV elements (no NPU): VideoSource on a generated video file,
// PreprocessElement input negotiation + letterbox, RenderElement copy-on-write,
// DisplaySink (mode None) per-view counting, PostprocessElement plumbing.
#include "test_common.hpp"

#include "pipeline/elements/display.hpp"
#include "pipeline/elements/postprocess.hpp"
#include "pipeline/elements/preprocess.hpp"
#include "pipeline/elements/render.hpp"
#include "pipeline/elements/video_source.hpp"
#include "pipeline/models/yolov8_models.hpp"
#include "pipeline/pipeline.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dxpipe;
using namespace dxelements;
using namespace std::chrono;

namespace {

const char* kVideo = "test_pipeline_elements.avi";
const int kVideoFrames = 20, kVideoW = 320, kVideoH = 240;

bool write_test_video()
{
    cv::VideoWriter w(kVideo, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, cv::Size(kVideoW, kVideoH));
    if (!w.isOpened()) return false;
    for (int i = 0; i < kVideoFrames; ++i) {
        cv::Mat m(kVideoH, kVideoW, CV_8UC3, cv::Scalar(10 * i % 255, 100, 200));
        w.write(m);
    }
    return true;
}

/// Frames of w x h with a known pattern (BGR = 10, 20, 30).
class FrameSource : public SourceElement {
public:
    FrameSource(int w, int h, uint64_t count) : SourceElement("frames"), w_(w), h_(h), count_(count) {}
    std::vector<const uint8_t*> pixels;  // data pointer of every frame made

protected:
    bool produce() override
    {
        if (seq_ >= count_) return false;
        auto f = Frame::allocate(w_, h_, PixelFormat::BGR8);
        for (size_t i = 0; i < f->bytes(); i += 3) {
            f->data()[i] = 10;
            f->data()[i + 1] = 20;
            f->data()[i + 2] = 30;
        }
        pixels.push_back(f->data());
        Packet p;
        p.seq = seq_++;
        p.t_capture = Clock::now();
        p.set_frame(std::move(f));
        emit(std::move(p));
        return true;
    }

private:
    int w_, h_;
    uint64_t count_, seq_ = 0;
};

/// Stands in for an InferElement: asks for an input spec, checks the tensor it gets.
class FakeNet : public Element, public InputSpecProvider {
public:
    FakeNet(std::string name, InputSpec s) : Element(std::move(name)), spec_(std::move(s)) {}
    InputSpec input_spec() const override { return spec_; }
    std::atomic<int> got{0}, bad{0};
    std::mutex m;
    std::set<const uint8_t*> tensors;
    Letterbox lb;

protected:
    void process(Packet&& p) override
    {
        const Tensor* t = p.input(spec_);
        if (!t || t->bytes() != spec_.bytes()) {
            ++bad;
        } else {
            std::lock_guard<std::mutex> lk(m);
            tensors.insert(t->data());
            lb = t->lb;
            // letterboxed pattern: RGB inside, 114 padding at the top-left corner
            const uint8_t* px = t->data();
            const size_t centre = (static_cast<size_t>(spec_.height / 2) * spec_.width + spec_.width / 2) * 3;
            if (px[0] != 114 || px[centre] != 30 || px[centre + 1] != 20 || px[centre + 2] != 10) ++bad;
        }
        ++got;
        p.clear_inputs();
        emit(std::move(p));
    }

private:
    InputSpec spec_;
};

/// Sink that keeps every packet.
class Keep : public Element {
public:
    explicit Keep(std::string n = "keep") : Element(std::move(n)) {}
    std::mutex m;
    std::vector<Packet> packets;

protected:
    void process(Packet&& p) override
    {
        std::lock_guard<std::mutex> lk(m);
        packets.push_back(std::move(p));
    }
};

class BoxVisualizer : public dxmodels::IVisualizer {
public:
    void draw(cv::Mat& img, const Packet&, float sx, float sy) const override
    {
        cv::rectangle(img, cv::Rect(static_cast<int>(10 * sx), static_cast<int>(10 * sy), 20, 20), cv::Scalar(0, 255, 0), 2);
    }
};

struct Marker {
    int value;
};
class MarkerPost : public dxmodels::IPostprocessor {
public:
    void process(const dxmodels::InferOutput& out, Packet& p) const override
    {
        p.set_meta<Marker>(std::make_shared<const Marker>(Marker{out.lb.in_w}));
    }
};
/// Attaches an (empty) InferOutput, like InferElement does.
class FakeInfer : public Element {
public:
    FakeInfer() : Element("fake_infer") {}

protected:
    void process(Packet&& p) override
    {
        auto o = std::make_shared<dxmodels::InferOutput>();
        o->lb.in_w = 640;
        p.set_meta<dxmodels::InferOutput>(std::move(o));
        emit(std::move(p));
    }
};

/// Like Keep, but releases the frame (keeps only seq and size) so the pool recycles.
class Count : public Element {
public:
    Count() : Element("count") {}
    std::vector<uint64_t> seqs;
    int w = 0, h = 0, pooled = 0;

protected:
    void process(Packet&& p) override
    {
        seqs.push_back(p.seq);
        w = p.frame()->width();
        h = p.frame()->height();
        pooled += p.frame()->pooled() ? 1 : 0;
    }
};

void video_source_reads_all_frames_in_order()
{
    Pipeline p;
    VideoSource::Config c;
    c.uri = kVideo;
    c.pace_native = false;
    c.pool_frames = 3;  // smaller than the video: blocks are recycled
    auto& src = p.make<VideoSource>(c);
    auto& cnt = p.make<Count>();
    p.link(src, cnt);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(!p.failed());
    CHECK(cnt.seqs.size() == static_cast<size_t>(kVideoFrames));
    for (size_t i = 0; i < cnt.seqs.size(); ++i) CHECK(cnt.seqs[i] == i);
    CHECK(cnt.w == kVideoW && cnt.h == kVideoH);
    CHECK(cnt.pooled == kVideoFrames);
    CHECK(src.width() == kVideoW && src.height() == kVideoH);
    CHECK(!src.backend().empty());  // which OpenCV backend decoded the file
    std::printf("  file backend: %s\n", src.backend().c_str());
}

void video_source_max_frames()
{
    Pipeline p;
    VideoSource::Config c;
    c.uri = kVideo;
    c.pace_native = false;
    c.max_frames = 5;
    auto& src = p.make<VideoSource>(c);
    auto& cnt = p.make<Count>();
    p.link(src, cnt);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(cnt.seqs.size() == 5);
}

void video_source_missing_file_fails_start()
{
    Pipeline p;
    VideoSource::Config c;
    c.uri = "does_not_exist.mp4";
    auto& src = p.make<VideoSource>(c);
    auto& cnt = p.make<Count>();
    p.link(src, cnt);
    CHECK_THROWS(p.start(), std::runtime_error);
}

void video_source_classify()
{
    CHECK(VideoSource::classify("0") == VideoSource::Kind::Camera);
    CHECK(VideoSource::classify("12") == VideoSource::Kind::Camera);
    CHECK(VideoSource::classify("rtsp://host/stream") == VideoSource::Kind::Network);
    CHECK(VideoSource::classify("video.mp4") == VideoSource::Kind::File);
    CHECK(VideoSource::classify("0.mp4") == VideoSource::Kind::File);
}

void video_source_limits_frame_size()
{
    // fit the 320x240 test video into 160x160: 160x120, resized straight into the pool frames
    Pipeline p;
    VideoSource::Config c;
    c.uri = kVideo;
    c.pace_native = false;
    c.pool_frames = 3;
    c.max_width = 160;
    c.max_height = 160;
    auto& src = p.make<VideoSource>(c);
    auto& cnt = p.make<Count>();
    p.link(src, cnt);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(!p.failed());
    CHECK(cnt.seqs.size() == static_cast<size_t>(kVideoFrames));
    CHECK(cnt.w == 160 && cnt.h == 120);
    CHECK(cnt.pooled == kVideoFrames);
    CHECK(src.width() == 160 && src.height() == 120);
    CHECK(src.input_width() == kVideoW && src.input_height() == kVideoH);
}

void video_source_no_resize_when_smaller()
{
    Pipeline p;
    VideoSource::Config c;
    c.uri = kVideo;
    c.pace_native = false;
    c.max_width = 1280;
    c.max_height = 720;
    auto& src = p.make<VideoSource>(c);
    auto& cnt = p.make<Count>();
    p.link(src, cnt);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(cnt.w == kVideoW && cnt.h == kVideoH);
    CHECK(src.width() == kVideoW && src.height() == kVideoH);
}

void video_source_camera_api_names()
{
    using V = VideoSource;
#if defined(__linux__)
    CHECK((V::camera_apis("auto") == std::vector<int>{cv::CAP_V4L2, cv::CAP_ANY}));
#else
    CHECK((V::camera_apis("auto") == std::vector<int>{cv::CAP_ANY}));
#endif
    CHECK((V::camera_apis("any") == std::vector<int>{cv::CAP_ANY}));
    CHECK((V::camera_apis("v4l2") == std::vector<int>{cv::CAP_V4L2}));
    CHECK((V::camera_apis("gstreamer") == std::vector<int>{cv::CAP_GSTREAMER}));
    CHECK((V::camera_apis("msmf") == std::vector<int>{cv::CAP_MSMF}));
    CHECK((V::camera_apis("dshow") == std::vector<int>{cv::CAP_DSHOW}));
    CHECK_THROWS(V::camera_apis("V4L"), std::invalid_argument);
    VideoSource::Config c;
    c.uri = "0";
    c.camera_api = "nope";
    CHECK_THROWS(VideoSource{c}, std::invalid_argument);  // rejected when built, not at start
}

void video_source_missing_camera_fails_start()
{
    Pipeline p;
    VideoSource::Config c;
    c.uri = "97";  // no such camera
    c.camera_api = "v4l2";
    auto& src = p.make<VideoSource>(c);
    auto& cnt = p.make<Count>();
    p.link(src, cnt);
    CHECK_THROWS(p.start(), std::runtime_error);
    CHECK(src.backend().empty());
}

void preprocess_negotiates_one_tensor_per_spec()
{
    const InputSpec s640{640, 640, 3, "UINT8"}, s320{320, 320, 3, "UINT8"};
    Pipeline p;
    auto& src = p.make<FrameSource>(1280, 720, 10);
    PreprocessElement::Config pc;
    pc.pool_tensors = 4;
    auto& pre = p.make<PreprocessElement>(pc, std::make_shared<dxmodels::LetterboxPreprocessor>());
    auto& a = p.make<FakeNet>("a", s640);
    auto& b = p.make<FakeNet>("b", s640);
    auto& c = p.make<FakeNet>("c", s320);
    auto& keep = p.make<Count>();
    p.link(src, pre);
    p.link(pre, a);
    p.link(pre, b);
    p.link(pre, c);
    p.link(a, keep);
    p.link(b, keep);
    p.link(c, keep);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(!p.failed());
    CHECK(pre.specs().size() == 2);  // 640 shared by a and b, 320 for c
    CHECK(a.got == 10 && b.got == 10 && c.got == 10);
    CHECK(a.bad == 0 && b.bad == 0 && c.bad == 0);
    // a and b saw the very same tensor blocks (shared, not one letterbox each)
    CHECK(a.tensors == b.tensors);
    CHECK(a.tensors.size() <= 4);  // pool of 4 blocks recycled
    CHECK(a.lb.new_w == 640 && a.lb.new_h == 360 && a.lb.pad_y == 140);
    CHECK(c.lb.new_w == 320 && c.lb.new_h == 180);
    CHECK(keep.seqs.size() == 30);
}

void preprocess_without_network_fails_start()
{
    Pipeline p;
    auto& src = p.make<FrameSource>(64, 64, 1);
    auto& pre = p.make<PreprocessElement>(PreprocessElement::Config(), std::make_shared<dxmodels::LetterboxPreprocessor>());
    auto& cnt = p.make<Count>();
    p.link(src, pre);
    p.link(pre, cnt);
    CHECK_THROWS(p.start(), std::runtime_error);
}

void render_draws_in_place_when_sole_holder()
{
    Pipeline p;
    auto& src = p.make<FrameSource>(320, 240, 8);
    RenderElement::Config rc;
    rc.name = "r";
    auto& r = p.make<RenderElement>(rc, std::make_shared<BoxVisualizer>());
    auto& keep = p.make<Keep>();
    p.link(src, r);
    p.link(r, keep);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(keep.packets.size() == 8);
    for (size_t i = 0; i < keep.packets.size(); ++i) {
        const Packet& q = keep.packets[i];
        CHECK(q.frame()->data() == src.pixels[i]);  // same pixels: no copy
        const View* v = q.meta<View>();
        CHECK(v && v->name == "r");
        CHECK(q.frame()->data()[0] != 10);  // HUD drawn on the original
    }
}

void render_copies_when_shared_and_leaves_original_intact()
{
    Pipeline p;
    auto& src = p.make<FrameSource>(320, 240, 6);
    RenderElement::Config r1c, r2c;
    r1c.name = "r1";
    r2c.name = "r2";
    auto& r1 = p.make<RenderElement>(r1c, std::make_shared<BoxVisualizer>());
    auto& r2 = p.make<RenderElement>(r2c, std::make_shared<BoxVisualizer>());
    auto& orig = p.make<Keep>("orig");  // a third branch keeps the untouched original
    auto& keep = p.make<Keep>();
    p.link(src, r1);
    p.link(src, r2);
    p.link(src, orig);
    p.link(r1, keep);
    p.link(r2, keep);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(keep.packets.size() == 12);
    CHECK(orig.packets.size() == 6);
    for (const Packet& q : orig.packets) {
        const uint8_t* d = q.frame()->data();
        bool intact = true;
        for (size_t i = 0; i < q.frame()->bytes(); i += 3) intact = intact && d[i] == 10 && d[i + 1] == 20 && d[i + 2] == 30;
        CHECK(intact);
    }
    std::set<const uint8_t*> originals(src.pixels.begin(), src.pixels.end());
    for (const Packet& q : keep.packets) CHECK(originals.count(q.frame()->data()) == 0);
}

void render_downscales_to_view_size()
{
    Pipeline p;
    auto& src = p.make<FrameSource>(1920, 1080, 3);
    RenderElement::Config rc;
    rc.name = "r";
    rc.max_w = 960;
    rc.max_h = 540;
    auto& r = p.make<RenderElement>(rc, std::make_shared<BoxVisualizer>());
    auto& keep = p.make<Keep>();
    p.link(src, r);
    p.link(r, keep);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(keep.packets.size() == 3);
    for (const Packet& q : keep.packets) CHECK(q.frame()->width() == 960 && q.frame()->height() == 540);
}

void post_then_display_counts_views()
{
    Pipeline p;
    auto& src = p.make<FrameSource>(160, 120, 7);
    auto& inf = p.make<FakeInfer>();
    auto& post = p.make<PostprocessElement>("post", std::make_shared<MarkerPost>(), 2);
    RenderElement::Config ra, rb;
    ra.name = "va";
    rb.name = "vb";
    auto& r1 = p.make<RenderElement>(ra, std::make_shared<BoxVisualizer>());
    auto& r2 = p.make<RenderElement>(rb, std::make_shared<BoxVisualizer>());
    DisplaySink::Config dc;
    dc.mode = DisplaySink::Mode::None;
    auto& disp = p.make<DisplaySink>(dc);
    auto& keep = p.make<Keep>();
    p.link(src, inf);
    p.link(inf, post);
    p.link(post, r1);
    p.link(post, r2);
    p.link(post, keep);
    p.link(r1, disp);
    p.link(r2, disp);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(!p.failed());
    const auto vs = disp.view_stats();
    CHECK(vs.size() == 2);
    CHECK(vs.count("va") && vs.at("va").frames == 7);
    CHECK(vs.count("vb") && vs.at("vb").frames == 7);
    CHECK(keep.packets.size() == 7);
    for (size_t i = 0; i < keep.packets.size(); ++i) {
        CHECK(keep.packets[i].seq == i);  // 2 post workers, still in order
        CHECK(keep.packets[i].meta<dxmodels::InferOutput>() == nullptr);  // output block released
        const Marker* m = keep.packets[i].meta<Marker>();
        CHECK(m && m->value == 640);
    }
}

void post_without_infer_output_fails()
{
    Pipeline p;
    auto& src = p.make<FrameSource>(16, 16, 1);
    auto& post = p.make<PostprocessElement>("post", std::make_shared<MarkerPost>(), 1);
    auto& cnt = p.make<Count>();
    p.link(src, post);
    p.link(post, cnt);
    p.start();
    CHECK(p.wait_for(seconds(20)));
    p.stop();
    CHECK(p.failed());
    CHECK(p.error().find("post") != std::string::npos);
}

void event_loop_pacer_one_run_per_round()
{
    using std::chrono::milliseconds;
    const auto t0 = Clock::now();
    EventLoopPacer p(milliseconds(16));
    p.ran(t0);
    // three windows: the loop runs once all three have a new image, not after each one
    CHECK(!p.shown("det", 3, t0 + milliseconds(1)));
    CHECK(!p.shown("pose", 3, t0 + milliseconds(2)));
    CHECK(!p.shown("det", 3, t0 + milliseconds(3)));  // det again: still waiting for seg
    CHECK(p.shown("seg", 3, t0 + milliseconds(4)));
    p.ran(t0 + milliseconds(20));  // the run took 16 ms (waited for the screen refresh)
    CHECK(!p.shown("det", 3, t0 + milliseconds(21)));
    // a slow branch never freezes the others: one refresh after the END of the last run, it runs anyway
    CHECK(!p.shown("pose", 3, t0 + milliseconds(35)));
    CHECK(p.shown("pose", 3, t0 + milliseconds(36)));
    p.ran(t0 + milliseconds(40));
    CHECK(p.runs() == 3);  // the initial ran(t0) + two rounds
}

void event_loop_pacer_single_window_and_new_windows()
{
    using std::chrono::milliseconds;
    const auto t0 = Clock::now();
    EventLoopPacer one(milliseconds(16));
    one.ran(t0);
    CHECK(one.shown("only", 1, t0 + milliseconds(1)));  // one window: every image
    one.ran(t0 + milliseconds(2));
    CHECK(one.shown("only", 1, t0 + milliseconds(3)));

    EventLoopPacer p(milliseconds(16));
    p.ran(t0);
    CHECK(!p.shown("a", 2, t0 + milliseconds(1)));
    CHECK(!p.shown("a", 3, t0 + milliseconds(2)));  // a third window appeared: needs b and c now
    CHECK(!p.shown("b", 3, t0 + milliseconds(3)));
    CHECK(p.shown("c", 3, t0 + milliseconds(4)));
}

}  // namespace

int main()
{
    const bool have_video = write_test_video();
    if (have_video) {
        RUN(video_source_reads_all_frames_in_order);
        RUN(video_source_max_frames);
        RUN(video_source_limits_frame_size);
        RUN(video_source_no_resize_when_smaller);
    } else {
        std::printf("[SKIP] video tests: OpenCV cannot write MJPG/AVI here\n");
    }
    RUN(video_source_missing_file_fails_start);
    RUN(video_source_classify);
    RUN(event_loop_pacer_one_run_per_round);
    RUN(event_loop_pacer_single_window_and_new_windows);
    RUN(video_source_camera_api_names);
    RUN(video_source_missing_camera_fails_start);
    RUN(preprocess_negotiates_one_tensor_per_spec);
    RUN(preprocess_without_network_fails_start);
    RUN(render_draws_in_place_when_sole_holder);
    RUN(render_copies_when_shared_and_leaves_original_intact);
    RUN(render_downscales_to_view_size);
    RUN(post_then_display_counts_views);
    RUN(post_without_infer_output_fails);
    if (have_video) std::remove(kVideo);
    return report("test_pipeline_elements");
}
