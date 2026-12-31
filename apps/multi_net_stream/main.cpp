// multi_net_stream: one video source (camera / file / RTSP), three networks per frame
// (yolov8n PPU detection, yolov8s pose, yolov8n instance segmentation), one window per network.
//
//   VideoSource -> Preprocess -+-> Infer[det]  -> Post[det]  -> Render[det]  -+
//   (capture)      (letterbox, +-> Infer[pose] -> Post[pose] -> Render[pose] -+-> Display
//                   once)      +-> Infer[seg]  -> Post[seg]  -> Render[seg]  -+   (1 GUI thread)
//
// Built on the dxpipe framework (pipeline/): every box is an element with its own
// thread(s), connected by bounded queues; frames and tensors are shared, never copied.
// See README.md.
#include "pipeline/elements/display.hpp"
#include "pipeline/elements/infer.hpp"
#include "pipeline/elements/postprocess.hpp"
#include "pipeline/elements/preprocess.hpp"
#include "pipeline/elements/render.hpp"
#include "pipeline/elements/video_source.hpp"
#include "pipeline/models/yolov8_models.hpp"
#include "pipeline/pipeline.hpp"
#include "link_plan.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::atomic<int> g_signals{0};
extern "C" void on_signal(int) { g_signals.fetch_add(1); }

struct NetDef {
    std::string key;    ///< det / pose / seg (element names, window prefix)
    std::string model;  ///< .dxnn path
    std::unique_ptr<dxmodels::IFactory> factory;
    int bound = -1;     ///< -1 = mode default
    int post_workers = 1;
};

struct Options {
    std::string source;
    std::map<std::string, std::string> models{{"det", "models/yolov8-n_640x640_ppu.dxnn"},
                                              {"pose", "models/yolov8-s-pose_640x640.dxnn"},
                                              {"seg", "models/yolov8-n-seg_640x640.dxnn"}};
    std::vector<std::string> nets{"det", "pose", "seg"};
    dxinfer::ExecMode exec = dxinfer::ExecMode::Async;
    std::map<std::string, int> bound;
    std::map<std::string, int> post_workers{{"det", 1}, {"pose", 1}, {"seg", 2}};
    int infer_threads = 0;  // 0 = auto: sync 2, async 1
    std::string drop = "auto";
    bool pace_native = true;
    bool display = true;   // windows (gl or plain) vs none
    bool opengl = false;   // --display gl
    int in_flight = -1;    // --in-flight; -1 = by source (live 3, file dx-runtime default)
    int view_w = 0, view_h = 0;          // 0 = native (the source frame size)
    int source_w = 1280, source_h = 720;  // source size limit; 0 = native
    int queue = 4;
    int frame_pool = 32;
    uint64_t frames = 0;
    dxinfer::OrtMode ort = dxinfer::OrtMode::Off;  // pose / seg heads are decoded in C++ (models/yolov8_decode)
    bool stats = false;
    float det_score = 0.4f, det_nms = 0.5f, pose_score = 0.3f, pose_nms = 0.45f, seg_score = 0.3f, seg_nms = 0.45f;
    int reconnect = 3;
    std::string camera_api = "auto";
};

void usage(const char* argv0)
{
    std::printf(
        "Usage: %s --source <camera index | video file | rtsp://...> [options]\n"
        "\n"
        "One video source, three networks per frame, one window per network.\n"
        "\n"
        "Source\n"
        "  --source URI           camera index (0), video file, or network stream (rtsp://, http://)\n"
        "  --pace native|max      files: play at the file's fps (default) or as fast as possible\n"
        "  --frames N             stop after N frames (0 = whole stream, default)\n"
        "  --reconnect N          network streams: reopen attempts after a read failure (default 3)\n"
        "  --source-max WxH|native  scale larger frames down to fit, aspect kept (default 1280x720):\n"
        "                         one resize in the source instead of one per later stage\n"
        "  --camera-api API       camera backend: auto (default: Linux V4L2, then OpenCV's choice;\n"
        "                         Windows OpenCV's choice = Media Foundation), v4l2, gstreamer,\n"
        "                         msmf, dshow, any\n"
        "\n"
        "Networks\n"
        "  --det PATH             yolov8n PPU detection  (default models/yolov8-n_640x640_ppu.dxnn)\n"
        "  --pose PATH            yolov8s pose           (default models/yolov8-s-pose_640x640.dxnn)\n"
        "  --seg PATH             yolov8n segmentation   (default models/yolov8-n-seg_640x640.dxnn)\n"
        "  --nets LIST            networks to run, e.g. det,seg (default det,pose,seg)\n"
        "  --exec async|sync      async (default): RunAsync, all NPU cores, dx-runtime schedules\n"
        "                         sync: Run on the feeder thread, one NPU core per network\n"
        "  --bound det=1,pose=2,seg=3\n"
        "                         NPU binding per network: 0 NPU_ALL, 1 NPU_0, 2 NPU_1, 3 NPU_2,\n"
        "                         4 NPU_01, 5 NPU_12, 6 NPU_02 (default: sync det=1,pose=2,seg=3; async 0)\n"
        "  --infer-threads N      inference (feeder) threads per network = jobs in flight in sync mode\n"
        "                         (default: sync 2, so one frame's CPU (ONNX) step overlaps the next\n"
        "                         frame's NPU work; async 1, dx-runtime keeps the NPU busy itself)\n"
        "  --ort off|on|auto      the models' CPU (ONNX Runtime) step. off (default): the raw NPU heads\n"
        "                         of pose / seg are decoded in C++ (same results, far less CPU);\n"
        "                         on / auto: ONNX Runtime runs it (e.g. to compare, or for other models)\n"
        "  --det-score F --det-nms F --pose-score F --pose-nms F --seg-score F --seg-nms F\n"
        "                         thresholds (defaults from dx_app: 0.4/0.5, 0.3/0.45, 0.3/0.45)\n"
        "\n"
        "Pipeline\n"
        "  --post-workers det=1,pose=1,seg=2   post-processing threads per network\n"
        "  --drop auto|never|latest   auto (default): live sources keep the newest frame (drop),\n"
        "                         files block (every frame processed)\n"
        "  --queue N              queue capacity between elements for files (default 4); live sources\n"
        "                         use 1 after the NPU, so what is shown is never more than a few frames old\n"
        "  --in-flight N          jobs per network on the NPU at once, async (default: live 3, files\n"
        "                         dx-runtime's default 6)\n"
        "  --frame-pool N         decoded frames alive at once (default 32)\n"
        "\n"
        "Output\n"
        "  --display windows|gl|none  windows (default): 3 windows; gl: OpenGL windows (the GPU draws the\n"
        "                         images; falls back to normal windows when OpenGL is not available);\n"
        "                         none: no windows (benchmark / headless)\n"
        "  --view-size WxH|native     window size (default native = the source frame size, no resize)\n"
        "  --stats                    per-second fps line, dxinfer device statistics, model info\n"
        "  -h, --help\n"
        "\n"
        "Keys: q / ESC (or closing a window) stops.\n",
        argv0);
}

std::vector<std::string> split(const std::string& s, char sep)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
        if (!item.empty()) out.push_back(item);
    return out;
}

int to_int(const std::string& opt, const std::string& v)
{
    size_t pos = 0;
    int n = 0;
    try {
        n = std::stoi(v, &pos);
    } catch (const std::exception&) {
        pos = 0;
    }
    if (pos != v.size() || v.empty()) throw std::invalid_argument(opt + ": not an integer: '" + v + "'");
    return n;
}

float to_float(const std::string& opt, const std::string& v)
{
    size_t pos = 0;
    float f = 0;
    try {
        f = std::stof(v, &pos);
    } catch (const std::exception&) {
        pos = 0;
    }
    if (pos != v.size() || v.empty()) throw std::invalid_argument(opt + ": not a number: '" + v + "'");
    return f;
}

/// "WxH" (each >= min) or "native" (0 x 0).
void parse_size(const std::string& opt, const std::string& v, int min, int* w, int* h)
{
    if (v == "native") {
        *w = *h = 0;
        return;
    }
    const size_t x = v.find('x');
    if (x == std::string::npos) throw std::invalid_argument(opt + ": WxH or native");
    *w = to_int(opt, v.substr(0, x));
    *h = to_int(opt, v.substr(x + 1));
    if (*w < min || *h < min) throw std::invalid_argument(opt + ": at least " + std::to_string(min) + "x" + std::to_string(min));
}

bool is_net(const std::string& k) { return k == "det" || k == "pose" || k == "seg"; }

std::map<std::string, int> parse_net_map(const std::string& opt, const std::string& v)
{
    std::map<std::string, int> m;
    for (const auto& kv : split(v, ',')) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) throw std::invalid_argument(opt + ": expected name=value, got '" + kv + "'");
        const std::string k = kv.substr(0, eq);
        if (!is_net(k)) throw std::invalid_argument(opt + ": unknown network '" + k + "' (det, pose, seg)");
        m[k] = to_int(opt, kv.substr(eq + 1));
    }
    return m;
}

Options parse(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            usage(argv[0]);
            std::exit(0);
        }
        if (a == "--stats") {
            o.stats = true;
            continue;
        }
        if (a.compare(0, 2, "--") != 0) throw std::invalid_argument("unexpected argument '" + a + "'");
        if (i + 1 >= argc) throw std::invalid_argument(a + ": missing value");
        const std::string v = argv[++i];
        if (a == "--source") o.source = v;
        else if (a == "--det" || a == "--pose" || a == "--seg") o.models[a.substr(2)] = v;
        else if (a == "--nets") {
            o.nets = split(v, ',');
            if (o.nets.empty()) throw std::invalid_argument("--nets: empty");
            for (const auto& n : o.nets)
                if (!is_net(n)) throw std::invalid_argument("--nets: unknown network '" + n + "' (det, pose, seg)");
        } else if (a == "--exec") {
            if (v == "async") o.exec = dxinfer::ExecMode::Async;
            else if (v == "sync") o.exec = dxinfer::ExecMode::Sync;
            else throw std::invalid_argument("--exec: async or sync");
        } else if (a == "--bound") {
            o.bound = parse_net_map(a, v);
            for (const auto& kv : o.bound)
                if (kv.second < 0 || kv.second > 6) throw std::invalid_argument("--bound: values 0..6");
        } else if (a == "--post-workers") {
            for (const auto& kv : parse_net_map(a, v)) {
                if (kv.second < 1) throw std::invalid_argument("--post-workers: values >= 1");
                o.post_workers[kv.first] = kv.second;
            }
        } else if (a == "--infer-threads") {
            o.infer_threads = to_int(a, v);
            if (o.infer_threads < 1) throw std::invalid_argument("--infer-threads: >= 1");
        } else if (a == "--drop") {
            if (v != "auto" && v != "never" && v != "latest") throw std::invalid_argument("--drop: auto, never or latest");
            o.drop = v;
        } else if (a == "--pace") {
            if (v != "native" && v != "max") throw std::invalid_argument("--pace: native or max");
            o.pace_native = v == "native";
        } else if (a == "--display") {
            if (v != "gl" && v != "windows" && v != "none") throw std::invalid_argument("--display: gl, windows or none");
            o.display = v != "none";
            o.opengl = v == "gl";
        } else if (a == "--view-size") {
            parse_size(a, v, 16, &o.view_w, &o.view_h);
        } else if (a == "--source-max") {
            parse_size(a, v, 64, &o.source_w, &o.source_h);
        } else if (a == "--in-flight") {
            o.in_flight = to_int(a, v);
            if (o.in_flight < 1 || o.in_flight > 100) throw std::invalid_argument("--in-flight: 1..100");
        } else if (a == "--queue") {
            o.queue = to_int(a, v);
            if (o.queue < 1) throw std::invalid_argument("--queue: >= 1");
        } else if (a == "--frame-pool") {
            o.frame_pool = to_int(a, v);
            if (o.frame_pool < 4) throw std::invalid_argument("--frame-pool: >= 4");
        } else if (a == "--frames") {
            const int n = to_int(a, v);
            if (n < 0) throw std::invalid_argument("--frames: >= 0");
            o.frames = static_cast<uint64_t>(n);
        } else if (a == "--ort") {
            if (v == "auto") o.ort = dxinfer::OrtMode::Auto;
            else if (v == "on") o.ort = dxinfer::OrtMode::On;
            else if (v == "off") o.ort = dxinfer::OrtMode::Off;
            else throw std::invalid_argument("--ort: auto, on or off");
        } else if (a == "--reconnect") {
            o.reconnect = to_int(a, v);
            if (o.reconnect < 0) throw std::invalid_argument("--reconnect: >= 0");
        } else if (a == "--camera-api") {
            dxelements::VideoSource::camera_apis(v);  // throws on an unknown name
            o.camera_api = v;
        } else if (a == "--det-score") o.det_score = to_float(a, v);
        else if (a == "--det-nms") o.det_nms = to_float(a, v);
        else if (a == "--pose-score") o.pose_score = to_float(a, v);
        else if (a == "--pose-nms") o.pose_nms = to_float(a, v);
        else if (a == "--seg-score") o.seg_score = to_float(a, v);
        else if (a == "--seg-nms") o.seg_nms = to_float(a, v);
        else throw std::invalid_argument("unknown option '" + a + "' (see --help)");
    }
    if (o.source.empty()) throw std::invalid_argument("--source is required (see --help)");
    return o;
}

std::unique_ptr<dxmodels::IFactory> make_factory(const std::string& key, const Options& o)
{
    if (key == "det") return std::unique_ptr<dxmodels::IFactory>(new dxmodels::Yolov8PpuFactory(o.det_score, o.det_nms));
    if (key == "pose") return std::unique_ptr<dxmodels::IFactory>(new dxmodels::Yolov8PoseFactory(o.pose_score, o.pose_nms));
    return std::unique_ptr<dxmodels::IFactory>(new dxmodels::Yolov8SegFactory(o.seg_score, o.seg_nms));
}

int default_bound(const std::string& key, dxinfer::ExecMode m)
{
    if (m == dxinfer::ExecMode::Async) return 0;  // NPU_ALL: dx-runtime balances the cores
    return key == "det" ? 1 : key == "pose" ? 2 : 3;  // one core per network
}

const char* bound_name(int b)
{
    static const char* const k[] = {"NPU_ALL", "NPU_0", "NPU_1", "NPU_2", "NPU_01", "NPU_12", "NPU_02"};
    return (b >= 0 && b <= 6) ? k[b] : "?";
}

}  // namespace

int main(int argc, char** argv)
{
    Options opt;
    try {
        opt = parse(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }

    // ---- checks that need no device -------------------------------------------------
    std::vector<NetDef> nets;
    for (const auto& key : opt.nets) {
        bool dup = false;
        for (const auto& n : nets) dup = dup || n.key == key;
        if (dup) continue;
        NetDef n;
        n.key = key;
        n.model = opt.models[key];
        n.factory = make_factory(key, opt);
        n.bound = opt.bound.count(key) ? opt.bound[key] : default_bound(key, opt.exec);
        n.post_workers = opt.post_workers[key];
        if (!std::ifstream(n.model).good()) {
            std::fprintf(stderr, "error: %s model not found: %s (run ./setup.sh, or pass --%s PATH)\n", key.c_str(),
                         n.model.c_str(), key.c_str());
            return 2;
        }
        nets.push_back(std::move(n));
    }
    // one shared preprocessing step: every network must want the same transform
    const std::shared_ptr<const dxmodels::IPreprocessor> pre = nets.front().factory->createPreprocessor();
    for (const auto& n : nets) {
        if (n.factory->createPreprocessor()->kind() != pre->kind()) {
            std::fprintf(stderr, "error: %s needs preprocessing '%s', but the shared step is '%s'\n", n.key.c_str(),
                         n.factory->createPreprocessor()->kind().c_str(), pre->kind().c_str());
            return 2;
        }
    }
#ifndef _WIN32
    if (opt.display && !std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY")) {
        std::fprintf(stderr, "error: no display (DISPLAY / WAYLAND_DISPLAY unset); use --display none\n");
        return 2;
    }
#endif
    if (opt.infer_threads == 0) opt.infer_threads = opt.exec == dxinfer::ExecMode::Sync ? 2 : 1;
    else if (opt.infer_threads > 1 && opt.exec == dxinfer::ExecMode::Async)
        std::fprintf(stderr, "note: --infer-threads > 1 has little effect in async mode (feed() does not wait for the NPU)\n");

    const dxelements::VideoSource::Kind kind = dxelements::VideoSource::classify(opt.source);
    const bool live = kind != dxelements::VideoSource::Kind::File;
    if (!live && !std::ifstream(opt.source).good()) {  // before loading models (which takes seconds)
        std::fprintf(stderr, "error: video file not found: %s\n", opt.source.c_str());
        return 2;
    }
    const bool drop = opt.drop == "latest" || (opt.drop == "auto" && live);

    // ---- graph ------------------------------------------------------------------------
    dxpipe::Pipeline p;
    dxelements::VideoSource::Config sc;
    sc.uri = opt.source;
    sc.pace_native = opt.pace_native;
    sc.max_frames = opt.frames;
    sc.reconnect = opt.reconnect;
    sc.camera_api = opt.camera_api;
    sc.max_width = opt.source_w;
    sc.max_height = opt.source_h;
    sc.pool_frames = static_cast<size_t>(opt.frame_pool);
    auto& src = p.make<dxelements::VideoSource>(sc);

    // queue sizes and jobs in flight: deep for files (throughput), shallow for live sources (latency)
    const dxpipe::LinkPlan plan = dxpipe::plan_links(drop, opt.queue, nets.size(), opt.in_flight);

    dxelements::PreprocessElement::Config pc;
    pc.pool_tensors = plan.front.capacity * nets.size() + 4;
    auto& prep = p.make<dxelements::PreprocessElement>(pc, pre);

    dxelements::DisplaySink::Config dc;
    dc.mode = opt.display ? dxelements::DisplaySink::Mode::Windows : dxelements::DisplaySink::Mode::None;
    dc.opengl = opt.opengl;
    auto& disp = p.make<dxelements::DisplaySink>(dc);

    // drop before the NPU (live: newest frame wins), never after it
    p.link(src, prep, plan.front);

    std::vector<dxelements::InferElement*> infers;
    for (const auto& n : nets) {
        dxelements::InferElement::Config ic;
        ic.name = n.key;
        ic.model = n.model;
        ic.exec = opt.exec;
        ic.bound = n.bound;
        ic.ort = opt.ort;
        ic.infer_threads = opt.infer_threads;
        ic.dxinfer_stats = opt.stats;
        ic.buffer_count = plan.in_flight;  // 0 = dx-runtime default
        ic.extra_result_buffers = static_cast<int>(plan.after.capacity) + n.post_workers * 6;  // results at post-processing
        auto& inf = p.make<dxelements::InferElement>(ic);
        auto& post = p.make<dxelements::PostprocessElement>(n.key + "_post", n.factory->createPostprocessor(), n.post_workers);
        dxelements::RenderElement::Config rc;
        rc.name = n.key + "_render";
        rc.view = n.key + ": " + n.factory->getModelName();
        rc.max_w = opt.view_w;
        rc.max_h = opt.view_h;
        rc.pool = plan.after.capacity * 2 + plan.display.capacity + 4;
        auto& rend = p.make<dxelements::RenderElement>(rc, n.factory->createVisualizer());
        p.link(prep, inf, plan.front);
        p.link(inf, post, plan.after);
        p.link(post, rend, plan.after);
        p.link(rend, disp, plan.display);
        infers.push_back(&inf);
    }

    std::printf("multi_net_stream: source %s (%s, %s), exec %s, display %s\n", opt.source.c_str(),
                kind == dxelements::VideoSource::Kind::Camera ? "camera" : live ? "network" : "file",
                drop ? "drop to newest frame" : "every frame", opt.exec == dxinfer::ExecMode::Sync ? "sync" : "async",
                !opt.display ? "none" : opt.opengl ? "gl" : "windows");
    for (const auto& n : nets)
        std::printf("  %-4s %-28s %-22s %s, infer threads %d, post workers %d\n", n.key.c_str(),
                    n.factory->getModelName().c_str(), n.factory->getTaskType().c_str(), bound_name(n.bound),
                    opt.infer_threads, n.post_workers);
    std::printf("  queues: before the NPU %zu (%s), after %zu, display %zu; jobs in flight per network: %s\n",
                plan.front.capacity, dxpipe::to_string(plan.front.policy), plan.after.capacity, plan.display.capacity,
                plan.in_flight > 0 ? std::to_string(plan.in_flight).c_str() : "dx-runtime default");
    std::fflush(stdout);

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    try {
        p.start();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: pipeline start failed: %s\n", e.what());
        return 1;
    }
    if (src.width() == src.input_width() && src.height() == src.input_height())
        std::printf("source: %dx%d @ %.2f fps (%s)\n", src.width(), src.height(), src.fps(), src.backend().c_str());
    else
        std::printf("source: %dx%d -> %dx%d @ %.2f fps (%s)\n", src.input_width(), src.input_height(), src.width(),
                    src.height(), src.fps(), src.backend().c_str());
    if (opt.stats)
        for (const auto* inf : infers) inf->print_info(std::cout);
    std::fflush(stdout);

    // ---- run --------------------------------------------------------------------------
    using namespace std::chrono;
    auto next_line = steady_clock::now() + seconds(2);
    std::map<std::string, uint64_t> last_frames;
    auto last_t = steady_clock::now();
    bool stopping = false;
    while (!p.wait_for(milliseconds(200))) {
        const int sig = g_signals.load();
        if (sig >= 2) break;  // second Ctrl+C: stop now
        if (sig == 1 && !stopping) {
            std::printf("\nstopping (Ctrl+C again to force)...\n");
            p.request_stop();
            stopping = true;
        }
        if (opt.stats && steady_clock::now() >= next_line) {
            const auto now = steady_clock::now();
            const double dt = duration<double>(now - last_t).count();
            std::ostringstream line;
            line << "[stats]";
            for (const auto& kv : disp.view_stats()) {
                const uint64_t d = kv.second.frames - last_frames[kv.first];
                last_frames[kv.first] = kv.second.frames;
                char b[160];
                std::snprintf(b, sizeof(b), "  %s %.1f fps (latency p50 %.0f ms)", kv.first.substr(0, kv.first.find(':')).c_str(),
                              dt > 0 ? static_cast<double>(d) / dt : 0.0, kv.second.latency.p50 / 1000.0);
                line << b;
            }
            std::printf("%s\n", line.str().c_str());
            std::fflush(stdout);
            last_t = now;
            next_line = now + seconds(2);
        }
    }
    p.stop(g_signals.load() >= 2 ? milliseconds(0) : milliseconds(3000));

    std::printf("\n");
    p.print_stats(std::cout);

    std::ostringstream res;
    res << "RESULT: " << (p.failed() ? "FAIL" : "PASS") << " exec=" << (opt.exec == dxinfer::ExecMode::Sync ? "sync" : "async");
    for (const auto& kv : disp.view_stats()) {
        char b[96];
        std::snprintf(b, sizeof(b), " %s=%.1ffps/%llu", kv.first.substr(0, kv.first.find(':')).c_str(), kv.second.fps,
                      static_cast<unsigned long long>(kv.second.frames));
        res << b;
    }
    if (p.failed()) res << " error=\"" << p.error() << "\"";
    std::printf("%s\n", res.str().c_str());
    return p.failed() ? 1 : 0;
}
