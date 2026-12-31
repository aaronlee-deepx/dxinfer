// clip_events_cli: the engine without a window - for tests, measurements and scripts.
//
//   clip_events_cli --source a.mp4 --source 0 --loop --seconds 30 --prompt "a dog"      several streams at once
//   clip_events_cli --source clip.mp4 --prompt "a dog" --prompt "people in a hallway" --opposite "an empty hallway"
#include "engine/engine.hpp"
#include "engine/image_encoder.hpp"
#include "engine/paths.hpp"
#include "engine/text_encoder.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace clipev;

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

void usage()
{
    std::puts("clip_events_cli --source SRC [--source SRC ...] --prompt TEXT [--opposite TEXT] [--prompt TEXT ...]\n"
              "  --source SRC       camera index, video file or stream URL (default 0); up to 6\n"
              "  --prompt TEXT      event to look for (up to 10)\n"
              "  --opposite TEXT    optional second check for the --prompt before it\n"
              "  --threshold X      match level, default 0.05\n"
              "  --seconds N        stop after N seconds (default: end of the file)\n"
              "  --fast             files: as fast as possible instead of at their own speed\n"
              "  --loop             files: start again at the end (use --seconds); drops frames like a camera when busy\n"
              "  --in-flight N      frames on the NPU at once, all streams (default 6)\n"
              "  --dump FILE        per-frame cosine and score of every prompt (CSV, one source)\n"
              "  --models DIR       folder with the .dxnn, .onnx and merges files\n"
              "  --camera-api NAME  auto | msmf | dshow | v4l2 | any\n"
              "  --stats            pipeline statistics at the end");
}

std::string dir_of(const std::string& path)
{
    const size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? "." : path.substr(0, p);
}

}  // namespace

int main(int argc, char** argv)
{
    std::vector<std::string> sources;
    std::string models, dump;
    int in_flight = 6;
    std::vector<Event> events;
    ScorerConfig sc;
    EngineConfig ec;
    double seconds = 0;
    bool stats = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const auto value = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
                return argv[++i];
            };
            if (a == "--source") sources.push_back(value());
            else if (a == "--prompt") {
                Event e;
                e.id = static_cast<int>(events.size()) + 1;
                e.prompt = value();
                events.push_back(e);
            } else if (a == "--opposite") {
                if (events.empty()) throw std::invalid_argument("--opposite comes after its --prompt");
                events.back().opposite = value();
            } else if (a == "--threshold") sc.threshold = std::stof(value());
            else if (a == "--seconds") seconds = std::stod(value());
            else if (a == "--fast") ec.pace_native = false;
            else if (a == "--loop") ec.loop = true;
            else if (a == "--in-flight") in_flight = std::stoi(value());
            else if (a == "--dump") dump = value();
            else if (a == "--models") models = value();
            else if (a == "--camera-api") ec.camera_api = value();
            else if (a == "--stats") stats = true;
            else if (a == "-h" || a == "--help") return usage(), 0;
            else throw std::invalid_argument("unknown option " + a);
        }
        if (sources.empty()) sources.push_back("0");
        if (sources.size() > 6) throw std::invalid_argument("at most 6 sources");
        if (!dump.empty() && sources.size() > 1) throw std::invalid_argument("--dump works with one --source");
        if (events.empty()) throw std::invalid_argument("give at least one --prompt");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        usage();
        return 2;
    }

    try {
        const ModelPaths paths = model_paths(models.empty() ? default_models_dir(dir_of(argv[0])) : models);
        std::vector<Embedding> neutral;
        {
            TextEncoder enc(paths.text, paths.merges);
            const auto t0 = std::chrono::steady_clock::now();
            for (const auto& t : neutral_prompts()) neutral.push_back(enc.encode(t));
            size_t n = neutral.size();
            for (Event& e : events) {
                e.embedding = enc.encode(e.prompt);
                ++n;
                if (!e.opposite.empty()) e.opposite_embedding = enc.encode(e.opposite), ++n;
            }
            std::printf("text encoder: %.1f ms per prompt\n",
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
                            static_cast<double>(n));
        }
        std::ofstream csv;
        if (!dump.empty()) {
            csv.open(dump);
            if (!csv) throw std::runtime_error("cannot write " + dump);
            csv << "time";
            for (size_t i = 0; i < events.size(); ++i) csv << ",cos" << i + 1 << ",score" << i + 1 << ",match" << i + 1;
            csv << "\n";
        }

        struct Stream {
            explicit Stream(const ScorerConfig& c) : scorer(c) {}
            EventScorer scorer;
            std::vector<uint64_t> matched;
            std::vector<float> best;
            uint64_t frames = 0;
            std::unique_ptr<Engine> engine;  // last: stopped before the rest goes
        };
        cv::setNumThreads(1);  // as in the window: the streams already run side by side
        std::signal(SIGINT, on_signal);
        auto t0 = std::chrono::steady_clock::now();
        const auto since = [&t0] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        const auto encoder = std::make_shared<ImageEncoder>(paths.image, in_flight);
        std::printf("model loaded: %.1f s\n", since());
        std::vector<std::unique_ptr<Stream>> streams;
        for (const std::string& src : sources) {
            streams.emplace_back(new Stream(sc));
            Stream* s = streams.back().get();
            s->matched.resize(events.size());
            s->best.assign(events.size(), -1.f);
            s->scorer.set_neutral(neutral);
            s->scorer.set_events(events, 0);
            EngineConfig c = ec;
            c.on_scored = [s, &csv](double t) {  // the stream's own thread; read after stop()
                const auto st = s->scorer.states();
                ++s->frames;
                if (csv.is_open()) csv << t;
                for (size_t i = 0; i < st.size(); ++i) {
                    s->matched[i] += st[i].matched ? 1u : 0u;
                    s->best[i] = std::max(s->best[i], st[i].score);
                    if (csv.is_open()) csv << "," << st[i].cosine << "," << st[i].score << "," << st[i].matched;
                }
                if (csv.is_open()) csv << "\n";
            };
            s->engine.reset(new Engine(c, s->scorer));
            s->engine->start(src, encoder);
        }
        t0 = std::chrono::steady_clock::now();
        const auto running = [&streams] {
            return std::any_of(streams.begin(), streams.end(),
                               [](const std::unique_ptr<Stream>& s) { return s->engine->state() == Engine::State::Running; });
        };
        double fps_sum = 0, lat_sum = 0, inf_sum = 0, peak = 0;
        int samples = 0;
        auto next = t0 + std::chrono::seconds(2);  // the first second is not representative
        while (!g_stop && running() && (seconds <= 0 || since() < seconds)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            if (std::chrono::steady_clock::now() < next) continue;
            next += std::chrono::seconds(1);
            const double lat = encoder->latency.mean();
            fps_sum += encoder->inference.per_second();
            inf_sum += encoder->inference.mean();
            lat_sum += lat;
            peak = std::max(peak, lat);
            ++samples;
        }
        const double run_s = since();
        bool ok = true;
        for (size_t k = 0; k < streams.size(); ++k) {
            Stream& s = *streams[k];
            const EngineStats es = s.engine->stats();
            const bool failed = s.engine->state() == Engine::State::Failed;
            const std::string error = s.engine->error();
            if (stats) s.engine->print_stats(std::cout);
            s.engine->stop();
            ok = ok && !failed && s.frames > 0;
            std::printf("\nstream %zu  %s  %dx%d@%.0f  fps=%.1f latency=%.1fms inference=%.1fms dropped=%llu%s%s\n", k + 1,
                        sources[k].c_str(), es.width, es.height, es.source_fps, static_cast<double>(s.frames) / run_s,
                        es.latency_ms, es.inference_ms, static_cast<unsigned long long>(es.dropped),
                        failed ? " error=" : "", error.c_str());
            if (!ec.loop)
                for (const EventRecord& r : s.scorer.take_finished())
                    std::printf("  event  %8.2f - %8.2f s  peak %.3f  %s\n", r.start, r.end, static_cast<double>(r.peak),
                                r.prompt.c_str());
            for (size_t i = 0; i < events.size(); ++i)
                if (streams.size() == 1 || s.matched[i] > 0)
                    std::printf("  prompt %2zu  best %.3f  matched %5.1f%%  %s\n", i + 1, static_cast<double>(s.best[i]),
                                s.frames ? 100.0 * static_cast<double>(s.matched[i]) / static_cast<double>(s.frames) : 0.0,
                                events[i].prompt.c_str());
        }
        const double n = samples ? samples : 1;
        std::printf("\nRESULT: %s streams=%zu total_fps=%.1f latency=%.1fms (worst second %.1f) inference=%.1fms\n",
                    ok ? "PASS" : "FAIL", streams.size(), fps_sum / n, lat_sum / n, peak, inf_sum / n);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
