// clip_events_cli: the engine without a window - for tests, measurements and scripts.
//
//   clip_events_cli --source clip.mp4 --prompt "a dog" --prompt "people in a hallway" --opposite "an empty hallway"
#include "engine.hpp"
#include "paths.hpp"
#include "text_encoder.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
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
    std::puts("clip_events_cli --source SRC --prompt TEXT [--opposite TEXT] [--prompt TEXT ...]\n"
              "  --source SRC       camera index, video file or stream URL (default 0)\n"
              "  --prompt TEXT      event to look for (up to 10)\n"
              "  --opposite TEXT    optional second check for the --prompt before it\n"
              "  --threshold X      match level, default 0.05\n"
              "  --seconds N        stop after N seconds (default: end of the file)\n"
              "  --fast             files: as fast as possible instead of at their own speed\n"
              "  --dump FILE        per-frame cosine and score of every prompt (CSV)\n"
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
    std::string source = "0", models, dump;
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
            if (a == "--source") source = value();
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
            else if (a == "--dump") dump = value();
            else if (a == "--models") models = value();
            else if (a == "--camera-api") ec.camera_api = value();
            else if (a == "--stats") stats = true;
            else if (a == "-h" || a == "--help") return usage(), 0;
            else throw std::invalid_argument("unknown option " + a);
        }
        if (events.empty()) throw std::invalid_argument("give at least one --prompt");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        usage();
        return 2;
    }

    try {
        const ModelPaths paths = model_paths(models.empty() ? default_models_dir(dir_of(argv[0])) : models);
        EventScorer scorer(sc);
        {
            TextEncoder enc(paths.text, paths.merges);
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<Embedding> neutral;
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
            scorer.set_neutral(std::move(neutral));
        }
        scorer.set_events(events, 0);

        struct Tally {
            uint64_t matched = 0;
            float best = -1;
        };
        std::vector<Tally> tally(events.size());
        uint64_t frames = 0;
        std::ofstream csv;
        if (!dump.empty()) {
            csv.open(dump);
            if (!csv) throw std::runtime_error("cannot write " + dump);
            csv << "time";
            for (size_t i = 0; i < events.size(); ++i) csv << ",cos" << i + 1 << ",score" << i + 1 << ",match" << i + 1;
            csv << "\n";
        }
        ec.model = paths.image;
        ec.on_scored = [&](double t) {  // one engine thread; read after stop()
            const auto st = scorer.states();
            ++frames;
            if (csv.is_open()) csv << t;
            for (size_t i = 0; i < st.size(); ++i) {
                tally[i].matched += st[i].matched ? 1u : 0u;
                tally[i].best = std::max(tally[i].best, st[i].score);
                if (csv.is_open()) csv << "," << st[i].cosine << "," << st[i].score << "," << st[i].matched;
            }
            if (csv.is_open()) csv << "\n";
        };

        Engine engine(ec, scorer);
        std::signal(SIGINT, on_signal);
        const auto t0 = std::chrono::steady_clock::now();
        engine.start(source);
        const auto t1 = std::chrono::steady_clock::now();
        std::printf("source opened, model loaded: %.1f s\n", std::chrono::duration<double>(t1 - t0).count());
        while (!g_stop && engine.state() == Engine::State::Running &&
               (seconds <= 0 || std::chrono::steady_clock::now() - t1 < std::chrono::duration<double>(seconds)))
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        const EngineStats es = engine.stats();
        const bool failed = engine.state() == Engine::State::Failed;
        const std::string error = engine.error();
        if (stats) engine.print_stats(std::cout);
        engine.stop();

        for (const EventRecord& r : scorer.take_finished())
            std::printf("event  %8.2f - %8.2f s  peak %.3f  %s\n", r.start, r.end, static_cast<double>(r.peak),
                        r.prompt.c_str());
        for (size_t i = 0; i < events.size(); ++i)
            std::printf("prompt %2zu  best %.3f  matched %5.1f%%  %s\n", i + 1, static_cast<double>(tally[i].best),
                        frames ? 100.0 * static_cast<double>(tally[i].matched) / static_cast<double>(frames) : 0.0,
                        events[i].prompt.c_str());
        std::printf("RESULT: %s frames=%llu fps=%.1f inference=%.1fms capture_to_score=%.1fms dropped=%llu source=%dx%d@%.1f%s%s\n",
                    failed || frames == 0 ? "FAIL" : "PASS", static_cast<unsigned long long>(frames),
                    static_cast<double>(frames) / run_s, es.npu_ms, es.latency_ms,
                    static_cast<unsigned long long>(es.dropped), es.width, es.height, es.source_fps,
                    failed ? " error=" : "", error.c_str());
        return failed || frames == 0 ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
