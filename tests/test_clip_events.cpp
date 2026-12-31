// clip_events: tokenizer, matching rule, settings and CSV (no NPU, no ONNX Runtime, no window).
#include "core/clip_tokenizer.hpp"
#include "core/event_scorer.hpp"
#include "core/settings.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace clipev;

namespace {

std::string g_merges;

/// Image / text vectors in a plane plus a third axis: cos(prompt), cos(neutral), cos(opposite) are chosen directly.
const Embedding kPrompt{1, 0, 0, 0}, kNeutral{0, 1, 0, 0}, kOpposite{0, 0, 1, 0};
std::vector<float> image(float prompt, float neutral, float opposite = 0)
{
    const float r = 1 - prompt * prompt - neutral * neutral - opposite * opposite;
    return {prompt, neutral, opposite, std::sqrt(r)};
}

Event event(int id, const std::string& text, bool with_opposite = false)
{
    Event e;
    e.id = id;
    e.prompt = text;
    e.embedding = kPrompt;
    if (with_opposite) {
        e.opposite = "opposite of " + text;
        e.opposite_embedding = kOpposite;
    }
    return e;
}

ScorerConfig instant()
{
    ScorerConfig c;
    c.smooth_s = 0;
    return c;
}

void feed(EventScorer& s, const std::vector<float>& v, double t) { s.update(v.data(), v.size(), t); }

}  // namespace

// Expected ids: open_clip's SimpleTokenizer for laion/CLIP-ViT-B-32-256x256-DataComp-s34B-b86K.
static void tokenizer_matches_open_clip()
{
    if (g_merges.empty() || !std::ifstream(g_merges).good()) {
        std::printf("  skipped: %s not found (tools/export_text_encoder.py writes it)\n", g_merges.c_str());
        return;
    }
    const ClipTokenizer t(g_merges);
    const struct { const char* text; std::vector<int64_t> ids; } cases[] = {
        {"a photo of a dog", {49406, 320, 1125, 539, 320, 1929, 49407}},
        {"A Person   lying on the FLOOR.", {49406, 320, 2533, 7175, 525, 518, 4125, 269, 49407}},
        {"two people shaking hands, smiling!", {49406, 1237, 1047, 19101, 3500, 267, 9200, 256, 49407}},
        {"it's a dog's toy & they're happy", {49406, 585, 568, 320, 1929, 568, 5988, 261, 889, 982, 900, 49407}},
        {"smoke/fire in room 101", {49406, 6664, 270, 1769, 530, 1530, 272, 271, 272, 49407}},
        {"a man (red-jacket) at 3:45pm...",
         {49406, 320, 786, 263, 736, 268, 6164, 264, 536, 274, 281, 275, 276, 990, 678, 49407}},
        {"", {49406, 49407}},
        {"caf\xC3\xA9 terrace", {49406, 15304, 13820, 49407}},
        {"don't", {49406, 847, 713, 49407}},
        {"unbelievably overcrowded escalators", {49406, 33781, 1658, 20182, 15902, 3389, 49407}},
        {"#warning: 50% off!!", {49406, 258, 4994, 281, 276, 271, 260, 1007, 748, 49407}},
        {"\xED\x95\x9C\xEA\xB5\xAD \xEC\x82\xAC\xEB\x9E\x8C",
         {49406, 15197, 250, 31871, 511, 31061, 31736, 252, 490, 49407}},
    };
    for (const auto& c : cases) {
        std::vector<int64_t> want = c.ids;
        want.resize(77, 0);
        const bool same = t.encode(c.text) == want;
        if (!same) std::fprintf(stderr, "  differs: '%s'\n", c.text);
        CHECK(same);
    }
    std::string lng;
    for (int i = 0; i < 90; ++i) lng += "word ";
    const auto ids = t.encode(lng);
    CHECK(ids.size() == 77 && ids[0] == 49406 && ids[75] == 2653 && ids[76] == 49407);
}

static void tokenizer_rejects_other_files()
{
    CHECK_THROWS(ClipTokenizer("no_such_file.txt"), std::runtime_error);
    std::ofstream("bad_merges.txt") << "#version: 0.2\na b\n";
    CHECK_THROWS(ClipTokenizer("bad_merges.txt"), std::runtime_error);
    std::remove("bad_merges.txt");
}

static void match_is_relative_to_neutral()
{
    EventScorer s(instant());
    s.set_events({event(1, "dog")}, 0);
    feed(s, image(0.30f, 0.10f), 0);
    CHECK(!s.states()[0].ready);  // neutral prompts not encoded yet
    s.set_neutral({kNeutral});
    feed(s, image(0.30f, 0.27f), 1);  // high cosine, but so is the scene's base level
    CHECK(s.states()[0].ready && !s.states()[0].matched);
    feed(s, image(0.20f, 0.10f), 2);  // lower cosine, clearly above the base level
    CHECK(s.states()[0].matched && std::fabs(s.states()[0].score - 0.10f) < 1e-4f);
}

static void opposite_is_a_second_check()
{
    EventScorer s(instant());
    s.set_neutral({kNeutral});
    s.set_events({event(1, "people in a hallway", true), event(2, "hallway")}, 0);
    feed(s, image(0.28f, 0.15f, 0.27f), 1);  // empty hallway: scene fits, opposite fits as well
    CHECK(!s.states()[0].matched && s.states()[1].matched);
    feed(s, image(0.33f, 0.15f, 0.22f), 2);
    CHECK(s.states()[0].matched && s.states()[1].matched);  // several events at once
    feed(s, image(0.12f, 0.15f, 0.02f), 3);  // beats its opposite, but is not in the scene at all
    CHECK(!s.states()[0].matched);
}

static void hysteresis_and_log()
{
    EventScorer s(instant());
    s.set_neutral({kNeutral});
    s.set_events({event(1, "dog")}, 0);
    feed(s, image(0.20f, 0.10f), 1);
    feed(s, image(0.145f, 0.10f), 2);  // 0.045: below the start level, inside the hysteresis
    CHECK(s.states()[0].matched && s.take_finished().empty());
    feed(s, image(0.12f, 0.10f), 3);
    CHECK(!s.states()[0].matched);
    feed(s, image(0.145f, 0.10f), 4);  // the same value does not start a match
    CHECK(!s.states()[0].matched);
    const auto log = s.take_finished();
    CHECK(log.size() == 1 && log[0].start == 1 && log[0].end == 3 && std::fabs(log[0].peak - 0.10f) < 1e-4f);
    CHECK(s.take_finished().empty());
}

static void smoothing_ignores_one_bad_frame()
{
    EventScorer s;  // 0.3 s
    s.set_neutral({kNeutral});
    s.set_events({event(1, "dog")}, 0);
    double t = 0;
    for (int i = 0; i < 30; ++i) feed(s, image(0.10f, 0.10f), t += 1 / 30.0);
    feed(s, image(0.25f, 0.10f), t += 1 / 30.0);
    CHECK(!s.states()[0].matched);
    for (int i = 0; i < 15; ++i) feed(s, image(0.25f, 0.10f), t += 1 / 30.0);
    CHECK(s.states()[0].matched);
    const std::vector<float> broken{NAN, 0, 0, 0}, zero{0, 0, 0, 0};
    feed(s, broken, t += 1 / 30.0);
    feed(s, zero, t += 1 / 30.0);
    CHECK(s.states()[0].matched && std::isfinite(s.states()[0].score));
}

static void editing_events_while_running()
{
    EventScorer s(instant());
    s.set_neutral({kNeutral});
    s.set_events({event(1, "dog"), event(2, "cat")}, 0);
    feed(s, image(0.20f, 0.10f), 1);
    s.set_events({event(2, "cat"), event(3, "bird")}, 2);  // 1 removed, 3 added, 2 keeps its state
    auto st = s.states();
    CHECK(st.size() == 2 && st[0].matched && st[0].since == 1 && !st[1].ready);
    auto log = s.take_finished();
    CHECK(log.size() == 1 && log[0].prompt == "dog" && log[0].end == 2);
    s.set_events({event(2, "a black cat"), event(3, "bird")}, 3);  // new text = new event
    CHECK(!s.states()[0].matched && s.take_finished().size() == 1);
    Event pending = event(4, "fish");
    pending.embedding.clear();  // text encoder still busy
    s.set_events({pending}, 4);
    feed(s, image(0.20f, 0.10f), 5);
    CHECK(!s.states()[0].ready && !s.states()[0].matched);
    CHECK_THROWS(s.set_events(std::vector<Event>(11, event(1, "x")), 6), std::invalid_argument);
    s.set_events({event(5, "dog")}, 7);
    feed(s, image(0.20f, 0.10f), 8);
    s.finish(9);
    CHECK(s.take_finished().size() == 1 && !s.states()[0].matched);
    CHECK_THROWS(feed(s, {1.f, 0.f}, 10), std::invalid_argument);  // encoder of another size
}

static void settings_round_trip()
{
    const std::string p = "test_clip_events_settings.json";
    std::remove(p.c_str());
    CHECK(load_settings(p).events.empty() && load_settings(p).streams == std::vector<std::string>{"0"});
    Settings s;
    s.threshold = 0.07f;
    s.streams = {"C:\\videos\\a \"b\".mp4", "0"};
    s.events = {{"a dog", ""}, {"people in a hallway", "an empty hallway"}};
    save_settings(p, s);
    save_settings(p, s);  // over an existing file
    const Settings r = load_settings(p);
    CHECK(std::fabs(r.threshold - 0.07f) < 1e-6f && r.streams == s.streams && r.events.size() == 2);
    CHECK(r.events.size() == 2 && r.events[1].opposite == "an empty hallway");
    std::ofstream(p) << "{\"source\": \"1\", \"events\": [{\"prompt\": \"a dog\"}]}";  // file of the one-source version
    CHECK(load_settings(p).streams == std::vector<std::string>{"1"} && load_settings(p).events.size() == 1);
    std::ofstream(p) << "{ \"threshold\": ";
    CHECK_THROWS(load_settings(p), std::runtime_error);
    std::remove(p.c_str());
}

static void csv_is_quoted()
{
    CHECK(csv_line("s", "e", 1.5, 0.1f, "a, \"b\"", "x,y.mp4") == "s,e,1.5,0.100,\"a, \"\"b\"\"\",\"x,y.mp4\"");
    CHECK(csv_line("s", "e", 1, 0.1f, "=1+1", "Camera") == "s,e,1.0,0.100,\"'=1+1\",\"Camera\"");
}

int main(int argc, char** argv)
{
    if (argc > 1) g_merges = argv[1];
    RUN(tokenizer_matches_open_clip);
    RUN(tokenizer_rejects_other_files);
    RUN(match_is_relative_to_neutral);
    RUN(opposite_is_a_second_check);
    RUN(hysteresis_and_log);
    RUN(smoothing_ignores_one_bad_frame);
    RUN(editing_events_while_running);
    RUN(settings_round_trip);
    RUN(csv_is_quoted);
    return report("test_clip_events");
}
