// clip_events: type what to look for, and the text turns blue while it is seen in the video.
//
//   left   the video (camera or file)          right  source, threshold, up to 10 event prompts, event log
//
// Threads: this one draws. Engine scores frames on the pipeline's threads, TextService encodes prompts on its
// own, and opening / closing a source (model load, camera start) runs in a std::async task.
#include "core/settings.hpp"
#include "engine.hpp"
#include "gui_platform.hpp"
#include "gui_window.hpp"
#include "paths.hpp"
#include "text_encoder.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

using namespace clipev;

namespace {

const ImU32 kBlue = IM_COL32(30, 110, 245, 255);
const ImU32 kRow = IM_COL32(38, 42, 48, 255);
const ImU32 kDim = IM_COL32(150, 158, 168, 255);
const ImU32 kWhite = IM_COL32(255, 255, 255, 255);
const ImVec4 kErrorText(1.f, 0.45f, 0.4f, 1.f);
constexpr float kScoreRange = 0.15f;  // full length of a score bar

struct Options {
    std::string source, data, models, screenshot;
    double exit_after = 0;
};

struct UiEvent {
    int id = 0;
    std::string prompt;
    std::string opposite;
    bool editing = false;     // the "opposite" field is open
    char buffer[256] = "";
};

struct SourceInfo {
    std::string id;     // what the engine opens
    std::string label;  // what is shown and logged
    bool live = true;
};

struct LogRow {
    std::string when, prompt;
    double seconds = 0;
    float peak = 0;
};

struct OpenResult {
    std::string error;
    std::vector<EventRecord> closed;  // matches the previous source ended with
};

std::string file_name(const std::string& p) { return p.substr(p.find_last_of("/\\") + 1); }

std::string trimmed(const std::string& s)
{
    const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

std::string event_time(double t, bool live)
{
    if (live) return local_time(t);
    char b[32];
    const int s = static_cast<int>(t);
    std::snprintf(b, sizeof(b), "%02d:%02d:%04.1f", s / 3600, s / 60 % 60, t - s / 60 * 60);
    return b;
}

class App {
public:
    explicit App(const Options& o)
        : opt_(o), data_(o.data.empty() ? default_models_dir(program_dir()) + "/../data" : o.data),
          paths_(model_paths(o.models.empty() ? default_models_dir(program_dir()) : o.models)),
          engine_(engine_config(paths_), scorer_), texts_(paths_.text, paths_.merges)
    {
        make_dir(data_);
        try {
            settings_ = load_settings(data_ + "/settings.json");
        } catch (const std::exception& e) {
            notice_ = e.what();
            save_allowed_ = false;  // keep the damaged file for the user to look at
        }
        scorer_.set_threshold(settings_.threshold);
        for (const std::string& t : neutral_prompts()) texts_.request(t);
        for (const SavedEvent& e : settings_.events) add_event(e.prompt, e.opposite);
        cameras_ = list_cameras();
        select_source(o.source.empty() ? settings_.source : o.source);
        if (!o.source.empty()) open_source();
    }

    ~App()
    {
        if (opening_.valid()) opening_.wait();
        engine_.stop();
        drain_events();
        save();
    }

    void frame(GuiWindow& win)
    {
        poll_opening();
        sync_events();
        if (!opening_.valid()) drain_events();

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::Begin("main", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                          ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus);
        const float panel = 390.f * win.scale();
        ImGui::BeginChild("video", ImVec2(ImGui::GetContentRegionAvail().x - panel - ImGui::GetStyle().ItemSpacing.x, 0));
        draw_video(win);
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("panel", ImVec2(0, 0));
        draw_source(win);
        draw_events(win.scale());
        draw_log();
        ImGui::EndChild();
        ImGui::End();
    }

private:
    static EngineConfig engine_config(const ModelPaths& p)
    {
        EngineConfig c;
        c.model = p.image;
        return c;
    }

    // ---- source ----------------------------------------------------------------------------------

    static bool is_camera(const std::string& id)
    {
        return !id.empty() && id.size() < 4 && id.find_first_not_of("0123456789") == std::string::npos;
    }

    void select_source(const std::string& id)
    {
        chosen_.id = id;
        chosen_.live = is_camera(id) || id.find("://") != std::string::npos;
        if (is_camera(id)) {
            const size_t i = static_cast<size_t>(std::atoi(id.c_str()));
            chosen_.label = i < cameras_.size() ? cameras_[i] : "Camera " + id;
        } else if (chosen_.live) {
            chosen_.label = "Network stream";  // a URL can contain a password: not shown, not logged
        } else {
            chosen_.label = file_name(id);
        }
    }

    void open_source()
    {
        if (opening_.valid()) return;
        source_error_.clear();
        next_ = chosen_;
        opening_ = std::async(std::launch::async, [this, id = chosen_.id] {
            OpenResult r;
            engine_.stop();
            r.closed = scorer_.take_finished();
            if (id.empty()) return r;
            try {
                engine_.start(id);
            } catch (const std::exception& e) {
                r.error = e.what();
            }
            return r;
        });
    }

    void close_source()
    {
        if (opening_.valid()) return;
        next_ = running_;
        opening_ = std::async(std::launch::async, [this] {
            OpenResult r;
            engine_.stop();
            r.closed = scorer_.take_finished();
            return r;
        });
    }

    void poll_opening()
    {
        if (!opening_.valid() || opening_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        const OpenResult r = opening_.get();
        for (const EventRecord& e : r.closed) log_event(e);  // still with the previous source's name
        running_ = next_;
        source_error_ = r.error;
        if (r.error.empty()) {
            settings_.source = running_.id;
            save();
        }
    }

    // ---- events ----------------------------------------------------------------------------------

    bool add_event(const std::string& prompt, const std::string& opposite = std::string())
    {
        if (events_.size() >= EventScorer::kMaxEvents) return false;
        UiEvent e;
        e.id = next_id_++;
        e.prompt = prompt;
        e.opposite = opposite;
        texts_.request(prompt);
        texts_.request(opposite);
        events_.push_back(e);
        dirty_ = true;
        return true;
    }

    /// Hand the events, with every vector that is ready, to the scorer.
    void sync_events()
    {
        const uint64_t gen = texts_.generation();
        if (!dirty_ && gen == synced_generation_) return;
        synced_generation_ = gen;
        dirty_ = false;
        if (!neutral_set_) {
            std::vector<Embedding> n;
            for (const std::string& t : neutral_prompts()) {
                Embedding e;
                if (texts_.get(t, &e)) n.push_back(std::move(e));
            }
            if (n.size() == neutral_prompts().size()) {
                scorer_.set_neutral(std::move(n));
                neutral_set_ = true;
            }
        }
        std::vector<Event> v;
        for (const UiEvent& u : events_) {
            Event e;
            e.id = u.id;
            e.prompt = u.prompt;
            e.opposite = u.opposite;
            // both or none: a prompt must not match while its opposite is still being encoded
            if (u.opposite.empty() || texts_.get(u.opposite, &e.opposite_embedding)) texts_.get(u.prompt, &e.embedding);
            v.push_back(std::move(e));
        }
        scorer_.set_events(std::move(v), engine_.now());
    }

    void drain_events()
    {
        for (const EventRecord& e : scorer_.take_finished()) log_event(e);
    }

    void log_event(const EventRecord& e)
    {
        const std::string start = event_time(e.start, running_.live);
        log_.push_front(LogRow{running_.live ? start.substr(11) : start, e.prompt, e.end - e.start, e.peak});
        if (log_.size() > 500) log_.pop_back();
        const std::string path = data_ + "/events.csv";
        const bool fresh = !std::ifstream(path).good();
        std::ofstream f(path, std::ios::app | std::ios::binary);
        if (fresh) f << "\xEF\xBB\xBF" << csv_header() << "\r\n";  // BOM: Excel then reads UTF-8
        f << csv_line(start, event_time(e.end, running_.live), e.end - e.start, e.peak, e.prompt, running_.label) << "\r\n";
        if (!f.flush()) notice_ = "Cannot write " + path;
    }

    void save()
    {
        if (!save_allowed_) return;
        settings_.threshold = scorer_.threshold();
        settings_.events.clear();
        for (const UiEvent& e : events_) settings_.events.push_back({e.prompt, e.opposite});
        try {
            save_settings(data_ + "/settings.json", settings_);
        } catch (const std::exception& e) {
            notice_ = e.what();
        }
    }

    // ---- drawing ---------------------------------------------------------------------------------

    void draw_video(GuiWindow& win)
    {
        const float line = ImGui::GetTextLineHeightWithSpacing();
        const ImVec2 area(ImGui::GetContentRegionAvail().x, ImGui::GetContentRegionAvail().y - line);
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const Engine::State st = engine_.state();
        const auto frame = engine_.latest(nullptr);
        if (frame) {
            const float k = std::min(area.x / static_cast<float>(frame->width()), area.y / static_cast<float>(frame->height()));
            const ImVec2 size(static_cast<float>(frame->width()) * k, static_cast<float>(frame->height()) * k);
            ImGui::SetCursorScreenPos(ImVec2(origin.x + (area.x - size.x) / 2, origin.y + (area.y - size.y) / 2));
            ImGui::Image(static_cast<ImTextureID>(win.texture(frame)), size);
        } else {
            const char* text = opening_.valid() ? "Opening..." : "Choose a camera or a video file, then press Start";
            const ImVec2 t = ImGui::CalcTextSize(text);
            ImGui::SetCursorScreenPos(ImVec2(origin.x + (area.x - t.x) / 2, origin.y + (area.y - t.y) / 2));
            ImGui::TextDisabled("%s", text);
        }
        ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + area.y + 2));
        const EngineStats s = engine_.stats();
        if (st == Engine::State::Running)
            ImGui::TextDisabled("%.0f fps   |   %.0f ms from picture to result   |   %.0f ms inference   |   %dx%d", s.fps,
                                s.latency_ms, s.npu_ms, s.width, s.height);
        else if (st == Engine::State::Finished)
            ImGui::TextDisabled("%s", running_.live ? "The camera stopped sending pictures" : "End of the video");
    }

    void draw_source(GuiWindow& win)
    {
        ImGui::SeparatorText("Source");
        const bool busy = opening_.valid();
        ImGui::BeginDisabled(busy);
        const float button = 92.f * win.scale();
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - button - ImGui::GetStyle().ItemSpacing.x);
        if (ImGui::BeginCombo("##source", chosen_.label.empty() ? "Choose..." : chosen_.label.c_str())) {
            if (ImGui::IsWindowAppearing()) cameras_ = list_cameras();
            for (size_t i = 0; i < cameras_.size(); ++i) {
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Selectable(cameras_[i].c_str(), chosen_.id == std::to_string(i))) select_source(std::to_string(i));
                ImGui::PopID();
            }
            if (cameras_.empty()) ImGui::TextDisabled("No camera found");
            ImGui::Separator();
            if (ImGui::Selectable("Video file...")) pick_file_ = true;
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        const Engine::State st = engine_.state();
        const bool same = st == Engine::State::Running && chosen_.id == running_.id;
        if (ImGui::Button(busy ? "Wait..." : same ? "Stop" : "Start", ImVec2(button, 0))) {
            if (same) close_source();
            else if (!chosen_.id.empty()) open_source();
        }
        ImGui::EndDisabled();
        if (pick_file_) {  // outside the combo: the dialog runs its own message loop
            pick_file_ = false;
            const std::string f = pick_video_file(win.handle());
            if (!f.empty()) {
                select_source(f);
                open_source();
            }
        }
        std::string err = source_error_.empty() && st == Engine::State::Failed ? engine_.error() : source_error_;
        if (err.empty()) err = texts_.error();
        if (err.empty()) err = notice_;
        if (!err.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, kErrorText);
            ImGui::TextWrapped("%s", err.c_str());
            ImGui::PopStyleColor();
        }
    }

    void draw_events(float scale)
    {
        char title[64];
        std::snprintf(title, sizeof(title), "Events  %zu of %zu", events_.size(), EventScorer::kMaxEvents);
        ImGui::SeparatorText(title);

        const bool full = events_.size() >= EventScorer::kMaxEvents;
        const float button = 60.f * scale;
        ImGui::BeginDisabled(full);
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - button - ImGui::GetStyle().ItemSpacing.x);
        if (focus_input_) {
            ImGui::SetKeyboardFocusHere();
            focus_input_ = false;
        }
        bool add = ImGui::InputTextWithHint("##new", full ? "Remove one to add another" : "Describe an event in English",
                                            input_, sizeof(input_), ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        add = ImGui::Button("Add", ImVec2(button, 0)) || add;
        ImGui::EndDisabled();
        if (add) {
            const std::string t = trimmed(input_);
            const bool known = std::any_of(events_.begin(), events_.end(), [&t](const UiEvent& e) { return e.prompt == t; });
            if (!t.empty() && !known && add_event(t)) save();
            input_[0] = '\0';
            focus_input_ = true;
        }

        float threshold = scorer_.threshold();
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
        if (ImGui::SliderFloat("##threshold", &threshold, 0.f, kScoreRange, "Threshold %.3f", ImGuiSliderFlags_AlwaysClamp))
            scorer_.set_threshold(threshold);
        if (ImGui::IsItemDeactivatedAfterEdit()) save();
        ImGui::SetItemTooltip("Lower: finds more, with more false alarms. Higher: the opposite.");

        const std::vector<EventState> states = scorer_.states();
        int remove = 0;
        for (UiEvent& e : events_) {
            const auto it = std::find_if(states.begin(), states.end(), [&e](const EventState& s) { return s.id == e.id; });
            ImGui::PushID(e.id);
            if (draw_event(e, it == states.end() ? EventState() : *it, threshold, scale)) remove = e.id;
            ImGui::PopID();
        }
        if (remove) {
            events_.erase(std::find_if(events_.begin(), events_.end(), [remove](const UiEvent& e) { return e.id == remove; }));
            dirty_ = true;
            save();
        }
        if (events_.empty()) ImGui::TextDisabled("For example: a person wearing a helmet");
    }

    /// One prompt: blue while it matches, with its score bar. True: remove it.
    bool draw_event(UiEvent& e, const EventState& s, float threshold, float scale)
    {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImGuiStyle& style = ImGui::GetStyle();
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float width = ImGui::GetContentRegionAvail().x, pad = 8.f * scale;
        const float buttons = 92.f * scale;
        const float wrap = width - buttons - 2 * pad;
        const ImVec2 text = ImGui::CalcTextSize(e.prompt.c_str(), nullptr, false, wrap);
        const float small = ImGui::GetFontSize() * 0.82f;
        const float opp_h = e.opposite.empty() ? 0.f : small + 3.f * scale;
        const float bar_h = 5.f * scale;
        const float height = pad + text.y + opp_h + pad * 0.7f + bar_h + pad;
        const bool on = s.matched && engine_.state() == Engine::State::Running;

        dl->AddRectFilled(p, ImVec2(p.x + width, p.y + height), on ? kBlue : kRow, 6.f * scale);
        ImFont* font = ImGui::GetFont();
        dl->AddText(font, ImGui::GetFontSize(), ImVec2(p.x + pad, p.y + pad), kWhite, e.prompt.c_str(), nullptr, wrap);
        if (!e.opposite.empty()) {
            const std::string o = "not: " + e.opposite;
            const ImVec4 clip(p.x, p.y, p.x + width - buttons, p.y + height);
            dl->AddText(font, small, ImVec2(p.x + pad, p.y + pad + text.y + 2.f * scale), on ? kWhite : kDim, o.c_str(), nullptr,
                        0.f, &clip);
        }

        // score bar with the threshold as a tick
        const float x0 = p.x + pad, x1 = p.x + width - pad, y = p.y + height - pad - bar_h;
        const auto at = [&](float v) { return x0 + (x1 - x0) * std::min(std::max(v / kScoreRange, 0.f), 1.f); };
        dl->AddRectFilled(ImVec2(x0, y), ImVec2(x1, y + bar_h), on ? IM_COL32(0, 0, 0, 70) : IM_COL32(62, 68, 76, 255), bar_h / 2);
        if (s.ready && s.score > 0.002f)
            dl->AddRectFilled(ImVec2(x0, y), ImVec2(at(s.score), y + bar_h), on ? kWhite : kDim, bar_h / 2);
        dl->AddLine(ImVec2(at(threshold), y - 3.f * scale), ImVec2(at(threshold), y + bar_h + 3.f * scale), kWhite, 1.5f * scale);

        // score, "opposite" and remove buttons
        Embedding unused;
        const bool encoded = texts_.get(e.prompt, &unused) && (e.opposite.empty() || texts_.get(e.opposite, &unused));
        char value[16] = "...";
        if (encoded) std::snprintf(value, sizeof(value), s.ready ? "%.2f" : "-", static_cast<double>(std::max(s.score, 0.f)));
        dl->AddText(ImVec2(p.x + width - buttons, p.y + pad), on ? kWhite : kDim, value);
        ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(0, 0, 0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(5.f * scale, 1.f * scale));
        ImGui::SetCursorScreenPos(ImVec2(p.x + width - 54.f * scale, p.y + pad));
        if (ImGui::Button("...")) {
            e.editing = !e.editing;
            std::snprintf(e.buffer, sizeof(e.buffer), "%s", e.opposite.c_str());
        }
        ImGui::SetItemTooltip("Set an opposite, for example \"an empty hallway\"");
        ImGui::SetCursorScreenPos(ImVec2(p.x + width - 28.f * scale, p.y + pad));
        const bool remove = ImGui::Button("x");
        ImGui::SetItemTooltip("Remove");
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();

        ImGui::SetCursorScreenPos(p);
        ImGui::Dummy(ImVec2(width, height));
        if (e.editing) {
            ImGui::SetNextItemWidth(width);
            const bool enter = ImGui::InputTextWithHint("##opposite", "Opposite (optional), then Enter", e.buffer, sizeof(e.buffer),
                                                        ImGuiInputTextFlags_EnterReturnsTrue);
            if (enter) {
                e.opposite = trimmed(e.buffer);
                e.editing = false;
                texts_.request(e.opposite);
                dirty_ = true;
                save();
            }
        }
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 2.f * scale - style.ItemSpacing.y * 0.3f);
        return remove;
    }

    void draw_log()
    {
        ImGui::SeparatorText("Event log");
        std::vector<EventState> running = scorer_.states();
        running.erase(std::remove_if(running.begin(), running.end(), [](const EventState& s) { return !s.matched; }),
                      running.end());
        std::sort(running.begin(), running.end(), [](const EventState& a, const EventState& b) { return a.since > b.since; });
        if (log_.empty() && running.empty()) {
            ImGui::TextDisabled("Nothing yet");
            return;
        }
        const float h = std::max(ImGui::GetContentRegionAvail().y, ImGui::GetTextLineHeightWithSpacing() * 6);
        if (!ImGui::BeginTable("log", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit,
                               ImVec2(0, h)))
            return;
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Start");
        ImGui::TableSetupColumn("Event", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Length");
        ImGui::TableHeadersRow();
        for (const EventState& s : running) {
            const std::string start = event_time(s.since, running_.live);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(running_.live ? start.c_str() + 11 : start.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(s.prompt.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted("now");
        }
        for (const LogRow& r : log_) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(r.when.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(r.prompt.c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%.1f s", r.seconds);
        }
        ImGui::EndTable();
    }

    const Options opt_;
    const std::string data_;
    const ModelPaths paths_;
    EventScorer scorer_;
    Engine engine_;
    TextService texts_;
    Settings settings_;
    bool save_allowed_ = true;

    std::vector<std::string> cameras_;
    SourceInfo chosen_, next_, running_;
    std::future<OpenResult> opening_;
    std::string source_error_, notice_;
    bool pick_file_ = false;

    std::vector<UiEvent> events_;
    int next_id_ = 1;
    bool dirty_ = true, neutral_set_ = false;
    uint64_t synced_generation_ = 0;
    char input_[256] = "";
    bool focus_input_ = false;
    std::deque<LogRow> log_;
};

Options parse(const std::vector<std::string>& a)
{
    Options o;
    for (size_t i = 1; i < a.size(); ++i) {
        const auto value = [&]() -> std::string {
            if (i + 1 >= a.size()) throw std::runtime_error(a[i] + " needs a value");
            return a[++i];
        };
        if (a[i] == "--source") o.source = value();
        else if (a[i] == "--data") o.data = value();
        else if (a[i] == "--models") o.models = value();
        else if (a[i] == "--screenshot") o.screenshot = value();
        else if (a[i] == "--exit-after") o.exit_after = std::stod(value());
        else
            throw std::runtime_error("Unknown option " + a[i] +
                                     "\n\nclip_events [--source CAMERA|FILE|URL] [--models DIR] [--data DIR]\n"
                                     "[--exit-after SECONDS [--screenshot FILE.png]]");
    }
    return o;
}

}  // namespace

int main(int, char**)
{
    try {
        const Options opt = parse(arguments());
        // Media Foundation's hardware transforms make opening a camera take many seconds in OpenCV
        _putenv_s("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0");
        GuiWindow win("CLIP events", 1400, 860);
        ImGui::StyleColorsDark();
        ImGuiStyle& st = ImGui::GetStyle();
        st.ScaleAllSizes(win.scale());
        st.FrameRounding = 5.f * win.scale();
        st.FramePadding = ImVec2(8.f * win.scale(), 5.f * win.scale());
        st.WindowPadding = ImVec2(12.f * win.scale(), 10.f * win.scale());
        App app(opt);
        const auto t0 = std::chrono::steady_clock::now();
        bool shot = false;
        while (win.begin()) {
            app.frame(win);
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const bool last = opt.exit_after > 0 && t > opt.exit_after;
            if (last && !shot && !opt.screenshot.empty()) win.screenshot(opt.screenshot);
            shot = last;
            win.end();
            if (last) break;
        }
        return 0;
    } catch (const std::exception& e) {
        show_error(e.what());
        return 1;
    }
}
