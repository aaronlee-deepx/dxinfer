// clip_events: type what to look for; a prompt lights up while it is seen, with the colour of every video it is seen in.
//
//   left   up to 6 videos (cameras, files), each in a frame of its own colour
//   right  videos, threshold, up to 10 event prompts, event log       bottom  total inferences per second, latency
//
// Threads: this one draws. Every stream has its own pipeline (Engine) and scorer; all feed one ImageEncoder.
// TextService encodes prompts on its own thread; opening and closing a source runs in a std::async task.
#include "core/settings.hpp"
#include "engine/engine.hpp"
#include "gui/gui_platform.hpp"
#include "gui/gui_window.hpp"
#include "engine/image_encoder.hpp"
#include "engine/paths.hpp"
#include "engine/text_encoder.hpp"

#include <imgui.h>

#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using namespace clipev;

namespace {

constexpr int kMaxStreams = GuiWindow::kVideos;
// one colour per video. No blue: that is the highlight of a matching prompt.
const ImU32 kStreamColor[kMaxStreams] = {IM_COL32(255, 145, 30, 255),  IM_COL32(60, 210, 95, 255),
                                         IM_COL32(255, 90, 170, 255),  IM_COL32(250, 220, 50, 255),
                                         IM_COL32(70, 225, 235, 255),  IM_COL32(180, 125, 255, 255)};
const ImU32 kBlue = IM_COL32(30, 95, 215, 255);
const ImU32 kRow = IM_COL32(38, 42, 48, 255);
const ImU32 kDim = IM_COL32(150, 158, 168, 255);
const ImU32 kWhite = IM_COL32(255, 255, 255, 255);
const ImU32 kBlack = IM_COL32(15, 15, 18, 255);
const ImVec4 kErrorText(1.f, 0.45f, 0.4f, 1.f);
constexpr float kScoreRange = 0.15f;  // full length of a score bar

struct Options {
    std::vector<std::string> sources;
    std::string data, models, screenshot;
    bool start = false;
    double exit_after = 0;
};

struct UiEvent {
    int id = 0;
    std::string prompt;
    std::string opposite;
    bool editing = false;     // the "opposite" field is open
    char buffer[256] = "";
};

struct Stream {
    explicit Stream(int s) : slot(s) {}
    const int slot;     // 0..5: colour and number, kept while the video is open
    std::string id;     // what the engine opens
    std::string label;  // what is shown and logged
    bool removing = false;
    std::string error;
    EventScorer scorer;
    std::unique_ptr<Engine> engine;
    std::future<std::string> task;  // opening or closing; result = error text. Waits when destroyed

    bool busy() const { return task.valid(); }
    bool running() const { return engine->state() == Engine::State::Running; }
};

struct LogRow {
    int slot = 0;
    std::string when, prompt;
    double seconds = 0;
};

std::string file_name(const std::string& p) { return p.substr(p.find_last_of("/\\") + 1); }

std::string trimmed(const std::string& s)
{
    const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

bool is_camera(const std::string& id)
{
    return !id.empty() && id.size() < 4 && id.find_first_not_of("0123456789") == std::string::npos;
}

/// `text`, cut with "..." to fit `width`.
std::string fitted(const std::string& text, float width)
{
    if (ImGui::CalcTextSize(text.c_str()).x <= width) return text;
    std::string t = text;
    while (!t.empty() && ImGui::CalcTextSize((t + "...").c_str()).x > width) {
        do t.pop_back();
        while (!t.empty() && (static_cast<unsigned char>(t.back()) & 0xC0) == 0x80);  // whole UTF-8 characters
        if (!t.empty() && static_cast<unsigned char>(t.back()) >= 0xC0) t.pop_back();
    }
    return t + "...";
}

/// The numbered colour square of a video. Not filled = this video does not match.
void draw_square(ImDrawList* dl, ImVec2 p, float size, int slot, bool filled)
{
    const ImVec2 q(p.x + size, p.y + size);
    const float r = size * 0.2f;
    char n[4];
    std::snprintf(n, sizeof(n), "%d", slot + 1);
    if (filled) dl->AddRectFilled(p, q, kStreamColor[slot], r);
    else dl->AddRect(p, q, IM_COL32(95, 102, 112, 255), r);
    const float font = size * 0.86f;
    const ImVec2 t = ImGui::GetFont()->CalcTextSizeA(font, 1e6f, 0.f, n);
    dl->AddText(ImGui::GetFont(), font, ImVec2(p.x + (size - t.x) / 2, p.y + (size - t.y) / 2),
                filled ? kBlack : IM_COL32(95, 102, 112, 255), n);
}

class App {
public:
    explicit App(const Options& o)
        : data_(o.data.empty() ? default_models_dir(program_dir()) + "/../data" : o.data),
          paths_(model_paths(o.models.empty() ? default_models_dir(program_dir()) : o.models)),
          texts_(paths_.text, paths_.merges)
    {
        make_dir(data_);
        try {
            settings_ = load_settings(data_ + "/settings.json");
        } catch (const std::exception& e) {
            notice_ = e.what();
            save_allowed_ = false;  // keep the damaged file for the user to look at
        }
        threshold_ = settings_.threshold;
        for (const std::string& t : neutral_prompts()) texts_.request(t);
        for (const SavedEvent& e : settings_.events) add_event(e.prompt, e.opposite);
        cameras_ = list_cameras();
        for (const std::string& id : o.sources.empty() ? settings_.streams : o.sources) {
            Stream* s = add_stream(id);
            if (s && (o.start || !o.sources.empty())) open(*s);
        }
    }

    ~App()
    {
        save();
        for (auto& s : streams_) close(*s);  // side by side, then wait for all
        for (auto& s : streams_) {
            if (s->task.valid()) s->task.wait();
            s->engine->stop();
            drain_events(*s);
        }
    }

    void frame(GuiWindow& win)
    {
        poll_streams(win);
        sync_events();
        for (auto& s : streams_) drain_events(*s);

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->WorkPos);
        ImGui::SetNextWindowSize(vp->WorkSize);
        ImGui::Begin("main", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                          ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus);
        const float panel = 390.f * win.scale();
        ImGui::BeginChild("videos", ImVec2(ImGui::GetContentRegionAvail().x - panel - ImGui::GetStyle().ItemSpacing.x, 0));
        draw_grid(win);
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("panel", ImVec2(0, 0));
        draw_source(win);
        draw_events(win.scale());
        draw_log(win.scale());
        ImGui::EndChild();
        ImGui::End();
    }

private:
    // ---- streams ---------------------------------------------------------------------------------

    Stream* add_stream(const std::string& id)
    {
        if (id.empty() || streams_.size() >= static_cast<size_t>(kMaxStreams)) return nullptr;
        if (is_camera(id) && has_stream(id)) return nullptr;  // a camera opens only once
        int slot = 0;
        while (std::any_of(streams_.begin(), streams_.end(), [slot](const auto& s) { return s->slot == slot; })) ++slot;
        auto s = std::make_unique<Stream>(slot);
        s->id = id;
        if (is_camera(id)) {
            const size_t i = static_cast<size_t>(std::atoi(id.c_str()));
            s->label = i < cameras_.size() ? cameras_[i] : "Camera " + id;
        } else {
            // a URL can contain a password: not shown, not logged
            s->label = id.find("://") != std::string::npos ? "Network stream" : file_name(id);
        }
        EngineConfig c;
        c.loop = true;
        s->engine = std::make_unique<Engine>(c, s->scorer);
        s->scorer.set_threshold(threshold_);
        Stream* raw = s.get();
        streams_.insert(std::upper_bound(streams_.begin(), streams_.end(), s,
                                         [](const auto& a, const auto& b) { return a->slot < b->slot; }),
                        std::move(s));
        dirty_ = true;
        return raw;
    }

    bool has_stream(const std::string& id) const
    {
        return std::any_of(streams_.begin(), streams_.end(), [&id](const auto& s) { return s->id == id; });
    }

    /// The network, loaded by the first stream that needs it and shared. Any thread.
    std::shared_ptr<ImageEncoder> encoder()
    {
        std::lock_guard<std::mutex> lk(encoder_m_);
        if (!encoder_ || encoder_->failed()) encoder_ = std::make_shared<ImageEncoder>(paths_.image);
        return encoder_;
    }

    std::shared_ptr<ImageEncoder> loaded_encoder()
    {
        const std::unique_lock<std::mutex> lk(encoder_m_, std::try_to_lock);  // never wait for a load
        return lk.owns_lock() ? encoder_ : nullptr;
    }

    void open(Stream& s)
    {
        if (s.busy()) return;
        s.error.clear();
        s.task = std::async(std::launch::async, [this, &s]() -> std::string {
            try {
                s.engine->start(s.id, encoder());
            } catch (const std::exception& e) {
                return e.what();
            }
            return std::string();
        });
    }

    void close(Stream& s)
    {
        if (s.busy()) return;
        s.task = std::async(std::launch::async, [&s] {
            s.engine->stop();
            return std::string();
        });
    }

    void poll_streams(GuiWindow& win)
    {
        for (size_t i = 0; i < streams_.size();) {
            Stream& s = *streams_[i];
            if (s.busy()) {
                if (s.task.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                    ++i;
                    continue;
                }
                s.error = s.task.get();
            }
            if (s.removing) {
                if (s.engine->state() != Engine::State::Idle) {
                    close(s);
                    ++i;
                    continue;
                }
                drain_events(s);
                win.forget(s.slot);
                streams_.erase(streams_.begin() + static_cast<std::ptrdiff_t>(i));
                save();
                continue;
            }
            ++i;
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

    /// Hand the events, with every vector that is ready, to the scorer of every stream.
    void sync_events()
    {
        const uint64_t gen = texts_.generation();
        if (!dirty_ && gen == synced_generation_) return;
        synced_generation_ = gen;
        dirty_ = false;
        std::vector<Embedding> neutral;
        for (const std::string& t : neutral_prompts()) {
            Embedding e;
            if (texts_.get(t, &e)) neutral.push_back(std::move(e));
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
        for (auto& s : streams_) {
            if (neutral.size() == neutral_prompts().size()) s->scorer.set_neutral(neutral);
            s->scorer.set_events(v, s->engine->now());
        }
    }

    void drain_events(Stream& s)
    {
        for (const EventRecord& e : s.scorer.take_finished()) {
            const std::string start = local_time(e.start);
            log_.push_front(LogRow{s.slot, start.substr(11), e.prompt, e.end - e.start});
            if (log_.size() > 500) log_.pop_back();
            const std::string path = data_ + "/events.csv";
            const bool fresh = !std::ifstream(path).good();
            std::ofstream f(path, std::ios::app | std::ios::binary);
            if (fresh) f << "\xEF\xBB\xBF" << csv_header() << "\r\n";  // BOM: Excel then reads UTF-8
            f << csv_line(start, local_time(e.end), e.end - e.start, e.peak, e.prompt, s.label) << "\r\n";
            if (!f.flush()) notice_ = "Cannot write " + path;
        }
    }

    void save()
    {
        if (!save_allowed_) return;
        settings_.threshold = threshold_;
        settings_.streams.clear();
        for (const auto& s : streams_)
            if (!s->removing) settings_.streams.push_back(s->id);
        settings_.events.clear();
        for (const UiEvent& e : events_) settings_.events.push_back({e.prompt, e.opposite});
        try {
            save_settings(data_ + "/settings.json", settings_);
        } catch (const std::exception& e) {
            notice_ = e.what();
        }
    }

    // ---- videos ----------------------------------------------------------------------------------

    void draw_grid(GuiWindow& win)
    {
        const float line = ImGui::GetTextLineHeightWithSpacing() * 1.4f;
        const ImVec2 area(ImGui::GetContentRegionAvail().x, ImGui::GetContentRegionAvail().y - line);
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        const int n = static_cast<int>(streams_.size());
        if (n == 0) {
            const char* text = "Add a camera or video files on the right";
            const ImVec2 t = ImGui::CalcTextSize(text);
            ImGui::SetCursorScreenPos(ImVec2(origin.x + (area.x - t.x) / 2, origin.y + (area.y - t.y) / 2));
            ImGui::TextDisabled("%s", text);
        } else {
            const float gap = 8.f * win.scale(), head = ImGui::GetTextLineHeight() + 12.f * win.scale();
            int cols = 1;
            float best = 0;
            for (int c = 1; c <= n; ++c) {  // the number of columns that gives the largest 16:9 pictures
                const int r = (n + c - 1) / c;
                const float w = (area.x - gap * static_cast<float>(c - 1)) / static_cast<float>(c);
                const float h = (area.y - gap * static_cast<float>(r - 1)) / static_cast<float>(r) - head;
                const float pic = std::min(w, h * 16.f / 9.f);
                if (pic > best) {
                    best = pic;
                    cols = c;
                }
            }
            const int rows = (n + cols - 1) / cols;
            const ImVec2 tile((area.x - gap * static_cast<float>(cols - 1)) / static_cast<float>(cols),
                              std::min((area.y - gap * static_cast<float>(rows - 1)) / static_cast<float>(rows),
                                       best * 9.f / 16.f + head));
            const float top = origin.y + (area.y - tile.y * static_cast<float>(rows) - gap * static_cast<float>(rows - 1)) / 2;
            for (int i = 0; i < n; ++i) {
                const ImVec2 p(origin.x + static_cast<float>(i % cols) * (tile.x + gap),
                               top + static_cast<float>(i / cols) * (tile.y + gap));
                ImGui::PushID(streams_[static_cast<size_t>(i)]->slot);
                draw_tile(win, *streams_[static_cast<size_t>(i)], p, tile, head);
                ImGui::PopID();
            }
        }
        ImGui::SetCursorScreenPos(ImVec2(origin.x, origin.y + area.y + line * 0.25f));
        const auto enc = loaded_encoder();
        const auto running = std::count_if(streams_.begin(), streams_.end(), [](const auto& s) { return s->running(); });
        if (enc && running > 0)
            ImGui::Text("Total %.0f inferences per second     Average latency %.0f ms     Videos running %d", enc->inference.per_second(),
                        enc->latency.mean(), static_cast<int>(running));
        else ImGui::TextDisabled("Stopped");
        if (enc && running > 0) ImGui::SetItemTooltip("Latency: from the picture arriving to its result. Inference alone: %.0f ms.\nThe window is drawn %.0f times per second.",
                                                         enc->inference.mean(), static_cast<double>(ImGui::GetIO().Framerate));
    }

    /// One video in its coloured frame, with its number, name and frame rate on top.
    void draw_tile(GuiWindow& win, Stream& s, ImVec2 p, ImVec2 size, float head)
    {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float k = win.scale(), edge = 4.f * k;
        const ImU32 color = kStreamColor[s.slot];
        const ImVec2 q(p.x + size.x, p.y + size.y);
        dl->AddRectFilled(p, q, IM_COL32(20, 22, 25, 255), 6.f * k);
        dl->AddRectFilled(p, ImVec2(q.x, p.y + head), color, 6.f * k, ImDrawFlags_RoundCornersTop);

        const float ty = p.y + (head - ImGui::GetTextLineHeight()) / 2;
        const float close_w = 26.f * k;
        std::string right;
        if (s.running()) {
            char b[32];
            std::snprintf(b, sizeof(b), "%.0f fps", s.engine->stats().fps);
            right = b;
        }
        const float right_w = ImGui::CalcTextSize("000 fps").x;
        const std::string name = std::to_string(s.slot + 1) + "  " + s.label;
        dl->AddText(ImVec2(p.x + 10.f * k, ty), kBlack, fitted(name, size.x - right_w - close_w - 24.f * k).c_str());
        dl->AddText(ImVec2(q.x - close_w - right_w, ty), kBlack, right.c_str());
        ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_Text, kBlack);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.f * k, 1.f * k));
        ImGui::SetCursorScreenPos(ImVec2(q.x - close_w, ty - 1.f * k));
        if (ImGui::Button("x")) s.removing = true;
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(2);
        ImGui::SetItemTooltip("Remove this video");

        const ImVec2 a(p.x + edge, p.y + head), area(size.x - 2 * edge, size.y - head - edge);
        const auto frame = s.engine->latest();
        if (frame) {
            const float z = std::min(area.x / static_cast<float>(frame->width()), area.y / static_cast<float>(frame->height()));
            const ImVec2 pic(static_cast<float>(frame->width()) * z, static_cast<float>(frame->height()) * z);
            const ImVec2 o(a.x + (area.x - pic.x) / 2, a.y + (area.y - pic.y) / 2);
            dl->AddImage(static_cast<ImTextureID>(win.texture(s.slot, frame)), o, ImVec2(o.x + pic.x, o.y + pic.y));
        } else {
            win.forget(s.slot);
        }
        std::string text = s.error;
        if (text.empty() && s.engine->state() == Engine::State::Failed) text = s.engine->error();
        const bool bad = !text.empty();
        if (!bad && s.busy() && !s.running()) text = "Opening...";
        else if (!bad && s.engine->state() == Engine::State::Finished) text = "No more pictures from this source";
        else if (!bad && !frame) text = "Stopped";
        if (!text.empty()) {
            const float wrap = area.x - 20.f * k;
            const ImVec2 t = ImGui::CalcTextSize(text.c_str(), nullptr, false, wrap);
            const ImVec2 o(a.x + (area.x - t.x) / 2, a.y + (area.y - t.y) / 2);
            dl->AddRectFilled(ImVec2(o.x - 6.f * k, o.y - 4.f * k), ImVec2(o.x + t.x + 6.f * k, o.y + t.y + 4.f * k),
                              IM_COL32(0, 0, 0, 170), 4.f * k);
            dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(), o, bad ? ImGui::GetColorU32(kErrorText) : kDim, text.c_str(), nullptr,
                        wrap);
        }
        dl->AddRect(ImVec2(p.x + edge / 2, p.y + edge / 2), ImVec2(q.x - edge / 2, q.y - edge / 2), color, 5.f * k, 0, edge);
    }

    // ---- panel -----------------------------------------------------------------------------------

    void draw_source(GuiWindow& win)
    {
        char title[64];
        std::snprintf(title, sizeof(title), "Videos  %zu of %d", streams_.size(), kMaxStreams);
        ImGui::SeparatorText(title);
        const float button = 92.f * win.scale();
        const bool full = streams_.size() >= static_cast<size_t>(kMaxStreams);
        ImGui::BeginDisabled(full);
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - button - ImGui::GetStyle().ItemSpacing.x);
        if (ImGui::BeginCombo("##add", full ? "Remove one to add another" : "Add a video...")) {
            if (ImGui::IsWindowAppearing()) cameras_ = list_cameras();
            for (size_t i = 0; i < cameras_.size(); ++i) {
                const std::string id = std::to_string(i);
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Selectable(cameras_[i].c_str(), false, has_stream(id) ? ImGuiSelectableFlags_Disabled : 0)) add_and_open({id});
                ImGui::PopID();
            }
            if (cameras_.empty()) ImGui::TextDisabled("No camera found");
            ImGui::Separator();
            if (ImGui::Selectable("Video files...")) pick_file_ = true;
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        const bool busy = std::any_of(streams_.begin(), streams_.end(), [](const auto& s) { return s->busy(); });
        const bool any = std::any_of(streams_.begin(), streams_.end(), [](const auto& s) { return s->running(); });
        ImGui::BeginDisabled(busy || streams_.empty());
        if (ImGui::Button(any ? "Stop all" : "Start all", ImVec2(button, 0)))
            for (auto& s : streams_) any ? close(*s) : open(*s);
        ImGui::EndDisabled();
        if (pick_file_) {  // outside the combo: the dialog runs its own message loop
            pick_file_ = false;
            add_and_open(pick_video_files(win.handle()));
        }
        const std::string err = texts_.error().empty() ? notice_ : texts_.error();
        if (!err.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, kErrorText);
            ImGui::TextWrapped("%s", err.c_str());
            ImGui::PopStyleColor();
        }
    }

    void add_and_open(const std::vector<std::string>& ids)
    {
        for (const std::string& id : ids)
            if (Stream* s = add_stream(id)) open(*s);
        if (!ids.empty()) save();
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

        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
        if (ImGui::SliderFloat("##threshold", &threshold_, 0.f, kScoreRange, "Threshold %.3f", ImGuiSliderFlags_AlwaysClamp))
            for (auto& s : streams_) s->scorer.set_threshold(threshold_);
        if (ImGui::IsItemDeactivatedAfterEdit()) save();
        ImGui::SetItemTooltip("Lower: finds more, with more false alarms. Higher: the opposite.");

        std::vector<std::vector<EventState>> states;  // per stream; empty while it does not run
        for (const auto& s : streams_) states.push_back(s->running() ? s->scorer.states() : std::vector<EventState>());
        int remove = 0;
        for (UiEvent& e : events_) {
            std::vector<EventState> of(streams_.size());  // this prompt in every stream
            for (size_t i = 0; i < states.size(); ++i)
                for (const EventState& st : states[i])
                    if (st.id == e.id) of[i] = st;
            ImGui::PushID(e.id);
            if (draw_event(e, of, scale)) remove = e.id;
            ImGui::PopID();
        }
        if (remove) {
            events_.erase(std::find_if(events_.begin(), events_.end(), [remove](const UiEvent& e) { return e.id == remove; }));
            dirty_ = true;
            save();
        }
        if (events_.empty()) ImGui::TextDisabled("For example: a person wearing a helmet");
    }

    /// One prompt: highlighted while it matches, one square per video (filled = seen there), and a score line with one
    /// dot per video. True: remove it.
    bool draw_event(UiEvent& e, const std::vector<EventState>& of, float scale)
    {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float width = ImGui::GetContentRegionAvail().x, pad = 7.f * scale;
        const float buttons = 58.f * scale;
        const float wrap = width - buttons - 2 * pad;
        const ImVec2 text = ImGui::CalcTextSize(e.prompt.c_str(), nullptr, false, wrap);
        const float small = ImGui::GetFontSize() * 0.82f;
        const float opp_h = e.opposite.empty() ? 0.f : small + 3.f * scale;
        const float square = 19.f * scale, step = square + 4.f * scale;
        const float height = pad + text.y + opp_h + 4.f * scale + square + pad;
        const bool on = std::any_of(of.begin(), of.end(), [](const EventState& s) { return s.matched; });

        dl->AddRectFilled(p, ImVec2(p.x + width, p.y + height), on ? kBlue : kRow, 6.f * scale);
        ImFont* font = ImGui::GetFont();
        dl->AddText(font, ImGui::GetFontSize(), ImVec2(p.x + pad, p.y + pad), kWhite, e.prompt.c_str(), nullptr, wrap);
        if (!e.opposite.empty()) {
            const std::string o = "not: " + e.opposite;
            const ImVec4 clip(p.x, p.y, p.x + width - buttons, p.y + height);
            dl->AddText(font, small, ImVec2(p.x + pad, p.y + pad + text.y + 2.f * scale), on ? kWhite : kDim, o.c_str(), nullptr,
                        0.f, &clip);
        }

        const float y = p.y + height - pad - square;
        for (size_t i = 0; i < of.size(); ++i)
            draw_square(dl, ImVec2(p.x + pad + static_cast<float>(i) * step, y), square, streams_[i]->slot, of[i].matched);

        // score line: the threshold as a tick, one dot per video
        const float x0 = p.x + pad + static_cast<float>(kMaxStreams) * step + 10.f * scale, x1 = p.x + width - pad - 4.f * scale;
        const float mid = y + square / 2;
        const auto at = [&](float v) { return x0 + (x1 - x0) * std::min(std::max(v / kScoreRange, 0.f), 1.f); };
        dl->AddLine(ImVec2(x0, mid), ImVec2(x1, mid), on ? IM_COL32(255, 255, 255, 90) : IM_COL32(75, 82, 92, 255), 3.f * scale);
        dl->AddLine(ImVec2(at(threshold_), mid - 8.f * scale), ImVec2(at(threshold_), mid + 8.f * scale), kWhite, 2.f * scale);
        for (size_t i = 0; i < of.size(); ++i)
            if (of[i].ready && of[i].score > 0.f) {
                dl->AddCircleFilled(ImVec2(at(of[i].score), mid), 5.5f * scale, kBlack);
                dl->AddCircleFilled(ImVec2(at(of[i].score), mid), 4.5f * scale, kStreamColor[streams_[i]->slot]);
            }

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
            if (ImGui::InputTextWithHint("##opposite", "Opposite (optional), then Enter", e.buffer, sizeof(e.buffer),
                                         ImGuiInputTextFlags_EnterReturnsTrue)) {
                e.opposite = trimmed(e.buffer);
                e.editing = false;
                texts_.request(e.opposite);
                dirty_ = true;
                save();
            }
        }
        return remove;
    }

    void draw_log(float scale)
    {
        struct Running {
            int slot;
            EventState st;
        };
        std::vector<Running> running;
        for (const auto& s : streams_)
            for (const EventState& st : s->scorer.states())
                if (st.matched) running.push_back({s->slot, st});
        std::sort(running.begin(), running.end(), [](const Running& a, const Running& b) { return a.st.since > b.st.since; });
        ImGui::SeparatorText("Event log");
        if (log_.empty() && running.empty()) {
            ImGui::TextDisabled("Nothing yet");
            return;
        }
        const float h = std::max(ImGui::GetContentRegionAvail().y, ImGui::GetTextLineHeightWithSpacing() * 4);
        if (!ImGui::BeginTable("log", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit,
                               ImVec2(0, h)))
            return;
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("");
        ImGui::TableSetupColumn("Start");
        ImGui::TableSetupColumn("Event", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Length");
        ImGui::TableHeadersRow();
        const auto row = [scale](int slot, const std::string& when, const std::string& prompt, const char* length) {
            const float size = ImGui::GetTextLineHeight();
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            draw_square(ImGui::GetWindowDrawList(), ImGui::GetCursorScreenPos(), size, slot, true);
            ImGui::Dummy(ImVec2(size + 2.f * scale, size));
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(when.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(prompt.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(length);
        };
        for (const Running& r : running) row(r.slot, local_time(r.st.since).substr(11), r.st.prompt, "now");
        for (const LogRow& r : log_) {
            char b[32];
            std::snprintf(b, sizeof(b), "%.1f s", r.seconds);
            row(r.slot, r.when, r.prompt, b);
        }
        ImGui::EndTable();
    }

    const std::string data_;
    const ModelPaths paths_;
    TextService texts_;
    Settings settings_;
    bool save_allowed_ = true;
    float threshold_ = 0.05f;

    std::mutex encoder_m_;
    std::shared_ptr<ImageEncoder> encoder_;
    std::vector<std::string> cameras_;
    std::vector<std::unique_ptr<Stream>> streams_;  // by slot
    std::string notice_;
    bool pick_file_ = false;

    std::vector<UiEvent> events_;
    int next_id_ = 1;
    bool dirty_ = true;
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
        if (a[i] == "--source") o.sources.push_back(value());
        else if (a[i] == "--start") o.start = true;
        else if (a[i] == "--data") o.data = value();
        else if (a[i] == "--models") o.models = value();
        else if (a[i] == "--screenshot") o.screenshot = value();
        else if (a[i] == "--exit-after") o.exit_after = std::stod(value());
        else
            throw std::runtime_error("Unknown option " + a[i] +
                                     "\n\nclip_events [--source CAMERA|FILE|URL ...] [--start] [--models DIR] [--data DIR]\n"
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
        cv::setNumThreads(1);  // the streams already run side by side; splitting small images only costs CPU
        GuiWindow win("CLIP events", 1680, 940);
        ImGui::StyleColorsDark();
        ImGuiStyle& st = ImGui::GetStyle();
        st.Colors[ImGuiCol_PopupBg].w = 1.f;  // menus open over text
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
