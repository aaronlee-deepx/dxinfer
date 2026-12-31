#include "core/event_scorer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace clipev {

namespace {

float dot(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size())
        throw std::invalid_argument("embedding sizes differ (" + std::to_string(a.size()) + " and " +
                                    std::to_string(b.size()) + "): image and text encoder do not belong together");
    float s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

}  // namespace

void EventScorer::set_neutral(std::vector<Embedding> neutral)
{
    std::lock_guard<std::mutex> lk(m_);
    neutral_ = std::move(neutral);
}

void EventScorer::set_events(std::vector<Event> events, double now)
{
    if (events.size() > kMaxEvents) throw std::invalid_argument("at most 10 events");
    std::lock_guard<std::mutex> lk(m_);
    std::vector<Slot> next;
    for (Event& e : events) {
        Slot s;
        const auto old = std::find_if(slots_.begin(), slots_.end(), [&e](const Slot& o) {
            return o.ev.id == e.id && o.ev.prompt == e.prompt && o.ev.opposite == e.opposite;
        });
        if (old != slots_.end()) {
            s = std::move(*old);
            slots_.erase(old);
        }
        s.st.id = e.id;
        s.st.prompt = e.prompt;
        s.ev = std::move(e);
        next.push_back(std::move(s));
    }
    for (Slot& gone : slots_) end_match(gone, now);
    slots_ = std::move(next);
}

void EventScorer::set_threshold(float t)
{
    std::lock_guard<std::mutex> lk(m_);
    cfg_.threshold = t;
}

float EventScorer::threshold() const
{
    std::lock_guard<std::mutex> lk(m_);
    return cfg_.threshold;
}

void EventScorer::end_match(Slot& s, double now)
{
    if (!s.st.matched) return;
    s.st.matched = false;
    finished_.push_back(EventRecord{s.st.id, s.st.prompt, s.st.since, now, s.st.peak});
}

void EventScorer::update(const float* image, size_t n, double now)
{
    Embedding img(image, image + n);
    float len = 0;
    for (float v : img) len += v * v;
    len = std::sqrt(len);
    if (!(len > 0) || !std::isfinite(len)) return;  // a broken result must not start or end a match
    for (float& v : img) v /= len;

    std::lock_guard<std::mutex> lk(m_);
    if (neutral_.empty()) return;  // still encoding
    float base = 0;
    for (const Embedding& e : neutral_) base += dot(img, e);
    base /= static_cast<float>(neutral_.size());

    for (Slot& s : slots_) {
        if (s.ev.embedding.empty()) continue;
        const bool has_opp = !s.ev.opposite_embedding.empty();
        s.st.cosine = dot(img, s.ev.embedding);
        const float score = s.st.cosine - base;
        const float opp = has_opp ? s.st.cosine - dot(img, s.ev.opposite_embedding) : 0.f;
        // exponential average in time, not in frames: the same at 10 and at 60 fps
        const double dt = std::max(0.0, now - s.last);
        const float a = s.st.ready && cfg_.smooth_s > 0 ? static_cast<float>(1.0 - std::exp(-dt / cfg_.smooth_s)) : 1.f;
        s.st.score += a * (score - s.st.score);
        s.st.opposite += a * (opp - s.st.opposite);
        s.st.ready = true;
        s.last = now;

        const float slack = s.st.matched ? cfg_.hysteresis : 0.f;
        const bool on = s.st.score > cfg_.threshold - slack && (!has_opp || s.st.opposite > cfg_.opposite_margin - slack);
        if (on && !s.st.matched) {
            s.st.matched = true;
            s.st.since = now;
            s.st.peak = s.st.score;
        } else if (!on) {
            end_match(s, now);
        }
        if (s.st.matched) s.st.peak = std::max(s.st.peak, s.st.score);
    }
}

void EventScorer::finish(double now)
{
    std::lock_guard<std::mutex> lk(m_);
    for (Slot& s : slots_) {
        end_match(s, now);
        s.st.ready = false;  // the next source starts without the old average
    }
}

std::vector<EventState> EventScorer::states() const
{
    std::lock_guard<std::mutex> lk(m_);
    std::vector<EventState> v;
    for (const Slot& s : slots_) v.push_back(s.st);
    return v;
}

std::vector<EventRecord> EventScorer::take_finished()
{
    std::lock_guard<std::mutex> lk(m_);
    return std::exchange(finished_, {});
}

}  // namespace clipev
