// EventScorer: decides, frame by frame, which event prompts match.
//
//   score    = cos(image, prompt) - mean cos(image, neutral prompts)
//   opposite = cos(image, prompt) - cos(image, opposite prompt)      (only if one is given)
//   match    = score > threshold  AND  opposite > opposite_margin
//
// Why not the plain cosine: it also depends on the scene, so one threshold does not fit all
// images. The neutral prompts measure that shared part. An opposite is only a second check:
// used alone as the score it was much worse (see README, "How a match is decided").
//
// Scores are smoothed over `smooth_s`, and a match ends a little below the level at which it
// starts, so a prompt does not flicker. Thread-safe.
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace clipev {

using Embedding = std::vector<float>;  ///< L2-normalised

struct ScorerConfig {
    float threshold = 0.05f;
    float opposite_margin = 0.03f;
    float hysteresis = 0.01f;
    double smooth_s = 0.3;
};

struct Event {
    int id = 0;  ///< chosen by the caller; state is kept while the id and the texts stay the same
    std::string prompt;
    std::string opposite;      ///< empty = no opposite
    Embedding embedding;       ///< empty = not encoded yet: never matches
    Embedding opposite_embedding;
};

struct EventState {
    int id = 0;
    std::string prompt;
    bool ready = false;     ///< encoded and scored at least once
    bool matched = false;
    float cosine = 0;       ///< plain cosine of the last frame
    float score = 0;        ///< smoothed
    float opposite = 0;     ///< smoothed; meaningful with an opposite
    double since = 0;       ///< time the current match started
    float peak = 0;         ///< highest score of the current match
};

/// One finished or running match.
struct EventRecord {
    int id = 0;
    std::string prompt;
    double start = 0, end = 0;  ///< seconds, caller's clock
    float peak = 0;
};

class EventScorer {
public:
    static constexpr size_t kMaxEvents = 10;

    explicit EventScorer(ScorerConfig c = ScorerConfig()) : cfg_(c) {}

    void set_neutral(std::vector<Embedding> neutral);
    /// Throws std::invalid_argument above kMaxEvents. Matches of removed or edited events end here.
    void set_events(std::vector<Event> events, double now);
    void set_threshold(float t);
    float threshold() const;

    /// Score one image embedding (any length > 0 vector; normalised here).
    void update(const float* image, size_t n, double now);
    /// End all running matches (source closed, application exit).
    void finish(double now);

    std::vector<EventState> states() const;
    /// Matches that ended since the last call.
    std::vector<EventRecord> take_finished();

private:
    struct Slot {
        Event ev;
        EventState st;
        double last = 0;
    };
    void end_match(Slot& s, double now);

    mutable std::mutex m_;
    ScorerConfig cfg_;
    std::vector<Embedding> neutral_;
    std::vector<Slot> slots_;
    std::vector<EventRecord> finished_;
};

}  // namespace clipev
