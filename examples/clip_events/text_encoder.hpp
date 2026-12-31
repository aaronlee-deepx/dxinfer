// CLIP text encoder on the host CPU (ONNX Runtime), and a background service around it.
#pragma once

#include "core/clip_tokenizer.hpp"
#include "core/event_scorer.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace clipev {

/// Not thread-safe. Throws std::runtime_error when a file is missing or is not the expected model.
class TextEncoder {
public:
    TextEncoder(const std::string& onnx_path, const std::string& merges_path, int threads = 4);
    ~TextEncoder();
    Embedding encode(const std::string& text);  ///< L2-normalised

private:
    struct Impl;  // keeps ONNX Runtime out of this header
    ClipTokenizer tokenizer_;
    std::unique_ptr<Impl> impl_;
};

/// Loads the encoder and encodes on its own thread, so typing a prompt never stops the video.
/// Every text is encoded once and remembered.
class TextService {
public:
    TextService(std::string onnx_path, std::string merges_path);
    ~TextService();

    void request(const std::string& text);              ///< returns at once; known texts are ignored
    bool get(const std::string& text, Embedding* out) const;
    uint64_t generation() const noexcept { return generation_.load(); }  ///< changes with every new result
    bool loaded() const noexcept { return loaded_.load(); }
    std::string error() const;                          ///< empty = fine
    double last_encode_ms() const noexcept { return last_ms_.load(); }

private:
    void run();

    const std::string onnx_, merges_;
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> todo_;
    std::map<std::string, Embedding> done_;  // an empty vector = queued
    std::string error_;
    bool stop_ = false;
    std::atomic<uint64_t> generation_{0};
    std::atomic<bool> loaded_{false};
    std::atomic<double> last_ms_{0};
    std::thread thread_;
};

/// Texts whose average similarity is the "base level" of a scene (EventScorer::set_neutral).
const std::vector<std::string>& neutral_prompts();

}  // namespace clipev
