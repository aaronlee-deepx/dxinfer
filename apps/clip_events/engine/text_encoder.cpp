#include "engine/text_encoder.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace clipev {

struct TextEncoder::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "clip_text"};
    Ort::Session session{nullptr};
    std::string input, output;
};

TextEncoder::TextEncoder(const std::string& onnx_path, const std::string& merges_path, int threads)
    : tokenizer_(merges_path), impl_(new Impl)
{
    const std::filesystem::path path = std::filesystem::u8path(onnx_path);
    if (!std::ifstream(path).good()) throw std::runtime_error("text encoder not found: " + onnx_path);
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(threads);
    so.AddConfigEntry("session.intra_op.allow_spinning", "0");  // idle threads must not take CPU from the video
    impl_->session = Ort::Session(impl_->env, path.c_str(), so);
    Ort::AllocatorWithDefaultOptions alloc;
    if (impl_->session.GetInputCount() != 1 || impl_->session.GetOutputCount() != 1)
        throw std::runtime_error("not the exported CLIP text encoder: " + onnx_path);
    impl_->input = impl_->session.GetInputNameAllocated(0, alloc).get();
    impl_->output = impl_->session.GetOutputNameAllocated(0, alloc).get();
}

TextEncoder::~TextEncoder() = default;

Embedding TextEncoder::encode(const std::string& text)
{
    std::vector<int64_t> ids = tokenizer_.encode(text);
    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(ids.size())};
    const Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in = Ort::Value::CreateTensor<int64_t>(mem, ids.data(), ids.size(), shape.data(), shape.size());
    const char* in_name = impl_->input.c_str();
    const char* out_name = impl_->output.c_str();
    const auto out = impl_->session.Run(Ort::RunOptions{nullptr}, &in_name, &in, 1, &out_name, 1);
    const size_t n = out.at(0).GetTensorTypeAndShapeInfo().GetElementCount();
    const float* p = out[0].GetTensorData<float>();
    Embedding e(p, p + n);
    float len = 0;
    for (float v : e) len += v * v;
    len = std::sqrt(len);
    if (!(len > 0) || !std::isfinite(len)) throw std::runtime_error("text encoder returned an invalid vector");
    for (float& v : e) v /= len;
    return e;
}

TextService::TextService(std::string onnx_path, std::string merges_path)
    : onnx_(std::move(onnx_path)), merges_(std::move(merges_path)), thread_([this] { run(); })
{
}

TextService::~TextService()
{
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
}

void TextService::request(const std::string& text)
{
    {
        std::lock_guard<std::mutex> lk(m_);
        if (text.empty() || !done_.emplace(text, Embedding()).second) return;
        todo_.push_back(text);
    }
    cv_.notify_all();
}

bool TextService::get(const std::string& text, Embedding* out) const
{
    std::lock_guard<std::mutex> lk(m_);
    const auto it = done_.find(text);
    if (it == done_.end() || it->second.empty()) return false;
    *out = it->second;
    return true;
}

std::string TextService::error() const
{
    std::lock_guard<std::mutex> lk(m_);
    return error_;
}

void TextService::run()
{
    try {
        TextEncoder enc(onnx_, merges_);
        loaded_ = true;
        for (;;) {
            std::string text;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this] { return stop_ || !todo_.empty(); });
                if (stop_) return;
                text = std::move(todo_.front());
                todo_.pop_front();
            }
            const auto t0 = std::chrono::steady_clock::now();
            Embedding e = enc.encode(text);
            last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lk(m_);
                done_[text] = std::move(e);
            }
            ++generation_;
        }
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(m_);
        error_ = e.what();
    }
}

const std::vector<std::string>& neutral_prompts()
{
    static const std::vector<std::string> v = {
        "a photo",          "an image",            "a picture of something",
        "a scene",          "a photo of a place",  "a photo of people",
        "a photo of an object", "a photo of an indoor room", "a photo of an outdoor area"};
    return v;
}

}  // namespace clipev
