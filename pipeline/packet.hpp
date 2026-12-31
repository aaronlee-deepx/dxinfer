// dxpipe Packet: the one standard unit that flows between elements.
//
// A Packet is a small value handle: copying it copies shared_ptrs, never pixels.
// It carries
//   - the original frame (shared by every branch; see writable_frame()),
//   - the preprocessed network inputs (one Tensor per negotiated InputSpec),
//   - typed metadata (inference output, detections, poses, masks, view name ...),
//   - seq / pts / capture time, and the EOS flag.
#pragma once

#include "pipeline/frame.hpp"
#include "pipeline/geometry.hpp"
#include "pipeline/meta.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace dxpipe {

using Clock = std::chrono::steady_clock;

class Packet {
public:
    uint64_t seq = 0;          ///< frame number from the source (0, 1, 2 ...)
    int64_t pts_ms = 0;        ///< presentation time from the source, if known
    Clock::time_point t_capture{};  ///< when the source produced the frame (end-to-end latency)

    static Packet eos()
    {
        Packet p;
        p.eos_ = true;
        return p;
    }
    bool is_eos() const noexcept { return eos_; }

    // ---- frame -------------------------------------------------------------
    const Frame* frame() const noexcept { return frame_.get(); }
    void set_frame(std::shared_ptr<Frame> f) noexcept { frame_ = std::move(f); }
    /// Shared read-only handle, for a sink that keeps showing the frame after the packet is gone.
    std::shared_ptr<const Frame> frame_shared() const noexcept { return frame_; }
    void clear_frame() noexcept { frame_.reset(); }

    /// The frame for in-place writing, or nullptr while anyone else still holds it.
    /// Safe: if this packet is the only holder, nobody can obtain a new reference
    /// (references are only made by copying an existing one). The acquire fence
    /// orders our writes after the other holders' reads that preceded their release.
    Frame* writable_frame() noexcept
    {
        if (!frame_ || frame_.use_count() != 1) return nullptr;
        std::atomic_thread_fence(std::memory_order_acquire);
        return frame_.get();
    }

    // ---- network inputs ----------------------------------------------------
    void add_input(std::shared_ptr<const Tensor> t) { inputs_.push_back(std::move(t)); }
    const Tensor* input(const InputSpec& spec) const noexcept
    {
        for (const auto& t : inputs_)
            if (t && t->spec == spec) return t.get();
        return nullptr;
    }
    /// Shared handle to the input, so a consumer can keep it while releasing the packet's references.
    std::shared_ptr<const Tensor> input_shared(const InputSpec& spec) const noexcept
    {
        for (const auto& t : inputs_)
            if (t && t->spec == spec) return t;
        return nullptr;
    }
    size_t input_count() const noexcept { return inputs_.size(); }
    void clear_inputs() noexcept { inputs_.clear(); }  ///< drop this branch's references (blocks go back sooner)

    // ---- metadata ------------------------------------------------------------
    template <class T>
    void set_meta(std::shared_ptr<const T> v) { meta_.set<T>(std::move(v)); }
    template <class T>
    const T* meta() const { return meta_.get<T>(); }
    template <class T>
    std::shared_ptr<const T> meta_shared() const { return meta_.get_shared<T>(); }
    template <class T>
    void erase_meta() { meta_.erase<T>(); }
    const MetaList& metas() const noexcept { return meta_; }

private:
    bool eos_ = false;
    std::shared_ptr<Frame> frame_;
    std::vector<std::shared_ptr<const Tensor>> inputs_;
    MetaList meta_;
};

}  // namespace dxpipe
