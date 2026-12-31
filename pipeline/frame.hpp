// dxpipe buffers: Frame (decoded image) and Tensor (one network input).
//
// Both live in fixed-size pool blocks (dxinfer::BufferPool) when they come from a
// pipeline element, so memory is bounded and blocks go back to their pool when the
// last reference is dropped. They are shared between branches by std::shared_ptr:
// handing a frame to three branches is three reference-count increments, no copy.
#pragma once

#include "pipeline/geometry.hpp"

#include <dxinfer/buffer_pool.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace dxpipe {

enum class PixelFormat { BGR8, RGB8 };  ///< interleaved, 3 bytes per pixel

class Frame {
public:
    /// Frame over a pool block (must hold w*h*3 bytes). The block returns to its pool with the Frame.
    static std::shared_ptr<Frame> wrap(dxinfer::PooledBuffer buf, int w, int h, PixelFormat fmt)
    {
        check_size(w, h);
        if (!buf) throw std::invalid_argument("Frame::wrap: empty pool block");
        if (buf.size() < static_cast<size_t>(w) * static_cast<size_t>(h) * 3)
            throw std::invalid_argument("Frame::wrap: pool block too small for the frame");
        std::shared_ptr<Frame> f(new Frame(w, h, fmt));
        f->data_ = buf.data();
        f->buf_ = std::move(buf);
        return f;
    }

    /// Frame in its own heap memory (tests, one-off canvases).
    static std::shared_ptr<Frame> allocate(int w, int h, PixelFormat fmt)
    {
        check_size(w, h);
        std::shared_ptr<Frame> f(new Frame(w, h, fmt));
        f->owned_.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, 0);
        f->data_ = f->owned_.data();
        return f;
    }

    uint8_t* data() noexcept { return data_; }
    const uint8_t* data() const noexcept { return data_; }
    int width() const noexcept { return w_; }
    int height() const noexcept { return h_; }
    size_t stride() const noexcept { return static_cast<size_t>(w_) * 3; }
    size_t bytes() const noexcept { return stride() * static_cast<size_t>(h_); }
    PixelFormat format() const noexcept { return fmt_; }
    bool pooled() const noexcept { return static_cast<bool>(buf_); }

private:
    Frame(int w, int h, PixelFormat fmt) : w_(w), h_(h), fmt_(fmt) {}
    static void check_size(int w, int h)
    {
        if (w <= 0 || h <= 0) throw std::invalid_argument("Frame: width and height must be > 0");
    }

    dxinfer::PooledBuffer buf_;
    std::vector<uint8_t> owned_;
    uint8_t* data_ = nullptr;
    int w_ = 0, h_ = 0;
    PixelFormat fmt_ = PixelFormat::BGR8;
};

/// One preprocessed network input (spec.bytes() bytes) and how it was letterboxed.
struct Tensor {
    InputSpec spec;
    Letterbox lb;
    dxinfer::PooledBuffer buf;   ///< pool-backed (normal case)
    std::vector<uint8_t> owned;  ///< or heap-backed (tests)

    const uint8_t* data() const noexcept { return buf ? buf.data() : owned.data(); }
    uint8_t* mutable_data() noexcept { return buf ? buf.data() : owned.data(); }
    size_t bytes() const { return spec.bytes(); }
};

}  // namespace dxpipe
