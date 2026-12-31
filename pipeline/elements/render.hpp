// RenderElement: draws one network's result (IVisualizer) and a HUD onto the frame, for display.
//
// Copy-on-write:
//  - If this branch is the ONLY holder of the frame (Packet::writable_frame()) and no resize is
//    needed, it draws directly on the original frame: zero copies (single-network pipelines).
//  - Otherwise (the frame is shared with other branches, or the view is smaller than the frame)
//    it copies / downscales into a pooled canvas and draws there. Two branches never draw on the
//    same pixels, and the shared frame is never modified while others read it.
// The packet leaves with the drawn frame and a View meta naming the window.
#pragma once

#include "pipeline/models/model_api.hpp"
#include "pipeline/element.hpp"
#include "pipeline/rate_meter.hpp"

#include <dxinfer/buffer_pool.hpp>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

namespace dxelements {

/// Which window a rendered packet belongs to.
struct View {
    std::string name;
};

class RenderElement : public dxpipe::Element {
public:
    struct Config {
        std::string name = "render";
        std::string view;        ///< window title; default = name
        int max_w = 0, max_h = 0;  ///< fit the frame into this box (0 = native size: no resize, a copy at most)
        bool hud = true;         ///< view name, fps, end-to-end latency
        size_t pool = 8;         ///< canvases alive at once (copy path)
    };

    RenderElement(Config c, std::shared_ptr<const dxmodels::IVisualizer> vis);
    void report(std::ostream& os) const override;

protected:
    void process(dxpipe::Packet&& p) override;
    void interrupt() override;

private:
    Config cfg_;
    std::shared_ptr<const dxmodels::IVisualizer> vis_;
    std::shared_ptr<const View> view_;
    std::mutex pool_m_;
    std::shared_ptr<dxinfer::BufferPool> pool_;
    int pool_w_ = 0, pool_h_ = 0;
    bool interrupted_ = false;
    dxpipe::RateMeter rate_;  // HUD fps (render thread only)
    std::atomic<uint64_t> in_place_{0}, copied_{0};
};

}  // namespace dxelements
