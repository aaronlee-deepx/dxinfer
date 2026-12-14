// multi_net_stream: queue sizes and jobs in flight, chosen by the kind of source.
//
//  - file (every frame is processed): deep blocking queues (--queue) for throughput.
//  - live source (camera / stream, newest frame wins): latency stays bounded. Frames are dropped
//    only before the NPU (a 1-deep drop-oldest queue: always the newest frame), never after it;
//    the queues after the NPU hold 1 frame (the display 1 per window), and dx-runtime keeps 3 jobs
//    per network in flight (2 is not quite enough for yolov8-n-seg at 30 fps on a Raspberry Pi 5
//    desktop: 26.7 fps; 3 gives 29.4 fps for ~15-25 ms more latency). Whatever the slowest
//    stage, only a few frames are ever in progress, so what is shown is at most a few frames old.
#pragma once

#include "pipeline/queue.hpp"

#include <cstddef>

namespace dxpipe {

struct LinkPlan {
    QueueOptions front;    ///< source -> preprocess -> infer (before the NPU)
    QueueOptions after;    ///< infer -> post -> render (after the NPU)
    QueueOptions display;  ///< render -> display (fan-in of all windows)
    int in_flight = 0;     ///< dx-runtime buffers per device (jobs in flight, async); 0 = dx-runtime default
};

/// live_drop: newest-frame mode (live source with --drop auto, or --drop latest).
/// in_flight: --in-flight value, -1 = not given.
inline LinkPlan plan_links(bool live_drop, int queue, size_t nets, int in_flight)
{
    LinkPlan p;
    if (live_drop) {
        p.front = QueueOptions(1, DropPolicy::DropOldest);
        p.after = QueueOptions(1, DropPolicy::Block);
        p.display = QueueOptions(nets > 0 ? nets : 1, DropPolicy::Block);
        p.in_flight = 3;
    } else {
        const size_t q = queue > 0 ? static_cast<size_t>(queue) : 1;
        p.front = QueueOptions(q, DropPolicy::Block);
        p.after = QueueOptions(q, DropPolicy::Block);
        p.display = QueueOptions(q, DropPolicy::Block);
        p.in_flight = 0;
    }
    if (in_flight >= 0) p.in_flight = in_flight;
    return p;
}

}  // namespace dxpipe
