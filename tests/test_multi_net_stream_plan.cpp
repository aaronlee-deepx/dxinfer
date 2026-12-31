// Host tests for multi_net_stream's queue / in-flight plan (apps/multi_net_stream/link_plan.hpp):
// files keep deep queues (every frame, throughput); live sources keep latency bounded.
#include "test_common.hpp"

#include "apps/multi_net_stream/link_plan.hpp"

using namespace dxpipe;

static void file_keeps_deep_blocking_queues()
{
    const LinkPlan p = plan_links(/*live_drop=*/false, /*queue=*/4, /*nets=*/3, /*in_flight=*/-1);
    CHECK(p.front == QueueOptions(4, DropPolicy::Block));
    CHECK(p.after == QueueOptions(4, DropPolicy::Block));
    CHECK(p.display == QueueOptions(4, DropPolicy::Block));
    CHECK(p.in_flight == 0);  // dx-runtime default
}

static void live_keeps_latency_bounded()
{
    const LinkPlan p = plan_links(true, 4, 3, -1);
    CHECK(p.front == QueueOptions(1, DropPolicy::DropOldest));  // newest frame wins, before the NPU
    CHECK(p.after == QueueOptions(1, DropPolicy::Block));       // never drop after the NPU
    CHECK(p.display == QueueOptions(3, DropPolicy::Block));     // one per window
    CHECK(p.in_flight == 3);
}

static void in_flight_override()
{
    CHECK(plan_links(true, 4, 3, 6).in_flight == 6);
    CHECK(plan_links(false, 4, 3, 3).in_flight == 3);
    CHECK(plan_links(true, 4, 1, -1).display == QueueOptions(1, DropPolicy::Block));
}

int main()
{
    RUN(file_keeps_deep_blocking_queues);
    RUN(live_keeps_latency_bounded);
    RUN(in_flight_override);
    return report("test_multi_net_stream_plan");
}
