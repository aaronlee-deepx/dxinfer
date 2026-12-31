// Host tests for the pipeline core primitives (examples/common/pipeline):
// BoundedQueue policies, Sequencer, MetaList, Packet copy-on-write, pooled Frame, letterbox maths.
#include "test_common.hpp"

#include "pipeline/frame.hpp"
#include "pipeline/geometry.hpp"
#include "pipeline/packet.hpp"
#include "pipeline/queue.hpp"
#include "pipeline/sequencer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>

using namespace dxpipe;
using namespace std::chrono;

static void block_policy_waits_for_space()
{
    BoundedQueue<int> q(QueueOptions{2, DropPolicy::Block});
    CHECK(q.push(1) == PushResult::Pushed);
    CHECK(q.push(2) == PushResult::Pushed);
    std::atomic<bool> pushed{false};
    std::thread t([&] {
        q.push(3);
        pushed = true;
    });
    std::this_thread::sleep_for(milliseconds(50));
    CHECK(!pushed);  // full: producer waits
    int v = 0;
    CHECK(q.pop(v) && v == 1);
    t.join();
    CHECK(pushed);
    CHECK(q.pop(v) && v == 2);
    CHECK(q.pop(v) && v == 3);
    CHECK(q.stats().dropped == 0);
    CHECK(q.stats().peak == 2);
}

static void drop_oldest_keeps_newest()
{
    BoundedQueue<int> q(QueueOptions{2, DropPolicy::DropOldest});
    q.push(1);
    q.push(2);
    CHECK(q.push(3) == PushResult::DroppedOldest);
    int v = 0;
    CHECK(q.pop(v) && v == 2);
    CHECK(q.pop(v) && v == 3);
    CHECK(q.stats().dropped == 1);
}

static void drop_newest_rejects_new()
{
    BoundedQueue<int> q(QueueOptions{1, DropPolicy::DropNewest});
    q.push(1);
    CHECK(q.push(2) == PushResult::DroppedNew);
    int v = 0;
    CHECK(q.pop(v) && v == 1);
    CHECK(q.stats().dropped == 1);
}

static void critical_is_never_dropped()
{
    BoundedQueue<int> q(QueueOptions{1, DropPolicy::DropOldest});
    q.push(1);
    CHECK(q.push(99, true) == PushResult::Pushed);  // goes in above capacity
    CHECK(q.push(2) == PushResult::DroppedOldest);  // evicts 1, never the critical 99
    int v = 0;
    CHECK(q.pop(v) && v == 99);
    CHECK(q.pop(v) && v == 2);

    BoundedQueue<int> n(QueueOptions{1, DropPolicy::DropNewest});
    n.push(1);
    CHECK(n.push(7, true) == PushResult::Pushed);
    CHECK(n.stats().dropped == 0);
}

static void close_wakes_blocked_pop_and_push()
{
    BoundedQueue<int> q(QueueOptions{1, DropPolicy::Block});
    std::atomic<int> popped{-1};
    std::thread c([&] {
        int v = 0;
        popped = q.pop(v) ? 1 : 0;
    });
    std::this_thread::sleep_for(milliseconds(30));
    q.close();
    c.join();
    CHECK(popped == 0);
    CHECK(q.push(1) == PushResult::Closed);

    BoundedQueue<int> f(QueueOptions{1, DropPolicy::Block});
    f.push(1);
    std::atomic<int> res{-1};
    std::thread p([&] { res = static_cast<int>(f.push(2)); });
    std::this_thread::sleep_for(milliseconds(30));
    f.close(true);  // discard
    p.join();
    CHECK(res == static_cast<int>(PushResult::Closed));
    int v = 0;
    CHECK(!f.pop(v));  // discarded
}

static void close_without_discard_drains_first()
{
    BoundedQueue<int> q(QueueOptions{4, DropPolicy::Block});
    q.push(1);
    q.push(2);
    q.close();
    int v = 0;
    CHECK(q.pop(v) && v == 1);
    CHECK(q.pop(v) && v == 2);
    CHECK(!q.pop(v));
}

static void pop_tickets_count_up()
{
    BoundedQueue<int> q(QueueOptions{4, DropPolicy::Block});
    for (int i = 0; i < 3; ++i) q.push(i);
    int v = 0;
    uint64_t t = 99;
    CHECK(q.pop(v, &t) && t == 0);
    CHECK(q.pop(v, &t) && t == 1);
    CHECK(q.pop(v, &t) && t == 2);
}

static void sequencer_releases_in_order()
{
    Sequencer<int> s;
    std::vector<int> out;
    auto sink = [&](int&& v) { out.push_back(v); };
    s.put(2, 20);
    s.drain(sink);
    CHECK(out.empty());
    s.put(1, 0, false);  // skipped ticket
    s.drain(sink);
    CHECK(out.empty());
    s.put(0, 10);
    s.drain(sink);
    CHECK(out.size() == 2 && out[0] == 10 && out[1] == 20);
    CHECK(s.next() == 3 && s.pending() == 0);
}

struct MetaA { int v; };
struct MetaB { std::string s; };

static void meta_list_per_type()
{
    Packet p;
    CHECK(p.meta<MetaA>() == nullptr);
    p.set_meta(std::make_shared<const MetaA>(MetaA{1}));
    p.set_meta(std::make_shared<const MetaB>(MetaB{"x"}));
    CHECK(p.meta<MetaA>() && p.meta<MetaA>()->v == 1);
    CHECK(p.meta<MetaB>() && p.meta<MetaB>()->s == "x");
    p.set_meta(std::make_shared<const MetaA>(MetaA{2}));  // replace
    CHECK(p.meta<MetaA>()->v == 2);

    Packet branch = p;  // a branch copy: adding meta there must not show up in p
    branch.set_meta(std::make_shared<const MetaA>(MetaA{3}));
    branch.erase_meta<MetaB>();
    CHECK(p.meta<MetaA>()->v == 2 && p.meta<MetaB>() != nullptr);
    CHECK(branch.meta<MetaA>()->v == 3 && branch.meta<MetaB>() == nullptr);
}

static void writable_frame_only_when_unique()
{
    Packet a;
    a.set_frame(Frame::allocate(4, 2, PixelFormat::BGR8));
    CHECK(a.frame() && a.frame()->width() == 4 && a.frame()->bytes() == 4 * 2 * 3);
    CHECK(a.writable_frame() != nullptr);
    {
        Packet b = a;  // shared by two branches
        CHECK(a.writable_frame() == nullptr);
        CHECK(b.writable_frame() == nullptr);
        CHECK(a.frame()->data() == b.frame()->data());  // same pixels, no copy
    }
    CHECK(a.writable_frame() != nullptr);  // the other holder is gone
    CHECK(Packet::eos().is_eos() && !a.is_eos());
}

static void pooled_frame_returns_block()
{
    auto pool = dxinfer::BufferPool::create(8 * 8 * 3, 2);
    {
        auto f1 = Frame::wrap(pool->acquire(), 8, 8, PixelFormat::BGR8);
        auto f2 = Frame::wrap(pool->acquire(), 8, 8, PixelFormat::BGR8);
        CHECK(f1->pooled() && pool->available() == 0);
        CHECK_THROWS(Frame::wrap(pool->try_acquire(), 8, 8, PixelFormat::BGR8), std::invalid_argument);  // empty block
    }
    CHECK(pool->available() == 2);
    auto small = dxinfer::BufferPool::create(10, 1);
    CHECK_THROWS(Frame::wrap(small->acquire(), 8, 8, PixelFormat::BGR8), std::invalid_argument);  // too small
}

static void inputs_by_spec()
{
    Packet p;
    InputSpec s640{640, 640, 3, "UINT8"};
    InputSpec s224{224, 224, 3, "UINT8"};
    auto t = std::make_shared<Tensor>();
    t->spec = s640;
    t->owned.assign(s640.bytes(), 7);
    p.add_input(t);
    CHECK(p.input(s640) && p.input(s640)->data()[0] == 7 && p.input(s640)->bytes() == 640u * 640u * 3u);
    CHECK(p.input(s224) == nullptr);
    CHECK(s640 != s224 && s640.str() == "640x640x3 UINT8");
    p.clear_inputs();
    CHECK(p.input(s640) == nullptr);
}

static void input_spec_from_model_shape()
{
    InputSpec s;
    CHECK(input_spec_from_shape({1, 640, 480, 3}, "UINT8", &s));  // NHWC, as before
    CHECK(s.height == 640 && s.width == 480 && s.channels == 3 && !s.planar);
    CHECK(s.bytes() == 640u * 480u * 3u && s.str() == "480x640x3 UINT8");
    CHECK(input_spec_from_shape({1, 3, 256, 224}, "FLOAT", &s));  // NCHW float32 (CLIP image encoder)
    CHECK(s.height == 256 && s.width == 224 && s.channels == 3 && s.planar);
    CHECK(s.bytes() == 256u * 224u * 3u * 4u && s.str() == "224x256x3 FLOAT NCHW");
    CHECK((InputSpec{224, 256, 3, "FLOAT"}) != s);  // same size, other layout: must not share a tensor
    CHECK(!input_spec_from_shape({1, 77, 512}, "FLOAT", &s));     // not an image
    CHECK(!input_spec_from_shape({2, 3, 256, 256}, "FLOAT", &s)); // batch
    CHECK(!input_spec_from_shape({1, 3072, 8, 8}, "FLOAT", &s));  // no channel axis
}

static void letterbox_maths()
{
    const Letterbox lb = letterbox_params(1920, 1080, 640, 640);
    CHECK(std::fabs(lb.scale - 1.f / 3.f) < 1e-6f);
    CHECK(lb.new_w == 640 && lb.new_h == 360);
    CHECK(lb.pad_x == 0 && lb.pad_y == 140);
    const Letterbox sq = letterbox_params(640, 640, 640, 640);
    CHECK(sq.scale == 1.f && sq.pad_x == 0 && sq.pad_y == 0 && sq.new_w == 640);
    const Letterbox tall = letterbox_params(480, 640, 640, 640);
    CHECK(tall.new_w == 480 && tall.pad_x == 80 && tall.pad_y == 0);
}

int main()
{
    RUN(block_policy_waits_for_space);
    RUN(drop_oldest_keeps_newest);
    RUN(drop_newest_rejects_new);
    RUN(critical_is_never_dropped);
    RUN(close_wakes_blocked_pop_and_push);
    RUN(close_without_discard_drains_first);
    RUN(pop_tickets_count_up);
    RUN(sequencer_releases_in_order);
    RUN(meta_list_per_type);
    RUN(writable_frame_only_when_unique);
    RUN(pooled_frame_returns_block);
    RUN(inputs_by_spec);
    RUN(input_spec_from_model_shape);
    RUN(letterbox_maths);
    return report("test_pipeline_queue");
}
