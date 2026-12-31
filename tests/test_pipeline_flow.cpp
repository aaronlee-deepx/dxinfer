// Host tests for the dxpipe runtime (Element + Pipeline) with test-only elements:
// zero-copy fan-out, EOS to every sink, ordered workers, fan-in, error bus,
// live drop policy, request_stop, start order, graph validation.
#include "test_common.hpp"

#include "pipeline/element.hpp"
#include "pipeline/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace dxpipe;
using namespace std::chrono;

namespace {

std::mutex g_order_m;
std::vector<std::string> g_start_order;

void note_start(const std::string& n)
{
    std::lock_guard<std::mutex> lk(g_order_m);
    g_start_order.push_back(n);
}

/// Emits `count` packets (0 = endless) with a small frame each.
class CountSource : public SourceElement {
public:
    CountSource(std::string name, uint64_t count, int sleep_us = 0)
        : SourceElement(std::move(name)), count_(count), sleep_us_(sleep_us) {}
    std::atomic<uint64_t> produced{0};

protected:
    void on_start() override { note_start(name()); }
    bool produce() override
    {
        if (count_ && seq_ >= count_) return false;
        if (sleep_us_) std::this_thread::sleep_for(microseconds(sleep_us_));
        Packet p;
        p.seq = seq_++;
        p.t_capture = Clock::now();
        p.set_frame(Frame::allocate(4, 4, PixelFormat::BGR8));
        emit(std::move(p));
        ++produced;
        return true;
    }

private:
    uint64_t count_;
    int sleep_us_;
    uint64_t seq_ = 0;
};

struct TagMeta { std::string tag; };

/// Forwards each packet; optional random work, optional throw at one seq.
class Tag : public Element {
public:
    Tag(std::string name, int workers = 1, bool ordered = true, int max_sleep_us = 0, int64_t throw_at = -1)
        : Element(std::move(name), workers, ordered), max_sleep_us_(max_sleep_us), throw_at_(throw_at) {}

protected:
    void on_start() override { note_start(name()); }
    void process(Packet&& p) override
    {
        if (throw_at_ >= 0 && p.seq == static_cast<uint64_t>(throw_at_)) throw std::runtime_error("boom");
        if (max_sleep_us_) {
            thread_local std::mt19937 rng(std::random_device{}());
            std::this_thread::sleep_for(microseconds(rng() % static_cast<unsigned>(max_sleep_us_)));
        }
        p.set_meta(std::make_shared<const TagMeta>(TagMeta{name()}));
        emit(std::move(p));
    }

private:
    int max_sleep_us_;
    int64_t throw_at_;
};

/// Sink: records what arrives.
class Collect : public Element {
public:
    explicit Collect(std::string name, int sleep_us = 0) : Element(std::move(name)), sleep_us_(sleep_us) {}
    mutable std::mutex m;
    std::vector<uint64_t> seqs;
    std::vector<const void*> frames;
    std::vector<std::string> tags;
    std::atomic<int> eos_calls{0};
    std::atomic<int> stops{0};

protected:
    void on_start() override { note_start(name()); }
    void process(Packet&& p) override
    {
        if (sleep_us_) std::this_thread::sleep_for(microseconds(sleep_us_));
        std::lock_guard<std::mutex> lk(m);
        seqs.push_back(p.seq);
        frames.push_back(p.frame() ? static_cast<const void*>(p.frame()->data()) : nullptr);
        const TagMeta* t = p.meta<TagMeta>();
        tags.push_back(t ? t->tag : "");
    }
    void on_eos() override { ++eos_calls; }
    void on_stop() override { ++stops; }

private:
    int sleep_us_;
};

class FailStart : public Element {
public:
    FailStart() : Element("failstart") {}

protected:
    void on_start() override { throw std::runtime_error("cannot load"); }
    void process(Packet&& p) override { emit(std::move(p)); }
};

}  // namespace

static void fanout_is_zero_copy_and_eos_reaches_all()
{
    Pipeline pipe;
    auto& src = pipe.make<CountSource>("src", 30);
    auto& a = pipe.make<Collect>("a");
    auto& b = pipe.make<Collect>("b");
    auto& c = pipe.make<Collect>("c");
    pipe.link(src, a);
    pipe.link(src, b);
    pipe.link(src, c);
    pipe.start();
    CHECK(pipe.wait_for(seconds(5)));
    pipe.stop();
    CHECK(!pipe.failed());
    CHECK(a.seqs.size() == 30 && b.seqs.size() == 30 && c.seqs.size() == 30);
    bool same = true;
    for (size_t i = 0; i < 30 && i < a.frames.size() && i < b.frames.size() && i < c.frames.size(); ++i)
        same = same && a.frames[i] == b.frames[i] && b.frames[i] == c.frames[i] && a.frames[i] != nullptr;
    CHECK(same);  // the three branches saw the very same pixel memory
    CHECK(a.eos_calls == 1 && b.eos_calls == 1 && c.eos_calls == 1);
    CHECK(a.stops == 1);
}

static void ordered_workers_keep_order()
{
    Pipeline pipe;
    auto& src = pipe.make<CountSource>("src", 300);
    auto& t = pipe.make<Tag>("t", 4, true, 2000);
    auto& out = pipe.make<Collect>("out");
    pipe.link(src, t, QueueOptions(8, DropPolicy::Block));
    pipe.link(t, out);
    pipe.start();
    CHECK(pipe.wait_for(seconds(10)));
    pipe.stop();
    CHECK(out.seqs.size() == 300);
    bool in_order = true;
    for (size_t i = 0; i < out.seqs.size(); ++i) in_order = in_order && out.seqs[i] == i;
    CHECK(in_order);
    CHECK(t.stats().processed == 300 && t.stats().emitted == 300 && t.stats().workers == 4);
}

static void fan_in_collects_all_branches()
{
    Pipeline pipe;
    auto& src = pipe.make<CountSource>("src", 25);
    auto& x = pipe.make<Tag>("x");
    auto& y = pipe.make<Tag>("y");
    auto& z = pipe.make<Tag>("z");
    auto& sink = pipe.make<Collect>("sink");
    for (Element* e : {static_cast<Element*>(&x), static_cast<Element*>(&y), static_cast<Element*>(&z)}) {
        pipe.link(src, *e);
        pipe.link(*e, sink);
    }
    pipe.start();
    CHECK(pipe.wait_for(seconds(5)));
    pipe.stop();
    CHECK(sink.seqs.size() == 75);
    CHECK(sink.eos_calls == 1);  // once, after the EOS of all three inputs
    std::map<std::string, int> per;
    for (const auto& s : sink.tags) ++per[s];
    CHECK(per["x"] == 25 && per["y"] == 25 && per["z"] == 25);
}

static void error_bus_stops_pipeline()
{
    Pipeline pipe;
    auto& src = pipe.make<CountSource>("src", 0, 100);
    auto& bad = pipe.make<Tag>("thrower", 1, true, 0, 5);
    auto& out = pipe.make<Collect>("out");
    pipe.link(src, bad);
    pipe.link(bad, out);
    pipe.start();
    CHECK(pipe.wait_for(seconds(3)));
    const auto t0 = steady_clock::now();
    pipe.stop();
    CHECK(steady_clock::now() - t0 < seconds(3));
    CHECK(pipe.failed());
    CHECK(pipe.error().find("thrower") != std::string::npos && pipe.error().find("boom") != std::string::npos);
}

static void live_source_drops_instead_of_blocking()
{
    Pipeline pipe;
    auto& src = pipe.make<CountSource>("src", 0, 200);
    // much slower than the source even where the shortest sleep is ~16 ms (Windows timer)
    auto& slow = pipe.make<Collect>("slow", 60000);
    pipe.link(src, slow, QueueOptions(2, DropPolicy::DropOldest));
    pipe.start();
    std::this_thread::sleep_for(milliseconds(300));
    pipe.request_stop();
    CHECK(pipe.wait_for(seconds(3)));
    pipe.stop();
    const ElementStats s = slow.stats();
    CHECK(s.has_input && s.input.dropped > 0);
    CHECK(src.produced.load() > slow.seqs.size());
    CHECK(s.input.pushed == src.produced.load() + 1);              // every frame + the EOS entered the queue
    CHECK(s.input.popped + s.input.dropped == s.input.pushed);     // each one was either processed or evicted
}

static void request_stop_ends_endless_source()
{
    Pipeline pipe;
    auto& src = pipe.make<CountSource>("src", 0, 1000);
    auto& out = pipe.make<Collect>("out");
    pipe.link(src, out);
    pipe.start();
    std::this_thread::sleep_for(milliseconds(100));
    pipe.request_stop();
    CHECK(pipe.wait_for(seconds(2)));
    pipe.stop();
    CHECK(!pipe.failed());
    CHECK(!out.seqs.empty() && out.eos_calls == 1);
}

static void downstream_starts_first()
{
    {
        std::lock_guard<std::mutex> lk(g_order_m);
        g_start_order.clear();
    }
    Pipeline pipe;
    auto& src = pipe.make<CountSource>("S", 3);
    auto& mid = pipe.make<Tag>("M");
    auto& sink = pipe.make<Collect>("K");
    pipe.link(src, mid);
    pipe.link(mid, sink);
    pipe.start();
    CHECK(pipe.wait_for(seconds(2)));
    pipe.stop();
    std::lock_guard<std::mutex> lk(g_order_m);
    auto pos = [](const std::string& n) {
        return std::find(g_start_order.begin(), g_start_order.end(), n) - g_start_order.begin();
    };
    CHECK(pos("K") < pos("M") && pos("M") < pos("S"));
}

static void graph_validation()
{
    {
        Pipeline pipe;
        auto& src = pipe.make<CountSource>("src", 1);
        auto& a = pipe.make<Collect>("a");
        auto& b = pipe.make<Tag>("b");
        pipe.link(src, a, QueueOptions(2, DropPolicy::Block));
        pipe.link(src, b);
        CHECK_THROWS(pipe.link(b, a, QueueOptions(3, DropPolicy::DropOldest)), std::invalid_argument);  // a's input differs
        CHECK_THROWS(pipe.link(b, src), std::invalid_argument);  // into a source
    }
    {
        Pipeline pipe;
        pipe.make<CountSource>("src", 1);
        pipe.make<Collect>("orphan");
        CHECK_THROWS(pipe.start(), std::invalid_argument);  // element without input
    }
    {
        Pipeline pipe;
        auto& src = pipe.make<CountSource>("src", 1);
        auto& a = pipe.make<Tag>("a");
        auto& b = pipe.make<Tag>("b");
        pipe.link(src, a);
        pipe.link(a, b);
        pipe.link(b, a);
        CHECK_THROWS(pipe.start(), std::invalid_argument);  // cycle
    }
    {
        Pipeline pipe;
        auto& src = pipe.make<CountSource>("src", 1);
        auto& f = pipe.make<FailStart>();
        auto& out = pipe.make<Collect>("out");
        pipe.link(src, f);
        pipe.link(f, out);
        bool named = false;
        try {
            pipe.start();
        } catch (const std::runtime_error& e) {
            named = std::string(e.what()).find("failstart") != std::string::npos;
        }
        CHECK(named);
        CHECK(out.stops == 1);  // started before the failure -> stopped again
    }
}

int main()
{
    RUN(fanout_is_zero_copy_and_eos_reaches_all);
    RUN(ordered_workers_keep_order);
    RUN(fan_in_collects_all_branches);
    RUN(error_bus_stops_pipeline);
    RUN(live_source_drops_instead_of_blocking);
    RUN(request_stop_ends_endless_source);
    RUN(downstream_starts_first);
    RUN(graph_validation);
    return report("test_pipeline_flow");
}
