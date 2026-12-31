// dxpipe Element: one stage of a pipeline, with its own thread(s).
//
// An element has one input queue (created by Pipeline::link, shared by every
// upstream link = fan-in) and any number of downstream elements (fan-out: emit()
// pushes the same Packet handle to each of them - a reference-count bump, no copy).
//
//   class MyFilter : public dxpipe::Element {
//   public:
//       MyFilter() : Element("my_filter") {}
//   protected:
//       void process(dxpipe::Packet&& p) override { /* work */ emit(std::move(p)); }
//   };
//
// Threads: `workers` threads run process() concurrently. With ordered = true (default)
// their outputs leave in input order (pop tickets + Sequencer). An element may also
// emit() from a thread of its own (e.g. a completion callback); such emits go straight out.
//
// Lifecycle (driven by Pipeline): on_start() in reverse topological order (downstream
// first, so an element can inspect already-started downstream elements) -> threads ->
// process()... -> on_eos() once every upstream sent EOS and every packet before it is
// done -> EOS forwarded -> on_stop() after the threads have been joined.
#pragma once

#include "pipeline/packet.hpp"
#include "pipeline/queue.hpp"
#include "pipeline/sequencer.hpp"

#include <dxinfer/stats.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <thread>
#include <vector>

namespace dxpipe {

class Pipeline;

struct ElementStats {
    std::string name;
    int workers = 1;
    uint64_t processed = 0;  ///< process() calls (sources: packets produced)
    uint64_t emitted = 0;    ///< packets sent downstream (EOS not counted)
    uint64_t errors = 0;     ///< process() calls that threw
    double fps = 0;          ///< emitted (sinks: processed) per second, first -> last
    dxinfer::LatencySummary proc;     ///< process() / produce() time, us
    dxinfer::LatencySummary latency;  ///< element-specific (record_latency_us), us
    bool has_input = false;
    QueueStats input;
};

/// Elements that feed a network tell upstream preprocessing what input they need.
struct InputSpecProvider {
    virtual ~InputSpecProvider() = default;
    virtual InputSpec input_spec() const = 0;  ///< valid after on_start()
};

class Element {
public:
    explicit Element(std::string name, int workers = 1, bool ordered = true);
    virtual ~Element();
    Element(const Element&) = delete;
    Element& operator=(const Element&) = delete;

    const std::string& name() const noexcept { return name_; }
    int workers() const noexcept { return workers_; }
    virtual bool is_source() const noexcept { return false; }
    ElementStats stats() const;
    /// Extra lines for Pipeline::print_stats (element-specific counters).
    virtual void report(std::ostream&) const {}

    const std::vector<Element*>& downstream() const noexcept { return outs_; }
    const std::vector<Element*>& upstream() const noexcept { return ins_; }

protected:
    virtual void on_start() {}
    virtual void process(Packet&& p) = 0;
    virtual void on_eos() {}
    /// Forced stop: unblock anything this element may be waiting on (pools, devices).
    virtual void interrupt() {}
    virtual void on_stop() {}

    /// Send downstream (to every linked element). Thread-safe.
    void emit(Packet p);
    bool stop_requested() const noexcept { return stop_req_.load(); }
    /// Report a fatal error: the pipeline stops. The message is prefixed with the element name.
    void post_error(const std::string& msg);
    void request_pipeline_stop();
    /// Pop ticket of the packet being processed on this worker thread.
    uint64_t current_ticket() const noexcept;
    void record_latency_us(double us);
    /// Change the worker count; only before the pipeline starts.
    void set_workers(int n);

    /// Packets produced by a source (counted as processed).
    void count_produced(double produce_us);

private:
    friend class Pipeline;
    friend class SourceElement;

    virtual bool produce() { return false; }  // SourceElement only

    void start_threads();
    void join_threads();
    void worker_loop();
    void source_loop();
    void handle_eos(uint64_t ticket);
    void finish_eos();
    void forward(Packet p);
    void note_processed(double us);

    std::string name_;
    int workers_;
    bool ordered_;
    Pipeline* pipeline_ = nullptr;
    std::unique_ptr<BoundedQueue<Packet>> in_;
    std::vector<Element*> outs_, ins_;
    std::vector<std::thread> threads_;
    std::atomic<bool> stop_req_{false};

    // EOS bookkeeping
    std::mutex eos_m_;
    std::condition_variable eos_cv_;
    size_t eos_seen_ = 0;
    uint64_t tickets_done_ = 0;
    bool eos_done_ = false;

    // ordered multi-worker output
    Sequencer<std::vector<Packet>> seq_;

    // statistics
    mutable std::mutex stats_m_;
    uint64_t processed_ = 0, emitted_ = 0, errors_ = 0;
    bool any_out_ = false;
    Clock::time_point first_out_, last_out_;
    dxinfer::LatencyHistogram proc_hist_, lat_hist_;
};

/// An element without input: override produce(), which makes one packet and emit()s
/// it, and returns false at end of stream. The pipeline sends EOS afterwards.
class SourceElement : public Element {
public:
    explicit SourceElement(std::string name) : Element(std::move(name), 1, true) {}
    bool is_source() const noexcept final { return true; }

protected:
    bool produce() override = 0;

private:
    void process(Packet&&) final {}
};

}  // namespace dxpipe
