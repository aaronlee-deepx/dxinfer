// dxpipe Pipeline: owns the elements, links them, runs and stops them.
//
//   dxpipe::Pipeline pipe;
//   auto& src  = pipe.make<VideoSource>(...);
//   auto& sink = pipe.make<DisplaySink>(...);
//   pipe.link(src, sink, {2, dxpipe::DropPolicy::DropOldest});
//   pipe.start();                     // on_start (downstream first), then threads
//   while (!pipe.wait_for(1s)) { ... }  // true: every sink saw EOS, or an element failed
//   pipe.stop();                      // graceful EOS drain, then forced close; joins; on_stop
//
// Errors: an exception in any element (or post_error) is recorded once (failed(),
// error() names the element), every queue is closed and every element interrupted,
// so stop() never hangs on a blocked producer.
#pragma once

#include "pipeline/element.hpp"
#include "pipeline/queue.hpp"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace dxpipe {

class Pipeline {
public:
    Pipeline() = default;
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    template <class E, class... A>
    E& make(A&&... args)
    {
        std::unique_ptr<E> e(new E(std::forward<A>(args)...));
        E& ref = *e;
        add(std::move(e));
        return ref;
    }
    Element& add(std::unique_ptr<Element> e);

    /// from -> to. The first link into `to` creates its input queue with `opt`;
    /// later links into the same element (fan-in) must use the same options.
    void link(Element& from, Element& to, QueueOptions opt = QueueOptions());

    void start();
    /// true when every sink has seen EOS, or the pipeline failed.
    bool wait_for(std::chrono::milliseconds timeout);
    void wait();
    /// Graceful: sources stop producing and send EOS, which drains the pipeline. Non-blocking, any thread.
    void request_stop();
    /// request_stop, wait up to `grace` for the drain, force-close the rest, join, on_stop. Idempotent.
    void stop(std::chrono::milliseconds grace = std::chrono::milliseconds(3000));

    bool failed() const;
    std::string error() const;
    bool finished() const;
    bool stop_requested() const;

    const std::vector<std::unique_ptr<Element>>& elements() const noexcept { return elements_; }
    void print_stats(std::ostream& os) const;

private:
    friend class Element;
    void on_error(const std::string& msg);
    void on_sink_finished();
    void force_close();
    std::vector<Element*> topo_order() const;  // throws std::invalid_argument on a cycle

    std::vector<std::unique_ptr<Element>> elements_;
    std::vector<Element*> order_;  // topological, set by start()
    mutable std::mutex m_;
    std::condition_variable cv_;
    bool started_ = false, joined_ = false, failed_ = false, stop_requested_ = false;
    size_t sinks_ = 0, sinks_done_ = 0;
    std::string error_;
};

}  // namespace dxpipe
