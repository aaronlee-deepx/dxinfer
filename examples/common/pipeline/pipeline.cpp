#include "pipeline/pipeline.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <map>
#include <stdexcept>

namespace dxpipe {

Pipeline::~Pipeline() { stop(); }

Element& Pipeline::add(std::unique_ptr<Element> e)
{
    if (!e) throw std::invalid_argument("Pipeline::add: null element");
    if (started_) throw std::logic_error("Pipeline::add: pipeline already started");
    for (const auto& x : elements_)
        if (x->name() == e->name()) throw std::invalid_argument("Pipeline::add: duplicate element name '" + e->name() + "'");
    e->pipeline_ = this;
    elements_.push_back(std::move(e));
    return *elements_.back();
}

void Pipeline::link(Element& from, Element& to, QueueOptions opt)
{
    if (started_) throw std::logic_error("Pipeline::link: pipeline already started");
    if (from.pipeline_ != this || to.pipeline_ != this)
        throw std::invalid_argument("Pipeline::link: element not added to this pipeline");
    if (&from == &to) throw std::invalid_argument("Pipeline::link: cannot link '" + from.name() + "' to itself");
    if (to.is_source()) throw std::invalid_argument("Pipeline::link: '" + to.name() + "' is a source (no input)");
    if (!to.in_) {
        to.in_.reset(new BoundedQueue<Packet>(opt));
    } else if (to.in_->options() != opt) {
        throw std::invalid_argument("Pipeline::link: '" + to.name() +
                                    "' already has an input queue with different options (fan-in links must match)");
    }
    from.outs_.push_back(&to);
    to.ins_.push_back(&from);
}

std::vector<Element*> Pipeline::topo_order() const
{
    std::map<const Element*, size_t> indeg;
    for (const auto& e : elements_) indeg[e.get()] = e->ins_.size();
    std::vector<Element*> order, ready;
    for (const auto& e : elements_)
        if (indeg[e.get()] == 0) ready.push_back(e.get());
    while (!ready.empty()) {
        Element* e = ready.front();
        ready.erase(ready.begin());
        order.push_back(e);
        for (Element* d : e->outs_)
            if (--indeg[d] == 0) ready.push_back(d);
    }
    if (order.size() != elements_.size()) throw std::invalid_argument("Pipeline: the links form a cycle");
    return order;
}

void Pipeline::start()
{
    if (started_) throw std::logic_error("Pipeline::start: already started");
    if (elements_.empty()) throw std::invalid_argument("Pipeline::start: no elements");
    size_t sources = 0;
    for (const auto& e : elements_) {
        if (e->is_source()) ++sources;
        else if (e->ins_.empty()) throw std::invalid_argument("Pipeline::start: '" + e->name() + "' has no input link");
    }
    if (sources == 0) throw std::invalid_argument("Pipeline::start: no source element");
    order_ = topo_order();

    sinks_ = 0;
    for (const auto& e : elements_)
        if (e->outs_.empty()) ++sinks_;

    // downstream first: an element may inspect the (already started) elements it feeds
    for (size_t i = order_.size(); i-- > 0;) {
        Element* e = order_[i];
        try {
            e->on_start();
        } catch (const std::exception& ex) {
            for (size_t j = i + 1; j < order_.size(); ++j) {
                try {
                    order_[j]->on_stop();
                } catch (...) {
                }
            }
            throw std::runtime_error(e->name() + ": " + ex.what());
        }
    }
    started_ = true;
    for (Element* e : order_) e->start_threads();
}

bool Pipeline::wait_for(std::chrono::milliseconds timeout)
{
    std::unique_lock<std::mutex> lk(m_);
    return cv_.wait_for(lk, timeout, [this] { return failed_ || (sinks_ > 0 && sinks_done_ >= sinks_); });
}

void Pipeline::wait()
{
    std::unique_lock<std::mutex> lk(m_);
    cv_.wait(lk, [this] { return failed_ || (sinks_ > 0 && sinks_done_ >= sinks_); });
}

void Pipeline::request_stop()
{
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_requested_ = true;
    }
    for (const auto& e : elements_) e->stop_req_ = true;
}

void Pipeline::force_close()
{
    for (const auto& e : elements_) {
        if (e->in_) e->in_->close(true);
        try {
            e->interrupt();
        } catch (...) {
        }
    }
}

void Pipeline::stop(std::chrono::milliseconds grace)
{
    if (!started_ || joined_) return;
    request_stop();
    wait_for(grace);
    force_close();
    for (Element* e : order_) e->join_threads();
    for (Element* e : order_) {
        try {
            e->on_stop();
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[dxpipe] %s: on_stop: %s\n", e->name().c_str(), ex.what());
        } catch (...) {
        }
    }
    joined_ = true;
}

void Pipeline::on_error(const std::string& msg)
{
    bool first = false;
    {
        std::lock_guard<std::mutex> lk(m_);
        if (!failed_) {
            failed_ = true;
            error_ = msg;
            first = true;
        }
    }
    if (!first) return;
    std::fprintf(stderr, "[dxpipe] ERROR %s\n", msg.c_str());
    request_stop();
    force_close();
    cv_.notify_all();
}

void Pipeline::on_sink_finished()
{
    {
        std::lock_guard<std::mutex> lk(m_);
        ++sinks_done_;
    }
    cv_.notify_all();
}

bool Pipeline::failed() const
{
    std::lock_guard<std::mutex> lk(m_);
    return failed_;
}

std::string Pipeline::error() const
{
    std::lock_guard<std::mutex> lk(m_);
    return error_;
}

bool Pipeline::finished() const
{
    std::lock_guard<std::mutex> lk(m_);
    return sinks_ > 0 && sinks_done_ >= sinks_;
}

bool Pipeline::stop_requested() const
{
    std::lock_guard<std::mutex> lk(m_);
    return stop_requested_;
}

void Pipeline::print_stats(std::ostream& os) const
{
    char line[256];
    std::snprintf(line, sizeof(line), "%-14s %3s %9s %9s %8s %20s  %-26s\n", "element", "wrk", "processed", "emitted",
                  "fps", "proc ms mean/p99/max", "input queue cap/peak/drop");
    os << "\n=== pipeline stats ===\n" << line;
    const std::vector<Element*>& order = order_;  // empty before start()
    for (const Element* e : order) {
        const ElementStats s = e->stats();
        char q[64] = "-";
        if (s.has_input)
            std::snprintf(q, sizeof(q), "%zu/%zu/%llu %s", s.input.capacity, s.input.peak,
                          static_cast<unsigned long long>(s.input.dropped), to_string(s.input.policy));
        std::snprintf(line, sizeof(line), "%-14s %3d %9llu %9llu %8.1f %6.2f/%6.2f/%6.2f  %-26s%s\n", s.name.c_str(),
                      s.workers, static_cast<unsigned long long>(s.processed),
                      static_cast<unsigned long long>(s.emitted), s.fps, s.proc.mean / 1000.0, s.proc.p99 / 1000.0,
                      s.proc.max / 1000.0, q, s.errors ? "  ERRORS" : "");
        os << line;
    }
    for (const Element* e : order) e->report(os);
}

}  // namespace dxpipe
