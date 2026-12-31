#include "pipeline/element.hpp"

#include "pipeline/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <utility>

namespace dxpipe {

namespace {

// Per worker thread: where emit() collects outputs while an ordered element runs process().
thread_local std::vector<Packet>* tl_collect = nullptr;
thread_local const Element* tl_owner = nullptr;
thread_local uint64_t tl_ticket = 0;

double us_since(Clock::time_point t0)
{
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

}  // namespace

Element::Element(std::string name, int workers, bool ordered)
    : name_(std::move(name)), workers_(workers < 1 ? 1 : workers), ordered_(ordered)
{
    if (name_.empty()) throw std::invalid_argument("Element: name must not be empty");
}

Element::~Element() { join_threads(); }

void Element::set_workers(int n)
{
    if (!threads_.empty()) throw std::logic_error(name_ + ": set_workers() after start");
    workers_ = n < 1 ? 1 : n;
}

uint64_t Element::current_ticket() const noexcept { return tl_owner == this ? tl_ticket : 0; }

void Element::record_latency_us(double us)
{
    std::lock_guard<std::mutex> lk(stats_m_);
    lat_hist_.add(us);
}

void Element::post_error(const std::string& msg)
{
    {
        std::lock_guard<std::mutex> lk(stats_m_);
        ++errors_;
    }
    if (pipeline_) pipeline_->on_error(name_ + ": " + msg);
}

void Element::request_pipeline_stop()
{
    if (pipeline_) pipeline_->request_stop();
}

ElementStats Element::stats() const
{
    ElementStats s;
    s.name = name_;
    s.workers = workers_;
    {
        std::lock_guard<std::mutex> lk(stats_m_);
        s.processed = processed_;
        s.emitted = emitted_;
        s.errors = errors_;
        const double wall = any_out_ ? std::chrono::duration<double>(last_out_ - first_out_).count() : 0.0;
        const uint64_t n = outs_.empty() ? processed_ : emitted_;
        s.fps = (wall > 0 && n > 1) ? static_cast<double>(n - 1) / wall : 0.0;
        s.proc = dxinfer::LatencySummary::from(proc_hist_);
        s.latency = dxinfer::LatencySummary::from(lat_hist_);
    }
    if (in_) {
        s.has_input = true;
        s.input = in_->stats();
    }
    return s;
}

void Element::note_processed(double us)
{
    std::lock_guard<std::mutex> lk(stats_m_);
    ++processed_;
    proc_hist_.add(us);
    if (outs_.empty()) {  // a sink: its rate is what it consumed
        const auto now = Clock::now();
        if (!any_out_) first_out_ = now;
        any_out_ = true;
        last_out_ = now;
    }
}

void Element::count_produced(double produce_us) { note_processed(produce_us); }

void Element::emit(Packet p)
{
    if (tl_collect && tl_owner == this) {
        tl_collect->push_back(std::move(p));
        return;
    }
    forward(std::move(p));
}

void Element::forward(Packet p)
{
    const bool eos = p.is_eos();
    if (!eos && !outs_.empty()) {
        std::lock_guard<std::mutex> lk(stats_m_);
        ++emitted_;
        const auto now = Clock::now();
        if (!any_out_) first_out_ = now;
        any_out_ = true;
        last_out_ = now;
    }
    for (size_t i = 0; i < outs_.size(); ++i) {
        Element* d = outs_[i];
        if (i + 1 == outs_.size()) d->in_->push(std::move(p), eos);
        else d->in_->push(Packet(p), eos);  // fan-out: a copy of the handle, not of the data
    }
}

void Element::start_threads()
{
    if (is_source()) {
        threads_.emplace_back([this] { source_loop(); });
        return;
    }
    for (int i = 0; i < workers_; ++i) threads_.emplace_back([this] { worker_loop(); });
}

void Element::join_threads()
{
    for (auto& t : threads_)
        if (t.joinable()) t.join();
    threads_.clear();
}

void Element::source_loop()
{
    try {
        for (;;) {
            if (stop_requested()) break;
            const auto t0 = Clock::now();
            if (!produce()) break;
            count_produced(us_since(t0));
        }
    } catch (const std::exception& e) {
        post_error(e.what());
    } catch (...) {
        post_error("unknown exception in produce()");
    }
    finish_eos();
}

void Element::worker_loop()
{
    const bool collect = ordered_ && workers_ > 1;
    Packet p;
    uint64_t ticket = 0;
    while (in_->pop(p, &ticket)) {
        if (p.is_eos()) {
            p = Packet();
            handle_eos(ticket);
            continue;
        }
        std::vector<Packet> collected;
        tl_owner = this;
        tl_ticket = ticket;
        tl_collect = collect ? &collected : nullptr;
        const auto t0 = Clock::now();
        try {
            process(std::move(p));
        } catch (const std::exception& e) {
            post_error(e.what());
        } catch (...) {
            post_error("unknown exception in process()");
        }
        tl_collect = nullptr;
        tl_owner = nullptr;
        note_processed(us_since(t0));
        p = Packet();
        if (collect) {
            seq_.put(ticket, std::move(collected));
            seq_.drain([this](std::vector<Packet>&& v) {
                for (Packet& q : v) forward(std::move(q));
            });
        }
        {
            std::lock_guard<std::mutex> lk(eos_m_);
            ++tickets_done_;
        }
        eos_cv_.notify_all();
    }
}

void Element::handle_eos(uint64_t ticket)
{
    if (ordered_ && workers_ > 1) {
        seq_.put(ticket, std::vector<Packet>(), false);
        seq_.drain([this](std::vector<Packet>&& v) {
            for (Packet& q : v) forward(std::move(q));
        });
    }
    {
        std::unique_lock<std::mutex> lk(eos_m_);
        ++eos_seen_;
        if (eos_seen_ < ins_.size()) {  // more upstreams still running
            ++tickets_done_;
            lk.unlock();
            eos_cv_.notify_all();
            return;
        }
        // every ticket before this one is done (all of them were popped before this EOS)
        eos_cv_.wait(lk, [&] { return tickets_done_ >= ticket; });
    }
    finish_eos();
}

void Element::finish_eos()
{
    {
        std::lock_guard<std::mutex> lk(eos_m_);
        if (eos_done_) return;
        eos_done_ = true;
    }
    try {
        on_eos();
    } catch (const std::exception& e) {
        post_error(std::string("on_eos: ") + e.what());
    } catch (...) {
        post_error("on_eos: unknown exception");
    }
    forward(Packet::eos());
    if (in_) in_->close();  // other workers drain nothing more and exit
    if (pipeline_ && outs_.empty()) pipeline_->on_sink_finished();
}

}  // namespace dxpipe
