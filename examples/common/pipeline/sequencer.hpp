// dxpipe Sequencer: release items strictly in ticket order (0, 1, 2 ...).
//
// Used where work can finish out of order - an element with several workers, or an
// inference element fed from several threads. Every ticket must be put exactly once;
// put(..., valid = false) marks a ticket that produced nothing (dropped / failed) so
// later tickets are not held back. drain() calls fn under the sequencer's lock, so
// outputs leave in order even when several threads drain at once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace dxpipe {

template <class T>
class Sequencer {
public:
    void put(uint64_t ticket, T item, bool valid = true)
    {
        std::lock_guard<std::mutex> lk(m_);
        if (ticket < next_ || pending_.count(ticket) != 0) throw std::logic_error("Sequencer: ticket put twice");
        pending_.emplace(ticket, Entry{std::move(item), valid});
    }

    template <class F>
    void drain(F&& fn)
    {
        std::lock_guard<std::mutex> lk(m_);
        while (!pending_.empty() && pending_.begin()->first == next_) {
            Entry e = std::move(pending_.begin()->second);
            pending_.erase(pending_.begin());
            ++next_;
            if (e.valid) fn(std::move(e.item));
        }
    }

    uint64_t next() const
    {
        std::lock_guard<std::mutex> lk(m_);
        return next_;
    }
    size_t pending() const
    {
        std::lock_guard<std::mutex> lk(m_);
        return pending_.size();
    }

private:
    struct Entry {
        T item;
        bool valid;
    };
    mutable std::mutex m_;
    std::map<uint64_t, Entry> pending_;
    uint64_t next_ = 0;
};

}  // namespace dxpipe
