// dxpipe BoundedQueue: the link between two elements.
//
// Fixed capacity and a policy for when it is full:
//   Block      - the producer waits (back-pressure; files: every frame processed)
//   DropOldest - the oldest waiting item is dropped (live sources: always the newest frame)
//   DropNewest - the new item is dropped
// A "critical" push (EOS) is never dropped and never blocks: it may exceed the
// capacity by design, so end-of-stream always gets through.
// pop() hands out a ticket (0, 1, 2 ... in pop order) that elements with several
// workers use to put their outputs back in order.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <utility>

namespace dxpipe {

enum class DropPolicy { Block, DropOldest, DropNewest };

inline const char* to_string(DropPolicy p) noexcept
{
    switch (p) {
    case DropPolicy::Block:      return "block";
    case DropPolicy::DropOldest: return "drop-oldest";
    case DropPolicy::DropNewest: return "drop-newest";
    }
    return "?";
}

struct QueueOptions {
    size_t capacity = 4;
    DropPolicy policy = DropPolicy::Block;

    QueueOptions() = default;
    QueueOptions(size_t c, DropPolicy p) : capacity(c), policy(p) {}
    bool operator==(const QueueOptions& o) const { return capacity == o.capacity && policy == o.policy; }
    bool operator!=(const QueueOptions& o) const { return !(*this == o); }
};

struct QueueStats {
    uint64_t pushed = 0, popped = 0, dropped = 0;
    size_t capacity = 0, size = 0, peak = 0;
    DropPolicy policy = DropPolicy::Block;
};

enum class PushResult { Pushed, DroppedOldest, DroppedNew, Closed };

template <class T>
class BoundedQueue {
public:
    explicit BoundedQueue(QueueOptions o) : opt_(o)
    {
        if (opt_.capacity == 0) opt_.capacity = 1;
    }
    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;

    const QueueOptions& options() const noexcept { return opt_; }

    PushResult push(T item, bool critical = false)
    {
        PushResult res = PushResult::Pushed;
        {
            std::unique_lock<std::mutex> lk(m_);
            if (closed_) return PushResult::Closed;
            if (!critical && q_.size() >= opt_.capacity) {
                switch (opt_.policy) {
                case DropPolicy::Block:
                    not_full_.wait(lk, [this] { return closed_ || q_.size() < opt_.capacity; });
                    if (closed_) return PushResult::Closed;
                    break;
                case DropPolicy::DropOldest: {
                    auto it = std::find_if(q_.begin(), q_.end(), [](const Entry& e) { return !e.critical; });
                    ++dropped_;
                    if (it == q_.end()) return PushResult::DroppedNew;  // only critical items waiting
                    q_.erase(it);
                    res = PushResult::DroppedOldest;
                    break;
                }
                case DropPolicy::DropNewest:
                    ++dropped_;
                    return PushResult::DroppedNew;
                }
            }
            q_.push_back(Entry{std::move(item), critical});
            ++pushed_;
            peak_ = std::max(peak_, q_.size());
        }
        not_empty_.notify_one();
        return res;
    }

    /// Wait for an item. false = closed and nothing left (or closed with discard).
    bool pop(T& out, uint64_t* ticket = nullptr)
    {
        {
            std::unique_lock<std::mutex> lk(m_);
            not_empty_.wait(lk, [this] { return closed_ || !q_.empty(); });
            if (q_.empty()) return false;
            out = std::move(q_.front().item);
            q_.pop_front();
            if (ticket) *ticket = popped_;
            ++popped_;
        }
        not_full_.notify_one();
        return true;
    }

    /// Refuse new items and wake everybody. discard = also drop what is still waiting.
    void close(bool discard = false)
    {
        std::deque<Entry> dropped;  // destroyed outside the lock
        {
            std::lock_guard<std::mutex> lk(m_);
            closed_ = true;
            if (discard) dropped.swap(q_);
        }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    bool closed() const
    {
        std::lock_guard<std::mutex> lk(m_);
        return closed_;
    }

    QueueStats stats() const
    {
        std::lock_guard<std::mutex> lk(m_);
        QueueStats s;
        s.pushed = pushed_;
        s.popped = popped_;
        s.dropped = dropped_;
        s.capacity = opt_.capacity;
        s.size = q_.size();
        s.peak = peak_;
        s.policy = opt_.policy;
        return s;
    }

private:
    struct Entry {
        T item;
        bool critical;
    };

    QueueOptions opt_;
    mutable std::mutex m_;
    std::condition_variable not_empty_, not_full_;
    std::deque<Entry> q_;
    bool closed_ = false;
    uint64_t pushed_ = 0, popped_ = 0, dropped_ = 0;
    size_t peak_ = 0;
};

}  // namespace dxpipe
