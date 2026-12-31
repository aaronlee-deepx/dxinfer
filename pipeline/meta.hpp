// dxpipe MetaList: typed, immutable metadata attached to a Packet.
//
// Each entry is a std::shared_ptr<const T>, one per type T. Copying a MetaList
// copies the pointers, so a branch can add or replace its own metadata without
// affecting other branches, and nobody needs a lock to read a published value.
// Keys are per-type addresses (no RTTI needed).
#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace dxpipe {

class MetaList {
public:
    template <class T>
    void set(std::shared_ptr<const T> value)
    {
        const void* k = key<T>();
        for (auto& e : items_) {
            if (e.first == k) {
                e.second = std::move(value);
                return;
            }
        }
        items_.emplace_back(k, std::shared_ptr<const void>(std::move(value)));
    }

    template <class T>
    const T* get() const
    {
        const void* k = key<T>();
        for (const auto& e : items_)
            if (e.first == k) return static_cast<const T*>(e.second.get());
        return nullptr;
    }

    template <class T>
    std::shared_ptr<const T> get_shared() const
    {
        const void* k = key<T>();
        for (const auto& e : items_)
            if (e.first == k) return std::static_pointer_cast<const T>(e.second);
        return nullptr;
    }

    template <class T>
    void erase()
    {
        const void* k = key<T>();
        for (size_t i = 0; i < items_.size(); ++i) {
            if (items_[i].first == k) {
                items_.erase(items_.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
    }

    size_t size() const noexcept { return items_.size(); }
    void clear() noexcept { items_.clear(); }

private:
    template <class T>
    static const void* key()
    {
        static const char k = 0;  // one address per T in the program
        return &k;
    }

    std::vector<std::pair<const void*, std::shared_ptr<const void>>> items_;
};

}  // namespace dxpipe
