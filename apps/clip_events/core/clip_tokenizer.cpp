#include "core/clip_tokenizer.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace clipev {

namespace {

constexpr int kMerges = 49152 - 256 - 2;

std::string utf8(int cp)  // code points below 0x800 are enough here
{
    std::string s;
    if (cp < 0x80) s += static_cast<char>(cp);
    else {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return s;
}

bool is_space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
bool is_letter(unsigned char c) { return (c >= 'a' && c <= 'z') || c >= 0x80; }
bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }

/// Length of the contraction ('s 't 're 've 'm 'll 'd) at s[i], or 0.
size_t contraction(const std::string& s, size_t i)
{
    for (const char* c : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})
        if (s.compare(i, std::strlen(c), c) == 0) return std::strlen(c);
    return 0;
}

}  // namespace

ClipTokenizer::ClipTokenizer(const std::string& merges_path)
{
    // printable bytes stand for themselves, the others for U+0100, U+0101 ...
    std::vector<int> order;
    bool printable[256] = {};
    const int ranges[3][2] = {{'!', '~'}, {0xA1, 0xAC}, {0xAE, 0xFF}};
    for (const auto& r : ranges)
        for (int b = r[0]; b <= r[1]; ++b) {
            printable[b] = true;
            byte_symbol_[b] = utf8(b);
            order.push_back(b);
        }
    for (int b = 0, n = 0; b < 256; ++b)
        if (!printable[b]) {
            byte_symbol_[b] = utf8(256 + n++);
            order.push_back(b);
        }

    // vocabulary order: bytes, bytes at a word end, merges, <start>, <end>
    int64_t id = 0;
    for (int b : order) vocab_[byte_symbol_[b]] = id++;
    for (int b : order) vocab_[byte_symbol_[b] + "</w>"] = id++;

    std::ifstream f(merges_path, std::ios::binary);
    if (!f) throw std::runtime_error("tokenizer file not found: " + merges_path);
    std::string line;
    int n = 0;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.compare(0, 9, "#version:") == 0) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) throw std::runtime_error("not a BPE merge list: " + merges_path);
        const std::string a = line.substr(0, sp), b = line.substr(sp + 1);
        ranks_[{a, b}] = n++;
        vocab_[a + b] = id++;
    }
    if (n != kMerges)
        throw std::runtime_error(merges_path + " has " + std::to_string(n) + " merges, CLIP's has " +
                                 std::to_string(kMerges));
    start_ = id++;
    end_ = id;
}

void ClipTokenizer::bpe(const std::string& word, std::vector<int64_t>& out) const
{
    std::vector<std::string> sym;
    for (unsigned char c : word) sym.push_back(byte_symbol_[c]);
    sym.back() += "</w>";
    while (sym.size() > 1) {
        int best = std::numeric_limits<int>::max();
        std::pair<std::string, std::string> pair;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            const auto it = ranks_.find({sym[i], sym[i + 1]});
            if (it != ranks_.end() && it->second < best) {
                best = it->second;
                pair = it->first;
            }
        }
        if (best == std::numeric_limits<int>::max()) break;
        std::vector<std::string> merged;
        for (size_t i = 0; i < sym.size(); ++i) {
            if (i + 1 < sym.size() && sym[i] == pair.first && sym[i + 1] == pair.second) {
                merged.push_back(sym[i] + sym[i + 1]);
                ++i;
            } else {
                merged.push_back(sym[i]);
            }
        }
        sym.swap(merged);
    }
    for (const auto& s : sym) out.push_back(vocab_.at(s));
}

std::vector<int64_t> ClipTokenizer::encode(const std::string& text) const
{
    std::string s = text;
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');

    std::vector<int64_t> ids{start_};
    size_t i = 0;
    const auto at = [&s](size_t k) { return static_cast<unsigned char>(s[k]); };
    while (i < s.size() && ids.size() < static_cast<size_t>(kContext)) {
        if (is_space(at(i))) {
            ++i;
            continue;
        }
        size_t j = i + contraction(s, i);
        if (j == i) {
            if (is_letter(at(i))) {
                while (j < s.size() && is_letter(at(j))) ++j;
            } else if (is_digit(at(i))) {
                j = i + 1;  // digits are separate words
            } else {
                while (j < s.size() && !is_space(at(j)) && !is_letter(at(j)) && !is_digit(at(j))) ++j;
            }
        }
        bpe(s.substr(i, j - i), ids);
        i = j;
    }
    if (ids.size() > static_cast<size_t>(kContext - 1)) ids.resize(static_cast<size_t>(kContext - 1));
    ids.push_back(end_);
    ids.resize(static_cast<size_t>(kContext), 0);
    return ids;
}

}  // namespace clipev
