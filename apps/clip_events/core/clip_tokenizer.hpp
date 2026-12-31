// CLIP's byte-level BPE tokenizer (the one all open_clip ViT-B/32 text encoders use).
//
// Needs only the merge list (clip-bpe-merges.txt, written by tools/export_text_encoder.py):
// the vocabulary is derived from it. ASCII text gives exactly the ids of the Python tokenizer.
// Other scripts are encoded byte by byte like the original, except that every non-ASCII
// character counts as a letter and is not lower-cased. The model is trained on English.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace clipev {

class ClipTokenizer {
public:
    static constexpr int kContext = 77;

    /// Throws std::runtime_error if the file is missing or is not CLIP's merge list.
    explicit ClipTokenizer(const std::string& merges_path);

    /// kContext ids: <start> tokens <end>, zero padded. Long text is cut and still ends with <end>.
    std::vector<int64_t> encode(const std::string& text) const;

private:
    void bpe(const std::string& word, std::vector<int64_t>& out) const;

    std::string byte_symbol_[256];
    std::unordered_map<std::string, int64_t> vocab_;
    std::map<std::pair<std::string, std::string>, int> ranks_;
    int64_t start_ = 0, end_ = 0;
};

}  // namespace clipev
