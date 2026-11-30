#pragma once
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.h"

// Supports tokenizer.ggml.model "gpt2" (byte-level BPE: Llama 3, Qwen2) and "llama" (SentencePiece: Llama 2, Mistral)
struct Tokenizer {
    explicit Tokenizer(const Gguf &g);

    std::vector<int> encode(const std::string &text, bool add_bos) const;
    std::string decode(int id) const;  // bytes of one token (may be a partial UTF-8 sequence)

    int bos = -1, eos = -1;
    bool add_bos_default = false;
    size_t vocab_size() const { return vocab_.size(); }

private:
    bool spm_ = false;
    int max_digits_ = 1;  // \p{N}{1,k} in the pre-tokenizer: 1 for qwen2, 3 for llama3
    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::vector<int> types_;
    std::unordered_map<std::string, int> ids_;
    std::unordered_map<std::string, int> merge_rank_;  // "a b" -> rank
    std::vector<std::string> specials_;  // control / user-defined tokens, longest first
    std::string byte_to_uni_[256];
    std::map<std::string, unsigned char> uni_to_byte_;

    void encode_bpe(const std::string &text, std::vector<int> &out) const;
    void encode_spm(const std::string &text, std::vector<int> &out) const;
};
