#include "tokenizer.h"

#include <locale.h>
#include <wctype.h>
#if __APPLE__
#include <xlocale.h>
#endif
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <stdexcept>

namespace {
std::string utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else if (cp < 0x800) { s += (char)(0xC0 | cp >> 6); s += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { s += (char)(0xE0 | cp >> 12); s += (char)(0x80 | (cp >> 6 & 0x3F)); s += (char)(0x80 | (cp & 0x3F)); }
    else { s += (char)(0xF0 | cp >> 18); s += (char)(0x80 | (cp >> 12 & 0x3F)); s += (char)(0x80 | (cp >> 6 & 0x3F)); s += (char)(0x80 | (cp & 0x3F)); }
    return s;
}

// length of the UTF-8 sequence starting with byte b (1 for invalid lead bytes)
size_t utf8_len(unsigned char b) {
    if (b < 0xC0) return 1;
    if (b < 0xE0) return 2;
    if (b < 0xF0) return 3;
    return b < 0xF8 ? 4 : 1;
}

// codepoints of s plus the byte offset of each (off has one extra entry = s.size())
void utf8_decode(const std::string &s, std::vector<uint32_t> &cps, std::vector<size_t> &off) {
    for (size_t i = 0; i < s.size();) {
        unsigned char b = s[i];
        size_t n = std::min(utf8_len(b), s.size() - i);
        uint32_t cp = n == 1 ? b : (b & (0x7F >> n));
        for (size_t k = 1; k < n; k++) cp = cp << 6 | (s[i + k] & 0x3F);
        cps.push_back(cp);
        off.push_back(i);
        i += n;
    }
    off.push_back(s.size());
}

// ponytail: Unicode classes come from the libc UTF-8 locale tables, not the exact tables HF/llama.cpp use.
// Rare scripts may split differently; ship real Unicode tables if the tokenize check ever disagrees.
locale_t utf8_locale() {
    static locale_t loc = [] {
        locale_t l = newlocale(LC_CTYPE_MASK, "C.UTF-8", (locale_t)0);
        if (!l) l = newlocale(LC_CTYPE_MASK, "en_US.UTF-8", (locale_t)0);
        if (!l) throw std::runtime_error("no UTF-8 locale available");
        return l;
    }();
    return loc;
}
bool is_letter(uint32_t c) { return c < 0x80 ? isalpha((int)c) : iswalpha_l((wint_t)c, utf8_locale()); }
bool is_num(uint32_t c) {
    if (c < 0x80) return c >= '0' && c <= '9';
    return iswdigit_l((wint_t)c, utf8_locale()) || (iswalnum_l((wint_t)c, utf8_locale()) && !iswalpha_l((wint_t)c, utf8_locale()));
}
bool is_space(uint32_t c) { return c < 0x80 ? isspace((int)c) : iswspace_l((wint_t)c, utf8_locale()); }
bool is_nl(uint32_t c) { return c == '\r' || c == '\n'; }
bool is_punct(uint32_t c) { return !is_space(c) && !is_letter(c) && !is_num(c); }
uint32_t lower(uint32_t c) { return c < 0x80 ? (uint32_t)tolower((int)c) : c; }

// Pre-tokenizer for the llama3 / qwen2 regex:
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,K}
// | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> pre_split(const std::string &text, int max_digits) {
    std::vector<uint32_t> c;
    std::vector<size_t> off;
    utf8_decode(text, c, off);
    std::vector<std::string> out;
    size_t n = c.size(), i = 0;
    auto emit = [&](size_t a, size_t b) { out.push_back(text.substr(off[a], off[b] - off[a])); i = b; };
    while (i < n) {
        uint32_t ch = c[i];
        if (ch == '\'' && i + 1 < n) {  // contractions
            uint32_t c1 = lower(c[i + 1]), c2 = i + 2 < n ? lower(c[i + 2]) : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { emit(i, i + 2); continue; }
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) { emit(i, i + 3); continue; }
        }
        size_t j = i;  // [^\r\n\p{L}\p{N}]?\p{L}+
        if (!is_letter(ch) && !is_num(ch) && !is_nl(ch) && i + 1 < n && is_letter(c[i + 1])) j = i + 1;
        if (is_letter(c[j])) {
            size_t k = j;
            while (k < n && is_letter(c[k])) k++;
            emit(i, k);
            continue;
        }
        if (is_num(ch)) {  // \p{N}{1,K}
            size_t k = i;
            while (k < n && is_num(c[k]) && (int)(k - i) < max_digits) k++;
            emit(i, k);
            continue;
        }
        j = (ch == ' ' && i + 1 < n && is_punct(c[i + 1])) ? i + 1 : i;  //  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (is_punct(c[j])) {
            size_t k = j;
            while (k < n && is_punct(c[k])) k++;
            while (k < n && is_nl(c[k])) k++;
            emit(i, k);
            continue;
        }
        if (is_space(ch)) {
            size_t k = i, last_nl = n;
            for (; k < n && is_space(c[k]); k++)
                if (is_nl(c[k])) last_nl = k;
            if (last_nl < n) emit(i, last_nl + 1);  // \s*[\r\n]+
            else if (k == n || k - i == 1) emit(i, k);  // \s+(?!\S) at end, or \s+
            else emit(i, k - 1);  // \s+(?!\S): leave one space for the next word
            continue;
        }
        emit(i, i + 1);
    }
    return out;
}
}  // namespace

Tokenizer::Tokenizer(const Gguf &g) {
    std::string model = g.get_str("tokenizer.ggml.model");
    if (model == "llama") spm_ = true;
    else if (model != "gpt2") throw std::runtime_error("unsupported tokenizer model: " + model);

    std::string pre = g.get_str("tokenizer.ggml.pre", "default");
    if (!spm_) {
        if (pre == "qwen2") max_digits_ = 1;
        else if (pre == "llama-bpe" || pre == "llama3") max_digits_ = 3;
        else fprintf(stderr, "warning: pre-tokenizer '%s' not implemented, using llama3 rules\n", pre.c_str()), max_digits_ = 3;
    }

    auto toks = g.get("tokenizer.ggml.tokens");
    if (!toks || toks->strs.empty()) throw std::runtime_error("model has no vocab");
    vocab_ = toks->strs;
    for (size_t k = 0; k < vocab_.size(); k++) ids_.emplace(vocab_[k], (int)k);
    if (auto s = g.get("tokenizer.ggml.scores")) scores_.assign(s->nums.begin(), s->nums.end());
    if (auto t = g.get("tokenizer.ggml.token_type")) types_.assign(t->nums.begin(), t->nums.end());
    if (auto m = g.get("tokenizer.ggml.merges"))
        for (size_t k = 0; k < m->strs.size(); k++) merge_rank_.emplace(m->strs[k], (int)k);

    for (size_t k = 0; k < types_.size(); k++)
        if (types_[k] == 3 || types_[k] == 4) specials_.push_back(vocab_[k]);  // CONTROL, USER_DEFINED
    std::sort(specials_.begin(), specials_.end(), [](auto &a, auto &b) { return a.size() > b.size(); });

    bos = (int)g.get_int("tokenizer.ggml.bos_token_id", -1);
    eos = (int)g.get_int("tokenizer.ggml.eos_token_id", -1);
    // llama.cpp default when the key is absent: BOS for SentencePiece and llama3 vocabs
    add_bos_default = g.get_int("tokenizer.ggml.add_bos_token", spm_ || pre == "llama-bpe" || pre == "llama3") != 0;

    // GPT-2 byte <-> printable unicode mapping
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        byte_to_uni_[b] = utf8(keep ? b : 256 + extra++);
        uni_to_byte_[byte_to_uni_[b]] = (unsigned char)b;
    }
}

void Tokenizer::encode_bpe(const std::string &text, std::vector<int> &out) const {
    for (const std::string &word : pre_split(text, max_digits_)) {
        std::vector<std::string> sym;
        for (unsigned char b : word) sym.push_back(byte_to_uni_[b]);
        // ponytail: O(n^2) per word, fine for prompts; switch to a heap if long-document prefill is slow
        while (sym.size() > 1) {
            int best = -1;
            size_t at = 0;
            for (size_t k = 0; k + 1 < sym.size(); k++) {
                auto it = merge_rank_.find(sym[k] + " " + sym[k + 1]);
                if (it != merge_rank_.end() && (best < 0 || it->second < best)) best = it->second, at = k;
            }
            if (best < 0) break;
            sym[at] += sym[at + 1];
            sym.erase(sym.begin() + at + 1);
        }
        for (auto &s : sym) {
            auto it = ids_.find(s);
            if (it == ids_.end()) throw std::runtime_error("bpe: symbol not in vocab");
            out.push_back(it->second);
        }
    }
}

void Tokenizer::encode_spm(const std::string &text, std::vector<int> &out) const {
    std::string s;
    for (char ch : text) s += ch == ' ' ? std::string("\xE2\x96\x81") : std::string(1, ch);  // ' ' -> U+2581
    std::vector<std::string> sym;
    for (size_t i = 0; i < s.size();) {
        size_t n = std::min(utf8_len((unsigned char)s[i]), s.size() - i);
        sym.push_back(s.substr(i, n));
        i += n;
    }
    while (sym.size() > 1) {  // merge the adjacent pair whose concatenation scores highest
        float best = 0;
        int at = -1;
        for (size_t k = 0; k + 1 < sym.size(); k++) {
            auto it = ids_.find(sym[k] + sym[k + 1]);
            if (it != ids_.end() && (at < 0 || scores_[it->second] > best)) best = scores_[it->second], at = (int)k;
        }
        if (at < 0) break;
        sym[at] += sym[at + 1];
        sym.erase(sym.begin() + at + 1);
    }
    for (auto &x : sym) {
        auto it = ids_.find(x);
        if (it != ids_.end()) { out.push_back(it->second); continue; }
        for (unsigned char b : x) {  // byte fallback
            char buf[8];
            snprintf(buf, sizeof buf, "<0x%02X>", b);
            auto bt = ids_.find(buf);
            if (bt != ids_.end()) out.push_back(bt->second);
        }
    }
}

std::vector<int> Tokenizer::encode(const std::string &text, bool add_bos) const {
    std::vector<int> out;
    if (add_bos && bos >= 0) out.push_back(bos);
    bool first = true;
    auto plain = [&](const std::string &frag) {
        if (frag.empty()) return;
        if (spm_) encode_spm(first ? " " + frag : frag, out);  // SentencePiece adds a leading space once
        else encode_bpe(frag, out);
        first = false;
    };
    size_t start = 0;
    for (size_t i = 0; i < text.size();) {
        const std::string *hit = nullptr;
        for (auto &sp : specials_)
            if (text.compare(i, sp.size(), sp) == 0) { hit = &sp; break; }
        if (!hit) { i++; continue; }
        plain(text.substr(start, i - start));
        out.push_back(ids_.at(*hit));
        i += hit->size();
        start = i;
    }
    plain(text.substr(start));
    return out;
}

std::string Tokenizer::decode(int id) const {
    if (id < 0 || (size_t)id >= vocab_.size()) return "";
    const std::string &t = vocab_[id];
    if (!types_.empty() && (types_[id] == 3 || types_[id] == 4)) return t;
    if (spm_) {
        if (t.size() == 6 && t.rfind("<0x", 0) == 0) return std::string(1, (char)std::stoi(t.substr(3, 2), nullptr, 16));
        std::string s;
        for (size_t i = 0; i < t.size(); i++) {
            if (t.compare(i, 3, "\xE2\x96\x81") == 0) { s += ' '; i += 2; }
            else s += t[i];
        }
        return s;
    }
    std::string s;
    for (size_t i = 0; i < t.size();) {
        size_t n = std::min(utf8_len((unsigned char)t[i]), t.size() - i);
        auto it = uni_to_byte_.find(t.substr(i, n));
        if (it != uni_to_byte_.end()) s += (char)it->second;
        else s += t.substr(i, n);
        i += n;
    }
    return s;
}
