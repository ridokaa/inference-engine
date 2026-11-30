#include "model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "cpu.h"

namespace {
const float *f32(const GgufTensor *t) { return (const float *)t->data; }

void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float s = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * s * w[i];
}

void add_bias(float *x, const GgufTensor *b) {
    if (!b) return;
    const float *p = f32(b);
    for (int64_t i = 0; i < b->dims[0]; i++) x[i] += p[i];
}

void rope(float *vec, int n_heads, int hd, int pos, const std::vector<float> &freqs, bool neox) {
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + h * hd;
        for (int i = 0; i < hd / 2; i++) {
            float th = pos * freqs[i], c = std::cos(th), s = std::sin(th);
            int a = neox ? i : 2 * i, b = neox ? i + hd / 2 : 2 * i + 1;
            float va = v[a], vb = v[b];
            v[a] = va * c - vb * s;
            v[b] = va * s + vb * c;
        }
    }
}
}  // namespace

Model::Model(const Gguf &g, int n_ctx) {
    std::string arch = g.get_str("general.architecture");
    if (arch != "llama" && arch != "qwen2") throw std::runtime_error("unsupported architecture: " + arch);
    std::string p = arch + ".";
    // shapes are validated here so the kernels can trust them (the file is untrusted input)
    auto req = [&](const std::string &name, int64_t d0, int64_t d1) {
        auto t = g.tensor(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        if (t->dims.size() != 2 || t->dims[0] != d0 || (d1 && t->dims[1] != d1) || !ggml_row_size(t->type, d0))
            throw std::runtime_error("bad shape: " + name);
        return t;
    };
    auto norm = [&](const std::string &name, int64_t d0) {  // norm / bias vectors are read as raw floats
        auto t = g.tensor(name);
        if (t && (t->type != GGML_F32 || t->nelem() != d0)) throw std::runtime_error("bad F32 vector: " + name);
        return t;
    };

    c.n_layer = (int)g.get_int(p + "block_count", 0);
    c.n_embd = (int)g.get_int(p + "embedding_length", 0);
    c.n_head = (int)g.get_int(p + "attention.head_count", 0);
    c.n_head_kv = (int)g.get_int(p + "attention.head_count_kv", c.n_head);
    c.n_ff = (int)g.get_int(p + "feed_forward_length", 0);
    if (c.n_layer <= 0 || c.n_embd <= 0 || c.n_head <= 0 || c.n_head_kv <= 0 || c.n_head % c.n_head_kv)
        throw std::runtime_error("bad hyperparameters");
    c.head_dim = (int)g.get_int(p + "attention.key_length", c.n_embd / c.n_head);
    c.eps = (float)g.get_float(p + "attention.layer_norm_rms_epsilon", 1e-5);
    c.rope_base = (float)g.get_float(p + "rope.freq_base", 10000);
    c.rope_neox = arch == "qwen2";
    c.n_ctx = (int)std::min<int64_t>(n_ctx, g.get_int(p + "context_length", n_ctx));

    tok_embd = req("token_embd.weight", c.n_embd, 0);
    c.n_vocab = (int)tok_embd->dims[1];
    out_norm = norm("output_norm.weight", c.n_embd);
    if (!out_norm) throw std::runtime_error("missing output_norm.weight");
    output = g.tensor("output.weight") ? req("output.weight", c.n_embd, c.n_vocab) : tok_embd;  // else tied

    auto ff = norm("rope_freqs.weight", c.head_dim / 2);  // llama3 long-context frequency factors
    for (int i = 0; i < c.head_dim / 2; i++)
        rope_freqs.push_back((float)(std::pow((double)c.rope_base, -2.0 * i / c.head_dim) / (ff ? f32(ff)[i] : 1.0)));

    int q_dim = c.n_head * c.head_dim, kv_dim = c.n_head_kv * c.head_dim;
    for (int l = 0; l < c.n_layer; l++) {
        std::string b = "blk." + std::to_string(l) + ".";
        Layer L{norm(b + "attn_norm.weight", c.n_embd), req(b + "attn_q.weight", c.n_embd, q_dim),
                req(b + "attn_k.weight", c.n_embd, kv_dim), req(b + "attn_v.weight", c.n_embd, kv_dim),
                req(b + "attn_output.weight", q_dim, c.n_embd), norm(b + "attn_q.bias", q_dim),
                norm(b + "attn_k.bias", kv_dim), norm(b + "attn_v.bias", kv_dim),
                norm(b + "ffn_norm.weight", c.n_embd), req(b + "ffn_gate.weight", c.n_embd, c.n_ff),
                req(b + "ffn_up.weight", c.n_embd, c.n_ff), req(b + "ffn_down.weight", c.n_ff, c.n_embd)};
        if (!L.attn_norm || !L.ffn_norm) throw std::runtime_error("missing norm in " + b);
        layers.push_back(L);
    }
}

void Model::alloc() {
    int q_dim = c.n_head * c.head_dim, kv_dim = c.n_head_kv * c.head_dim;
    k_cache.resize((size_t)c.n_layer * c.n_ctx * kv_dim);
    v_cache.resize(k_cache.size());
    x.resize(c.n_embd);
    xn.resize(std::max(c.n_embd, q_dim));
    q.resize(q_dim);
    k.resize(kv_dim);
    v.resize(kv_dim);
    att.resize((size_t)c.n_head * c.n_ctx);
    attn_out.resize(q_dim);
    gate.resize(c.n_ff);
    up.resize(c.n_ff);
    logits.resize(c.n_vocab);
}

const float *Model::forward(int token, int pos) {
    if (token < 0 || token >= c.n_vocab) throw std::runtime_error("token id out of range");
    if (pos < 0 || pos >= c.n_ctx) throw std::runtime_error("context full");
    if (logits.empty()) alloc();
    int hd = c.head_dim, kv_dim = c.n_head_kv * hd, group = c.n_head / c.n_head_kv;
    float scale = 1.0f / std::sqrt((float)hd);

    dequant_row(tok_embd->type, tok_embd->data + token * ggml_row_size(tok_embd->type, c.n_embd), x.data(), c.n_embd);

    for (int l = 0; l < c.n_layer; l++) {
        const Layer &L = layers[l];
        rmsnorm(xn.data(), x.data(), f32(L.attn_norm), c.n_embd, c.eps);
        matvec(*L.wq, xn.data(), q.data(), ref);
        matvec(*L.wk, xn.data(), k.data(), ref);
        matvec(*L.wv, xn.data(), v.data(), ref);
        add_bias(q.data(), L.bq);
        add_bias(k.data(), L.bk);
        add_bias(v.data(), L.bv);
        rope(q.data(), c.n_head, hd, pos, rope_freqs, c.rope_neox);
        rope(k.data(), c.n_head_kv, hd, pos, rope_freqs, c.rope_neox);

        float *kc = k_cache.data() + (size_t)l * c.n_ctx * kv_dim, *vc = v_cache.data() + (size_t)l * c.n_ctx * kv_dim;
        std::copy(k.begin(), k.end(), kc + (size_t)pos * kv_dim);
        std::copy(v.begin(), v.end(), vc + (size_t)pos * kv_dim);

        parallel_for(c.n_head, [&](int64_t h0, int64_t h1) {
            for (int64_t h = h0; h < h1; h++) {
                const float *qh = q.data() + h * hd;
                float *a = att.data() + h * c.n_ctx;
                int kvo = (int)(h / group) * hd;
                float mx = -INFINITY;
                for (int t = 0; t <= pos; t++) {
                    const float *kt = kc + (size_t)t * kv_dim + kvo;
                    float s = 0;
                    for (int i = 0; i < hd; i++) s += qh[i] * kt[i];
                    a[t] = s * scale;
                    mx = std::max(mx, a[t]);
                }
                float sum = 0;
                for (int t = 0; t <= pos; t++) sum += a[t] = std::exp(a[t] - mx);
                float *o = attn_out.data() + h * hd;
                std::fill(o, o + hd, 0.0f);
                for (int t = 0; t <= pos; t++) {
                    const float *vt = vc + (size_t)t * kv_dim + kvo;
                    float w = a[t] / sum;
                    for (int i = 0; i < hd; i++) o[i] += w * vt[i];
                }
            }
        });
        matvec(*L.wo, attn_out.data(), xn.data(), ref);
        for (int i = 0; i < c.n_embd; i++) x[i] += xn[i];

        rmsnorm(xn.data(), x.data(), f32(L.ffn_norm), c.n_embd, c.eps);
        matvec(*L.w_gate, xn.data(), gate.data(), ref);
        matvec(*L.w_up, xn.data(), up.data(), ref);
        for (int i = 0; i < c.n_ff; i++) gate[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
        matvec(*L.w_down, gate.data(), xn.data(), ref);
        for (int i = 0; i < c.n_embd; i++) x[i] += xn[i];
    }
    rmsnorm(xn.data(), x.data(), f32(out_norm), c.n_embd, c.eps);
    matvec(*output, xn.data(), logits.data(), ref);
    return logits.data();
}
