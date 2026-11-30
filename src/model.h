#pragma once
#include <vector>

#include "gguf.h"

struct Config {
    int n_layer, n_embd, n_head, n_head_kv, head_dim, n_ff, n_vocab, n_ctx;
    float eps, rope_base;
    bool rope_neox;  // NEOX rotates (i, i+d/2) pairs (qwen2); NORM rotates (2i, 2i+1) pairs (llama)
};

struct Layer {
    const GgufTensor *attn_norm, *wq, *wk, *wv, *wo, *bq, *bk, *bv;  // biases may be null
    const GgufTensor *ffn_norm, *w_gate, *w_up, *w_down;
};

// Llama-family decoder (llama, qwen2). Weights stay in the mmap; KV cache is FP32.
// The constructor parses + validates the weights; other backends (vk.h) reuse that.
struct Model {
    Model(const Gguf &g, int n_ctx);
    const float *forward(int token, int pos);  // CPU forward, returns logits[n_vocab]

    Config c;
    bool ref = false;  // true: FP32 reference matvec (dequantize rows) instead of quantized integer dots
    const GgufTensor *tok_embd, *out_norm, *output;
    std::vector<float> rope_freqs;  // per-pair frequency (includes llama3 rope_freqs factors)
    std::vector<Layer> layers;

private:
    void alloc();  // CPU buffers + KV cache, allocated on the first forward()
    std::vector<float> k_cache, v_cache;  // [layer][pos][n_head_kv*head_dim]
    std::vector<float> x, xn, q, k, v, att, attn_out, gate, up, logits;
};
