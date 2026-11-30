#pragma once
#include <cstdint>
#include <functional>

#include "gguf.h"

float f16_to_f32(uint16_t h);

// dequantize n elements (one row) of ggml type t into dst; throws for unsupported types
void dequant_row(uint32_t t, const uint8_t *src, float *dst, int64_t n);

// y[r] = dot(W row r, x) for every row of W (W dims = [n_in, n_out]).
// Quantized W uses the fast path (x quantized to Q8, integer dots, threaded) unless ref is set.
void matvec(const GgufTensor &W, const float *x, float *y, bool ref = false);

// thread pool shared by all CPU kernels
void set_threads(int n);
int n_threads();
void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> &fn);  // fn(begin, end)
