#include "cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = h >> 10 & 0x1F, man = h & 0x3FF, bits;
    if (exp == 0) {
        float f = man * (1.0f / 16777216.0f);  // zero or subnormal: man * 2^-24
        return sign ? -f : f;
    }
    if (exp == 31) bits = sign | 0x7F800000 | man << 13;  // inf / nan
    else bits = sign | (exp + 112) << 23 | man << 13;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

namespace {
uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

float fp16(const uint8_t *p) {
#if defined(__F16C__)
    return _cvtsh_ss(rd16(p));
#else
    return f16_to_f32(rd16(p));
#endif
}

// Q4_K packs 8 six-bit (scale, min) pairs into 12 bytes
void scale_min_k4(int j, const uint8_t *q, int &sc, int &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Q6_K value l (0..31) of 32-element group k (0..3) within a 128-element half block, before the -32 offset
int q6_value(const uint8_t *ql, const uint8_t *qh, int k, int l) {
    uint8_t b = ql[l + 32 * (k & 1)];
    return (k < 2 ? b & 0xF : b >> 4) | ((qh[l] >> (2 * k)) & 3) << 4;
}
}  // namespace

void dequant_row(uint32_t t, const uint8_t *src, float *dst, int64_t n) {
    switch (t) {
    case GGML_F32:
        memcpy(dst, src, n * 4);
        return;
    case GGML_F16:
        for (int64_t i = 0; i < n; i++) dst[i] = f16_to_f32(rd16(src + 2 * i));
        return;
    case GGML_BF16:
        for (int64_t i = 0; i < n; i++) {
            uint32_t bits = (uint32_t)rd16(src + 2 * i) << 16;
            memcpy(dst + i, &bits, 4);
        }
        return;
    case GGML_Q8_0:  // block: f16 d, int8 q[32]; x = q*d
        for (int64_t b = 0; b < n / 32; b++, src += 34) {
            float d = f16_to_f32(rd16(src));
            for (int j = 0; j < 32; j++) dst[b * 32 + j] = (int8_t)src[2 + j] * d;
        }
        return;
    case GGML_Q4_0:  // block: f16 d, u8 q[16]; low nibbles = x[0..15], high = x[16..31]; x = (q-8)*d
        for (int64_t b = 0; b < n / 32; b++, src += 18) {
            float d = f16_to_f32(rd16(src));
            for (int j = 0; j < 16; j++) {
                dst[b * 32 + j] = ((src[2 + j] & 0xF) - 8) * d;
                dst[b * 32 + j + 16] = ((src[2 + j] >> 4) - 8) * d;
            }
        }
        return;
    case GGML_Q4_K:  // f16 d, f16 dmin, u8 scales[12], u8 qs[128]; 8 groups of 32: x = d*sc*q - dmin*m
        for (int64_t b = 0; b < n / 256; b++, src += 144) {
            float d = f16_to_f32(rd16(src)), dmin = f16_to_f32(rd16(src + 2));
            const uint8_t *qs = src + 16;
            float *y = dst + b * 256;
            for (int j = 0; j < 4; j++, qs += 32, y += 64) {
                int sc0, m0, sc1, m1;
                scale_min_k4(2 * j, src + 4, sc0, m0);
                scale_min_k4(2 * j + 1, src + 4, sc1, m1);
                for (int l = 0; l < 32; l++) {
                    y[l] = d * sc0 * (qs[l] & 0xF) - dmin * m0;
                    y[l + 32] = d * sc1 * (qs[l] >> 4) - dmin * m1;
                }
            }
        }
        return;
    case GGML_Q6_K:  // u8 ql[128], u8 qh[64], i8 scales[16], f16 d; 16 groups of 16: x = d*sc*(q-32)
        for (int64_t b = 0; b < n / 256; b++, src += 210) {
            float d = f16_to_f32(rd16(src + 208));
            const int8_t *sc = (const int8_t *)(src + 192);
            for (int h = 0; h < 2; h++)
                for (int k = 0; k < 4; k++)
                    for (int l = 0; l < 32; l++)
                        dst[b * 256 + h * 128 + k * 32 + l] =
                            d * sc[h * 8 + 2 * k + l / 16] * (q6_value(src + 64 * h, src + 128 + 32 * h, k, l) - 32);
        }
        return;
    default:
        throw std::runtime_error(std::string("dequant: type not supported yet: ") + ggml_type_name(t));
    }
}

// ---------------------------------------------------------------- thread pool
namespace {
// Spinning workers: wake-up latency matters more than idle CPU (~170 parallel_for calls per token).
// ponytail: workers spin+yield while idle; park them on a condvar if the engine ever idles inside a server.
struct Pool {
    std::vector<std::thread> workers;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> active{0};
    std::atomic<int64_t> next{0};
    std::atomic<bool> quit{false};
    const std::function<void(int64_t, int64_t)> *fn = nullptr;
    int64_t n = 0, chunk = 1;

    void run() {
        for (int64_t b; (b = next.fetch_add(chunk, std::memory_order_relaxed)) < n;) (*fn)(b, std::min(n, b + chunk));
    }
    void worker(uint64_t seen) {  // seen = gen when the pool started, so the first job is never missed
        for (;;) {
            uint64_t g;
            while ((g = gen.load(std::memory_order_acquire)) == seen) {
                if (quit.load(std::memory_order_relaxed)) return;
                std::this_thread::yield();
            }
            seen = g;
            run();
            active.fetch_sub(1, std::memory_order_release);
        }
    }
    void start(int nth) {
        stop();
        quit = false;
        uint64_t g0 = gen.load();
        for (int i = 1; i < nth; i++) workers.emplace_back(&Pool::worker, this, g0);
    }
    void stop() {
        quit = true;
        for (auto &t : workers) t.join();
        workers.clear();
    }
    ~Pool() { stop(); }

    void parallel_for(int64_t count, const std::function<void(int64_t, int64_t)> &f) {
        if (workers.empty() || count < 2) { f(0, count); return; }
        fn = &f;
        n = count;
        chunk = std::max<int64_t>(1, count / ((int64_t)(workers.size() + 1) * 8));
        next.store(0, std::memory_order_relaxed);
        active.store((int)workers.size(), std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        run();
        while (active.load(std::memory_order_acquire) > 0) {}
    }
};

int default_threads() {
    int hc = (int)std::max(1u, std::thread::hardware_concurrency());
#if defined(__x86_64__)
    return std::max(1, hc / 2);  // ponytail: assumes 2-way SMT (every Zen); read the topology if a non-SMT x86 shows up
#else
    return hc;
#endif
}

int g_threads = 0;
Pool &pool() {
    static Pool p;
    if (!g_threads) {
        g_threads = default_threads();
        p.start(g_threads);
    }
    return p;
}
}  // namespace

void set_threads(int n) {
    g_threads = std::max(1, n);
    pool().start(g_threads);
}
int n_threads() { pool(); return g_threads; }
void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> &fn) { pool().parallel_for(n, fn); }

// ---------------------------------------------------------------- quantized dot products
namespace {
// activations quantized per 32 elements; sum = Σq (for the min term of Q4_K)
struct BlockQ8 {
    float d;
    int32_t sum;
    int8_t q[32];
};

void quantize_q8(const float *x, int64_t n, BlockQ8 *out) {
    for (int64_t b = 0; b < n / 32; b++, x += 32) {
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(x[j]));
        float d = amax / 127, id = d ? 1 / d : 0;
        int sum = 0;
        for (int j = 0; j < 32; j++) sum += out[b].q[j] = (int8_t)std::lround(x[j] * id);
        out[b].d = d;
        out[b].sum = sum;
    }
}

typedef float (*DotFn)(const uint8_t *w, const BlockQ8 *a, int64_t n);

#if defined(__AVX2__)
float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
// signed int8 · signed int8 over 32 lanes -> 8 int32 (lane j covers elements 4j..4j+3)
__m256i dot_i8(__m256i w, __m256i a) {
    __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(a, w));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}
// unsigned int8 (w) · signed int8 (a)
__m256i dot_u8i8(__m256i w, __m256i a) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, a), _mm256_set1_epi16(1));
}
__m256i load(const void *p) { return _mm256_loadu_si256((const __m256i *)p); }

float dot_q8_0(const uint8_t *w, const BlockQ8 *a, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < n / 32; b++, w += 34)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp16(w) * a[b].d), _mm256_cvtepi32_ps(dot_i8(load(w + 2), load(a[b].q))), acc);
    return hsum(acc);
}

float dot_q4_0(const uint8_t *w, const BlockQ8 *a, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0xF), eight = _mm256_set1_epi8(8);
    for (int64_t b = 0; b < n / 32; b++, w += 18) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(w + 2));
        __m256i q = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m4), eight);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp16(w) * a[b].d), _mm256_cvtepi32_ps(dot_i8(q, load(a[b].q))), acc);
    }
    return hsum(acc);
}

float dot_q4_k(const uint8_t *w, const BlockQ8 *a, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0xF);
    float mins = 0;
    for (int64_t b = 0; b < n / 256; b++, w += 144, a += 8) {
        float d = fp16(w), dmin = fp16(w + 2);
        for (int j = 0; j < 4; j++) {
            int sc0, m0, sc1, m1;
            scale_min_k4(2 * j, w + 4, sc0, m0);
            scale_min_k4(2 * j + 1, w + 4, sc1, m1);
            __m256i q = load(w + 16 + 32 * j);
            const BlockQ8 &a0 = a[2 * j], &a1 = a[2 * j + 1];
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc0 * a0.d),
                                  _mm256_cvtepi32_ps(dot_u8i8(_mm256_and_si256(q, m4), load(a0.q))), acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * sc1 * a1.d),
                                  _mm256_cvtepi32_ps(dot_u8i8(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), load(a1.q))), acc);
            mins += dmin * (m0 * a0.d * a0.sum + m1 * a1.d * a1.sum);
        }
    }
    return hsum(acc) - mins;
}

float dot_q6_k(const uint8_t *w, const BlockQ8 *a, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0xF), m3 = _mm256_set1_epi8(3), off = _mm256_set1_epi8(32);
    for (int64_t b = 0; b < n / 256; b++, w += 210) {
        float d = fp16(w + 208);
        const int8_t *sc = (const int8_t *)(w + 192);
        for (int h = 0; h < 2; h++, a += 4) {
            __m256i ql0 = load(w + 64 * h), ql1 = load(w + 64 * h + 32), qh = load(w + 128 + 32 * h);
            __m256i q[4] = {
                _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)),
                _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4)),
            };
            for (int k = 0; k < 4; k++) {
                const int8_t *s = sc + 8 * h + 2 * k;  // one scale per 16 elements = 4 int32 lanes
                __m256i p = dot_i8(_mm256_sub_epi8(q[k], off), load(a[k].q));
                p = _mm256_mullo_epi32(p, _mm256_setr_epi32(s[0], s[0], s[0], s[0], s[1], s[1], s[1], s[1]));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d * a[k].d), _mm256_cvtepi32_ps(p), acc);
            }
        }
    }
    return hsum(acc);
}
#else
// portable scalar versions (same integer math as the AVX2 path)
float dot_q8_0(const uint8_t *w, const BlockQ8 *a, int64_t n) {
    float s = 0;
    for (int64_t b = 0; b < n / 32; b++, w += 34) {
        int isum = 0;
        for (int j = 0; j < 32; j++) isum += (int8_t)w[2 + j] * a[b].q[j];
        s += fp16(w) * a[b].d * isum;
    }
    return s;
}

float dot_q4_0(const uint8_t *w, const BlockQ8 *a, int64_t n) {
    float s = 0;
    for (int64_t b = 0; b < n / 32; b++, w += 18) {
        int isum = 0;
        for (int j = 0; j < 16; j++) isum += ((w[2 + j] & 0xF) - 8) * a[b].q[j] + ((w[2 + j] >> 4) - 8) * a[b].q[j + 16];
        s += fp16(w) * a[b].d * isum;
    }
    return s;
}

float dot_q4_k(const uint8_t *w, const BlockQ8 *a, int64_t n) {
    float s = 0;
    for (int64_t b = 0; b < n / 256; b++, w += 144, a += 8) {
        float d = fp16(w), dmin = fp16(w + 2);
        for (int j = 0; j < 4; j++) {
            int sc0, m0, sc1, m1, i0 = 0, i1 = 0;
            scale_min_k4(2 * j, w + 4, sc0, m0);
            scale_min_k4(2 * j + 1, w + 4, sc1, m1);
            const uint8_t *qs = w + 16 + 32 * j;
            const BlockQ8 &a0 = a[2 * j], &a1 = a[2 * j + 1];
            for (int l = 0; l < 32; l++) i0 += (qs[l] & 0xF) * a0.q[l], i1 += (qs[l] >> 4) * a1.q[l];
            s += d * (sc0 * a0.d * i0 + sc1 * a1.d * i1) - dmin * (m0 * a0.d * a0.sum + m1 * a1.d * a1.sum);
        }
    }
    return s;
}

float dot_q6_k(const uint8_t *w, const BlockQ8 *a, int64_t n) {
    float s = 0;
    for (int64_t b = 0; b < n / 256; b++, w += 210) {
        float d = fp16(w + 208);
        const int8_t *sc = (const int8_t *)(w + 192);
        for (int h = 0; h < 2; h++, a += 4)
            for (int k = 0; k < 4; k++) {
                int i[2] = {0, 0};
                for (int l = 0; l < 32; l++) i[l / 16] += (q6_value(w + 64 * h, w + 128 + 32 * h, k, l) - 32) * a[k].q[l];
                s += d * a[k].d * (sc[8 * h + 2 * k] * i[0] + sc[8 * h + 2 * k + 1] * i[1]);
            }
    }
    return s;
}
#endif

DotFn dot_fn(uint32_t t) {
    switch (t) {
    case GGML_Q8_0: return dot_q8_0;
    case GGML_Q4_0: return dot_q4_0;
    case GGML_Q4_K: return dot_q4_k;
    case GGML_Q6_K: return dot_q6_k;
    default: return nullptr;
    }
}
}  // namespace

void matvec(const GgufTensor &W, const float *x, float *y, bool ref) {
    int64_t n_in = W.dims[0], n_out = W.nelem() / n_in;
    size_t row_bytes = ggml_row_size(W.type, n_in);
    DotFn dot = dot_fn(W.type);
    if (ref || !dot) {  // reference: dequantize each row to FP32, then dot
        parallel_for(n_out, [&](int64_t r0, int64_t r1) {
            static thread_local std::vector<float> row;
            row.resize(n_in);
            for (int64_t r = r0; r < r1; r++) {
                dequant_row(W.type, W.data + r * row_bytes, row.data(), n_in);
                float s = 0;
                for (int64_t i = 0; i < n_in; i++) s += row[i] * x[i];
                y[r] = s;
            }
        });
        return;
    }
    static std::vector<BlockQ8> qa;  // matvec is only called from the main thread
    qa.resize(n_in / 32);
    quantize_q8(x, n_in, qa.data());
    parallel_for(n_out, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) y[r] = dot(W.data + r * row_bytes, qa.data(), n_in);
    });
}
