// Compares a backend's logits against the FP32 CPU reference, teacher-forced over a fixed text.
// usage: check model.gguf [n_tokens] [cpu|vk]
// Fails if the argmax disagrees where the reference's top-2 margin is clear (> 0.5),
// or the relative RMS error of the logits exceeds 5%.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "model.h"
#include "tokenizer.h"
#ifdef ENGINE_VULKAN
#include "vk.h"
#endif

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: check model.gguf [n_tokens] [cpu|vk]\n"); return 2; }
    int n = argc > 2 ? atoi(argv[2]) : 48;
    std::string backend = argc > 3 ? argv[3] : "cpu";
    const char *text =
        "The quick brown fox jumps over the lazy dog. In 1969, Apollo 11 landed on the Moon, and Neil Armstrong "
        "said: \"That's one small step for man.\" def add(a, b):\n    return a + b\n# Indonesia: Selamat pagi, "
        "apa kabar? Kami sedang membangun inference engine untuk AMD.";
    try {
        Gguf g(argv[1]);
        Tokenizer tok(g);
        Model ref(g, n + 8), fast(g, n + 8);
        ref.ref = true;
        std::function<const float *(int, int)> forward = [&](int t, int p) { return fast.forward(t, p); };
#ifdef ENGINE_VULKAN
        std::unique_ptr<VkModel> vk;
        if (backend == "vk") {
            vk = std::make_unique<VkModel>(fast);
            forward = [&](int t, int p) { return vk->forward(t, p); };
        }
#endif
        if (backend != "cpu" && backend != "vk") throw std::runtime_error("unknown backend " + backend);
        printf("backend %s\n", backend.c_str());
        auto ids = tok.encode(text, tok.add_bos_default);
        if ((int)ids.size() > n) ids.resize(n);

        int agree = 0, bad = 0;
        double err2 = 0, ref2 = 0, maxdiff = 0;
        for (size_t p = 0; p < ids.size(); p++) {
            const float *lr = ref.forward(ids[p], (int)p), *lf = forward(ids[p], (int)p);
            int V = ref.c.n_vocab;
            int ar = (int)(std::max_element(lr, lr + V) - lr), af = (int)(std::max_element(lf, lf + V) - lf);
            float second = -INFINITY;
            for (int i = 0; i < V; i++) {
                if (i != ar) second = std::max(second, lr[i]);
                double d = lf[i] - lr[i];
                err2 += d * d;
                ref2 += (double)lr[i] * lr[i];
                maxdiff = std::max(maxdiff, std::fabs(d));
            }
            if (ar == af) agree++;
            else if (lr[ar] - second > 0.5f) {
                bad++;
                printf("  pos %zu: ref argmax %d (margin %.3f), fast argmax %d\n", p, ar, lr[ar] - second, af);
            }
        }
        double rel = std::sqrt(err2 / ref2);
        printf("%zu positions: top-1 agree %d/%zu, clear mismatches %d, max |diff| %.4f, rel RMS err %.4f%%\n",
               ids.size(), agree, ids.size(), bad, maxdiff, 100 * rel);
        bool ok = bad == 0 && rel < 0.05;
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception &e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
