#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>

#include "cpu.h"
#include "gguf.h"
#include "model.h"
#include "tokenizer.h"
#ifdef ENGINE_VULKAN
#include "vk.h"
#endif

static void usage() {
    fprintf(stderr,
            "usage: engine -m model.gguf [-p PROMPT] [-n N] [-c CTX] [--info] [--tokenize TEXT]\n"
            "  -p PROMPT        generate greedily from PROMPT (prints prompt + completion)\n"
            "  -n N             max new tokens (default 32)\n"
            "  -c CTX           context size (default 4096)\n"
            "  -t N             threads (default: physical cores)\n"
            "  --backend B      cpu (default) or vk (Vulkan; ENGINE_VK_DEVICE=<index> picks the GPU)\n"
            "  --ref            use the slow FP32 reference kernels\n"
            "  --info           print metadata and tensor list\n"
            "  --tokenize TEXT  print token ids (same format as llama-tokenize --ids)\n");
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void generate(const Gguf &g, const std::string &prompt, int n_new, int n_ctx, bool ref, const std::string &backend) {
    Tokenizer tok(g);
    Model m(g, n_ctx);
    m.ref = ref;
    std::function<const float *(int, int)> forward = [&](int t, int p) { return m.forward(t, p); };
#ifdef ENGINE_VULKAN
    std::unique_ptr<VkModel> vk;
#endif
    if (backend == "vk") {
#ifdef ENGINE_VULKAN
        vk = std::make_unique<VkModel>(m);
        forward = [&](int t, int p) { return vk->forward(t, p); };
#else
        throw std::runtime_error("built without Vulkan");
#endif
    } else if (backend != "cpu") {
        throw std::runtime_error("unknown backend " + backend);
    }
    auto ids = tok.encode(prompt, tok.add_bos_default);
    if (ids.empty()) throw std::runtime_error("empty prompt");
    if ((int)ids.size() + n_new > m.c.n_ctx) throw std::runtime_error("prompt + -n exceeds context");
    fputs(prompt.c_str(), stdout);
    fflush(stdout);

    double t0 = now();
    const float *logits = nullptr;
    int pos = 0;
    for (int id : ids) logits = forward(id, pos++);  // ponytail: token-at-a-time prefill, batched GEMM comes in M4
    double t1 = now();

    int n_gen = 0;
    for (; n_gen < n_new; n_gen++) {
        int next = (int)(std::max_element(logits, logits + m.c.n_vocab) - logits);  // greedy
        if (next == tok.eos) break;
        fputs(tok.decode(next).c_str(), stdout);
        fflush(stdout);
        if (n_gen + 1 < n_new) logits = forward(next, pos++);
    }
    double t2 = now();
    printf("\n");
    fflush(stdout);
    fprintf(stderr, "%s, threads: %d%s | prefill: %zu tok, %.2f tok/s | decode: %d tok, %.2f tok/s\n", backend.c_str(),
            n_threads(), ref ? " (ref)" : "", ids.size(),
            ids.size() / (t1 - t0), n_gen, n_gen > 1 ? (n_gen - 1) / (t2 - t1) : 0.0);
}

static void print_info(const Gguf &g) {
    printf("GGUF v%u, %zu tensors, %zu kv\n", g.version, g.tensors.size(), g.kv.size());
    for (auto &[k, v] : g.kv) {
        if (v.type == 9) printf("  %-40s [%zu items]\n", k.c_str(), v.strs.size() + v.nums.size());
        else if (v.type == 8) printf("  %-40s %s\n", k.c_str(), v.s.substr(0, 80).c_str());
        else if (v.type == 6 || v.type == 12) printf("  %-40s %g\n", k.c_str(), v.f);
        else printf("  %-40s %lld\n", k.c_str(), (long long)v.i);
    }
    for (auto &t : g.tensors) {
        printf("  %-32s %-5s [", t.name.c_str(), ggml_type_name(t.type));
        for (size_t d = 0; d < t.dims.size(); d++) printf("%s%lld", d ? ", " : "", (long long)t.dims[d]);
        printf("]\n");
    }
}

int main(int argc, char **argv) {
    std::string model, text, prompt, backend = "cpu";
    bool info = false, tokenize = false, gen = false, ref = false;
    int n_new = 32, n_ctx = 4096;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) gen = true, prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_new = std::max(1, atoi(argv[++i]));
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) n_ctx = std::max(16, atoi(argv[++i]));
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) set_threads(atoi(argv[++i]));
        else if (!strcmp(argv[i], "--ref")) ref = true;
        else if (!strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
        else if (!strcmp(argv[i], "--info")) info = true;
        else if (!strcmp(argv[i], "--tokenize") && i + 1 < argc) tokenize = true, text = argv[++i];
        else { usage(); return 1; }
    }
    if (model.empty()) { usage(); return 1; }
    try {
        Gguf g(model);
        if (info) print_info(g);
        if (tokenize) {
            Tokenizer tok(g);
            auto ids = tok.encode(text, tok.add_bos_default);
            printf("[");
            for (size_t k = 0; k < ids.size(); k++) printf("%s%d", k ? ", " : "", ids[k]);
            printf("]\n");
        }
        if (gen) generate(g, prompt, n_new, n_ctx, ref, backend);
    } catch (const std::exception &e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
