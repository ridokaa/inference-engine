# Inference Engine (AMD)

LLM inference engine in C++20 tuned for AMD: Zen CPUs (AVX2) and Radeon GPUs via Vulkan compute.
Runs Llama-family models (Llama 3.x, Qwen2.x, Mistral) from quantized GGUF files.

Status: M0–M3 done (GGUF + tokenizer, CPU reference, AVX2 CPU, Vulkan backend). M4 (AMD-specific GPU tuning) is next.

## Setup (Debian 13 / Ubuntu)

```sh
sudo apt install build-essential cmake git libvulkan-dev glslc mesa-vulkan-drivers vulkan-tools
vulkaninfo --summary          # should list the AMD GPU (RADV)

git clone https://github.com/ridokaa/inference-engine.git
cd inference-engine
cmake -B build -S . && cmake --build build -j   # look for "Vulkan backend: ON"
```

## Test models

```sh
mkdir -p models && cd models
curl -LO https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf
curl -LO https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf
curl -LO https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf
curl -LO https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf
cd ..
```

## Usage

```sh
./build/engine -m models/qwen2.5-0.5b-instruct-q8_0.gguf -p "The capital of France is" -n 64 --backend vk
```

| flag | meaning |
|---|---|
| `--backend cpu\|vk` | CPU (default) or Vulkan GPU; `ENGINE_VK_DEVICE=<n>` picks the GPU |
| `-n N` / `-c CTX` / `-t N` | new tokens / context size / CPU threads |
| `--ref` | slow FP32 reference kernels (correctness baseline) |
| `--info`, `--tokenize TEXT` | dump GGUF metadata / token ids |

## Benchmark + correctness (paste the output back)

Optional comparison against llama.cpp:

```sh
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -B ~/llama.cpp/build -S ~/llama.cpp -DGGML_VULKAN=ON && cmake --build ~/llama.cpp/build -j
export PATH=$HOME/llama.cpp/build/bin:$PATH
```

Then:

```sh
tests/bench.sh models/*.gguf
```

Other checks: `./build/check model.gguf 48 cpu|vk` compares logits against the FP32 reference;
`tests/tokenize_check.sh` and `tests/generate_check.sh` compare against llama.cpp.

## Layout

- `src/gguf.*` — mmap GGUF parser
- `src/tokenizer.*` — byte-level BPE (Llama 3, Qwen2) + SentencePiece
- `src/model.*` — Llama/Qwen2 forward pass (CPU), weight validation
- `src/cpu.*` — dequant, AVX2 quantized dot products, thread pool
- `src/vk.*`, `shaders/*.comp` — Vulkan backend
- `tests/` — correctness checks and benchmark script
