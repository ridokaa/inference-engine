#!/usr/bin/env bash
# One-shot build + correctness + speed run for the AMD test laptop. Paste the whole output back.
# usage: tests/bench.sh models/*.gguf
set -u
cd "$(dirname "$0")/.."
echo "== machine"; lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread"
echo "avx2: $(grep -c -m1 ' avx2' /proc/cpuinfo)  avx512f: $(grep -c -m1 ' avx512f' /proc/cpuinfo)"
command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName|deviceType"
echo "== build"; cmake -B build -S . -DCMAKE_BUILD_TYPE=Release | grep -i "vulkan backend"
cmake --build build -j 2>&1 | grep -E "error|warning|Built target" || exit 1
t=$(( $(nproc) / 2 ))
for m in "$@"; do
  echo "== $m"
  for b in cpu vk; do
    ./build/check "$m" 48 "$b" 2>&1 | tail -2 | tr '\n' ' '; echo
    ./build/engine -m "$m" -p "Once upon a time, in a small village," -n 128 --backend "$b" 2>&1 >/dev/null | tail -1
  done
  if command -v llama-bench >/dev/null; then  # llama.cpp built with -DGGML_VULKAN=ON: ngl 0 = CPU, 99 = Vulkan
    llama-bench -m "$m" -p 32 -n 128 -t "$t" -ngl 0,99 2>/dev/null | grep -E "pp|tg"
  fi
done
