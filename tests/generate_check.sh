#!/usr/bin/env bash
# Greedy generation vs llama.cpp (llama-simple). Our CPU reference is FP32, so it should match llama.cpp's
# GPU backend (-ngl 99); llama.cpp CPU quantizes activations to Q8 and can flip near-tie tokens.
# A FAIL many tokens in can still be a near-tie (top-2 logits within ~0.05): check the logit margin at the
# divergence point before calling it a bug. An early FAIL or garbage text is a real bug.
# usage: tests/generate_check.sh model.gguf [engine-binary] [n_tokens]
set -u
model=${1:?model.gguf}
engine=${2:-./build/engine}
n=${3:-32}
prompts=(
  "The capital of France is"
  "Once upon a time, in a small village,"
  "def fibonacci(n):"
  "The three laws of thermodynamics are"
  "Translate to Indonesian: Good morning, how are you?"
)
fail=0
for p in "${prompts[@]}"; do
  ours=$("$engine" -m "$model" -p "$p" -n "$n" 2>/dev/null)
  gpu=$(llama-simple -m "$model" -n "$n" -ngl 99 "$p" 2>/dev/null)
  cpu=$(llama-simple -m "$model" -n "$n" -ngl 0 "$p" 2>/dev/null)
  for bos in '<|begin_of_text|>' '<s>'; do gpu=${gpu#"$bos"}; cpu=${cpu#"$bos"}; done  # llama-simple prints BOS
  # llama-simple stops at -n total tokens differently; compare on the shorter output
  cmp() { local a=$1 b=$2; local l=$(( ${#a} < ${#b} ? ${#a} : ${#b} )); [[ "${a:0:l}" == "${b:0:l}" ]]; }
  g=FAIL; cmp "$ours" "$gpu" && g=ok
  c=diff; cmp "$ours" "$cpu" && c=ok
  echo "gpu:$g cpu:$c  ${p:0:40}"
  if [[ $g == FAIL ]]; then echo "  ours: $ours"; echo "  gpu:  $gpu"; fail=1; fi
done
exit $fail
