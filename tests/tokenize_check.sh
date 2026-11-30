#!/usr/bin/env bash
# Compares our tokenizer against llama.cpp's llama-tokenize on tricky prompts.
# usage: tests/tokenize_check.sh model.gguf [engine-binary]
set -u
model=${1:?model.gguf}
engine=${2:-./build/engine}
prompts=(
  "Hello world"
  "  leading spaces and trailing   "
  "I'm sure they'll say we've done it, didn't we? THEY'RE"
  "Numbers: 1 12 123 1234 12345 3.14159 -42"
  $'Line one\nLine two\n\n\n  indented\r\n\ttab'
  "Punctuation!!! ...and (parens) [brackets] {braces} @#\$%^&*"
  "Ünïcödé café naïve — “quotes” ‘single’"
  "中文测试：你好，世界！日本語のテキスト。한국어 텍스트"
  "Emoji 😀🎉👍🏽 and ZWJ 👨‍👩‍👧"
  "Привет мир, Ελληνικά, العربية, हिन्दी"
  $'<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n'
  $'def f(x):\n    return x**2  # code'
)
fail=0
for p in "${prompts[@]}"; do
  ours=$("$engine" -m "$model" --tokenize "$p")
  ref=$(llama-tokenize -m "$model" -p "$p" --ids --log-disable 2>/dev/null | tail -1)
  if [[ "$ours" == "$ref" ]]; then echo "ok    ${p:0:40}"
  else echo "FAIL  ${p:0:40}"; echo "  ours: $ours"; echo "  ref:  $ref"; fail=1; fi
done
exit $fail
