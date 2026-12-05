#!/usr/bin/env bash
set -euo pipefail
: "${BMOE_ROOT:?请设置 BMOE_ROOT}" "${MODEL_ROOT:?请设置 MODEL_ROOT}"
export LD_LIBRARY_PATH="$BMOE_ROOT:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_BACKEND_PATH="$BMOE_ROOT/libggml-cuda.so"
flags=()
case ${1:-baseline} in
  baseline) cache=900; output=64 ;;
  tuned) cache=2800; output=128; flags=(--device-cache-cpu-share 0.25) ;;
  *) printf '用法：%s [baseline|tuned]\n' "$0" >&2; exit 2 ;;
esac
timeout 150s "$BMOE_ROOT/bmoe-cli" -m "$MODEL_ROOT/qwen4-bmoe.gguf" \
  --devices all --device-list CUDA0 --gpu-layers 99 \
  --tensor-overrides '.*_exps\.weight;.*per_layer_token_embd\.weight' \
  --device-cache-mb "$cache" "${flags[@]}" --cache-type-k q8_0 --cache-type-v q8_0 \
  --threads 8 --threads-batch 8 --ubatch 512 --no-odirect --routing-dir '' \
  -c 4096 --chatml -n "$output" \
  -p 'Calculate 17 multiplied by 23. Start with the answer and then explain it in detail.' --progress
