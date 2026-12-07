#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
model_root=${MODEL_ROOT:?请设置 MODEL_ROOT}
tools=${STRATA_ROOT:?请设置 STRATA_ROOT}/terminal/tools
quant=UD-IQ2_XXS
variant=iq2
mtp=0
for arg in "$@"; do
  case "$arg" in
    --q4) quant=UD-IQ4_XS; variant=reviewed ;;
    --sc117) quant=UD-IQ4_XS; variant=sc117 ;;
    --mtp) mtp=1 ;;
    *) printf '未知选项 %s\n' "$arg" >&2; exit 2 ;;
  esac
done
if [[ "$variant" == sc117 ]]; then
  gguf="$model_root/weights/SC117/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS"
  output="$model_root/q4-sc117"
else
  gguf="$model_root/weights/unsloth/$quant/Qwen4-35B-A3B-$quant"
  output="$model_root"
fi
draft="$model_root/weights/RadixArk"

if [[ "$variant" == reviewed || "$variant" == sc117 ]]; then
  mkdir -p "$output"
  python "$tools/qwen4_split_gguf.py" --gguf "$gguf-00001-of-00002.gguf" --out "$output/trunk-iq4-xs-40.gguf"
  python "$tools/iq_pack.py" --gguf "$output/trunk-iq4-xs-40.gguf" --out "$output/pack-iq4-xs-40" --compat-bf16
  cp -- "$root"/profiles/q4/expert-profile-{iq4,baseline}.bin "$output/"
else
  python "$tools/qwen4_split_gguf.py" --gguf "$gguf-00001-of-00002.gguf" --out "$model_root/trunk40.gguf"
  python "$tools/iq_pack.py" --gguf "$model_root/trunk40.gguf" --out "$model_root/pack-trunk40" --compat-bf16
  python "$tools/make_profile.py" --no-base --n-layer 40 --n-expert 256 --out "$model_root/expert-profile.bin"
fi
if [[ ! -f "$model_root/dflash2-selector-q4.pack" ]]; then
  if [[ ! -f "$model_root/dflash2-q4.pack" ]]; then
    python "$tools/dflash2_pack.py" "$draft/model.safetensors" "$draft/config.json" "$model_root/dflash2-q4.pack" --q4_0
  fi
  python "$tools/dflash2_pack.py" --convert-selector "$model_root/dflash2-q4.pack" "$model_root/dflash2-selector-q4.pack"
fi
if [[ "$quant" == UD-IQ4_XS ]]; then
  engram="$model_root/weights/unsloth/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
else
  engram="$gguf-00002-of-00002.gguf"
fi
ln -sfn -- "$(realpath "$engram")" "$model_root/engram-iq4-nl.gguf"

if ((mtp)); then
  python "$tools/mtp_qwen4_rt.py" --gguf "$model_root/weights/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$model_root/mtp-rt"
  python "$(dirname -- "${BASH_SOURCE[0]}")/prepare-mtp-q2.py" "$STRATA_ROOT" "$model_root"
fi
