#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
strata=${STRATA_ROOT:?请设置 STRATA_ROOT}
patch="$repo/patches/qwen4-iq4-512k.patch"

if git -C "$strata" apply --check "$patch"; then
  if [[ ${1:-} == --with-baseline ]]; then
    STRATA_BUILD_DIR="$strata/build-q4lite-original" bash "$repo/scripts/build-strata.sh"
  fi
  git -C "$strata" apply "$patch"
elif git -C "$strata" apply -R --check "$patch"; then
  if [[ ${1:-} == --with-baseline && ! -x "$strata/build-q4lite-original/strata" ]]; then
    printf '%s\n' '请从已应用前三项适配和 512K 优化补丁的源码构建原档。' >&2
    exit 1
  fi
else
  printf '%s\n' '请检查 Strata 基线与补丁顺序。' >&2
  exit 1
fi

affinity_patch="$repo/patches/qwen4-stager-cpus.patch"
if git -C "$strata" apply --check "$affinity_patch"; then
  git -C "$strata" apply "$affinity_patch"
elif ! git -C "$strata" apply -R --check "$affinity_patch"; then
  printf '%s\n' '请检查专家准备线程绑核补丁。' >&2
  exit 1
fi

stability_patch="$repo/patches/qwen4-serve-stability.patch"
if git -C "$strata" apply --check "$stability_patch"; then
  git -C "$strata" apply "$stability_patch"
elif ! git -C "$strata" apply -R --check "$stability_patch"; then
  printf '%s\n' '请检查服务稳态更新补丁。' >&2
  exit 1
fi

image_tail_patch="$repo/patches/qwen4-layer-major-cached-image-tail.patch"
if git -C "$strata" apply --check "$image_tail_patch"; then
  git -C "$strata" apply "$image_tail_patch"
elif ! git -C "$strata" apply -R --check "$image_tail_patch"; then
  printf '%s\n' '请检查图文续聊快车道补丁。' >&2
  exit 1
fi

bash "$repo/scripts/build-strata.sh" strata prefill_fused_iq_test
