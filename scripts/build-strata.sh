#!/usr/bin/env bash
set -euo pipefail
: "${STRATA_ROOT:?请设置 STRATA_ROOT}"
cuda=${CUDA_ROOT:-/usr/local/cuda-13.2}
arch=${CUDA_ARCH:-89}
compiler=${CUDA_HOST_CXX:-/usr/bin/g++}
build_dir=${STRATA_BUILD_DIR:-"$STRATA_ROOT/build-q4lite"}
export LD_LIBRARY_PATH="$cuda/targets/x86_64-linux/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S "$STRATA_ROOT/engine" -B "$build_dir" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$compiler" \
  -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
  -DCUDAToolkit_ROOT="$cuda" \
  -DCMAKE_CUDA_HOST_COMPILER="$compiler" \
  -DCMAKE_CUDA_STANDARD=20 \
  '-DCMAKE_CUDA_FLAGS=--allow-unsupported-compiler -std=c++20 -D_GLIBCXX_CLANG -D_GLIBCXX_DO_NOT_USE_BUILTIN_TRAITS' \
  -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_LING32=OFF \
  -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_BUILD_HY4=OFF -DSTRATA_BUILD_SPLIT=OFF
if (($# == 0)); then set -- strata; fi
cmake --build "$build_dir" --target "$@" --parallel "${BUILD_JOBS:-8}"
