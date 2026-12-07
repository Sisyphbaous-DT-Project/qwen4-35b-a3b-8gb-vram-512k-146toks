#!/usr/bin/env bash
set -euo pipefail

strata_root=${STRATA_ROOT:?请设置 STRATA_ROOT}
vision_source="$strata_root/terminal/tools/vision"
vision_build="$strata_root/build-vision"

cmake -S "$vision_source" -B "$vision_build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$vision_build" --target strata-vision --parallel "${BUILD_JOBS:-8}"
