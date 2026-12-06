#!/bin/sh
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CACHE="${EM_CACHE:-/tmp/em_cache}"
if [ ! -d "$CACHE" ] && [ -d /opt/homebrew/Cellar/emscripten/6.0.5/libexec/cache ]; then
  cp -R /opt/homebrew/Cellar/emscripten/6.0.5/libexec/cache "$CACHE"
fi
mkdir -p "$ROOT/frontend/public"
ENVS=""
for f in "$ROOT"/Sources/envs/*.c; do
  [ "$(basename "$f")" = "planar.c" ] && continue
  ENVS="$ENVS $f"
done
exec emcc --cache "$CACHE" \
  -I"$ROOT/frontend/wasm" -I"$ROOT/Sources" \
  -include "$ROOT/frontend/wasm/league_ftz.h" \
  -msimd128 -O3 -fno-math-errno -ffp-contract=off -Wno-deprecated-builtins \
  -sSTANDALONE_WASM=1 -sINITIAL_MEMORY=335544320 -sSTACK_SIZE=2097152 --no-entry \
  "$ROOT/frontend/wasm/oak_wasm.c" \
  "$ROOT/frontend/wasm/planar_wasm.c" \
  "$ROOT/Sources/env.c" \
  $ENVS \
  -o "$ROOT/frontend/public/oak.wasm"
