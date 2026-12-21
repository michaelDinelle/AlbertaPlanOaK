#!/bin/sh
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RECORDING="${1:-$ROOT/.oak-benchmarks/$(cat "$ROOT/best")}"
cd "$RECORDING/source/Sources"
INPUTS="$(shasum -a 256 ../../oak *.h *.c envs/*.c "$ROOT/frontend/native/build.sh" "$ROOT/frontend/native/oak_bundler.c" "$ROOT/frontend/wasm/bundle_format.h"
find envs -type f -name '*.h' -exec shasum -a 256 {} + | LC_ALL=C sort)"
KEY="$(printf '%s' "$INPUTS" | shasum -a 256 | cut -d' ' -f1)"
CACHE="$ROOT/frontend/.cache/$KEY"
BIN="$CACHE/oak-bundler"
if [ ! -x "$BIN" ]; then
  mkdir -p "$CACHE"
  trap 'rm -f "$BIN.$$"' EXIT
  clang -O3 -flto=thin -mcpu=apple-m4 -fno-fast-math -ffp-contract=off \
    -I. "$ROOT/frontend/native/oak_bundler.c" \
    env.c policy.c oak.c ppo.c random.c envs/*.c \
    -lm -lpthread -o "$BIN.$$"
  mv "$BIN.$$" "$BIN"
fi
printf '%s\n' "$BIN"
