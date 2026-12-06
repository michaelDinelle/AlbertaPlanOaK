#!/bin/sh
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$ROOT/frontend/.cache"
exec clang -O3 -flto=thin -mcpu=apple-m4 -fno-fast-math -ffp-contract=off \
  -I"$ROOT/Sources" \
  "$ROOT/frontend/native/oak_bundler.c" \
  "$ROOT/Sources/env.c" \
  "$ROOT/Sources/policy.c" \
  "$ROOT/Sources/oak.c" \
  "$ROOT/Sources/ppo.c" \
  "$ROOT/Sources/random.c" \
  "$ROOT"/Sources/envs/*.c \
  -lm -lpthread \
  -o "$ROOT/frontend/.cache/oak-bundler"
