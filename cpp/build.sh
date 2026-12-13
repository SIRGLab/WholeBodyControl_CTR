#!/usr/bin/env bash
# Build without CMake. Uses $CXX, else c++/clang++, else the pip "ziglang" compiler.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${CXX:-}" ]]; then
  CC=($CXX)
elif command -v c++ >/dev/null; then
  CC=(c++)
elif command -v clang++ >/dev/null; then
  CC=(clang++)
elif python3 -c "import ziglang" 2>/dev/null; then
  CC=(python3 -m ziglang c++)
else
  echo "no C++ compiler found (set CXX, or: pip install ziglang)" >&2
  exit 1
fi
mkdir -p build
FLAGS=(-std=c++17 -O3 -Wall -Wextra -Iinclude -pthread)
SRC=(src/cosserat.cpp src/solvers.cpp src/nn.cpp)
"${CC[@]}" "${FLAGS[@]}" -fPIC -shared "${SRC[@]}" src/capi.cpp -o build/libwbc.so
"${CC[@]}" "${FLAGS[@]}" "${SRC[@]}" src/closed_loop.cpp -o build/wbc_closed_loop
"${CC[@]}" "${FLAGS[@]}" "${SRC[@]}" tests/test_core.cpp -o build/wbc_tests
echo "built cpp/build/libwbc.so, cpp/build/wbc_closed_loop and cpp/build/wbc_tests"
