#!/usr/bin/env bash
# Build the loader on the Ventuno Q (or any aarch64 Ubuntu). Needs g++ and the QAIRT SDK headers.
set -euo pipefail; cd "$(dirname "$0")"
INC="${QNN_INCLUDE_DIR:-${QNN_SDK_ROOT:-${QAIRT_SDK_ROOT:-}}/include/QNN}"; [ -f "$INC/QnnInterface.h" ] || INC=/usr/include/QNN
[ -f "$INC/QnnInterface.h" ] || { echo "QNN headers not found: set QNN_SDK_ROOT to the QAIRT SDK folder"; exit 1; }
g++ -O3 -std=c++17 -Wall -Wno-misleading-indentation -march=armv8.2-a -static-libstdc++ -static-libgcc -I"$INC" engine.cpp -o gemma-npu -ldl -lpthread && ls -l gemma-npu
