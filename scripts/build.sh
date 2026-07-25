#!/usr/bin/env bash
# build.sh -- compiles the sequential, reference-CUDA and GPU-resident-CUDA
# implementations into ./bin/
#
# Usage: ./scripts/build.sh [sm_arch]
#   sm_arch defaults to sm_75 (Turing: T4 / GTX 1650). Override for other GPUs,
#   e.g. ./scripts/build.sh sm_86   (Ampere)

set -euo pipefail
ARCH="${1:-sm_75}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="$ROOT_DIR/bin"
mkdir -p "$BIN_DIR"

echo "==> Building sequential (gcc + OpenMP timer)"
gcc -O2 -fopenmp "$ROOT_DIR/src/sequential/nn_sequential.c" -o "$BIN_DIR/nn_sequential" -lm

echo "==> Building reference CUDA implementation (arch=$ARCH)"
nvcc -O2 "$ROOT_DIR/src/reference/nn_reference.cu" -o "$BIN_DIR/nn_reference" \
    -arch="$ARCH" -Xcompiler -fopenmp

echo "==> Building GPU-resident alternative implementation (arch=$ARCH)"
nvcc -O2 "$ROOT_DIR/src/alternative/nn_gpu_resident.cu" -o "$BIN_DIR/nn_gpu_resident" \
    -arch="$ARCH" -Xcompiler -fopenmp

echo "==> Done. Binaries in $BIN_DIR:"
ls -la "$BIN_DIR"
