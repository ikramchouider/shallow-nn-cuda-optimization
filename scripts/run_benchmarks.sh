#!/usr/bin/env bash
# run_benchmarks.sh -- sweeps THREADS_PER_BLOCK / BATCH_SIZE across the three
# implementations and appends wall-clock training times to a CSV.
#
# THREADS_PER_BLOCK and BATCH_SIZE are compile-time macros in the .cu sources,
# so each configuration is patched in with sed and recompiled before running
# (this mirrors how the original experiments were produced in the notebook).
#
# Usage: ./scripts/run_benchmarks.sh <path-to-dataset.csv> <dataset-label>
#   e.g. ./scripts/run_benchmarks.sh data/synthetic_convex_large.csv large

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${1:?usage: run_benchmarks.sh <dataset.csv> <label>}"
LABEL="${2:?usage: run_benchmarks.sh <dataset.csv> <label>}"
ARCH="${3:-sm_75}"

OUT_CSV="$ROOT_DIR/benchmarks/results/sweep_${LABEL}.csv"
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

echo "implementation,dataset,threads_per_block,batch_size,seconds" > "$OUT_CSV"

run_once () {
    local impl="$1" src="$2" threads="$3" batch="$4"
    local patched="$TMP_DIR/$(basename "$src")"
    sed -e "s/#define THREADS_PER_BLOCK.*/#define THREADS_PER_BLOCK $threads/" \
        -e "s/#define BATCH_SIZE.*/#define BATCH_SIZE $batch/" \
        "$src" > "$patched"

    local bin="$TMP_DIR/${impl}_${threads}_${batch}"
    nvcc -O2 "$patched" -o "$bin" -arch="$ARCH" -Xcompiler -fopenmp

    local secs
    secs=$("$bin" "$DATASET" | grep "Training time" | awk '{print $3}')
    echo "$impl,$LABEL,${threads}x${threads},$batch,$secs" >> "$OUT_CSV"
    echo "  [$impl] threads=${threads}x${threads} batch=$batch -> ${secs}s"
}

echo "==> Sweeping reference implementation"
for t in 4 8 16 32; do
    run_once "reference" "$ROOT_DIR/src/reference/nn_reference.cu" "$t" 256
done

echo "==> Sweeping GPU-resident alternative"
for b in 256 512 1024; do
    for t in 8 16 32; do
        run_once "gpu_resident" "$ROOT_DIR/src/alternative/nn_gpu_resident.cu" "$t" "$b"
    done
done

echo "==> Results written to $OUT_CSV"
