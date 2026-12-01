#!/usr/bin/env bash
# Paged KV vs unified performance spike — paged-kv branch, Phase 2 spike test.
#
# Compares examples/paged with --kv-paged OFF (unified KV) vs ON, same model/params.
# NOTE: paged path requires (from his design): all layers on ONE device, n_ubatch==n_batch.
# On dual-GPU rocky2, this forces single-GPU runs — set GPU_SELECT accordingly.
#
# Usage (on rocky2):
#   cd ~/workspace/llama.cpp/repo && git checkout paged-kv
#   cmake -S . -B build-rocm-rocm721 -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100  # one-time
#   GPU_SELECT=1 ./tools/spike_paged_kv.sh <model.gguf> [n_seq] [n_predict]
set -uo pipefail

MODEL="${1:-}"
N_SEQ="${2:-8}"          # concurrent sequences (38 is fllama-style; 8-16 keeps it fast)
N_PREDICT="${3:-100}"    # tokens to generate per sequence
BUILD_DIR="${BUILD_DIR:-build-rocm-rocm721}"
GPU_SELECT="${GPU_SELECT:-1}"   # MESA_VK_DEVICE_SELECT for single-GPU pinning

if [ -z "$MODEL" ]; then
    echo "Usage: GPU_SELECT=1 $0 <model.gguf> [n_seq] [n_predict]"
    echo "Example: GPU_SELECT=1 $0 /var/models/Qwen3.8-27B-Q4_K_M.gguf 8 100"
    exit 1
fi

echo "=== Building 'paged' target on branch $(git branch --show-current) ==="
cmake --build "$BUILD_DIR" --target paged -j"$(nproc)" || {
    echo "Build failed. Configure with: cmake -S . -B $BUILD_DIR -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100"; exit 1; }

export MESA_VK_DEVICE_SELECT="$GPU_SELECT"
RUN_ARGS=(-m "$MODEL" -np "$N_SEQ" -ns "$N_SEQ" -n "$N_PREDICT" -b 1024 -ub 1024 -ngl 99 -t 8)

echo ""
echo "=== RUN 1: UNIFIED (no --kv-paged) — baseline ==="
"$BUILD_DIR/bin/paged" "${RUN_ARGS[@]}" 2>&1 | tee /tmp/spike_unified.log | tail -30

echo ""
echo "=== RUN 2: PAGED (--kv-paged, 8000 GPU blocks / 0 CPU) ==="
"$BUILD_DIR/bin/paged" "${RUN_ARGS[@]}" --kv-paged \
    -ngpub 8000 -ncpub 0 2>&1 | tee /tmp/spike_paged.log | tail -30

echo ""
echo "=== SUMMARY COMPARISON (tps / e2e / tpot) ==="
grep -E "tps |ttft |tpot |e2e |total elapsed|Request Id" \
    /tmp/spike_unified.log /tmp/spike_paged.log 2>/dev/null || echo "(no summary found — check logs)"
echo "Full logs: /tmp/spike_unified.log /tmp/spike_paged.log"
