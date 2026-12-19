#!/usr/bin/env bash
# NemoChonk-3090 — start the OpenAI-compatible server (256K-capable profile).
# Usage: scripts/serve-256k.sh <model.gguf> [port] [ctx]
#   SLOTS=6150   if the GPU also drives a display (default 6500)
#   MEMCAP=24G   RAM cap for the server process (cgroup, needs systemd --user); MEMCAP=off to disable
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
model="${1:?usage: $0 <model.gguf> [port] [ctx]}"
port="${2:-8080}"
ctx="${3:-262144}"
slots="${SLOTS:-6500}"
memcap="${MEMCAP:-24G}"
bin="$here/ds4-server"
[ -x "$bin" ] || { echo "ds4-server not found: run 'make -j8 cuda CUDA_ARCH=sm_86' first" >&2; exit 1; }
[ -f "$model" ] || { echo "model not found: $model" >&2; exit 1; }

export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DS4_CUDA_NO_Q8_F16_CACHE=1
export DS4_CUDA_END_STREAM_SYNC=1
export DS4_CUDA_MODEL_COPY_CHUNK_MB=16
export DS4_M5_RAM_TIER=1
export DS4_M5_HOTLIST="$here/assets/hotlist.txt"
export DS4_M5_SHADOW_SLOTS=0
export DS4_M5_SEG_GRAPH=1
export DS4_M5_PREFILL_CHUNK=512
export DS4_M5_LONG_CHUNK=512
export DS4_M5_ADAPT_TOTAL=1200
export DS4_M5_MTP_DRAFT_VOCAB=98304
unset DS4_M5_GDP_WY_TF32   # faster but hurts long-context recall: keep off

cmd=("$bin" --cuda -m "$model" -c "$ctx"
     --ssd-streaming --ssd-streaming-cache-experts "$slots"
     --mtp --mtp-draft 2 --host 127.0.0.1 --port "$port")

echo "NemoChonk-3090: ctx=$ctx slots=$slots port=$port memcap=$memcap (load takes ~1 min)"
if [ "$memcap" != off ] && command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
  exec systemd-run --user --scope --quiet -p MemoryMax="$memcap" -p MemorySwapMax=0 "${cmd[@]}"
else
  exec "${cmd[@]}"
fi
