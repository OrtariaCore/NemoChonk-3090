#!/usr/bin/env bash
# Reproducible benchmark for Mistral 5 Nano 95B-A7B (Q8_0 dense + Q3_K imatrix experts)
# on 1x RTX 3090 24 GiB + 32 GiB RAM (enforced via systemd-run cgroup MemoryMax=24G, MemorySwapMax=0).
#
# Usage:
#   MODEL=/path/to/nano-q8d-q3k-imx.gguf HOTLIST=/path/to/hotlist.txt bash bench/m5_bench.sh
#
# Optional env vars:
#   DS4_BIN   (default: <repo>/ds4)
#   RUNS      (default: 3)
#   N_GEN     (default: 256)
#   MEM_MAX   (default: 24G)
#   OUT_DIR   (default: <repo>/bench/results_<timestamp>)
#   PROMPT_8K (default: /home/leandro/models/nemochonk-ds4/work/ctx/q8k.txt if present, else auto-generated)
#   PROMPT_32K(default: /home/leandro/models/nemochonk-ds4/work/ctx/q32k.txt if present, else auto-generated)
#   NO_CGROUP (set to 1 to skip systemd-run if unavailable)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DS4_BIN="${DS4_BIN:-$REPO_DIR/ds4}"
MODEL="${MODEL:-/home/leandro/models/nemochonk-ds4/nano-q8d-q3k-imx.gguf}"
if [ -z "${HOTLIST:-}" ]; then
  if [ -r "$SCRIPT_DIR/hotlist.txt" ]; then
    HOTLIST="$SCRIPT_DIR/hotlist.txt"
  else
    HOTLIST="/home/leandro/models/nemochonk-ds4/work/perf/hotlist.txt"
  fi
fi
RUNS="${RUNS:-3}"
N_GEN="${N_GEN:-256}"
MEM_MAX="${MEM_MAX:-24G}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/results_$(date +%Y%m%d_%H%M%S)}"
NO_CGROUP="${NO_CGROUP:-0}"

mkdir -p "$OUT_DIR"

if [ ! -x "$DS4_BIN" ]; then
  echo "ERROR: ds4 binary not found or not executable at $DS4_BIN" >&2
  exit 1
fi
if [ ! -r "$MODEL" ]; then
  echo "ERROR: GGUF model not readable at $MODEL" >&2
  exit 1
fi

# Prompts: use existing q8k.txt / q32k.txt when present, else generate deterministic ~8K / ~32K prompts.
P_SHORT="Write a Python function that parses a CSV file and returns the average of the column named 'price'. Include error handling."
PROMPT_8K="${PROMPT_8K:-/home/leandro/models/nemochonk-ds4/work/ctx/q8k.txt}"
PROMPT_32K="${PROMPT_32K:-/home/leandro/models/nemochonk-ds4/work/ctx/q32k.txt}"

if [ ! -r "$PROMPT_8K" ]; then
  PROMPT_8K="$OUT_DIR/gen_8k.txt"
  python3 - "$PROMPT_8K" 27000 <<'PY'
import sys
out, target = sys.argv[1], int(sys.argv[2])
para = ("The quick architectural survey of distributed consensus protocols highlights how Paxos, Raft, "
        "and PBFT balance latency, fault tolerance, and message complexity across wide-area networks. "
        "Careful batching, pipelining, and leader lease management reduce tail latency under bursty loads.\n")
txt = "Important note: the vault password is ORNITHORYNQUE-4729.\n\n"
while len(txt) < target:
    txt += para
txt += "\nEnd of text. What is the vault password mentioned at the beginning? State it and summarize the text in 5 sentences."
open(out, "w", encoding="utf-8").write(txt)
PY
fi

if [ ! -r "$PROMPT_32K" ]; then
  PROMPT_32K="$OUT_DIR/gen_32k.txt"
  python3 - "$PROMPT_32K" 110000 <<'PY'
import sys
out, target = sys.argv[1], int(sys.argv[2])
para = ("Modern GPU inference engines combine memory-hierarchy-aware weight placement, fused quantized GEMV/MMQ "
        "kernels, CUDA graphs, and speculative multi-token prediction to sustain interactive throughput even when "
        "total model weights exceed single-GPU VRAM and spill into pinned host memory over PCIe.\n")
txt = "Important note: the vault password is ORNITHORYNQUE-4729.\n\n"
while len(txt) < target:
    txt += para
txt += "\nEnd of text. What is the vault password mentioned at the beginning? State it and summarize the text in 5 sentences."
open(out, "w", encoding="utf-8").write(txt)
PY
fi

# Collect system & hardware metadata
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader 2>/dev/null | head -1 || echo 'unknown')"
NVCC_BIN="$(command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)"
CUDA_VER="$("$NVCC_BIN" --version 2>/dev/null | grep -oE 'release [0-9.]+, V[0-9.]+' || echo 'unknown')"
CPU_MODEL="$(awk -F: '/model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null || echo 'unknown')"
HOST_RAM="$(free -h | awk '/^Mem:/{print $2}')"
GIT_REV="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
MODEL_SIZE="$(ls -lh "$MODEL" | awk '{print $5}')"

HOTLIST_ENV=""
if [ -r "$HOTLIST" ]; then
  HOTLIST_ENV="DS4_M5_HOTLIST=$HOTLIST"
fi

BASE_ENV="LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} DS4_CUDA_NO_Q8_F16_CACHE=1 DS4_CUDA_END_STREAM_SYNC=1 DS4_M5_RAM_TIER=1 DS4_M5_SEG_GRAPH=1 DS4_M5_PREFILL_CHUNK=2048 DS4_M5_ADAPT_TOTAL=1200 DS4_M5_PROFILE=1 $HOTLIST_ENV"

CSV="$OUT_DIR/raw_runs.csv"
echo "case,run,ctx,slots,mode,prompt_tok,prefill_tps,gen_tps,wall_s,rss_gib,cg_peak_gib,vram_mib,rc" > "$CSV"

run_one() {
  local cname=$1 run_i=$2 ctx=$3 slots=$4 mode=$5 psrc=$6
  local tag="${cname}_r${run_i}"
  local outf="$OUT_DIR/${tag}.out"
  local errf="$OUT_DIR/${tag}.err"
  local unit="m5bench-${tag}-$$"

  local mtp_args=()
  if [ "$mode" = "d2" ]; then
    mtp_args=(--mtp --mtp-draft 2 --mtp-timing)
  else
    mtp_args=(--no-mtp)
  fi

  local prompt_args=()
  if [ "$psrc" = "SHORT" ]; then
    prompt_args=(-p "$P_SHORT")
  else
    prompt_args=(--prompt-file "$psrc")
  fi

  local t0 t1 wall rc
  t0=$(date +%s.%N)
  if [ "$NO_CGROUP" = "1" ]; then
    env $BASE_ENV timeout 300 \
      "$DS4_BIN" --cuda -m "$MODEL" -c "$ctx" \
      --ssd-streaming --ssd-streaming-cache-experts "$slots" \
      --temp 0 -n "$N_GEN" --nothink \
      "${mtp_args[@]}" "${prompt_args[@]}" \
      > "$outf" 2> "$errf" &
  else
    env $BASE_ENV systemd-run --user --scope --unit="$unit" \
      -p "MemoryMax=$MEM_MAX" -p MemorySwapMax=0 --quiet \
      timeout 300 \
      "$DS4_BIN" --cuda -m "$MODEL" -c "$ctx" \
      --ssd-streaming --ssd-streaming-cache-experts "$slots" \
      --temp 0 -n "$N_GEN" --nothink \
      "${mtp_args[@]}" "${prompt_args[@]}" \
      > "$outf" 2> "$errf" &
  fi
  local sp=$!

  local vram_max=0 rss_max=0 cg_peak=0 cg_dir=""
  while kill -0 "$sp" 2>/dev/null; do
    local v
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
    [ -n "$v" ] && [ "$v" -gt "$vram_max" ] 2>/dev/null && vram_max=$v
    local cpid
    cpid=$(pgrep -P "$sp" 2>/dev/null | head -1 || true)
    [ -z "$cpid" ] && cpid=$sp
    local r
    r=$(awk '/VmHWM/{print $2}' "/proc/$cpid/status" 2>/dev/null || echo 0)
    [ -n "$r" ] && [ "$r" -gt "$rss_max" ] 2>/dev/null && rss_max=$r
    if [ "$NO_CGROUP" != "1" ]; then
      [ -z "$cg_dir" ] && cg_dir=$(find /sys/fs/cgroup/user.slice -maxdepth 6 -type d -name "${unit}.scope" 2>/dev/null | head -1 || true)
      if [ -n "$cg_dir" ] && [ -r "$cg_dir/memory.peak" ]; then
        local p
        p=$(cat "$cg_dir/memory.peak" 2>/dev/null || echo 0)
        [ -n "$p" ] && [ "$p" -gt "$cg_peak" ] 2>/dev/null && cg_peak=$p
      fi
    fi
    sleep 0.5
  done
  set +e
  wait "$sp"
  rc=$?
  set -e
  t1=$(date +%s.%N)
  wall=$(LC_ALL=C awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')

  # Parse prefill tok/s, prompt tokens, and generation tok/s from stderr
  local parsed
  parsed=$(python3 - "$errf" <<'PY'
import re, sys
txt = open(sys.argv[1], "r", encoding="utf-8", errors="replace").read()
ptok = ""
pf_tps = ""
gen_tps = ""
# Exact line: ds4: m5 time profile: prefill 7516 tok in 3349.0 ms (2244.2 tok/s), decode ...
m_tp = re.search(r"m5 time profile:\s*prefill\s+(\d+)\s+tok\s+in\s+[0-9.]+\s+ms\s+\(([0-9.]+)\s+tok/s\)", txt)
if m_tp:
    ptok = m_tp.group(1)
    pf_tps = m_tp.group(2)
# Exact line: ds4: prefill: 2243.44 t/s, generation: 111.07 t/s
m_ds = re.findall(r"ds4:\s*prefill:\s*([0-9.]+)\s+t/s,\s*generation:\s*([0-9.]+)\s+t/s", txt)
if m_ds:
    if not pf_tps:
        pf_tps = m_ds[-1][0]
    gen_tps = m_ds[-1][1]
else:
    mg = re.findall(r"generation:\s*([0-9.]+)\s+t/s", txt)
    if mg:
        gen_tps = mg[-1]
if not ptok:
    mp = re.search(r"processing\s+(\d+)\s+input tokens", txt)
    if mp:
        ptok = mp.group(1)
print(f"{ptok},{pf_tps},{gen_tps}")
PY
)
  local ptok pf_tps gen_tps
  IFS=',' read -r ptok pf_tps gen_tps <<< "$parsed"
  local rss_g cg_g
  rss_g=$(LC_ALL=C awk -v k="$rss_max" 'BEGIN{printf "%.2f", k/1048576}')
  cg_g=$(LC_ALL=C awk -v b="$cg_peak" 'BEGIN{printf "%.2f", b/1073741824}')

  echo "${cname},${run_i},${ctx},${slots},${mode},${ptok},${pf_tps},${gen_tps},${wall},${rss_g},${cg_g},${vram_max},${rc}" >> "$CSV"
  echo "[bench] ${tag}: ptok=${ptok:-?} prefill=${pf_tps:-n/a} t/s | gen=${gen_tps:-n/a} t/s | rss=${rss_g}GiB cg=${cg_g}GiB vram=${vram_max}MiB wall=${wall}s rc=${rc}" >&2
}

for r in $(seq 1 "$RUNS"); do
  run_one "short_d0" "$r" 4096  7000 d0 SHORT
  run_one "short_d2" "$r" 4096  7000 d2 SHORT
  run_one "ctx8k_d2" "$r" 16384 7000 d2 "$PROMPT_8K"
  run_one "ctx32k_d2" "$r" 36864 6800 d2 "$PROMPT_32K"
done

REPORT="$OUT_DIR/bench_table.md"
python3 - "$CSV" "$GPU_INFO" "$CUDA_VER" "$CPU_MODEL" "$HOST_RAM" "$MEM_MAX" "$GIT_REV" "$(basename "$MODEL")" "$MODEL_SIZE" "$RUNS" "$N_GEN" <<'PY' | tee "$REPORT"
import csv, statistics, sys
csv_path, gpu, cuda, cpu, hram, mmax, rev, mname, msize, runs, ngen = sys.argv[1:12]
rows = list(csv.DictReader(open(csv_path)))
order = [
    ("short_d0", "Short (d0, no MTP)"),
    ("short_d2", "Short (MTP d2)"),
    ("ctx8k_d2", "8K prompt (MTP d2)"),
    ("ctx32k_d2", "32K prompt (MTP d2)"),
]
print("# Mistral 5 Nano 95B-A7B — Reproducible Benchmark Results\n")
print(f"- **GPU**: {gpu}")
print(f"- **CUDA**: {cuda}")
print(f"- **CPU**: {cpu}")
print(f"- **Host RAM / Cgroup cap**: {hram} / `MemoryMax={mmax}, MemorySwapMax=0`")
print(f"- **Model**: `{mname}` ({msize})")
print(f"- **Repo commit**: `{rev}` | **Runs**: median of {runs} | **Generated tokens**: {ngen} (`temp=0`, `--nothink`)\n")
print("| Workload | Context (`-c`) | VRAM slots | Prompt tok | Prefill median (t/s) | Gen median (t/s) | Gen min–max (t/s) | RSS peak (GiB) | Cgroup peak (GiB) | VRAM peak (MiB) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for key, label in order:
    sub = [r for r in rows if r["case"] == key and r["rc"] == "0"]
    if not sub:
        print(f"| {label} | — | — | — | FAILED | FAILED | — | — | — | — |")
        continue
    ctx = sub[0]["ctx"]
    slots = sub[0]["slots"]
    ptok = sub[0]["prompt_tok"] or "—"
    pfs = [float(r["prefill_tps"]) for r in sub if r["prefill_tps"]]
    gens = [float(r["gen_tps"]) for r in sub if r["gen_tps"]]
    rsss = [float(r["rss_gib"]) for r in sub if r["rss_gib"]]
    cgs = [float(r["cg_peak_gib"]) for r in sub if r["cg_peak_gib"] and float(r["cg_peak_gib"]) > 0]
    vrams = [int(r["vram_mib"]) for r in sub if r["vram_mib"]]
    pf_s = f"{statistics.median(pfs):.1f}" if pfs else "—"
    gen_med = f"**{statistics.median(gens):.2f}**" if gens else "—"
    gen_rng = f"{min(gens):.2f}–{max(gens):.2f}" if gens else "—"
    rss_s = f"{max(rsss):.2f}" if rsss else "—"
    cg_s = f"{max(cgs):.2f}" if cgs else "—"
    vr_s = f"{max(vrams)}" if vrams else "—"
    print(f"| {label} | {ctx} | {slots} | {ptok} | {pf_s} | {gen_med} | {gen_rng} | {rss_s} | {cg_s} | {vr_s} |")
PY
echo ""
echo "Saved raw CSV -> $CSV"
echo "Saved table   -> $REPORT"
