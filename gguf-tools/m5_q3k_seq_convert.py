#!/usr/bin/env python3
"""Staged sequential layer-by-layer Q3_K calibration + conversion orchestrator
for Mistral 5 Nano routed experts.

Starts from a byte-compatible base GGUF (e.g. nano-q8d-q3k-opt.gguf, which
already contains the exact Q8_0 dense weights, header, and Q3_K expert offsets).
For each stage [s_min..s_max]:
  1. Collects fresh activations for slots [s_min..s_max] using ds4-actcollect
     with early-exit (DS4_M5_ACT_MIN_SLOT / DS4_M5_ACT_MAX_SLOT) on the
     partially-quantized GGUF (so layers 0..s_min-1 already use the new Q3_K weights!).
  2. Quantizes and patches slots [s_min..s_max] in-place via m5_q3k_opt_convert.py
     --patch-gguf (preserving exact GGUF size, header, and dense tensors).
  3. Cleans up temporary stage activation binaries to keep disk footprint bounded.

Supports arbitrary granularity via --stages:
  - 1-stage self-recalibration:  "0-27"
  - 4-stage grouped sequential:  "0-6,7-13,14-20,21-27"   (~15 min collection overhead at 350k tok)
  - 7-stage grouped sequential:  "0-3,4-7,8-11,12-15,16-19,20-23,24-27"
  - 28-stage exact sequential:   "0,1,2,...,27"
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_stages(spec: str, n_moe: int = 28) -> list[tuple[int, int]]:
    stages: list[tuple[int, int]] = []
    seen = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            s_min, s_max = int(a), int(b)
        else:
            s_min = s_max = int(part)
        if s_min < 0 or s_max < s_min or s_max >= n_moe:
            raise ValueError(f"Invalid stage range {part!r} for n_moe={n_moe}")
        for s in range(s_min, s_max + 1):
            if s in seen:
                raise ValueError(f"Duplicate slot {s} in stages {spec!r}")
            seen.add(s)
        stages.append((s_min, s_max))
    if len(seen) != n_moe:
        missing = sorted(set(range(n_moe)) - seen)
        raise ValueError(f"Stages {spec!r} do not cover all {n_moe} slots; missing={missing}")
    for i in range(1, len(stages)):
        if stages[i][0] <= stages[i - 1][1]:
            raise ValueError(f"Stages must be strictly increasing for sequential calibration: {stages}")
    return stages


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, dry_run: bool = False) -> None:
    print("[seq] CMD:", " ".join(cmd), flush=True)
    if dry_run:
        return
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-gguf", required=True, help="Base Q8_0-dense + Q3_K-expert GGUF to copy")
    ap.add_argument("--out-gguf", required=True, help="Output GGUF path (patched stage by stage)")
    ap.add_argument("--src", default="/srv/ia/modeles/nemochonk-src")
    ap.add_argument("--dataset", required=True, help="Zero-leak DS4_IMATRIX_PROMPT calibration text file")
    ap.add_argument("--work-dir", required=True, help="Temporary directory for per-stage activation files")
    ap.add_argument("--actcollect-bin", default="/home/leandro/models/nemochonk-ds4/work/q3plus/bin/ds4-actcollect")
    ap.add_argument("--hotlist", default="/home/leandro/src/wt/ds4-mtp/bench/hotlist.txt")
    ap.add_argument("--stages", default="0-6,7-13,14-20,21-27")
    ap.add_argument("--stage0-acts-dir", default=None, help="Optional pre-collected acts dir to reuse for stage 0")
    ap.add_argument("--max-tokens", type=int, default=350000)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--cache-experts", type=int, default=6700)
    ap.add_argument("--collect-timeout", type=int, default=1800)
    ap.add_argument("--patch-timeout", type=int, default=3600)
    ap.add_argument("--keep-stage-acts", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    # Forwarded quantizer hyperparameters
    ap.add_argument("--mode", type=int, default=3)
    ap.add_argument("--damp-up", type=float, default=0.01)
    ap.add_argument("--damp-dn", type=float, default=0.01)
    ap.add_argument("--shrink-up", type=float, default=0.10)
    ap.add_argument("--shrink-dn", type=float, default=0.50)
    ap.add_argument("--cd-sweeps", type=int, default=2)
    ap.add_argument("--polish", type=int, default=0)
    ap.add_argument("--gptaq-alpha", type=float, default=0.65)
    ap.add_argument("--up-relu2-jac-w", type=int, default=2)
    ap.add_argument("--up-nl-sweeps", type=int, default=2)
    ap.add_argument("--up-nl-max-tok", type=int, default=2048)
    ap.add_argument("--up-nl-polish-scales", type=int, default=1)
    ap.add_argument("--up-nl-reg", type=float, default=0.01)
    ap.add_argument("--layer-prior-tau", type=float, default=256.0)
    ap.add_argument("--gptaq-min-n", type=int, default=32)
    ap.add_argument("--gptaq-c-shrink", type=float, default=0.50)
    ap.add_argument("--gptaq-damp", type=float, default=0.05)
    ap.add_argument("--gptaq-n0", type=float, default=256.0)
    args = ap.parse_args()

    stages = parse_stages(args.stages, n_moe=28)
    t_all = time.time()
    print(f"[seq] Plan: {len(stages)} stages = {stages}, max_tokens={args.max_tokens}", flush=True)

    if not args.dry_run:
        if os.path.abspath(args.base_gguf) == os.path.abspath(args.out_gguf):
            raise RuntimeError("--out-gguf must differ from --base-gguf so the witness model is never overwritten!")
        os.makedirs(os.path.dirname(os.path.abspath(args.out_gguf)), exist_ok=True)
        os.makedirs(args.work_dir, exist_ok=True)
        if not os.path.exists(args.out_gguf):
            print(f"[seq] Copying {args.base_gguf} -> {args.out_gguf}...", flush=True)
            shutil.copyfile(args.base_gguf, args.out_gguf)
        base_sz = os.path.getsize(args.base_gguf)
        out_sz = os.path.getsize(args.out_gguf)
        if base_sz != out_sz:
            raise RuntimeError(f"Size mismatch after copy: base={base_sz} out={out_sz}")

    conv_py = os.path.join(HERE, "m5_q3k_opt_convert.py")

    for idx, (s_min, s_max) in enumerate(stages):
        print(f"\n=== Stage {idx+1}/{len(stages)}: slots {s_min}..{s_max} ===", flush=True)
        stage_dir = os.path.join(args.work_dir, f"stage_{idx:02d}_{s_min:02d}_{s_max:02d}")
        if idx == 0 and args.stage0_acts_dir:
            acts_dir = args.stage0_acts_dir
            print(f"[seq] Reusing pre-collected stage 0 acts: {acts_dir}", flush=True)
        else:
            acts_dir = stage_dir
            if not args.dry_run:
                if os.path.exists(acts_dir):
                    shutil.rmtree(acts_dir)
                os.makedirs(acts_dir, exist_ok=True)
            env = os.environ.copy()
            env.update({
                "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", ""),
                "DS4_CUDA_NO_Q8_F16_CACHE": "1",
                "DS4_CUDA_END_STREAM_SYNC": "1",
                "DS4_M5_RAM_TIER": "1",
                "DS4_M5_HOTLIST": args.hotlist,
                "DS4_M5_SEG_GRAPH": "0",
                "DS4_M5_PREFILL_CHUNK": "2048",
                "DS4_M5_ADAPT_TOTAL": "0",
                "DS4_IMATRIX_MAX_SECONDS": str(args.collect_timeout),
                "DS4_M5_ACT_DUMP_DIR": acts_dir,
                "DS4_M5_ACT_MIN_SLOT": str(s_min),
                "DS4_M5_ACT_MAX_SLOT": str(s_max),
            })
            collect_cmd = [
                "systemd-run", "--user", "--scope", "-p", "MemoryMax=24G", "-p", "MemorySwapMax=0", "--quiet",
                "timeout", str(args.collect_timeout + 120),
                args.actcollect_bin,
                "--cuda", "-m", args.out_gguf,
                "-c", str(args.ctx),
                "--ssd-streaming", "--ssd-streaming-cache-experts", str(args.cache_experts),
                "--imatrix-dataset", args.dataset,
                "--imatrix-out", os.path.join(acts_dir, "calib.dat"),
                "--imatrix-max-tokens", str(args.max_tokens),
            ]
            run_cmd(collect_cmd, env=env, dry_run=args.dry_run)

        patch_env = os.environ.copy()
        patch_env["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64:" + patch_env.get("LD_LIBRARY_PATH", "")
        patch_cmd = [
            "systemd-run", "--user", "--scope", "-p", "MemoryMax=14G", "-p", "MemorySwapMax=0", "--quiet",
            "timeout", str(args.patch_timeout),
            sys.executable, conv_py,
            "--src", args.src,
            "--acts-dir", acts_dir,
            "--patch-gguf", args.out_gguf,
            "--slot-min", str(s_min),
            "--slot-max", str(s_max),
            "--min-total-tokens", str(args.max_tokens),
            "--mode", str(args.mode),
            "--damp-up", str(args.damp_up),
            "--damp-dn", str(args.damp_dn),
            "--shrink-up", str(args.shrink_up),
            "--shrink-dn", str(args.shrink_dn),
            "--cd-sweeps", str(args.cd_sweeps),
            "--polish", str(args.polish),
            "--gptaq-alpha", str(args.gptaq_alpha),
            "--up-relu2-jac-w", str(args.up_relu2_jac_w),
            "--up-nl-sweeps", str(args.up_nl_sweeps),
            "--up-nl-max-tok", str(args.up_nl_max_tok),
            "--up-nl-polish-scales", str(args.up_nl_polish_scales),
            "--up-nl-reg", str(args.up_nl_reg),
            "--layer-prior-tau", str(args.layer_prior_tau),
            "--gptaq-min-n", str(args.gptaq_min_n),
            "--gptaq-c-shrink", str(args.gptaq_c_shrink),
            "--gptaq-damp", str(args.gptaq_damp),
            "--gptaq-n0", str(args.gptaq_n0),
        ]
        run_cmd(patch_cmd, env=patch_env, dry_run=args.dry_run)

        if not args.dry_run and not args.keep_stage_acts and acts_dir == stage_dir:
            shutil.rmtree(stage_dir, ignore_errors=True)

    print(f"\n[seq] Completed {len(stages)} sequential stages in {time.time()-t_all:.1f}s -> {args.out_gguf}", flush=True)


if __name__ == "__main__":
    main()
