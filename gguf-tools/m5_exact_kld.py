#!/usr/bin/env python3
"""Autonomous FP64 Exact Full-Vocabulary KLD evaluator (262,144 vocab) for Mistral 5 Nano.

Computes exact KL(P_BF16 || Q_cand) in strict IEEE-754 FP64 across the entire vocabulary
using libm5_exact_kld.so (compiled from m5_exact_kld.c), reporting:
  - Exact KLD: mean, median, p90, p99, max
  - Top-1 agreement (%)
  - Same top-5: ref_top1_in_cand_top5 (%), top5_set_overlap (%), top5_exact_set (%)
  - Secondary column: KLD approx. top-20 (from JSON dumps, strictly verified)
  - Optional: free greedy parity (from free JSON dumps)

Aborts loudly on ANY missing file, length mismatch, non-finite logit, or forced-token mismatch.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


class M5StepRes(ctypes.Structure):
    _fields_ = [
        ("exact_kld", ctypes.c_double),
        ("ref_top1", ctypes.c_int32),
        ("cand_top1", ctypes.c_int32),
        ("forced_id", ctypes.c_int32),
        ("ref_top1_in_cand_top5", ctypes.c_int32),
        ("top5_overlap", ctypes.c_int32),
        ("top5_exact_set", ctypes.c_int32),
    ]


def load_lib() -> ctypes.CDLL:
    so_path = os.path.join(HERE, "libm5_exact_kld.so")
    if not os.path.isfile(so_path):
        raise RuntimeError(f"Missing {so_path}; build with cc -O3 -march=native -fno-fast-math -fPIC -shared m5_exact_kld.c -o libm5_exact_kld.so -lm -pthread")
    lib = ctypes.CDLL(so_path)
    lib.m5_exact_kld_pair.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(M5StepRes),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.m5_exact_kld_pair.restype = ctypes.c_int
    return lib


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def calc_step_kld_approx_top20(sa: dict, sb: dict) -> float:
    A = {t["token"]["id"]: t["logprob"] for t in sa["top_logprobs"]}
    B = {t["token"]["id"]: t["logprob"] for t in sb["top_logprobs"]}
    if not A or not B:
        raise RuntimeError("Empty top_logprobs")
    bmin = min(B.values())
    kl = 0.0
    ma = 0.0
    mb = 0.0
    for tid, la in A.items():
        lb = B.get(tid, bmin)
        p = math.exp(la)
        kl += p * (la - lb)
        ma += p
        mb += math.exp(lb)
    ra = max(1e-12, 1.0 - ma)
    rb = max(1e-12, 1.0 - mb)
    if ra > 1e-6:
        kl += ra * math.log(ra / rb)
    return max(kl, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="prompts_meta.json")
    ap.add_argument("--ref-logits-dir", required=True)
    ap.add_argument("--cand-logits-dir", required=True)
    ap.add_argument("--ref-prefix", default="bf16")
    ap.add_argument("--cand-tf-prefix", required=True)
    ap.add_argument("--ref-json-dir", required=True)
    ap.add_argument("--cand-json-dir", required=True)
    ap.add_argument("--cand-free-prefix", default=None)
    ap.add_argument("--vocab", type=int, default=262144)
    ap.add_argument("--max-prompt-tokens", type=int, default=8192)
    ap.add_argument("--expected-prompts", type=int, default=31)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--allow-unforced", action="store_true", help="Only for self-tests comparing identical unforced runs")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    lib = load_lib()
    meta = json.load(open(args.meta, "r", encoding="utf-8"))

    all_exact_kld: list[float] = []
    all_approx_kld: list[float] = []
    tot_pos = 0
    tot_top1 = 0
    tot_in_top5 = 0
    tot_top5_ov = 0
    tot_top5_exact = 0

    greedy_prefix_lens: list[int] = []
    greedy_tot_ref = 0
    greedy_exact = 0
    greedy_count = 0

    cat_stats: dict[str, dict] = {}
    rows: list[dict] = []
    excluded: list[dict] = []

    max_steps = 1024
    buf = (M5StepRes * max_steps)()
    n_steps_c = ctypes.c_int(0)
    ptok_c = ctypes.c_int(0)

    for item in meta:
        pid = item["id"]
        cat = item["category"]
        ref_json_path = os.path.join(args.ref_json_dir, f"{args.ref_prefix}-{pid}.json")
        if not os.path.isfile(ref_json_path):
            print(f"FATAL: missing reference JSON {ref_json_path}", file=sys.stderr)
            sys.exit(1)
        ref_doc = json.load(open(ref_json_path, "r", encoding="utf-8"))
        ptok = int(ref_doc.get("prompt_tokens", -1))
        if ptok <= 0:
            print(f"FATAL: invalid prompt_tokens={ptok} in {ref_json_path}", file=sys.stderr)
            sys.exit(1)
        if args.max_prompt_tokens > 0 and ptok > args.max_prompt_tokens:
            excluded.append({"id": pid, "category": cat, "prompt_tokens": ptok})
            continue

        ref_bin = os.path.join(args.ref_logits_dir, f"{args.ref_prefix}-{pid}.logits.bin")
        cand_bin = os.path.join(args.cand_logits_dir, f"{args.cand_tf_prefix}-{pid}.logits.bin")
        cand_json_path = os.path.join(args.cand_json_dir, f"{args.cand_tf_prefix}-{pid}.json")
        for req in (ref_bin, cand_bin, cand_json_path):
            if not os.path.isfile(req):
                print(f"FATAL: missing file {req}", file=sys.stderr)
                sys.exit(1)

        rc = lib.m5_exact_kld_pair(
            ref_bin.encode(),
            cand_bin.encode(),
            args.vocab,
            0 if args.allow_unforced else 1,
            args.threads,
            buf,
            max_steps,
            ctypes.byref(n_steps_c),
            ctypes.byref(ptok_c),
        )
        if rc != 0:
            print(f"FATAL: exact KLD computation failed (rc={rc}) on prompt {pid}", file=sys.stderr)
            sys.exit(1)
        n_steps = n_steps_c.value
        if ptok_c.value != ptok:
            print(f"FATAL: binary prompt_tokens={ptok_c.value} != JSON prompt_tokens={ptok} on {pid}", file=sys.stderr)
            sys.exit(1)

        cand_doc = json.load(open(cand_json_path, "r", encoding="utf-8"))
        a_steps = ref_doc["steps"]
        b_steps = cand_doc["steps"]
        if len(a_steps) != n_steps or len(b_steps) != n_steps:
            print(f"FATAL: JSON/bin step mismatch on {pid}: bin={n_steps} ref_json={len(a_steps)} cand_json={len(b_steps)}", file=sys.stderr)
            sys.exit(1)

        exact_klds: list[float] = []
        approx_klds: list[float] = []
        top1_agree = 0
        in_top5 = 0
        top5_ov = 0
        top5_ex = 0

        for s in range(n_steps):
            st = buf[s]
            sa = a_steps[s]
            sb = b_steps[s]
            if sa["selected"]["id"] != st.ref_top1 or sb["selected"]["id"] != st.cand_top1:
                print(
                    f"FATAL: JSON vs binary selected_id mismatch on {pid} step {s}: "
                    f"ref({sa['selected']['id']} vs {st.ref_top1}) cand({sb['selected']['id']} vs {st.cand_top1})",
                    file=sys.stderr,
                )
                sys.exit(1)
            if not args.allow_unforced:
                if "forced" not in sb or sb["forced"]["id"] != sa["selected"]["id"] or st.forced_id != sa["selected"]["id"]:
                    print(f"FATAL: forced token mismatch on {pid} step {s}", file=sys.stderr)
                    sys.exit(1)
            exact_klds.append(st.exact_kld)
            approx_klds.append(calc_step_kld_approx_top20(sa, sb))
            if st.ref_top1 == st.cand_top1:
                top1_agree += 1
            in_top5 += st.ref_top1_in_cand_top5
            top5_ov += st.top5_overlap
            top5_ex += st.top5_exact_set

        all_exact_kld.extend(exact_klds)
        all_approx_kld.extend(approx_klds)
        tot_pos += n_steps
        tot_top1 += top1_agree
        tot_in_top5 += in_top5
        tot_top5_ov += top5_ov
        tot_top5_exact += top5_ex

        cs = cat_stats.setdefault(cat, {
            "pos": 0, "top1": 0, "in_top5": 0, "top5_ov": 0, "top5_ex": 0,
            "ekld": [], "akld": [], "g_pref": [], "g_ref": 0, "g_exact": 0, "g_n": 0,
        })
        cs["pos"] += n_steps
        cs["top1"] += top1_agree
        cs["in_top5"] += in_top5
        cs["top5_ov"] += top5_ov
        cs["top5_ex"] += top5_ex
        cs["ekld"].extend(exact_klds)
        cs["akld"].extend(approx_klds)

        g_match = None
        if args.cand_free_prefix:
            free_path = os.path.join(args.cand_json_dir, f"{args.cand_free_prefix}-{pid}.json")
            if not os.path.isfile(free_path):
                print(f"FATAL: missing free greedy JSON {free_path}", file=sys.stderr)
                sys.exit(1)
            fdoc = json.load(open(free_path, "r", encoding="utf-8"))
            if int(fdoc.get("prompt_tokens", -1)) != ptok:
                print(f"FATAL: free greedy prompt_tokens mismatch on {pid}", file=sys.stderr)
                sys.exit(1)
            c_steps = fdoc["steps"]
            ref_ids = [x["selected"]["id"] for x in a_steps]
            cand_ids = [x["selected"]["id"] for x in c_steps]
            same = 0
            for x, y in zip(ref_ids, cand_ids):
                if x == y:
                    same += 1
                else:
                    break
            is_exact = (len(ref_ids) == len(cand_ids) and same == len(ref_ids))
            g_match = same
            greedy_prefix_lens.append(same)
            greedy_tot_ref += len(ref_ids)
            if is_exact:
                greedy_exact += 1
            greedy_count += 1
            cs["g_pref"].append(same)
            cs["g_ref"] += len(ref_ids)
            if is_exact:
                cs["g_exact"] += 1
            cs["g_n"] += 1

        rows.append({
            "id": pid,
            "category": cat,
            "prompt_tokens": ptok,
            "pos": n_steps,
            "top1_pct": 100.0 * top1_agree / n_steps,
            "top1_in_top5_pct": 100.0 * in_top5 / n_steps,
            "top5_overlap_pct": 100.0 * top5_ov / (5 * n_steps),
            "top5_exact_set_pct": 100.0 * top5_ex / n_steps,
            "exact_kld_mean": sum(exact_klds) / n_steps,
            "exact_kld_median": statistics.median(exact_klds),
            "exact_kld_p90": percentile(exact_klds, 90),
            "exact_kld_p99": percentile(exact_klds, 99),
            "exact_kld_max": max(exact_klds),
            "approx_top20_kld_mean": sum(approx_klds) / n_steps,
            "approx_top20_kld_p99": percentile(approx_klds, 99),
            "greedy_prefix": g_match,
            "greedy_len": n_steps,
        })

    if args.expected_prompts > 0 and len(rows) != args.expected_prompts:
        print(f"FATAL: analyzed {len(rows)} prompts, expected {args.expected_prompts}", file=sys.stderr)
        sys.exit(1)

    print(f"=== EXACT FULL-VOCAB KLD (FP64, V={args.vocab}): {args.cand_tf_prefix} vs {args.ref_prefix} ({len(rows)} prompts <= {args.max_prompt_tokens} tok) ===")
    if excluded:
        print("Excluded (> max_prompt_tokens): " + ", ".join(f"{e['id']}({e['prompt_tokens']} tok)" for e in excluded))
    print(f"{'Prompt':<8} {'Cat':<12} {'Pos':>4} {'Top1%':>7} {'InTop5':>7} {'T5Ovlp':>7} {'ExMean':>9} {'ExMed':>9} {'ExP90':>9} {'ExP99':>9} {'ExMax':>9} {'Appx20':>9} {'Greedy':>8}")
    for r in rows:
        gp = f"{r['greedy_prefix']}/{r['greedy_len']}" if r["greedy_prefix"] is not None else "-"
        print(
            f"{r['id']:<8} {r['category']:<12} {r['pos']:>4} "
            f"{r['top1_pct']:>6.2f}% {r['top1_in_top5_pct']:>6.2f}% {r['top5_overlap_pct']:>6.2f}% "
            f"{r['exact_kld_mean']:>9.5f} {r['exact_kld_median']:>9.5f} {r['exact_kld_p90']:>9.5f} "
            f"{r['exact_kld_p99']:>9.5f} {r['exact_kld_max']:>9.5f} {r['approx_top20_kld_mean']:>9.5f} {gp:>8}"
        )

    print("\n--- By Category (Exact FP64 KLD vs KLD approx. top-20) ---")
    print(f"{'Category':<14} {'Pos':>5} {'Top1%':>7} {'InTop5':>7} {'T5Ovlp':>7} {'ExMean':>9} {'ExMed':>9} {'ExP90':>9} {'ExP99':>9} {'ExMax':>9} {'Appx20':>9}")
    for cat, cs in cat_stats.items():
        n = cs["pos"]
        print(
            f"{cat:<14} {n:>5} {100*cs['top1']/n:>6.2f}% {100*cs['in_top5']/n:>6.2f}% {100*cs['top5_ov']/(5*n):>6.2f}% "
            f"{sum(cs['ekld'])/n:>9.5f} {statistics.median(cs['ekld']):>9.5f} {percentile(cs['ekld'],90):>9.5f} "
            f"{percentile(cs['ekld'],99):>9.5f} {max(cs['ekld']):>9.5f} {sum(cs['akld'])/n:>9.5f}"
        )

    ex_mean = sum(all_exact_kld) / tot_pos
    ex_med = statistics.median(all_exact_kld)
    ex_p90 = percentile(all_exact_kld, 90)
    ex_p99 = percentile(all_exact_kld, 99)
    ex_max = max(all_exact_kld)
    ap_mean = sum(all_approx_kld) / tot_pos
    ap_p99 = percentile(all_approx_kld, 99)
    ap_max = max(all_approx_kld)

    print("\n--- GLOBAL ---")
    print(f"Prompts: {len(rows)} (excluded={len(excluded)})  Positions: {tot_pos}  Vocab: {args.vocab}")
    print(
        f"Top-1: {100*tot_top1/tot_pos:.2f}% ({tot_top1}/{tot_pos})  "
        f"Ref-Top1-in-Cand-Top5: {100*tot_in_top5/tot_pos:.2f}%  "
        f"Top5-Overlap: {100*tot_top5_ov/(5*tot_pos):.2f}%  "
        f"Same-Top5-Set: {100*tot_top5_exact/tot_pos:.2f}%"
    )
    print(
        f"EXACT KLD (FP64):    mean={ex_mean:.5f}  median={ex_med:.5f}  "
        f"p90={ex_p90:.5f}  p99={ex_p99:.5f}  max={ex_max:.5f}"
    )
    print(
        f"KLD approx. top-20:  mean={ap_mean:.5f}  p99={ap_p99:.5f}  max={ap_max:.5f}"
    )
    if greedy_count:
        print(
            f"Greedy parity: exact={greedy_exact}/{greedy_count}, "
            f"prefix={sum(greedy_prefix_lens)}/{greedy_tot_ref} ({100*sum(greedy_prefix_lens)/greedy_tot_ref:.2f}%), "
            f"mean_first_diff={statistics.mean(greedy_prefix_lens):.1f}, "
            f"median_first_diff={statistics.median(greedy_prefix_lens):.1f}"
        )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({
                "ref": args.ref_prefix,
                "cand_tf": args.cand_tf_prefix,
                "cand_free": args.cand_free_prefix,
                "vocab": args.vocab,
                "max_prompt_tokens": args.max_prompt_tokens,
                "excluded": excluded,
                "global": {
                    "prompts": len(rows),
                    "positions": tot_pos,
                    "top1_agree": tot_top1,
                    "top1_pct": 100.0 * tot_top1 / tot_pos,
                    "ref_top1_in_cand_top5_pct": 100.0 * tot_in_top5 / tot_pos,
                    "top5_overlap_pct": 100.0 * tot_top5_ov / (5 * tot_pos),
                    "top5_exact_set_pct": 100.0 * tot_top5_exact / tot_pos,
                    "exact_kld_mean": ex_mean,
                    "exact_kld_median": ex_med,
                    "exact_kld_p90": ex_p90,
                    "exact_kld_p99": ex_p99,
                    "exact_kld_max": ex_max,
                    "approx_top20_kld_mean": ap_mean,
                    "approx_top20_kld_p99": ap_p99,
                    "approx_top20_kld_max": ap_max,
                    "greedy_exact_prompts": greedy_exact,
                    "greedy_total_prompts": greedy_count,
                    "greedy_prefix_tokens": sum(greedy_prefix_lens),
                    "greedy_total_ref_tokens": greedy_tot_ref,
                    "greedy_mean_prefix": statistics.mean(greedy_prefix_lens) if greedy_prefix_lens else 0.0,
                    "greedy_median_prefix": statistics.median(greedy_prefix_lens) if greedy_prefix_lens else 0.0,
                },
                "rows": rows,
            }, f, indent=2)


if __name__ == "__main__":
    main()
