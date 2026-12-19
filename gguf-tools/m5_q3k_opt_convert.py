#!/usr/bin/env python3
"""GPU-accelerated Optimal Q3_K + Full-Hessian GPTQ + Coordinate Descent
converter and held-out validator for Mistral 5 Nano routed experts.

Produces a GGUF with IDENTICAL tensor names, shapes, types, and byte size to
nano-q8d-q3k-imx.gguf (Q8_0 dense + Q3_K routed experts), with zero changes
to the ds4 runtime.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mistral5_convert as m5


class GptqV2Cfg(ctypes.Structure):
    _fields_ = [
        ("up_relu2_jac_w",      ctypes.c_int),
        ("up_nl_sweeps",        ctypes.c_int),
        ("up_nl_max_tok",       ctypes.c_int),
        ("up_nl_polish_scales", ctypes.c_int),
        ("up_nl_reg",           ctypes.c_float),
        ("layer_prior_tau",     ctypes.c_float),
        ("gptaq_min_n",         ctypes.c_int),
        ("gptaq_c_shrink",      ctypes.c_float),
        ("gptaq_damp",          ctypes.c_float),
        ("gptaq_n0",            ctypes.c_float),
    ]


class GptqLib:
    def __init__(self, lib_path: str | None = None):
        if lib_path is None:
            lib_path = os.path.join(HERE, "libm5_q3k_gptq.so")
        lib = ctypes.CDLL(lib_path)

        lib.m5_gptq_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.m5_gptq_init.restype = ctypes.c_int
        lib.m5_gptq_free.argtypes = []
        lib.m5_gptq_free.restype = None

        lib.m5_acts_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.m5_acts_load.restype = ctypes.c_void_p
        lib.m5_acts_free.argtypes = [ctypes.c_void_p]
        lib.m5_acts_free.restype = None
        lib.m5_acts_expert_count.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.m5_acts_expert_count.restype = ctypes.c_int

        lib.m5_gptq_set_layer_prior.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
        lib.m5_gptq_set_layer_prior.restype = ctypes.c_int
        lib.m5_gptq_clear_layer_prior.argtypes = []
        lib.m5_gptq_clear_layer_prior.restype = None

        lib.m5_gptq_process_layer_expert.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ]
        lib.m5_gptq_process_layer_expert.restype = ctypes.c_int

        lib.m5_gptq_process_layer_expert_v2.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.POINTER(GptqV2Cfg),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ]
        lib.m5_gptq_process_layer_expert_v2.restype = ctypes.c_int

        lib.m5_gptq_quantize_uniform_mxfp4.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.m5_gptq_quantize_uniform_mxfp4.restype = ctypes.c_int

        lib.m5_gptq_get_last_Q.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        lib.m5_gptq_get_last_Q.restype = ctypes.c_int

        self.lib = lib


def read_gguf_tensor_offsets(path: str) -> tuple[dict[str, tuple[tuple[int, ...], int, int]], int]:
    """Parse a GGUF v3 header and return ({name: (shape, qtype, abs_offset)}, file_size)."""
    fsz = os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            m5.fail(f"Not a GGUF file: {path}")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            m5.fail(f"Unsupported GGUF version {ver} in {path}")
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def rstr() -> bytes:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n)

        def read_val(t: int):
            if t == 8:
                return rstr()
            if t == 9:
                at, n = struct.unpack("<IQ", f.read(12))
                for _ in range(n):
                    read_val(at)
                return None
            if t == 4:
                return struct.unpack("<I", f.read(4))[0]
            f.read(sizes[t])
            return None

        alignment = 32
        for _ in range(nkv):
            k = rstr().decode("utf-8", errors="replace")
            (t,) = struct.unpack("<I", f.read(4))
            val = read_val(t)
            if k == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        raw_tens = []
        for _ in range(nt):
            name = rstr().decode("utf-8")
            (nd,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            qt, rel_off = struct.unpack("<IQ", f.read(12))
            raw_tens.append((name, shape, qt, rel_off))

        data_start = ((f.tell() + alignment - 1) // alignment) * alignment

    tens = {name: (shape, qt, data_start + rel_off) for name, shape, qt, rel_off in raw_tens}
    return tens, fsz


def parse_acts_meta(acts_dir: str) -> tuple[dict, dict[int, int]]:
    """Returns (meta_kv, blk_il_to_slot)."""
    meta_path = os.path.join(acts_dir, "meta.txt")
    if not os.path.isfile(meta_path):
        m5.fail(f"Missing activation metadata: {meta_path}")
    meta: dict[str, int] = {}
    blk_to_slot: dict[int, int] = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k] = int(v)
            elif line.startswith("layer "):
                parts = line.split()
                if len(parts) != 3:
                    m5.fail(f"Malformed layer line in {meta_path}: {line!r}")
                slot, il = int(parts[1]), int(parts[2])
                if il in blk_to_slot:
                    m5.fail(f"Duplicate blk {il} in {meta_path}")
                blk_to_slot[il] = slot
    return meta, blk_to_slot


def validate_acts_dir(
    acts_dir: str,
    blocks: list[dict],
    cfg: dict,
    min_total_tokens: int,
    min_coverage: float,
    allow_incomplete: bool = False,
) -> tuple[dict, dict[int, int]]:
    """Strict validation of activation calibration directory (28 layers/slots, dims, file sizes, tokens, coverage)."""
    meta, blk_to_slot = parse_acts_meta(acts_dir)
    required_keys = ("n_moe", "n_expert", "latent_dim", "top_k", "prompts", "tokens")
    for k in required_keys:
        if k not in meta:
            m5.fail(f"Missing required key {k!r} in {acts_dir}/meta.txt")

    expected_moe_blks = [b["blk"] for b in blocks if b["ffn"] == "E"]
    LD = cfg["expert_latent_dim"]
    NE = cfg["n_experts"]
    TOPK = cfg["top_k"]

    if meta["n_moe"] != len(expected_moe_blks):
        m5.fail(f"n_moe mismatch: meta={meta['n_moe']} expected={len(expected_moe_blks)}")
    if meta["n_expert"] != NE:
        m5.fail(f"n_expert mismatch: meta={meta['n_expert']} expected={NE}")
    if meta["latent_dim"] != LD:
        m5.fail(f"latent_dim mismatch: meta={meta['latent_dim']} expected={LD}")
    if meta["top_k"] != TOPK:
        m5.fail(f"top_k mismatch: meta={meta['top_k']} expected={TOPK}")

    if sorted(blk_to_slot.keys()) != sorted(expected_moe_blks):
        missing = sorted(set(expected_moe_blks) - set(blk_to_slot.keys()))
        extra = sorted(set(blk_to_slot.keys()) - set(expected_moe_blks))
        m5.fail(f"MoE layer mapping mismatch: missing={missing} extra={extra}")
    if sorted(blk_to_slot.values()) != list(range(len(expected_moe_blks))):
        m5.fail(f"Slot indices not contiguous 0..{len(expected_moe_blks)-1}: {sorted(blk_to_slot.values())}")

    tokens = meta["tokens"]
    prompts = meta["prompts"]
    if tokens <= 0 or prompts <= 0:
        m5.fail(f"Invalid prompts={prompts} or tokens={tokens} in {acts_dir}/meta.txt")

    if not allow_incomplete:
        if meta.get("stopped_early", 0) != 0:
            m5.fail(f"Calibration stopped early (stopped_early={meta.get('stopped_early')}, tokens={tokens})")
        if tokens < min_total_tokens:
            m5.fail(f"Insufficient calibration tokens: got {tokens}, required >= {min_total_tokens}")
        exp_prompts = meta.get("expected_prompts")
        max_tok = meta.get("max_tokens", 0)
        if exp_prompts is not None:
            hit_token_cap = (max_tok > 0 and tokens >= max_tok)
            if not hit_token_cap and prompts != exp_prompts:
                m5.fail(
                    f"Calibration prompt count mismatch: processed {prompts} != expected {exp_prompts} "
                    f"(and did not hit max_tokens={max_tok})"
                )

    rec_bytes = (LD + 2 * TOPK) * 2
    expected_file_bytes = tokens * rec_bytes
    for slot in range(len(expected_moe_blks)):
        fpath = os.path.join(acts_dir, f"layer_{slot:02d}.bin")
        if not os.path.isfile(fpath):
            m5.fail(f"Missing activation file: {fpath}")
        fsz = os.path.getsize(fpath)
        if fsz != expected_file_bytes:
            m5.fail(
                f"File size mismatch for {fpath}: got {fsz} B, expected {expected_file_bytes} B "
                f"(tokens={tokens} * rec_bytes={rec_bytes})"
            )

    # Check expert coverage from .counts file (fail loudly if missing or below min_coverage)
    counts_candidates = [
        p for p in (
            os.path.join(acts_dir, "calib_350k.dat.counts"),
            os.path.join(acts_dir, "calib.dat.counts"),
        )
        if os.path.isfile(p)
    ]
    if not counts_candidates:
        # Also search any *.counts in acts_dir
        counts_candidates = sorted(
            os.path.join(acts_dir, fn) for fn in os.listdir(acts_dir) if fn.endswith(".counts")
        )
    if not counts_candidates:
        m5.fail(f"Missing expert counts file (*.counts) in {acts_dir}")

    counts_path = counts_candidates[0]
    n_rows = 0
    seen = 0
    ge_min = 0
    with open(counts_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 3:
                m5.fail(f"Malformed line in {counts_path}: {line!r}")
            cnt = int(parts[2])
            n_rows += 1
            if cnt > 0:
                seen += 1
            if cnt >= 8:
                ge_min += 1
    expected_rows = len(expected_moe_blks) * NE
    if n_rows != expected_rows:
        m5.fail(f"Counts file {counts_path} has {n_rows} entries, expected {expected_rows}")
    cov = seen / expected_rows
    if not allow_incomplete and cov < min_coverage:
        m5.fail(f"Expert coverage too low: {seen}/{expected_rows} ({100*cov:.2f}%) < {100*min_coverage:.2f}%")
    print(
        f"[acts-check] OK: {len(expected_moe_blks)} layers, dims=({NE},{LD},k={TOPK}), "
        f"prompts={prompts}, tokens={tokens}, coverage={seen}/{expected_rows} ({100*cov:.2f}%), "
        f">=8: {ge_min}/{expected_rows} ({100*ge_min/expected_rows:.2f}%)",
        flush=True,
    )
    return meta, blk_to_slot


def verify_q3k_bit_parity(
    gptq: GptqLib,
    store: m5.SafetensorsStore,
    acts_dir: str,
    blocks: list[dict],
    cfg: dict,
    blk_to_slot: dict[int, int],
) -> None:
    """Exact CPU vs GPU dequantization parity for BOTH UP and DOWN across multiple experts
    and modes (1=GPTQ, 2=GPTQ+CD+scale polish), plus 2-run byte-for-byte determinism check."""
    import array
    import math

    qlib = ctypes.CDLL(os.path.join(HERE, "libds4quants.so"))
    qlib.ds4q_dequantize_q3_k_row.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]

    LD, FE, NE, TOPK = cfg["expert_latent_dim"], cfg["expert_hidden_dim"], cfg["n_experts"], cfg["top_k"]
    blk_to_lid = {b["blk"]: b["layer_id"] for b in blocks}
    test_blks = [5, 21]
    exp_bytes_up = FE * (LD // 256) * 110
    exp_bytes_dn = LD * (FE // 256) * 110
    nW = FE * LD

    gpu_q_up = (ctypes.c_float * nW)()
    gpu_q_dn = (ctypes.c_float * nW)()
    cpu_row_up = (ctypes.c_float * LD)()
    cpu_row_dn = (ctypes.c_float * FE)()

    max_diff_up_all = 0.0
    max_diff_dn_all = 0.0
    checked_cases = 0

    for il in test_blks:
        slot = blk_to_slot[il]
        lp = f"layers.{blk_to_lid[il]}"
        acts = gptq.lib.m5_acts_load(
            os.path.join(acts_dir, f"layer_{slot:02d}.bin").encode(), LD, TOPK, NE, 16384
        )
        assert acts, f"failed to load layer_{slot:02d}.bin"
        # Pick 2 experts: one with many samples and one with moderate/few samples
        counts = sorted((gptq.lib.m5_acts_expert_count(acts, e), e) for e in range(NE))
        valid = [e for cnt, e in counts if cnt >= 20]
        assert len(valid) >= 2, f"Not enough active experts in slot {slot}"
        test_exps = [valid[len(valid) // 4], valid[-1]]

        # Set leak-free layer prior for v2 parity cases
        assert gptq.lib.m5_gptq_set_layer_prior(acts, 65536, 0.2) == 0

        v2_test_cfg = GptqV2Cfg(
            up_relu2_jac_w=2,
            up_nl_sweeps=2,
            up_nl_max_tok=2048,
            up_nl_polish_scales=2,
            up_nl_reg=0.01,
            layer_prior_tau=256.0,
            gptaq_min_n=32,
            gptaq_c_shrink=0.50,
            gptaq_damp=0.05,
            gptaq_n0=256.0,
        )

        for e in test_exps:
            up_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight")
            up_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight_scale")
            dn_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight")
            dn_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight_scale")

            test_modes = (
                (1, 0, 0, 0.0, None),
                (2, 2, 1, 0.0, None),
                (3, 2, 0, 0.65, ctypes.byref(v2_test_cfg)),
            )
            for mode, cd_sw, pol, ga, v2_ptr in test_modes:
                up_q3k = bytearray(exp_bytes_up)
                dn_q3k = bytearray(exp_bytes_dn)
                stats1 = (ctypes.c_double * 6)()
                rc = gptq.lib.m5_gptq_process_layer_expert_v2(
                    acts, e, up_p, up_s, dn_p, dn_s, 0.2,
                    mode, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, cd_sw, pol, ga, cfg["sqrelu_clamp"], 8,
                    v2_ptr,
                    ctypes.cast((ctypes.c_char * len(up_q3k)).from_buffer(up_q3k), ctypes.c_void_p),
                    ctypes.cast((ctypes.c_char * len(dn_q3k)).from_buffer(dn_q3k), ctypes.c_void_p),
                    stats1,
                )
                assert rc == 0, f"m5_gptq_process_layer_expert_v2 failed rc={rc}"

                # Fetch exact GPU float matrices d_Q_up and d_Q_dn
                assert gptq.lib.m5_gptq_get_last_Q(gpu_q_up, gpu_q_dn) == 0

                # Exact CPU decode vs GPU d_Q_up across ALL FE=4096 rows (and check finiteness)
                up_bytes = bytes(up_q3k)
                row_b_up = (LD // 256) * 110
                gpu_up_arr = array.array("f")
                gpu_up_arr.frombytes(ctypes.string_at(gpu_q_up, nW * 4))
                max_up = 0.0
                for r in range(FE):
                    qlib.ds4q_dequantize_q3_k_row(up_bytes[r * row_b_up : (r + 1) * row_b_up], cpu_row_up, LD)
                    base = r * LD
                    for c in range(LD):
                        cv = cpu_row_up[c]
                        gv = gpu_up_arr[base + c]
                        if not (math.isfinite(cv) and math.isfinite(gv)):
                            m5.fail(f"Non-finite value in UP blk.{il} exp.{e} mode={mode} r={r} c={c}")
                        diff = abs(cv - gv)
                        if diff > max_up:
                            max_up = diff

                # Exact CPU decode vs GPU d_Q_dn across ALL LD=768 rows
                dn_bytes = bytes(dn_q3k)
                row_b_dn = (FE // 256) * 110
                gpu_dn_arr = array.array("f")
                gpu_dn_arr.frombytes(ctypes.string_at(gpu_q_dn, nW * 4))
                max_dn = 0.0
                for r in range(LD):
                    qlib.ds4q_dequantize_q3_k_row(dn_bytes[r * row_b_dn : (r + 1) * row_b_dn], cpu_row_dn, FE)
                    base = r * FE
                    for c in range(FE):
                        cv = cpu_row_dn[c]
                        gv = gpu_dn_arr[base + c]
                        if not (math.isfinite(cv) and math.isfinite(gv)):
                            m5.fail(f"Non-finite value in DOWN blk.{il} exp.{e} mode={mode} r={r} c={c}")
                        diff = abs(cv - gv)
                        if diff > max_dn:
                            max_dn = diff

                if max_up > 1e-6 or max_dn > 1e-6:
                    m5.fail(
                        f"CPU vs GPU Q3_K parity FAILED blk.{il} exp.{e} mode={mode}: "
                        f"max_diff_up={max_up:.3e} max_diff_dn={max_dn:.3e}"
                    )
                max_diff_up_all = max(max_diff_up_all, max_up)
                max_diff_dn_all = max(max_diff_dn_all, max_dn)

                # Determinism check: run a 2nd time and verify byte-exact equality!
                up_q3k_2 = bytearray(exp_bytes_up)
                dn_q3k_2 = bytearray(exp_bytes_dn)
                stats2 = (ctypes.c_double * 6)()
                rc2 = gptq.lib.m5_gptq_process_layer_expert_v2(
                    acts, e, up_p, up_s, dn_p, dn_s, 0.2,
                    mode, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, cd_sw, pol, ga, cfg["sqrelu_clamp"], 8,
                    v2_ptr,
                    ctypes.cast((ctypes.c_char * len(up_q3k_2)).from_buffer(up_q3k_2), ctypes.c_void_p),
                    ctypes.cast((ctypes.c_char * len(dn_q3k_2)).from_buffer(dn_q3k_2), ctypes.c_void_p),
                    stats2,
                )
                assert rc2 == 0, f"determinism run 2 failed rc={rc2}"
                if up_q3k != up_q3k_2 or dn_q3k != dn_q3k_2:
                    m5.fail(f"NON-DETERMINISM detected blk.{il} exp.{e} mode={mode}!")
                checked_cases += 1
        gptq.lib.m5_gptq_clear_layer_prior()
        gptq.lib.m5_acts_free(acts)

    print(
        f"[self-test] PASS: {checked_cases} (layer,expert,mode) cases verified — "
        f"CPU vs GPU exact parity max_abs_diff UP={max_diff_up_all:.3e} DOWN={max_diff_dn_all:.3e}, "
        f"2-run byte-exact determinism OK!",
        flush=True,
    )


def run_tune(args) -> None:
    cfg = m5.parse_checkpoint_config(args.src)
    blocks = m5.parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    store = m5.SafetensorsStore(args.src)
    gptq = GptqLib()
    LD, FE, NE, TOPK = cfg["expert_latent_dim"], cfg["expert_hidden_dim"], cfg["n_experts"], cfg["top_k"]
    assert gptq.lib.m5_gptq_init(LD, FE, 4096) == 0

    meta, blk_to_slot = validate_acts_dir(
        args.acts_dir, blocks, cfg, args.min_total_tokens, args.min_coverage,
        allow_incomplete=args.allow_incomplete_acts,
    )
    slot_to_blk = {v: k for k, v in blk_to_slot.items()}
    blk_to_lid = {b["blk"]: b["layer_id"] for b in blocks}

    verify_q3k_bit_parity(gptq, store, args.acts_dir, blocks, cfg, blk_to_slot)
    if args.self_test_only:
        gptq.lib.m5_gptq_free()
        store.close()
        return

    # Sample 3 representative layers (early, mid, late) x 24 experts (mix of frequent & rare experts!)
    test_slots = [0, 13, 27]
    print(f"\n=== Held-Out Validation Sweep (80/20 split, slots={test_slots}, {args.tune_experts} experts/layer) ===")

    configs = [
        # (name, mode, damp_up, damp_dn, sh_up, sh_dn, w_up, qup_hdn, dyn_s, schur_w, cd_sw, polish, gptaq)
        ("diag_opt_unw_up",       0, 0.01, 0.01, 0.00, 0.00, 0, 0, 0, 0, 0, 0, 0.00),
        ("diag_opt_w_up",         0, 0.01, 0.01, 0.00, 0.00, 1, 0, 0, 0, 0, 0, 0.00),
        ("gptq_d01_sh0",          1, 0.01, 0.01, 0.00, 0.00, 1, 1, 1, 1, 0, 0, 0.00),
        ("gptq_d01_sh025",        1, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, 0, 0, 0.00),
        ("gptq_d01_sh050",        1, 0.01, 0.01, 0.25, 0.50, 1, 1, 1, 1, 0, 0, 0.00),
        ("gptq_d05_sh025",        1, 0.05, 0.05, 0.25, 0.25, 1, 1, 1, 1, 0, 0, 0.00),
        ("gptq_d01_sh025_hii",    1, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 0, 0, 0, 0.00),
        ("gptq_d01_sh025_nodyn",  1, 0.01, 0.01, 0.25, 0.25, 1, 1, 0, 1, 0, 0, 0.00),
        ("gptq_cd2_nop",          2, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, 2, 0, 0.00),
        ("gptq_cd2_pol",          2, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, 2, 1, 0.00),
        ("gptq_cd3_pol",          2, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, 3, 1, 0.00),
        ("gptq_cd2_pol_sh010",    2, 0.01, 0.01, 0.10, 0.10, 1, 1, 1, 1, 2, 1, 0.00),
        ("gptq_cd2_pol_sh050",    2, 0.01, 0.01, 0.25, 0.50, 1, 1, 1, 1, 2, 1, 0.00),
        ("gptq_cd2_pol_d02",      2, 0.02, 0.02, 0.25, 0.25, 1, 1, 1, 1, 2, 1, 0.00),
        ("gptaq_a025",            3, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, 2, 1, 0.25),
        ("gptaq_a050",            3, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, 2, 1, 0.50),
        ("gptaq_a100",            3, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, 2, 1, 1.00),
    ]

    # Preload activations & expert weights for the sampled experts
    loaded = []
    for slot in test_slots:
        il = slot_to_blk[slot]
        lid = blk_to_lid[il]
        lp = f"layers.{lid}"
        acts = gptq.lib.m5_acts_load(os.path.join(args.acts_dir, f"layer_{slot:02d}.bin").encode(), LD, TOPK, NE, 32768)
        assert acts
        # Pick stratified experts across sample counts (from rare to frequent)
        counts = sorted((gptq.lib.m5_acts_expert_count(acts, e), e) for e in range(NE))
        valid = [e for cnt, e in counts if cnt >= 50]
        step = max(1, len(valid) // args.tune_experts)
        sel = [valid[min(len(valid) - 1, i * step)] for i in range(args.tune_experts)]
        exps = []
        for e in sel:
            up_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight")
            up_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight_scale")
            dn_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight")
            dn_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight_scale")
            exps.append((e, up_p, up_s, dn_p, dn_s))
        loaded.append((slot, il, acts, exps))

    # Also compute D8-imx baseline (libds4quants.so OPT=0 with empirical diag(H)) for reference?
    # Better: compare everything on the EXACT same held-out tokens!
    print(f"{'Config':<22} {'UP_relMSE':>10} {'DN_relMSE':>10} {'E2E_relMSE':>11} {'Time_s':>7}")
    stats = (ctypes.c_double * 6)()
    for cfg_row in configs:
        name, mode, dup, ddn, shup, shdn, wup, quph, dyns, schw, cdsw, pol, ga = cfg_row
        tot = [0.0] * 6
        t0 = time.time()
        for slot, il, acts, exps in loaded:
            for e, up_p, up_s, dn_p, dn_s in exps:
                rc = gptq.lib.m5_gptq_process_layer_expert(
                    acts, e, up_p, up_s, dn_p, dn_s, 0.2,
                    mode, dup, ddn, shup, shdn, wup, quph, dyns, schw, cdsw, pol, ga,
                    cfg["sqrelu_clamp"], 8, None, None, stats,
                )
                assert rc == 0
                for i in range(6):
                    tot[i] += stats[i]
        dt = time.time() - t0
        up_m = tot[0] / max(tot[1], 1e-12)
        dn_m = tot[2] / max(tot[3], 1e-12)
        e2_m = tot[4] / max(tot[5], 1e-12)
        print(f"{name:<22} {up_m:>10.6f} {dn_m:>10.6f} {e2_m:>11.6f} {dt:>7.2f}", flush=True)

    for _, _, acts, _ in loaded:
        gptq.lib.m5_acts_free(acts)
    gptq.lib.m5_gptq_free()
    store.close()


def _make_v2_cfg_from_args(args) -> GptqV2Cfg:
    return GptqV2Cfg(
        up_relu2_jac_w=args.up_relu2_jac_w,
        up_nl_sweeps=args.up_nl_sweeps,
        up_nl_max_tok=args.up_nl_max_tok,
        up_nl_polish_scales=args.up_nl_polish_scales,
        up_nl_reg=args.up_nl_reg,
        layer_prior_tau=args.layer_prior_tau,
        gptaq_min_n=args.gptaq_min_n,
        gptaq_c_shrink=args.gptaq_c_shrink,
        gptaq_damp=args.gptaq_damp,
        gptaq_n0=args.gptaq_n0,
    )


def run_tune_v2(args) -> None:
    """Comprehensive v2 held-out validation sweep on the EXACT same 80/20 split,
    slots=[0, 13, 27], 24 stratified experts/layer as tune_350k.log, keeping the
    exact nano-q8d-q3k-opt.gguf config as v1_control and reporting Rare (<2048)
    and Frequent (>=2048) E2E MSE separately, plus an ultra-rare cohort."""
    cfg = m5.parse_checkpoint_config(args.src)
    blocks = m5.parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    store = m5.SafetensorsStore(args.src)
    gptq = GptqLib()
    LD, FE, NE, TOPK = cfg["expert_latent_dim"], cfg["expert_hidden_dim"], cfg["n_experts"], cfg["top_k"]
    assert gptq.lib.m5_gptq_init(LD, FE, 4096) == 0

    meta, blk_to_slot = validate_acts_dir(
        args.acts_dir, blocks, cfg, args.min_total_tokens, args.min_coverage,
        allow_incomplete=args.allow_incomplete_acts,
    )
    slot_to_blk = {v: k for k, v in blk_to_slot.items()}
    blk_to_lid = {b["blk"]: b["layer_id"] for b in blocks}

    verify_q3k_bit_parity(gptq, store, args.acts_dir, blocks, cfg, blk_to_slot)

    test_slots = [0, 13, 27]
    loaded = []
    ultra_loaded = []
    n_rare_main = 0
    n_freq_main = 0
    for slot in test_slots:
        il = slot_to_blk[slot]
        lid = blk_to_lid[il]
        lp = f"layers.{lid}"
        acts = gptq.lib.m5_acts_load(os.path.join(args.acts_dir, f"layer_{slot:02d}.bin").encode(), LD, TOPK, NE, 32768)
        assert acts
        counts = sorted((gptq.lib.m5_acts_expert_count(acts, e), e) for e in range(NE))
        valid = [(cnt, e) for cnt, e in counts if cnt >= 50]
        step = max(1, len(valid) // args.tune_experts)
        sel = [valid[min(len(valid) - 1, i * step)] for i in range(args.tune_experts)]
        exps = []
        for cnt, e in sel:
            n_tr = cnt - int(cnt * 0.2)
            if n_tr < 2048:
                n_rare_main += 1
            else:
                n_freq_main += 1
            up_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight")
            up_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight_scale")
            dn_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight")
            dn_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight_scale")
            exps.append((e, n_tr, up_p, up_s, dn_p, dn_s))
        loaded.append((slot, il, acts, exps))

        # Ultra-rare cohort: 20 <= count < 256 (so N_train in [16, 204], N_val in [4, 51])
        ur_valid = [(cnt, e) for cnt, e in counts if 20 <= cnt < 256]
        ur_sel = ur_valid[:12]
        ur_exps = []
        for cnt, e in ur_sel:
            n_tr = cnt - int(cnt * 0.2)
            up_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight")
            up_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight_scale")
            dn_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight")
            dn_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight_scale")
            ur_exps.append((e, n_tr, up_p, up_s, dn_p, dn_s))
        ultra_loaded.append((slot, il, acts, ur_exps))

    # Each row: (name, mode, dup, ddn, shup, shdn, cd, pol, ga, v2_dict)
    def mk(
        name, ga=0.65, shup=0.10, shdn=0.50, cd=2, pol=0, dup=0.01, ddn=0.01,
        jac=0, nl=0, nl_tok=2048, nl_pol=0, nl_reg=0.01,
        tau=0.0, min_n=2048, csh=0.0, gdamp=0.0, n0=0.0,
    ):
        v2 = GptqV2Cfg(
            up_relu2_jac_w=jac, up_nl_sweeps=nl, up_nl_max_tok=nl_tok,
            up_nl_polish_scales=nl_pol, up_nl_reg=nl_reg,
            layer_prior_tau=tau, gptaq_min_n=min_n,
            gptaq_c_shrink=csh, gptaq_damp=gdamp, gptaq_n0=n0,
        )
        return (name, 3, dup, ddn, shup, shdn, cd, pol, ga, v2)

    configs = [
        # Exact witness = nano-q8d-q3k-opt.gguf (KLD = 0.03619)
        mk("v1_control"),
        # Axis 1: Rare-expert C0-continuous GPTAQ alone (N_train < 2048, zero change for N>=2048)
        mk("rare_gptaq_c0",      min_n=32, csh=0.00, gdamp=0.02, n0=128.0),
        mk("rare_gptaq_c50",     min_n=32, csh=0.50, gdamp=0.02, n0=128.0),
        mk("rare_gptaq_c75",     min_n=32, csh=0.75, gdamp=0.05, n0=256.0),
        mk("rare_gptaq_c50_a70", min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.70),
        # Axis 2: Fast full-Hessian-regularized exact ReLU^2 NL-CD on UP (sweep nl_reg & M)
        mk("nl2_2k_hr010",       nl=2, nl_tok=2048, nl_pol=0, nl_reg=0.10),
        mk("nl2_2k_hr025",       nl=2, nl_tok=2048, nl_pol=0, nl_reg=0.25),
        mk("nl2_2k_hr050",       nl=2, nl_tok=2048, nl_pol=0, nl_reg=0.50),
        mk("nl2_2k_hr100",       nl=2, nl_tok=2048, nl_pol=0, nl_reg=1.00),
        mk("nl2_2k_hr200",       nl=2, nl_tok=2048, nl_pol=0, nl_reg=2.00),
        mk("nl2_4k_hr025",       nl=2, nl_tok=4096, nl_pol=0, nl_reg=0.25),
        mk("nl2_4k_hr050",       nl=2, nl_tok=4096, nl_pol=0, nl_reg=0.50),
        mk("nl2_4k_hr100",       nl=2, nl_tok=4096, nl_pol=0, nl_reg=1.00),
        mk("nl2_4k_hr050_p1",    nl=2, nl_tok=4096, nl_pol=1, nl_reg=0.50),
        mk("nl2_4k_hr050_p2",    nl=2, nl_tok=4096, nl_pol=2, nl_reg=0.50),
        mk("nl3_4k_hr050_p2",    nl=3, nl_tok=4096, nl_pol=2, nl_reg=0.50),
        mk("nl2_2k_hr050_p2",    nl=2, nl_tok=2048, nl_pol=2, nl_reg=0.50),
        # Axis 3: Combined ReLU^2-aware UP (full-H reg) + joint smooth DOWN GPTAQ + dead-expert layer prior
        mk("v2_2k_hr050_p1",     nl=2, nl_tok=2048, nl_pol=1, nl_reg=0.50, tau=1.0, min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.65),
        mk("v2_4k_hr025_p2",     nl=2, nl_tok=4096, nl_pol=2, nl_reg=0.25, tau=1.0, min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.65),
        mk("v2_4k_hr050_p2",     nl=2, nl_tok=4096, nl_pol=2, nl_reg=0.50, tau=1.0, min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.65),
        mk("v2_4k_hr100_p2",     nl=2, nl_tok=4096, nl_pol=2, nl_reg=1.00, tau=1.0, min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.65),
        mk("v2_4k_hr050_a70",    nl=2, nl_tok=4096, nl_pol=2, nl_reg=0.50, tau=1.0, min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.70),
        mk("v2_4k_hr050_a75",    nl=2, nl_tok=4096, nl_pol=2, nl_reg=0.50, tau=1.0, min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.75),
        mk("v2_4k_hr050_a80",    nl=2, nl_tok=4096, nl_pol=2, nl_reg=0.50, tau=1.0, min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.80),
        mk("v2_4k_hr050_c0_a75", nl=2, nl_tok=4096, nl_pol=2, nl_reg=0.50, tau=1.0, min_n=32, csh=0.00, gdamp=0.02, n0=128.0, ga=0.75),
        mk("v2_4k_nl3_hr050",    nl=3, nl_tok=4096, nl_pol=2, nl_reg=0.50, tau=1.0, min_n=32, csh=0.50, gdamp=0.02, n0=128.0, ga=0.75),
    ]

    n_total_exps = sum(len(x[3]) for x in loaded)
    print(
        f"\n=== Held-Out Validation Sweep v2 (80/20 split, slots={test_slots}, "
        f"{n_total_exps} experts: {n_rare_main} rare N_tr<2048 + {n_freq_main} freq N_tr>=2048) ===",
        flush=True,
    )
    print(
        f"{'Config':<20} {'UP_relMSE':>10} {'DN_relMSE':>10} {'E2E_relMSE':>11} "
        f"{'Delta%':>8} {'Rare_E2E':>10} {'Freq_E2E':>10} {'Time_s':>7} {'Est_min':>8}",
        flush=True,
    )

    stats = (ctypes.c_double * 6)()
    ctrl_e2e = None
    for name, mode, dup, ddn, shup, shdn, cd, pol, ga, v2 in configs:
        tot = [0.0] * 6
        rare = [0.0, 0.0]
        freq = [0.0, 0.0]
        t0 = time.time()
        for slot, il, acts, exps in loaded:
            if v2.layer_prior_tau > 0.0:
                assert gptq.lib.m5_gptq_set_layer_prior(acts, 65536, 0.2) == 0
            else:
                gptq.lib.m5_gptq_clear_layer_prior()
            for e, n_tr, up_p, up_s, dn_p, dn_s in exps:
                rc = gptq.lib.m5_gptq_process_layer_expert_v2(
                    acts, e, up_p, up_s, dn_p, dn_s, 0.2,
                    mode, dup, ddn, shup, shdn, 1, 1, 1, 1, cd, pol, ga,
                    cfg["sqrelu_clamp"], 8, ctypes.byref(v2), None, None, stats,
                )
                assert rc == 0, f"failed on {name} slot={slot} e={e}"
                for i in range(6):
                    tot[i] += stats[i]
                if n_tr < 2048:
                    rare[0] += stats[4]
                    rare[1] += stats[5]
                else:
                    freq[0] += stats[4]
                    freq[1] += stats[5]
        dt = time.time() - t0
        up_m = tot[0] / max(tot[1], 1e-12)
        dn_m = tot[2] / max(tot[3], 1e-12)
        e2_m = tot[4] / max(tot[5], 1e-12)
        r_m  = rare[0] / max(rare[1], 1e-12)
        f_m  = freq[0] / max(freq[1], 1e-12)
        if ctrl_e2e is None:
            ctrl_e2e = e2_m
        delta_pct = 100.0 * (e2_m - ctrl_e2e) / ctrl_e2e
        est_min = dt * (14336.0 / n_total_exps) / 60.0
        print(
            f"{name:<20} {up_m:>10.6f} {dn_m:>10.6f} {e2_m:>11.6f} "
            f"{delta_pct:>+7.2f}% {r_m:>10.6f} {f_m:>10.6f} {dt:>7.2f} {est_min:>7.1f}m",
            flush=True,
        )

    # Dedicated ultra-rare cohort (20 <= count < 256)
    ur_total = sum(len(x[3]) for x in ultra_loaded)
    if ur_total > 0:
        print(f"\n=== Ultra-Rare Cohort Validation (20 <= count < 256, {ur_total} experts across slots={test_slots}) ===", flush=True)
        print(f"{'Config':<20} {'UP_relMSE':>10} {'DN_relMSE':>10} {'E2E_relMSE':>11} {'Delta%':>8}", flush=True)
        ur_names = {"v1_control", "rare_gptaq_c0", "rare_gptaq_c50", "rare_gptaq_c75", "nl2_4k_hr050_p2", "v2_2k_hr050_p1", "v2_4k_hr050_p2", "v2_4k_hr050_a75", "v2_4k_nl3_hr050"}
        ur_ctrl = None
        for name, mode, dup, ddn, shup, shdn, cd, pol, ga, v2 in configs:
            if name not in ur_names:
                continue
            tot = [0.0] * 6
            for slot, il, acts, exps in ultra_loaded:
                if v2.layer_prior_tau > 0.0:
                    assert gptq.lib.m5_gptq_set_layer_prior(acts, 65536, 0.2) == 0
                else:
                    gptq.lib.m5_gptq_clear_layer_prior()
                for e, n_tr, up_p, up_s, dn_p, dn_s in exps:
                    rc = gptq.lib.m5_gptq_process_layer_expert_v2(
                        acts, e, up_p, up_s, dn_p, dn_s, 0.2,
                        mode, dup, ddn, shup, shdn, 1, 1, 1, 1, cd, pol, ga,
                        cfg["sqrelu_clamp"], 8, ctypes.byref(v2), None, None, stats,
                    )
                    assert rc == 0
                    for i in range(6):
                        tot[i] += stats[i]
            up_m = tot[0] / max(tot[1], 1e-12)
            dn_m = tot[2] / max(tot[3], 1e-12)
            e2_m = tot[4] / max(tot[5], 1e-12)
            if ur_ctrl is None:
                ur_ctrl = e2_m
            dp = 100.0 * (e2_m - ur_ctrl) / ur_ctrl
            print(f"{name:<20} {up_m:>10.6f} {dn_m:>10.6f} {e2_m:>11.6f} {dp:>+7.2f}%", flush=True)

    for _, _, acts, _ in loaded:
        gptq.lib.m5_acts_free(acts)
    gptq.lib.m5_gptq_free()
    store.close()


def run_patch_gguf(args) -> None:
    """In-place patch routed MoE expert tensors for slots [slot_min..slot_max] inside an
    existing byte-compatible Q3_K GGUF (used by staged sequential calibration).
    Preserves exact GGUF size, header, dense weights, and tensor offsets bit-for-bit."""
    t_start = time.time()
    cfg = m5.parse_checkpoint_config(args.src)
    blocks = m5.parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    store = m5.SafetensorsStore(args.src)
    gptq = GptqLib()

    LD, FE, NE, TOPK = cfg["expert_latent_dim"], cfg["expert_hidden_dim"], cfg["n_experts"], cfg["top_k"]
    assert gptq.lib.m5_gptq_init(LD, FE, 4096) == 0

    meta, blk_to_slot = parse_acts_meta(args.acts_dir)
    slot_to_blk = {v: k for k, v in blk_to_slot.items()}
    blk_to_lid = {b["blk"]: b["layer_id"] for b in blocks}

    slot_min = args.slot_min
    slot_max = args.slot_max
    if slot_min < 0 or slot_max < slot_min or slot_max >= len(blk_to_slot):
        m5.fail(f"Invalid slot range [{slot_min}, {slot_max}] for {len(blk_to_slot)} MoE layers")

    # Verify required activation files exist and have exact expected token size
    tokens = meta.get("tokens", 0)
    if tokens <= 0:
        m5.fail(f"Invalid tokens={tokens} in {args.acts_dir}/meta.txt")
    if not args.allow_incomplete_acts and meta.get("stopped_early", 0) != 0:
        m5.fail(f"Calibration stopped early in {args.acts_dir}/meta.txt")
    if not args.allow_incomplete_acts and tokens < args.min_total_tokens:
        m5.fail(f"Insufficient tokens={tokens} < {args.min_total_tokens}")
    rec_bytes = (LD + 2 * TOPK) * 2
    exp_fbytes = tokens * rec_bytes
    for slot in range(slot_min, slot_max + 1):
        fpath = os.path.join(args.acts_dir, f"layer_{slot:02d}.bin")
        if not os.path.isfile(fpath) or os.path.getsize(fpath) != exp_fbytes:
            m5.fail(f"Missing or wrong-sized activation file for slot {slot}: {fpath}")

    tens, fsz = read_gguf_tensor_offsets(args.patch_gguf)
    exp_bytes_up = FE * (LD // 256) * 110
    exp_bytes_dn = LD * (FE // 256) * 110
    tot_up_bytes = NE * exp_bytes_up
    tot_dn_bytes = NE * exp_bytes_dn

    # Pre-validate ALL target offsets and shapes before modifying a single byte!
    targets = []
    for slot in range(slot_min, slot_max + 1):
        il = slot_to_blk[slot]
        up_name = f"blk.{il}.ffn_up_exps.weight"
        dn_name = f"blk.{il}.ffn_down_exps.weight"
        for gname, exp_shape, exp_bytes in (
            (up_name, (LD, FE, NE), tot_up_bytes),
            (dn_name, (FE, LD, NE), tot_dn_bytes),
        ):
            if gname not in tens:
                m5.fail(f"Missing tensor {gname} in {args.patch_gguf}")
            sh, qt, abs_off = tens[gname]
            if sh != exp_shape or qt != m5.QTYPE_Q3_K or abs_off + exp_bytes > fsz:
                m5.fail(f"Incompatible tensor {gname} in {args.patch_gguf}: shape={sh} qt={qt} off={abs_off}")
        targets.append((slot, il, blk_to_lid[il], tens[up_name][2], tens[dn_name][2]))

    v2 = _make_v2_cfg_from_args(args)
    print(
        f"Patching GGUF {args.patch_gguf} slots=[{slot_min}..{slot_max}] (size={fsz} B) "
        f"with v2(jac={v2.up_relu2_jac_w}, nl={v2.up_nl_sweeps}x{v2.up_nl_max_tok}, "
        f"nl_pol={v2.up_nl_polish_scales}, reg={v2.up_nl_reg}, tau={v2.layer_prior_tau}, "
        f"gptaq_min={v2.gptaq_min_n}, csh={v2.gptaq_c_shrink}, gdamp={v2.gptaq_damp}, n0={v2.gptaq_n0})",
        flush=True,
    )

    try:
        with open(args.patch_gguf, "r+b") as fp:
            for slot, il, lid, up_off, dn_off in targets:
                t0 = time.time()
                lp = f"layers.{lid}"
                act_path = os.path.join(args.acts_dir, f"layer_{slot:02d}.bin").encode()
                acts = gptq.lib.m5_acts_load(act_path, LD, TOPK, NE, args.max_tok_per_exp)
                assert acts, f"failed to load {act_path}"
                if v2.layer_prior_tau > 0.0:
                    assert gptq.lib.m5_gptq_set_layer_prior(acts, 65536, 0.0) == 0
                else:
                    gptq.lib.m5_gptq_clear_layer_prior()

                up_all = bytearray(tot_up_bytes)
                dn_all = bytearray(tot_dn_bytes)
                up_buf = (ctypes.c_char * len(up_all)).from_buffer(up_all)
                dn_buf = (ctypes.c_char * len(dn_all)).from_buffer(dn_all)
                up_base = ctypes.addressof(up_buf)
                dn_base = ctypes.addressof(dn_buf)

                n_rare = 0
                for e in range(NE):
                    if gptq.lib.m5_acts_expert_count(acts, e) < args.min_samples:
                        n_rare += 1
                    up_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight")
                    up_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w1.weight_scale")
                    dn_p, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight")
                    dn_s, _, _ = store.read_raw(f"{lp}.experts.{e}.w2.weight_scale")
                    rc = gptq.lib.m5_gptq_process_layer_expert_v2(
                        acts, e, up_p, up_s, dn_p, dn_s, 0.0,
                        args.mode, args.damp_up, args.damp_dn, args.shrink_up, args.shrink_dn,
                        args.weight_up, args.qup_hdn, args.dyn_subscale, args.schur_w,
                        args.cd_sweeps, args.polish, args.gptaq_alpha, cfg["sqrelu_clamp"], args.min_samples,
                        ctypes.byref(v2),
                        ctypes.c_void_p(up_base + e * exp_bytes_up),
                        ctypes.c_void_p(dn_base + e * exp_bytes_dn),
                        None,
                    )
                    if rc != 0:
                        m5.fail(f"GPU quantize failed at slot={slot} blk.{il} expert {e} rc={rc}")

                gptq.lib.m5_acts_free(acts)
                del up_buf, dn_buf
                fp.seek(up_off)
                fp.write(up_all)
                fp.seek(dn_off)
                fp.write(dn_all)
                fp.flush()
                os.fsync(fp.fileno())
                del up_all, dn_all
                print(
                    f"  [slot {slot:2d}] patched blk.{il:2d} UP+DOWN (rare<{args.min_samples}={n_rare}/{NE}, {time.time()-t0:.1f}s)",
                    flush=True,
                )
    finally:
        gptq.lib.m5_gptq_free()
        store.close()

    assert os.path.getsize(args.patch_gguf) == fsz, "GGUF file size changed unexpectedly!"
    print(f"Patched slots [{slot_min}..{slot_max}] in {args.patch_gguf} in {time.time()-t_start:.1f}s (size unchanged={fsz} B)", flush=True)


def run_convert(args) -> None:
    t_start = time.time()
    cfg = m5.parse_checkpoint_config(args.src)
    store = m5.SafetensorsStore(args.src)
    ql = m5.QuantsLib(None)
    gptq = GptqLib()

    LD, FE, NE, TOPK = cfg["expert_latent_dim"], cfg["expert_hidden_dim"], cfg["n_experts"], cfg["top_k"]
    assert gptq.lib.m5_gptq_init(LD, FE, 4096) == 0

    blocks = m5.parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    meta, blk_to_slot = validate_acts_dir(
        args.acts_dir, blocks, cfg, args.min_total_tokens, args.min_coverage,
        allow_incomplete=args.allow_incomplete_acts,
    )
    verify_q3k_bit_parity(gptq, store, args.acts_dir, blocks, cfg, blk_to_slot)
    print(f"GPU Q3_K converter: mode={args.mode} damp=({args.damp_up},{args.damp_dn}) "
          f"shrink=({args.shrink_up},{args.shrink_dn}) w_up={args.weight_up} qup_hdn={args.qup_hdn} "
          f"dyn={args.dyn_subscale} schur={args.schur_w} cd={args.cd_sweeps} pol={args.polish} "
          f"gptaq={args.gptaq_alpha} max_tok={args.max_tok_per_exp}", flush=True)
    print(f"Loaded acts meta: tokens={meta.get('tokens')} prompts={meta.get('prompts')} layers={len(blk_to_slot)}", flush=True)

    tekken_path = os.path.join(args.src, "tekken.json")
    tokens, num_special = m5.load_tekken_tokens(tekken_path, cfg["vocab_size"])
    has_real_mtp = store.has("mtp_linear.weight") and store.has("mtp_layers.0.ffn_norm.weight")
    if has_real_mtp:
        cfg["n_nextn_predict"] = 1

    w = m5.StreamingGGUFWriter()
    m5.write_mistral5_metadata(w, cfg, tokens, num_special)

    dense_qtype = m5.QTYPE_Q8_0
    expert_qtype = m5.QTYPE_Q3_K

    def pick_key(*candidates: str) -> str:
        for k in candidates:
            if store.has(k):
                return k
        m5.fail(f"None of candidate keys found: {candidates}")

    def plan_dense(gguf_name: str, src_key: str, qtype: int, expect_shape_gguf: tuple[int, ...]) -> None:
        info = store.info(src_key)
        gguf_shape = tuple(reversed(info["shape"]))
        if gguf_shape != expect_shape_gguf:
            m5.fail(f"{src_key} -> {gguf_name}: got GGUF shape {gguf_shape}, expected {expect_shape_gguf}")

        def _write(fp, _key=src_key, _shape=gguf_shape, _qt=qtype) -> int:
            raw, dtype, _ = store.read_raw(_key)
            payload = ql.encode_raw_mt(raw, dtype, _shape, _qt, n_threads=args.threads)
            fp.write(payload)
            return len(payload)

        w.plan_tensor(gguf_name, gguf_shape, qtype, _write)

    E = cfg["dim"]
    V = cfg["vocab_size"]
    WR = cfg["wide_residual_count"]
    H = cfg["n_heads"]
    HD = cfg["head_dim"]
    QK_DIM = cfg["gdp_qk_heads"] * cfg["gdp_qk_head_dim"]
    V_DIM = cfg["gdp_v_heads"] * cfg["gdp_v_head_dim"]
    NH = cfg["gdp_num_householder"]
    CK = cfg["gdp_conv_kernel"]
    FD = cfg["hidden_dim"]

    # Track MoE layers in exact mistral5_convert.py order
    deferred_layers: list[tuple[int | None, str, str, str]] = []  # (il_or_None_for_mtp, lp, up_gname, dn_gname)

    tok_key = pick_key("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight")
    plan_dense("token_embd.weight", tok_key, dense_qtype, (E, V))
    plan_dense("output_wide_read.weight", "wide_residual_readout.read_logit", m5.QTYPE_F32, (WR,))
    plan_dense("output_norm.weight", "norm.weight", m5.QTYPE_F32, (E,))
    plan_dense("output.weight", "output.weight", dense_qtype, (E, V))

    for b in blocks:
        il = b["blk"]
        lid = b["layer_id"]
        lp = f"layers.{lid}"
        if b["mixer"] is not None:
            plan_dense(f"blk.{il}.attn_read.weight", f"{lp}.attention_connection.reader.read_logit", m5.QTYPE_F32, (WR,))
            plan_dense(f"blk.{il}.attn_write.weight", f"{lp}.attention_connection.writer.write_logit", m5.QTYPE_F32, (WR,))
            plan_dense(f"blk.{il}.attn_retain.weight", f"{lp}.attention_connection.writer.discount.retention_logit", m5.QTYPE_F32, (WR,))
            plan_dense(f"blk.{il}.attn_norm.weight", f"{lp}.attention_norm.weight", m5.QTYPE_F32, (E,))
            if b["mixer"] == "*":
                plan_dense(f"blk.{il}.attn_q.weight", f"{lp}.attention.wq.weight", dense_qtype, (E, H * HD))
                plan_dense(f"blk.{il}.attn_k.weight", f"{lp}.attention.wk.weight", dense_qtype, (E, cfg["n_kv_heads"] * HD))
                plan_dense(f"blk.{il}.attn_v.weight", f"{lp}.attention.wv.weight", dense_qtype, (E, cfg["n_kv_heads"] * HD))
                plan_dense(f"blk.{il}.attn_output.weight", f"{lp}.attention.wo.weight", dense_qtype, (H * HD, E))
                if cfg["dsa_n_heads"] > 0:
                    ih, idim = cfg["dsa_n_heads"], cfg["dsa_head_dim"]
                    plan_dense(f"blk.{il}.idx_q_norm.weight", f"{lp}.attention.indexer.q_input_norm.weight", m5.QTYPE_F32, (E,))
                    plan_dense(f"blk.{il}.idx_q_norm.bias", f"{lp}.attention.indexer.q_input_norm.bias", m5.QTYPE_F32, (E,))
                    plan_dense(f"blk.{il}.idx_wq_b.weight", f"{lp}.attention.indexer.wq_b.weight", dense_qtype, (E, ih * idim))
                    plan_dense(f"blk.{il}.idx_wk.weight", f"{lp}.attention.indexer.wk.weight", dense_qtype, (E, idim))
                    plan_dense(f"blk.{il}.idx_k_norm.weight", f"{lp}.attention.indexer.k_norm.weight", m5.QTYPE_F32, (idim,))
                    plan_dense(f"blk.{il}.idx_k_norm.bias", f"{lp}.attention.indexer.k_norm.bias", m5.QTYPE_F32, (idim,))
                    plan_dense(f"blk.{il}.idx_weights.weight", f"{lp}.attention.indexer.weights_proj.weight", dense_qtype, (E, ih))
            elif b["mixer"] == "M":
                plan_dense(f"blk.{il}.gdp_q.weight", f"{lp}.attention.wq.weight", dense_qtype, (E, QK_DIM))
                plan_dense(f"blk.{il}.gdp_k.weight", f"{lp}.attention.wk.weight", dense_qtype, (E, NH * QK_DIM))
                plan_dense(f"blk.{il}.gdp_v.weight", f"{lp}.attention.wv.weight", dense_qtype, (E, NH * V_DIM))
                plan_dense(f"blk.{il}.gdp_decay.weight", f"{lp}.attention.w_decay.weight", dense_qtype, (E, cfg["gdp_v_heads"]))
                plan_dense(f"blk.{il}.gdp_beta.weight", f"{lp}.attention.w_beta.weight", dense_qtype, (E, NH * cfg["gdp_v_heads"]))
                plan_dense(f"blk.{il}.gdp_gate.weight", f"{lp}.attention.wo_gate.weight", dense_qtype, (E, V_DIM))
                plan_dense(f"blk.{il}.gdp_out.weight", f"{lp}.attention.wo.weight", dense_qtype, (V_DIM, E))
                plan_dense(f"blk.{il}.gdp_q_conv.weight", f"{lp}.attention.q_conv1d.weight", m5.QTYPE_F32, (CK, QK_DIM))
                plan_dense(f"blk.{il}.gdp_k_conv.weight", f"{lp}.attention.k_conv1d.weight", m5.QTYPE_F32, (CK, NH * QK_DIM))
                plan_dense(f"blk.{il}.gdp_v_conv.weight", f"{lp}.attention.v_conv1d.weight", m5.QTYPE_F32, (CK, NH * V_DIM))
                plan_dense(f"blk.{il}.gdp_a_log.weight", f"{lp}.attention.decay.A_log", m5.QTYPE_F32, (cfg["gdp_v_heads"],))
                plan_dense(f"blk.{il}.gdp_dt_bias.weight", f"{lp}.attention.decay.dt_bias", m5.QTYPE_F32, (cfg["gdp_v_heads"],))
                plan_dense(f"blk.{il}.gdp_o_norm.weight", f"{lp}.attention.o_norm.weight", m5.QTYPE_F32, (V_DIM,))

        if b["ffn"] is not None:
            plan_dense(f"blk.{il}.ffn_read.weight", f"{lp}.ffn_connection.reader.read_logit", m5.QTYPE_F32, (WR,))
            plan_dense(f"blk.{il}.ffn_write.weight", f"{lp}.ffn_connection.writer.write_logit", m5.QTYPE_F32, (WR,))
            plan_dense(f"blk.{il}.ffn_retain.weight", f"{lp}.ffn_connection.writer.discount.retention_logit", m5.QTYPE_F32, (WR,))
            plan_dense(f"blk.{il}.ffn_norm.weight", f"{lp}.ffn_norm.weight", m5.QTYPE_F32, (E,))
            if b["ffn"] == "-":
                w1k = pick_key(f"{lp}.ffn.ffn.w1.weight", f"{lp}.ffn.w1.weight")
                w2k = pick_key(f"{lp}.ffn.ffn.w2.weight", f"{lp}.ffn.w2.weight")
                plan_dense(f"blk.{il}.ffn_up.weight", w1k, dense_qtype, (E, FD))
                plan_dense(f"blk.{il}.ffn_down.weight", w2k, dense_qtype, (FD, E))
            elif b["ffn"] == "E":
                sc_rk = pick_key(f"{lp}.shortcut_moe_reader.read_logit", f"{lp}.shortcut_moe_connection.reader.read_logit")
                plan_dense(f"blk.{il}.moe_sc_read.weight", sc_rk, m5.QTYPE_F32, (WR,))
                plan_dense(f"blk.{il}.moe_sc_norm.weight", f"{lp}.shortcut_moe_pre_norm.weight", m5.QTYPE_F32, (E,))
                plan_dense(f"blk.{il}.ffn_gate_inp.weight", f"{lp}.gate.weight", m5.QTYPE_F32, (E, NE))
                plan_dense(f"blk.{il}.ffn_exp_probs_b", f"{lp}.router_biases", m5.QTYPE_F32, (NE,))
                plan_dense(f"blk.{il}.moe_down_proj.weight", f"{lp}.routed_expert_down_proj.weight", dense_qtype, (E, LD))
                plan_dense(f"blk.{il}.moe_up_norm.weight", f"{lp}.routed_expert_norm.weight", m5.QTYPE_F32, (LD,))
                plan_dense(f"blk.{il}.moe_up_proj.weight", f"{lp}.routed_expert_up_proj.weight", dense_qtype, (LD, E))
                plan_dense(f"blk.{il}.ffn_up_shexp.weight", f"{lp}.shared_experts.w1.weight", dense_qtype, (E, FE))
                plan_dense(f"blk.{il}.ffn_down_shexp.weight", f"{lp}.shared_experts.w2.weight", dense_qtype, (FE, E))
                deferred_layers.append((il, lp, f"blk.{il}.ffn_up_exps.weight", f"blk.{il}.ffn_down_exps.weight"))

    if has_real_mtp:
        mlp = "mtp_layers.0"
        plan_dense("mtp.enorm.weight", "mtp_norm_e.weight", m5.QTYPE_F32, (E,))
        plan_dense("mtp.hnorm.weight", "mtp_norm_h.weight", m5.QTYPE_F32, (E,))
        plan_dense("mtp.eh_proj.weight", "mtp_linear.weight", dense_qtype, (2 * E, E))
        plan_dense("mtp.shared_head_norm.weight", "mtp_norm.weight", m5.QTYPE_F32, (E,))
        if store.has(f"{mlp}.attention.wq.weight"):
            plan_dense("mtp.attn_norm.weight", f"{mlp}.attention_norm.weight", m5.QTYPE_F32, (E,))
            plan_dense("mtp.attn_q.weight", f"{mlp}.attention.wq.weight", dense_qtype, (E, H * HD))
            plan_dense("mtp.attn_k.weight", f"{mlp}.attention.wk.weight", dense_qtype, (E, cfg["n_kv_heads"] * HD))
            plan_dense("mtp.attn_v.weight", f"{mlp}.attention.wv.weight", dense_qtype, (E, cfg["n_kv_heads"] * HD))
            plan_dense("mtp.attn_output.weight", f"{mlp}.attention.wo.weight", dense_qtype, (H * HD, E))
            if cfg["dsa_n_heads"] > 0 and store.has(f"{mlp}.attention.indexer.wq_b.weight"):
                ih, idim = cfg["dsa_n_heads"], cfg["dsa_head_dim"]
                plan_dense("mtp.idx_q_norm.weight", f"{mlp}.attention.indexer.q_input_norm.weight", m5.QTYPE_F32, (E,))
                plan_dense("mtp.idx_q_norm.bias", f"{mlp}.attention.indexer.q_input_norm.bias", m5.QTYPE_F32, (E,))
                plan_dense("mtp.idx_wq_b.weight", f"{mlp}.attention.indexer.wq_b.weight", dense_qtype, (E, ih * idim))
                plan_dense("mtp.idx_wk.weight", f"{mlp}.attention.indexer.wk.weight", dense_qtype, (E, idim))
                plan_dense("mtp.idx_k_norm.weight", f"{mlp}.attention.indexer.k_norm.weight", m5.QTYPE_F32, (idim,))
                plan_dense("mtp.idx_k_norm.bias", f"{mlp}.attention.indexer.k_norm.bias", m5.QTYPE_F32, (idim,))
                plan_dense("mtp.idx_weights.weight", f"{mlp}.attention.indexer.weights_proj.weight", dense_qtype, (E, ih))
        plan_dense("mtp.ffn_norm.weight", f"{mlp}.ffn_norm.weight", m5.QTYPE_F32, (E,))
        if store.has(f"{mlp}.shortcut_moe_pre_norm.weight"):
            plan_dense("mtp.moe_sc_norm.weight", f"{mlp}.shortcut_moe_pre_norm.weight", m5.QTYPE_F32, (E,))
        if store.has(f"{mlp}.gate.weight"):
            plan_dense("mtp.ffn_gate_inp.weight", f"{mlp}.gate.weight", m5.QTYPE_F32, (E, NE))
            plan_dense("mtp.ffn_exp_probs_b", f"{mlp}.router_biases", m5.QTYPE_F32, (NE,))
            plan_dense("mtp.moe_down_proj.weight", f"{mlp}.routed_expert_down_proj.weight", dense_qtype, (E, LD))
            plan_dense("mtp.moe_up_norm.weight", f"{mlp}.routed_expert_norm.weight", m5.QTYPE_F32, (LD,))
            plan_dense("mtp.moe_up_proj.weight", f"{mlp}.routed_expert_up_proj.weight", dense_qtype, (LD, E))
            plan_dense("mtp.ffn_up_shexp.weight", f"{mlp}.shared_experts.w1.weight", dense_qtype, (E, FE))
            plan_dense("mtp.ffn_down_shexp.weight", f"{mlp}.shared_experts.w2.weight", dense_qtype, (FE, E))
            deferred_layers.append((None, mlp, "mtp.ffn_up_exps.weight", "mtp.ffn_down_exps.weight"))

    # Cache for the paired DOWN tensor computed alongside UP for each layer (freed immediately on write)
    cached_dn: dict[str, bytearray] = {}
    exp_bytes_up = FE * (LD // 256) * 110
    exp_bytes_dn = LD * (FE // 256) * 110
    n_tot_layers = len(deferred_layers)
    v2 = _make_v2_cfg_from_args(args)

    for l_idx, (il, lp, up_gname, dn_gname) in enumerate(deferred_layers):
        def _write_up(fp, _il=il, _lp=lp, _up=up_gname, _dn=dn_gname, _lidx=l_idx) -> int:
            t0 = time.time()
            up_all = bytearray(NE * exp_bytes_up)
            dn_all = bytearray(NE * exp_bytes_dn)
            up_buf = (ctypes.c_char * len(up_all)).from_buffer(up_all)
            dn_buf = (ctypes.c_char * len(dn_all)).from_buffer(dn_all)
            up_base = ctypes.addressof(up_buf)
            dn_base = ctypes.addressof(dn_buf)

            if _il is not None:
                if _il not in blk_to_slot:
                    m5.fail(f"FATAL: routed MoE layer blk.{_il} missing from calibration metadata!")
                slot = blk_to_slot[_il]
                act_path = os.path.join(args.acts_dir, f"layer_{slot:02d}.bin").encode()
                acts = gptq.lib.m5_acts_load(act_path, LD, TOPK, NE, args.max_tok_per_exp)
                assert acts, f"failed to load {act_path}"
                if v2.layer_prior_tau > 0.0:
                    assert gptq.lib.m5_gptq_set_layer_prior(acts, 65536, 0.0) == 0
                else:
                    gptq.lib.m5_gptq_clear_layer_prior()
                n_unif = 0
                for e in range(NE):
                    if gptq.lib.m5_acts_expert_count(acts, e) < args.min_samples:
                        n_unif += 1
                    up_p, _, _ = store.read_raw(f"{_lp}.experts.{e}.w1.weight")
                    up_s, _, _ = store.read_raw(f"{_lp}.experts.{e}.w1.weight_scale")
                    dn_p, _, _ = store.read_raw(f"{_lp}.experts.{e}.w2.weight")
                    dn_s, _, _ = store.read_raw(f"{_lp}.experts.{e}.w2.weight_scale")
                    rc = gptq.lib.m5_gptq_process_layer_expert_v2(
                        acts, e, up_p, up_s, dn_p, dn_s, 0.0,
                        args.mode, args.damp_up, args.damp_dn, args.shrink_up, args.shrink_dn,
                        args.weight_up, args.qup_hdn, args.dyn_subscale, args.schur_w,
                        args.cd_sweeps, args.polish, args.gptaq_alpha, cfg["sqrelu_clamp"], args.min_samples,
                        ctypes.byref(v2),
                        ctypes.c_void_p(up_base + e * exp_bytes_up),
                        ctypes.c_void_p(dn_base + e * exp_bytes_dn),
                        None,
                    )
                    if rc != 0:
                        m5.fail(f"GPU quantize failed at blk.{_il} expert {e} rc={rc}")
                gptq.lib.m5_acts_free(acts)
                dt = time.time() - t0
                print(f"  [{_lidx+1:2d}/{n_tot_layers}] blk.{_il:2d} UP+DOWN GPU mode={args.mode} "
                      f"(rare<{args.min_samples}={n_unif}/{NE}, {dt:.1f}s)", flush=True)
            else:
                # MTP layer: uniform optimal Q3_K on GPU
                for e in range(NE):
                    up_p, _, _ = store.read_raw(f"{_lp}.experts.{e}.w1.weight")
                    up_s, _, _ = store.read_raw(f"{_lp}.experts.{e}.w1.weight_scale")
                    dn_p, _, _ = store.read_raw(f"{_lp}.experts.{e}.w2.weight")
                    dn_s, _, _ = store.read_raw(f"{_lp}.experts.{e}.w2.weight_scale")
                    rc1 = gptq.lib.m5_gptq_quantize_uniform_mxfp4(
                        up_p, up_s, FE, LD, ctypes.c_void_p(up_base + e * exp_bytes_up))
                    rc2 = gptq.lib.m5_gptq_quantize_uniform_mxfp4(
                        dn_p, dn_s, LD, FE, ctypes.c_void_p(dn_base + e * exp_bytes_dn))
                    if rc1 != 0 or rc2 != 0:
                        m5.fail(f"GPU uniform quantize failed at {_lp} expert {e}")
                dt = time.time() - t0
                print(f"  [{_lidx+1:2d}/{n_tot_layers}] {_up}+DOWN uniform GPU opt ({dt:.1f}s)", flush=True)

            del up_buf, dn_buf
            cached_dn[_dn] = dn_all
            fp.write(up_all)
            n = len(up_all)
            del up_all
            return n

        def _write_dn(fp, _dn=dn_gname) -> int:
            dn_all = cached_dn.pop(_dn)
            fp.write(dn_all)
            n = len(dn_all)
            del dn_all
            return n

        w.plan_tensor(up_gname, (LD, FE, NE), expert_qtype, _write_up)
        w.plan_tensor(dn_gname, (FE, LD, NE), expert_qtype, _write_dn)

    try:
        total_bytes = w.write(args.out)
    finally:
        gptq.lib.m5_gptq_free()
        store.close()
    print(f"Wrote {args.out} ({len(w.plan)} tensors, size={total_bytes} B / {total_bytes/(1<<30):.2f} GiB) "
          f"in {time.time()-t_start:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/srv/ia/modeles/nemochonk-src")
    ap.add_argument("--acts-dir", default="/home/leandro/models/nemochonk-ds4/work/q3plus/acts")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-v2", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--patch-gguf", default=None, help="Existing Q3_K GGUF to patch in-place for slots [slot-min..slot-max]")
    ap.add_argument("--slot-min", type=int, default=0)
    ap.add_argument("--slot-max", type=int, default=27)
    ap.add_argument("--tune-experts", type=int, default=24)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--mode", type=int, default=1)
    ap.add_argument("--damp-up", type=float, default=0.01)
    ap.add_argument("--damp-dn", type=float, default=0.01)
    ap.add_argument("--shrink-up", type=float, default=0.25)
    ap.add_argument("--shrink-dn", type=float, default=0.25)
    ap.add_argument("--weight-up", type=int, default=1)
    ap.add_argument("--qup-hdn", type=int, default=1)
    ap.add_argument("--dyn-subscale", type=int, default=1)
    ap.add_argument("--schur-w", type=int, default=1)
    ap.add_argument("--cd-sweeps", type=int, default=2)
    ap.add_argument("--polish", type=int, default=1)
    ap.add_argument("--gptaq-alpha", type=float, default=0.0)
    ap.add_argument("--min-samples", type=int, default=8)
    ap.add_argument("--max-tok-per-exp", type=int, default=32768)
    ap.add_argument("--min-total-tokens", type=int, default=350000)
    ap.add_argument("--min-coverage", type=float, default=0.99)
    ap.add_argument("--allow-incomplete-acts", action="store_true")
    # v2 parameters (default = exact v1 behavior)
    ap.add_argument("--up-relu2-jac-w", type=int, default=0)
    ap.add_argument("--up-nl-sweeps", type=int, default=0)
    ap.add_argument("--up-nl-max-tok", type=int, default=2048)
    ap.add_argument("--up-nl-polish-scales", type=int, default=0)
    ap.add_argument("--up-nl-reg", type=float, default=0.01)
    ap.add_argument("--layer-prior-tau", type=float, default=0.0)
    ap.add_argument("--gptaq-min-n", type=int, default=2048)
    ap.add_argument("--gptaq-c-shrink", type=float, default=0.0)
    ap.add_argument("--gptaq-damp", type=float, default=0.0)
    ap.add_argument("--gptaq-n0", type=float, default=0.0)
    args = ap.parse_args()
    if args.tune_v2:
        run_tune_v2(args)
    elif args.tune or args.self_test_only:
        run_tune(args)
    elif args.patch_gguf:
        run_patch_gguf(args)
    else:
        if not args.out:
            ap.error("--out is required unless --tune/--tune-v2/--patch-gguf is set")
        run_convert(args)


if __name__ == "__main__":
    main()
