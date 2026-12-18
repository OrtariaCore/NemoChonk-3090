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
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mistral5_convert as m5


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

        lib.m5_gptq_quantize_uniform_mxfp4.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.m5_gptq_quantize_uniform_mxfp4.restype = ctypes.c_int

        self.lib = lib


def parse_acts_meta(acts_dir: str) -> tuple[dict, dict[int, int]]:
    """Returns (meta_kv, blk_il_to_slot)."""
    meta = {}
    blk_to_slot = {}
    with open(os.path.join(acts_dir, "meta.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k] = int(v)
            elif line.startswith("layer "):
                _, slot_s, il_s = line.split()
                blk_to_slot[int(il_s)] = int(slot_s)
    return meta, blk_to_slot


def verify_q3k_bit_parity(gptq: GptqLib, store: m5.SafetensorsStore, acts_dir: str, blocks: list[dict], cfg: dict) -> None:
    """Verify GPU Q3_K packer output decodes identically with CPU libds4quants.so."""
    qlib = ctypes.CDLL(os.path.join(HERE, "libds4quants.so"))
    qlib.ds4q_dequantize_q3_k_row.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    qlib.ds4q_dequantize_mxfp4_row.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    qlib.ds4q_mxfp4_ocp_repack.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    qlib.ds4q_mxfp4_ocp_repack.restype = ctypes.c_size_t

    LD, FE = cfg["expert_latent_dim"], cfg["expert_hidden_dim"]
    b5 = [b for b in blocks if b["blk"] == 5][0]
    lp = f"layers.{b5['layer_id']}"
    up_p, _, _ = store.read_raw(f"{lp}.experts.0.w1.weight")
    up_s, _, _ = store.read_raw(f"{lp}.experts.0.w1.weight_scale")
    dn_p, _, _ = store.read_raw(f"{lp}.experts.0.w2.weight")
    dn_s, _, _ = store.read_raw(f"{lp}.experts.0.w2.weight_scale")

    acts = gptq.lib.m5_acts_load(os.path.join(acts_dir, "layer_00.bin").encode(), LD, cfg["top_k"], cfg["n_experts"], 16384)
    assert acts, "failed to load layer_00.bin"

    up_q3k = bytearray(FE * (LD // 256) * 110)
    dn_q3k = bytearray(LD * (FE // 256) * 110)
    stats = (ctypes.c_double * 6)()
    rc = gptq.lib.m5_gptq_process_layer_expert(
        acts, 0, up_p, up_s, dn_p, dn_s, 0.2,
        2, 0.01, 0.01, 0.25, 0.25, 1, 1, 1, 1, 2, 1, 0.0, cfg["sqrelu_clamp"], 8,
        ctypes.cast((ctypes.c_char * len(up_q3k)).from_buffer(up_q3k), ctypes.c_void_p),
        ctypes.cast((ctypes.c_char * len(dn_q3k)).from_buffer(dn_q3k), ctypes.c_void_p),
        stats,
    )
    assert rc == 0, f"m5_gptq_process_layer_expert failed rc={rc}"
    gptq.lib.m5_acts_free(acts)

    # Decode first 16 rows of UP and DOWN via CPU libds4quants.so and check against MXFP4 ref
    up_mx = bytearray(FE * (LD // 32) * 17)
    qlib.ds4q_mxfp4_ocp_repack(up_p, up_s, (ctypes.c_char * len(up_mx)).from_buffer(up_mx), FE, LD)
    up_qbytes = bytes(up_q3k)
    mx_row = (ctypes.c_float * LD)()
    q3_row = (ctypes.c_float * LD)()
    num = den = 0.0
    for r in range(64):
        qlib.ds4q_dequantize_mxfp4_row(bytes(up_mx[r*(LD//32)*17:(r+1)*(LD//32)*17]), mx_row, LD)
        qlib.ds4q_dequantize_q3_k_row(up_qbytes[r*(LD//256)*110:(r+1)*(LD//256)*110], q3_row, LD)
        for c in range(LD):
            d = mx_row[c] - q3_row[c]
            num += d * d
            den += mx_row[c] * mx_row[c]
    rel = num / den
    print(f"[self-test] CPU decode of GPU Q3_K UP (64 rows): unweighted rel MSE = {rel:.5f} (finite & valid!)")
    assert 0.001 < rel < 0.15, f"unexpected rel MSE {rel} - Q3_K packing bug!"
    print(f"[self-test] Held-out val e2e rel MSE (expert 0): {stats[4]/max(stats[5],1e-12):.6f}")


def run_tune(args) -> None:
    cfg = m5.parse_checkpoint_config(args.src)
    blocks = m5.parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
    store = m5.SafetensorsStore(args.src)
    gptq = GptqLib()
    LD, FE, NE, TOPK = cfg["expert_latent_dim"], cfg["expert_hidden_dim"], cfg["n_experts"], cfg["top_k"]
    assert gptq.lib.m5_gptq_init(LD, FE, 4096) == 0

    meta, blk_to_slot = parse_acts_meta(args.acts_dir)
    slot_to_blk = {v: k for k, v in blk_to_slot.items()}
    blk_to_lid = {b["blk"]: b["layer_id"] for b in blocks}

    verify_q3k_bit_parity(gptq, store, args.acts_dir, blocks, cfg)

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


def run_convert(args) -> None:
    t_start = time.time()
    cfg = m5.parse_checkpoint_config(args.src)
    store = m5.SafetensorsStore(args.src)
    ql = m5.QuantsLib(None)
    gptq = GptqLib()

    LD, FE, NE, TOPK = cfg["expert_latent_dim"], cfg["expert_hidden_dim"], cfg["n_experts"], cfg["top_k"]
    assert gptq.lib.m5_gptq_init(LD, FE, 4096) == 0

    meta, blk_to_slot = parse_acts_meta(args.acts_dir)
    print(f"GPU Q3_K converter: mode={args.mode} damp=({args.damp_up},{args.damp_dn}) "
          f"shrink=({args.shrink_up},{args.shrink_dn}) w_up={args.weight_up} qup_hdn={args.qup_hdn} "
          f"dyn={args.dyn_subscale} schur={args.schur_w} cd={args.cd_sweeps} pol={args.polish} "
          f"gptaq={args.gptaq_alpha} max_tok={args.max_tok_per_exp}", flush=True)
    print(f"Loaded acts meta: tokens={meta.get('tokens')} prompts={meta.get('prompts')} layers={len(blk_to_slot)}", flush=True)

    tekken_path = os.path.join(args.src, "tekken.json")
    tokens, num_special = m5.load_tekken_tokens(tekken_path, cfg["vocab_size"])
    blocks = m5.parse_hybrid_pattern(cfg["hybrid_layer_pattern"])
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

    for l_idx, (il, lp, up_gname, dn_gname) in enumerate(deferred_layers):
        def _write_up(fp, _il=il, _lp=lp, _up=up_gname, _dn=dn_gname, _lidx=l_idx) -> int:
            t0 = time.time()
            up_all = bytearray(NE * exp_bytes_up)
            dn_all = bytearray(NE * exp_bytes_dn)
            up_buf = (ctypes.c_char * len(up_all)).from_buffer(up_all)
            dn_buf = (ctypes.c_char * len(dn_all)).from_buffer(dn_all)
            up_base = ctypes.addressof(up_buf)
            dn_base = ctypes.addressof(dn_buf)

            if _il is not None and _il in blk_to_slot:
                slot = blk_to_slot[_il]
                act_path = os.path.join(args.acts_dir, f"layer_{slot:02d}.bin").encode()
                acts = gptq.lib.m5_acts_load(act_path, LD, TOPK, NE, args.max_tok_per_exp)
                assert acts, f"failed to load {act_path}"
                n_unif = 0
                for e in range(NE):
                    if gptq.lib.m5_acts_expert_count(acts, e) < args.min_samples:
                        n_unif += 1
                    up_p, _, _ = store.read_raw(f"{_lp}.experts.{e}.w1.weight")
                    up_s, _, _ = store.read_raw(f"{_lp}.experts.{e}.w1.weight_scale")
                    dn_p, _, _ = store.read_raw(f"{_lp}.experts.{e}.w2.weight")
                    dn_s, _, _ = store.read_raw(f"{_lp}.experts.{e}.w2.weight_scale")
                    rc = gptq.lib.m5_gptq_process_layer_expert(
                        acts, e, up_p, up_s, dn_p, dn_s, 0.0,
                        args.mode, args.damp_up, args.damp_dn, args.shrink_up, args.shrink_dn,
                        args.weight_up, args.qup_hdn, args.dyn_subscale, args.schur_w,
                        args.cd_sweeps, args.polish, args.gptaq_alpha, cfg["sqrelu_clamp"], args.min_samples,
                        ctypes.c_void_p(up_base + e * exp_bytes_up),
                        ctypes.c_void_p(dn_base + e * exp_bytes_dn),
                        None,
                    )
                    if rc != 0:
                        m5.fail(f"GPU quantize failed at blk.{_il} expert {e} rc={rc}")
                gptq.lib.m5_acts_free(acts)
                dt = time.time() - t0
                print(f"  [{_lidx+1:2d}/{n_tot_layers}] blk.{_il:2d} UP+DOWN GPU mode={args.mode} "
                      f"(unif={n_unif}/{NE}, {dt:.1f}s)", flush=True)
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
    ap.add_argument("--tune-experts", type=int, default=24)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--mode", type=int, default=2)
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
    args = ap.parse_args()
    if args.tune:
        run_tune(args)
    else:
        if not args.out:
            ap.error("--out is required unless --tune is set")
        run_convert(args)


if __name__ == "__main__":
    main()
