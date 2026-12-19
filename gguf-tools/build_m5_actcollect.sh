#!/usr/bin/env bash
# Build standalone Mistral 5 activation collector binary (ds4-actcollect) in an
# isolated build dir WITHOUT touching any ds4 runtime sources or binaries.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_BIN="${1:-/home/leandro/models/nemochonk-ds4/work/q3plus/bin/ds4-actcollect}"
BUILD_DIR="${2:-/home/leandro/models/nemochonk-ds4/work/q3plus/calib_src}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="${CUDA_HOME}/bin/nvcc"

mkdir -p "$(dirname "$OUT_BIN")" "$BUILD_DIR"

# Symlink read-only headers & cuda/ directory from repo
for f in "$REPO_DIR"/*.h "$REPO_DIR"/*.cuh; do
  base="$(basename "$f")"
  case "$base" in
    ds4_gpu.h|ds4_mistral5_cuda.cuh) ;;
    *) ln -sf "$f" "$BUILD_DIR/$base" ;;
  esac
done
ln -sfn "$REPO_DIR/cuda" "$BUILD_DIR/cuda"

# Copy only the 5 files we patch locally in BUILD_DIR
cp "$REPO_DIR/ds4_gpu.h" "$BUILD_DIR/ds4_gpu.h"
cp "$REPO_DIR/ds4_mistral5_cuda.cuh" "$BUILD_DIR/ds4_mistral5_cuda.cuh"
cp "$REPO_DIR/ds4_cuda.cu" "$BUILD_DIR/ds4_cuda.cu"
cp "$REPO_DIR/ds4.c" "$BUILD_DIR/ds4.c"
cp "$REPO_DIR/ds4_cli.c" "$BUILD_DIR/ds4_cli.c"

python3 - "$BUILD_DIR" <<'PY'
import os, sys

bdir = sys.argv[1]

# 1. Patch ds4_gpu.h
p = os.path.join(bdir, "ds4_gpu.h")
s = open(p).read()
decl = """
int ds4_gpu_m5_act_pack_d2h(
        void *host_dst, uint64_t host_cap_bytes,
        const ds4_gpu_tensor *latent, const ds4_gpu_tensor *top_idx, const ds4_gpu_tensor *top_w,
        uint32_t n_tokens, uint32_t latent_dim, uint32_t top_k, uint32_t n_expert);
"""
assert "#ifdef __cplusplus" in s
idx = s.rfind("#ifdef __cplusplus")
s = s[:idx] + decl + "\n" + s[idx:]
open(p, "w").write(s)

# 2. Patch ds4_mistral5_cuda.cuh
p = os.path.join(bdir, "ds4_mistral5_cuda.cuh")
s = open(p).read()
cuda_code = r"""
/* Standalone activation packer for Mission 5 Q3_K GPTQ/GPTAQ calibration.
 * Per token record layout (uint16_t array of length LD + 2*K):
 *   [0 .. LD-1]       : __half latent[t, 0..LD-1]
 *   [LD .. LD+K-1]    : uint16_t top_idx[t, 0..K-1] (0xFFFF if out of range)
 *   [LD+K .. LD+2K-1] : __half top_w[t, 0..K-1]
 */
namespace m5_gpu {
static uint16_t *g_act_pack_dev = NULL;
static size_t    g_act_pack_cap = 0;

__global__ void __launch_bounds__(256) m5_act_pack_kernel(
        uint16_t *dst, const float *latent, const int32_t *top_idx, const float *top_w,
        uint32_t T, uint32_t LD, uint32_t K, uint32_t NE) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t stride = LD + 2u * K;
    uint16_t *row = dst + (uint64_t)t * stride;
    const float *x = latent + (uint64_t)t * LD;
    for (uint32_t i = threadIdx.x; i < LD; i += blockDim.x) {
        __half h = __float2half_rn(x[i]);
        row[i] = *reinterpret_cast<uint16_t *>(&h);
    }
    if (threadIdx.x < K) {
        const uint32_t k = threadIdx.x;
        const int32_t e = top_idx[(uint64_t)t * K + k];
        row[LD + k] = (e >= 0 && (uint32_t)e < NE) ? (uint16_t)e : (uint16_t)0xFFFFu;
        __half hw = __float2half_rn(top_w[(uint64_t)t * K + k]);
        row[LD + K + k] = *reinterpret_cast<uint16_t *>(&hw);
    }
}
} /* namespace m5_gpu */

extern "C" int ds4_gpu_m5_act_pack_d2h(
        void *host_dst, uint64_t host_cap_bytes,
        const ds4_gpu_tensor *latent, const ds4_gpu_tensor *top_idx, const ds4_gpu_tensor *top_w,
        uint32_t n_tokens, uint32_t latent_dim, uint32_t top_k, uint32_t n_expert) {
    using namespace m5_gpu;
    if (!host_dst || !latent || !top_idx || !top_w || !n_tokens) return 0;
    const size_t stride_u16 = (size_t)latent_dim + 2u * (size_t)top_k;
    const size_t need_bytes = (size_t)n_tokens * stride_u16 * sizeof(uint16_t);
    if (need_bytes > (size_t)host_cap_bytes) return 0;
    if (g_act_pack_cap < need_bytes) {
        if (g_act_pack_dev) cudaFree(g_act_pack_dev);
        g_act_pack_dev = NULL;
        g_act_pack_cap = 0;
        if (cudaMalloc((void **)&g_act_pack_dev, need_bytes) != cudaSuccess) return 0;
        g_act_pack_cap = need_bytes;
    }
    m5_act_pack_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        g_act_pack_dev, (const float *)latent->ptr, (const int32_t *)top_idx->ptr,
        (const float *)top_w->ptr, n_tokens, latent_dim, top_k, n_expert);
    if (!ok_launch("Mistral 5 act pack")) return 0;
    if (cudaMemcpyAsync(host_dst, g_act_pack_dev, need_bytes, cudaMemcpyDeviceToHost, cuda_decode_stream()) != cudaSuccess)
        return 0;
    if (cudaStreamSynchronize(cuda_decode_stream()) != cudaSuccess) return 0;
    return 1;
}
"""
open(p, "w").write(s + "\n" + cuda_code)

# 3. Patch ds4_cli.c (--imatrix-out only forces Metal on Apple)
p = os.path.join(bdir, "ds4_cli.c")
s = open(p).read()
old = """        } else if (!strcmp(arg, "--imatrix-out")) {
            c.gen.imatrix_output_path = need_arg(&i, argc, argv, arg);
            c.engine.backend = DS4_BACKEND_METAL;"""
new = """        } else if (!strcmp(arg, "--imatrix-out")) {
            c.gen.imatrix_output_path = need_arg(&i, argc, argv, arg);
#ifdef __APPLE__
            c.engine.backend = DS4_BACKEND_METAL;
#endif"""
assert old in s, "ds4_cli.c target not found"
open(p, "w").write(s.replace(old, new, 1))

# 4. Patch ds4.c
p = os.path.join(bdir, "ds4.c")
s = open(p).read()

# 4a: globals right after static ds4_mistral5_cfg g_ds4_m5;
t1 = "static ds4_mistral5_cfg g_ds4_m5;"
r1 = """static ds4_mistral5_cfg g_ds4_m5;
#include <fcntl.h>
static bool     g_m5_act_on = false;
static int16_t  g_m5_act_slot[DS4_MAX_LAYER];
static FILE    *g_m5_act_fp[DS4_MAX_LAYER];
static uint32_t *g_m5_act_cnt = NULL;
static uint32_t g_m5_act_n_moe = 0;
static uint32_t g_m5_act_min_slot = 0;
static uint32_t g_m5_act_max_slot = 0;
static uint32_t g_m5_act_stop_il = UINT32_MAX;
static uint32_t g_m5_act_ne = 0;
static uint32_t g_m5_act_ld = 0;
static uint32_t g_m5_act_k = 0;
static void    *g_m5_act_hbuf = NULL;
static uint64_t g_m5_act_hcap = 0;
static uint64_t g_m5_act_written_bytes[DS4_MAX_LAYER];
"""
assert t1 in s, "t1 not found"
s = s.replace(t1, r1, 1)

# 4b: collector function right before int ds4_engine_collect_imatrix(
t2 = "int ds4_engine_collect_imatrix(ds4_engine *e,"
r2 = r"""static double m5_now_ms(void);

static int m5_act_record_chunk(uint32_t slot, const ds4_gpu_tensor *latent,
                               const ds4_gpu_tensor *top_idx, const ds4_gpu_tensor *top_w,
                               uint32_t T) {
    if (!g_m5_act_on || !T || slot >= g_m5_act_n_moe) return 1;
    if (slot < g_m5_act_min_slot || slot > g_m5_act_max_slot) return 1;
    const uint32_t LD = g_m5_act_ld, K = g_m5_act_k, NE = g_m5_act_ne;
    const size_t stride_u16 = (size_t)LD + 2u * (size_t)K;
    const size_t nbytes = (size_t)T * stride_u16 * sizeof(uint16_t);
    if (nbytes > (size_t)g_m5_act_hcap) {
        void *nb = realloc(g_m5_act_hbuf, nbytes);
        if (!nb) return 0;
        g_m5_act_hbuf = nb;
        g_m5_act_hcap = (uint64_t)nbytes;
    }
    if (!ds4_gpu_m5_act_pack_d2h(g_m5_act_hbuf, g_m5_act_hcap, latent, top_idx, top_w, T, LD, K, NE))
        return 0;
    FILE *fp = g_m5_act_fp[slot];
    if (fp) {
        if (fwrite(g_m5_act_hbuf, 1, nbytes, fp) != nbytes) return 0;
        g_m5_act_written_bytes[slot] += nbytes;
        if (g_m5_act_written_bytes[slot] >= (64ull << 20)) {
            fflush(fp);
            int fd = fileno(fp);
            if (fd >= 0) {
                (void)fdatasync(fd);
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            g_m5_act_written_bytes[slot] = 0;
        }
    }
    const uint16_t *u = (const uint16_t *)g_m5_act_hbuf;
    uint32_t *cnt = g_m5_act_cnt + (size_t)slot * NE;
    for (uint32_t t = 0; t < T; t++) {
        const uint16_t *idx = u + (size_t)t * stride_u16 + LD;
        for (uint32_t k = 0; k < K; k++) {
            const uint16_t e = idx[k];
            if (e < NE) cnt[e]++;
        }
    }
    return 1;
}

static int m5_collect_acts_cuda(ds4_engine *e, char *dataset, size_t dataset_len,
                                const char *dataset_path, const char *output_path,
                                int ctx_size, int max_prompts, int max_tokens) {
    const uint32_t NE = DS4_N_EXPERT, LD = g_ds4_m5.expert_latent_dim, K = DS4_N_EXPERT_USED;
    const char *dump_dir = getenv("DS4_M5_ACT_DUMP_DIR");
    if (!dump_dir || !dump_dir[0]) {
        fprintf(stderr, "ds4-actcollect: set DS4_M5_ACT_DUMP_DIR=<dir>\n");
        return 1;
    }
    uint32_t n_moe = 0;
    uint32_t moe_il[DS4_MAX_LAYER];
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        g_m5_act_slot[il] = -1;
        g_m5_act_fp[il] = NULL;
        g_m5_act_written_bytes[il] = 0;
    }
    for (uint32_t il = 0; il < g_ds4_m5.n_blocks && il < DS4_MAX_LAYER; il++) {
        if (!ds4_m5_is_moe(il) || !e->weights.layer[il].ffn_up_exps ||
            !e->weights.layer[il].ffn_down_exps) continue;
        g_m5_act_slot[il] = (int16_t)n_moe;
        moe_il[n_moe++] = il;
    }
    if (n_moe == 0 || LD == 0) {
        fprintf(stderr, "ds4-actcollect: no routed MoE layers\n");
        return 1;
    }
    g_m5_act_n_moe = n_moe;
    g_m5_act_min_slot = 0;
    g_m5_act_max_slot = n_moe - 1;
    {
        const char *emin = getenv("DS4_M5_ACT_MIN_SLOT");
        const char *emax = getenv("DS4_M5_ACT_MAX_SLOT");
        if (emin && emin[0]) {
            int v = atoi(emin);
            if (v < 0) v = 0;
            if ((uint32_t)v >= n_moe) v = (int)(n_moe - 1);
            g_m5_act_min_slot = (uint32_t)v;
        }
        if (emax && emax[0]) {
            int v = atoi(emax);
            if (v < (int)g_m5_act_min_slot) v = (int)g_m5_act_min_slot;
            if ((uint32_t)v >= n_moe) v = (int)(n_moe - 1);
            g_m5_act_max_slot = (uint32_t)v;
        }
        g_m5_act_stop_il = moe_il[g_m5_act_max_slot];
    }
    g_m5_act_ne = NE;
    g_m5_act_ld = LD;
    g_m5_act_k = K;
    g_m5_act_cnt = (uint32_t *)calloc((size_t)n_moe * NE, sizeof(uint32_t));
    if (!g_m5_act_cnt) return 1;

    for (uint32_t k = g_m5_act_min_slot; k <= g_m5_act_max_slot; k++) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/layer_%02u.bin", dump_dir, k);
        g_m5_act_fp[k] = fopen(path, "wb");
        if (!g_m5_act_fp[k]) {
            fprintf(stderr, "ds4-actcollect: failed to open %s: %s\n", path, strerror(errno));
            return 1;
        }
        setvbuf(g_m5_act_fp[k], NULL, _IOFBF, 1 << 20);
    }

    ds4_session *s = NULL;
    if (ds4_session_create(&s, e, ctx_size) != 0 || !s) {
        fprintf(stderr, "ds4-actcollect: failed to create session\n");
        return 1;
    }
    fprintf(stderr, "ds4-actcollect: collecting from %s -> %s (moe=%u slots=%u..%u stop_il=%u ne=%u ld=%u k=%u ctx=%d max_tok=%d)\n",
            dataset_path, dump_dir, n_moe, g_m5_act_min_slot, g_m5_act_max_slot, g_m5_act_stop_il,
            NE, LD, K, ctx_size, max_tokens);

    const char *max_sec_env = getenv("DS4_IMATRIX_MAX_SECONDS");
    const double max_sec = (max_sec_env && max_sec_env[0]) ? atof(max_sec_env) : 0.0;
    const char *marker_lit = "===== DS4_IMATRIX_PROMPT";

    /* Pre-count expected non-empty prompt blocks (read-only scan, no mutation) */
    int expected_prompts = 0;
    {
        char *scan = dataset;
        while (*scan) {
            char *start = scan;
            char *marker = imatrix_find_marker(dataset, scan, marker_lit);
            if (marker) {
                char *nl = strchr(marker, '\n');
                if (!nl) break;
                start = nl + 1;
            } else if (expected_prompts != 0) {
                break;
            }
            char *next = imatrix_find_marker(dataset, start, marker_lit);
            char *end = next ? next : dataset + dataset_len;
            char *p = start;
            char *q = end;
            while (p < q && isspace((unsigned char)*p)) p++;
            while (q > p && isspace((unsigned char)q[-1])) q--;
            if (p < q) expected_prompts++;
            if (!next) break;
            scan = next;
        }
    }
    if (max_prompts > 0 && expected_prompts > max_prompts) expected_prompts = max_prompts;
    fprintf(stderr, "ds4-actcollect: expected_prompts=%d (max_prompts=%d, max_tokens=%d, max_sec=%.0f)\n",
            expected_prompts, max_prompts, max_tokens, max_sec);

    g_m5_act_on = true;
    bool ok = true;
    int stopped_early = 0;
    int prompts_done = 0, tokens_done = 0;
    char err[256];
    char *cursor = dataset;
    const double t0 = m5_now_ms();
    while (ok && *cursor) {
        char *start = cursor;
        char *marker = imatrix_find_marker(dataset, cursor, marker_lit);
        if (marker) {
            char *nl = strchr(marker, '\n');
            if (!nl) break;
            start = nl + 1;
        } else if (prompts_done != 0) {
            break;
        }
        char *next = imatrix_find_marker(dataset, start, marker_lit);
        char *end = next ? next : dataset + dataset_len;
        char *nul_pos = end;
        char saved = *end;
        char *prompt_text = imatrix_trim_block(start, end, &nul_pos, &saved);
        if (prompt_text[0] != '\0') {
            ds4_tokens prompt = {0};
            ds4_tokenize_rendered_chat(e, prompt_text, &prompt);
            if (prompt.len >= ctx_size) prompt.len = ctx_size - 1;
            if (max_tokens > 0 && prompt.len > max_tokens - tokens_done)
                prompt.len = max_tokens - tokens_done;
            if (prompt.len > 0) {
                ds4_session_invalidate(s);
                if (ds4_session_sync(s, &prompt, err, sizeof(err)) != 0) {
                    fprintf(stderr, "\nds4-actcollect: prefill failed at prompt %d: %s\n", prompts_done + 1, err);
                    ok = false;
                    stopped_early = 1;
                } else {
                    prompts_done++;
                    tokens_done += prompt.len;
                    if (prompts_done % 25 == 0) {
                        const double el = (m5_now_ms() - t0) / 1000.0;
                        fprintf(stderr, "ds4-actcollect: prompts=%d/%d tokens=%d (%.1f tok/s, %.1fs)\n",
                                prompts_done, expected_prompts, tokens_done, el > 0 ? tokens_done / el : 0.0, el);
                    }
                }
            }
            free(prompt.v);
        }
        *nul_pos = saved;
        if (!next) break;
        cursor = next;
        if (max_prompts > 0 && prompts_done >= max_prompts) break;
        if (max_tokens > 0 && tokens_done >= max_tokens) break;
        if (max_sec > 0.0 && (m5_now_ms() - t0) / 1000.0 >= max_sec) {
            fprintf(stderr, "ds4-actcollect: reached DS4_IMATRIX_MAX_SECONDS=%.0f\n", max_sec);
            stopped_early = 1;
            break;
        }
    }
    g_m5_act_on = false;
    ds4_session_free(s);

    for (uint32_t k = 0; k < n_moe; k++) {
        if (g_m5_act_fp[k]) {
            fflush(g_m5_act_fp[k]);
            int fd = fileno(g_m5_act_fp[k]);
            if (fd >= 0) {
                (void)fdatasync(fd);
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            fclose(g_m5_act_fp[k]);
            g_m5_act_fp[k] = NULL;
        }
    }

    const double el = (m5_now_ms() - t0) / 1000.0;
    uint64_t total_exp = (uint64_t)n_moe * NE;
    uint64_t seen = 0, ge8 = 0, ge32 = 0, ge128 = 0;
    uint32_t mn = UINT32_MAX, mx = 0;
    for (uint64_t i = 0; i < total_exp; i++) {
        uint32_t c = g_m5_act_cnt[i];
        if (c > 0) seen++;
        if (c >= 8) ge8++;
        if (c >= 32) ge32++;
        if (c >= 128) ge128++;
        if (c < mn) mn = c;
        if (c > mx) mx = c;
    }
    fprintf(stderr, "ds4-actcollect: DONE prompts=%d/%d tokens=%d stopped_early=%d wall=%.1fs (%.1f tok/s) "
            "coverage seen=%llu/%llu (%.2f%%) >=8:%llu (%.2f%%) >=32:%llu (%.2f%%) >=128:%llu (%.2f%%) min=%u max=%u\n",
            prompts_done, expected_prompts, tokens_done, stopped_early, el, el > 0 ? tokens_done / el : 0.0,
            (unsigned long long)seen, (unsigned long long)total_exp, 100.0 * seen / total_exp,
            (unsigned long long)ge8, 100.0 * ge8 / total_exp,
            (unsigned long long)ge32, 100.0 * ge32 / total_exp,
            (unsigned long long)ge128, 100.0 * ge128 / total_exp, mn, mx);

    /* Write meta.txt and counts */
    char mpath[4096];
    snprintf(mpath, sizeof(mpath), "%s/meta.txt", dump_dir);
    FILE *mf = fopen(mpath, "w");
    if (mf) {
        fprintf(mf, "n_moe=%u\nmin_slot=%u\nmax_slot=%u\nn_expert=%u\nlatent_dim=%u\ntop_k=%u\nprompts=%d\nexpected_prompts=%d\ntokens=%d\nmax_tokens=%d\nstopped_early=%d\n",
                n_moe, g_m5_act_min_slot, g_m5_act_max_slot, NE, LD, K, prompts_done, expected_prompts, tokens_done, max_tokens, stopped_early);
        for (uint32_t k = 0; k < n_moe; k++) {
            fprintf(mf, "layer %u %u\n", k, moe_il[k]);
        }
        fclose(mf);
    }
    char cpath[4096];
    snprintf(cpath, sizeof(cpath), "%s.counts", output_path);
    FILE *cf = fopen(cpath, "w");
    if (cf) {
        fprintf(cf, "# layer expert count (prompts=%d tokens=%d)\n", prompts_done, tokens_done);
        for (uint32_t k = 0; k < n_moe; k++)
            for (uint32_t x = 0; x < NE; x++)
                fprintf(cf, "%u %u %u\n", moe_il[k], x, g_m5_act_cnt[(size_t)k * NE + x]);
        fclose(cf);
    }
    free(g_m5_act_cnt); g_m5_act_cnt = NULL;
    free(g_m5_act_hbuf); g_m5_act_hbuf = NULL; g_m5_act_hcap = 0;
    return ok ? 0 : 1;
}

int ds4_engine_collect_imatrix(ds4_engine *e,"""
assert t2 in s, "t2 not found"
s = s.replace(t2, r2, 1)

# 4c: dispatch CUDA mistral5 inside ds4_engine_collect_imatrix
t3 = """    if (!e || !dataset_path || !output_path) return 1;
    if (e->backend != DS4_BACKEND_METAL || !e->metal_ready) {"""
r3 = """    if (!e || !dataset_path || !output_path) return 1;
    if (ds4_model_is_mistral5() && e->backend == DS4_BACKEND_CUDA) {
        if (ctx_size <= 0) ctx_size = 8192;
        char *m5_dataset = NULL;
        size_t m5_dataset_len = 0;
        if (!imatrix_read_text_file(dataset_path, &m5_dataset, &m5_dataset_len)) return 1;
        const int rc = m5_collect_acts_cuda(e, m5_dataset, m5_dataset_len, dataset_path, output_path,
                                            ctx_size, max_prompts, max_tokens);
        free(m5_dataset);
        return rc;
    }
    if (e->backend != DS4_BACKEND_METAL || !e->metal_ready) {"""
assert t3 in s, "t3 not found"
s = s.replace(t3, r3, 1)

# 4d: early-exit last_moe_il & hook inside m5_graph_forward_tokens_ex_impl
t4a = """    uint32_t last_moe_il = 0;
    for (uint32_t i = 0; i < g_ds4_m5.n_blocks; i++) if (ds4_m5_is_moe(i)) last_moe_il = i;"""
r4a = """    uint32_t last_moe_il = 0;
    for (uint32_t i = 0; i < g_ds4_m5.n_blocks; i++) if (ds4_m5_is_moe(i)) last_moe_il = i;
    if (g_m5_act_on && !use_dpos && !seg_mode && g->tp_world <= 1u && g_m5_act_stop_il < last_moe_il) {
        last_moe_il = g_m5_act_stop_il;
    }"""
assert t4a in s, "t4a not found"
s = s.replace(t4a, r4a, 1)

t4 = """            if (g->tp_world == 2u) {
                ok = ok && m5_tp_sum_partial(g, g->routed_acc, il, T, LD);
            }
            ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->routed_norm, g->routed_acc, m->map, m->size,"""
r4 = """            if (g->tp_world == 2u) {
                ok = ok && m5_tp_sum_partial(g, g->routed_acc, il, T, LD);
            }
            if (ok && g_m5_act_on && !use_dpos && !seg_mode && g->tp_world <= 1u &&
                g_m5_act_slot[il] >= 0) {
                ok = m5_act_record_chunk((uint32_t)g_m5_act_slot[il], g->latent, g->top_idx, g->top_w, T) != 0;
                if (ok && il >= g_m5_act_stop_il) break;
            }
            ok = ok && ds4_gpu_m5_rmsnorm_tensor(g->routed_norm, g->routed_acc, m->map, m->size,"""
assert t4 in s, "t4 not found"
s = s.replace(t4, r4, 1)

open(p, "w").write(s)
print("Patched isolated calibration sources successfully.")
PY

echo "[build_m5_actcollect] Compiling ds4_cli.o, ds4.o, ds4_cuda.o..."
CFLAGS="-O3 -ffast-math -march=native -Wall -Wextra -std=c99 -D_GNU_SOURCE -fno-finite-math-only -I$BUILD_DIR -I$REPO_DIR -I$REPO_DIR/cuda/mmq"
cc $CFLAGS -c "$BUILD_DIR/ds4_cli.c" -o "$BUILD_DIR/ds4_cli.o" &
PID1=$!
cc $CFLAGS -c "$BUILD_DIR/ds4.c" -o "$BUILD_DIR/ds4.o" &
PID2=$!
"$NVCC" -O3 --use_fast_math -arch=sm_86 -Xcompiler -march=native -Xcompiler -pthread -I"$BUILD_DIR" -I"$REPO_DIR" -I"$REPO_DIR/cuda/mmq" -c "$BUILD_DIR/ds4_cuda.cu" -o "$BUILD_DIR/ds4_cuda.o" &
PID3=$!
wait $PID1 $PID2 $PID3

echo "[build_m5_actcollect] Linking $OUT_BIN..."
"$NVCC" -O3 --use_fast_math -arch=sm_86 -Xcompiler -march=native -Xcompiler -pthread -o "$OUT_BIN" \
  "$BUILD_DIR/ds4_cli.o" \
  "$REPO_DIR/ds4_help.o" \
  "$REPO_DIR/ds4_prompt_prefix.o" \
  "$REPO_DIR/linenoise.o" \
  "$REPO_DIR/ds4_gpu_args.o" \
  "$BUILD_DIR/ds4.o" \
  "$REPO_DIR/ds4_image.o" \
  "$REPO_DIR/ds4_distributed.o" \
  "$REPO_DIR/ds4_tp.o" \
  "$REPO_DIR/ds4_ssd.o" \
  "$BUILD_DIR/ds4_cuda.o" \
  "$REPO_DIR/ds4_layer_pack.o" \
  "$REPO_DIR/ds4_engram.o" \
  "$REPO_DIR/cuda/mmq/ds4_ggml_stubs.o" \
  "$REPO_DIR/cuda/mmq/ds4_mmq.o" \
  "$REPO_DIR/cuda/mmq/ds4_mmq_d2r.o" \
  "$REPO_DIR/cuda/mmq/quantize.o" \
  "$REPO_DIR/cuda/mmq/mmid.o" \
  "$REPO_DIR/cuda/mmq/mmvq.o" \
  "$REPO_DIR/cuda/mmq/ds4_repack.o" \
  -lm -Xcompiler -pthread -L"$CUDA_HOME/lib64" -lcudart -lcublas

echo "[build_m5_actcollect] Built $OUT_BIN successfully."
