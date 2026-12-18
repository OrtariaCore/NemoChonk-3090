/* Mistral 5 (Nano / Flash / Mini) CUDA + ROCm kernels.
 * Included by both ds4_cuda.cu (NVIDIA CUDA) and ds4_rocm.cu (AMD ROCm)
 * right after ds4_qwen4_cuda.cuh / rocm/ds4_rocm_qwen4.cuh so model
 * residency, streams, and multi-quant dot products are shared verbatim. */

#ifndef __HIP_PLATFORM_AMD__
#include <mma.h>
#endif

namespace m5_gpu {

#ifdef __HIP_PLATFORM_AMD__
using qwen4_rocm::dot;
using qwen4_rocm::scalar;
using qwen4_rocm::row_bytes;
using qwen4_rocm::sum;
using qwen4_rocm::block_sum;

static const char *weight_ptr(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_model_range_ptr(map, off, bytes, "Mistral 5 weights", false);
}
#else
using qwen4_cuda::dot;
using qwen4_cuda::scalar;
using qwen4_cuda::row_bytes;
using qwen4_cuda::sum;
using qwen4_cuda::block_sum;

static const char *weight_ptr(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_resolve_weight_ptr(map, off, bytes, 0, "Mistral 5 weights");
}
#endif

static bool has_bytes(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && t->ptr && bytes <= t->bytes;
}

static const uint32_t *g_m5_d_pos0 = NULL;
/* MTP verify pass (T = 1 + drafts <= 4): g_m5_exact routes every token-batched op
 * through kernels whose per-row arithmetic is identical to the T=1 decode
 * (bit-exact speculative decoding); g_m5_snap_steps = number of leading tokens
 * whose post-step GDP/conv state is snapshotted (slot t at snap + t * slot_size). */
static int g_m5_exact = 0;
static uint32_t g_m5_snap_steps = 1u;

__device__ __constant__ float m5_mxfp4_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static int ok_launch(const char *what) {
    return cuda_ok(cudaGetLastError(), what);
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float logsigmoidf(float x) {
    return x >= 0.0f ? -log1pf(expf(-x)) : (x - log1pf(expf(x)));
}

__device__ __forceinline__ float siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float clamp_sqreluf(float x, float clamp_scale) {
    if (clamp_scale > 0.0f) x = clamp_scale * tanhf(x / clamp_scale);
    return x > 0.0f ? x * x : 0.0f;
}

/* 1. Embedding lookup + replicate across n_wr Wide Residual streams */
__global__ void embed_replicate_kernel(float *R_out, const int32_t *token_ids,
        const char *embd, uint32_t weight_type, uint64_t stride,
        uint32_t T, uint32_t E, uint32_t V, uint32_t WR) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    int32_t id = token_ids[t];
    if (id < 0 || (uint32_t)id >= V) id = 0;
    const float v = scalar(embd + (uint64_t)id * stride, d, weight_type);
    for (uint32_t s = 0; s < WR; s++) {
        R_out[((uint64_t)t * WR + s) * E + d] = v;
    }
}

/* 2. Fused Wide Residual reader + RMSNorm (vectorized float4, 1024 threads) */
__global__ void wr_read_rms_kernel(float *out, const float *R,
        const float *read_logit, const float *norm_w,
        uint32_t T, uint32_t E, uint32_t WR, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sw[8];
    __shared__ float sh_sum[32];
    if (threadIdx.x < WR) sw[threadIdx.x] = sigmoidf(read_logit[threadIdx.x]);
    __syncthreads();

    const float *Rt = R + (uint64_t)t * WR * E;
    float *yt = out + (uint64_t)t * E;
    float ss = 0.0f;
    if ((E & 3u) == 0u && E <= 4096u * 4u) {
        const uint32_t E4 = E >> 2u;
        const float4 *Rt4 = (const float4 *)Rt;
        const float4 *nw4 = (const float4 *)norm_w;
        float4 *yt4 = (float4 *)yt;
        /* Fast path: when E <= 4 * blockDim.x (covers Nano E=3072/4096, Flash E=4096),
         * keep acc4 in registers to eliminate the yt global write+reread round-trip! */
        if (E4 <= blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t d4 = threadIdx.x;
            if (d4 < E4) {
                for (uint32_t s = 0; s < WR; s++) {
                    const float w = sw[s];
                    const float4 v = Rt4[(uint64_t)s * E4 + d4];
                    acc.x += w * v.x; acc.y += w * v.y;
                    acc.z += w * v.z; acc.w += w * v.w;
                }
                ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
            }
            const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
            if (d4 < E4) {
                const float4 nw = nw4[d4];
                yt4[d4] = make_float4(acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
                                      acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
            }
            return;
        }
        for (uint32_t d4 = threadIdx.x; d4 < E4; d4 += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0; s < WR; s++) {
                const float w = sw[s];
                const float4 v = Rt4[(uint64_t)s * E4 + d4];
                acc.x += w * v.x; acc.y += w * v.y;
                acc.z += w * v.z; acc.w += w * v.w;
            }
            yt4[d4] = acc;
            ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        }
        const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
        for (uint32_t d4 = threadIdx.x; d4 < E4; d4 += blockDim.x) {
            const float4 acc = yt4[d4];
            const float4 nw = nw4[d4];
            yt4[d4] = make_float4(acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
                                  acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
        }
        return;
    }
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < WR; s++) acc += sw[s] * Rt[(uint64_t)s * E + d];
        yt[d] = acc;
        ss += acc * acc;
    }
    const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        yt[d] = yt[d] * inv_rms * norm_w[d];
    }
}

/* 3. Wide Residual writer (+ optional fused u_add) */
__global__ void wr_write_kernel(float *R, const float *u, const float *u_add,
        const float *write_logit, const float *retain_logit,
        uint32_t T, uint32_t E, uint32_t WR, float max_forget) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    __shared__ float ww[8];
    __shared__ float disc[8];
    if (threadIdx.x == 0) {
        for (uint32_t s = 0; s < WR; s++) {
            ww[s] = 2.0f * sigmoidf(write_logit[s]);
            disc[s] = 1.0f - max_forget * sigmoidf(-retain_logit[s]);
        }
    }
    __syncthreads();
    const float val = u[(uint64_t)t * E + d] + (u_add ? u_add[(uint64_t)t * E + d] : 0.0f);
    float *Rt = R + (uint64_t)t * WR * E;
    for (uint32_t s = 0; s < WR; s++) {
        const uint64_t idx = (uint64_t)s * E + d;
        Rt[idx] = disc[s] * Rt[idx] + ww[s] * val;
    }
}

/* 4. Standalone RMSNorm */
__global__ void rmsnorm_kernel(float *out, const float *x, const float *w,
        uint32_t T, uint32_t D, uint32_t dst_row_offset, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh_sum[8];
    const float *xt = x + (uint64_t)t * D;
    float *yt = out + (uint64_t)(dst_row_offset + t) * D;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = xt[d];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = xt[d] * inv * w[d];
    }
}

/* 4b. Fused 2-way RMSNorm + concat into [T, 2*D]: out[t, 0..D-1] = rmsnorm(x0[t], w0),
 * out[t, D..2D-1] = rmsnorm(x1[t], w1). Used for batched MTP KV prefill and MTP decode. */
__global__ void rmsnorm_cat_kernel(float *out_cat, const float *x0, const float *x1,
        const float *w0, const float *w1, uint32_t T, uint32_t D, float eps) {
    const uint32_t t = blockIdx.x;
    const uint32_t half = blockIdx.y; /* 0 or 1 */
    if (t >= T) return;
    __shared__ float sh_sum[8];
    const float *xt = (half ? x1 : x0) + (uint64_t)t * D;
    const float *wt = half ? w1 : w0;
    float *yt = out_cat + (uint64_t)t * (2u * D) + (uint64_t)half * D;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = xt[d];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = xt[d] * inv * wt[d];
    }
}

/* 5. LayerNorm with bias */
__global__ void layernorm_kernel(float *out, const float *x,
        const float *g, const float *b,
        uint32_t T, uint32_t D, uint32_t dst_row_offset, const uint32_t *d_row_off, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t row_off = d_row_off ? *d_row_off : dst_row_offset;
    __shared__ float sh_sum[8];
    const float *xt = x + (uint64_t)t * D;
    float *yt = out + (uint64_t)(row_off + t) * D;
    float s1 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) s1 += xt[d];
    const float mean = block_sum(s1, sh_sum) / (float)D;
    float s2 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float diff = xt[d] - mean;
        s2 += diff * diff;
    }
    const float inv = rsqrtf(block_sum(s2, sh_sum) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = (xt[d] - mean) * inv * g[d] + b[d];
    }
}

/* 6. Clamped Squared ReLU in-place */
__global__ void sqrelu_kernel(float *x, uint32_t count, float clamp_scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = clamp_sqreluf(x[i], clamp_scale);
}

__global__ void moe_down_weighted_sum_kernel(float *out, const float *down_slots,
        const int32_t *top_idx, const float *top_w,
        uint32_t T, uint32_t K, uint32_t LD) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= LD) return;
    float sum = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t slot = t * K + k;
        if (top_idx[slot] >= 0) {
            sum += top_w[slot] * down_slots[(uint64_t)slot * LD + d];
        }
    }
    out[(uint64_t)t * LD + d] = sum;
}

static float *mmq_down_scratch(size_t need_bytes, cudaStream_t stream) {
    static float *g_ptr[16] = {};
    static size_t g_cap[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return NULL;
    if (g_ptr[dev] && g_cap[dev] >= need_bytes) return g_ptr[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return NULL;
    }
    size_t alloc_bytes = 4u * 1024u * 1024u;
    if (alloc_bytes < need_bytes) alloc_bytes = need_bytes;
    /* Never free the previous buffer: decode segment graphs (DS4_M5_SEG_GRAPH) captured
     * during an earlier request bake its address, and a later long prefill grows the
     * scratch -> replay on freed memory (illegal address on the first decoded token in
     * ds4-server). The retired buffer is small (decode-sized, >= 4 MiB) and stays valid. */
    g_ptr[dev] = NULL; g_cap[dev] = 0;
    float *p = NULL;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess || !p) { (void)cudaGetLastError(); return NULL; }
    g_ptr[dev] = p;
    g_cap[dev] = alloc_bytes;
    return p;
}

/* 7. Causal depthwise conv1d + SiLU with rolling history */
__global__ void conv1d_silu_kernel(float *out, float *hist, float *hist_snap_t0, const float *x,
        const float *cw, uint32_t T, uint32_t C, uint32_t K, uint32_t snap_steps) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    float hbuf[8];
    for (uint32_t j = 0; j < ht; j++) hbuf[j] = hist[(uint64_t)j * C + c];
    const float *wc = cw + (uint64_t)c * K;
    for (uint32_t t = 0; t < T; t++) {
        const float cur = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        for (uint32_t j = 0; j < ht; j++) acc += hbuf[j] * wc[j];
        acc += cur * wc[ht];
        out[(uint64_t)t * C + c] = siluf(acc);
        for (uint32_t j = 0; j + 1u < ht; j++) hbuf[j] = hbuf[j + 1u];
        if (ht > 0) hbuf[ht - 1u] = cur;
        if (t < snap_steps && hist_snap_t0) {
            float *hs = hist_snap_t0 + (uint64_t)t * ht * C;
            for (uint32_t j = 0; j < ht; j++) hs[(uint64_t)j * C + c] = hbuf[j];
        }
    }
    for (uint32_t j = 0; j < ht; j++) hist[(uint64_t)j * C + c] = hbuf[j];
}

/* 7a. Fused Q+K+V causal depthwise conv1d + SiLU for decode/verify (T <= 8): 3 -> 1 launch */
__global__ void conv1d_silu_qkv_kernel(
        float *out_q, float *hist_q, float *snap_q, const float *x_q, const float *cw_q, uint32_t Cq,
        float *out_k, float *hist_k, float *snap_k, const float *x_k, const float *cw_k, uint32_t Ck,
        float *out_v, float *hist_v, float *snap_v, const float *x_v, const float *cw_v, uint32_t Cv,
        uint32_t T, uint32_t K, uint32_t snap_steps) {
    const uint32_t gc = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t Cqk = Cq + Ck;
    if (gc >= Cqk + Cv) return;
    float *out, *hist, *snap;
    const float *x, *cw;
    uint32_t c, C;
    if (gc < Cq) {
        out = out_q; hist = hist_q; snap = snap_q; x = x_q; cw = cw_q; c = gc; C = Cq;
    } else if (gc < Cqk) {
        out = out_k; hist = hist_k; snap = snap_k; x = x_k; cw = cw_k; c = gc - Cq; C = Ck;
    } else {
        out = out_v; hist = hist_v; snap = snap_v; x = x_v; cw = cw_v; c = gc - Cqk; C = Cv;
    }
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    float hbuf[8];
    for (uint32_t j = 0; j < ht; j++) hbuf[j] = hist[(uint64_t)j * C + c];
    const float *wc = cw + (uint64_t)c * K;
    for (uint32_t t = 0; t < T; t++) {
        const float cur = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        for (uint32_t j = 0; j < ht; j++) acc += hbuf[j] * wc[j];
        acc += cur * wc[ht];
        out[(uint64_t)t * C + c] = siluf(acc);
        for (uint32_t j = 0; j + 1u < ht; j++) hbuf[j] = hbuf[j + 1u];
        if (ht > 0) hbuf[ht - 1u] = cur;
        if (t < snap_steps && snap) {
            float *hs = snap + (uint64_t)t * ht * C;
            for (uint32_t j = 0; j < ht; j++) hs[(uint64_t)j * C + c] = hbuf[j];
        }
    }
    for (uint32_t j = 0; j < ht; j++) hist[(uint64_t)j * C + c] = hbuf[j];
}

/* 7b. Parallel prefill conv1d + SiLU (T > 8, no snapshot): 8 tokens per thread across grid.y */
__global__ void conv1d_silu_prefill_kernel(float *out, const float *hist, const float *x,
        const float *cw, uint32_t T, uint32_t C, uint32_t K) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 8u;
    if (c >= C || t0 >= T) return;
    const uint32_t t1 = (t0 + 8u < T) ? (t0 + 8u) : T;
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    float wc[8];
    const float *wptr = cw + (uint64_t)c * K;
    for (uint32_t j = 0; j < K; j++) wc[j] = wptr[j];
    float hbuf[8];
    for (uint32_t j = 0; j < ht; j++) {
        const int32_t src_t = (int32_t)t0 - (int32_t)ht + (int32_t)j;
        hbuf[j] = src_t < 0 ? hist[(uint64_t)(src_t + (int32_t)ht) * C + c]
                            : x[(uint64_t)src_t * C + c];
    }
    for (uint32_t t = t0; t < t1; t++) {
        const float cur = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        for (uint32_t j = 0; j < ht; j++) acc += hbuf[j] * wc[j];
        acc += cur * wc[ht];
        out[(uint64_t)t * C + c] = siluf(acc);
        for (uint32_t j = 0; j + 1u < ht; j++) hbuf[j] = hbuf[j + 1u];
        if (ht > 0) hbuf[ht - 1u] = cur;
    }
}

__global__ void conv1d_hist_update_kernel(float *hist, const float *x, uint32_t T, uint32_t C, uint32_t K) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    if (ht == 0) return;
    float tmp[8];
    for (uint32_t j = 0; j < ht; j++) {
        const int32_t src_t = (int32_t)T - (int32_t)ht + (int32_t)j;
        tmp[j] = src_t < 0 ? hist[(uint64_t)(src_t + (int32_t)ht) * C + c]
                           : x[(uint64_t)src_t * C + c];
    }
    for (uint32_t j = 0; j < ht; j++) hist[(uint64_t)j * C + c] = tmp[j];
}

/* 8a. Warp-per-dv-column GDP scan for qk_d == 128, v_d % 4 == 0:
 * Block (32 lanes x 4 warps = 128 threads), Grid (v_heads, v_d / 4) = 384 blocks on Nano.
 * Each lane owns 4 consecutive dk rows of column dv (only 4 state registers -> 100% occupancy).
 * ZERO __syncthreads(), ZERO shared memory, fused kn2+sk warp-xor reductions, coalesced float4 loads.
 * Bit-identical across T=1 base decode and T=2..4 MTP verify. */
__global__ void __launch_bounds__(128, 8) gdp_scan_warp_kernel(
        float * __restrict__ o_out, float * __restrict__ S_buf, float * __restrict__ S_snap_t0,
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ dec_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ a_log, const float * __restrict__ dt_bias,
        uint32_t T, uint32_t qk_heads, uint32_t v_heads,
        uint32_t v_d, uint32_t nh, float decay_lb, uint32_t snap_steps) {
    const uint32_t hv = blockIdx.x;
    const uint32_t lane = threadIdx.x; /* 0..31: dk = lane*4 .. lane*4+3 */
    const uint32_t wy = threadIdx.y;   /* 0..3 */
    const uint32_t dv = blockIdx.y * 4u + wy;
    if (hv >= v_heads || dv >= v_d) return;

    const uint32_t qk_d = 128u;
    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * qk_d;
    const uint32_t v_dim = v_heads * v_d;
    const float q_scale = 0.08838834764831844f; /* rsqrtf(128.0f) */
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    const uint32_t dk0 = lane * 4u;
    float *Sh = S_buf + (uint64_t)hv * qk_d * v_d;
    float s0 = Sh[(uint64_t)(dk0 + 0u) * v_d + dv];
    float s1 = Sh[(uint64_t)(dk0 + 1u) * v_d + dv];
    float s2 = Sh[(uint64_t)(dk0 + 2u) * v_d + dv];
    float s3 = Sh[(uint64_t)(dk0 + 3u) * v_d + dv];

    for (uint32_t t = 0; t < T; t++) {
        /* 1. Decay gate */
        float ld = -a_exp * softplusf(dec_raw[(uint64_t)t * v_heads + hv] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        const float alpha = expf(ld);
        s0 *= alpha; s1 *= alpha; s2 *= alpha; s3 *= alpha;

        /* 2. nh sequential Householder delta steps (zero __syncthreads!) */
        for (uint32_t step = 0; step < nh; step++) {
            const float *kt = k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * qk_d;
            const float4 k4 = ((const float4 *)kt)[lane];
            float kn2 = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
            float sk  = s0 * k4.x + s1 * k4.y + s2 * k4.z + s3 * k4.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                kn2 += __shfl_xor_sync(0xffffffffu, kn2, off);
                sk  += __shfl_xor_sync(0xffffffffu, sk, off);
            }
            const float kinv = rsqrtf(kn2 + 1e-6f);
            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);
            const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv];
            const float delta_k = beta * (vt - sk * kinv) * kinv;
            s0 += k4.x * delta_k;
            s1 += k4.y * delta_k;
            s2 += k4.z * delta_k;
            s3 += k4.w * delta_k;
        }

        /* 3. Query readout */
        const float *qt = q + ((uint64_t)t * qk_dim + (uint64_t)hqk * qk_d);
        const float4 q4 = ((const float4 *)qt)[lane];
        float qn2 = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
        float acc = s0 * q4.x + s1 * q4.y + s2 * q4.z + s3 * q4.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qn2 += __shfl_xor_sync(0xffffffffu, qn2, off);
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0u) {
            o_out[(uint64_t)t * v_dim + (uint64_t)hv * v_d + dv] = acc * rsqrtf(qn2 + 1e-6f) * q_scale;
        }
        if (t < snap_steps && S_snap_t0) {
            float *Ssnap = S_snap_t0 + (uint64_t)t * v_heads * qk_d * v_d + (uint64_t)hv * qk_d * v_d;
            Ssnap[(uint64_t)(dk0 + 0u) * v_d + dv] = s0;
            Ssnap[(uint64_t)(dk0 + 1u) * v_d + dv] = s1;
            Ssnap[(uint64_t)(dk0 + 2u) * v_d + dv] = s2;
            Ssnap[(uint64_t)(dk0 + 3u) * v_d + dv] = s3;
        }
    }

    Sh[(uint64_t)(dk0 + 0u) * v_d + dv] = s0;
    Sh[(uint64_t)(dk0 + 1u) * v_d + dv] = s1;
    Sh[(uint64_t)(dk0 + 2u) * v_d + dv] = s2;
    Sh[(uint64_t)(dk0 + 3u) * v_d + dv] = s3;
}

/* 8a-WY (P2): 2-kernel Fused Tensor-Core (TF32->FP32) Chunkwise Parallel WY for GDP prefill.
 * Chunk size B=16 tokens -> N = 16*nh <= 48 Householder steps per chunk.
 * Stage 1 (grid: v_heads x C_sub): wmma TF32 Gram (K@K^T, Q@K^T), warp-parallel block-3x3 (I+A)^{-1},
 *         wmma TF32 W = T@K_bdk & U_tilde = T@V_b.
 * Stage 2 (grid: v_heads x v_d/16): S[128, 16] kept in SMEM across all chunks; all 4 warps run
 *         lockstep wmma TF32 for U = U_tilde - W@S, O = Q_dec@S + M@U, S = exp(G)*S + K_dec^T@U.
 * Reuses idle mmq_down_scratch (0 extra VRAM). */
#if !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void wmma_tf32_rr_16x16(
        float *dst, int ldd, const float *A, int lda, const float *B, int ldb,
        int K, bool accum, float alpha, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> fc;
    if (accum) {
        wmma::load_matrix_sync(fc, dst, ldd, wmma::mem_row_major);
        if (beta != 1.0f) {
#pragma unroll
            for (int t = 0; t < fc.num_elements; t++) fc.x[t] *= beta;
        }
    } else {
        wmma::fill_fragment(fc, 0.0f);
    }
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> prod;
    if (alpha != 1.0f && accum) wmma::fill_fragment(prod, 0.0f);
    for (int k = 0; k < K; k += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fb;
        wmma::load_matrix_sync(fa, A + k, lda);
        wmma::load_matrix_sync(fb, B + k * ldb, ldb);
#pragma unroll
        for (int t = 0; t < fa.num_elements; t++) fa.x[t] = wmma::__float_to_tf32(fa.x[t]);
#pragma unroll
        for (int t = 0; t < fb.num_elements; t++) fb.x[t] = wmma::__float_to_tf32(fb.x[t]);
        if (alpha != 1.0f && accum) wmma::mma_sync(prod, fa, fb, prod);
        else wmma::mma_sync(fc, fa, fb, fc);
    }
    if (alpha != 1.0f) {
        if (accum) {
#pragma unroll
            for (int t = 0; t < fc.num_elements; t++) fc.x[t] += alpha * prod.x[t];
        } else {
#pragma unroll
            for (int t = 0; t < fc.num_elements; t++) fc.x[t] *= alpha;
        }
    }
    wmma::store_matrix_sync(dst, fc, ldd, wmma::mem_row_major);
#else
    (void)dst; (void)ldd; (void)A; (void)lda; (void)B; (void)ldb; (void)K; (void)accum; (void)alpha; (void)beta;
#endif
}

__device__ __forceinline__ void wmma_tf32_rc_16x16(
        float *dst, int ldd, const float *A, int lda, const float *B, int ldb, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    for (int k = 0; k < K; k += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, A + k, lda);
        wmma::load_matrix_sync(fb, B + k, ldb);
#pragma unroll
        for (int t = 0; t < fa.num_elements; t++) fa.x[t] = wmma::__float_to_tf32(fa.x[t]);
#pragma unroll
        for (int t = 0; t < fb.num_elements; t++) fb.x[t] = wmma::__float_to_tf32(fb.x[t]);
        wmma::mma_sync(fc, fa, fb, fc);
    }
    wmma::store_matrix_sync(dst, fc, ldd, wmma::mem_row_major);
#else
    (void)dst; (void)ldd; (void)A; (void)lda; (void)B; (void)ldb; (void)K;
#endif
}

__device__ __forceinline__ void wmma_tf32_cr_16x16(
        float *dst, int ldd, const float *A, int lda, const float *B, int ldb,
        int K, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> fc;
    wmma::load_matrix_sync(fc, dst, ldd, wmma::mem_row_major);
#pragma unroll
    for (int t = 0; t < fc.num_elements; t++) fc.x[t] *= beta;
    for (int k = 0; k < K; k += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::col_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fb;
        wmma::load_matrix_sync(fa, A + k * lda, lda);
        wmma::load_matrix_sync(fb, B + k * ldb, ldb);
#pragma unroll
        for (int t = 0; t < fa.num_elements; t++) fa.x[t] = wmma::__float_to_tf32(fa.x[t]);
#pragma unroll
        for (int t = 0; t < fb.num_elements; t++) fb.x[t] = wmma::__float_to_tf32(fb.x[t]);
        wmma::mma_sync(fc, fa, fb, fc);
    }
    wmma::store_matrix_sync(dst, fc, ldd, wmma::mem_row_major);
#else
    (void)dst; (void)ldd; (void)A; (void)lda; (void)B; (void)ldb; (void)K; (void)beta;
#endif
}

__global__ void __launch_bounds__(128, 2) gdp_wy16_stage1_kernel(
        float * __restrict__ W_out, float * __restrict__ Kd_out, float * __restrict__ U_out,
        float * __restrict__ Qd_out, float * __restrict__ M_out, float * __restrict__ G_end_out,
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ dec_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ a_log, const float * __restrict__ dt_bias,
        uint32_t t_base, uint32_t qk_heads, uint32_t v_heads, uint32_t v_d, uint32_t nh, float decay_lb) {
    const uint32_t hv = blockIdx.x;
    const uint32_t c  = blockIdx.y;
    const uint32_t bc = c * v_heads + hv;
    const uint32_t tid  = threadIdx.x; /* 0..127 */
    const uint32_t warp = tid >> 5;    /* 0..3 */
    const uint32_t lane = tid & 31u;   /* 0..31 */
    const uint32_t t0 = t_base + c * 16u;
    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * 128u;
    const uint32_t v_dim  = v_heads * v_d;
    const uint32_t N = 16u * nh; /* 16, 32, or 48 */

    extern __shared__ float smem[];
    float *sh_K    = smem;                           /* 48*128 = 6144 floats (24 KiB) */
    float *sh_Q    = sh_K + 6144;                    /* 16*128 = 2048 floats ( 8 KiB) */
    float *sh_A    = sh_Q + 2048;                    /* 48*48  = 2304 floats ( 9 KiB) */
    float *sh_tmp  = sh_A + 2304;                    /* 3*256  =  768 floats ( 3 KiB) */
    float *sh_G    = sh_tmp + 768;                   /* 16 floats */
    float *sh_beta = sh_G + 16;                      /* 48 floats */

    /* 1. Inclusive prefix sum of per-token log-decay (B=16) */
    if (warp == 0u) {
        const float a_exp = expf(a_log[hv]);
        const float dt_b = dt_bias[hv];
        float ld = (lane < 16u) ? (-a_exp * softplusf(dec_raw[(uint64_t)(t0 + lane) * v_heads + hv] + dt_b)) : 0.0f;
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            float up = __shfl_up_sync(0xffffffffu, ld, off);
            if ((int)lane >= off && lane < 16u) ld += up;
        }
        if (lane < 16u) sh_G[lane] = ld;
        if (lane == 15u) G_end_out[bc] = ld;
    }
    __syncthreads();
    const float g_end = sh_G[15];

    /* 2. Load & normalize K into sh_K[N, 128], emit K_dec; load & normalize Q into sh_Q[16, 128], emit Q_dec */
    float4 *kd_bc = (float4 *)(Kd_out + (uint64_t)bc * N * 128u);
    for (uint32_t i = warp; i < N; i += 4u) {
        const uint32_t tau = i / nh;
        const uint32_t step = i - tau * nh;
        const float *kt = k + (uint64_t)(t0 + tau) * nh * qk_dim + (uint64_t)(hqk * nh + step) * 128u;
        const float4 k4 = ((const float4 *)kt)[lane];
        float kn2 = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) kn2 += __shfl_xor_sync(0xffffffffu, kn2, off);
        const float kinv = rsqrtf(kn2 + 1e-6f);
        const float4 kh = make_float4(k4.x * kinv, k4.y * kinv, k4.z * kinv, k4.w * kinv);
        ((float4 *)(sh_K + i * 128u))[lane] = kh;
        const float sc_d = expf(g_end - sh_G[tau]);
        kd_bc[(uint64_t)i * 32u + lane] = make_float4(kh.x * sc_d, kh.y * sc_d, kh.z * sc_d, kh.w * sc_d);
        if (lane == 0u) sh_beta[i] = sigmoidf(beta_raw[(uint64_t)(t0 + tau) * nh * v_heads + (uint64_t)hv * nh + step]);
    }
    float4 *qd_bc = (float4 *)(Qd_out + (uint64_t)bc * 16u * 128u);
    const float q_scale = 0.08838834764831844f;
    for (uint32_t tau = warp; tau < 16u; tau += 4u) {
        const float *qt = q + (uint64_t)(t0 + tau) * qk_dim + (uint64_t)hqk * 128u;
        const float4 q4 = ((const float4 *)qt)[lane];
        float qn2 = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qn2 += __shfl_xor_sync(0xffffffffu, qn2, off);
        const float qinv = rsqrtf(qn2 + 1e-6f) * q_scale;
        const float4 qh = make_float4(q4.x * qinv, q4.y * qinv, q4.z * qinv, q4.w * qinv);
        ((float4 *)(sh_Q + tau * 128u))[lane] = qh;
        const float sc_q = expf(sh_G[tau]);
        qd_bc[(uint64_t)tau * 32u + lane] = make_float4(qh.x * sc_q, qh.y * sc_q, qh.z * sc_q, qh.w * sc_q);
    }
    __syncthreads();

    /* 3. Tensor-Core Gram: A = K_hat @ K_hat^T (lower tiles of nh x nh) AND M = Q_hat @ K_hat^T (1 x nh) */
    const uint32_t n_a_tiles = (nh * (nh + 1u)) >> 1; /* 1, 3, or 6 */
    const uint32_t total_g_tiles = n_a_tiles + nh;    /* 2, 5, or 9 */
    float *m_bc = M_out + (uint64_t)bc * 16u * N;
    for (uint32_t gt = warp; gt < total_g_tiles; gt += 4u) {
        if (gt < n_a_tiles) {
            uint32_t bi = 0u, rem = gt;
            while (rem > bi) { rem -= (bi + 1u); bi++; }
            const uint32_t bj = rem;
            wmma_tf32_rc_16x16(sh_A + (bi * 16u) * N + bj * 16u, (int)N,
                               sh_K + (bi * 16u) * 128u, 128,
                               sh_K + (bj * 16u) * 128u, 128, 128);
        } else {
            const uint32_t bj = gt - n_a_tiles;
            wmma_tf32_rc_16x16(m_bc + bj * 16u, (int)N,
                               sh_Q, 128,
                               sh_K + (bj * 16u) * 128u, 128, 128);
        }
    }
    __syncthreads();

    /* 4. Mask & decay-scale sh_A (strictly lower, diag=1, upper=0) and M_out */
    for (uint32_t idx = tid; idx < N * N; idx += 128u) {
        const uint32_t i = idx / N, j = idx - i * N;
        if (j < i) sh_A[idx] *= sh_beta[i] * expf(sh_G[i / nh] - sh_G[j / nh]);
        else sh_A[idx] = (j == i) ? 1.0f : 0.0f;
    }
    for (uint32_t idx = tid; idx < 16u * N; idx += 128u) {
        const uint32_t tau = idx / N, j = idx - tau * N;
        if (j <= tau * nh + nh - 1u) m_bc[idx] *= expf(sh_G[tau] - sh_G[j / nh]);
        else m_bc[idx] = 0.0f;
    }
    __syncthreads();

    /* 5. Block-nh x nh exact triangular inversion of sh_A -> T_WY:
     *    5a. Warps 0..nh-1 invert diagonal 16x16 blocks L00, L11, L22 in parallel (zero __syncthreads!). */
    if (warp < nh) {
        const uint32_t b0 = warp * 16u;
        float *Lb = sh_A + b0 * N + b0;
        for (uint32_t i = 1u; i < 16u; i++) {
            float t_ij = 0.0f;
            if (lane < i) {
                float s = Lb[i * N + lane];
                for (uint32_t kk = lane + 1u; kk < i; kk++) s += Lb[i * N + kk] * Lb[kk * N + lane];
                t_ij = -s;
            }
            __syncwarp();
            if (lane < i) Lb[i * N + lane] = t_ij;
            __syncwarp();
        }
    }
    __syncthreads();

    /*    5b. Off-diagonal 16x16 blocks via wmma TF32 */
    if (nh >= 2u) {
        float *T00 = sh_A;
        float *T11 = sh_A + 16u * N + 16u;
        float *A10 = sh_A + 16u * N;
        if (warp == 0u) {
            wmma_tf32_rr_16x16(sh_tmp, 16, A10, (int)N, T00, (int)N, 16, false, 1.0f, 0.0f);
        } else if (nh == 3u && warp == 1u) {
            float *A21 = sh_A + 32u * N + 16u;
            wmma_tf32_rr_16x16(sh_tmp + 256, 16, A21, (int)N, T11, (int)N, 16, false, 1.0f, 0.0f);
        } else if (nh == 3u && warp == 2u) {
            float *A20 = sh_A + 32u * N;
            wmma_tf32_rr_16x16(sh_tmp + 512, 16, A20, (int)N, T00, (int)N, 16, false, 1.0f, 0.0f);
        }
        __syncthreads();
        if (warp == 0u) {
            /* T10 = -T11 @ (A10 @ T00) */
            wmma_tf32_rr_16x16(A10, (int)N, T11, (int)N, sh_tmp, 16, 16, false, -1.0f, 0.0f);
        } else if (nh == 3u && warp == 1u) {
            float *T22 = sh_A + 32u * N + 32u;
            /* sh_tmp+512 holds A20@T00; first compute T21 = -T22 @ (A21 @ T11) into sh_tmp (wait: A21 still needed for T20!) */
            wmma_tf32_rr_16x16(sh_tmp + 256, 16, T22, (int)N, sh_tmp + 256, 16, 16, false, -1.0f, 0.0f);
        }
        __syncthreads();
        if (nh == 3u && warp == 0u) {
            float *A21 = sh_A + 32u * N + 16u;
            float *A20 = sh_A + 32u * N;
            float *T22 = sh_A + 32u * N + 32u;
            /* sh_tmp+512 += A21 @ T10 (T10 is now in A10) */
            wmma_tf32_rr_16x16(sh_tmp + 512, 16, A21, (int)N, A10, (int)N, 16, true, 1.0f, 1.0f);
            __syncwarp();
            /* T20 = -T22 @ (A20@T00 + A21@T10) */
            wmma_tf32_rr_16x16(A20, (int)N, T22, (int)N, sh_tmp + 512, 16, 16, false, -1.0f, 0.0f);
            /* Copy T21 from sh_tmp+256 into A21 */
            for (uint32_t idx = lane; idx < 256u; idx += 32u) {
                A21[(idx >> 4) * N + (idx & 15u)] = sh_tmp[256u + idx];
            }
        }
        __syncthreads();
    }

    /* 6. Scale sh_K in-place to K_bdk = beta * exp(G) * K_hat, then W = T_WY @ K_bdk via wmma TF32 */
    for (uint32_t i = 0u; i < N; i++) {
        sh_K[i * 128u + tid] *= sh_beta[i] * expf(sh_G[i / nh]);
    }
    __syncthreads();
    float *w_bc = W_out + (uint64_t)bc * N * 128u;
    const uint32_t w_tiles = nh * 8u; /* nh rows of 16 x 8 cols of 16 */
    for (uint32_t wt = warp; wt < w_tiles; wt += 4u) {
        const uint32_t bi = wt >> 3;
        const uint32_t bj = wt & 7u;
        /* T_WY is block lower-triangular: only K = (bi+1)*16 columns are non-zero! */
        wmma_tf32_rr_16x16(w_bc + (bi * 16u) * 128u + bj * 16u, 128,
                           sh_A + (bi * 16u) * N, (int)N,
                           sh_K + bj * 16u, 128, (int)((bi + 1u) * 16u), false, 1.0f, 0.0f);
    }
    __syncthreads();

    /* 7. Load V_b = beta * V into sh_K[N, v_d], then U_tilde = T_WY @ V_b via wmma TF32 */
    for (uint32_t idx = tid; idx < N * v_d; idx += 128u) {
        const uint32_t i = idx / v_d;
        const uint32_t d = idx - i * v_d;
        const uint32_t tau = i / nh;
        const uint32_t step = i - tau * nh;
        sh_K[idx] = sh_beta[i] * v[(uint64_t)(t0 + tau) * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + d];
    }
    __syncthreads();
    float *u_bc = U_out + (uint64_t)bc * N * v_d;
    const uint32_t vd_tiles = v_d >> 4;
    const uint32_t u_tiles = nh * vd_tiles;
    for (uint32_t ut = warp; ut < u_tiles; ut += 4u) {
        const uint32_t bi = ut / vd_tiles;
        const uint32_t bj = ut - bi * vd_tiles;
        wmma_tf32_rr_16x16(u_bc + (bi * 16u) * v_d + bj * 16u, (int)v_d,
                           sh_A + (bi * 16u) * N, (int)N,
                           sh_K + bj * 16u, (int)v_d, (int)((bi + 1u) * 16u), false, 1.0f, 0.0f);
    }
}

__global__ void __launch_bounds__(128, 2) gdp_wy16_stage2_kernel(
        float * __restrict__ o_out, float * __restrict__ S_buf,
        const float * __restrict__ W_in, const float * __restrict__ Kd_in,
        const float * __restrict__ U_in, const float * __restrict__ Qd_in,
        const float * __restrict__ M_in, const float * __restrict__ G_end_in,
        uint32_t t_base, uint32_t C_sub, uint32_t v_heads, uint32_t v_d, uint32_t nh) {
    const uint32_t hv  = blockIdx.x;
    const uint32_t dv0 = blockIdx.y * 16u;
    const uint32_t tid = threadIdx.x; /* 0..127 */
    const uint32_t warp = tid >> 5;   /* 0..3 */
    const uint32_t v_dim = v_heads * v_d;
    const uint32_t N = 16u * nh;

    extern __shared__ float smem[];
    float *sh_WK = smem;              /* 48*128 = 6144 floats (24 KiB) */
    float *sh_Q  = sh_WK + 6144;      /* 16*128 = 2048 floats ( 8 KiB) */
    float *sh_S  = sh_Q  + 2048;      /* 128*16 = 2048 floats ( 8 KiB) */
    float *sh_U  = sh_S  + 2048;      /* 48*16  =  768 floats ( 3 KiB) */
    float *sh_M  = sh_U  + 768;       /* 16*48  =  768 floats ( 3 KiB) */
    float *sh_O  = sh_M  + 768;       /* 16*16  =  256 floats ( 1 KiB) */

    /* Load S[hv, 128, dv0..dv0+15] into sh_S once for the entire super-chunk */
    float *Sh = S_buf + (uint64_t)hv * 128u * v_d + dv0;
    for (uint32_t idx = tid; idx < 128u * 16u; idx += 128u) {
        sh_S[idx] = Sh[(uint64_t)(idx >> 4) * v_d + (idx & 15u)];
    }
    __syncthreads();

    for (uint32_t c = 0u; c < C_sub; c++) {
        const uint32_t bc = c * v_heads + hv;
        /* 1. Coalesced float4 load of W_c, Q_dec_c, U_tilde_c, M_c */
        const float4 *w_src = (const float4 *)(W_in + (uint64_t)bc * N * 128u);
        float4 *wk_dst = (float4 *)sh_WK;
        for (uint32_t idx = tid; idx < N * 32u; idx += 128u) wk_dst[idx] = w_src[idx];
        const float4 *q_src = (const float4 *)(Qd_in + (uint64_t)bc * 16u * 128u);
        float4 *q_dst = (float4 *)sh_Q;
        for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) q_dst[idx] = q_src[idx];
        const float *u_src = U_in + (uint64_t)bc * N * v_d + dv0;
        for (uint32_t idx = tid; idx < N * 16u; idx += 128u) {
            sh_U[idx] = u_src[(uint64_t)(idx >> 4) * v_d + (idx & 15u)];
        }
        const float *m_src = M_in + (uint64_t)bc * 16u * N;
        for (uint32_t idx = tid; idx < 16u * N; idx += 128u) sh_M[idx] = m_src[idx];
        __syncthreads();

        /* 2. All 4 warps in lockstep:
         *    Warps 0..nh-1: U_c[bi] = U_tilde_c[bi] - W_c[bi] @ sh_S (16 wmma_sync)
         *    Warp 3:        sh_O    = Q_dec_c @ sh_S                 (16 wmma_sync) */
        if (warp < nh) {
            wmma_tf32_rr_16x16(sh_U + (warp * 16u) * 16u, 16,
                               sh_WK + (warp * 16u) * 128u, 128,
                               sh_S, 16, 128, true, -1.0f, 1.0f);
        } else if (warp == 3u) {
            wmma_tf32_rr_16x16(sh_O, 16, sh_Q, 128, sh_S, 16, 128, false, 1.0f, 0.0f);
        }
        __syncthreads();

        /* 3. Warp 0 finishes O_c += M_c @ U_c (2..6 wmma_sync); then all 4 warps load K_dec_c & scatter o_out */
        if (warp == 0u) {
            wmma_tf32_rr_16x16(sh_O, 16, sh_M, (int)N, sh_U, 16, (int)N, true, 1.0f, 1.0f);
        }
        const float4 *kd_src = (const float4 *)(Kd_in + (uint64_t)bc * N * 128u);
        for (uint32_t idx = tid; idx < N * 32u; idx += 128u) wk_dst[idx] = kd_src[idx];
        __syncthreads();

        for (uint32_t idx = tid; idx < 256u; idx += 128u) {
            const uint32_t tau = idx >> 4, d = idx & 15u;
            o_out[(uint64_t)(t_base + c * 16u + tau) * v_dim + (uint64_t)hv * v_d + dv0 + d] = sh_O[idx];
        }

        /* 4. All 4 warps update sh_S = exp(G_end) * sh_S + K_dec_c^T @ sh_U (2 tiles of 16x16 per warp) */
        const float sc = expf(G_end_in[bc]);
        const uint32_t dk_w0 = warp * 32u;
        wmma_tf32_cr_16x16(sh_S + (dk_w0 +  0u) * 16u, 16, sh_WK + dk_w0 +  0u, 128, sh_U, 16, (int)N, sc);
        wmma_tf32_cr_16x16(sh_S + (dk_w0 + 16u) * 16u, 16, sh_WK + dk_w0 + 16u, 128, sh_U, 16, (int)N, sc);
        if (c + 1u < C_sub) __syncthreads();
    }

    __syncthreads();
    for (uint32_t idx = tid; idx < 128u * 16u; idx += 128u) {
        Sh[(uint64_t)(idx >> 4) * v_d + (idx & 15u)] = sh_S[idx];
    }
}
#endif

/* 8b. High-occupancy register-resident GDP scan for qk_d == 128, v_d % 16 == 0.
 * Block: (16 dv-cols, 8 dk-slices of 16) = 128 threads. Each thread keeps only 16
 * floats of S in registers (zero local-memory spills) and accesses S_buf coalesced
 * along dv. Grid: (v_heads, v_d / 16) = 96 blocks on Nano (full 82-SM occupancy). */
__global__ void __launch_bounds__(128, 4) gdp_scan_fast128_kernel(
        float * __restrict__ o_out, float * __restrict__ S_buf, float * __restrict__ S_snap_t0,
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ dec_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ a_log, const float * __restrict__ dt_bias,
        uint32_t T, uint32_t qk_heads, uint32_t v_heads,
        uint32_t v_d, uint32_t nh, float decay_lb, uint32_t snap_steps) {
    const uint32_t hv = blockIdx.x;
    const uint32_t tx = threadIdx.x; /* 0..15: dv within tile */
    const uint32_t ty = threadIdx.y; /* 0..7: dk slice of 16 */
    const uint32_t tid = ty * 16u + tx; /* 0..127 */
    const uint32_t dv = blockIdx.y * 16u + tx;
    const uint32_t dk0 = ty * 16u;
    if (hv >= v_heads || dv >= v_d) return;

    const uint32_t qk_d = 128u;
    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * qk_d;
    const uint32_t v_dim = v_heads * v_d;
    const float q_scale = 0.08838834764831844f; /* rsqrtf(128.0f) */
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    float *Sh = S_buf + (uint64_t)hv * qk_d * v_d;
    float s[16];
#pragma unroll
    for (uint32_t r = 0; r < 16u; r++) {
        s[r] = Sh[(uint64_t)(dk0 + r) * v_d + dv];
    }

    __shared__ float vec_sh[2][128];
    __shared__ float norm_sh[2][4];
    __shared__ float dot_sh[8][16];

    uint32_t pb = 0u;
    for (uint32_t t = 0; t < T; t++) {
        /* 1. Decay gate */
        float ld = -a_exp * softplusf(dec_raw[(uint64_t)t * v_heads + hv] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        const float alpha = expf(ld);
#pragma unroll
        for (uint32_t r = 0; r < 16u; r++) s[r] *= alpha;

        /* 2. nh sequential Householder delta steps */
        for (uint32_t step = 0; step < nh; step++) {
            const float *kt = k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * qk_d;
            const float kv = kt[tid];
            vec_sh[pb][tid] = kv;
            float kn2 = kv * kv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) kn2 += __shfl_xor_sync(0xffffffffu, kn2, off);
            if ((tid & 31u) == 0u) norm_sh[pb][tid >> 5u] = kn2;
            __syncthreads();

            const float tot_kn2 = norm_sh[pb][0] + norm_sh[pb][1] + norm_sh[pb][2] + norm_sh[pb][3];
            const float kinv = rsqrtf(tot_kn2 + 1e-6f);
            float sk = 0.0f;
#pragma unroll
            for (uint32_t r = 0; r < 16u; r++) sk += s[r] * vec_sh[pb][dk0 + r];
            dot_sh[ty][tx] = sk;
            __syncthreads();

            const float sk_tot = (dot_sh[0][tx] + dot_sh[1][tx] + dot_sh[2][tx] + dot_sh[3][tx] +
                                  dot_sh[4][tx] + dot_sh[5][tx] + dot_sh[6][tx] + dot_sh[7][tx]) * kinv;
            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);
            const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv];
            const float delta_k = beta * (vt - sk_tot) * kinv;
#pragma unroll
            for (uint32_t r = 0; r < 16u; r++) s[r] += vec_sh[pb][dk0 + r] * delta_k;
            pb ^= 1u;
        }

        /* 3. Query readout */
        const float *qt = q + ((uint64_t)t * qk_dim + (uint64_t)hqk * qk_d);
        const float qv = qt[tid];
        vec_sh[pb][tid] = qv;
        float qn2 = qv * qv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qn2 += __shfl_xor_sync(0xffffffffu, qn2, off);
        if ((tid & 31u) == 0u) norm_sh[pb][tid >> 5u] = qn2;
        __syncthreads();

        const float tot_qn2 = norm_sh[pb][0] + norm_sh[pb][1] + norm_sh[pb][2] + norm_sh[pb][3];
        const float qinv = rsqrtf(tot_qn2 + 1e-6f) * q_scale;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 16u; r++) acc += s[r] * vec_sh[pb][dk0 + r];
        dot_sh[ty][tx] = acc;
        __syncthreads();

        if (ty == 0u) {
            const float o_val = (dot_sh[0][tx] + dot_sh[1][tx] + dot_sh[2][tx] + dot_sh[3][tx] +
                                 dot_sh[4][tx] + dot_sh[5][tx] + dot_sh[6][tx] + dot_sh[7][tx]) * qinv;
            o_out[(uint64_t)t * v_dim + (uint64_t)hv * v_d + dv] = o_val;
        }
        if (t < snap_steps && S_snap_t0) {
            float *Ssnap = S_snap_t0 + (uint64_t)t * v_heads * qk_d * v_d + (uint64_t)hv * qk_d * v_d;
#pragma unroll
            for (uint32_t r = 0; r < 16u; r++) {
                Ssnap[(uint64_t)(dk0 + r) * v_d + dv] = s[r];
            }
        }
        pb ^= 1u;
    }

#pragma unroll
    for (uint32_t r = 0; r < 16u; r++) {
        Sh[(uint64_t)(dk0 + r) * v_d + dv] = s[r];
    }
}

/* 8. Generalized Delta Product (GDP, n_h Householder steps) recurrent scan.
 * One block per v-head; one thread per dv column (blockDim.x = v_head_dim).
 * S[dk, dv] stays resident in registers across all T tokens! */
__global__ void gdp_scan_kernel(float *o_out, float *S_buf, float *S_snap_t0,
        const float *q, const float *k, const float *v,
        const float *dec_raw, const float *beta_raw,
        const float *a_log, const float *dt_bias,
        uint32_t T, uint32_t qk_heads, uint32_t v_heads,
        uint32_t qk_d, uint32_t v_d, uint32_t nh, float decay_lb, uint32_t snap_steps) {
    const uint32_t hv = blockIdx.x;
    const uint32_t dv = threadIdx.x;
    if (hv >= v_heads || dv >= v_d) return;

    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * qk_d;
    const uint32_t v_dim = v_heads * v_d;
    const float q_scale = rsqrtf((float)qk_d);
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    float *Sh = S_buf + (uint64_t)hv * qk_d * v_d;
    float s_col[128];
    for (uint32_t dk = 0; dk < qk_d; dk++) {
        s_col[dk] = Sh[(uint64_t)dk * v_d + dv];
    }

    __shared__ float k_sh[128];
    __shared__ float q_sh[128];
    __shared__ float red[8];

    for (uint32_t t = 0; t < T; t++) {
        /* 1. Decay gate (clamped lower bound in log-space, applied before u=0) */
        float ld = -a_exp * softplusf(dec_raw[(uint64_t)t * v_heads + hv] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        const float alpha = expf(ld);
        for (uint32_t dk = 0; dk < qk_d; dk++) s_col[dk] *= alpha;

        /* 2. nh sequential Householder delta steps */
        for (uint32_t step = 0; step < nh; step++) {
            const float *kt = k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * qk_d;
            float kn2 = 0.0f;
            for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) {
                const float kv = kt[dk];
                k_sh[dk] = kv;
                kn2 += kv * kv;
            }
            const float kinv = rsqrtf(block_sum(kn2, red) + 1e-6f);
            for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) k_sh[dk] *= kinv;
            __syncthreads();

            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);
            const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv];
            float sk = 0.0f;
            for (uint32_t dk = 0; dk < qk_d; dk++) sk += s_col[dk] * k_sh[dk];
            const float delta = beta * (vt - sk);
            for (uint32_t dk = 0; dk < qk_d; dk++) s_col[dk] += k_sh[dk] * delta;
            __syncthreads();
        }

        /* 3. Query readout */
        const float *qt = q + ((uint64_t)t * qk_dim + (uint64_t)hqk * qk_d);
        float qn2 = 0.0f;
        for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) {
            const float qv = qt[dk];
            q_sh[dk] = qv;
            qn2 += qv * qv;
        }
        const float qinv = rsqrtf(block_sum(qn2, red) + 1e-6f) * q_scale;
        for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) q_sh[dk] *= qinv;
        __syncthreads();

        float acc = 0.0f;
        for (uint32_t dk = 0; dk < qk_d; dk++) acc += s_col[dk] * q_sh[dk];
        o_out[((uint64_t)t * v_dim) + (uint64_t)hv * v_d + dv] = acc;
        if (t < snap_steps && S_snap_t0) {
            float *Ssnap = S_snap_t0 + (uint64_t)t * v_heads * qk_d * v_d + (uint64_t)hv * qk_d * v_d;
            for (uint32_t dk = 0; dk < qk_d; dk++) {
                Ssnap[(uint64_t)dk * v_d + dv] = s_col[dk];
            }
        }
        __syncthreads();
    }

    for (uint32_t dk = 0; dk < qk_d; dk++) {
        Sh[(uint64_t)dk * v_d + dv] = s_col[dk];
    }
}

/* 9. Mamba2 grouped gated RMSNorm: rmsnorm_group(o * silu(gate)) * w */
__global__ void gdp_gated_rms_kernel(float *out, const float *o, const float *gate,
        const float *w, uint32_t T, uint32_t n_groups, uint32_t group_size, float eps) {
    const uint32_t g = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || g >= n_groups) return;
    __shared__ float sh_sum[8];
    const uint32_t total = n_groups * group_size;
    const uint64_t base = (uint64_t)t * total + (uint64_t)g * group_size;
    const float *wg = w + (uint64_t)g * group_size;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float v = o[base + i] * siluf(gate[base + i]);
        out[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)group_size + eps);
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        out[base + i] = out[base + i] * inv * wg[i];
    }
}

/* 10. KV cache store */
__global__ void kv_store_kernel(float *kv_k, float *kv_v,
        const float *k_in, const float *v_in,
        uint32_t T, uint32_t kv_dim, uint32_t pos0_arg, const uint32_t *d_pos0) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= kv_dim) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint64_t dst = (uint64_t)(pos0 + t) * kv_dim + d;
    const uint64_t src = (uint64_t)t * kv_dim + d;
    kv_k[dst] = k_in[src];
    kv_v[dst] = v_in[src];
}

/* 10b. KV cache store, FP16 storage (DS4_M5_KV=f16) */
__global__ void kv_store_f16_kernel(__half *kv_k, __half *kv_v,
        const float *k_in, const float *v_in,
        uint32_t T, uint32_t kv_dim, uint32_t pos0_arg, const uint32_t *d_pos0) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= kv_dim) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint64_t dst = (uint64_t)(pos0 + t) * kv_dim + d;
    const uint64_t src = (uint64_t)t * kv_dim + d;
    kv_k[dst] = __float2half_rn(k_in[src]);
    kv_v[dst] = __float2half_rn(v_in[src]);
}

/* KV precision mode, pushed by ds4.c (m5_graph_alloc) so allocation sizes and
 * kernels always agree: 0 = FP32 (reference), 1 = FP16, 2 = FP8 e4m3.
 * 3 = INT8 (q8: symmetric, same row layout as FP8, scale = amax / 127).
 * g_m5_idx_fp8: DSA indexer keys stored as 1 = FP8 e4m3 (fp8_indexer), 2 = INT8. */
static int g_m5_kv_mode = 0;
static int g_m5_idx_fp8 = 0;
static bool m5_kv_f16(void) { return g_m5_kv_mode == 1; }
static bool m5_kv_fp8(void) { return g_m5_kv_mode == 2; }
static bool m5_kv_q8(void) { return g_m5_kv_mode == 3; }

/* FP8 e4m3 (OCP "fn", max 448, no inf) with one FP32 scale per (token, head):
 * an FP8 row is [kv_dim bytes of e4m3 | n_kv_heads FP32 scales] (260 bytes for
 * 1 x 256), an indexer-key row is [128 bytes | 1 FP32 scale] (132 bytes), so a
 * prefix of rows is contiguous (session snapshots stay plain byte spans).
 * Stored scale s = amax / 448; value = e4m3(b) * s.
 * Decode: the e4m3 byte is re-biased into an FP16 bit pattern (exact for normals
 * and subnormals, no FTZ issue under --use_fast_math), worth e4m3(b) / 256. */
#define M5_FP8_MAX 448.0f
__device__ __forceinline__ float m5_fp8_dq(uint32_t b) {
    const unsigned short h = (unsigned short)(((b & 0x80u) << 8) | ((b & 0x7fu) << 7));
    return __half2float(__ushort_as_half(h));
}
/* float (already divided by the scale) -> e4m3, round-to-nearest-even, saturating. */
__device__ __forceinline__ uint32_t m5_fp8_enc(float x) {
    const uint32_t sgn = (__float_as_uint(x) >> 24) & 0x80u;
    float a = fabsf(x);
    if (!(a == a)) a = 0.0f;
    a = fminf(a, M5_FP8_MAX);
    if (a < 0.015625f) return sgn | __float2uint_rn(a * 512.0f); /* subnormal, step 2^-9 (8 -> 0x08) */
    uint32_t u = __float_as_uint(a);
    u += 0x7FFFFu + ((u >> 20) & 1u);
    uint32_t r = ((((u >> 23) - 127u + 7u)) << 3) | ((u >> 20) & 7u);
    if (r > 0x7Eu) r = 0x7Eu;
    return sgn | r;
}
__device__ __forceinline__ float m5_block_amax(float v, float *sh) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31u) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = sh[0];
    for (uint32_t i = 1; i < (blockDim.x + 31u) / 32u; i++) r = fmaxf(r, sh[i]);
    __syncthreads();
    return r;
}

/* 10c. KV cache store, FP8 rows. grid (n_kv, T, 2 = K/V), block 256 (head_dim <= 256). */
template<bool Q8>
__global__ void __launch_bounds__(256) kv_store_fp8_kernel(uint8_t *kv_k, uint8_t *kv_v,
        const float *k_in, const float *v_in,
        uint32_t T, uint32_t n_kv, uint32_t head_dim, uint32_t pos0_arg, const uint32_t *d_pos0) {
    const uint32_t kh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (t >= T) return;
    __shared__ float sh[8];
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kv_dim = n_kv * head_dim, row = kv_dim + 4u * n_kv;
    const float *src = (blockIdx.z ? v_in : k_in) + (uint64_t)t * kv_dim + (uint64_t)kh * head_dim;
    uint8_t *dst = (blockIdx.z ? kv_v : kv_k) + (uint64_t)(pos0 + t) * row;
    const float x = d < head_dim ? src[d] : 0.0f;
    const float amax = m5_block_amax(fabsf(x), sh);
    const float qmax = Q8 ? 127.0f : M5_FP8_MAX;
    const float s = amax > 0.0f ? amax / qmax : 1.0f;
    const float inv = amax > 0.0f ? qmax / amax : 0.0f;
    if (d < head_dim) dst[(uint64_t)kh * head_dim + d] =
        Q8 ? (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(x * inv))) : (uint8_t)m5_fp8_enc(x * inv);
    if (d == 0) *(float *)(dst + kv_dim + 4u * kh) = s;
}

/* 10d. Fused LayerNorm(+bias) -> FP8 indexer-key row (D <= 256, row D + 4 bytes). */
template<bool Q8>
__global__ void __launch_bounds__(256) layernorm_fp8_kernel(uint8_t *out, const float *x,
        const float *g, const float *b,
        uint32_t T, uint32_t D, uint32_t dst_row_offset, const uint32_t *d_row_off, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t row_off = d_row_off ? *d_row_off : dst_row_offset;
    __shared__ float sh_sum[8];
    const float *xt = x + (uint64_t)t * D;
    uint8_t *yt = out + (uint64_t)(row_off + t) * (D + 4u);
    const uint32_t d = threadIdx.x;
    float s1 = 0.0f;
    for (uint32_t i = d; i < D; i += blockDim.x) s1 += xt[i];
    const float mean = block_sum(s1, sh_sum) / (float)D;
    float s2 = 0.0f;
    for (uint32_t i = d; i < D; i += blockDim.x) {
        const float diff = xt[i] - mean;
        s2 += diff * diff;
    }
    const float inv = rsqrtf(block_sum(s2, sh_sum) / (float)D + eps);
    const float y = d < D ? (xt[d] - mean) * inv * g[d] + b[d] : 0.0f;
    const float amax = m5_block_amax(fabsf(y), sh_sum);
    const float qmax = Q8 ? 127.0f : M5_FP8_MAX;
    const float iq = amax > 0.0f ? qmax / amax : 0.0f;
    if (d < D) yt[d] = Q8 ? (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(y * iq))) : (uint8_t)m5_fp8_enc(y * iq);
    if (d == 0) *(float *)(yt + D) = amax > 0.0f ? amax / qmax : 1.0f;
}

/* Indexer-key tile loader: 4 consecutive dims of key j as a float4. FP32 keys
 * are [j][128] floats; FP8 keys are [j][132 bytes] (128 e4m3 + FP32 scale). */
template<int IM>
__device__ __forceinline__ float4 m5_idxk_ld4(const void *idx_k, uint32_t j, uint32_t c4) {
    if (IM == 0) return ((const float4 *)idx_k)[(uint64_t)j * 32u + c4];
    const uint8_t *r = (const uint8_t *)idx_k + (uint64_t)j * 132u;
    const uint32_t w = *(const uint32_t *)(r + 4u * c4);
    if (IM == 2) {
        const float s = *(const float *)(r + 128u);
        return make_float4((float)(int8_t)(w & 0xffu) * s, (float)(int8_t)((w >> 8) & 0xffu) * s,
                           (float)(int8_t)((w >> 16) & 0xffu) * s, (float)(int8_t)(w >> 24) * s);
    }
    const float s = *(const float *)(r + 128u) * 256.0f;
    return make_float4(m5_fp8_dq(w & 0xffu) * s, m5_fp8_dq((w >> 8) & 0xffu) * s,
                       m5_fp8_dq((w >> 16) & 0xffu) * s, m5_fp8_dq(w >> 24) * s);
}

/* 11a. DSA indexer score pass (stride-looped for static CUDA Graph launch grid) */
__global__ void dsa_scores_kernel(float *scores, const float *qi, const float *wi,
        const float *idx_k, uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t IH, uint32_t ID, uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return; /* dense window: scores are not needed */
    const float *qt = qi + (uint64_t)t * IH * ID;
    const float *wt = wi + (uint64_t)t * IH;
    const uint32_t step = gridDim.x * blockDim.x;
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < seq_len; j += step) {
        const float *kj = idx_k + (uint64_t)j * ID;
        float s = 0.0f;
        for (uint32_t ih = 0; ih < IH; ih++) {
            const float *qh = qt + (uint64_t)ih * ID;
            float dotp = 0.0f;
            for (uint32_t d = 0; d < ID; d++) dotp += qh[d] * kj[d];
            if (dotp > 0.0f) s += wt[ih] * dotp;
        }
        scores[(uint64_t)t * stride + j] = s;
    }
}


/* 11a'. Tiled DSA score pass: 64 keys x 4 heads per 256-thread block; the key tile
 * is staged in shared memory (coalesced loads), each thread computes one (key, head)
 * dot product sequentially over d (same order as dsa_scores_kernel), and the
 * per-head ReLU-weighted sum is done in head order by the head-0 lane. Bit-identical. */
#define M5_DSA_TK 64u
template<int IM>
__global__ void __launch_bounds__(256) dsa_scores_tiled_kernel(float *scores, const float *qi, const float *wi,
        const void *idx_k, uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t ID, uint32_t top_k, uint32_t stride) {
    /* IH == 4, ID == 128 */
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return;
    __shared__ float sh_k[M5_DSA_TK][129];
    __shared__ float sh_q[4][129];
    const uint32_t tid = threadIdx.x;
    const float *qt = qi + (uint64_t)t * 4u * 128u;
    for (uint32_t i = tid; i < 512u; i += 256u) sh_q[i >> 7][i & 127u] = qt[i];
    const uint32_t kl = tid >> 2;       /* key within tile */
    const uint32_t ih = tid & 3u;       /* head */
    const float w_h = wi[(uint64_t)t * 4u + ih];
    __syncthreads();
    for (uint32_t j0 = blockIdx.x * M5_DSA_TK; j0 < seq_len; j0 += gridDim.x * M5_DSA_TK) {
        const uint32_t nk = (seq_len - j0) < M5_DSA_TK ? (seq_len - j0) : M5_DSA_TK;
        for (uint32_t i = tid; i < nk * 32u; i += 256u) {
            const float4 v = m5_idxk_ld4<IM>(idx_k, j0 + (i >> 5), i & 31u);
            const uint32_t r = i >> 5, c = (i & 31u) * 4u;
            sh_k[r][c] = v.x; sh_k[r][c + 1] = v.y; sh_k[r][c + 2] = v.z; sh_k[r][c + 3] = v.w;
        }
        __syncthreads();
        float dotp = 0.0f;
        if (kl < nk) {
            for (uint32_t d = 0; d < 128u; d++) dotp += sh_q[ih][d] * sh_k[kl][d];
        }
        /* gather the 4 head dots of this key into lane ih==0 (lanes are consecutive) */
        const float d1 = __shfl_down_sync(0xffffffffu, dotp, 1);
        const float d2 = __shfl_down_sync(0xffffffffu, dotp, 2);
        const float d3 = __shfl_down_sync(0xffffffffu, dotp, 3);
        const float w1 = __shfl_down_sync(0xffffffffu, w_h, 1);
        const float w2 = __shfl_down_sync(0xffffffffu, w_h, 2);
        const float w3 = __shfl_down_sync(0xffffffffu, w_h, 3);
        if (ih == 0 && kl < nk) {
            float s = 0.0f;
            if (dotp > 0.0f) s += w_h * dotp;
            if (d1 > 0.0f) s += w1 * d1;
            if (d2 > 0.0f) s += w2 * d2;
            if (d3 > 0.0f) s += w3 * d3;
            scores[(uint64_t)t * stride + j0 + kl] = s;
        }
        __syncthreads();
    }
}

/* 11a'''. Multi-token decode/verify DSA score pass (TT = 1..4, IH = 4, ID = 128):
 * Loads each 64-key tile of idx_k ONCE into shared memory and dots against all TT
 * query tokens in the exact same sequential d=0..127 and head 0..3 order as
 * dsa_scores_tiled_kernel (100% bit-identical to T=1). Early exits before loading Q. */
template<int IM, int TT>
__global__ void __launch_bounds__(256) dsa_scores_dec_multi_kernel(float *scores, const float *qi, const float *wi,
        const void *idx_k, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_max = pos0 + (uint32_t)TT;
    if (seq_max <= top_k) return;
    if (blockIdx.x * M5_DSA_TK >= seq_max) return;
    __shared__ float sh_k[M5_DSA_TK][129];
    __shared__ float sh_q[TT][4][129];
    const uint32_t tid = threadIdx.x;
#pragma unroll
    for (int tt = 0; tt < TT; tt++) {
        const float *qt = qi + (uint64_t)tt * 512u;
        for (uint32_t i = tid; i < 512u; i += 256u) sh_q[tt][i >> 7][i & 127u] = qt[i];
    }
    const uint32_t kl = tid >> 2;
    const uint32_t ih = tid & 3u;
    float w_h[TT];
#pragma unroll
    for (int tt = 0; tt < TT; tt++) w_h[tt] = wi[(uint64_t)tt * 4u + ih];
    __syncthreads();
    for (uint32_t j0 = blockIdx.x * M5_DSA_TK; j0 < seq_max; j0 += gridDim.x * M5_DSA_TK) {
        const uint32_t nk = (seq_max - j0) < M5_DSA_TK ? (seq_max - j0) : M5_DSA_TK;
        for (uint32_t i = tid; i < nk * 32u; i += 256u) {
            const float4 v = m5_idxk_ld4<IM>(idx_k, j0 + (i >> 5), i & 31u);
            const uint32_t r = i >> 5, c = (i & 31u) * 4u;
            sh_k[r][c] = v.x; sh_k[r][c + 1] = v.y; sh_k[r][c + 2] = v.z; sh_k[r][c + 3] = v.w;
        }
        __syncthreads();
        float dotp[TT];
#pragma unroll
        for (int tt = 0; tt < TT; tt++) dotp[tt] = 0.0f;
        if (kl < nk) {
            const float *krow = sh_k[kl];
            for (uint32_t d = 0; d < 128u; d++) {
                const float kv = krow[d];
#pragma unroll
                for (int tt = 0; tt < TT; tt++) dotp[tt] += sh_q[tt][ih][d] * kv;
            }
        }
#pragma unroll
        for (int tt = 0; tt < TT; tt++) {
            const float dp = dotp[tt];
            const float d1 = __shfl_down_sync(0xffffffffu, dp, 1);
            const float d2 = __shfl_down_sync(0xffffffffu, dp, 2);
            const float d3 = __shfl_down_sync(0xffffffffu, dp, 3);
            const float wh = w_h[tt];
            const float w1 = __shfl_down_sync(0xffffffffu, wh, 1);
            const float w2 = __shfl_down_sync(0xffffffffu, wh, 2);
            const float w3 = __shfl_down_sync(0xffffffffu, wh, 3);
            const uint32_t seq_len = pos0 + (uint32_t)tt + 1u;
            if (ih == 0 && kl < nk && seq_len > top_k && j0 + kl < seq_len) {
                float s = 0.0f;
                if (dp > 0.0f) s += wh * dp;
                if (d1 > 0.0f) s += w1 * d1;
                if (d2 > 0.0f) s += w2 * d2;
                if (d3 > 0.0f) s += w3 * d3;
                scores[(uint64_t)tt * stride + j0 + kl] = s;
            }
        }
        __syncthreads();
    }
}


/* 11a''. Prefill DSA score pass: 8 tokens x 64 keys x 4 heads per 256-thread
 * block, so each staged key tile is reused by 8 query tokens (8x less L2
 * traffic than dsa_scores_tiled_kernel). Same per-(token,key,head) sequential
 * dot over d and same head-ordered ReLU-weighted sum: bit-identical. */
#define M5_DSA_TT 8u
template<int IM>
__global__ void __launch_bounds__(256) dsa_scores_tiled8_kernel(float *scores, const float *qi, const float *wi,
        const void *idx_k, uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t t0 = blockIdx.y * M5_DSA_TT;
    if (t0 >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t nt = (T - t0) < M5_DSA_TT ? (T - t0) : M5_DSA_TT;
    const uint32_t seq_max = pos0 + t0 + nt;          /* seq_len of the last token */
    if (seq_max <= top_k) return;
    /* key tile [64][128] with an XOR swizzle on the column (conflict-free row reads);
     * q tile [tt][d][head] (the 4 heads of a warp read 4 adjacent words). 48 KiB total. */
    __shared__ __align__(16) float sh_k[M5_DSA_TK * 128u];
    __shared__ float sh_q[M5_DSA_TT * 128u * 4u];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < M5_DSA_TT * 512u; i += 256u) {
        const uint32_t tt = i >> 9, r = i & 511u;
        const uint32_t h = r >> 7, d = r & 127u;
        sh_q[(tt * 128u + d) * 4u + h] = (tt < nt) ? qi[(uint64_t)(t0 + tt) * 512u + r] : 0.0f;
    }
    const uint32_t kl = tid >> 2;
    const uint32_t ih = tid & 3u;
    const uint32_t swz = (kl & 7u) << 2;
    float w_h[M5_DSA_TT];
#pragma unroll
    for (uint32_t tt = 0; tt < M5_DSA_TT; tt++) w_h[tt] = (tt < nt) ? wi[(uint64_t)(t0 + tt) * 4u + ih] : 0.0f;
    __syncthreads();
    for (uint32_t j0 = blockIdx.x * M5_DSA_TK; j0 < seq_max; j0 += gridDim.x * M5_DSA_TK) {
        const uint32_t nk = (seq_max - j0) < M5_DSA_TK ? (seq_max - j0) : M5_DSA_TK;
        for (uint32_t i = tid; i < nk * 32u; i += 256u) {
            const uint32_t r = i >> 5, c = (i & 31u) * 4u;
            *(float4 *)&sh_k[r * 128u + (c ^ ((r & 7u) << 2))] = m5_idxk_ld4<IM>(idx_k, j0 + r, i & 31u);
        }
        __syncthreads();
        float dotp[M5_DSA_TT];
#pragma unroll
        for (uint32_t tt = 0; tt < M5_DSA_TT; tt++) dotp[tt] = 0.0f;
        if (kl < nk) {
            const float *krow = sh_k + kl * 128u;
            for (uint32_t d = 0; d < 128u; d++) {
                const float kv = krow[d ^ swz];
#pragma unroll
                for (uint32_t tt = 0; tt < M5_DSA_TT; tt++) dotp[tt] += sh_q[(tt * 128u + d) * 4u + ih] * kv;
            }
        }
#pragma unroll
        for (uint32_t tt = 0; tt < M5_DSA_TT; tt++) {
            const float dp = dotp[tt];
            const float d1 = __shfl_down_sync(0xffffffffu, dp, 1);
            const float d2 = __shfl_down_sync(0xffffffffu, dp, 2);
            const float d3 = __shfl_down_sync(0xffffffffu, dp, 3);
            const float wh = w_h[tt];
            const float w1 = __shfl_down_sync(0xffffffffu, wh, 1);
            const float w2 = __shfl_down_sync(0xffffffffu, wh, 2);
            const float w3 = __shfl_down_sync(0xffffffffu, wh, 3);
            const uint32_t seq_len = pos0 + t0 + tt + 1u;
            if (ih == 0 && kl < nk && tt < nt && seq_len > top_k && j0 + kl < seq_len) {
                float s = 0.0f;
                if (dp > 0.0f) s += wh * dp;
                if (d1 > 0.0f) s += w1 * d1;
                if (d2 > 0.0f) s += w2 * d2;
                if (d3 > 0.0f) s += w3 * d3;
                scores[(uint64_t)(t0 + tt) * stride + j0 + kl] = s;
            }
        }
        __syncthreads();
    }
}

/* Order-preserving IEEE-754 float -> uint32 key (NaN mapped to -FLT_MAX). */
__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (!(f == f)) f = -3.402823466e+38f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

/* 11b. DSA top-k selection (256-thread parallel; 4-pass IEEE-754 radix-select for
 * real top_k > 64 (~500x faster at ctx > 2048), exact ordered select for small synthetic K). */
__global__ void dsa_topk_kernel(int32_t *sel, float *scores,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return; /* attn_nope_mqa_kernel skips sel when seq_len <= top_k */
    int32_t *dst = sel + (uint64_t)t * top_k;
    float *sc = scores + (uint64_t)t * stride;
    const uint32_t tid = threadIdx.x;

    if (top_k > 64u) {
        __shared__ uint32_t hist[256];
        __shared__ uint32_t sh_prefix;
        __shared__ uint32_t sh_need;
        __shared__ uint32_t sh_out_cnt;
        if (tid == 0) { sh_prefix = 0u; sh_need = top_k; sh_out_cnt = 0u; }
        __syncthreads();

        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = sh_prefix;
            const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
            for (uint32_t j0 = 0; j0 < seq_len; j0 += blockDim.x) {
                const uint32_t j = j0 + tid;
                const uint32_t u = j < seq_len ? f32_to_ord(sc[j]) : 0u;
                const bool in = j < seq_len && (u & mask) == prefix;
                const uint32_t bin = in ? ((u >> shift) & 0xffu) : 0x100u;
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (in && (tid & 31u) == (uint32_t)(__ffs(peers) - 1)) {
                    atomicAdd(&hist[bin], (uint32_t)__popc(peers));
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t need = sh_need;
                for (int b = 255; b >= 0; b--) {
                    const uint32_t c = hist[b];
                    if (c < need) {
                        need -= c;
                    } else {
                        sh_prefix = prefix | ((uint32_t)b << shift);
                        sh_need = need;
                        break;
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t thresh = sh_prefix;
        /* Deterministic ordered emission: indices > threshold in ascending order,
         * then the lowest-index ties == threshold (same set as before, fixed order). */
        {
            __shared__ uint32_t sh_gt[8], sh_eq[8];
            const uint32_t lane = tid & 31u, wid = tid >> 5u, nw = blockDim.x >> 5u;
            const uint32_t seg = (((seq_len + nw - 1u) / nw) + 31u) & ~31u;
            const uint32_t lo = wid * seg;
            const uint32_t hi = (lo + seg) < seq_len ? (lo + seg) : seq_len;
            uint32_t ngt = 0u, neq = 0u;
            for (uint32_t j0 = lo; j0 < hi; j0 += 32u) {
                const uint32_t j = j0 + lane;
                const uint32_t u = j < hi ? f32_to_ord(sc[j]) : 0u;
                ngt += __popc(__ballot_sync(0xffffffffu, j < hi && u > thresh));
                neq += __popc(__ballot_sync(0xffffffffu, j < hi && u == thresh));
            }
            if (lane == 0) { sh_gt[wid] = ngt; sh_eq[wid] = neq; }
            __syncthreads();
            uint32_t bgt = 0u, beq = 0u, G = 0u;
            for (uint32_t w = 0; w < nw; w++) {
                if (w < wid) { bgt += sh_gt[w]; beq += sh_eq[w]; }
                G += sh_gt[w];
            }
            const uint32_t lmask = (1u << lane) - 1u;
            for (uint32_t j0 = lo; j0 < hi; j0 += 32u) {
                const uint32_t j = j0 + lane;
                const uint32_t u = j < hi ? f32_to_ord(sc[j]) : 0u;
                const bool gt = j < hi && u > thresh;
                const bool eq = j < hi && u == thresh;
                const uint32_t bg = __ballot_sync(0xffffffffu, gt);
                const uint32_t be = __ballot_sync(0xffffffffu, eq);
                if (gt) { const uint32_t pos = bgt + __popc(bg & lmask); if (pos < top_k) dst[pos] = (int32_t)j; }
                if (eq) { const uint32_t pos = G + beq + __popc(be & lmask); if (pos < top_k) dst[pos] = (int32_t)j; }
                bgt += __popc(bg); beq += __popc(be);
            }
        }
        return;
    }

    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    for (uint32_t k = 0; k < top_k; k++) {
        float best = -3.402823466e+38f;
        int32_t best_j = 0x7fffffff;
        for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
            const float v = sc[j];
            if (v > best || (v == best && (int32_t)j < best_j)) { best = v; best_j = (int32_t)j; }
        }
        sh_v[tid] = best;
        sh_i[tid] = best_j;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const float ov = sh_v[tid + s];
                const int32_t oi = sh_i[tid + s];
                if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
                    sh_v[tid] = ov; sh_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t pick = sh_i[0];
            dst[k] = pick;
            if (pick >= 0 && (uint32_t)pick < seq_len) sc[pick] = -3.402823466e+38f;
        }
        __syncthreads();
    }
}


/* 11b'. DSA top-k for top_k > 64 with 1024 threads, 4-way unrolled loads, warp-
 * aggregated histogram atomics and a warp-parallel bin search. Same threshold
 * and same deterministic ordered emission as dsa_topk_kernel (bit-identical sel). */
__global__ void __launch_bounds__(1024) dsa_topk_big_kernel(int32_t *sel, const float *scores,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return;
    int32_t *dst = sel + (uint64_t)t * top_k;
    const float *sc = scores + (uint64_t)t * stride;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
    const uint32_t nthr = blockDim.x, nw = nthr >> 5u;
    /* 3-pass radix select (11 + 11 + 10 bits = 32 bits): 25% fewer passes and 8x less
     * histogram atomic contention than 4x8-bit, bit-identical threshold & emission. */
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t sh_prefix, sh_need;
    if (tid == 0) { sh_prefix = 0u; sh_need = top_k; }
    const int shifts[3] = { 21, 10, 0 };
    const uint32_t nbins_arr[3] = { 2048u, 2048u, 1024u };
    const uint32_t bmasks[3] = { 0x7ffu, 0x7ffu, 0x3ffu };
    const uint32_t pmasks[3] = { 0u, ~0u << 21, ~0u << 10 };
    for (int pass = 0; pass < 3; pass++) {
        const int shift = shifts[pass];
        const uint32_t nbins = nbins_arr[pass];
        const uint32_t bmask = bmasks[pass];
        const uint32_t mask = pmasks[pass];
        for (uint32_t i = tid; i < nbins; i += nthr) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix = sh_prefix;
        for (uint32_t j0 = 0; j0 < seq_len; j0 += 4u * nthr) {
            uint32_t u[4];
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) {
                const uint32_t j = j0 + k * nthr + tid;
                u[k] = j < seq_len ? f32_to_ord(sc[j]) : 0u;
            }
#pragma unroll
            for (uint32_t k = 0; k < 4u; k++) {
                const uint32_t j = j0 + k * nthr + tid;
                const bool in = j < seq_len && (u[k] & mask) == prefix;
                const uint32_t bin = in ? ((u[k] >> shift) & bmask) : 0x1000u;
                const uint32_t peers = __match_any_sync(0xffffffffu, bin);
                if (in && lane == (uint32_t)(__ffs(peers) - 1)) atomicAdd(&hist[bin], (uint32_t)__popc(peers));
            }
        }
        __syncthreads();
        if (wid == 0) {
            /* lane l owns (nbins/32) descending bins */
            const uint32_t per_lane = nbins >> 5u;
            const uint32_t need = sh_need;
            const uint32_t top_bin = (nbins - 1u) - per_lane * lane;
            uint32_t s = 0u;
            for (uint32_t b = 0; b < per_lane; b++) s += hist[top_bin - b];
            uint32_t incl = s;
#pragma unroll
            for (uint32_t o = 1; o < 32u; o <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const uint32_t excl = incl - s;
            if (excl < need && need <= incl) {
                uint32_t nd = need - excl;
                for (uint32_t b = 0; b < per_lane; b++) {
                    const uint32_t bin = top_bin - b;
                    const uint32_t c = hist[bin];
                    if (c < nd) nd -= c;
                    else { sh_prefix = prefix | (bin << shift); sh_need = nd; break; }
                }
            }
        }
        __syncthreads();
    }
    const uint32_t thresh = sh_prefix;
    __shared__ uint32_t sh_gt[32], sh_eq[32];
    const uint32_t seg = (((seq_len + nw - 1u) / nw) + 127u) & ~127u;
    const uint32_t lo = wid * seg;
    const uint32_t hi = (lo + seg) < seq_len ? (lo + seg) : seq_len;
    uint32_t ngt = 0u, neq = 0u;
    for (uint32_t j0 = lo; j0 < hi; j0 += 128u) {
        uint32_t u[4];
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) { const uint32_t j = j0 + 32u * k + lane; u[k] = j < hi ? f32_to_ord(sc[j]) : 0u; }
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t j = j0 + 32u * k + lane;
            ngt += __popc(__ballot_sync(0xffffffffu, j < hi && u[k] > thresh));
            neq += __popc(__ballot_sync(0xffffffffu, j < hi && u[k] == thresh));
        }
    }
    if (lane == 0) { sh_gt[wid] = ngt; sh_eq[wid] = neq; }
    __syncthreads();
    uint32_t bgt = 0u, beq = 0u, G = 0u;
    for (uint32_t w = 0; w < nw; w++) {
        if (w < wid) { bgt += sh_gt[w]; beq += sh_eq[w]; }
        G += sh_gt[w];
    }
    const uint32_t lmask = (1u << lane) - 1u;
    for (uint32_t j0 = lo; j0 < hi; j0 += 128u) {
        uint32_t u[4];
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) { const uint32_t j = j0 + 32u * k + lane; u[k] = j < hi ? f32_to_ord(sc[j]) : 0u; }
#pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t j = j0 + 32u * k + lane;
            const bool gt = j < hi && u[k] > thresh;
            const bool eq = j < hi && u[k] == thresh;
            const uint32_t bg = __ballot_sync(0xffffffffu, gt);
            const uint32_t be = __ballot_sync(0xffffffffu, eq);
            if (gt) { const uint32_t p = bgt + __popc(bg & lmask); if (p < top_k) dst[p] = (int32_t)j; }
            if (eq) { const uint32_t p = G + beq + __popc(be & lmask); if (p < top_k) dst[p] = (int32_t)j; }
            bgt += __popc(bg); beq += __popc(be);
        }
    }
}

/* 12. Online-softmax NoPE MQA (dense or DSA sparse) */
__global__ void attn_nope_mqa_kernel(float *out, const float *q,
        const float *kv_k, const float *kv_v, const int32_t *sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (t >= T || h >= n_heads || d >= head_dim) return;

    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);

    const float qd = q[((uint64_t)t * n_heads + h) * head_dim + d];
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;

    __shared__ float sh_sum[8];
    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc = 0.0f;

    for (uint32_t it = 0; it < n_iter; it++) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint64_t kv_off = (uint64_t)pos * kv_dim + (uint64_t)kh * head_dim + d;
        const float prod = qd * kv_k[kv_off];
        const float score = block_sum(prod, sh_sum) * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);
        acc = acc * e_old + e_new * kv_v[kv_off];
        l_run = l_run * e_old + e_new;
        m_run = m_new;
    }

    out[((uint64_t)t * n_heads + h) * head_dim + d] = l_run > 0.0f ? (acc / l_run) : 0.0f;
}


/* 12b. Fast MQA attention, bit-identical to attn_nope_mqa_kernel.
 * Phase 1 computes the scores of a chunk of keys in parallel (one warp per key)
 * while reproducing exactly the reduction tree of block_sum (xor butterfly per
 * 32-lane group, then sequential sum of the 8 group partials); phase 2 runs the
 * same sequential online softmax per dimension, reading scores from shared mem.
 * Requires head_dim == 256 and blockDim == 256. */
#define M5_ATTN_CHUNK 2048u
template<typename KVT>
__device__ __forceinline__ float m5_kv_ld(const KVT *p);
template<> __device__ __forceinline__ float m5_kv_ld<float>(const float *p) { return *p; }
template<> __device__ __forceinline__ float m5_kv_ld<__half>(const __half *p) { return __half2float(*p); }
template<> __device__ __forceinline__ float m5_kv_ld<uint8_t>(const uint8_t *p) { return m5_fp8_dq(*p); }
template<> __device__ __forceinline__ float m5_kv_ld<int8_t>(const int8_t *p) { return (float)*p; }
/* Row stride (elements) and per-(row, head) dequant scale: FP32/FP16 rows are
 * kv_dim wide with scale 1 (multiplying by 1.0f is exact, so these paths stay
 * bit-identical); FP8 rows carry n_kv FP32 scales after the kv_dim bytes. */
template<typename KVT>
__device__ __forceinline__ uint32_t m5_kv_row(uint32_t kv_dim, uint32_t n_kv) { (void)n_kv; return kv_dim; }
template<> __device__ __forceinline__ uint32_t m5_kv_row<uint8_t>(uint32_t kv_dim, uint32_t n_kv) { return kv_dim + 4u * n_kv; }
template<> __device__ __forceinline__ uint32_t m5_kv_row<int8_t>(uint32_t kv_dim, uint32_t n_kv) { return kv_dim + 4u * n_kv; }
template<typename KVT>
__device__ __forceinline__ float m5_kv_rs(const KVT *base, int32_t pos, uint32_t row, uint32_t kv_dim, uint32_t kh) {
    (void)base; (void)pos; (void)row; (void)kv_dim; (void)kh; return 1.0f;
}
template<> __device__ __forceinline__ float m5_kv_rs<uint8_t>(const uint8_t *base, int32_t pos, uint32_t row, uint32_t kv_dim, uint32_t kh) {
    return *(const float *)(base + (uint64_t)pos * row + kv_dim + 4u * kh) * 256.0f;
}
template<> __device__ __forceinline__ float m5_kv_rs<int8_t>(const int8_t *base, int32_t pos, uint32_t row, uint32_t kv_dim, uint32_t kh) {
    return *(const float *)((const uint8_t *)base + (uint64_t)pos * row + kv_dim + 4u * kh);
}

template<typename KVT>
__global__ void __launch_bounds__(256) attn_mqa_fast_kernel(float *out, const float *q,
        const KVT *kv_k, const KVT *kv_v, const int32_t *sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t dsa_top_k) {
    const uint32_t head_dim = 256u;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    const uint32_t lane = d & 31u;
    const uint32_t warp = d >> 5u;
    if (t >= T || h >= n_heads) return;

    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t row = m5_kv_row<KVT>(kv_dim, n_kv_heads);
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;

    __shared__ float sh_sc[M5_ATTN_CHUNK];
    __shared__ int32_t sh_pos[M5_ATTN_CHUNK];

    const float *qt = q + ((uint64_t)t * n_heads + h) * head_dim;
    float qv[8];
#pragma unroll
    for (int w = 0; w < 8; w++) qv[w] = qt[32 * w + lane];
    const float qd = qt[d];

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc = 0.0f;
    const KVT *kbase = kv_k + (uint64_t)kh * head_dim;
    const KVT *vbase = kv_v + (uint64_t)kh * head_dim + d;
    (void)qd;

    for (uint32_t c0 = 0; c0 < n_iter; c0 += M5_ATTN_CHUNK) {
        const uint32_t cn = (n_iter - c0) < M5_ATTN_CHUNK ? (n_iter - c0) : M5_ATTN_CHUNK;
        for (uint32_t i = warp; i < cn; i += 8u) {
            const uint32_t it = c0 + i;
            const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
            const bool valid = !(pos < 0 || (uint32_t)pos >= seq_len);
            float s = 0.0f;
            if (valid) {
                const KVT *kj = kbase + (uint64_t)pos * row;
                float p[8];
#pragma unroll
                for (int w = 0; w < 8; w++) p[w] = qv[w] * m5_kv_ld<KVT>(kj + 32 * w + lane);
#pragma unroll
                for (int dd = 16; dd; dd >>= 1) {
#pragma unroll
                    for (int w = 0; w < 8; w++) p[w] += __shfl_xor_sync(0xffffffffu, p[w], dd);
                }
                float r = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; w++) r += p[w];
                s = r * scale * m5_kv_rs<KVT>(kv_k, pos, row, kv_dim, kh);
            }
            if (lane == 0) { sh_sc[i] = s; sh_pos[i] = valid ? pos : -1; }
        }
        __syncthreads();
        for (uint32_t i0 = 0; i0 < cn; i0 += 16u) {
            float vv[16];
#pragma unroll
            for (uint32_t u = 0; u < 16u; u++) {
                const int32_t pos = (i0 + u < cn) ? sh_pos[i0 + u] : -1;
                vv[u] = pos >= 0 ? m5_kv_ld<KVT>(vbase + (uint64_t)pos * row) * m5_kv_rs<KVT>(kv_v, pos, row, kv_dim, kh) : 0.0f;
            }
#pragma unroll
            for (uint32_t u = 0; u < 16u; u++) {
                if (i0 + u >= cn) break;
                const int32_t pos = sh_pos[i0 + u];
                if (pos < 0) continue;
                const float score = sh_sc[i0 + u];
                const float m_new = fmaxf(m_run, score);
                const float e_old = expf(m_run - m_new);
                const float e_new = expf(score - m_new);
                acc = acc * e_old + e_new * vv[u];
                l_run = l_run * e_old + e_new;
                m_run = m_new;
            }
        }
        __syncthreads();
    }

    out[((uint64_t)t * n_heads + h) * head_dim + d] = l_run > 0.0f ? (acc / l_run) : 0.0f;
}

#if !defined(__HIP_PLATFORM_AMD__)
template<typename T> struct m5_is_u8 { static constexpr bool val = false; };
template<> struct m5_is_u8<uint8_t> { static constexpr bool val = true; };

/* 12b-tc. Shared-KV Tensor-Core MQA prefill kernel for n_heads == 16, n_kv_heads == 1, head_dim == 256.
 * 1 block per token t, 4 warps (128 threads): all 16 query heads share each BK=32 tile of K and V
 * in shared memory (16x less KV memory traffic and FP8 dequantization), QK^T and PV run on
 * Ampere FP16->FP32 Tensor Cores (mma.sync.aligned.m16n8k16), and softmax runs with 1 expf per (h, k). */
template<typename KVT>
__global__ void __launch_bounds__(128, 2) attn_mqa_prefill_tc_kernel(
        float * __restrict__ out, const float * __restrict__ q,
        const KVT * __restrict__ kv_k, const KVT * __restrict__ kv_v,
        const int32_t * __restrict__ sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t dsa_top_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid  = threadIdx.x; /* 0..127 */
    const uint32_t warp = tid >> 5u;   /* 0..3 */
    const uint32_t lane = tid & 31u;   /* 0..31 */
    const uint32_t gid  = lane >> 2u;  /* 0..7 */
    const uint32_t tg   = lane & 3u;   /* 0..3 */

    const uint32_t head_dim = 256u;
    const uint32_t row = m5_kv_row<KVT>(head_dim, 1u);
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float q_scale = 0.0625f; /* rsqrtf(256.0f) */
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;

    /* Shared memory (~29 KB total): Q[16][264] + KV[32][264] + S[16][32] + P[16][40] + metadata */
    __shared__ __half  sh_Q[16][264];
    __shared__ __half  sh_KV[32][264];
    __shared__ float   sh_S[16][32];
    __shared__ __half  sh_P[16][40];
    __shared__ float   sh_kscale[32];
    __shared__ int32_t sh_pos[32];
    __shared__ float   sh_rescale[16];
    __shared__ float   sh_lrun[16];

    /* 1. Cooperatively load Q[16, 256] * q_scale into sh_Q as __half */
    const float *qt = q + (uint64_t)t * 16u * head_dim;
    for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) {
        const uint32_t h = idx >> 6u;
        const uint32_t d4 = (idx & 63u) << 2u;
        const float4 q4 = *(const float4 *)(qt + h * head_dim + d4);
        sh_Q[h][d4 + 0] = __float2half(q4.x * q_scale);
        sh_Q[h][d4 + 1] = __float2half(q4.y * q_scale);
        sh_Q[h][d4 + 2] = __float2half(q4.z * q_scale);
        sh_Q[h][d4 + 3] = __float2half(q4.w * q_scale);
    }

    float m_run[4] = { -3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f };
    float l_run[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    float o0[8], o1[8], o2[8], o3[8];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    __syncthreads();

    for (uint32_t c0 = 0; c0 < n_iter; c0 += 32u) {
        const uint32_t cn = (n_iter - c0) < 32u ? (n_iter - c0) : 32u;

        /* 2. Load positions & K scales for this BK=32 tile */
        if (tid < 32u) {
            int32_t pos = -1;
            float ks = 0.0f;
            if (tid < cn) {
                const uint32_t it = c0 + tid;
                const int32_t p = sparse ? sel_t[it] : (int32_t)it;
                if (p >= 0 && (uint32_t)p < seq_len) {
                    pos = p;
                    ks = m5_kv_rs<KVT>(kv_k, p, row, head_dim, 0u);
                }
            }
            sh_pos[tid] = pos;
            sh_kscale[tid] = ks;
        }
        __syncthreads();

        /* 3. Cooperatively load K_tile[32][256] into sh_KV[32][264]: 4 threads per key row */
        {
            const uint32_t j = tid >> 2u;         /* 0..31 */
            const uint32_t d0 = (tid & 3u) << 6u; /* 0, 64, 128, 192 */
            const int32_t pos = sh_pos[j];
            if (pos >= 0) {
                const KVT *kj = kv_k + (uint64_t)pos * row + d0;
                if constexpr (sizeof(KVT) == 1) {
                    const uint32_t *kj4 = (const uint32_t *)kj;
                    __half *dst = &sh_KV[j][d0];
#pragma unroll
                    for (int u = 0; u < 16; u++) {
                        const uint32_t pack = kj4[u];
                        if constexpr (m5_is_u8<KVT>::val) {
                            const uint32_t b0 = pack & 0xffu;
                            const uint32_t b1 = (pack >> 8) & 0xffu;
                            const uint32_t b2 = (pack >> 16) & 0xffu;
                            const uint32_t b3 = pack >> 24;
                            dst[u * 4 + 0] = __ushort_as_half((uint16_t)(((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7)));
                            dst[u * 4 + 1] = __ushort_as_half((uint16_t)(((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7)));
                            dst[u * 4 + 2] = __ushort_as_half((uint16_t)(((b2 & 0x80u) << 8) | ((b2 & 0x7fu) << 7)));
                            dst[u * 4 + 3] = __ushort_as_half((uint16_t)(((b3 & 0x80u) << 8) | ((b3 & 0x7fu) << 7)));
                        } else {
                            dst[u * 4 + 0] = __float2half((float)(int8_t)(pack & 0xffu));
                            dst[u * 4 + 1] = __float2half((float)(int8_t)((pack >> 8) & 0xffu));
                            dst[u * 4 + 2] = __float2half((float)(int8_t)((pack >> 16) & 0xffu));
                            dst[u * 4 + 3] = __float2half((float)(int8_t)(pack >> 24));
                        }
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 64; u++) {
                        sh_KV[j][d0 + u] = __float2half(m5_kv_ld<KVT>(kj + u));
                    }
                }
            } else {
                uint4 *dst4 = (uint4 *)&sh_KV[j][d0];
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int u = 0; u < 8; u++) dst4[u] = z;
            }
        }
        __syncthreads();

        /* 4. QK^T via mma.sync.aligned.m16n8k16: warp w computes S[0..15][w*8 .. w*8+7] */
        float c0_s = 0.0f, c1_s = 0.0f, c2_s = 0.0f, c3_s = 0.0f;
        const uint32_t k_row_b = warp * 8u + (lane & 7u);
        const uint32_t k_col_off_b = ((lane >> 3u) & 1u) * 8u;
        const uint32_t q_row_a = lane & 15u;
        const uint32_t q_col_off_a = (lane >> 4u) * 8u;
#pragma unroll
        for (uint32_t k = 0; k < 256u; k += 16u) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(&sh_Q[q_row_a][k + q_col_off_a]);
            const uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(&sh_KV[k_row_b][k + k_col_off_b]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(b_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0_s), "+f"(c1_s), "+f"(c2_s), "+f"(c3_s)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        const uint32_t col0 = warp * 8u + tg * 2u;
        const uint32_t col1 = col0 + 1u;
        const float ks0 = sh_kscale[col0];
        const float ks1 = sh_kscale[col1];
        const bool v0 = sh_pos[col0] >= 0;
        const bool v1 = sh_pos[col1] >= 0;
        sh_S[gid][col0]      = v0 ? (c0_s * ks0) : -3.4e38f;
        sh_S[gid][col1]      = v1 ? (c1_s * ks1) : -3.4e38f;
        sh_S[gid + 8u][col0] = v0 ? (c2_s * ks0) : -3.4e38f;
        sh_S[gid + 8u][col1] = v1 ? (c3_s * ks1) : -3.4e38f;
        __syncthreads();

        /* 5. Online softmax: warp w handles heads w*4 .. w*4+3, lane j handles key j (0..31) */
        const bool lane_valid = sh_pos[lane] >= 0;
#pragma unroll
        for (uint32_t hi = 0; hi < 4u; hi++) {
            const uint32_t h = warp * 4u + hi;
            const float s = sh_S[h][lane];
            float tmax = s;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            const float m_old = m_run[hi];
            const float m_new = fmaxf(m_old, tmax);
            const float resc = (m_new > -3.0e37f) ? expf(m_old - m_new) : 0.0f;
            const float p = (lane_valid && m_new > -3.0e37f) ? expf(s - m_new) : 0.0f;
            float l_tile = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
            m_run[hi] = m_new;
            l_run[hi] = l_run[hi] * resc + l_tile;
            sh_P[h][lane] = __float2half(p);
            if (lane == 0u) sh_rescale[h] = resc;
        }

        /* 6. Cooperatively load V_tile[32][256] (scaled by v_rs) into sh_KV[32][264] */
        {
            const uint32_t j = tid >> 2u;         /* 0..31 */
            const uint32_t d0 = (tid & 3u) << 6u; /* 0, 64, 128, 192 */
            const int32_t pos = sh_pos[j];
            if (pos >= 0) {
                const KVT *vj = kv_v + (uint64_t)pos * row + d0;
                const float vrs = m5_kv_rs<KVT>(kv_v, pos, row, head_dim, 0u);
                if constexpr (sizeof(KVT) == 1) {
                    const uint32_t *vj4 = (const uint32_t *)vj;
                    __half *dst = &sh_KV[j][d0];
#pragma unroll
                    for (int u = 0; u < 16; u++) {
                        const uint32_t pack = vj4[u];
                        if constexpr (m5_is_u8<KVT>::val) {
                            const uint32_t b0 = pack & 0xffu;
                            const uint32_t b1 = (pack >> 8) & 0xffu;
                            const uint32_t b2 = (pack >> 16) & 0xffu;
                            const uint32_t b3 = pack >> 24;
                            const float f0 = __half2float(__ushort_as_half((uint16_t)(((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7)))) * vrs;
                            const float f1 = __half2float(__ushort_as_half((uint16_t)(((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7)))) * vrs;
                            const float f2 = __half2float(__ushort_as_half((uint16_t)(((b2 & 0x80u) << 8) | ((b2 & 0x7fu) << 7)))) * vrs;
                            const float f3 = __half2float(__ushort_as_half((uint16_t)(((b3 & 0x80u) << 8) | ((b3 & 0x7fu) << 7)))) * vrs;
                            dst[u * 4 + 0] = __float2half(f0);
                            dst[u * 4 + 1] = __float2half(f1);
                            dst[u * 4 + 2] = __float2half(f2);
                            dst[u * 4 + 3] = __float2half(f3);
                        } else {
                            dst[u * 4 + 0] = __float2half((float)(int8_t)(pack & 0xffu) * vrs);
                            dst[u * 4 + 1] = __float2half((float)(int8_t)((pack >> 8) & 0xffu) * vrs);
                            dst[u * 4 + 2] = __float2half((float)(int8_t)((pack >> 16) & 0xffu) * vrs);
                            dst[u * 4 + 3] = __float2half((float)(int8_t)(pack >> 24) * vrs);
                        }
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 64; u++) {
                        sh_KV[j][d0 + u] = __float2half(m5_kv_ld<KVT>(vj + u) * vrs);
                    }
                }
            } else {
                uint4 *dst4 = (uint4 *)&sh_KV[j][d0];
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int u = 0; u < 8; u++) dst4[u] = z;
            }
        }
        __syncthreads();

        /* 7. Rescale running O accumulators and accumulate P[16, 32] @ V[32, 256] via MMA */
        const float r_top = sh_rescale[gid];
        const float r_bot = sh_rescale[gid + 8u];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            o0[nt] *= r_top; o1[nt] *= r_top;
            o2[nt] *= r_bot; o3[nt] *= r_bot;
        }

#pragma unroll
        for (uint32_t k = 0; k < 32u; k += 16u) {
            uint32_t a0, a1, a2, a3;
            const uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(&sh_P[q_row_a][k + q_col_off_a]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
            const uint32_t v_row = k + (lane & 15u);
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const uint32_t v_col = warp * 64u + (uint32_t)nt * 8u;
                uint32_t b0, b1;
                const uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(&sh_KV[v_row][v_col]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"(b_addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    /* 8. Normalize by l_run and write out[(t * 16 + h) * 256 + d] */
    if (lane == 0u) {
#pragma unroll
        for (uint32_t hi = 0; hi < 4u; hi++) sh_lrun[warp * 4u + hi] = l_run[hi];
    }
    __syncthreads();

    const float inv_top = sh_lrun[gid] > 0.0f ? (1.0f / sh_lrun[gid]) : 0.0f;
    const float inv_bot = sh_lrun[gid + 8u] > 0.0f ? (1.0f / sh_lrun[gid + 8u]) : 0.0f;
    float *out_top = out + ((uint64_t)t * 16u + gid) * head_dim;
    float *out_bot = out + ((uint64_t)t * 16u + gid + 8u) * head_dim;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const uint32_t col = warp * 64u + (uint32_t)nt * 8u + tg * 2u;
        out_top[col + 0] = o0[nt] * inv_top;
        out_top[col + 1] = o1[nt] * inv_top;
        out_bot[col + 0] = o2[nt] * inv_bot;
        out_bot[col + 1] = o3[nt] * inv_bot;
    }
#else
    (void)out; (void)q; (void)kv_k; (void)kv_v; (void)sel; (void)T; (void)pos0_arg; (void)d_pos0; (void)dsa_top_k;
#endif
}

/* 12b-tc-dec. Split-K Shared-KV Ampere Tensor-Core MQA decode/verify kernel (T <= 4,
 * n_heads == 16, n_kv_heads == 1, head_dim == 256).
 * Launches SPLIT=32 blocks per token (32..128 blocks saturating all 82 SMs on RTX 3090),
 * shares each BK=32 K/V tile across all 16 Q heads (16x less KV traffic than attn_dec3),
 * and produces bit-identical results across T=1 base decode and T=2..4 MTP verify. */
#define M5_ATTN_DEC_SPLIT 32u
template<typename KVT>
__global__ void __launch_bounds__(128, 2) attn_mqa_dec_splitk_tc_kernel(
        float * __restrict__ part_o, float * __restrict__ part_ml,
        const float * __restrict__ q,
        const KVT * __restrict__ kv_k, const KVT * __restrict__ kv_v,
        const int32_t * __restrict__ sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t dsa_top_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t split = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || split >= M5_ATTN_DEC_SPLIT) return;
    const uint32_t tid  = threadIdx.x; /* 0..127 */
    const uint32_t warp = tid >> 5u;   /* 0..3 */
    const uint32_t lane = tid & 31u;   /* 0..31 */
    const uint32_t gid  = lane >> 2u;  /* 0..7 */
    const uint32_t tg   = lane & 3u;   /* 0..3 */

    const uint32_t head_dim = 256u;
    const uint32_t row = m5_kv_row<KVT>(head_dim, 1u);
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const uint32_t first_c0 = split * 32u;
    if (first_c0 >= n_iter) {
        if (tid < 16u) {
            const uint64_t ml_idx = (((uint64_t)t * M5_ATTN_DEC_SPLIT + split) * 16u + tid) * 2u;
            part_ml[ml_idx + 0] = -3.4e38f;
            part_ml[ml_idx + 1] = 0.0f;
        }
        return;
    }

    const float q_scale = 0.0625f; /* rsqrtf(256.0f) */
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;

    __shared__ __half  sh_Q[16][264];
    __shared__ __half  sh_KV[32][264];
    __shared__ float   sh_S[16][32];
    __shared__ __half  sh_P[16][40];
    __shared__ float   sh_kscale[32];
    __shared__ int32_t sh_pos[32];
    __shared__ float   sh_rescale[16];

    const float *qt = q + (uint64_t)t * 16u * head_dim;
    for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) {
        const uint32_t h = idx >> 6u;
        const uint32_t d4 = (idx & 63u) << 2u;
        const float4 q4 = *(const float4 *)(qt + h * head_dim + d4);
        sh_Q[h][d4 + 0] = __float2half(q4.x * q_scale);
        sh_Q[h][d4 + 1] = __float2half(q4.y * q_scale);
        sh_Q[h][d4 + 2] = __float2half(q4.z * q_scale);
        sh_Q[h][d4 + 3] = __float2half(q4.w * q_scale);
    }

    float m_run[4] = { -3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f };
    float l_run[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[8], o1[8], o2[8], o3[8];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }

    __syncthreads();

    for (uint32_t c0 = first_c0; c0 < n_iter; c0 += M5_ATTN_DEC_SPLIT * 32u) {
        const uint32_t cn = (n_iter - c0) < 32u ? (n_iter - c0) : 32u;

        if (tid < 32u) {
            int32_t pos = -1;
            float ks = 0.0f;
            if (tid < cn) {
                const uint32_t it = c0 + tid;
                const int32_t p = sparse ? sel_t[it] : (int32_t)it;
                if (p >= 0 && (uint32_t)p < seq_len) {
                    pos = p;
                    ks = m5_kv_rs<KVT>(kv_k, p, row, head_dim, 0u);
                }
            }
            sh_pos[tid] = pos;
            sh_kscale[tid] = ks;
        }
        __syncthreads();

        {
            const uint32_t j = tid >> 2u;
            const uint32_t d0 = (tid & 3u) << 6u;
            const int32_t pos = sh_pos[j];
            if (pos >= 0) {
                const KVT *kj = kv_k + (uint64_t)pos * row + d0;
                if constexpr (sizeof(KVT) == 1) {
                    const uint32_t *kj4 = (const uint32_t *)kj;
                    __half *dst = &sh_KV[j][d0];
#pragma unroll
                    for (int u = 0; u < 16; u++) {
                        const uint32_t pack = kj4[u];
                        if constexpr (m5_is_u8<KVT>::val) {
                            const uint32_t b0 = pack & 0xffu;
                            const uint32_t b1 = (pack >> 8) & 0xffu;
                            const uint32_t b2 = (pack >> 16) & 0xffu;
                            const uint32_t b3 = pack >> 24;
                            dst[u * 4 + 0] = __ushort_as_half((uint16_t)(((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7)));
                            dst[u * 4 + 1] = __ushort_as_half((uint16_t)(((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7)));
                            dst[u * 4 + 2] = __ushort_as_half((uint16_t)(((b2 & 0x80u) << 8) | ((b2 & 0x7fu) << 7)));
                            dst[u * 4 + 3] = __ushort_as_half((uint16_t)(((b3 & 0x80u) << 8) | ((b3 & 0x7fu) << 7)));
                        } else {
                            dst[u * 4 + 0] = __float2half((float)(int8_t)(pack & 0xffu));
                            dst[u * 4 + 1] = __float2half((float)(int8_t)((pack >> 8) & 0xffu));
                            dst[u * 4 + 2] = __float2half((float)(int8_t)((pack >> 16) & 0xffu));
                            dst[u * 4 + 3] = __float2half((float)(int8_t)(pack >> 24));
                        }
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 64; u++) sh_KV[j][d0 + u] = __float2half(m5_kv_ld<KVT>(kj + u));
                }
            } else {
                uint4 *dst4 = (uint4 *)&sh_KV[j][d0];
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int u = 0; u < 8; u++) dst4[u] = z;
            }
        }
        __syncthreads();

        float c0_s = 0.0f, c1_s = 0.0f, c2_s = 0.0f, c3_s = 0.0f;
        const uint32_t k_row_b = warp * 8u + (lane & 7u);
        const uint32_t k_col_off_b = ((lane >> 3u) & 1u) * 8u;
        const uint32_t q_row_a = lane & 15u;
        const uint32_t q_col_off_a = (lane >> 4u) * 8u;
#pragma unroll
        for (uint32_t k = 0; k < 256u; k += 16u) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(&sh_Q[q_row_a][k + q_col_off_a]);
            const uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(&sh_KV[k_row_b][k + k_col_off_b]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                : "=r"(b0), "=r"(b1) : "r"(b_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0_s), "+f"(c1_s), "+f"(c2_s), "+f"(c3_s)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        const uint32_t col0 = warp * 8u + tg * 2u;
        const uint32_t col1 = col0 + 1u;
        const float ks0 = sh_kscale[col0];
        const float ks1 = sh_kscale[col1];
        const bool v0 = sh_pos[col0] >= 0;
        const bool v1 = sh_pos[col1] >= 0;
        sh_S[gid][col0]      = v0 ? (c0_s * ks0) : -3.4e38f;
        sh_S[gid][col1]      = v1 ? (c1_s * ks1) : -3.4e38f;
        sh_S[gid + 8u][col0] = v0 ? (c2_s * ks0) : -3.4e38f;
        sh_S[gid + 8u][col1] = v1 ? (c3_s * ks1) : -3.4e38f;
        __syncthreads();

        const bool lane_valid = sh_pos[lane] >= 0;
#pragma unroll
        for (uint32_t hi = 0; hi < 4u; hi++) {
            const uint32_t h = warp * 4u + hi;
            const float s = sh_S[h][lane];
            float tmax = s;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            const float m_old = m_run[hi];
            const float m_new = fmaxf(m_old, tmax);
            const float resc = (m_new > -3.0e37f) ? expf(m_old - m_new) : 0.0f;
            const float p = (lane_valid && m_new > -3.0e37f) ? expf(s - m_new) : 0.0f;
            float l_tile = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
            m_run[hi] = m_new;
            l_run[hi] = l_run[hi] * resc + l_tile;
            sh_P[h][lane] = __float2half(p);
            if (lane == 0u) sh_rescale[h] = resc;
        }

        {
            const uint32_t j = tid >> 2u;
            const uint32_t d0 = (tid & 3u) << 6u;
            const int32_t pos = sh_pos[j];
            if (pos >= 0) {
                const KVT *vj = kv_v + (uint64_t)pos * row + d0;
                const float vrs = m5_kv_rs<KVT>(kv_v, pos, row, head_dim, 0u);
                if constexpr (sizeof(KVT) == 1) {
                    const uint32_t *vj4 = (const uint32_t *)vj;
                    __half *dst = &sh_KV[j][d0];
#pragma unroll
                    for (int u = 0; u < 16; u++) {
                        const uint32_t pack = vj4[u];
                        if constexpr (m5_is_u8<KVT>::val) {
                            const uint32_t b0 = pack & 0xffu;
                            const uint32_t b1 = (pack >> 8) & 0xffu;
                            const uint32_t b2 = (pack >> 16) & 0xffu;
                            const uint32_t b3 = pack >> 24;
                            dst[u * 4 + 0] = __float2half(__half2float(__ushort_as_half((uint16_t)(((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7)))) * vrs);
                            dst[u * 4 + 1] = __float2half(__half2float(__ushort_as_half((uint16_t)(((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7)))) * vrs);
                            dst[u * 4 + 2] = __float2half(__half2float(__ushort_as_half((uint16_t)(((b2 & 0x80u) << 8) | ((b2 & 0x7fu) << 7)))) * vrs);
                            dst[u * 4 + 3] = __float2half(__half2float(__ushort_as_half((uint16_t)(((b3 & 0x80u) << 8) | ((b3 & 0x7fu) << 7)))) * vrs);
                        } else {
                            dst[u * 4 + 0] = __float2half((float)(int8_t)(pack & 0xffu) * vrs);
                            dst[u * 4 + 1] = __float2half((float)(int8_t)((pack >> 8) & 0xffu) * vrs);
                            dst[u * 4 + 2] = __float2half((float)(int8_t)((pack >> 16) & 0xffu) * vrs);
                            dst[u * 4 + 3] = __float2half((float)(int8_t)(pack >> 24) * vrs);
                        }
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 64; u++) sh_KV[j][d0 + u] = __float2half(m5_kv_ld<KVT>(vj + u) * vrs);
                }
            } else {
                uint4 *dst4 = (uint4 *)&sh_KV[j][d0];
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int u = 0; u < 8; u++) dst4[u] = z;
            }
        }
        __syncthreads();

        const float r_top = sh_rescale[gid];
        const float r_bot = sh_rescale[gid + 8u];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            o0[nt] *= r_top; o1[nt] *= r_top;
            o2[nt] *= r_bot; o3[nt] *= r_bot;
        }

#pragma unroll
        for (uint32_t k = 0; k < 32u; k += 16u) {
            uint32_t a0, a1, a2, a3;
            const uint32_t a_addr = (uint32_t)__cvta_generic_to_shared(&sh_P[q_row_a][k + q_col_off_a]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
            const uint32_t v_row = k + (lane & 15u);
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const uint32_t v_col = warp * 64u + (uint32_t)nt * 8u;
                uint32_t b0, b1;
                const uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(&sh_KV[v_row][v_col]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"(b_addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    if (lane == 0u) {
#pragma unroll
        for (uint32_t hi = 0; hi < 4u; hi++) {
            const uint32_t h = warp * 4u + hi;
            const uint64_t ml_idx = (((uint64_t)t * M5_ATTN_DEC_SPLIT + split) * 16u + h) * 2u;
            part_ml[ml_idx + 0] = m_run[hi];
            part_ml[ml_idx + 1] = l_run[hi];
        }
    }
    float *po_top = part_o + (((uint64_t)t * M5_ATTN_DEC_SPLIT + split) * 16u + gid) * head_dim;
    float *po_bot = part_o + (((uint64_t)t * M5_ATTN_DEC_SPLIT + split) * 16u + gid + 8u) * head_dim;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const uint32_t col = warp * 64u + (uint32_t)nt * 8u + tg * 2u;
        po_top[col + 0] = o0[nt];
        po_top[col + 1] = o1[nt];
        po_bot[col + 0] = o2[nt];
        po_bot[col + 1] = o3[nt];
    }
#else
    (void)part_o; (void)part_ml; (void)q; (void)kv_k; (void)kv_v; (void)sel;
    (void)T; (void)pos0_arg; (void)d_pos0; (void)dsa_top_k;
#endif
}

__global__ void __launch_bounds__(256) attn_mqa_dec_reduce_kernel(
        float * __restrict__ out,
        const float * __restrict__ part_o,
        const float * __restrict__ part_ml,
        uint32_t T) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x; /* 0..255 */
    if (t >= T || h >= 16u) return;
    __shared__ float sh_w[M5_ATTN_DEC_SPLIT];
    __shared__ float sh_l[M5_ATTN_DEC_SPLIT];
    __shared__ float sh_inv_l;
    if (d < M5_ATTN_DEC_SPLIT) {
        const uint64_t ml_idx = (((uint64_t)t * M5_ATTN_DEC_SPLIT + d) * 16u + h) * 2u;
        const float m = part_ml[ml_idx + 0];
        const float l = part_ml[ml_idx + 1];
        float m_max = (l > 0.0f) ? m : -3.4e38f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
        const float w = (l > 0.0f && m_max > -3.0e37f) ? expf(m - m_max) : 0.0f;
        float l_tot = l * w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) l_tot += __shfl_xor_sync(0xffffffffu, l_tot, off);
        sh_w[d] = w;
        sh_l[d] = l;
        if (d == 0u) sh_inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();
    float acc = 0.0f;
    const float *po_base = part_o + ((uint64_t)t * M5_ATTN_DEC_SPLIT * 16u + h) * 256u + d;
    for (uint32_t s = 0; s < M5_ATTN_DEC_SPLIT; s++) {
        if (sh_l[s] > 0.0f) acc += sh_w[s] * po_base[(uint64_t)s * 16u * 256u];
    }
    out[((uint64_t)t * 16u + h) * 256u + d] = acc * sh_inv_l;
}
#endif

/* 12c. Decode (T <= 2, DSA, n_iter <= 2048) split of attn_mqa_fast_kernel,
 * still bit-identical.  The online-softmax running max only depends on the
 * scores, so it is an exact prefix max (fmaxf is exact and associative):
 * kernel A computes the scores (same warp tree as 12b, 32 warps), the prefix
 * max and the per-key factors e_old = expf(m_prev - m_new), e_new =
 * expf(s - m_new) with the very same operands as the sequential loop; kernel B
 * then runs the same per-dimension recurrence (acc = acc*e_old + e_new*v,
 * l = l*e_old + e_new) over many more blocks (dimension slices of 32). */
#define M5_ATTN_DEC_MAX 2048u
__global__ void __launch_bounds__(1024) attn_dec_scores_kernel(float *scr, int32_t *scr_pos,
        const float *q, const void *kv_k_v, int kv_f16, const int32_t *sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t dsa_top_k) {
    const uint32_t head_dim = 256u;
    const uint32_t h = blockIdx.x, t = blockIdx.y;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    if (t >= T || h >= n_heads) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;
    __shared__ float sh_sc[M5_ATTN_DEC_MAX];
    __shared__ int32_t sh_pos[M5_ATTN_DEC_MAX];
    __shared__ float sh_wm[32];
    const float *qt = q + ((uint64_t)t * n_heads + h) * head_dim;
    float qv[8];
#pragma unroll
    for (int w = 0; w < 8; w++) qv[w] = qt[32 * w + lane];
    const uint64_t kofs = (uint64_t)kh * head_dim;
    for (uint32_t i = tid; i < n_iter; i += 1024u) {
        const int32_t pos = sparse ? sel_t[i] : (int32_t)i;
        sh_pos[i] = (pos < 0 || (uint32_t)pos >= seq_len) ? -1 : pos;
    }
    __syncthreads();
    for (uint32_t i = warp; i < n_iter; i += 64u) {
        const uint32_t ib = i + 32u;
        const int32_t pa = sh_pos[i];
        const int32_t pb = ib < n_iter ? sh_pos[ib] : -1;
        float p[8], r8[8];
#pragma unroll
        for (int w = 0; w < 8; w++) { p[w] = 0.0f; r8[w] = 0.0f; }
        if (kv_f16) {
            const __half *kb = (const __half *)kv_k_v + kofs;
            if (pa >= 0) {
#pragma unroll
                for (int w = 0; w < 8; w++) p[w] = qv[w] * __half2float(kb[(uint64_t)pa * kv_dim + 32 * w + lane]);
            }
            if (pb >= 0) {
#pragma unroll
                for (int w = 0; w < 8; w++) r8[w] = qv[w] * __half2float(kb[(uint64_t)pb * kv_dim + 32 * w + lane]);
            }
        } else {
            const float *kb = (const float *)kv_k_v + kofs;
            if (pa >= 0) {
#pragma unroll
                for (int w = 0; w < 8; w++) p[w] = qv[w] * kb[(uint64_t)pa * kv_dim + 32 * w + lane];
            }
            if (pb >= 0) {
#pragma unroll
                for (int w = 0; w < 8; w++) r8[w] = qv[w] * kb[(uint64_t)pb * kv_dim + 32 * w + lane];
            }
        }
#pragma unroll
        for (int dd = 16; dd; dd >>= 1) {
#pragma unroll
            for (int w = 0; w < 8; w++) {
                p[w] += __shfl_xor_sync(0xffffffffu, p[w], dd);
                r8[w] += __shfl_xor_sync(0xffffffffu, r8[w], dd);
            }
        }
        float ra = 0.0f, rb = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) { ra += p[w]; rb += r8[w]; }
        if (lane == 0) {
            sh_sc[i] = pa >= 0 ? ra * scale : 0.0f;
            if (ib < n_iter) sh_sc[ib] = pb >= 0 ? rb * scale : 0.0f;
        }
    }
    __syncthreads();
    /* exact prefix max: thread j owns keys 2j, 2j+1 */
    const uint32_t i0 = 2u * tid, i1 = i0 + 1u;
    const bool v0 = i0 < n_iter && sh_pos[i0] >= 0;
    const bool v1 = i1 < n_iter && sh_pos[i1] >= 0;
    const float s0 = v0 ? sh_sc[i0] : -INFINITY;
    const float s1 = v1 ? sh_sc[i1] : -INFINITY;
    float incl = fmaxf(s0, s1);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)lane >= o) incl = fmaxf(incl, y);
    }
    if (lane == 31u) sh_wm[warp] = incl;
    __syncthreads();
    float wpre = -3.4e38f;
    for (uint32_t w = 0; w < warp; w++) wpre = fmaxf(wpre, sh_wm[w]);
    float ex = __shfl_up_sync(0xffffffffu, incl, 1);
    ex = lane ? fmaxf(wpre, ex) : wpre;
    float *eo = scr + ((uint64_t)t * n_heads + h) * (2u * M5_ATTN_DEC_MAX);
    float *en = eo + M5_ATTN_DEC_MAX;
    int32_t *ps = scr_pos + ((uint64_t)t * n_heads + h) * M5_ATTN_DEC_MAX;
    float m_run = ex;
    if (i0 < n_iter) {
        if (v0) {
            const float m_new = fmaxf(m_run, s0);
            eo[i0] = expf(m_run - m_new); en[i0] = expf(s0 - m_new); m_run = m_new;
        }
        ps[i0] = v0 ? sh_pos[i0] : -1;
    }
    if (i1 < n_iter) {
        if (v1) {
            const float m_new = fmaxf(m_run, s1);
            eo[i1] = expf(m_run - m_new); en[i1] = expf(s1 - m_new);
        }
        ps[i1] = v1 ? sh_pos[i1] : -1;
    }
}

template<typename KVT>
__global__ void __launch_bounds__(32) attn_dec_accum_kernel(float *out,
        const float *scr, const int32_t *scr_pos, const KVT *kv_v,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t dsa_top_k, const int32_t *sel) {
    const uint32_t head_dim = 256u;
    const uint32_t h = blockIdx.x, t = blockIdx.y;
    const uint32_t d = blockIdx.z * 32u + threadIdx.x;
    if (t >= T || h >= n_heads) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float *eo = scr + ((uint64_t)t * n_heads + h) * (2u * M5_ATTN_DEC_MAX);
    const float *en = eo + M5_ATTN_DEC_MAX;
    const int32_t *ps = scr_pos + ((uint64_t)t * n_heads + h) * M5_ATTN_DEC_MAX;
    const KVT *vbase = kv_v + (uint64_t)kh * head_dim + d;
    __shared__ float s_eo[M5_ATTN_DEC_MAX], s_en[M5_ATTN_DEC_MAX];
    __shared__ int32_t s_ps[M5_ATTN_DEC_MAX];
    for (uint32_t i = threadIdx.x; i < n_iter; i += 32u) {
        const int32_t pp = ps[i];
        s_ps[i] = pp;
        s_eo[i] = pp >= 0 ? eo[i] : 1.0f;
        s_en[i] = pp >= 0 ? en[i] : 0.0f;
    }
    __syncthreads();
    float l_run = 0.0f, acc = 0.0f;
    float vv[16], vn[16];
#pragma unroll
    for (uint32_t u = 0; u < 16u; u++) {
        const int32_t pp = u < n_iter ? s_ps[u] : -1;
        vv[u] = pp >= 0 ? m5_kv_ld<KVT>(vbase + (uint64_t)pp * kv_dim) : 0.0f;
    }
    for (uint32_t c = 0; c < n_iter; c += 16u) {
#pragma unroll
        for (uint32_t u = 0; u < 16u; u++) {
            const uint32_t j = c + 16u + u;
            const int32_t pp = j < n_iter ? s_ps[j] : -1;
            vn[u] = pp >= 0 ? m5_kv_ld<KVT>(vbase + (uint64_t)pp * kv_dim) : 0.0f;
        }
#pragma unroll
        for (uint32_t u = 0; u < 16u; u++) {
            if (c + u >= n_iter) break;
            if (s_ps[c + u] < 0) continue;
            const float e_old = s_eo[c + u];
            const float e_new = s_en[c + u];
            acc = acc * e_old + e_new * vv[u];
            l_run = l_run * e_old + e_new;
        }
#pragma unroll
        for (uint32_t u = 0; u < 16u; u++) vv[u] = vn[u];
    }
    out[((uint64_t)t * n_heads + h) * head_dim + d] = l_run > 0.0f ? (acc / l_run) : 0.0f;
}

/* 12d. v3 of 12c: scores over (head, token, 8 key slices) blocks; the
 * accumulation blocks (head, token, 8 dim slices) redo the exact prefix max
 * and the e_old/e_new factors themselves (cheap) and prefetch the factors of
 * the next group of 16 keys in registers together with V. */
template<typename KVT>
__global__ void __launch_bounds__(256) attn_dec_scores3_kernel(float *scr, int32_t *scr_pos,
        const float *q, const KVT *kv_k, const int32_t *sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t dsa_top_k) {
    const uint32_t head_dim = 256u;
    const uint32_t h = blockIdx.x, t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
    if (t >= T || h >= n_heads) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t row = m5_kv_row<KVT>(kv_dim, n_kv_heads);
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;
    const uint32_t lo = blockIdx.z * (M5_ATTN_DEC_MAX / 8u);
    const uint32_t hi = min(n_iter, lo + M5_ATTN_DEC_MAX / 8u);
    if (lo >= hi) return;
    const float *qt = q + ((uint64_t)t * n_heads + h) * head_dim;
    float qv[8];
#pragma unroll
    for (int w = 0; w < 8; w++) qv[w] = qt[32 * w + lane];
    const uint64_t kofs = (uint64_t)kh * head_dim;
    float *sc = scr + ((uint64_t)t * n_heads + h) * M5_ATTN_DEC_MAX;
    int32_t *ps = scr_pos + ((uint64_t)t * n_heads + h) * M5_ATTN_DEC_MAX;
    for (uint32_t i = lo + warp; i < hi; i += 16u) {
        const uint32_t ib = i + 8u;
        int32_t pa = sparse ? sel_t[i] : (int32_t)i;
        if (pa < 0 || (uint32_t)pa >= seq_len) pa = -1;
        int32_t pb = -1;
        if (ib < hi) { pb = sparse ? sel_t[ib] : (int32_t)ib; if (pb < 0 || (uint32_t)pb >= seq_len) pb = -1; }
        float p[8], r8[8];
#pragma unroll
        for (int w = 0; w < 8; w++) { p[w] = 0.0f; r8[w] = 0.0f; }
        {
            const KVT *kb = kv_k + kofs;
            if (pa >= 0) {
#pragma unroll
                for (int w = 0; w < 8; w++) p[w] = qv[w] * m5_kv_ld<KVT>(kb + (uint64_t)pa * row + 32 * w + lane);
            }
            if (pb >= 0) {
#pragma unroll
                for (int w = 0; w < 8; w++) r8[w] = qv[w] * m5_kv_ld<KVT>(kb + (uint64_t)pb * row + 32 * w + lane);
            }
        }
#pragma unroll
        for (int dd = 16; dd; dd >>= 1) {
#pragma unroll
            for (int w = 0; w < 8; w++) {
                p[w] += __shfl_xor_sync(0xffffffffu, p[w], dd);
                r8[w] += __shfl_xor_sync(0xffffffffu, r8[w], dd);
            }
        }
        float ra = 0.0f, rb = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) { ra += p[w]; rb += r8[w]; }
        if (lane == 0) {
            sc[i] = pa >= 0 ? ra * scale * m5_kv_rs<KVT>(kv_k, pa, row, kv_dim, kh) : 0.0f; ps[i] = pa;
            if (ib < hi) { sc[ib] = pb >= 0 ? rb * scale * m5_kv_rs<KVT>(kv_k, pb, row, kv_dim, kh) : 0.0f; ps[ib] = pb; }
        }
    }
}

template<typename KVT>
__global__ void __launch_bounds__(32) attn_dec_accum3_kernel(float *out,
        const float *scr, const int32_t *scr_pos, const KVT *kv_v,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t dsa_top_k, const int32_t *sel) {
    const uint32_t head_dim = 256u;
    const uint32_t h = blockIdx.x, t = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t d = blockIdx.z * 32u + lane;
    if (t >= T || h >= n_heads) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t row = m5_kv_row<KVT>(kv_dim, n_kv_heads);
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float *sc = scr + ((uint64_t)t * n_heads + h) * M5_ATTN_DEC_MAX;
    const int32_t *ps = scr_pos + ((uint64_t)t * n_heads + h) * M5_ATTN_DEC_MAX;
    __shared__ float s_eo[M5_ATTN_DEC_MAX], s_en[M5_ATTN_DEC_MAX];
    __shared__ int32_t s_ps[M5_ATTN_DEC_MAX];
    for (uint32_t i = lane; i < n_iter; i += 32u) { s_ps[i] = ps[i]; s_en[i] = sc[i]; }
    __syncwarp();
    /* exact prefix max: lane owns the contiguous keys [lane*per, lane*per+per) */
    const uint32_t per = (n_iter + 31u) / 32u;
    const uint32_t a0 = min(n_iter, lane * per), a1 = min(n_iter, a0 + per);
    float lm = -INFINITY;
    for (uint32_t i = a0; i < a1; i++) if (s_ps[i] >= 0) lm = fmaxf(lm, s_en[i]);
    float incl = lm;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)lane >= o) incl = fmaxf(incl, y);
    }
    float ex = __shfl_up_sync(0xffffffffu, incl, 1);
    float m_run = lane ? fmaxf(-3.4e38f, ex) : -3.4e38f;
    for (uint32_t i = a0; i < a1; i++) {
        if (s_ps[i] >= 0) {
            const float s = s_en[i];
            const float m_new = fmaxf(m_run, s);
            s_eo[i] = expf(m_run - m_new); s_en[i] = expf(s - m_new); m_run = m_new;
        } else { s_eo[i] = 1.0f; s_en[i] = 0.0f; }
    }
    __syncwarp();
    const KVT *vbase = kv_v + (uint64_t)kh * head_dim + d;
    float l_run = 0.0f, acc = 0.0f;
    float vv[32];
#pragma unroll
    for (uint32_t u = 0; u < 32u; u++) {
        const int32_t p0 = u < n_iter ? s_ps[u] : -1;
        vv[u] = p0 >= 0 ? m5_kv_ld<KVT>(vbase + (uint64_t)p0 * row) * m5_kv_rs<KVT>(kv_v, p0, row, kv_dim, kh) : 0.0f;
    }
    for (uint32_t c = 0; c < n_iter; c += 32u) {
        float vn[32];
#pragma unroll
        for (uint32_t u = 0; u < 32u; u++) {
            const uint32_t j = c + 32u + u;
            const int32_t pn = j < n_iter ? s_ps[j] : -1;
            vn[u] = pn >= 0 ? m5_kv_ld<KVT>(vbase + (uint64_t)pn * row) * m5_kv_rs<KVT>(kv_v, pn, row, kv_dim, kh) : 0.0f;
        }
        float fo[32], fn[32]; int32_t pp[32];
#pragma unroll
        for (uint32_t u = 0; u < 32u; u++) {
            const uint32_t j = c + u;
            pp[u] = j < n_iter ? s_ps[j] : -1;
            fo[u] = j < n_iter ? s_eo[j] : 1.0f; fn[u] = j < n_iter ? s_en[j] : 0.0f;
        }
#pragma unroll
        for (uint32_t u = 0; u < 32u; u++) {
            if (pp[u] < 0) continue;
            const float e_old = fo[u];
            const float e_new = fn[u];
            acc = acc * e_old + e_new * vv[u];
            l_run = l_run * e_old + e_new;
        }
#pragma unroll
        for (uint32_t u = 0; u < 32u; u++) vv[u] = vn[u];
    }
    out[((uint64_t)t * n_heads + h) * head_dim + d] = l_run > 0.0f ? (acc / l_run) : 0.0f;
}

/* 13. MoE Router (score or logit bias space, logsigmoid-normalized softmax * routed_scale) */
/* 13. Parallel MoE router: 256 threads/token, exact tie-breaking (e < best_e) */
__global__ void moe_router_kernel(int32_t *top_idx, float *top_w,
        const float *logits, const float *bias,
        uint32_t T, uint32_t NE, uint32_t K, bool bias_logit, float routed_scale) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const float *lt = logits + (uint64_t)t * NE;
    int32_t *idx_t = top_idx + (uint64_t)t * K;
    float *w_t = top_w + (uint64_t)t * K;

    __shared__ float sh_sc[512];
    __shared__ float sh_v[8];
    __shared__ uint32_t sh_i[8];
    __shared__ uint32_t picked_idx[16];

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t n_warps = blockDim.x >> 5u;

    const bool use_sh = (NE <= 512u);
    if (use_sh) {
        for (uint32_t e = tid; e < NE; e += blockDim.x) {
            const float lv = lt[e];
            sh_sc[e] = (bias_logit ? lv : sigmoidf(lv)) + bias[e];
        }
        __syncthreads();
    }

    for (uint32_t k = 0; k < K; k++) {
        float best = -3.402823466e+38f;
        uint32_t best_e = 0xffffffffu;
        if (use_sh) {
            for (uint32_t e = tid; e < NE; e += blockDim.x) {
                const float s = sh_sc[e];
                if (s > best || (s == best && e < best_e)) { best = s; best_e = e; }
            }
        } else {
            for (uint32_t e = tid; e < NE; e += blockDim.x) {
                bool used = false;
                for (uint32_t u = 0; u < k; u++) { if (picked_idx[u] == e) { used = true; break; } }
                if (used) continue;
                const float lv = lt[e];
                const float s = (bias_logit ? lv : sigmoidf(lv)) + bias[e];
                if (s > best || (s == best && e < best_e)) { best = s; best_e = e; }
            }
        }
        /* Intra-warp top-1 reduction via warp shuffle (zero barriers) */
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_down_sync(0xffffffffu, best_e, off);
            if (ov > best || (ov == best && oi < best_e)) { best = ov; best_e = oi; }
        }
        if (lane == 0) { sh_v[warp] = best; sh_i[warp] = best_e; }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_v[0];
            uint32_t be = sh_i[0];
            for (uint32_t w = 1; w < n_warps; w++) {
                const float ov = sh_v[w];
                const uint32_t oi = sh_i[w];
                if (ov > bv || (ov == bv && oi < be)) { bv = ov; be = oi; }
            }
            picked_idx[k] = be;
            if (use_sh && be < NE) sh_sc[be] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float ls[16];
        float mx = -3.402823466e+38f;
        for (uint32_t k = 0; k < K; k++) {
            ls[k] = logsigmoidf(lt[picked_idx[k]]);
            if (ls[k] > mx) mx = ls[k];
        }
        float denom = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            ls[k] = expf(ls[k] - mx);
            denom += ls[k];
        }
        const float mult = denom > 0.0f ? (routed_scale / denom) : 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            idx_t[k] = (int32_t)picked_idx[k];
            w_t[k] = ls[k] * mult;
        }
    }
}

/* 13b. Single-warp register MoE router (NE <= 512, K <= 16): zero barriers, bit-identical tie-breaking. */
__global__ void __launch_bounds__(32, 8) moe_router_warp512_kernel(
        int32_t * __restrict__ top_idx, float * __restrict__ top_w,
        const float * __restrict__ logits, const float * __restrict__ bias,
        uint32_t T, uint32_t NE, uint32_t K, bool bias_logit, float routed_scale) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t lane = threadIdx.x;
    const float *lt = logits + (uint64_t)t * NE;
    int32_t *idx_t = top_idx + (uint64_t)t * K;
    float *w_t = top_w + (uint64_t)t * K;

    __shared__ uint32_t picked_idx[16];

    float sc[16];
#pragma unroll
    for (uint32_t i = 0; i < 16u; i++) {
        const uint32_t e = lane + (i << 5u);
        if (e < NE) {
            const float lv = lt[e];
            sc[i] = (bias_logit ? lv : sigmoidf(lv)) + bias[e];
        } else {
            sc[i] = -3.402823466e+38f;
        }
    }

    for (uint32_t k = 0; k < K; k++) {
        float best = sc[0];
        uint32_t best_e = lane;
#pragma unroll
        for (uint32_t i = 1u; i < 16u; i++) {
            const float s = sc[i];
            const uint32_t e = lane + (i << 5u);
            if (s > best || (s == best && e < best_e)) { best = s; best_e = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best || (ov == best && oi < best_e)) { best = ov; best_e = oi; }
        }
        if (lane == 0u) picked_idx[k] = best_e;
        if ((best_e & 31u) == lane) {
            const uint32_t wi = best_e >> 5u;
#pragma unroll
            for (uint32_t i = 0; i < 16u; i++) {
                if (i == wi) sc[i] = -3.402823466e+38f;
            }
        }
    }

    if (lane == 0u) {
        float ls[16];
        float mx = -3.402823466e+38f;
        for (uint32_t k = 0; k < K; k++) {
            ls[k] = logsigmoidf(lt[picked_idx[k]]);
            if (ls[k] > mx) mx = ls[k];
        }
        float denom = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            ls[k] = expf(ls[k] - mx);
            denom += ls[k];
        }
        const float mult = denom > 0.0f ? (routed_scale / denom) : 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            idx_t[k] = (int32_t)picked_idx[k];
            w_t[k] = ls[k] * mult;
        }
    }
}

__global__ void m5_build_umap_t1_kernel(int32_t * __restrict__ umap,
        const int32_t * __restrict__ top_idx, uint32_t K) {
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) umap[0] = (int32_t)K;
    if (tid < K) {
        umap[1u + tid * 2u] = top_idx[tid];
        umap[1u + tid * 2u + 1u] = (int32_t)(1u | (tid << 4u));
    }
}

/* 14. Multi-quant dense matvec (4 warps per block = 128 threads) */
template<int N_TOK>
__global__ void __launch_bounds__(128, 4) m5_matmul_f32_vec_kernel(
        float * __restrict__ out, const float * __restrict__ W, const float * __restrict__ x,
        uint32_t in_dim4, uint32_t out_dim) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= out_dim) return;
    const uint32_t lane = threadIdx.x;
    const float4 *w4 = (const float4 *)(W + (uint64_t)row * (in_dim4 * 4u));
    const float4 *x4 = (const float4 *)x;
    float acc[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; t++) acc[t] = 0.0f;
    for (uint32_t d = lane; d < in_dim4; d += 32u) {
        const float4 wv = w4[d];
#pragma unroll
        for (int t = 0; t < N_TOK; t++) {
            const float4 xv = x4[(uint64_t)t * in_dim4 + d];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < N_TOK; t++) {
        float s = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0u) out[(uint64_t)t * out_dim + row] = s;
    }
}

template<unsigned TYPE>
__global__ void dense_gemv_kernel(float *out, const char *W, const float *x,
        uint32_t T, uint32_t in_dim, uint32_t out_dim, uint64_t stride) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (t >= T || row >= out_dim) return;
    const float v = dot<TYPE>(W + (uint64_t)row * stride, x + (uint64_t)t * in_dim, in_dim);
    if ((threadIdx.x & 31u) == 0u) out[(uint64_t)t * out_dim + row] = v;
}

/* 15. Multi-quant MoE experts up + clamped SqReLU */
template<unsigned TYPE>
__global__ void moe_up_sqrelu_kernel(float *h_out, const float *latent,
        const int32_t *top_idx, const char *W_up,
        uint32_t T, uint32_t K, uint32_t LD, uint32_t FE,
        uint64_t row_stride, uint64_t exp_stride, float clamp_scale) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t tk = blockIdx.y;
    if (tk >= T * K || row >= FE) return;
    const uint32_t t = tk / K;
    const int32_t ei = top_idx[tk];
    if (ei < 0) return;
    const uint32_t e = (uint32_t)ei;
    const float v = dot<TYPE>(W_up + (uint64_t)e * exp_stride + (uint64_t)row * row_stride,
                              latent + (uint64_t)t * LD, LD);
    if ((threadIdx.x & 31u) == 0u) {
        h_out[(uint64_t)tk * FE + row] = clamp_sqreluf(v, clamp_scale);
    }
}

/* 15b. Vectorized MXFP4 (type 39) 2-row-per-warp block dot product.
 * 4 lanes per 17-byte block (8 blocks/warp/iter); loads aligned float4 xlo/xhi
 * ONCE and dots against 2 rows simultaneously using constant-cache FP4 LUT. */
__device__ __forceinline__ float2 mxfp4_dot2(const char *row0, const char *row1,
        bool has1, const float *x, uint32_t in_dim) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_dim >> 5;
    const uint32_t ix = lane >> 2;  /* 0..7 */
    const uint32_t it = lane & 3u;  /* 0..3 */
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 8u) {
        const float *xb = x + (ib << 5) + (it << 2);
        const float4 xlo = *(const float4 *)(xb);
        const float4 xhi = *(const float4 *)(xb + 16u);
        {
            const uint8_t *b = (const uint8_t *)(row0 + (uint64_t)ib * 17u);
            const uint32_t e8 = (uint32_t)b[0];
            const float d = e8 == 0u ? 0x1p-127f : __uint_as_float(e8 << 23);
            const uint8_t *qp = b + 1u + (it << 2);
            const uint32_t q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float s =
                fmaf(xlo.x, m5_mxfp4_lut[q0 & 15u],
                fmaf(xlo.y, m5_mxfp4_lut[q1 & 15u],
                fmaf(xlo.z, m5_mxfp4_lut[q2 & 15u],
                fmaf(xlo.w, m5_mxfp4_lut[q3 & 15u],
                fmaf(xhi.x, m5_mxfp4_lut[q0 >> 4],
                fmaf(xhi.y, m5_mxfp4_lut[q1 >> 4],
                fmaf(xhi.z, m5_mxfp4_lut[q2 >> 4],
                     xhi.w * m5_mxfp4_lut[q3 >> 4])))))));
            a0 = fmaf(d, s, a0);
        }
        if (has1) {
            const uint8_t *b = (const uint8_t *)(row1 + (uint64_t)ib * 17u);
            const uint32_t e8 = (uint32_t)b[0];
            const float d = e8 == 0u ? 0x1p-127f : __uint_as_float(e8 << 23);
            const uint8_t *qp = b + 1u + (it << 2);
            const uint32_t q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float s =
                fmaf(xlo.x, m5_mxfp4_lut[q0 & 15u],
                fmaf(xlo.y, m5_mxfp4_lut[q1 & 15u],
                fmaf(xlo.z, m5_mxfp4_lut[q2 & 15u],
                fmaf(xlo.w, m5_mxfp4_lut[q3 & 15u],
                fmaf(xhi.x, m5_mxfp4_lut[q0 >> 4],
                fmaf(xhi.y, m5_mxfp4_lut[q1 >> 4],
                fmaf(xhi.z, m5_mxfp4_lut[q2 >> 4],
                     xhi.w * m5_mxfp4_lut[q3 >> 4])))))));
            a1 = fmaf(d, s, a1);
        }
    }
    return make_float2(sum(a0), has1 ? sum(a1) : 0.0f);
}

/* Grid: (ceil(FE / 8), T * K); blockDim = 128 (4 warps x 2 rows = 8 rows/block) */
__global__ void moe_up_sqrelu_mxfp4_kernel(float *h_out, const float *latent,
        const int32_t *top_idx, const char *W_up,
        uint32_t T, uint32_t K, uint32_t LD, uint32_t FE,
        uint64_t row_stride, uint64_t exp_stride, float clamp_scale) {
    const uint32_t row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    const uint32_t tk = blockIdx.y;
    if (tk >= T * K || row0 >= FE) return;
    const bool has1 = (row0 + 1u) < FE;
    const uint32_t t = tk / K;
    const int32_t ei = top_idx[tk];
    if (ei < 0) return;
    const uint32_t e = (uint32_t)ei;
    const char *wbase = W_up + (uint64_t)e * exp_stride + (uint64_t)row0 * row_stride;
    const float2 v = mxfp4_dot2(wbase, wbase + row_stride, has1, latent + (uint64_t)t * LD, LD);
    if ((threadIdx.x & 31u) == 0u) {
        const uint64_t out_off = (uint64_t)tk * FE + row0;
        h_out[out_off] = clamp_sqreluf(v.x, clamp_scale);
        if (has1) h_out[out_off + 1u] = clamp_sqreluf(v.y, clamp_scale);
    }
}

/* Parallel-K MXFP4 down projection + weighted accumulate.
 * Grid: (ceil(LD / 2), T); blockDim = 128 (4 warps cooperate across K experts
 * on the SAME 2 rows -> 1024-1792 blocks saturating all SMs, deterministic reduction!) */
__global__ void moe_down_accum_mxfp4_kernel(float *out, const float *h_in,
        const int32_t *top_idx, const float *top_w, const char *W_dn,
        uint32_t T, uint32_t K, uint32_t FE, uint32_t LD,
        uint64_t row_stride, uint64_t exp_stride) {
    const uint32_t row0 = blockIdx.x * 2u;
    const uint32_t t = blockIdx.y;
    if (t >= T || row0 >= LD) return;
    const bool has1 = (row0 + 1u) < LD;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t k = warp; k < K; k += 4u) {
        const uint32_t tk = t * K + k;
        const int32_t ei = top_idx[tk];
        if (ei < 0) continue;
        const uint32_t e = (uint32_t)ei;
        const float wk = top_w[tk];
        const char *wbase = W_dn + (uint64_t)e * exp_stride + (uint64_t)row0 * row_stride;
        const float2 v = mxfp4_dot2(wbase, wbase + row_stride, has1, h_in + (uint64_t)tk * FE, FE);
        acc0 = fmaf(wk, v.x, acc0);
        acc1 = fmaf(wk, v.y, acc1);
    }
    __shared__ float sh0[4];
    __shared__ float sh1[4];
    if (lane == 0u) {
        sh0[warp] = acc0;
        sh1[warp] = acc1;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint64_t out_off = (uint64_t)t * LD + row0;
        out[out_off] = (sh0[0] + sh0[1]) + (sh0[2] + sh0[3]);
        if (has1) out[out_off + 1u] = (sh1[0] + sh1[1]) + (sh1[2] + sh1[3]);
    }
}

/* 16. Multi-quant MoE experts down + weighted accumulate over K experts */
template<unsigned TYPE>
__global__ void moe_down_accum_kernel(float *out, const float *h_in,
        const int32_t *top_idx, const float *top_w, const char *W_dn,
        uint32_t T, uint32_t K, uint32_t FE, uint32_t LD,
        uint64_t row_stride, uint64_t exp_stride) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (t >= T || row >= LD) return;
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t tk = t * K + k;
        const int32_t ei = top_idx[tk];
        if (ei < 0) continue;
        const uint32_t e = (uint32_t)ei;
        const float v = dot<TYPE>(W_dn + (uint64_t)e * exp_stride + (uint64_t)row * row_stride,
                                  h_in + (uint64_t)tk * FE, FE);
        acc += top_w[tk] * v;
    }
    if ((threadIdx.x & 31u) == 0u) out[(uint64_t)t * LD + row] = acc;
}

/* 17. TP expert shard filter */
__global__ void tp_filter_experts_kernel(int32_t *idx_out, float *w_out,
        const int32_t *idx_in, const float *w_in,
        uint32_t count, uint32_t exp_first, uint32_t exp_count) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    const int32_t e = idx_in[gid];
    if (e >= (int32_t)exp_first && e < (int32_t)(exp_first + exp_count)) {
        idx_out[gid] = e - (int32_t)exp_first;
        w_out[gid]   = w_in[gid];
    } else {
        idx_out[gid] = -1;
        w_out[gid]   = 0.0f;
    }
}

template<typename LaunchFn>
static int dispatch_quant(uint32_t type, LaunchFn fn) {
    switch (type) {
    case 0:  fn.template operator()<0>();  return 1;
    case 1:  fn.template operator()<1>();  return 1;
    case 2:  fn.template operator()<2>();  return 1;
    case 8:  fn.template operator()<8>();  return 1;
    case 10: fn.template operator()<10>(); return 1;
#ifndef __HIP_PLATFORM_AMD__
    case 11: fn.template operator()<11>(); return 1;
#endif
    case 12: fn.template operator()<12>(); return 1;
    case 16: fn.template operator()<16>(); return 1;
    case 30: fn.template operator()<30>(); return 1;
    case 39: fn.template operator()<39>(); return 1;
    default: return 0;
    }
}

struct LaunchDense {
    float *out; const char *W; const float *x;
    uint32_t T, in_dim, out_dim; uint64_t stride;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        dense_gemv_kernel<TYPE><<<grid, 128, 0, stream>>>(out, W, x, T, in_dim, out_dim, stride);
    }
};

struct LaunchMoeUp {
    float *h_out; const float *latent; const int32_t *top_idx; const char *W_up;
    uint32_t T, K, LD, FE; uint64_t row_stride, exp_stride; float clamp_scale;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        moe_up_sqrelu_kernel<TYPE><<<grid, 128, 0, stream>>>(
            h_out, latent, top_idx, W_up, T, K, LD, FE, row_stride, exp_stride, clamp_scale);
    }
};

struct LaunchMoeDown {
    float *out; const float *h_in; const int32_t *top_idx; const float *top_w; const char *W_dn;
    uint32_t T, K, FE, LD; uint64_t row_stride, exp_stride;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        moe_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
            out, h_in, top_idx, top_w, W_dn, T, K, FE, LD, row_stride, exp_stride);
    }
};

} /* namespace m5_gpu */

extern "C" int ds4_gpu_m5_embed_replicate_tensor(
        ds4_gpu_tensor *R_out, const ds4_gpu_tensor *token_ids,
        const void *model_map, uint64_t model_size, uint64_t embd_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_vocab, uint32_t n_wr) {
    const uint64_t stride = m5_gpu::row_bytes(weight_type, n_embd);
    if (!stride || !n_tokens || !n_embd || !n_vocab || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(R_out, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(token_ids, (uint64_t)n_tokens * sizeof(int32_t))) return 0;
    const char *embd = m5_gpu::weight_ptr(model_map, model_size, embd_offset, (uint64_t)n_vocab * stride);
    if (!embd) return 0;
    const dim3 grid((n_embd + 255u) / 256u, n_tokens);
    m5_gpu::embed_replicate_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)R_out->ptr, (const int32_t *)token_ids->ptr, embd, weight_type, stride,
        n_tokens, n_embd, n_vocab, n_wr);
    return m5_gpu::ok_launch("Mistral 5 embed_replicate");
}

extern "C" int ds4_gpu_m5_wr_read_rms_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t read_offset, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_wr, float eps) {
    if (!n_tokens || !n_embd || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(R, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float))) return 0;
    const float *rl = (const float *)m5_gpu::weight_ptr(model_map, model_size, read_offset, (uint64_t)n_wr * sizeof(float));
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, (uint64_t)n_embd * sizeof(float));
    if (!rl || !nw) return 0;
    const uint32_t tpb = (n_embd >= 2048u) ? 1024u : ((n_embd >= 1024u) ? 512u : 256u);
    m5_gpu::wr_read_rms_kernel<<<n_tokens, tpb, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)R->ptr, rl, nw, n_tokens, n_embd, n_wr, eps);
    return m5_gpu::ok_launch("Mistral 5 wr_read_rms");
}

extern "C" int ds4_gpu_m5_wr_write_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *u, const ds4_gpu_tensor *u_add,
        const void *model_map, uint64_t model_size, uint64_t write_offset, uint64_t retain_offset,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_wr, float max_forget) {
    if (!n_tokens || !n_embd || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(R, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(u, (uint64_t)n_tokens * n_embd * sizeof(float))) return 0;
    if (u_add && !m5_gpu::has_bytes(u_add, (uint64_t)n_tokens * n_embd * sizeof(float))) return 0;
    const float *wl = (const float *)m5_gpu::weight_ptr(model_map, model_size, write_offset, (uint64_t)n_wr * sizeof(float));
    const float *rl = (const float *)m5_gpu::weight_ptr(model_map, model_size, retain_offset, (uint64_t)n_wr * sizeof(float));
    if (!wl || !rl) return 0;
    const dim3 grid((n_embd + 255u) / 256u, n_tokens);
    m5_gpu::wr_write_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)R->ptr, (const float *)u->ptr, u_add ? (const float *)u_add->ptr : NULL,
        wl, rl, n_tokens, n_embd, n_wr, max_forget);
    return m5_gpu::ok_launch("Mistral 5 wr_write");
}

extern "C" int ds4_gpu_m5_rmsnorm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t dim, uint32_t dst_row_offset, float eps) {
    if (!n_tokens || !dim) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)(dst_row_offset + n_tokens) * dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, (uint64_t)dim * sizeof(float));
    if (!nw) return 0;
    m5_gpu::rmsnorm_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, nw, n_tokens, dim, dst_row_offset, eps);
    return m5_gpu::ok_launch("Mistral 5 rmsnorm");
}

extern "C" int ds4_gpu_m5_rmsnorm_cat_tensor(
        ds4_gpu_tensor *out_cat, const ds4_gpu_tensor *x0, const ds4_gpu_tensor *x1,
        const void *model_map, uint64_t model_size, uint64_t w0_offset, uint64_t w1_offset,
        uint32_t n_tokens, uint32_t dim, float eps) {
    if (!n_tokens || !dim) return 0;
    if (!m5_gpu::has_bytes(out_cat, (uint64_t)n_tokens * 2u * dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x0, (uint64_t)n_tokens * dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x1, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const float *w0 = (const float *)m5_gpu::weight_ptr(model_map, model_size, w0_offset, (uint64_t)dim * sizeof(float));
    const float *w1 = (const float *)m5_gpu::weight_ptr(model_map, model_size, w1_offset, (uint64_t)dim * sizeof(float));
    if (!w0 || !w1) return 0;
    m5_gpu::rmsnorm_cat_kernel<<<dim3(n_tokens, 2u), 256, 0, cuda_decode_stream()>>>(
        (float *)out_cat->ptr, (const float *)x0->ptr, (const float *)x1->ptr,
        w0, w1, n_tokens, dim, eps);
    return m5_gpu::ok_launch("Mistral 5 rmsnorm_cat");
}

extern "C" void ds4_gpu_m5_set_decode_pos_tensor(const ds4_gpu_tensor *d_pos0) {
    m5_gpu::g_m5_d_pos0 = (d_pos0 && d_pos0->ptr) ? (const uint32_t *)d_pos0->ptr : NULL;
}

extern "C" int ds4_gpu_m5_layernorm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t g_offset, uint64_t b_offset,
        uint32_t n_tokens, uint32_t dim, uint32_t dst_row_offset, float eps) {
    if (!n_tokens || !dim) return 0;
    const bool use_dpos = (dst_row_offset == UINT32_MAX && m5_gpu::g_m5_d_pos0 != NULL);
    const uint64_t min_out = use_dpos ? ((uint64_t)n_tokens * dim * sizeof(float))
                                      : ((uint64_t)(dst_row_offset + n_tokens) * dim * sizeof(float));
    if (!m5_gpu::has_bytes(out, min_out) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const float *gw = (const float *)m5_gpu::weight_ptr(model_map, model_size, g_offset, (uint64_t)dim * sizeof(float));
    const float *bw = (const float *)m5_gpu::weight_ptr(model_map, model_size, b_offset, (uint64_t)dim * sizeof(float));
    if (!gw || !bw) return 0;
    m5_gpu::layernorm_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, gw, bw, n_tokens, dim,
        use_dpos ? 0u : dst_row_offset, use_dpos ? m5_gpu::g_m5_d_pos0 : NULL, eps);
    return m5_gpu::ok_launch("Mistral 5 layernorm");
}

extern "C" int ds4_gpu_m5_sqrelu_tensor(ds4_gpu_tensor *x, uint32_t count, float clamp_scale) {
    if (!count) return 1;
    if (!m5_gpu::has_bytes(x, (uint64_t)count * sizeof(float))) return 0;
    m5_gpu::sqrelu_kernel<<<(count + 255u) / 256u, 256, 0, cuda_decode_stream()>>>(
        (float *)x->ptr, count, clamp_scale);
    return m5_gpu::ok_launch("Mistral 5 sqrelu");
}

/* Snapshot slots written by a verify pass of n_tokens: tokens [0, snap_steps) (never the last). */
static uint32_t m5_snap_rows(uint32_t n_tokens) {
    uint32_t s = m5_gpu::g_m5_snap_steps ? m5_gpu::g_m5_snap_steps : 1u;
    if (n_tokens > 1u && s > n_tokens - 1u) s = n_tokens - 1u;
    return s;
}

extern "C" void ds4_gpu_m5_set_verify_mode(int exact, uint32_t snap_steps) {
    m5_gpu::g_m5_exact = exact ? 1 : 0;
    g_m5_exact_cuda = m5_gpu::g_m5_exact;
    m5_gpu::g_m5_snap_steps = snap_steps ? snap_steps : 1u;
}

extern "C" int ds4_gpu_m5_conv1d_silu_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *hist, ds4_gpu_tensor *hist_snap_t0,
        const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t cw_offset,
        uint32_t n_tokens, uint32_t channels, uint32_t conv_k) {
    if (!n_tokens || !channels || !conv_k || conv_k > 8u) return 0;
    const uint32_t ht = conv_k > 1u ? conv_k - 1u : 1u;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * channels * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * channels * sizeof(float)) ||
        !m5_gpu::has_bytes(hist, (uint64_t)ht * channels * sizeof(float)) ||
        (hist_snap_t0 && !m5_gpu::has_bytes(hist_snap_t0, (uint64_t)m5_snap_rows(n_tokens) * ht * channels * sizeof(float)))) return 0;
    const float *cw = (const float *)m5_gpu::weight_ptr(model_map, model_size, cw_offset, (uint64_t)channels * conv_k * sizeof(float));
    if (!cw) return 0;
    if (n_tokens > 8u && !hist_snap_t0) {
        const cudaStream_t stream = cuda_decode_stream();
        dim3 grid((channels + 255u) / 256u, (n_tokens + 7u) / 8u);
        m5_gpu::conv1d_silu_prefill_kernel<<<grid, 256, 0, stream>>>(
            (float *)out->ptr, (const float *)hist->ptr, (const float *)x->ptr, cw,
            n_tokens, channels, conv_k);
        m5_gpu::conv1d_hist_update_kernel<<<(channels + 255u) / 256u, 256, 0, stream>>>(
            (float *)hist->ptr, (const float *)x->ptr, n_tokens, channels, conv_k);
        return m5_gpu::ok_launch("Mistral 5 conv1d_silu_prefill");
    }
    m5_gpu::conv1d_silu_kernel<<<(channels + 255u) / 256u, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (float *)hist->ptr,
        hist_snap_t0 ? (float *)hist_snap_t0->ptr : NULL,
        (const float *)x->ptr, cw, n_tokens, channels, conv_k, m5_snap_rows(n_tokens));
    return m5_gpu::ok_launch("Mistral 5 conv1d_silu");
}

extern "C" int ds4_gpu_m5_conv1d_silu_qkv_tensor(
        ds4_gpu_tensor *out_q, ds4_gpu_tensor *hist_q, ds4_gpu_tensor *snap_q, const ds4_gpu_tensor *x_q, uint64_t cw_q_off, uint32_t Cq,
        ds4_gpu_tensor *out_k, ds4_gpu_tensor *hist_k, ds4_gpu_tensor *snap_k, const ds4_gpu_tensor *x_k, uint64_t cw_k_off, uint32_t Ck,
        ds4_gpu_tensor *out_v, ds4_gpu_tensor *hist_v, ds4_gpu_tensor *snap_v, const ds4_gpu_tensor *x_v, uint64_t cw_v_off, uint32_t Cv,
        const void *model_map, uint64_t model_size, uint32_t n_tokens, uint32_t conv_k) {
    if (!n_tokens || n_tokens > 8u || !Cq || !Ck || !Cv || !conv_k || conv_k > 8u) return 0;
    const float *cw_q = (const float *)m5_gpu::weight_ptr(model_map, model_size, cw_q_off, (uint64_t)Cq * conv_k * sizeof(float));
    const float *cw_k = (const float *)m5_gpu::weight_ptr(model_map, model_size, cw_k_off, (uint64_t)Ck * conv_k * sizeof(float));
    const float *cw_v = (const float *)m5_gpu::weight_ptr(model_map, model_size, cw_v_off, (uint64_t)Cv * conv_k * sizeof(float));
    if (!cw_q || !cw_k || !cw_v) return 0;
    const uint32_t total_c = Cq + Ck + Cv;
    m5_gpu::conv1d_silu_qkv_kernel<<<(total_c + 255u) / 256u, 256, 0, cuda_decode_stream()>>>(
        (float *)out_q->ptr, (float *)hist_q->ptr, snap_q ? (float *)snap_q->ptr : NULL, (const float *)x_q->ptr, cw_q, Cq,
        (float *)out_k->ptr, (float *)hist_k->ptr, snap_k ? (float *)snap_k->ptr : NULL, (const float *)x_k->ptr, cw_k, Ck,
        (float *)out_v->ptr, (float *)hist_v->ptr, snap_v ? (float *)snap_v->ptr : NULL, (const float *)x_v->ptr, cw_v, Cv,
        n_tokens, conv_k, m5_snap_rows(n_tokens));
    return m5_gpu::ok_launch("Mistral 5 conv1d_silu_qkv");
}

extern "C" int ds4_gpu_m5_gdp_scan_tensor(
        ds4_gpu_tensor *o_out, ds4_gpu_tensor *S_buf, ds4_gpu_tensor *S_snap_t0,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *dec_raw, const ds4_gpu_tensor *beta_raw,
        const void *model_map, uint64_t model_size, uint64_t a_log_offset, uint64_t dt_bias_offset,
        uint32_t n_tokens, uint32_t qk_heads, uint32_t v_heads,
        uint32_t qk_head_dim, uint32_t v_head_dim, uint32_t num_householder,
        float decay_lower_bound) {
    if (!n_tokens || !qk_heads || !v_heads || !qk_head_dim || !v_head_dim || qk_head_dim > 128u || v_head_dim > 256u) return 0;
    const float *al = (const float *)m5_gpu::weight_ptr(model_map, model_size, a_log_offset, (uint64_t)v_heads * sizeof(float));
    const float *db = (const float *)m5_gpu::weight_ptr(model_map, model_size, dt_bias_offset, (uint64_t)v_heads * sizeof(float));
    if (!al || !db) return 0;
    if (!m5_gpu::has_bytes(o_out, (uint64_t)n_tokens * v_heads * v_head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(S_buf, (uint64_t)v_heads * qk_head_dim * v_head_dim * sizeof(float)) ||
        (S_snap_t0 && !m5_gpu::has_bytes(S_snap_t0, (uint64_t)m5_snap_rows(n_tokens) * v_heads * qk_head_dim * v_head_dim * sizeof(float)))) return 0;
    static int gdp_old = -1;
    if (gdp_old < 0) gdp_old = getenv("DS4_M5_GDP_OLD") != NULL;
    static int gdp_warp_off = -1;
    if (gdp_warp_off < 0) gdp_warp_off = getenv("DS4_M5_NO_GDP_WARP") != NULL;
    static int gdp_wy_tf32_on = -1;
    if (gdp_wy_tf32_on < 0) gdp_wy_tf32_on = getenv("DS4_M5_GDP_WY_TF32") != NULL;
    static uint32_t gdp_wy_tmin = 0;
    if (gdp_wy_tmin == 0) {
        const char *te = getenv("DS4_M5_GDP_WY_TMIN");
        int v = (te && atoi(te) >= 16) ? atoi(te) : 64;
        gdp_wy_tmin = (uint32_t)v;
    }

#if !defined(__HIP_PLATFORM_AMD__)
    /* P2 opt-in (DS4_M5_GDP_WY_TF32=1): 2-kernel Fused TF32 Tensor-Core Chunkwise Parallel WY.
     * Kept disabled by default: 10-bit TF32 mantissa fails quality gate vs Ref A on hold-out
     * (top1 92.2% vs 92.7%, KLD 0.0378 vs 0.0372) and degrades 32K needle retrieval (pw=0). */
    if (!gdp_old && gdp_wy_tf32_on && !S_snap_t0 &&
        n_tokens >= gdp_wy_tmin && qk_head_dim == 128u && (v_head_dim % 16u) == 0u && v_head_dim <= 128u &&
        num_householder >= 1u && num_householder <= 3u) {
        const cudaStream_t stream = cuda_decode_stream();
        const uint32_t B = 16u;
        const uint32_t N = B * num_householder;
        const uint32_t H = v_heads;
        const uint32_t VD = v_head_dim;
        const uint32_t n_chunks = n_tokens / B;
        auto align128 = [](size_t n) -> size_t { return (n + 127u) & ~(size_t)127u; };
        const size_t f_per_ch =
            align128((size_t)H * N * 128u) * 2u +
            align128((size_t)H * N * VD) +
            align128((size_t)H * B * 128u) +
            align128((size_t)H * B * N) +
            align128((size_t)H);
        const size_t bytes_per_chunk = f_per_ch * sizeof(float);
        uint32_t max_c = (uint32_t)((56u * 1024u * 1024u) / (bytes_per_chunk ? bytes_per_chunk : 1u));
        if (max_c < 1u) max_c = 1u;
        if (max_c > 32u) max_c = 32u;
        if (max_c > n_chunks) max_c = n_chunks;

        const size_t ws_bytes = (size_t)max_c * bytes_per_chunk + 4096u;
        float *ws = m5_gpu::mmq_down_scratch(ws_bytes, stream);
        if (ws) {
            static bool wy_smem_set = false;
            const size_t s1_smem = (6144u + 2048u + 2304u + 768u + 64u) * sizeof(float);
            const size_t s2_smem = (6144u + 2048u + 2048u + 768u + 768u + 256u) * sizeof(float);
            if (!wy_smem_set) {
                (void)cudaFuncSetAttribute(m5_gpu::gdp_wy16_stage1_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s1_smem);
                (void)cudaFuncSetAttribute(m5_gpu::gdp_wy16_stage2_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s2_smem);
                wy_smem_set = true;
            }
            for (uint32_t c0 = 0; c0 < n_chunks; c0 += max_c) {
                const uint32_t C_sub = (c0 + max_c <= n_chunks) ? max_c : (n_chunks - c0);
                const uint32_t H_C = C_sub * H;
                const uint32_t t_base = c0 * B;
                size_t off = 0;
                float *W_buf  = ws + off; off += align128((size_t)H_C * N * 128u);
                float *Kd_buf = ws + off; off += align128((size_t)H_C * N * 128u);
                float *U_buf  = ws + off; off += align128((size_t)H_C * N * VD);
                float *Qd_buf = ws + off; off += align128((size_t)H_C * B * 128u);
                float *M_buf  = ws + off; off += align128((size_t)H_C * B * N);
                float *G_end  = ws + off;

                m5_gpu::gdp_wy16_stage1_kernel<<<dim3(H, C_sub), 128, s1_smem, stream>>>(
                    W_buf, Kd_buf, U_buf, Qd_buf, M_buf, G_end,
                    (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr,
                    (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
                    t_base, qk_heads, H, VD, num_householder, decay_lower_bound);

                m5_gpu::gdp_wy16_stage2_kernel<<<dim3(H, VD / 16u), 128, s2_smem, stream>>>(
                    (float *)o_out->ptr, (float *)S_buf->ptr,
                    W_buf, Kd_buf, U_buf, Qd_buf, M_buf, G_end,
                    t_base, C_sub, H, VD, num_householder);
            }
            const uint32_t t_done = n_chunks * B;
            const uint32_t t_rem = n_tokens - t_done;
            if (t_rem > 0u) {
                const uint64_t qk_dim = (uint64_t)qk_heads * 128u;
                const uint64_t v_dim  = (uint64_t)H * VD;
                dim3 grid(H, VD / 4u);
                dim3 blk(32u, 4u);
                m5_gpu::gdp_scan_warp_kernel<<<grid, blk, 0, stream>>>(
                    (float *)o_out->ptr + (uint64_t)t_done * v_dim,
                    (float *)S_buf->ptr, NULL,
                    (const float *)q->ptr + (uint64_t)t_done * qk_dim,
                    (const float *)k->ptr + (uint64_t)t_done * num_householder * qk_dim,
                    (const float *)v->ptr + (uint64_t)t_done * num_householder * v_dim,
                    (const float *)dec_raw->ptr + (uint64_t)t_done * H,
                    (const float *)beta_raw->ptr + (uint64_t)t_done * num_householder * H,
                    al, db, t_rem, qk_heads, H, VD, num_householder, decay_lower_bound, 0u);
            }
            return m5_gpu::ok_launch("Mistral 5 gdp_wy16");
        }
    }
#endif
    /* Warp-per-column scan wins big on prefill (zero __syncthreads over T tokens);
     * coalesced fast128 stays faster on T<=8 decode/verify where S_buf IO dominates. */
    if (!gdp_old && !gdp_warp_off && n_tokens > 8u && qk_head_dim == 128u && (v_head_dim % 4u) == 0u) {
        dim3 grid(v_heads, v_head_dim / 4u);
        dim3 blk(32u, 4u);
        m5_gpu::gdp_scan_warp_kernel<<<grid, blk, 0, cuda_decode_stream()>>>(
            (float *)o_out->ptr, (float *)S_buf->ptr,
            S_snap_t0 ? (float *)S_snap_t0->ptr : NULL,
            (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr,
            (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
            n_tokens, qk_heads, v_heads, v_head_dim, num_householder, decay_lower_bound,
            m5_snap_rows(n_tokens));
        return m5_gpu::ok_launch("Mistral 5 gdp_scan_warp");
    }
    if (!gdp_old && qk_head_dim == 128u && (v_head_dim % 16u) == 0u) {
        dim3 grid(v_heads, v_head_dim / 16u);
        dim3 blk(16u, 8u);
        m5_gpu::gdp_scan_fast128_kernel<<<grid, blk, 0, cuda_decode_stream()>>>(
            (float *)o_out->ptr, (float *)S_buf->ptr,
            S_snap_t0 ? (float *)S_snap_t0->ptr : NULL,
            (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr,
            (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
            n_tokens, qk_heads, v_heads, v_head_dim, num_householder, decay_lower_bound,
            m5_snap_rows(n_tokens));
        return m5_gpu::ok_launch("Mistral 5 gdp_scan_fast128");
    }
    m5_gpu::gdp_scan_kernel<<<v_heads, v_head_dim, 0, cuda_decode_stream()>>>(
        (float *)o_out->ptr, (float *)S_buf->ptr,
        S_snap_t0 ? (float *)S_snap_t0->ptr : NULL,
        (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr,
        (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
        n_tokens, qk_heads, v_heads, qk_head_dim, v_head_dim, num_householder, decay_lower_bound,
        m5_snap_rows(n_tokens));
    return m5_gpu::ok_launch("Mistral 5 gdp_scan");
}

extern "C" int ds4_gpu_m5_gdp_gated_rms_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *o, const ds4_gpu_tensor *gate,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t n_groups, uint32_t group_size, float eps) {
    if (!n_tokens || !n_groups || !group_size) return 0;
    const uint64_t total = (uint64_t)n_groups * group_size;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * total * sizeof(float)) ||
        !m5_gpu::has_bytes(o, (uint64_t)n_tokens * total * sizeof(float)) ||
        !m5_gpu::has_bytes(gate, (uint64_t)n_tokens * total * sizeof(float))) return 0;
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, total * sizeof(float));
    if (!nw) return 0;
    const dim3 grid(n_groups, n_tokens);
    m5_gpu::gdp_gated_rms_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)o->ptr, (const float *)gate->ptr, nw,
        n_tokens, n_groups, group_size, eps);
    return m5_gpu::ok_launch("Mistral 5 gdp_gated_rms");
}

extern "C" void ds4_gpu_m5_set_kv_mode(int kv_mode, int idx_fp8) {
    m5_gpu::g_m5_kv_mode = kv_mode;
    m5_gpu::g_m5_idx_fp8 = (idx_fp8 >= 0 && idx_fp8 <= 2) ? idx_fp8 : 0;
}

extern "C" int ds4_gpu_m5_kv_store_tensor(
        ds4_gpu_tensor *kv_k, ds4_gpu_tensor *kv_v,
        const ds4_gpu_tensor *k_in, const ds4_gpu_tensor *v_in,
        uint32_t n_tokens, uint32_t kv_dim, uint32_t pos0) {
    if (!n_tokens || !kv_dim) return 0;
    const bool q8 = m5_gpu::m5_kv_q8();
    const bool fp8 = m5_gpu::m5_kv_fp8() || q8;
    /* FP8 / INT8 rows: kv_dim bytes + one FP32 scale per 256-wide head */
    const uint32_t n_kv = (kv_dim + 255u) / 256u;
    const uint64_t row_bytes = fp8 ? (uint64_t)kv_dim + 4u * n_kv
                                   : (uint64_t)kv_dim * (m5_gpu::m5_kv_f16() ? 2u : 4u);
    if (!m5_gpu::has_bytes(kv_k, (uint64_t)(pos0 + n_tokens) * row_bytes) ||
        !m5_gpu::has_bytes(kv_v, (uint64_t)(pos0 + n_tokens) * row_bytes) ||
        !m5_gpu::has_bytes(k_in, (uint64_t)n_tokens * kv_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(v_in, (uint64_t)n_tokens * kv_dim * sizeof(float))) return 0;
    if (fp8) {
        if (kv_dim != n_kv * 256u) return 0;
        const dim3 g8(n_kv, n_tokens, 2u);
        if (q8)
            m5_gpu::kv_store_fp8_kernel<true><<<g8, 256, 0, cuda_decode_stream()>>>(
                (uint8_t *)kv_k->ptr, (uint8_t *)kv_v->ptr, (const float *)k_in->ptr, (const float *)v_in->ptr,
                n_tokens, n_kv, 256u, pos0, m5_gpu::g_m5_d_pos0);
        else
            m5_gpu::kv_store_fp8_kernel<false><<<g8, 256, 0, cuda_decode_stream()>>>(
                (uint8_t *)kv_k->ptr, (uint8_t *)kv_v->ptr, (const float *)k_in->ptr, (const float *)v_in->ptr,
                n_tokens, n_kv, 256u, pos0, m5_gpu::g_m5_d_pos0);
        return m5_gpu::ok_launch("Mistral 5 kv_store_fp8");
    }
    const dim3 grid((kv_dim + 255u) / 256u, n_tokens);
    if (m5_gpu::m5_kv_f16()) {
        m5_gpu::kv_store_f16_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
            (__half *)kv_k->ptr, (__half *)kv_v->ptr, (const float *)k_in->ptr, (const float *)v_in->ptr,
            n_tokens, kv_dim, pos0, m5_gpu::g_m5_d_pos0);
        return m5_gpu::ok_launch("Mistral 5 kv_store_f16");
    }
    m5_gpu::kv_store_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
        (float *)kv_k->ptr, (float *)kv_v->ptr, (const float *)k_in->ptr, (const float *)v_in->ptr,
        n_tokens, kv_dim, pos0, m5_gpu::g_m5_d_pos0);
    return m5_gpu::ok_launch("Mistral 5 kv_store");
}

/* DSA indexer-key store: LayerNorm(+bias) into row pos0.. of idx_k, as FP32 rows
 * or (fp8_indexer) FP8 rows of dim + 4 bytes. dst_row_offset == UINT32_MAX means
 * "use the decode-graph device position", as for ds4_gpu_m5_layernorm_tensor. */
extern "C" int ds4_gpu_m5_layernorm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t g_offset, uint64_t b_offset,
        uint32_t n_tokens, uint32_t dim, uint32_t dst_row_offset, float eps);
extern "C" int ds4_gpu_m5_idx_key_store_tensor(
        ds4_gpu_tensor *idx_k, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t g_offset, uint64_t b_offset,
        uint32_t n_tokens, uint32_t dim, uint32_t dst_row_offset, float eps) {
    if (!m5_gpu::g_m5_idx_fp8)
        return ds4_gpu_m5_layernorm_tensor(idx_k, x, model_map, model_size, g_offset, b_offset,
                                           n_tokens, dim, dst_row_offset, eps);
    if (!n_tokens || !dim || dim > 256u) return 0;
    const bool use_dpos = (dst_row_offset == UINT32_MAX && m5_gpu::g_m5_d_pos0 != NULL);
    const uint64_t row = (uint64_t)dim + 4u;
    const uint64_t min_out = use_dpos ? (uint64_t)n_tokens * row : (uint64_t)(dst_row_offset + n_tokens) * row;
    if (!m5_gpu::has_bytes(idx_k, min_out) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const float *gw = (const float *)m5_gpu::weight_ptr(model_map, model_size, g_offset, (uint64_t)dim * sizeof(float));
    const float *bw = (const float *)m5_gpu::weight_ptr(model_map, model_size, b_offset, (uint64_t)dim * sizeof(float));
    if (!gw || !bw) return 0;
    if (m5_gpu::g_m5_idx_fp8 == 2)
        m5_gpu::layernorm_fp8_kernel<true><<<n_tokens, 256, 0, cuda_decode_stream()>>>(
            (uint8_t *)idx_k->ptr, (const float *)x->ptr, gw, bw, n_tokens, dim,
            use_dpos ? 0u : dst_row_offset, use_dpos ? m5_gpu::g_m5_d_pos0 : NULL, eps);
    else
        m5_gpu::layernorm_fp8_kernel<false><<<n_tokens, 256, 0, cuda_decode_stream()>>>(
            (uint8_t *)idx_k->ptr, (const float *)x->ptr, gw, bw, n_tokens, dim,
            use_dpos ? 0u : dst_row_offset, use_dpos ? m5_gpu::g_m5_d_pos0 : NULL, eps);
    return m5_gpu::ok_launch("Mistral 5 layernorm_fp8");
}

extern "C" int ds4_gpu_m5_dsa_select_tensor(
        ds4_gpu_tensor *sel, ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *qi, const ds4_gpu_tensor *wi, const ds4_gpu_tensor *idx_k,
        uint32_t n_tokens, uint32_t pos0, uint32_t idx_heads, uint32_t idx_head_dim, uint32_t top_k) {
    if (!n_tokens || !idx_heads || !idx_head_dim || !top_k) return 0;
    const uint32_t max_seq = pos0 + n_tokens;
    if (!m5_gpu::has_bytes(sel, (uint64_t)n_tokens * top_k * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(qi, (uint64_t)n_tokens * idx_heads * idx_head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(wi, (uint64_t)n_tokens * idx_heads * sizeof(float)) ||
        !m5_gpu::has_bytes(idx_k, (uint64_t)max_seq * (m5_gpu::g_m5_idx_fp8 ? (uint64_t)idx_head_dim + 4u
                                                                             : (uint64_t)idx_head_dim * sizeof(float)))) return 0;
    const bool ifp8 = m5_gpu::g_m5_idx_fp8 != 0;
    const int im = m5_gpu::g_m5_idx_fp8;
    if (ifp8 && (idx_heads != 4u || idx_head_dim != 128u)) return 0; /* FP8 keys: tiled kernels only */
    /* Process tokens in sub-chunks so that sub * max_seq floats fit the scores buffer. */
    const uint64_t cap_f = scores->bytes / sizeof(float);
    uint32_t sub = (uint32_t)(cap_f / max_seq);
    if (sub == 0) return 0;
    if (sub > n_tokens) sub = n_tokens;
    if (m5_gpu::g_m5_d_pos0 && sub < n_tokens) return 0; /* graph mode is single-token */
    static int dsa_old = -1;
    if (dsa_old < 0) dsa_old = getenv("DS4_M5_DSA_OLD") != NULL;
    for (uint32_t t0 = 0; t0 < n_tokens; t0 += sub) {
        const uint32_t nt = (n_tokens - t0) < sub ? (n_tokens - t0) : sub;
        const uint32_t p0 = pos0 + t0;
        const uint32_t stride = (uint32_t)(cap_f / nt);
        const float *qi_p = (const float *)qi->ptr + (uint64_t)t0 * idx_heads * idx_head_dim;
        const float *wi_p = (const float *)wi->ptr + (uint64_t)t0 * idx_heads;
        int32_t *sel_p = (int32_t *)sel->ptr + (uint64_t)t0 * top_k;
        const uint32_t span = m5_gpu::g_m5_d_pos0 ? stride : (p0 + nt);
        if ((!dsa_old || ifp8) && idx_heads == 4u && idx_head_dim == 128u && nt >= 4u && !m5_gpu::g_m5_exact) {
            uint32_t tb = (span + M5_DSA_TK - 1u) / M5_DSA_TK;
            if (tb > 1024u) tb = 1024u;
            const dim3 g8(tb ? tb : 1u, (nt + M5_DSA_TT - 1u) / M5_DSA_TT);
            if (im == 2)
                m5_gpu::dsa_scores_tiled8_kernel<2><<<g8, 256, 0, cuda_decode_stream()>>>(
                    (float *)scores->ptr, qi_p, wi_p, idx_k->ptr, nt, p0, m5_gpu::g_m5_d_pos0, top_k, stride);
            else if (im == 1)
                m5_gpu::dsa_scores_tiled8_kernel<1><<<g8, 256, 0, cuda_decode_stream()>>>(
                    (float *)scores->ptr, qi_p, wi_p, idx_k->ptr, nt, p0, m5_gpu::g_m5_d_pos0, top_k, stride);
            else
                m5_gpu::dsa_scores_tiled8_kernel<0><<<g8, 256, 0, cuda_decode_stream()>>>(
                    (float *)scores->ptr, qi_p, wi_p, idx_k->ptr, nt, p0, m5_gpu::g_m5_d_pos0, top_k, stride);
        } else if ((!dsa_old || ifp8) && idx_heads == 4u && idx_head_dim == 128u) {
            static int dsa_multi_off = -1;
            if (dsa_multi_off < 0) dsa_multi_off = getenv("DS4_M5_NO_DSA_MULTI") != NULL;
            if (!dsa_multi_off && nt >= 1u && nt <= 4u) {
                uint32_t tb = (span + M5_DSA_TK - 1u) / M5_DSA_TK;
                if (tb > 256u) tb = 256u;
                if (tb == 0u) tb = 1u;
                const cudaStream_t st = cuda_decode_stream();
#define M5_LAUNCH_DSA_MULTI(IMV) do { \
                    switch (nt) { \
                    case 1u: m5_gpu::dsa_scores_dec_multi_kernel<IMV, 1><<<tb, 256, 0, st>>>((float *)scores->ptr, qi_p, wi_p, idx_k->ptr, p0, m5_gpu::g_m5_d_pos0, top_k, stride); break; \
                    case 2u: m5_gpu::dsa_scores_dec_multi_kernel<IMV, 2><<<tb, 256, 0, st>>>((float *)scores->ptr, qi_p, wi_p, idx_k->ptr, p0, m5_gpu::g_m5_d_pos0, top_k, stride); break; \
                    case 3u: m5_gpu::dsa_scores_dec_multi_kernel<IMV, 3><<<tb, 256, 0, st>>>((float *)scores->ptr, qi_p, wi_p, idx_k->ptr, p0, m5_gpu::g_m5_d_pos0, top_k, stride); break; \
                    case 4u: m5_gpu::dsa_scores_dec_multi_kernel<IMV, 4><<<tb, 256, 0, st>>>((float *)scores->ptr, qi_p, wi_p, idx_k->ptr, p0, m5_gpu::g_m5_d_pos0, top_k, stride); break; \
                    } \
                } while (0)
                if (im == 2) M5_LAUNCH_DSA_MULTI(2);
                else if (im == 1) M5_LAUNCH_DSA_MULTI(1);
                else M5_LAUNCH_DSA_MULTI(0);
#undef M5_LAUNCH_DSA_MULTI
            } else {
                uint32_t tb = (span + M5_DSA_TK - 1u) / M5_DSA_TK;
                if (tb > 1024u) tb = 1024u;
                const dim3 g2(tb ? tb : 1u, nt);
                if (im == 2)
                    m5_gpu::dsa_scores_tiled_kernel<2><<<g2, 256, 0, cuda_decode_stream()>>>(
                        (float *)scores->ptr, qi_p, wi_p, idx_k->ptr, nt, p0, m5_gpu::g_m5_d_pos0, idx_head_dim, top_k, stride);
                else if (im == 1)
                    m5_gpu::dsa_scores_tiled_kernel<1><<<g2, 256, 0, cuda_decode_stream()>>>(
                        (float *)scores->ptr, qi_p, wi_p, idx_k->ptr, nt, p0, m5_gpu::g_m5_d_pos0, idx_head_dim, top_k, stride);
                else
                    m5_gpu::dsa_scores_tiled_kernel<0><<<g2, 256, 0, cuda_decode_stream()>>>(
                        (float *)scores->ptr, qi_p, wi_p, idx_k->ptr, nt, p0, m5_gpu::g_m5_d_pos0, idx_head_dim, top_k, stride);
            }
        } else {
            const uint32_t bx = ((span + 255u) / 256u) < 64u ? ((span + 255u) / 256u) : 64u;
            const dim3 grid(bx ? bx : 1u, nt);
            m5_gpu::dsa_scores_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
                (float *)scores->ptr, qi_p, wi_p, (const float *)idx_k->ptr,
                nt, p0, m5_gpu::g_m5_d_pos0, idx_heads, idx_head_dim, top_k, stride);
        }
        if (!m5_gpu::ok_launch("Mistral 5 dsa_scores")) return 0;
        static int topk_old = -1;
        if (topk_old < 0) topk_old = getenv("DS4_M5_TOPK_OLD") != NULL;
        if (top_k > 64u && !topk_old)
            m5_gpu::dsa_topk_big_kernel<<<nt, 1024, 0, cuda_decode_stream()>>>(
                sel_p, (const float *)scores->ptr, nt, p0, m5_gpu::g_m5_d_pos0, top_k, stride);
        else
        m5_gpu::dsa_topk_kernel<<<nt, 256, 0, cuda_decode_stream()>>>(
            sel_p, (float *)scores->ptr, nt, p0, m5_gpu::g_m5_d_pos0, top_k, stride);
        if (!m5_gpu::ok_launch("Mistral 5 dsa_topk")) return 0;
    }
    return 1;
}

extern "C" int ds4_gpu_m5_attn_nope_mqa_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv_k, const ds4_gpu_tensor *kv_v, const ds4_gpu_tensor *sel,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    if (!n_tokens || !n_heads || !n_kv_heads || !head_dim || head_dim > 256u) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(q, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float))) return 0;
    const dim3 grid(n_heads, n_tokens);
    static int use_old = -1;
    if (use_old < 0) use_old = getenv("DS4_M5_ATTN_OLD") != NULL;
    static int dec_off = -1;
    if (dec_off < 0) dec_off = getenv("DS4_M5_ATTN_DEC_OLD") != NULL;
    static float *dec_scr = NULL;
    static int32_t *dec_pos = NULL;
    static float *dec_tc_part_o = NULL;
    static float *dec_tc_part_ml = NULL;
    static int dec_tc_off = -1;
    if (dec_tc_off < 0) dec_tc_off = getenv("DS4_M5_NO_ATTN_DEC_TC") != NULL;
    const bool q8 = m5_gpu::m5_kv_q8();
    const bool fp8 = m5_gpu::m5_kv_fp8() || q8;
    if (fp8 && (head_dim != 256u || (n_heads % n_kv_heads) != 0)) return 0;
#if !defined(__HIP_PLATFORM_AMD__)
    /* Eagerly allocate the 2 MiB Split-K TC partial buffer before any decode graph capture */
    if (!dec_tc_off && !dec_tc_part_o && head_dim == 256u && n_heads == 16u && n_kv_heads == 1u) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cuda_decode_stream(), &cs) == cudaSuccess &&
            cs == cudaStreamCaptureStatusNone) {
            if (cudaMalloc((void **)&dec_tc_part_o, (size_t)4u * M5_ATTN_DEC_SPLIT * 16u * 256u * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void **)&dec_tc_part_ml, (size_t)4u * M5_ATTN_DEC_SPLIT * 16u * 2u * sizeof(float)) != cudaSuccess) {
                (void)cudaGetLastError();
                if (dec_tc_part_o) { (void)cudaFree(dec_tc_part_o); dec_tc_part_o = NULL; }
                if (dec_tc_part_ml) { (void)cudaFree(dec_tc_part_ml); dec_tc_part_ml = NULL; }
                dec_tc_off = 1;
            }
        }
    }
    if (!dec_tc_off && !use_old && !dec_off && dec_tc_part_o && dec_tc_part_ml &&
        n_tokens <= 4u && n_heads == 16u && n_kv_heads == 1u && head_dim == 256u &&
        (sel != NULL || dsa_top_k == 0u)) {
        const dim3 gs(M5_ATTN_DEC_SPLIT, n_tokens);
        const dim3 gr(16u, n_tokens);
        const cudaStream_t st = cuda_decode_stream();
        if (q8) {
            m5_gpu::attn_mqa_dec_splitk_tc_kernel<int8_t><<<gs, 128, 0, st>>>(
                dec_tc_part_o, dec_tc_part_ml, (const float *)q->ptr,
                (const int8_t *)kv_k->ptr, (const int8_t *)kv_v->ptr,
                sel ? (const int32_t *)sel->ptr : NULL, n_tokens, pos0, m5_gpu::g_m5_d_pos0, dsa_top_k);
        } else if (fp8) {
            m5_gpu::attn_mqa_dec_splitk_tc_kernel<uint8_t><<<gs, 128, 0, st>>>(
                dec_tc_part_o, dec_tc_part_ml, (const float *)q->ptr,
                (const uint8_t *)kv_k->ptr, (const uint8_t *)kv_v->ptr,
                sel ? (const int32_t *)sel->ptr : NULL, n_tokens, pos0, m5_gpu::g_m5_d_pos0, dsa_top_k);
        } else if (m5_gpu::m5_kv_f16()) {
            m5_gpu::attn_mqa_dec_splitk_tc_kernel<__half><<<gs, 128, 0, st>>>(
                dec_tc_part_o, dec_tc_part_ml, (const float *)q->ptr,
                (const __half *)kv_k->ptr, (const __half *)kv_v->ptr,
                sel ? (const int32_t *)sel->ptr : NULL, n_tokens, pos0, m5_gpu::g_m5_d_pos0, dsa_top_k);
        } else {
            m5_gpu::attn_mqa_dec_splitk_tc_kernel<float><<<gs, 128, 0, st>>>(
                dec_tc_part_o, dec_tc_part_ml, (const float *)q->ptr,
                (const float *)kv_k->ptr, (const float *)kv_v->ptr,
                sel ? (const int32_t *)sel->ptr : NULL, n_tokens, pos0, m5_gpu::g_m5_d_pos0, dsa_top_k);
        }
        m5_gpu::attn_mqa_dec_reduce_kernel<<<gr, 256, 0, st>>>(
            (float *)out->ptr, dec_tc_part_o, dec_tc_part_ml, n_tokens);
        return m5_gpu::ok_launch("Mistral 5 attn_mqa_dec_tc");
    }
#endif
    /* v2 scratch holds 2 * M5_ATTN_DEC_MAX floats per (token, head): T <= 2 only. */
    static int dec_v2_env = -1;
    if (dec_v2_env < 0) dec_v2_env = getenv("DS4_M5_ATTN_DEC_V2") != NULL;
    const uint32_t dec_max_t = (m5_gpu::g_m5_exact && (!dec_v2_env || fp8)) ? 4u : 2u;
    if ((!use_old || fp8) && !dec_off && sel && n_tokens <= dec_max_t && head_dim == 256u &&
        dsa_top_k <= M5_ATTN_DEC_MAX && n_heads <= 64u && (n_heads % n_kv_heads) == 0) {
        if (!dec_scr) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cuda_decode_stream(), &cs) == cudaSuccess &&
                cs == cudaStreamCaptureStatusNone) {
                /* 4 tokens x 64 heads: T=2 decode/verify and the exact T<=4 MTP verify pass. */
                if (cudaMalloc((void **)&dec_scr, (size_t)4u * 64u * M5_ATTN_DEC_MAX * sizeof(float)) != cudaSuccess ||
                    cudaMalloc((void **)&dec_pos, (size_t)4u * 64u * M5_ATTN_DEC_MAX * sizeof(int32_t)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    dec_off = 1;
                }
            }
        }
        if (dec_scr && dec_pos) {
            const int f16 = m5_gpu::m5_kv_f16() ? 1 : 0;
            static int dec_v2 = -1;
            if (dec_v2 < 0) dec_v2 = getenv("DS4_M5_ATTN_DEC_V2") != NULL;
            const dim3 g2(n_heads, n_tokens, head_dim / 32u);
            if (!dec_v2 || fp8) {
                const dim3 g1(n_heads, n_tokens, 8u);
                if (q8) {
                    m5_gpu::attn_dec_scores3_kernel<int8_t><<<g1, 256, 0, cuda_decode_stream()>>>(
                        dec_scr, dec_pos, (const float *)q->ptr, (const int8_t *)kv_k->ptr, (const int32_t *)sel->ptr,
                        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
                    m5_gpu::attn_dec_accum3_kernel<int8_t><<<g2, 32, 0, cuda_decode_stream()>>>(
                        (float *)out->ptr, dec_scr, dec_pos, (const int8_t *)kv_v->ptr,
                        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k, (const int32_t *)sel->ptr);
                    return m5_gpu::ok_launch("Mistral 5 attn_dec3_q8");
                }
                if (fp8) {
                    m5_gpu::attn_dec_scores3_kernel<uint8_t><<<g1, 256, 0, cuda_decode_stream()>>>(
                        dec_scr, dec_pos, (const float *)q->ptr, (const uint8_t *)kv_k->ptr, (const int32_t *)sel->ptr,
                        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
                    m5_gpu::attn_dec_accum3_kernel<uint8_t><<<g2, 32, 0, cuda_decode_stream()>>>(
                        (float *)out->ptr, dec_scr, dec_pos, (const uint8_t *)kv_v->ptr,
                        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k, (const int32_t *)sel->ptr);
                    return m5_gpu::ok_launch("Mistral 5 attn_dec3_fp8");
                }
                if (f16)
                    m5_gpu::attn_dec_scores3_kernel<__half><<<g1, 256, 0, cuda_decode_stream()>>>(
                        dec_scr, dec_pos, (const float *)q->ptr, (const __half *)kv_k->ptr, (const int32_t *)sel->ptr,
                        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
                else
                    m5_gpu::attn_dec_scores3_kernel<float><<<g1, 256, 0, cuda_decode_stream()>>>(
                        dec_scr, dec_pos, (const float *)q->ptr, (const float *)kv_k->ptr, (const int32_t *)sel->ptr,
                        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
                if (f16)
                    m5_gpu::attn_dec_accum3_kernel<__half><<<g2, 32, 0, cuda_decode_stream()>>>(
                        (float *)out->ptr, dec_scr, dec_pos, (const __half *)kv_v->ptr,
                        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k, (const int32_t *)sel->ptr);
                else
                    m5_gpu::attn_dec_accum3_kernel<float><<<g2, 32, 0, cuda_decode_stream()>>>(
                        (float *)out->ptr, dec_scr, dec_pos, (const float *)kv_v->ptr,
                        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k, (const int32_t *)sel->ptr);
                return m5_gpu::ok_launch("Mistral 5 attn_dec3");
            }
            m5_gpu::attn_dec_scores_kernel<<<grid, 1024, 0, cuda_decode_stream()>>>(
                dec_scr, dec_pos, (const float *)q->ptr, kv_k->ptr, f16, (const int32_t *)sel->ptr,
                n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
            if (f16)
                m5_gpu::attn_dec_accum_kernel<__half><<<g2, 32, 0, cuda_decode_stream()>>>(
                    (float *)out->ptr, dec_scr, dec_pos, (const __half *)kv_v->ptr,
                    n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k, (const int32_t *)sel->ptr);
            else
                m5_gpu::attn_dec_accum_kernel<float><<<g2, 32, 0, cuda_decode_stream()>>>(
                    (float *)out->ptr, dec_scr, dec_pos, (const float *)kv_v->ptr,
                    n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k, (const int32_t *)sel->ptr);
            return m5_gpu::ok_launch("Mistral 5 attn_dec");
        }
    }
#if !defined(__HIP_PLATFORM_AMD__)
    static int tc_off = -1;
    if (tc_off < 0) tc_off = getenv("DS4_M5_ATTN_TC_OFF") != NULL;
    if (!tc_off && !use_old && n_tokens > 4u && n_heads == 16u && n_kv_heads == 1u && head_dim == 256u) {
        if (q8) {
            m5_gpu::attn_mqa_prefill_tc_kernel<int8_t><<<n_tokens, 128, 0, cuda_decode_stream()>>>(
                (float *)out->ptr, (const float *)q->ptr, (const int8_t *)kv_k->ptr, (const int8_t *)kv_v->ptr,
                sel ? (const int32_t *)sel->ptr : NULL, n_tokens, pos0, m5_gpu::g_m5_d_pos0, dsa_top_k);
            return m5_gpu::ok_launch("Mistral 5 attn_mqa_tc_q8");
        }
        if (fp8) {
            m5_gpu::attn_mqa_prefill_tc_kernel<uint8_t><<<n_tokens, 128, 0, cuda_decode_stream()>>>(
                (float *)out->ptr, (const float *)q->ptr, (const uint8_t *)kv_k->ptr, (const uint8_t *)kv_v->ptr,
                sel ? (const int32_t *)sel->ptr : NULL, n_tokens, pos0, m5_gpu::g_m5_d_pos0, dsa_top_k);
            return m5_gpu::ok_launch("Mistral 5 attn_mqa_tc_fp8");
        }
        if (m5_gpu::m5_kv_f16()) {
            m5_gpu::attn_mqa_prefill_tc_kernel<__half><<<n_tokens, 128, 0, cuda_decode_stream()>>>(
                (float *)out->ptr, (const float *)q->ptr, (const __half *)kv_k->ptr, (const __half *)kv_v->ptr,
                sel ? (const int32_t *)sel->ptr : NULL, n_tokens, pos0, m5_gpu::g_m5_d_pos0, dsa_top_k);
            return m5_gpu::ok_launch("Mistral 5 attn_mqa_tc_f16");
        }
        m5_gpu::attn_mqa_prefill_tc_kernel<float><<<n_tokens, 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)q->ptr, (const float *)kv_k->ptr, (const float *)kv_v->ptr,
            sel ? (const int32_t *)sel->ptr : NULL, n_tokens, pos0, m5_gpu::g_m5_d_pos0, dsa_top_k);
        return m5_gpu::ok_launch("Mistral 5 attn_mqa_tc_f32");
    }
#endif
    if (q8) {
        m5_gpu::attn_mqa_fast_kernel<int8_t><<<grid, 256, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)q->ptr, (const int8_t *)kv_k->ptr, (const int8_t *)kv_v->ptr,
            sel ? (const int32_t *)sel->ptr : NULL,
            n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
        return m5_gpu::ok_launch("Mistral 5 attn_mqa_fast_q8");
    }
    if (fp8) {
        m5_gpu::attn_mqa_fast_kernel<uint8_t><<<grid, 256, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)q->ptr, (const uint8_t *)kv_k->ptr, (const uint8_t *)kv_v->ptr,
            sel ? (const int32_t *)sel->ptr : NULL,
            n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
        return m5_gpu::ok_launch("Mistral 5 attn_mqa_fast_fp8");
    }
    if (m5_gpu::m5_kv_f16()) {
        if (head_dim != 256u || (n_heads % n_kv_heads) != 0) return 0;
        m5_gpu::attn_mqa_fast_kernel<__half><<<grid, 256, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)q->ptr, (const __half *)kv_k->ptr, (const __half *)kv_v->ptr,
            sel ? (const int32_t *)sel->ptr : NULL,
            n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
        return m5_gpu::ok_launch("Mistral 5 attn_mqa_fast_f16");
    }
    if (!use_old && head_dim == 256u && (n_heads % n_kv_heads) == 0) {
        m5_gpu::attn_mqa_fast_kernel<float><<<grid, 256, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)q->ptr, (const float *)kv_k->ptr, (const float *)kv_v->ptr,
            sel ? (const int32_t *)sel->ptr : NULL,
            n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, dsa_top_k);
        return m5_gpu::ok_launch("Mistral 5 attn_mqa_fast");
    }
    m5_gpu::attn_nope_mqa_kernel<<<grid, head_dim, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)q->ptr, (const float *)kv_k->ptr, (const float *)kv_v->ptr,
        sel ? (const int32_t *)sel->ptr : NULL,
        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, head_dim, dsa_top_k);
    return m5_gpu::ok_launch("Mistral 5 attn_nope_mqa");
}

extern "C" int ds4_gpu_m5_moe_router_tensor(
        ds4_gpu_tensor *top_idx, ds4_gpu_tensor *top_w, const ds4_gpu_tensor *logits,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        bool bias_logit, float routed_scale) {
    if (!n_tokens || !n_experts || !top_k || top_k > 16u) return 0;
    if (!m5_gpu::has_bytes(top_idx, (uint64_t)n_tokens * top_k * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(top_w, (uint64_t)n_tokens * top_k * sizeof(float)) ||
        !m5_gpu::has_bytes(logits, (uint64_t)n_tokens * n_experts * sizeof(float))) return 0;
    const float *bias = (const float *)m5_gpu::weight_ptr(model_map, model_size, bias_offset, (uint64_t)n_experts * sizeof(float));
    if (!bias) return 0;
    static int router_warp_off = -1;
    if (router_warp_off < 0) router_warp_off = getenv("DS4_M5_NO_ROUTER_WARP") != NULL ? 1 : 0;
    if (!router_warp_off && n_experts <= 512u && top_k <= 16u) {
        m5_gpu::moe_router_warp512_kernel<<<n_tokens, 32, 0, cuda_decode_stream()>>>(
            (int32_t *)top_idx->ptr, (float *)top_w->ptr, (const float *)logits->ptr, bias,
            n_tokens, n_experts, top_k, bias_logit, routed_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_router_warp512");
    }
    m5_gpu::moe_router_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (int32_t *)top_idx->ptr, (float *)top_w->ptr, (const float *)logits->ptr, bias,
        n_tokens, n_experts, top_k, bias_logit, routed_scale);
    return m5_gpu::ok_launch("Mistral 5 moe_router");
}

extern "C" int ds4_gpu_m5_build_umap_t1_tensor(
        ds4_gpu_tensor *umap, const ds4_gpu_tensor *top_idx, uint32_t top_k) {
    if (!umap || !top_idx || !top_k || top_k > 16u) return 0;
    if (!m5_gpu::has_bytes(umap, (uint64_t)(1u + 2u * top_k) * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(top_idx, (uint64_t)top_k * sizeof(int32_t))) return 0;
    m5_gpu::m5_build_umap_t1_kernel<<<1, 32, 0, cuda_decode_stream()>>>(
        (int32_t *)umap->ptr, (const int32_t *)top_idx->ptr, top_k);
    return m5_gpu::ok_launch("Mistral 5 build_umap_t1");
}

/* Routed-expert MMQ/MMVQ entries per weight type: MXFP4 (39) and Q3_K (11). */
typedef int (*m5_mmq_moe_fn)(const void *, const float *, const int32_t *, float *,
                             int, int, int, int, int, cudaStream_t);
typedef int (*m5_mmq_down_sum_fn)(const void *, const float *, const int32_t *, const float *, float *,
                                  int, int, int, int, int, cudaStream_t);
static bool m5_mmq_entries(uint32_t type, m5_mmq_moe_fn *vec, m5_mmq_moe_fn *vec_exact,
                           m5_mmq_moe_fn *mmq, m5_mmq_down_sum_fn *down_sum) {
    switch (type) {
    case 39u: *vec = ds4_mmq_mxfp4_moe_vec; *vec_exact = ds4_mmq_mxfp4_moe_vec_exact; *mmq = ds4_mmq_mxfp4_moe; *down_sum = ds4_mmq_mxfp4_moe_down_sum_vec; return true;
    case 11u: *vec = ds4_mmq_q3_K_moe_vec; *vec_exact = ds4_mmq_q3_K_moe_vec_exact; *mmq = ds4_mmq_q3_K_moe; *down_sum = ds4_mmq_q3_K_moe_down_sum_vec; return true;
    default: return false;
    }
}

static bool g_m5_xmap_on = false;
static const int32_t *g_m5_umap_dev = NULL;
extern "C" void ds4_gpu_m5_set_moe_xmap(const ds4_gpu_tensor *map, uint64_t offset_elems) {
#ifndef __HIP_PLATFORM_AMD__
    const int32_t *p = map ? ((const int32_t *)map->ptr + offset_elems) : NULL;
    ds4_mmq_set_moe_xmap(p);
    g_m5_xmap_on = p != NULL;
#else
    (void)map; (void)offset_elems;
#endif
}
extern "C" void ds4_gpu_m5_set_moe_ncols_max(int max_cols) {
#ifndef __HIP_PLATFORM_AMD__
    ds4_mmq_set_moe_ncols_max(max_cols);
#else
    (void)max_cols;
#endif
}
extern "C" void ds4_gpu_m5_set_moe_umap(const ds4_gpu_tensor *map, uint64_t offset_elems) {
#ifndef __HIP_PLATFORM_AMD__
    g_m5_umap_dev = map ? ((const int32_t *)map->ptr + offset_elems) : NULL;
#else
    (void)map; (void)offset_elems;
#endif
}
extern "C" void ds4_gpu_m5_set_q8_1_reuse(int reuse) {
#ifndef __HIP_PLATFORM_AMD__
    ds4_mmq_set_q8_1_reuse(reuse);
#else
    (void)reuse;
#endif
}

static int m5_try_mxfp4_mmq_up(
        float *h_out, const float *latent, const int32_t *ids, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale, uint32_t type = 39u) {
    m5_mmq_moe_fn vec_fn, vec_exact_fn, mmq_fn; m5_mmq_down_sum_fn ds_fn;
    if (!m5_mmq_entries(type, &vec_fn, &vec_exact_fn, &mmq_fn, &ds_fn)) return 0;
    if ((latent_dim % 256u) != 0u || !cuda_use_mxfp4_mmq()) return 0;
    const cudaStream_t stream = cuda_decode_stream();
#ifndef __HIP_PLATFORM_AMD__
    if (type == 11u && g_m5_umap_dev != NULL && n_tokens <= 4u && top_k <= 16u && latent_dim == 768u) {
        if (ds4_mmq_q3_K_moe_up_sqrelu_umap(W, latent, g_m5_umap_dev, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)top_k, clamp_scale, stream) == 0) {
            return m5_gpu::ok_launch("Mistral 5 moe_up_q3k_umap_sqrelu") ? 1 : -1;
        }
    }
#endif
    int rc = -1;
    if (n_tokens > 1u && n_tokens <= 8u && m5_gpu::g_m5_exact) {
        /* Single batched launch of the 4-warp ncols_dst == 1 kernel across grid.z = n_tokens:
         * bit-identical K-reduction order to T=1 decode, without serial per-token launches. */
        rc = vec_exact_fn(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k, stream);
    } else if (n_tokens <= 8u) {
        rc = vec_fn(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k, stream);
    } else if (g_network_tp_rank < 0) {
        rc = mmq_fn(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k, stream);
    }
    if (rc != 0) return g_m5_xmap_on ? -1 : 0;
    const uint32_t cnt = n_tokens * top_k * ff_exp;
    m5_gpu::sqrelu_kernel<<<(cnt + 255u) / 256u, 256, 0, stream>>>(h_out, cnt, clamp_scale);
    return m5_gpu::ok_launch("Mistral 5 moe_up_mmq_sqrelu") ? 1 : -1;
}

static int m5_try_mxfp4_mmq_down(
        float *out, const float *h_in, const int32_t *ids, const float *top_w, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim, uint32_t type = 39u) {
    m5_mmq_moe_fn vec_fn, vec_exact_fn, mmq_fn; m5_mmq_down_sum_fn ds_fn;
    if (!m5_mmq_entries(type, &vec_fn, &vec_exact_fn, &mmq_fn, &ds_fn)) return 0;
    if ((ff_exp % 256u) != 0u || !cuda_use_mxfp4_mmq()) return 0;
    const cudaStream_t stream = cuda_decode_stream();
    const size_t need = (size_t)n_tokens * top_k * latent_dim * sizeof(float);
    float *scratch = m5_gpu::mmq_down_scratch(need, stream);
    if (n_tokens <= 8u) {
#ifndef __HIP_PLATFORM_AMD__
        if (type == 11u && g_m5_umap_dev != NULL && n_tokens <= 4u && top_k <= 16u && scratch &&
            ds4_mmq_q3_K_moe_down_umap(W, h_in, g_m5_umap_dev, scratch,
                (int)latent_dim, (int)ff_exp, (int)n_tokens, (int)top_k, stream) == 0) {
            m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
                out, scratch, ids, top_w, n_tokens, top_k, latent_dim);
            return m5_gpu::ok_launch("Mistral 5 moe_down_q3k_umap_sum") ? 1 : -1;
        }
#endif
        /* Parallel across all n_tokens*top_k expert slots (~6x faster than serial qwarp32)! */
        if (scratch && vec_fn(W, h_in, ids, scratch,
                (int)latent_dim, (int)ff_exp, (int)(n_tokens * top_k), (int)n_experts, 1, stream) == 0) {
            m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
                out, scratch, ids, top_w, n_tokens, top_k, latent_dim);
            return m5_gpu::ok_launch("Mistral 5 moe_down_mmq_vec_sum") ? 1 : -1;
        }
        if (ds_fn(W, h_in, ids, top_w, out,
                (int)latent_dim, (int)ff_exp, (int)n_tokens, (int)n_experts, (int)top_k, stream) == 0) {
            return 1;
        }
        return 0;
    }
    if (g_network_tp_rank < 0) {
        if (scratch && mmq_fn(W, h_in, ids, scratch,
                (int)latent_dim, (int)ff_exp, (int)(n_tokens * top_k), (int)n_experts, 1, stream) == 0) {
            m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
                out, scratch, ids, top_w, n_tokens, top_k, latent_dim);
            return m5_gpu::ok_launch("Mistral 5 moe_down_mmq_sum") ? 1 : -1;
        }
    }
    return g_m5_xmap_on ? -1 : 0;
}

extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *top_idx,
        const void *model_map, uint64_t model_size, uint64_t w_up_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, latent_dim);
    if (!row_stride || !n_tokens || !n_experts || !top_k || !ff_exp) return 0;
    const uint64_t exp_stride = (uint64_t)ff_exp * row_stride;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_up_offset, (uint64_t)n_experts * exp_stride);
    if (!W) return 0;
    if (weight_type == 39u || weight_type == 11u) {
        const int mmq_rc = m5_try_mxfp4_mmq_up((float *)h_out->ptr, (const float *)latent->ptr,
                (const int32_t *)top_idx->ptr, W, n_tokens, n_experts, top_k, latent_dim, ff_exp, clamp_scale,
                weight_type);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (latent_dim & 31u) == 0u) {
        m5_gpu::moe_up_sqrelu_mxfp4_kernel<<<dim3((ff_exp + 7u) / 8u, n_tokens * top_k), 128, 0, cuda_decode_stream()>>>(
            (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)top_idx->ptr, W,
            n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_up_mxfp4");
    }
    const m5_gpu::LaunchMoeUp fn{
        (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)top_idx->ptr, W,
        n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale,
        dim3((ff_exp + 3u) / 4u, n_tokens * top_k), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up");
}

extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *slot_idx,
        const ds4_gpu_tensor *w_up_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, latent_dim);
    if (!row_stride || !n_tokens || !n_slots || !top_k || !ff_exp) return 0;
    const uint64_t exp_stride = (uint64_t)ff_exp * row_stride;
    if (!m5_gpu::has_bytes(w_up_pool, (uint64_t)n_slots * exp_stride)) return 0;
    if (weight_type == 39u || weight_type == 11u) {
        const int mmq_rc = m5_try_mxfp4_mmq_up((float *)h_out->ptr, (const float *)latent->ptr,
                (const int32_t *)slot_idx->ptr, w_up_pool->ptr, n_tokens, n_slots, top_k, latent_dim, ff_exp, clamp_scale,
                weight_type);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (latent_dim & 31u) == 0u) {
        m5_gpu::moe_up_sqrelu_mxfp4_kernel<<<dim3((ff_exp + 7u) / 8u, n_tokens * top_k), 128, 0, cuda_decode_stream()>>>(
            (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)slot_idx->ptr,
            (const char *)w_up_pool->ptr,
            n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_up_buf_mxfp4");
    }
    const m5_gpu::LaunchMoeUp fn{
        (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)slot_idx->ptr,
        (const char *)w_up_pool->ptr,
        n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale,
        dim3((ff_exp + 3u) / 4u, n_tokens * top_k), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up_buf");
}

extern "C" int ds4_gpu_m5_moe_experts_down_accum_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *top_idx, const ds4_gpu_tensor *top_w,
        const void *model_map, uint64_t model_size, uint64_t w_dn_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, ff_exp);
    if (!row_stride || !n_tokens || !n_experts || !top_k || !latent_dim) return 0;
    const uint64_t exp_stride = (uint64_t)latent_dim * row_stride;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_dn_offset, (uint64_t)n_experts * exp_stride);
    if (!W) return 0;
    if (weight_type == 39u || weight_type == 11u) {
        const int mmq_rc = m5_try_mxfp4_mmq_down((float *)out->ptr, (const float *)h_in->ptr,
                (const int32_t *)top_idx->ptr, (const float *)top_w->ptr, W,
                n_tokens, n_experts, top_k, ff_exp, latent_dim, weight_type);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (ff_exp & 31u) == 0u) {
        m5_gpu::moe_down_accum_mxfp4_kernel<<<dim3((latent_dim + 1u) / 2u, n_tokens), 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
            (const float *)top_w->ptr, W, n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride);
        return m5_gpu::ok_launch("Mistral 5 moe_down_mxfp4");
    }
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
        (const float *)top_w->ptr, W,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down");
}

extern "C" int ds4_gpu_m5_moe_experts_down_accum_buf_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *slot_idx, const ds4_gpu_tensor *top_w,
        const ds4_gpu_tensor *w_dn_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, ff_exp);
    if (!row_stride || !n_tokens || !n_slots || !top_k || !latent_dim) return 0;
    const uint64_t exp_stride = (uint64_t)latent_dim * row_stride;
    if (!m5_gpu::has_bytes(w_dn_pool, (uint64_t)n_slots * exp_stride)) return 0;
    if (weight_type == 39u || weight_type == 11u) {
        const int mmq_rc = m5_try_mxfp4_mmq_down((float *)out->ptr, (const float *)h_in->ptr,
                (const int32_t *)slot_idx->ptr, (const float *)top_w->ptr, w_dn_pool->ptr,
                n_tokens, n_slots, top_k, ff_exp, latent_dim, weight_type);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (ff_exp & 31u) == 0u) {
        m5_gpu::moe_down_accum_mxfp4_kernel<<<dim3((latent_dim + 1u) / 2u, n_tokens), 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)slot_idx->ptr,
            (const float *)top_w->ptr, (const char *)w_dn_pool->ptr,
            n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride);
        return m5_gpu::ok_launch("Mistral 5 moe_down_buf_mxfp4");
    }
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)slot_idx->ptr,
        (const float *)top_w->ptr, (const char *)w_dn_pool->ptr,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down_buf");
}

extern "C" int ds4_gpu_m5_matmul_f32_vec_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint32_t n_tokens) {
    if (!out || !x || !model_map || n_tokens == 0 || n_tokens > 4u || (in_dim & 3u) != 0u) return 0;
    const uint64_t w_bytes = in_dim * out_dim * sizeof(float);
    const float *W = (const float *)m5_gpu::weight_ptr(model_map, model_size, weight_offset, w_bytes);
    if (!W) return 0;
    const dim3 grid(((uint32_t)out_dim + 3u) / 4u, 1u, 1u);
    const dim3 blk(32u, 4u, 1u);
    const uint32_t in_dim4 = (uint32_t)(in_dim >> 2u);
    const cudaStream_t stream = cuda_decode_stream();
    switch (n_tokens) {
    case 1u: m5_gpu::m5_matmul_f32_vec_kernel<1><<<grid, blk, 0, stream>>>((float *)out->ptr, W, (const float *)x->ptr, in_dim4, (uint32_t)out_dim); break;
    case 2u: m5_gpu::m5_matmul_f32_vec_kernel<2><<<grid, blk, 0, stream>>>((float *)out->ptr, W, (const float *)x->ptr, in_dim4, (uint32_t)out_dim); break;
    case 3u: m5_gpu::m5_matmul_f32_vec_kernel<3><<<grid, blk, 0, stream>>>((float *)out->ptr, W, (const float *)x->ptr, in_dim4, (uint32_t)out_dim); break;
    case 4u: m5_gpu::m5_matmul_f32_vec_kernel<4><<<grid, blk, 0, stream>>>((float *)out->ptr, W, (const float *)x->ptr, in_dim4, (uint32_t)out_dim); break;
    default: return 0;
    }
    return m5_gpu::ok_launch("Mistral 5 matmul_f32_vec");
}

extern "C" int ds4_gpu_m5_matmul_q8_0_multi_tensor(
        int n_projs, ds4_gpu_tensor *const *outs, const void *model_map, uint64_t model_size,
        const uint64_t *weight_offsets, uint64_t in_dim, const uint64_t *out_dims,
        const ds4_gpu_tensor *x, uint32_t n_tokens) {
#ifndef __HIP_PLATFORM_AMD__
    if (n_projs < 2 || n_projs > 6 || !outs || !model_map || !weight_offsets || !out_dims || !x) return 0;
    if (n_tokens == 0 || n_tokens > 4u || (in_dim % 256u) != 0u) return 0;
    const uint64_t row_b = (in_dim / 32u) * 34u;
    const void *W[6];
    float *O[6];
    int M[6];
    for (int i = 0; i < n_projs; i++) {
        if (!outs[i] || !out_dims[i]) return 0;
        const char *wp = m5_gpu::weight_ptr(model_map, model_size, weight_offsets[i], out_dims[i] * row_b);
        if (!wp) return 0;
        W[i] = (const void *)wp;
        O[i] = (float *)outs[i]->ptr;
        M[i] = (int)out_dims[i];
    }
    const int rc = ds4_mmq_q8_0_dense_multi_vec(
        n_projs, W, (const float *)x->ptr, O, M, (int)n_tokens, (int)in_dim, cuda_decode_stream());
    return rc == 0 ? 1 : 0;
#else
    (void)n_projs; (void)outs; (void)model_map; (void)model_size;
    (void)weight_offsets; (void)in_dim; (void)out_dims; (void)x; (void)n_tokens;
    return 0;
#endif
}

extern "C" int ds4_gpu_m5_dense_gemv_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_dim) {
    const uint64_t stride = m5_gpu::row_bytes(weight_type, in_dim);
    if (!stride || !n_tokens || !in_dim || !out_dim) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * out_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * in_dim * sizeof(float))) return 0;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_offset, (uint64_t)out_dim * stride);
    if (!W) return 0;
    const m5_gpu::LaunchDense fn{
        (float *)out->ptr, W, (const float *)x->ptr, n_tokens, in_dim, out_dim, stride,
        dim3((out_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 dense_gemv");
}

extern "C" int ds4_gpu_m5_tp_filter_experts_tensor(
        ds4_gpu_tensor *idx_out, ds4_gpu_tensor *w_out,
        const ds4_gpu_tensor *idx_in, const ds4_gpu_tensor *w_in,
        uint32_t count, uint32_t exp_first, uint32_t exp_count) {
    if (!count) return 1;
    if (!m5_gpu::has_bytes(idx_out, (uint64_t)count * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(w_out, (uint64_t)count * sizeof(float)) ||
        !m5_gpu::has_bytes(idx_in, (uint64_t)count * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(w_in, (uint64_t)count * sizeof(float))) return 0;
    m5_gpu::tp_filter_experts_kernel<<<(count + 63u) / 64u, 64, 0, cuda_decode_stream()>>>(
        (int32_t *)idx_out->ptr, (float *)w_out->ptr,
        (const int32_t *)idx_in->ptr, (const float *)w_in->ptr,
        count, exp_first, exp_count);
    return m5_gpu::ok_launch("Mistral 5 tp_filter_experts");
}

#if !defined(__HIP_PLATFORM_AMD__)
__global__ static void m5_fill_seq_kernel(int32_t *p, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (int32_t)i;
}
#endif

extern "C" int ds4_gpu_m5_moe_batch_up_dn_tensor(
        ds4_gpu_tensor *moe_h, const ds4_gpu_tensor *latent,
        const ds4_gpu_tensor *w_up_pool, const ds4_gpu_tensor *w_dn_pool,
        uint32_t slot_base, uint32_t weight_type,
        const ds4_gpu_tensor *map_gpu,
        uint64_t off_src1_up, uint64_t off_dst_dn, uint64_t off_bounds, int64_t off_xmap,
        uint32_t n_rows, uint32_t n_experts, uint32_t ncols_max, uint32_t total_tk,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
#if !defined(__HIP_PLATFORM_AMD__)
    if (weight_type != 11u || !n_rows || !n_experts || !moe_h || !latent || !w_up_pool || !w_dn_pool || !map_gpu) return 0;
    const uint64_t up_row = m5_gpu::row_bytes(weight_type, latent_dim);
    const uint64_t dn_row = m5_gpu::row_bytes(weight_type, ff_exp);
    if (!up_row || !dn_row) return 0;
    const uint64_t up_exp_stride = (uint64_t)ff_exp * up_row;
    const uint64_t dn_exp_stride = (uint64_t)latent_dim * dn_row;
    if (!m5_gpu::has_bytes(moe_h, (uint64_t)n_rows * ff_exp * sizeof(float))) return 0;

    const cudaStream_t stream = cuda_decode_stream();
    static int32_t *g_id_seq = NULL;
    static uint32_t g_id_seq_cap = 0;
    if (n_rows > g_id_seq_cap) {
        const uint32_t new_cap = n_rows < 16384u ? 16384u : n_rows;
        int32_t *np = NULL;
        if (cudaMalloc((void **)&np, (size_t)new_cap * sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        m5_fill_seq_kernel<<<(new_cap + 255u) / 256u, 256, 0, stream>>>(np, new_cap);
        g_id_seq = np;
        g_id_seq_cap = new_cap;
    }

    float *scratch = m5_gpu::mmq_down_scratch((size_t)total_tk * latent_dim * sizeof(float), stream);
    if (!scratch) return 0;

    const int32_t *map_base = (const int32_t *)map_gpu->ptr;
    const int32_t *src1_up  = map_base + off_src1_up;
    const int32_t *dst_dn   = map_base + off_dst_dn;
    const int32_t *bounds   = map_base + off_bounds;
    const int32_t *xmap_ptr = off_xmap >= 0 ? (map_base + off_xmap) : NULL;

    const char *W_up = (const char *)w_up_pool->ptr + (uint64_t)slot_base * up_exp_stride;
    const char *W_dn = (const char *)w_dn_pool->ptr + (uint64_t)slot_base * dn_exp_stride;

    if (ds4_mmq_q3_K_moe_precomputed(W_up, (const float *)latent->ptr,
            src1_up, g_id_seq, bounds, (float *)moe_h->ptr,
            (int)ff_exp, (int)latent_dim, (int)n_rows, (int)n_experts, (int)ncols_max,
            xmap_ptr, stream) != 0) return 0;

    if (ds4_mmq_q3_K_moe_precomputed_sqrelu(W_dn, (const float *)moe_h->ptr,
            NULL, dst_dn, bounds, scratch,
            (int)latent_dim, (int)ff_exp, (int)n_rows, (int)n_experts, (int)ncols_max,
            xmap_ptr, clamp_scale, stream) != 0) return 0;

    return m5_gpu::ok_launch("Mistral 5 moe_batch_up_dn");
#else
    (void)moe_h; (void)latent; (void)w_up_pool; (void)w_dn_pool; (void)slot_base;
    (void)weight_type; (void)map_gpu; (void)off_src1_up; (void)off_dst_dn;
    (void)off_bounds; (void)off_xmap; (void)n_rows; (void)n_experts; (void)ncols_max;
    (void)total_tk; (void)latent_dim; (void)ff_exp; (void)clamp_scale;
    return 0;
#endif
}

extern "C" int ds4_gpu_m5_moe_down_weighted_sum_scratch_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *top_idx, const ds4_gpu_tensor *top_w,
        uint32_t n_tokens, uint32_t top_k, uint32_t latent_dim) {
    if (!out || !top_idx || !top_w || !n_tokens || !top_k || !latent_dim) return 0;
    const cudaStream_t stream = cuda_decode_stream();
    float *scratch = m5_gpu::mmq_down_scratch((size_t)n_tokens * top_k * latent_dim * sizeof(float), stream);
    if (!scratch) return 0;
    m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
        (float *)out->ptr, scratch, (const int32_t *)top_idx->ptr, (const float *)top_w->ptr,
        n_tokens, top_k, latent_dim);
    return m5_gpu::ok_launch("Mistral 5 moe_down_weighted_sum_scratch");
}

__global__ static void m5_replicate_wr_kernel(float * __restrict__ R_out, const float * __restrict__ emb_in,
                                              uint32_t T, uint32_t E4, uint32_t WR) {
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d4 >= E4) return;
    const float4 v = ((const float4 *)emb_in)[(uint64_t)t * E4 + d4];
    float4 *dst = (float4 *)R_out + (uint64_t)t * WR * E4 + d4;
#pragma unroll
    for (uint32_t s = 0; s < WR; s++) dst[(uint64_t)s * E4] = v;
}

extern "C" int ds4_gpu_m5_replicate_wr_tensor(ds4_gpu_tensor *R_out, const ds4_gpu_tensor *emb_in,
                                              uint32_t n_tokens, uint32_t n_embd, uint32_t n_wr) {
    if (!R_out || !emb_in || !n_tokens || !n_embd || !n_wr || (n_embd & 3u) != 0u) return 0;
    if (!m5_gpu::has_bytes(R_out, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(emb_in, (uint64_t)n_tokens * n_embd * sizeof(float))) return 0;
    const uint32_t E4 = n_embd >> 2u;
    m5_replicate_wr_kernel<<<dim3((E4 + 255u) / 256u, n_tokens), 256, 0, cuda_decode_stream()>>>(
        (float *)R_out->ptr, (const float *)emb_in->ptr, n_tokens, E4, n_wr);
    return m5_gpu::ok_launch("Mistral 5 replicate_wr");
}

__global__ static void m5_map_id_kernel(int32_t *dst_id, const int32_t *src_id, const int32_t *row_ids) {
    dst_id[0] = row_ids[src_id[0]];
}

extern "C" int ds4_gpu_m5_map_id_tensor(
        ds4_gpu_tensor *dst_id, const ds4_gpu_tensor *src_id, const ds4_gpu_tensor *row_ids) {
    if (!dst_id || !src_id || !row_ids) return 0;
    m5_map_id_kernel<<<1, 1, 0, cuda_decode_stream()>>>(
        (int32_t *)dst_id->ptr, (const int32_t *)src_id->ptr, (const int32_t *)row_ids->ptr);
    return m5_gpu::ok_launch("Mistral 5 map_id");
}

extern "C" int ds4_gpu_m5_lm_head_indexed_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t weight_type, uint32_t full_vocab,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *row_ids,
        uint32_t sub_vocab, uint32_t in_dim) {
#if !defined(__HIP_PLATFORM_AMD__)
    if (weight_type != 8u || !out || !model_map || !x || !row_ids || !sub_vocab || !in_dim || (in_dim % 256u) != 0u) return 0;
    const uint64_t row_b = ((uint64_t)in_dim / 32u) * 34u;
    const char *wp = m5_gpu::weight_ptr(model_map, model_size, weight_offset, (uint64_t)full_vocab * row_b);
    if (!wp) return 0;
    const int rc = ds4_mmvq_q8_0_indexed(
        (const void *)wp, (const float *)x->ptr, (const int32_t *)row_ids->ptr,
        (float *)out->ptr, (int)sub_vocab, (int)in_dim, cuda_decode_stream());
    return rc == 0 ? 1 : 0;
#else
    (void)out; (void)model_map; (void)model_size; (void)weight_offset; (void)weight_type;
    (void)full_vocab; (void)x; (void)row_ids; (void)sub_vocab; (void)in_dim;
    return 0;
#endif
}
