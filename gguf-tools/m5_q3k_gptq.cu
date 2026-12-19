/*
 * Mistral 5 Nano — GPU Optimal Q3_K + Full-Hessian GPTQ + Coordinate Descent Quantizer
 *
 * Compiles to a shared library (libm5_q3k_gptq.so) callable from Python via ctypes.
 * Produces byte-exact GGML block_q3_K (110 B / 256 weights) compatible with ds4.
 *
 * Methods supported per expert (e in 0..511):
 *   mode 0: diagonal-only optimal Q3_K (using empirical diag(H) from activations)
 *   mode 1: optimal Q3_K + full-Hessian column-wise GPTQ with dynamic sub-scale re-opt
 *   mode 2: mode 1 + post-GPTQ exact full-Hessian Coordinate Descent (quants + sub-scales + super-scales)
 *   mode 3: mode 2 + asymmetric DOWN compensation (GPTAQ: compensates UP quant error in DOWN)
 *
 * Also exposes a held-out validation entry point to measure exact expert output MSE
 * on unseen tokens (80/20 split) for hyperparameter tuning without touching eval prompts.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#define QK_K 256
#define Q3K_BLOCK_BYTES 110
#define MXFP4_BLOCK_BYTES 17

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        return -1; \
    } \
} while (0)

#define CUSOLVER_CHECK(call) do { \
    cusolverStatus_t _s = (call); \
    if (_s != CUSOLVER_STATUS_SUCCESS) { \
        fprintf(stderr, "cuSOLVER error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        return -1; \
    } \
} while (0)

/* ---- Device helpers: exact IEEE FP16 & nearest_int matching gguf-tools/quants.c ---- */

__device__ __forceinline__ int d_nearest_int(float fval) {
    return __float2int_rn(fval);
}

__device__ __forceinline__ int d_clamped_nearest_int(float fval, int lo, int hi) {
    if (!isfinite(fval)) return 0;
    if (fval <= (float)lo) return lo;
    if (fval >= (float)hi) return hi;
    int v = __float2int_rn(fval);
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

__device__ __forceinline__ uint16_t d_f32_to_f16_bits(float f) {
    if (!isfinite(f)) return 0;
    if (f > 65504.0f) f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    __half h = __float2half_rn(f);
    return *reinterpret_cast<uint16_t *>(&h);
}

__device__ __forceinline__ float d_f16_bits_to_f32(uint16_t bits) {
    __half h = *reinterpret_cast<__half *>(&bits);
    return __half2float(h);
}

__device__ __constant__ float c_mxfp4_vals[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    uint32_t u = (e == 0) ? 0x00400000u : ((uint32_t)e << 23);
    return __uint_as_float(u);
}

/* ---- Dequantize OCP-packed MXFP4 directly on GPU: packed[R, K/2] + scales[R, K/32] -> W[R, K] ---- */
__global__ void k_dequant_ocp_mxfp4(
        const uint8_t * __restrict__ packed,
        const uint8_t * __restrict__ scales,
        float * __restrict__ W,
        int R, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int nblocks = R * (K / 32);
    if (idx >= nblocks) return;
    const int r = idx / (K / 32);
    const int b = idx % (K / 32);
    const float d = d_e8m0_to_f32(scales[idx]);
    const uint8_t *pb = packed + ((size_t)r * (K / 2)) + b * 16;
    float *out = W + ((size_t)r * K) + b * 32;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        uint8_t byte = pb[j];
        out[2 * j]     = d * c_mxfp4_vals[byte & 0x0f];
        out[2 * j + 1] = d * c_mxfp4_vals[byte >> 4];
    }
}

/* ---- Gather FP16 latents + optional router weighting -> FP32 X[N, LD] ---- */
__global__ void k_gather_x(
        const uint16_t * __restrict__ lat_fp16,
        const float * __restrict__ w_route,
        float * __restrict__ X_out,
        int N, int LD, int apply_w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = N * LD;
    if (idx >= tot) return;
    const int t = idx / LD;
    __half h = *reinterpret_cast<const __half *>(&lat_fp16[idx]);
    float v = __half2float(h);
    if (!isfinite(v)) v = 0.0f;
    if (apply_w) {
        float w = w_route[t];
        v = isfinite(w) ? (v * w) : 0.0f;
    }
    X_out[idx] = isfinite(v) ? v : 0.0f;
}

/* ---- Clamped Squared ReLU helpers (exact match to k_sqrelu_weighted & ds4 runtime) ---- */
__device__ __forceinline__ float d_sqrelu(float z, float clamp_scale) {
    if (!isfinite(z) || z <= 0.0f) return 0.0f;
    float v = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(z / clamp_scale)) : z;
    float out = v * v;
    return isfinite(out) ? out : 0.0f;
}

__device__ __forceinline__ float d_sqrelu_deriv(float z, float clamp_scale) {
    if (!isfinite(z) || z <= 0.0f) return 0.0f;
    float d;
    if (clamp_scale > 0.0f) {
        float t = tanhf(z / clamp_scale);
        float u = clamp_scale * t;
        d = 2.0f * u * (1.0f - t * t);
    } else {
        d = 2.0f * z;
    }
    return (isfinite(d) && d > 0.0f) ? d : 0.0f;
}

/* ---- Clamped Squared ReLU + router weight: H[t, j] = w_route[t] * max(0, clamp*tanh(Z/clamp))^2 ---- */
__global__ void k_sqrelu_weighted(
        float * __restrict__ Z,
        const float * __restrict__ w_route,
        int N, int FE, float clamp_scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = N * FE;
    if (idx >= tot) return;
    const int t = idx / FE;
    float v = Z[idx];
    float w = w_route[t];
    if (!isfinite(v) || !isfinite(w) || v <= 0.0f) {
        Z[idx] = 0.0f;
    } else {
        if (clamp_scale > 0.0f) v = clamp_scale * tanhf(v / clamp_scale);
        float out = w * (v * v);
        Z[idx] = isfinite(out) ? out : 0.0f;
    }
}

/* ---- Column squared L2 norm of W_dn[LD, FE]: out_norm2[j] = sum_r W_dn[r, j]^2 ---- */
__global__ void k_col_norm2(const float * __restrict__ W_dn, float * __restrict__ out_norm2, int LD, int FE) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= FE) return;
    double acc = 0.0;
    for (int r = 0; r < LD; r++) {
        double v = (double)W_dn[(size_t)r * FE + j];
        acc += v * v;
    }
    float res = (float)acc;
    out_norm2[j] = isfinite(res) ? res : 0.0f;
}

/* ---- Per-token ReLU^2 Jacobian weight for H_up: w_eff[t] = w_route[t] * sqrt((1/FE) sum_j c_j * phi'(Z[t,j])^2) ---- */
__global__ void k_token_relu2_jac_w(
        const float * __restrict__ Z_fp,
        const float * __restrict__ dn_col_norm2, /* NULL -> unweighted c_j = 1 */
        const float * __restrict__ w_route,
        float * __restrict__ out_w_eff,
        int B, int FE, float clamp_scale) {
    __shared__ double sh_sum[256];
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid = threadIdx.x;
    const float *Zr = Z_fp + (size_t)t * FE;
    double loc = 0.0;
    for (int j = tid; j < FE; j += blockDim.x) {
        float g = d_sqrelu_deriv(Zr[j], clamp_scale);
        if (g > 0.0f) {
            double cj = dn_col_norm2 ? (double)dn_col_norm2[j] : 1.0;
            loc += cj * (double)g * (double)g;
        }
    }
    sh_sum[tid] = loc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh_sum[tid] += sh_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        float wr = w_route ? w_route[t] : 1.0f;
        double mean_j = sh_sum[0] / (double)FE;
        float we = (isfinite(wr) && mean_j > 0.0 && isfinite(mean_j)) ? (wr * sqrtf((float)mean_j)) : 0.0f;
        out_w_eff[t] = isfinite(we) ? we : 0.0f;
    }
}

/* ---- Transpose sanitized FP16 [M, LD] -> [LD, M] for L2-resident NL-CD reads ---- */
__global__ void k_transpose_fp16(const uint16_t * __restrict__ src, uint16_t * __restrict__ dst, int M, int LD) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = M * LD;
    if (idx >= tot) return;
    const int t = idx / LD;
    const int c = idx % LD;
    uint16_t bits = src[idx];
    __half h = *reinterpret_cast<const __half *>(&bits);
    float v = __half2float(h);
    dst[(size_t)c * M + t] = isfinite(v) ? bits : (uint16_t)0;
}

/* ---- Mean squared value per row of FP16 [LD, M] -> diag_x2[LD] ---- */
__global__ void k_row_mean_sq_fp16(const uint16_t * __restrict__ X_T, float * __restrict__ diag_x2, int LD, int M) {
    __shared__ double sh_sum[256];
    const int c = blockIdx.x;
    if (c >= LD) return;
    const int tid = threadIdx.x;
    const uint16_t *row = X_T + (size_t)c * M;
    double loc = 0.0;
    for (int t = tid; t < M; t += blockDim.x) {
        __half h = *reinterpret_cast<const __half *>(&row[t]);
        double v = (double)__half2float(h);
        if (isfinite(v)) loc += v * v;
    }
    sh_sum[tid] = loc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh_sum[tid] += sh_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        float m = (M > 0) ? (float)(sh_sum[0] / (double)M) : 0.0f;
        diag_x2[c] = (isfinite(m) && m > 0.0f) ? m : 0.0f;
    }
}

/* ---- Blend empirical Hessian with trace-matched layer prior ---- */
__global__ void k_blend_hessian(float * __restrict__ H_emp, const float * __restrict__ H_prior,
                                int K, float w_emp, float w_prior_scaled) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * K) return;
    float ve = H_emp[idx];
    float vp = H_prior[idx];
    if (!isfinite(ve)) ve = 0.0f;
    if (!isfinite(vp)) vp = 0.0f;
    float out = w_emp * ve + w_prior_scaled * vp;
    H_emp[idx] = isfinite(out) ? out : 0.0f;
}

/* ---- Shrink off-diagonals of a square matrix in-place (for regularized GPTAQ C_cross) ---- */
__global__ void k_shrink_offdiag_inplace(float * __restrict__ M, int K, float scale_diag, float scale_off) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * K) return;
    const int r = idx / K;
    const int c = idx % K;
    float v = M[idx];
    if (!isfinite(v)) { M[idx] = 0.0f; return; }
    M[idx] = v * ((r == c) ? scale_diag : scale_off);
}

/* ---- Add scalar ridge to diagonal of a square matrix in-place ---- */
__global__ void k_add_diag_inplace(float * __restrict__ H, int K, float add_val) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K) H[(size_t)i * K + i] += add_val;
}

/* ---- Count non-finite elements in a float array ---- */
__global__ void k_count_nonfinite(const float *A, int *out_cnt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(A[i])) {
        atomicAdd(out_cnt, 1);
    }
}

/* ---- Compute diff matrix D = A - B (in-place A -= B) ---- */
__global__ void k_sub_inplace(float *A, const float *B, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) A[i] -= B[i];
}

/* ---- Compute sum of squares (for held-out validation MSE) ---- */
__global__ void k_sum_sq_diff(const float *A, const float *B, double *out_num, double *out_den, int n) {
    __shared__ double s_num[256];
    __shared__ double s_den[256];
    int tid = threadIdx.x;
    double ln = 0.0, ld = 0.0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        double a = (double)A[i];
        double d = a - (double)B[i];
        ln += d * d;
        ld += a * a;
    }
    s_num[tid] = ln;
    s_den[tid] = ld;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_num[tid] += s_num[tid + s];
            s_den[tid] += s_den[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_num, s_num[0]);
        atomicAdd(out_den, s_den[0]);
    }
}

/* ---- Regularize Hessian: H_reg = (1-alpha)*H/N + alpha*diag(H/N) + lambda*I ---- */
__global__ void k_regularize_hessian(
        float * __restrict__ H,
        float * __restrict__ diag_out,
        int K, float inv_N, float alpha, float damp_val) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = K * K;
    if (idx >= tot) return;
    const int r = idx / K;
    const int c = idx % K;
    float v = H[idx] * inv_N;
    if (!isfinite(v)) v = 0.0f;
    if (r == c) {
        if (v < 0.0f) v = 0.0f;
        float vr = v + damp_val;
        H[idx] = vr;
        if (diag_out) diag_out[r] = vr;
    } else {
        H[idx] = (1.0f - alpha) * v;
    }
}

/* ---- Set identity matrix ---- */
__global__ void k_set_identity(float *M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * K) return;
    M[idx] = ((idx / K) == (idx % K)) ? 1.0f : 0.0f;
}

/* ---- Zero upper triangle of column-major L (= lower triangle of row-major U) ---- */
__global__ void k_zero_lower_rowmajor(float *U, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * K) return;
    int r = idx / K;
    int c = idx % K;
    if (r > c) U[idx] = 0.0f;
}

/* ---- Extract diagonal weights: 1 / U[i,i]^2 (exact GPTQ Schur weight) or H[i,i] ---- */
__global__ void k_extract_inv_u2(const float *U, float *w_out, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    float u = U[(size_t)i * K + i];
    w_out[i] = (u > 1e-12f) ? (1.0f / (u * u)) : 1.0f;
}

/* ---- Q3_K Optimal Scale Helpers (device) ---- */

__device__ __forceinline__ float d_q3k_sub_err(const float *x, const float *w, float d) {
    if (!isfinite(d) || d == 0.0f) {
        float err = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) err += w[i] * x[i] * x[i];
        return err;
    }
    const float id = 1.0f / d;
    float err = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        int l = d_clamped_nearest_int(x[i] * id, -4, 3);
        float diff = x[i] - d * (float)l;
        err += w[i] * diff * diff;
    }
    return err;
}

__device__ float d_q3k_best_sub_scale(const float *x, const float *w, float *out_wq2) {
    float amax = 0.0f, sum_w = 0.0f, sum_wx2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        float ax = fabsf(x[i]);
        if (ax > amax) amax = ax;
        sum_w += w[i];
        sum_wx2 += w[i] * x[i] * x[i];
    }
    if (amax < 1e-15f || sum_wx2 <= 0.0f || sum_w <= 0.0f) {
        *out_wq2 = 0.0f;
        return 0.0f;
    }
    const float rms = sqrtf(sum_wx2 / sum_w);
    const float rms_mult[8] = { 0.28f, 0.36f, 0.46f, 0.56f, 0.68f, 0.82f, 1.00f, 1.25f };
    float cands[12];
    #pragma unroll
    for (int k = 0; k < 8; k++) cands[k] = rms * rms_mult[k];
    cands[8]  = amax / 4.4f;
    cands[9]  = amax / 3.7f;
    cands[10] = amax / 3.1f;
    cands[11] = amax / 2.5f;

    float best_score = -1.0f, best_scale = 0.0f, best_wq2 = 0.0f;
    for (int k = 0; k < 12; k++) {
        float d0 = cands[k];
        if (d0 < 1e-15f) continue;
        for (int sgn = 0; sgn < 2; sgn++) {
            float inv_d = (sgn == 0 ? 1.0f : -1.0f) / d0;
            float sum_wxq = 0.0f, sum_wq2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                int l = d_clamped_nearest_int(x[i] * inv_d, -4, 3);
                float wi = w[i];
                sum_wxq += wi * x[i] * (float)l;
                sum_wq2 += wi * (float)(l * l);
            }
            if (sum_wq2 > 0.0f) {
                float sc = (sum_wxq * sum_wxq) / sum_wq2;
                if (isfinite(sc) && sc > best_score) {
                    best_score = sc;
                    best_scale = sum_wxq / sum_wq2;
                    best_wq2 = sum_wq2;
                }
            }
        }
    }
    for (int it = 0; it < 2 && isfinite(best_scale) && fabsf(best_scale) > 1e-15f; it++) {
        float inv_d = 1.0f / best_scale;
        float sum_wxq = 0.0f, sum_wq2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int l = d_clamped_nearest_int(x[i] * inv_d, -4, 3);
            float wi = w[i];
            sum_wxq += wi * x[i] * (float)l;
            sum_wq2 += wi * (float)(l * l);
        }
        if (sum_wq2 <= 0.0f) break;
        float sc = (sum_wxq * sum_wxq) / sum_wq2;
        if (isfinite(sc) && sc > best_score * (1.0f + 1e-6f)) {
            best_score = sc;
            best_scale = sum_wxq / sum_wq2;
            best_wq2 = sum_wq2;
        } else break;
    }
    *out_wq2 = isfinite(best_wq2) ? best_wq2 : 0.0f;
    return isfinite(best_scale) ? best_scale : 0.0f;
}

__device__ int d_q3k_best_sub_int_scale(const float *x, const float *w, float d_all,
                                        float target_scale, int rad, float *out_err) {
    int s0 = 0;
    if (isfinite(d_all) && fabsf(d_all) > 1e-15f && isfinite(target_scale)) {
        s0 = d_clamped_nearest_int(target_scale / d_all, -32, 31);
    }
    int best_s = s0;
    float best_e = d_q3k_sub_err(x, w, d_all * (float)s0);
    int lo = s0 - rad; if (lo < -32) lo = -32;
    int hi = s0 + rad; if (hi > 31) hi = 31;
    for (int s = lo; s <= hi; s++) {
        if (s == s0) continue;
        float e = d_q3k_sub_err(x, w, d_all * (float)s);
        if (e < best_e) { best_e = e; best_s = s; }
    }
    int ns0 = -s0; if (ns0 < -32) ns0 = -32; if (ns0 > 31) ns0 = 31;
    int nlo = ns0 - 2; if (nlo < -32) nlo = -32;
    int nhi = ns0 + 2; if (nhi > 31) nhi = 31;
    for (int s = nlo; s <= nhi; s++) {
        if (s >= lo && s <= hi) continue;
        float e = d_q3k_sub_err(x, w, d_all * (float)s);
        if (e < best_e) { best_e = e; best_s = s; }
    }
    *out_err = best_e;
    return best_s;
}

/* Find optimal super-scale hd and initial sub-scales s[16] for a 256-weight block */
__device__ uint16_t d_q3k_find_block_scales(const float *x, const float *w, int8_t *out_s) {
    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; i++) sumx2 += x[i] * x[i];
    if (sumx2 <= 0.0f) {
        for (int j = 0; j < 16; j++) out_s[j] = 0;
        return 0;
    }

    float deltas[16];
    float sw[16];
    float max_d = 0.0f, amax_d = 0.0f;
    for (int j = 0; j < 16; j++) {
        deltas[j] = d_q3k_best_sub_scale(x + 16 * j, w + 16 * j, &sw[j]);
        float ad = fabsf(deltas[j]);
        if (ad > amax_d) { amax_d = ad; max_d = deltas[j]; }
    }
    if (amax_d < 1e-15f) {
        for (int j = 0; j < 16; j++) out_s[j] = 0;
        return 0;
    }

    /* Weighted initial d_init via make_qx_quants logic */
    float iscale = -32.0f / max_d;
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int j = 0; j < 16; j++) {
        int l = d_clamped_nearest_int(iscale * deltas[j], -32, 31);
        sumlx += sw[j] * deltas[j] * (float)l;
        suml2 += sw[j] * (float)(l * l);
    }
    float d_init = (suml2 > 0.0f) ? (sumlx / suml2) : (-max_d / 32.0f);
    float best_sc = (suml2 > 0.0f) ? (sumlx * sumlx / suml2) : 0.0f;
    for (int is = -9; is <= 9; is++) {
        if (is == 0) continue;
        float isc = -(32.0f + 0.1f * (float)is) / max_d;
        float slx = 0.0f, sl2 = 0.0f;
        for (int j = 0; j < 16; j++) {
            int l = d_clamped_nearest_int(isc * deltas[j], -32, 31);
            slx += sw[j] * deltas[j] * (float)l;
            sl2 += sw[j] * (float)(l * l);
        }
        if (sl2 > 0.0f && slx * slx > best_sc * sl2) {
            d_init = slx / sl2;
            best_sc = d_init * slx;
        }
    }
    if (!isfinite(d_init) || fabsf(d_init) < 1e-15f) {
        for (int j = 0; j < 16; j++) out_s[j] = 0;
        return 0;
    }

    static const float d_mults[13] = {
        1.00f, -1.00f, 0.96f, 1.04f, 0.90f, 1.10f, 0.84f, 1.18f, 0.76f, 1.28f, -0.94f, -1.06f, 0.68f
    };
    float best_total_err = FLT_MAX;
    uint16_t best_hd = d_f32_to_f16_bits(d_init);
    int best_s[16];
    for (int j = 0; j < 16; j++) best_s[j] = 0;

    for (int m = 0; m < 13; m++) {
        uint16_t hd = d_f32_to_f16_bits(d_init * d_mults[m]);
        float d_all = d_f16_bits_to_f32(hd);
        if (fabsf(d_all) < 1e-15f) continue;
        float tot_e = 0.0f;
        int cur_s[16];
        for (int j = 0; j < 16; j++) {
            float ej;
            cur_s[j] = d_q3k_best_sub_int_scale(x + 16 * j, w + 16 * j, d_all, deltas[j], 3, &ej);
            tot_e += ej;
            if (tot_e >= best_total_err) break;
        }
        if (tot_e < best_total_err) {
            best_total_err = tot_e;
            best_hd = hd;
            for (int j = 0; j < 16; j++) best_s[j] = cur_s[j];
        }
    }

    /* 4 alternating coordinate descent steps */
    for (int it = 0; it < 4; it++) {
        float d_cur = d_f16_bits_to_f32(best_hd);
        if (fabsf(d_cur) < 1e-15f) break;
        double num = 0.0, den = 0.0;
        for (int j = 0; j < 16; j++) {
            int sj = best_s[j];
            if (sj == 0) continue;
            float idj = 1.0f / (d_cur * (float)sj);
            double s_wxq = 0.0, s_wq2 = 0.0;
            for (int i = 0; i < 16; i++) {
                int l = d_clamped_nearest_int(x[16 * j + i] * idj, -4, 3);
                double wi = (double)w[16 * j + i];
                s_wxq += wi * (double)x[16 * j + i] * (double)l;
                s_wq2 += wi * (double)(l * l);
            }
            num += (double)sj * s_wxq;
            den += (double)(sj * sj) * s_wq2;
        }
        if (!(den > 0.0)) break;
        uint16_t new_hd = d_f32_to_f16_bits((float)(num / den));
        float new_d = d_f16_bits_to_f32(new_hd);
        if (fabsf(new_d) < 1e-15f) break;
        float tot_e = 0.0f;
        int cur_s[16];
        for (int j = 0; j < 16; j++) {
            float ej;
            cur_s[j] = d_q3k_best_sub_int_scale(x + 16 * j, w + 16 * j, new_d, deltas[j], 3, &ej);
            tot_e += ej;
        }
        if (tot_e < best_total_err * (1.0f - 1e-6f)) {
            best_total_err = tot_e;
            best_hd = new_hd;
            for (int j = 0; j < 16; j++) best_s[j] = cur_s[j];
        } else break;
    }

    for (int j = 0; j < 16; j++) out_s[j] = (int8_t)best_s[j];
    return best_hd;
}

/* ---- Kernel 1: Diagonal-only optimal Q3_K (mode 0) ----
 * 1 thread per (row, block) = R * (K/256) threads! */
__global__ void k_q3k_diag_opt(
        const float * __restrict__ W,
        const float * __restrict__ diag_w,
        uint16_t * __restrict__ out_hd,     /* [R, NB] */
        int8_t   * __restrict__ out_scales, /* [R, NB, 16] */
        int8_t   * __restrict__ out_l,      /* [R, K] in [-4, 3] */
        float    * __restrict__ out_Q,      /* [R, K] */
        int R, int K) {
    const int NB = K / QK_K;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * NB) return;
    const int r = idx / NB;
    const int b = idx % NB;
    const float *x = W + (size_t)r * K + b * QK_K;
    const float *w = diag_w + b * QK_K;

    int8_t s[16];
    uint16_t hd = d_q3k_find_block_scales(x, w, s);
    out_hd[idx] = hd;
    int8_t *s_dst = out_scales + (size_t)idx * 16;
    for (int j = 0; j < 16; j++) s_dst[j] = s[j];

    float d_all = d_f16_bits_to_f32(hd);
    int8_t *l_dst = out_l + (size_t)r * K + b * QK_K;
    float *q_dst = out_Q + (size_t)r * K + b * QK_K;
    for (int j = 0; j < 16; j++) {
        float dj = d_all * (float)s[j];
        if (dj == 0.0f) {
            for (int i = 0; i < 16; i++) { l_dst[16 * j + i] = 0; q_dst[16 * j + i] = 0.0f; }
        } else {
            float idj = 1.0f / dj;
            for (int i = 0; i < 16; i++) {
                int l = d_clamped_nearest_int(x[16 * j + i] * idj, -4, 3);
                l_dst[16 * j + i] = (int8_t)l;
                q_dst[16 * j + i] = dj * (float)l;
            }
        }
    }
}

/* ---- Kernel 2: Block-256 Column-wise GPTQ with Dynamic Sub-scale Re-optimization ----
 * Processes super-block b (columns c0..c0+255) for ALL rows r in 0..R-1.
 * 1 thread per row r (total R threads).
 * Uses shared memory cache for the current row of U_BB (256 floats) if desired,
 * or L1 cache (since all threads read the SAME U[c, c0+j] at step i -> broadcast!). */
__global__ void k_q3k_gptq_superblock(
        float * __restrict__ W,             /* [R, K], updated in-place for cols c0..c0+255 */
        const float * __restrict__ U,       /* [K, K] row-major upper triangular, U^T U = H^{-1} */
        const float * __restrict__ diag_w,  /* [K] column importance weights */
        float * __restrict__ E_B,           /* [R, 256] scaled errors (w_i - q_i) / U_ii */
        uint16_t * __restrict__ out_hd,     /* [R, NB] */
        int8_t   * __restrict__ out_scales, /* [R, NB, 16] */
        int8_t   * __restrict__ out_l,      /* [R, K] */
        float    * __restrict__ out_Q,      /* [R, K] */
        int R, int K, int b, int dynamic_subscale) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const int NB = K / QK_K;
    const int c0 = b * QK_K;

    float wloc[QK_K];
    float *Wr = W + (size_t)r * K + c0;
    for (int i = 0; i < QK_K; i++) wloc[i] = Wr[i];

    /* 1. Find optimal super-scale hd and initial sub-scales s[0..15] on current W_B */
    int8_t s[16];
    const float *dw = diag_w + c0;
    uint16_t hd = d_q3k_find_block_scales(wloc, dw, s);
    float d_all = d_f16_bits_to_f32(hd);

    int8_t *l_dst = out_l + (size_t)r * K + c0;
    float  *q_dst = out_Q + (size_t)r * K + c0;
    float  *eb_dst = E_B + (size_t)r * QK_K;

    /* 2. March through the 16 sub-blocks (16 cols each) */
    for (int g = 0; g < 16; g++) {
        int i0 = 16 * g;
        /* Re-optimize s[g] on the GPTQ-updated 16 weights (for g > 0) */
        if (dynamic_subscale && g > 0 && fabsf(d_all) > 1e-15f) {
            float dummy_e;
            float w_cur[16];
            #pragma unroll
            for (int k = 0; k < 16; k++) w_cur[k] = wloc[i0 + k];
            float target = d_q3k_best_sub_scale(w_cur, dw + i0, &dummy_e);
            int best_sg = d_q3k_best_sub_int_scale(w_cur, dw + i0, d_all, target, 4, &dummy_e);
            s[g] = (int8_t)best_sg;
        }
        float dj = d_all * (float)s[g];
        float idj = (dj != 0.0f) ? (1.0f / dj) : 0.0f;

        for (int k = 0; k < 16; k++) {
            int i = i0 + k;
            int c = c0 + i;
            float val = wloc[i];
            int l = 0;
            if (dj != 0.0f && isfinite(dj)) {
                l = d_clamped_nearest_int(val * idj, -4, 3);
            }
            float q = dj * (float)l;
            l_dst[i] = (int8_t)l;
            q_dst[i] = q;

            const float *Urow = U + (size_t)c * K + c0;
            float uii = Urow[i];
            float err = (uii > 1e-12f) ? ((val - q) / uii) : 0.0f;
            eb_dst[i] = err;

            /* Propagate error to remaining columns inside this 256-col block */
            if (err != 0.0f) {
                for (int j = i + 1; j < QK_K; j++) {
                    wloc[j] -= err * Urow[j];
                }
            }
        }
    }

    out_hd[(size_t)r * NB + b] = hd;
    int8_t *s_dst = out_scales + ((size_t)r * NB + b) * 16;
    for (int j = 0; j < 16; j++) s_dst[j] = s[j];
}

/* ---- Kernel 3: Exact Full-Hessian Post-GPTQ Coordinate Descent + Scale Polish ----
 * Minimizes EXACT (W0[r,:] - Q[r,:]) * H * (W0[r,:] - Q[r,:])^T!
 * 1 CUDA block per row r (gridDim.x = R), 256 threads per block.
 * Keeps G_row[0..K-1] = (W0[r,:] - Q[r,:]) @ H in shared memory (K<=4096 -> 16 KB!).
 */
__global__ void k_q3k_full_hessian_cd(
        const float * __restrict__ H,       /* [K, K] regularized full Hessian */
        const float * __restrict__ G_init,  /* [R, K] = (W0 - Q) @ H */
        uint16_t * __restrict__ hd_arr,     /* [R, NB] */
        int8_t   * __restrict__ s_arr,      /* [R, NB, 16] */
        int8_t   * __restrict__ l_arr,      /* [R, K] */
        float    * __restrict__ Q_arr,      /* [R, K] */
        int R, int K, int n_sweeps, int polish_scales) {
    extern __shared__ float sh_G[]; /* size K floats */
    __shared__ float  sh_scalar;
    __shared__ float  sh_d_new;
    __shared__ int    sh_changed;
    __shared__ float  sh_u[QK_K];
    __shared__ double sh_num[QK_K];
    __shared__ double sh_den[QK_K];

    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const int NB = K / QK_K;

    /* Load initial G[r, 0..K-1] into shared memory */
    const float *Gr = G_init + (size_t)r * K;
    for (int c = tid; c < K; c += blockDim.x) {
        float v = Gr[c];
        sh_G[c] = isfinite(v) ? v : 0.0f;
    }
    __syncthreads();

    uint16_t *hdr = hd_arr + (size_t)r * NB;
    int8_t   *sr  = s_arr  + (size_t)r * NB * 16;
    int8_t   *lr  = l_arr  + (size_t)r * K;
    float    *Qr  = Q_arr  + (size_t)r * K;

    for (int sweep = 0; sweep < n_sweeps; sweep++) {
        /* Alternate forward and backward sweep order to eliminate any directional bias */
        const int rev = (sweep & 1);
        for (int step = 0; step < K; step++) {
            const int c = rev ? (K - 1 - step) : step;
            if (tid == 0) {
                const int b = c >> 8;
                const int g = (c >> 4) & 15;
                const float d_all = d_f16_bits_to_f32(hdr[b]);
                const float dj = d_all * (float)sr[b * 16 + g];
                float dq = 0.0f;
                if (dj != 0.0f && isfinite(dj)) {
                    const float hcc = H[(size_t)c * K + c];
                    const float gc = sh_G[c];
                    const float qc = Qr[c];
                    const int l_old = (int)lr[c];
                    if (hcc > 1e-18f && isfinite(hcc) && isfinite(gc) && isfinite(qc)) {
                        /* Optimal continuous target is qc + gc / hcc */
                        int l_new = d_clamped_nearest_int((qc + gc / hcc) / dj, -4, 3);
                        if (l_new != l_old) {
                            float q_new = dj * (float)l_new;
                            float cand_dq = q_new - qc;
                            /* Verify strict decrease: delta_L = -2*dq*gc + dq^2*hcc < 0 */
                            if (isfinite(cand_dq) && cand_dq * (-2.0f * gc + cand_dq * hcc) < -1e-12f) {
                                lr[c] = (int8_t)l_new;
                                Qr[c] = q_new;
                                dq = cand_dq;
                            }
                        }
                    }
                }
                sh_scalar = dq;
            }
            __syncthreads();
            const float dq = sh_scalar;
            if (dq != 0.0f) {
                const float *Hrow = H + (size_t)c * K;
                for (int j = tid; j < K; j += blockDim.x) {
                    sh_G[j] -= dq * Hrow[j];
                }
            }
            __syncthreads(); /* Unconditional barrier: prevents next-iter tid==0 overwrite race */
        }

        /* Optional: polish sub-scales s[b, g] and super-scales d_all[b] under exact full H! */
        if (polish_scales) {
            /* 1. Sub-scales s[b, g] in [-32, 31] */
            for (int b = 0; b < NB; b++) {
                if (tid == 0) sh_d_new = d_f16_bits_to_f32(hdr[b]);
                __syncthreads();
                const float d_all = sh_d_new;
                if (!isfinite(d_all) || d_all == 0.0f) continue;
                for (int g = 0; g < 16; g++) {
                    const int c0 = b * QK_K + g * 16;
                    if (tid == 0) {
                        /* Compute v_g[k] = d_all * l[c0+k]; num = v^T G_g, den = v^T H_gg v */
                        float v[16];
                        double num = 0.0, den = 0.0;
                        for (int k = 0; k < 16; k++) {
                            v[k] = d_all * (float)lr[c0 + k];
                            num += (double)v[k] * (double)sh_G[c0 + k];
                        }
                        for (int k = 0; k < 16; k++) {
                            if (v[k] == 0.0f) continue;
                            const float *Hrow = H + (size_t)(c0 + k) * K + c0;
                            double hv = 0.0;
                            for (int m = 0; m < 16; m++) hv += (double)Hrow[m] * (double)v[m];
                            den += (double)v[k] * hv;
                        }
                        int ds = 0;
                        if (den > 1e-18 && isfinite(num) && isfinite(den)) {
                            int s_old = (int)sr[b * 16 + g];
                            int s_new = d_clamped_nearest_int((float)s_old + (float)(num / den), -32, 31);
                            if (s_new != s_old) {
                                double dsd = (double)(s_new - s_old);
                                if (dsd * (-2.0 * num + dsd * den) < -1e-12) {
                                    ds = s_new - s_old;
                                    sr[b * 16 + g] = (int8_t)s_new;
                                    float dj_new = d_all * (float)s_new;
                                    for (int k = 0; k < 16; k++) Qr[c0 + k] = dj_new * (float)lr[c0 + k];
                                }
                            }
                        }
                        sh_changed = ds;
                    }
                    __syncthreads();
                    int ds = sh_changed;
                    if (ds != 0) {
                        /* Update sh_G[j] -= sum_k (ds * d_all * l[c0+k]) * H[c0+k, j] */
                        for (int j = tid; j < K; j += blockDim.x) {
                            float acc = 0.0f;
                            for (int k = 0; k < 16; k++) {
                                int lk = (int)lr[c0 + k];
                                if (lk != 0) acc += (float)lk * H[(size_t)(c0 + k) * K + j];
                            }
                            sh_G[j] -= ((float)ds * d_all) * acc;
                        }
                    }
                    __syncthreads(); /* Unconditional barrier: protects sh_changed & sh_G */
                }
            }

            /* 2. Super-scales d_all[b] (FP16) under exact full H! */
            for (int b = 0; b < NB; b++) {
                const int c0 = b * QK_K;
                if (tid == 0) sh_d_new = d_f16_bits_to_f32(hdr[b]);
                __syncthreads();
                const float d_old = sh_d_new;
                if (!isfinite(d_old) || d_old == 0.0f) continue;
                /* Compute u[i] = s[b, i/16] * l[c0+i] across 256 threads! */
                if (tid < QK_K) {
                    float ui = (float)sr[b * 16 + (tid >> 4)] * (float)lr[c0 + tid];
                    sh_u[tid] = ui;
                    sh_num[tid] = (double)ui * (double)sh_G[c0 + tid];
                }
                __syncthreads();
                if (tid < QK_K) {
                    float ui = sh_u[tid];
                    double hv = 0.0;
                    if (ui != 0.0f) {
                        const float *Hrow = H + (size_t)(c0 + tid) * K + c0;
                        for (int m = 0; m < QK_K; m++) hv += (double)Hrow[m] * (double)sh_u[m];
                    }
                    sh_den[tid] = (double)ui * hv;
                }
                __syncthreads();
                for (int s = 128; s > 0; s >>= 1) {
                    if (tid < s) {
                        sh_num[tid] += sh_num[tid + s];
                        sh_den[tid] += sh_den[tid + s];
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    double num = sh_num[0];
                    double den = sh_den[0];
                    float dd = 0.0f;
                    float d_cur = d_old;
                    if (den > 1e-18 && isfinite(num) && isfinite(den)) {
                        uint16_t hd_new = d_f32_to_f16_bits(d_old + (float)(num / den));
                        if (hd_new != hdr[b]) {
                            float d_new = d_f16_bits_to_f32(hd_new);
                            double ddd = (double)(d_new - d_old);
                            if (isfinite(d_new) && ddd * (-2.0 * num + ddd * den) < -1e-12) {
                                hdr[b] = hd_new;
                                dd = d_new - d_old;
                                d_cur = d_new;
                            }
                        }
                    }
                    sh_scalar = dd;
                    sh_d_new = d_cur;
                }
                __syncthreads();
                const float dd = sh_scalar;
                if (dd != 0.0f) {
                    const float d_new = sh_d_new;
                    if (tid < QK_K) {
                        /* Recompute Qr exactly as CPU ds4q_dequantize_q3_k_row: (d_all * s) * l */
                        float dj_new = d_new * (float)sr[b * 16 + (tid >> 4)];
                        Qr[c0 + tid] = dj_new * (float)lr[c0 + tid];
                    }
                    for (int j = tid; j < K; j += blockDim.x) {
                        float acc = 0.0f;
                        for (int m = 0; m < QK_K; m++) {
                            float um = sh_u[m];
                            if (um != 0.0f) acc += um * H[(size_t)(c0 + m) * K + j];
                        }
                        sh_G[j] -= dd * acc;
                    }
                }
                __syncthreads(); /* Unconditional barrier: protects sh_scalar, sh_u, sh_G */
            }
        }
    }
}

/* ---- Kernel 3b: Fast Exact Per-Neuron Non-Linear Post-ReLU^2 CD for UP (Full-Hessian Regularized) ----
 * 1 CUDA block per UP output neuron j in [0..FE-1], 256 threads per block.
 * Each thread holds up to MAX_TPT calibration tokens in registers (M <= 256 * MAX_TPT) with cached
 * (hq_cur, gm_cur) so the inner proposal loop executes in pure FP32 with ZERO tanhf() calls.
 * Minimizes EXACT post-ReLU^2 loss + exact full-data N_train Hessian regularizer:
 *   L_j(q) = (1/M) sum_t (w_t * phi(q . x_t) - w_t * phi(z_fp_{t,j}))^2
 *          + nl_reg * row_phi_d2 * (w0_j - q)^T H_up (w0_j - q)
 * Every accepted move is verified against the exact non-linear + full-Hessian objective -> strict
 * monotonic descent, bit-exact deterministic tree reductions, and exact (d_all * s) * l parity.
 */
template <int MAX_TPT>
__global__ void k_q3k_up_relu2_cd(
        const uint16_t * __restrict__ X_T,      /* [LD, M] FP16 transposed */
        const float    * __restrict__ w_nl,     /* [M] router weights */
        const float    * __restrict__ Z_fp,     /* [M, FE] FP32 true pre-activations */
        const float    * __restrict__ Z_q_init, /* [M, FE] FP32 initial quant pre-activations */
        const float    * __restrict__ H_up,     /* [LD, LD] regularized full-data UP Hessian */
        const float    * __restrict__ G_init,   /* [FE, LD] = (W_up - Q_up) @ H_up */
        uint16_t       * __restrict__ hd_arr,   /* [FE, NB] */
        int8_t         * __restrict__ s_arr,    /* [FE, NB, 16] */
        int8_t         * __restrict__ l_arr,    /* [FE, LD] */
        float          * __restrict__ Q_arr,    /* [FE, LD] */
        int FE, int LD, int M, float clamp_scale,
        int n_sweeps, int polish_scales, float nl_reg) {
    extern __shared__ float sh_G[]; /* [LD] = (W0[j,:] - Q[j,:]) @ H_up */
    __shared__ double sh_num[256];
    __shared__ double sh_den[256];
    __shared__ float  sh_reg_scale;
    __shared__ float  sh_dj;
    __shared__ float  sh_qold;
    __shared__ float  sh_dq;
    __shared__ float  sh_d_new;
    __shared__ int    sh_lold;
    __shared__ int    sh_lcand;
    __shared__ int    sh_accept;
    __shared__ float  sh_u[QK_K];
    __shared__ int8_t sh_l16[16];

    const int j = blockIdx.x;
    if (j >= FE) return;
    const int tid = threadIdx.x;
    const int NB = LD / QK_K;
    const double inv_M = (M > 0) ? (1.0 / (double)M) : 0.0;

    /* Load full-Hessian gradient G_init[j, 0..LD-1] into shared memory */
    const float *Gr = G_init + (size_t)j * LD;
    for (int c = tid; c < LD; c += blockDim.x) {
        float v = Gr[c];
        sh_G[c] = isfinite(v) ? v : 0.0f;
    }

    float zq[MAX_TPT];
    float hfp[MAX_TPT];
    float gfp[MAX_TPT];
    float wt[MAX_TPT];
    float hq_cur[MAX_TPT];
    float gm_cur[MAX_TPT];

    float loc_g2 = 0.0f;
    float loc_w2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_TPT; k++) {
        int t = tid + (k << 8);
        if (t < M) {
            float w = w_nl[t];
            if (!isfinite(w)) w = 0.0f;
            float z0 = Z_fp[(size_t)t * FE + j];
            float z1 = Z_q_init[(size_t)t * FE + j];
            if (!isfinite(z0)) z0 = 0.0f;
            if (!isfinite(z1)) z1 = 0.0f;
            float hf = w * d_sqrelu(z0, clamp_scale);
            float gf = w * d_sqrelu_deriv(z0, clamp_scale);
            float hq = w * d_sqrelu(z1, clamp_scale);
            float gq = w * d_sqrelu_deriv(z1, clamp_scale);
            wt[k]     = w;
            zq[k]     = z1;
            hfp[k]    = hf;
            gfp[k]    = gf;
            hq_cur[k] = hq;
            gm_cur[k] = (gq > 0.0f && gf > 0.0f) ? (0.5f * (gq + gf)) : (gq > gf ? gq : gf);
            loc_g2   += gf * gf;
            loc_w2   += w * w;
        } else {
            wt[k] = 0.0f; zq[k] = 0.0f; hfp[k] = 0.0f; gfp[k] = 0.0f; hq_cur[k] = 0.0f; gm_cur[k] = 0.0f;
        }
    }
    sh_num[tid] = (double)loc_g2;
    sh_den[tid] = (double)loc_w2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sh_num[tid] += sh_num[tid + s];
            sh_den[tid] += sh_den[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double rpd2 = (sh_den[0] > 1e-18) ? (sh_num[0] / sh_den[0]) : 0.0;
        double rs = (double)nl_reg * rpd2;
        sh_reg_scale = (isfinite(rs) && rs > 0.0) ? (float)rs : 0.0f;
    }
    __syncthreads();
    const double reg_scale = (double)sh_reg_scale;

    uint16_t *hdr = hd_arr + (size_t)j * NB;
    int8_t   *sr  = s_arr  + (size_t)j * NB * 16;
    int8_t   *lr  = l_arr  + (size_t)j * LD;
    float    *Qr  = Q_arr  + (size_t)j * LD;

    for (int sweep = 0; sweep < n_sweeps; sweep++) {
        const int rev = (sweep & 1);
        for (int step = 0; step < LD; step++) {
            const int c = rev ? (LD - 1 - step) : step;
            if (tid == 0) {
                const int b = c >> 8;
                const int g = (c >> 4) & 15;
                const float d_all = d_f16_bits_to_f32(hdr[b]);
                sh_dj   = d_all * (float)sr[b * 16 + g];
                sh_lold = (int)lr[c];
                sh_qold = Qr[c];
            }
            __syncthreads();

            const float dj = sh_dj;
            if (isfinite(dj) && dj != 0.0f) {
                float xc[MAX_TPT];
                float lnum = 0.0f, lden = 0.0f;
                const uint16_t *Xrow = X_T + (size_t)c * M;
                #pragma unroll
                for (int k = 0; k < MAX_TPT; k++) {
                    int t = tid + (k << 8);
                    if (t < M) {
                        __half h = *reinterpret_cast<const __half *>(&Xrow[t]);
                        float x = __half2float(h);
                        xc[k] = x;
                        float gm = gm_cur[k];
                        if (gm > 0.0f) {
                            float gx = gm * x;
                            lnum += (hfp[k] - hq_cur[k]) * gx;
                            lden += gx * gx;
                        }
                    } else {
                        xc[k] = 0.0f;
                    }
                }
                sh_num[tid] = (double)lnum;
                sh_den[tid] = (double)lden;
                __syncthreads();
                for (int s = 128; s > 0; s >>= 1) {
                    if (tid < s) {
                        sh_num[tid] += sh_num[tid + s];
                        sh_den[tid] += sh_den[tid + s];
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    const double hcc = (double)H_up[(size_t)c * LD + c];
                    const double gc  = (double)sh_G[c];
                    const double num_tot = sh_num[0] * inv_M + reg_scale * gc;
                    const double den_tot = sh_den[0] * inv_M + reg_scale * hcc;
                    int lc = sh_lold;
                    if (den_tot > 1e-18 && isfinite(num_tot) && isfinite(den_tot)) {
                        lc = d_clamped_nearest_int((sh_qold + (float)(num_tot / den_tot)) / dj, -4, 3);
                    }
                    sh_lcand = lc;
                }
                __syncthreads();

                const int l_old = sh_lold;
                const int l_cand0 = sh_lcand;
                if (l_cand0 != l_old) {
                    const int n_try = (abs(l_cand0 - l_old) > 1) ? 2 : 1;
                    for (int tr = 0; tr < n_try; tr++) {
                        const int l_try = (tr == 0) ? l_cand0 : (l_old + (l_cand0 > l_old ? 1 : -1));
                        const float q_try = dj * (float)l_try;
                        const float dq_try = q_try - sh_qold;
                        float dL_loc = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < MAX_TPT; k++) {
                            int t = tid + (k << 8);
                            if (t < M) {
                                float zn  = zq[k] + dq_try * xc[k];
                                float h_n = wt[k] * d_sqrelu(zn, clamp_scale);
                                float eo  = hq_cur[k] - hfp[k];
                                float en  = h_n - hfp[k];
                                dL_loc += (en * en - eo * eo);
                            }
                        }
                        sh_num[tid] = (double)dL_loc;
                        __syncthreads();
                        for (int s = 128; s > 0; s >>= 1) {
                            if (tid < s) sh_num[tid] += sh_num[tid + s];
                            __syncthreads();
                        }
                        if (tid == 0) {
                            const double hcc = (double)H_up[(size_t)c * LD + c];
                            const double gc  = (double)sh_G[c];
                            const double dqd = (double)dq_try;
                            const double dL_reg = reg_scale * dqd * (-2.0 * gc + dqd * hcc);
                            const double dL_tot = sh_num[0] * inv_M + dL_reg;
                            if (isfinite(dL_tot) && dL_tot < -1e-12) {
                                lr[c] = (int8_t)l_try;
                                Qr[c] = q_try;
                                sh_dq = dq_try;
                                sh_accept = 1;
                            } else {
                                sh_accept = 0;
                            }
                        }
                        __syncthreads();
                        if (sh_accept) {
                            const float dq_acc = sh_dq;
                            #pragma unroll
                            for (int k = 0; k < MAX_TPT; k++) {
                                int t = tid + (k << 8);
                                if (t < M) {
                                    float zn = zq[k] + dq_acc * xc[k];
                                    zq[k] = zn;
                                    float w  = wt[k];
                                    float hq = w * d_sqrelu(zn, clamp_scale);
                                    float gq = w * d_sqrelu_deriv(zn, clamp_scale);
                                    float g0 = gfp[k];
                                    hq_cur[k] = hq;
                                    gm_cur[k] = (gq > 0.0f && g0 > 0.0f) ? (0.5f * (gq + g0)) : (gq > g0 ? gq : g0);
                                }
                            }
                            const float *Hrow = H_up + (size_t)c * LD;
                            for (int col = tid; col < LD; col += blockDim.x) {
                                sh_G[col] -= dq_acc * Hrow[col];
                            }
                            __syncthreads();
                            break;
                        }
                        __syncthreads();
                    }
                }
            }
            __syncthreads();
        }

        /* Optional sub-scale polishing under exact non-linear ReLU^2 + full-Hessian objective */
        if (polish_scales >= 1) {
            for (int b = 0; b < NB; b++) {
                if (tid == 0) sh_d_new = d_f16_bits_to_f32(hdr[b]);
                __syncthreads();
                const float d_all = sh_d_new;
                if (!isfinite(d_all) || d_all == 0.0f) { __syncthreads(); continue; }
                for (int g = 0; g < 16; g++) {
                    const int c0 = b * QK_K + g * 16;
                    if (tid < 16) sh_l16[tid] = lr[c0 + tid];
                    if (tid == 0) sh_lold = (int)sr[b * 16 + g];
                    __syncthreads();

                    float uk[MAX_TPT];
                    #pragma unroll
                    for (int k = 0; k < MAX_TPT; k++) uk[k] = 0.0f;
                    for (int m = 0; m < 16; m++) {
                        int lm = (int)sh_l16[m];
                        if (lm == 0) continue;
                        float flm = (float)lm;
                        const uint16_t *Xrow = X_T + (size_t)(c0 + m) * M;
                        #pragma unroll
                        for (int k = 0; k < MAX_TPT; k++) {
                            int t = tid + (k << 8);
                            if (t < M) {
                                __half h = *reinterpret_cast<const __half *>(&Xrow[t]);
                                uk[k] += flm * __half2float(h);
                            }
                        }
                    }
                    float lnum = 0.0f, lden = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < MAX_TPT; k++) {
                        int t = tid + (k << 8);
                        if (t < M) {
                            uk[k] *= d_all;
                            float gm = gm_cur[k];
                            if (gm > 0.0f) {
                                float gu = gm * uk[k];
                                lnum += (hfp[k] - hq_cur[k]) * gu;
                                lden += gu * gu;
                            }
                        }
                    }
                    sh_num[tid] = (double)lnum;
                    sh_den[tid] = (double)lden;
                    __syncthreads();
                    for (int s = 128; s > 0; s >>= 1) {
                        if (tid < s) {
                            sh_num[tid] += sh_num[tid + s];
                            sh_den[tid] += sh_den[tid + s];
                        }
                        __syncthreads();
                    }
                    if (tid == 0) {
                        double reg_num = 0.0, reg_den = 0.0;
                        float v16[16];
                        for (int m = 0; m < 16; m++) {
                            v16[m] = d_all * (float)sh_l16[m];
                            reg_num += (double)v16[m] * (double)sh_G[c0 + m];
                        }
                        for (int m = 0; m < 16; m++) {
                            if (v16[m] == 0.0f) continue;
                            const float *Hrow = H_up + (size_t)(c0 + m) * LD + c0;
                            double hv = 0.0;
                            for (int p = 0; p < 16; p++) hv += (double)Hrow[p] * (double)v16[p];
                            reg_den += (double)v16[m] * hv;
                        }
                        double num_tot = sh_num[0] * inv_M + reg_scale * reg_num;
                        double den_tot = sh_den[0] * inv_M + reg_scale * reg_den;
                        int sc = sh_lold;
                        if (den_tot > 1e-18 && isfinite(num_tot) && isfinite(den_tot)) {
                            sc = d_clamped_nearest_int((float)sh_lold + (float)(num_tot / den_tot), -32, 31);
                        }
                        sh_lcand = sc;
                        sh_num[1] = reg_num;
                        sh_den[1] = reg_den;
                    }
                    __syncthreads();

                    const int s_old = sh_lold;
                    const int s_cand = sh_lcand;
                    if (s_cand != s_old) {
                        const float ds_f = (float)(s_cand - s_old);
                        const double saved_rnum = sh_num[1];
                        const double saved_rden = sh_den[1];
                        __syncthreads();
                        float dL_loc = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < MAX_TPT; k++) {
                            int t = tid + (k << 8);
                            if (t < M) {
                                float zn  = zq[k] + ds_f * uk[k];
                                float h_n = wt[k] * d_sqrelu(zn, clamp_scale);
                                float eo  = hq_cur[k] - hfp[k];
                                float en  = h_n - hfp[k];
                                dL_loc += (en * en - eo * eo);
                            }
                        }
                        sh_num[tid] = (double)dL_loc;
                        __syncthreads();
                        for (int s = 128; s > 0; s >>= 1) {
                            if (tid < s) sh_num[tid] += sh_num[tid + s];
                            __syncthreads();
                        }
                        if (tid == 0) {
                            double dsd = (double)(s_cand - s_old);
                            double dL_reg = reg_scale * dsd * (-2.0 * saved_rnum + dsd * saved_rden);
                            double dL_tot = sh_num[0] * inv_M + dL_reg;
                            if (isfinite(dL_tot) && dL_tot < -1e-12) {
                                sr[b * 16 + g] = (int8_t)s_cand;
                                float dj_new = d_all * (float)s_cand;
                                for (int m = 0; m < 16; m++) Qr[c0 + m] = dj_new * (float)sh_l16[m];
                                sh_accept = 1;
                            } else {
                                sh_accept = 0;
                            }
                        }
                        __syncthreads();
                        if (sh_accept) {
                            #pragma unroll
                            for (int k = 0; k < MAX_TPT; k++) {
                                int t = tid + (k << 8);
                                if (t < M) {
                                    float zn = zq[k] + ds_f * uk[k];
                                    zq[k] = zn;
                                    float w  = wt[k];
                                    float hq = w * d_sqrelu(zn, clamp_scale);
                                    float gq = w * d_sqrelu_deriv(zn, clamp_scale);
                                    float g0 = gfp[k];
                                    hq_cur[k] = hq;
                                    gm_cur[k] = (gq > 0.0f && g0 > 0.0f) ? (0.5f * (gq + g0)) : (gq > g0 ? gq : g0);
                                }
                            }
                            for (int col = tid; col < LD; col += blockDim.x) {
                                float acc = 0.0f;
                                for (int m = 0; m < 16; m++) {
                                    int lm = (int)sh_l16[m];
                                    if (lm != 0) acc += (float)lm * H_up[(size_t)(c0 + m) * LD + col];
                                }
                                sh_G[col] -= (ds_f * d_all) * acc;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        /* Optional super-scale polishing under exact non-linear ReLU^2 + full-Hessian objective */
        if (polish_scales >= 2) {
            for (int b = 0; b < NB; b++) {
                const int c0 = b * QK_K;
                if (tid == 0) sh_d_new = d_f16_bits_to_f32(hdr[b]);
                sh_u[tid] = (float)sr[b * 16 + (tid >> 4)] * (float)lr[c0 + tid];
                __syncthreads();
                const float d_old = sh_d_new;
                if (!isfinite(d_old) || d_old == 0.0f) { __syncthreads(); continue; }

                float uk[MAX_TPT];
                #pragma unroll
                for (int k = 0; k < MAX_TPT; k++) uk[k] = 0.0f;
                for (int m = 0; m < QK_K; m++) {
                    float um = sh_u[m];
                    if (um == 0.0f) continue;
                    const uint16_t *Xrow = X_T + (size_t)(c0 + m) * M;
                    #pragma unroll
                    for (int k = 0; k < MAX_TPT; k++) {
                        int t = tid + (k << 8);
                        if (t < M) {
                            __half h = *reinterpret_cast<const __half *>(&Xrow[t]);
                            uk[k] += um * __half2float(h);
                        }
                    }
                }
                float lnum = 0.0f, lden = 0.0f;
                #pragma unroll
                for (int k = 0; k < MAX_TPT; k++) {
                    int t = tid + (k << 8);
                    if (t < M) {
                        float gm = gm_cur[k];
                        if (gm > 0.0f) {
                            float gu = gm * uk[k];
                            lnum += (hfp[k] - hq_cur[k]) * gu;
                            lden += gu * gu;
                        }
                    }
                }
                /* Full-Hessian reg term for u[0..255]: rnum = u^T G_b, rden = u^T H_bb u */
                float ui = sh_u[tid];
                double rnum_t = (double)ui * (double)sh_G[c0 + tid];
                double rden_t = 0.0;
                if (ui != 0.0f) {
                    const float *Hrow = H_up + (size_t)(c0 + tid) * LD + c0;
                    double hv = 0.0;
                    for (int m = 0; m < QK_K; m++) hv += (double)Hrow[m] * (double)sh_u[m];
                    rden_t = (double)ui * hv;
                }
                sh_num[tid] = (double)lnum * inv_M + reg_scale * rnum_t;
                sh_den[tid] = (double)lden * inv_M + reg_scale * rden_t;
                __syncthreads();
                for (int s = 128; s > 0; s >>= 1) {
                    if (tid < s) {
                        sh_num[tid] += sh_num[tid + s];
                        sh_den[tid] += sh_den[tid + s];
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    double num_tot = sh_num[0];
                    double den_tot = sh_den[0];
                    uint16_t hd_cand = hdr[b];
                    if (den_tot > 1e-18 && isfinite(num_tot) && isfinite(den_tot)) {
                        hd_cand = d_f32_to_f16_bits(d_old + (float)(num_tot / den_tot));
                    }
                    sh_lcand = (int)hd_cand;
                    sh_lold  = (int)hdr[b];
                }
                __syncthreads();

                if (sh_lcand != sh_lold) {
                    const uint16_t hd_cand = (uint16_t)sh_lcand;
                    const float d_cand = d_f16_bits_to_f32(hd_cand);
                    const float dd = d_cand - d_old;
                    float dL_loc = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < MAX_TPT; k++) {
                        int t = tid + (k << 8);
                        if (t < M) {
                            float zn  = zq[k] + dd * uk[k];
                            float h_n = wt[k] * d_sqrelu(zn, clamp_scale);
                            float eo  = hq_cur[k] - hfp[k];
                            float en  = h_n - hfp[k];
                            dL_loc += (en * en - eo * eo);
                        }
                    }
                    double ddd = (double)dd;
                    sh_num[tid] = (double)dL_loc * inv_M + reg_scale * ddd * (-2.0 * rnum_t + ddd * rden_t);
                    __syncthreads();
                    for (int s = 128; s > 0; s >>= 1) {
                        if (tid < s) sh_num[tid] += sh_num[tid + s];
                        __syncthreads();
                    }
                    if (tid == 0) {
                        if (isfinite(d_cand) && isfinite(sh_num[0]) && sh_num[0] < -1e-12) {
                            hdr[b] = hd_cand;
                            sh_d_new = d_cand;
                            sh_accept = 1;
                        } else {
                            sh_accept = 0;
                        }
                    }
                    __syncthreads();
                    if (sh_accept) {
                        const float d_new = sh_d_new;
                        float dj_new = d_new * (float)sr[b * 16 + (tid >> 4)];
                        Qr[c0 + tid] = dj_new * (float)lr[c0 + tid];
                        #pragma unroll
                        for (int k = 0; k < MAX_TPT; k++) {
                            int t = tid + (k << 8);
                            if (t < M) {
                                float zn = zq[k] + dd * uk[k];
                                zq[k] = zn;
                                float w  = wt[k];
                                float hq = w * d_sqrelu(zn, clamp_scale);
                                float gq = w * d_sqrelu_deriv(zn, clamp_scale);
                                float g0 = gfp[k];
                                hq_cur[k] = hq;
                                gm_cur[k] = (gq > 0.0f && g0 > 0.0f) ? (0.5f * (gq + g0)) : (gq > g0 ? gq : g0);
                            }
                        }
                        for (int col = tid; col < LD; col += blockDim.x) {
                            float acc = 0.0f;
                            for (int m = 0; m < QK_K; m++) {
                                float um = sh_u[m];
                                if (um != 0.0f) acc += um * H_up[(size_t)(c0 + m) * LD + col];
                            }
                            sh_G[col] -= dd * acc;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* ---- Kernel 4: Pack (hd, scales[16], l[256]) into exact GGML block_q3_K (110 bytes) ---- */
__device__ __forceinline__ void d_pack_scale(uint8_t *sc_out, int j, int l) {
    if (j < 8) sc_out[j] = (uint8_t)(l & 0xF);
    else sc_out[j - 8] |= (uint8_t)((l & 0xF) << 4);
    l >>= 4;
    sc_out[(j % 4) + 8] |= (uint8_t)(l << (2 * (j / 4)));
}

__global__ void k_pack_q3k(
        const uint16_t * __restrict__ hd_arr,
        const int8_t   * __restrict__ s_arr,
        const int8_t   * __restrict__ l_arr,
        uint8_t        * __restrict__ dst_blocks,
        int R, int K) {
    const int NB = K / QK_K;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * NB) return;
    const int r = idx / NB;
    const int b = idx % NB;

    uint8_t *y = dst_blocks + (size_t)idx * Q3K_BLOCK_BYTES;
    const uint16_t hd = hd_arr[idx];
    const int8_t *s = s_arr + (size_t)idx * 16;
    const int8_t *l_in = l_arr + (size_t)r * K + b * QK_K;

    /* Pack scales[12] + f16 d */
    uint8_t *sc_out = y + 96;
    #pragma unroll
    for (int i = 0; i < 12; i++) sc_out[i] = 0;
    for (int j = 0; j < 16; j++) {
        int sv = (int)s[j];
        if (sv < -32) sv = -32;
        if (sv > 31) sv = 31;
        d_pack_scale(sc_out, j, sv + 32);
    }
    y[108] = (uint8_t)(hd & 0xFF);
    y[109] = (uint8_t)(hd >> 8);

    /* Pack hmask[32] and qs[64] (exact match to gguf-tools/quants.c) */
    uint8_t L[QK_K];
    uint8_t *hmask = y;
    #pragma unroll
    for (int i = 0; i < 32; i++) hmask[i] = 0;
    int m = 0;
    uint8_t hm = 1;
    for (int j = 0; j < QK_K; j++) {
        int lv = (int)l_in[j];
        if (lv < -4) lv = -4;
        if (lv > 3) lv = 3;
        int Lu = lv + 4;
        if (Lu > 3) {
            hmask[m] |= hm;
            Lu -= 4;
        }
        L[j] = (uint8_t)Lu;
        if (++m == 32) { m = 0; hm <<= 1; }
    }
    uint8_t *qs = y + 32;
    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; l++) {
            qs[j / 4 + l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 2) |
                                      (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }
}

/* ---- Persistent GPU Workspace Context ---- */
typedef struct {
    cublasHandle_t     cublas;
    cusolverDnHandle_t cusolver;
    int LD, FE, max_chunk_tok;

    /* Device buffers */
    uint8_t  *d_mx_packed; /* max(FE*LD/2, LD*FE/2) */
    uint8_t  *d_mx_scales; /* max(FE*LD/32, LD*FE/32) */
    float    *d_W_up;      /* [FE, LD] original MXFP4 dequantized */
    float    *d_W_dn;      /* [LD, FE] original MXFP4 dequantized */
    float    *d_W_dn_adj;  /* [LD, FE] GPTAQ adjusted DOWN target (dedicated, no aliasing!) */
    float    *d_W_work;    /* max(FE*LD, LD*FE) working copy for GPTQ */
    float    *d_Q_up;      /* [FE, LD] quantized UP */
    float    *d_Q_dn;      /* [LD, FE] quantized DOWN */
    float    *d_G;         /* max(FE*LD, LD*FE) CD gradient */
    float    *d_E_B;       /* max(FE, LD) * 256 */

    uint16_t *d_hd;        /* max(FE*(LD/256), LD*(FE/256)) */
    int8_t   *d_s;         /* * 16 */
    int8_t   *d_l;         /* FE * LD */
    uint8_t  *d_q3k;       /* max Q3K bytes per expert */

    float    *d_H;         /* [FE, FE] (reused for LD*LD and FE*FE) */
    float    *d_Hinv;      /* [FE, FE] */
    float    *d_C_cross;   /* [FE, FE] for GPTAQ cross covariance */
    float    *d_diag;      /* [FE] */
    float    *d_sol_work;  /* cuSOLVER workspace */
    int       sol_lwork;
    int      *d_dev_info;

    /* Activation chunk buffers */
    uint16_t *d_lat_fp16;  /* [max_chunk_tok, LD] */
    float    *d_w_route;   /* [max_chunk_tok] */
    float    *d_X;         /* [max_chunk_tok, LD] */
    float    *d_X_raw;     /* [max_chunk_tok, LD] unweighted for forward */
    float    *d_H_fp;      /* [max_chunk_tok, FE] */
    float    *d_H_q;       /* [max_chunk_tok, FE] */
    float    *d_Y_fp;      /* [max_chunk_tok, LD] for val */
    float    *d_Y_q;       /* [max_chunk_tok, LD] for val */
    double   *d_val_acc;   /* [2] num, den */

    /* v2 buffers: ReLU^2-aware UP + layer-shared UP Hessian prior */
    float    *d_H_layer_up;   /* [LD, LD] layer-shared latent Hessian */
    double    layer_up_trace;
    int       has_layer_prior;
    float    *d_dn_col_norm2; /* [FE] */
    float    *d_w_eff;        /* [max_chunk_tok] */
    float    *d_diag_x2;      /* [LD] */
    uint16_t *d_X_T;          /* [LD, max_chunk_tok] */
    uint16_t *h_nl_lat;       /* host staging [max_chunk_tok, LD] */
    float    *h_nl_w;         /* host staging [max_chunk_tok] */
} m5_gptq_ctx;

typedef struct {
    int   up_relu2_jac_w;      /* 0=off, 1=ReLU2 Jacobian weighted H_up, 2=ReLU2+W_dn norm weighted H_up */
    int   up_nl_sweeps;        /* 0=off, >0 = exact per-neuron non-linear ReLU2 CD sweeps on UP */
    int   up_nl_max_tok;       /* max tokens for UP NL-CD (<= max_chunk_tok, e.g. 2048 or 4096) */
    int   up_nl_polish_scales; /* 0=quants only, 1=+sub-scales, 2=+sub-scales+super-scales */
    float up_nl_reg;           /* scale-matched L2 reg for UP NL-CD (e.g. 0.01) */
    float layer_prior_tau;     /* Empirical-Bayes pseudo-count for layer-shared UP Hessian (0=off) */
    int   gptaq_min_n;         /* minimum N_train for GPTAQ (legacy=2048, v2 e.g. 32) */
    float gptaq_c_shrink;      /* off-diagonal shrinkage c for C_cross: beta=c*FE/(N+c*FE) (0=off) */
    float gptaq_damp;          /* extra ridge for GPTAQ solve: damp * (FE / max(N,1)) * mean_d_dn (0=off) */
    float gptaq_n0;            /* smooth alpha_eff = alpha * N / (N + n0) (0=off) */
} m5_gptq_v2_cfg;

static m5_gptq_ctx *g_ctx = NULL;

extern "C" int m5_gptq_init(int LD, int FE, int max_chunk_tok) {
    if (LD <= 0 || FE <= 0 || max_chunk_tok <= 0 || (LD % QK_K) != 0 || (FE % QK_K) != 0) {
        fprintf(stderr, "m5_gptq_init: invalid dims LD=%d FE=%d max_chunk_tok=%d\n", LD, FE, max_chunk_tok);
        return -1;
    }
    if (g_ctx) return 0;
    m5_gptq_ctx *c = (m5_gptq_ctx *)calloc(1, sizeof(m5_gptq_ctx));
    if (!c) return -1;
    c->LD = LD;
    c->FE = FE;
    c->max_chunk_tok = max_chunk_tok;

    CUBLAS_CHECK(cublasCreate(&c->cublas));
    /* Enable TF32 Tensor Cores for fast large GEMMs (H = X^T X, Z = X W^T) — FP32 accumulation! */
    cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    CUSOLVER_CHECK(cusolverDnCreate(&c->cusolver));

    const size_t nW = (size_t)FE * LD;
    const size_t maxR = (size_t)(FE > LD ? FE : LD);
    const size_t maxK = (size_t)(FE > LD ? FE : LD);
    const size_t maxNB = nW / QK_K;

    CUDA_CHECK(cudaMalloc(&c->d_mx_packed, nW / 2));
    CUDA_CHECK(cudaMalloc(&c->d_mx_scales, nW / 32));
    CUDA_CHECK(cudaMalloc(&c->d_W_up,     nW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_W_dn,     nW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_W_dn_adj, nW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_W_work,   nW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_Q_up,   nW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_Q_dn,   nW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_G,      nW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_E_B,    maxR * QK_K * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&c->d_hd,  maxNB * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&c->d_s,   maxNB * 16 * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&c->d_l,   nW * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&c->d_q3k, maxNB * Q3K_BLOCK_BYTES));

    CUDA_CHECK(cudaMalloc(&c->d_H,       maxK * maxK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_Hinv,    maxK * maxK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_C_cross, maxK * maxK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_diag,    maxK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_dev_info, sizeof(int)));

    int lwork = 0;
    CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(c->cusolver, CUBLAS_FILL_MODE_LOWER, (int)maxK, c->d_H, (int)maxK, &lwork));
    c->sol_lwork = lwork;
    CUDA_CHECK(cudaMalloc(&c->d_sol_work, (size_t)lwork * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&c->d_lat_fp16, (size_t)max_chunk_tok * LD * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&c->d_w_route,  (size_t)max_chunk_tok * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_X,        (size_t)max_chunk_tok * LD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_X_raw,    (size_t)max_chunk_tok * LD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_H_fp,     (size_t)max_chunk_tok * FE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_H_q,      (size_t)max_chunk_tok * FE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_Y_fp,     (size_t)max_chunk_tok * LD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_Y_q,      (size_t)max_chunk_tok * LD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_val_acc,  2 * sizeof(double)));

    CUDA_CHECK(cudaMalloc(&c->d_H_layer_up,   (size_t)LD * LD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_dn_col_norm2, (size_t)FE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_w_eff,        (size_t)max_chunk_tok * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_diag_x2,      (size_t)LD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_X_T,          (size_t)LD * max_chunk_tok * sizeof(uint16_t)));
    c->h_nl_lat = (uint16_t *)malloc((size_t)max_chunk_tok * LD * sizeof(uint16_t));
    c->h_nl_w   = (float *)malloc((size_t)max_chunk_tok * sizeof(float));
    if (!c->h_nl_lat || !c->h_nl_w) {
        fprintf(stderr, "m5_gptq_init: host staging alloc failed\n");
        return -1;
    }
    c->has_layer_prior = 0;
    c->layer_up_trace = 0.0;

    g_ctx = c;
    return 0;
}

extern "C" void m5_gptq_free(void) {
    if (!g_ctx) return;
    m5_gptq_ctx *c = g_ctx;
    cudaFree(c->d_mx_packed); cudaFree(c->d_mx_scales);
    cudaFree(c->d_W_up); cudaFree(c->d_W_dn); cudaFree(c->d_W_dn_adj); cudaFree(c->d_W_work);
    cudaFree(c->d_Q_up); cudaFree(c->d_Q_dn); cudaFree(c->d_G); cudaFree(c->d_E_B);
    cudaFree(c->d_hd); cudaFree(c->d_s); cudaFree(c->d_l); cudaFree(c->d_q3k);
    cudaFree(c->d_H); cudaFree(c->d_Hinv); cudaFree(c->d_C_cross); cudaFree(c->d_diag);
    cudaFree(c->d_sol_work); cudaFree(c->d_dev_info);
    cudaFree(c->d_lat_fp16); cudaFree(c->d_w_route);
    cudaFree(c->d_X); cudaFree(c->d_X_raw);
    cudaFree(c->d_H_fp); cudaFree(c->d_H_q);
    cudaFree(c->d_Y_fp); cudaFree(c->d_Y_q); cudaFree(c->d_val_acc);
    cudaFree(c->d_H_layer_up); cudaFree(c->d_dn_col_norm2); cudaFree(c->d_w_eff);
    cudaFree(c->d_diag_x2); cudaFree(c->d_X_T);
    free(c->h_nl_lat); free(c->h_nl_w);
    cusolverDnDestroy(c->cusolver);
    cublasDestroy(c->cublas);
    free(c);
    g_ctx = NULL;
}

/* ---- Core matrix quantizer: W0[R, K] + H_reg[K, K] -> Q[R, K] + Q3_K bytes ----
 * If use_gptq == 0: diagonal-only optimal Q3_K using diag_H (exact imatrix OPT=1).
 * If use_gptq == 1: Cholesky(H^{-1}) -> column-wise GPTQ + optional CD + scale polish.
 */
static int quantize_matrix_gpu(
        m5_gptq_ctx *c,
        const float *d_W0,      /* [R, K] */
        float *d_H,             /* [K, K] regularized SPD Hessian (preserved!) */
        const float *d_diag_H,  /* [K] */
        float *d_Q,             /* [R, K] output dequantized */
        uint8_t *h_q3k_out,     /* host output Q3_K bytes (may be NULL in val-only mode) */
        int R, int K,
        int use_gptq,
        int dynamic_subscale,
        int use_schur_diag_w,
        int cd_sweeps,
        int polish_scales) {
    const int NB = K / QK_K;
    const size_t nW = (size_t)R * K;

    if (!use_gptq) {
        int tot_blk = R * NB;
        k_q3k_diag_opt<<<(tot_blk + 255) / 256, 256>>>(
            d_W0, d_diag_H, c->d_hd, c->d_s, c->d_l, d_Q, R, K);
        CUDA_CHECK(cudaGetLastError());
    } else {
        /* 1. Compute U = chol(H^{-1})^T (row-major upper triangular, U^T U = H^{-1})
         *    Step 1a: L_col = chol(H) via potrf(LOWER) on a copy in d_Hinv */
        CUDA_CHECK(cudaMemcpy(c->d_Hinv, d_H, (size_t)K * K * sizeof(float), cudaMemcpyDeviceToDevice));
        /* Use exact FP32 (not TF32) for triangular solves / Cholesky inversion */
        cublasSetMathMode(c->cublas, CUBLAS_DEFAULT_MATH);
        CUSOLVER_CHECK(cusolverDnSpotrf(c->cusolver, CUBLAS_FILL_MODE_LOWER, K, c->d_Hinv, K,
                                        c->d_sol_work, c->sol_lwork, c->d_dev_info));
        int h_info = 0;
        CUDA_CHECK(cudaMemcpy(&h_info, c->d_dev_info, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_info != 0) {
            /* Fallback to diagonal optimal Q3_K if numerical failure */
            fprintf(stderr, "WARN: potrf(H) failed info=%d (K=%d), falling back to diag opt\n", h_info, K);
            cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
            int tot_blk = R * NB;
            k_q3k_diag_opt<<<(tot_blk + 255) / 256, 256>>>(
                d_W0, d_diag_H, c->d_hd, c->d_s, c->d_l, d_Q, R, K);
            goto pack_and_return;
        }
        /* Step 1b: Solve L_col * X = I -> X = L_col^{-1} stored in d_C_cross (Wait: don't clobber d_C_cross!
         * Note: d_C_cross is not needed once W0 has already been adjusted before calling quantize_matrix_gpu.) */
        k_set_identity<<<((size_t)K * K + 255) / 256, 256>>>(c->d_C_cross, K);
        const float one = 1.0f, zero = 0.0f;
        CUBLAS_CHECK(cublasStrsm(c->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                                 CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, K, K, &one,
                                 c->d_Hinv, K, c->d_C_cross, K));
        /* Step 1c: H^{-1} = X^T * X (in col-major: X^T * X) stored in d_Hinv */
        CUBLAS_CHECK(cublasSsyrk(c->cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                                 K, K, &one, c->d_C_cross, K, &zero, c->d_Hinv, K));
        /* Step 1d: Cholesky of H^{-1} (LOWER col-major = UPPER row-major U, U^T U = H^{-1}!) */
        CUSOLVER_CHECK(cusolverDnSpotrf(c->cusolver, CUBLAS_FILL_MODE_LOWER, K, c->d_Hinv, K,
                                        c->d_sol_work, c->sol_lwork, c->d_dev_info));
        CUDA_CHECK(cudaMemcpy(&h_info, c->d_dev_info, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_info != 0) {
            fprintf(stderr, "WARN: potrf(Hinv) failed info=%d (K=%d), falling back to diag opt\n", h_info, K);
            cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
            int tot_blk = R * NB;
            k_q3k_diag_opt<<<(tot_blk + 255) / 256, 256>>>(
                d_W0, d_diag_H, c->d_hd, c->d_s, c->d_l, d_Q, R, K);
            goto pack_and_return;
        }
        k_zero_lower_rowmajor<<<((size_t)K * K + 255) / 256, 256>>>(c->d_Hinv, K);

        /* Compute per-column importance weights for Q3_K scale search */
        const float *d_w_col = d_diag_H;
        if (use_schur_diag_w) {
            k_extract_inv_u2<<<(K + 255) / 256, 256>>>(c->d_Hinv, c->d_C_cross, K);
            d_w_col = c->d_C_cross;
        }

        /* 2. Copy W0 -> d_W_work and run block-256 GPTQ */
        CUDA_CHECK(cudaMemcpy(c->d_W_work, d_W0, nW * sizeof(float), cudaMemcpyDeviceToDevice));
        const float neg_one = -1.0f;
        for (int b = 0; b < NB; b++) {
            k_q3k_gptq_superblock<<<(R + 127) / 128, 128>>>(
                c->d_W_work, c->d_Hinv, d_w_col, c->d_E_B,
                c->d_hd, c->d_s, c->d_l, d_Q, R, K, b, dynamic_subscale);
            CUDA_CHECK(cudaGetLastError());

            const int c_next = (b + 1) * QK_K;
            const int K_rem = K - c_next;
            if (K_rem > 0) {
                /* Row-major: W_work[:, c_next:K] -= E_B[R, 256] @ U[c0:c0+256, c_next:K]
                 * Col-major: W_rem^T[K_rem, R] -= U_rem^T[K_rem, 256] @ E_B^T[256, R] */
                CUBLAS_CHECK(cublasSgemm(
                    c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    K_rem, R, QK_K,
                    &neg_one,
                    c->d_Hinv + (size_t)(b * QK_K) * K + c_next, K,
                    c->d_E_B, QK_K,
                    &one,
                    c->d_W_work + c_next, K));
            }
        }

        /* 3. Optional Post-GPTQ Exact Full-Hessian Coordinate Descent + Scale Polishing */
        if (cd_sweeps > 0) {
            /* Compute residual R_err = W0 - Q in d_W_work, then G = R_err @ H in d_G */
            CUDA_CHECK(cudaMemcpy(c->d_W_work, d_W0, nW * sizeof(float), cudaMemcpyDeviceToDevice));
            k_sub_inplace<<<(nW + 255) / 256, 256>>>(c->d_W_work, d_Q, (int)nW);
            /* Row-major G[R, K] = R_err[R, K] @ H[K, K]  <=>  Col-major G^T[K, R] = H^T[K, K] @ R_err^T[K, R] */
            CUBLAS_CHECK(cublasSgemm(
                c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                K, R, K,
                &one,
                d_H, K,
                c->d_W_work, K,
                &zero,
                c->d_G, K));
            size_t shmem = (size_t)K * sizeof(float);
            k_q3k_full_hessian_cd<<<R, 256, shmem>>>(
                d_H, c->d_G, c->d_hd, c->d_s, c->d_l, d_Q, R, K, cd_sweeps, polish_scales);
            CUDA_CHECK(cudaGetLastError());
        }
        cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    }

pack_and_return:
    if (h_q3k_out) {
        int tot_blk = R * NB;
        k_pack_q3k<<<(tot_blk + 255) / 256, 256>>>(c->d_hd, c->d_s, c->d_l, c->d_q3k, R, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_q3k_out, c->d_q3k, (size_t)tot_blk * Q3K_BLOCK_BYTES, cudaMemcpyDeviceToHost));
    }
    return 0;
}

/* ---- Process ONE routed expert (UP + DOWN) on GPU ----
 * Inputs:
 *   up_packed [FE, LD/2], up_scales [FE, LD/32]
 *   dn_packed [LD, FE/2], dn_scales [LD, FE/32]
 *   lat_fp16  [N_train, LD], w_route [N_train]
 *   (optional val set: val_lat_fp16 [N_val, LD], val_w_route [N_val])
 * Hyperparameters:
 *   mode: 0=diag_opt, 1=gptq, 2=gptq+cd, 3=gptq+cd+gptaq
 *   damp_up, damp_dn: ridge floor fraction of mean(diag(H)) (e.g. 0.01)
 *   shrink_c_up, shrink_c_dn: off-diagonal shrinkage alpha = c*K / (N + c*K) (0 = no shrinkage)
 *   weight_up_by_router: 1 = weight X_up by w_route, 0 = unweighted X_up
 *   dynamic_subscale: 1 = re-opt s_g inside GPTQ super-block
 *   use_schur_diag_w: 1 = use 1/U_ii^2 for scale search, 0 = use H_ii
 *   cd_sweeps: number of exact full-Hessian CD sweeps (e.g. 2)
 *   polish_scales: 1 = polish s_g and d_all under exact full H during CD
 *   gptaq_lambda: asymmetric ridge scale for GPTAQ (e.g. 0.05)
 *   sqrelu_clamp: 16.0
 * Outputs:
 *   h_q3k_up_out [FE*(LD/256)*110] (may be NULL)
 *   h_q3k_dn_out [LD*(FE/256)*110] (may be NULL)
 *   val_stats_out [6]: [up_num, up_den, dn_only_num, dn_only_den, e2e_num, e2e_den] (may be NULL)
 */
extern "C" int m5_gptq_process_expert_v2(
        const uint8_t *up_packed, const uint8_t *up_scales,
        const uint8_t *dn_packed, const uint8_t *dn_scales,
        const uint16_t *lat_fp16, const float *w_route, int N_train,
        const uint16_t *val_lat_fp16, const float *val_w_route, int N_val,
        int mode,
        float damp_up, float damp_dn,
        float shrink_c_up, float shrink_c_dn,
        int weight_up_by_router,
        int use_q_up_for_h_dn,
        int dynamic_subscale,
        int use_schur_diag_w,
        int cd_sweeps,
        int polish_scales,
        float gptaq_alpha,
        float sqrelu_clamp,
        int min_samples,
        const m5_gptq_v2_cfg *v2_in,
        uint8_t *h_q3k_up_out,
        uint8_t *h_q3k_dn_out,
        double *val_stats_out) {
    m5_gptq_ctx *c = g_ctx;
    if (!c) return -1;
    const int LD = c->LD;
    const int FE = c->FE;
    const size_t nW = (size_t)FE * LD;
    const float one = 1.0f, zero = 0.0f;

    m5_gptq_v2_cfg v2;
    if (v2_in) {
        v2 = *v2_in;
    } else {
        memset(&v2, 0, sizeof(v2));
        v2.gptaq_min_n = FE / 2;
    }

    /* 1. Dequantize native OCP MXFP4 UP [FE, LD] and DOWN [LD, FE] on GPU */
    CUDA_CHECK(cudaMemcpy(c->d_mx_packed, up_packed, nW / 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(c->d_mx_scales, up_scales, nW / 32, cudaMemcpyHostToDevice));
    k_dequant_ocp_mxfp4<<<((nW / 32) + 255) / 256, 256>>>(c->d_mx_packed, c->d_mx_scales, c->d_W_up, FE, LD);

    CUDA_CHECK(cudaMemcpy(c->d_mx_packed, dn_packed, nW / 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(c->d_mx_scales, dn_scales, nW / 32, cudaMemcpyHostToDevice));
    k_dequant_ocp_mxfp4<<<((nW / 32) + 255) / 256, 256>>>(c->d_mx_packed, c->d_mx_scales, c->d_W_dn, LD, FE);
    CUDA_CHECK(cudaGetLastError());

    /* Verify input weights are finite */
    int h_nf = 0;
    CUDA_CHECK(cudaMemset(c->d_dev_info, 0, sizeof(int)));
    k_count_nonfinite<<<(nW + 255) / 256, 256>>>(c->d_W_up, c->d_dev_info, (int)nW);
    k_count_nonfinite<<<(nW + 255) / 256, 256>>>(c->d_W_dn, c->d_dev_info, (int)nW);
    CUDA_CHECK(cudaMemcpy(&h_nf, c->d_dev_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_nf != 0) {
        fprintf(stderr, "m5_gptq_process_expert: non-finite weights detected (count=%d)\n", h_nf);
        return -1;
    }

    /* Fallback if insufficient calibration samples */
    if (N_train < min_samples) {
        if (v2.layer_prior_tau > 0.0f && c->has_layer_prior && mode >= 1 && c->layer_up_trace > 1e-20) {
            /* Use full-rank layer-shared UP Hessian for UP instead of blind uniform diag=1 */
            CUDA_CHECK(cudaMemcpy(c->d_H, c->d_H_layer_up, (size_t)LD * LD * sizeof(float), cudaMemcpyDeviceToDevice));
            float damp_val_up = (float)(damp_up * (c->layer_up_trace / (double)LD));
            if (damp_val_up < 1e-12f) damp_val_up = 1e-12f;
            k_regularize_hessian<<<((size_t)LD * LD + 255) / 256, 256>>>(
                c->d_H, c->d_diag, LD, 1.0f, 0.0f, damp_val_up);
            int cur_cd = (mode >= 2) ? cd_sweeps : 0;
            if (quantize_matrix_gpu(c, c->d_W_up, c->d_H, c->d_diag, c->d_Q_up, h_q3k_up_out,
                                    FE, LD, 1, dynamic_subscale, use_schur_diag_w, cur_cd, polish_scales) != 0)
                return -1;
        } else {
            float *h_ones = (float *)malloc((size_t)(FE > LD ? FE : LD) * sizeof(float));
            if (!h_ones) return -1;
            for (int i = 0; i < (FE > LD ? FE : LD); i++) h_ones[i] = 1.0f;
            CUDA_CHECK(cudaMemcpy(c->d_diag, h_ones, (size_t)(FE > LD ? FE : LD) * sizeof(float), cudaMemcpyHostToDevice));
            free(h_ones);
            if (quantize_matrix_gpu(c, c->d_W_up, c->d_H, c->d_diag, c->d_Q_up, h_q3k_up_out, FE, LD, 0, 0, 0, 0, 0) != 0) return -1;
        }
        float *h_ones = (float *)malloc((size_t)(FE > LD ? FE : LD) * sizeof(float));
        if (!h_ones) return -1;
        for (int i = 0; i < (FE > LD ? FE : LD); i++) h_ones[i] = 1.0f;
        CUDA_CHECK(cudaMemcpy(c->d_diag, h_ones, (size_t)(FE > LD ? FE : LD) * sizeof(float), cudaMemcpyHostToDevice));
        free(h_ones);
        if (quantize_matrix_gpu(c, c->d_W_dn, c->d_H, c->d_diag, c->d_Q_dn, h_q3k_dn_out, LD, FE, 0, 0, 0, 0, 0) != 0) return -1;
    } else {

    /* 2. Accumulate H_up [LD, LD] = sum (X_up^T @ X_up) in chunks */
    CUDA_CHECK(cudaMemset(c->d_H, 0, (size_t)LD * LD * sizeof(float)));
    cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    if (v2.up_relu2_jac_w > 0) {
        if (v2.up_relu2_jac_w >= 2) {
            k_col_norm2<<<(FE + 255) / 256, 256>>>(c->d_W_dn, c->d_dn_col_norm2, LD, FE);
        }
        for (int off = 0; off < N_train; off += c->max_chunk_tok) {
            int B = N_train - off;
            if (B > c->max_chunk_tok) B = c->max_chunk_tok;
            CUDA_CHECK(cudaMemcpy(c->d_lat_fp16, lat_fp16 + (size_t)off * LD, (size_t)B * LD * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(c->d_w_route, w_route + off, (size_t)B * sizeof(float), cudaMemcpyHostToDevice));
            k_gather_x<<<((size_t)B * LD + 255) / 256, 256>>>(c->d_lat_fp16, c->d_w_route, c->d_X_raw, B, LD, 0);
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     FE, B, LD, &one, c->d_W_up, LD, c->d_X_raw, LD, &zero, c->d_H_fp, FE));
            k_token_relu2_jac_w<<<B, 256>>>(
                c->d_H_fp, (v2.up_relu2_jac_w >= 2 ? c->d_dn_col_norm2 : NULL),
                (weight_up_by_router ? c->d_w_route : NULL), c->d_w_eff, B, FE, sqrelu_clamp);
            k_gather_x<<<((size_t)B * LD + 255) / 256, 256>>>(c->d_lat_fp16, c->d_w_eff, c->d_X, B, LD, 1);
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                     LD, LD, B, &one, c->d_X, LD, c->d_X, LD, &one, c->d_H, LD));
        }
    } else {
        for (int off = 0; off < N_train; off += c->max_chunk_tok) {
            int B = N_train - off;
            if (B > c->max_chunk_tok) B = c->max_chunk_tok;
            CUDA_CHECK(cudaMemcpy(c->d_lat_fp16, lat_fp16 + (size_t)off * LD, (size_t)B * LD * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(c->d_w_route, w_route + off, (size_t)B * sizeof(float), cudaMemcpyHostToDevice));
            k_gather_x<<<((size_t)B * LD + 255) / 256, 256>>>(c->d_lat_fp16, c->d_w_route, c->d_X, B, LD, weight_up_by_router);
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                     LD, LD, B, &one, c->d_X, LD, c->d_X, LD, &one, c->d_H, LD));
        }
    }

    /* Compute mean(diag(H_up)) and regularize H_up */
    float h_diag_up[1024];
    CUBLAS_CHECK(cublasScopy(c->cublas, LD, c->d_H, LD + 1, c->d_diag, 1));
    CUDA_CHECK(cudaMemcpy(h_diag_up, c->d_diag, (size_t)LD * sizeof(float), cudaMemcpyDeviceToHost));
    double sum_d_up = 0.0;
    for (int i = 0; i < LD; i++) {
        if (!isfinite(h_diag_up[i])) {
            fprintf(stderr, "m5_gptq_process_expert: non-finite H_up diag[%d]\n", i);
            return -1;
        }
        sum_d_up += (h_diag_up[i] > 0.0f ? (double)h_diag_up[i] : 0.0);
    }
    /* Guard against all-dead Jacobian weights: fall back cleanly to standard w_route H_up */
    if (v2.up_relu2_jac_w > 0 && sum_d_up <= 1e-20) {
        CUDA_CHECK(cudaMemset(c->d_H, 0, (size_t)LD * LD * sizeof(float)));
        for (int off = 0; off < N_train; off += c->max_chunk_tok) {
            int B = N_train - off;
            if (B > c->max_chunk_tok) B = c->max_chunk_tok;
            CUDA_CHECK(cudaMemcpy(c->d_lat_fp16, lat_fp16 + (size_t)off * LD, (size_t)B * LD * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(c->d_w_route, w_route + off, (size_t)B * sizeof(float), cudaMemcpyHostToDevice));
            k_gather_x<<<((size_t)B * LD + 255) / 256, 256>>>(c->d_lat_fp16, c->d_w_route, c->d_X, B, LD, weight_up_by_router);
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                     LD, LD, B, &one, c->d_X, LD, c->d_X, LD, &one, c->d_H, LD));
        }
        CUBLAS_CHECK(cublasScopy(c->cublas, LD, c->d_H, LD + 1, c->d_diag, 1));
        CUDA_CHECK(cudaMemcpy(h_diag_up, c->d_diag, (size_t)LD * sizeof(float), cudaMemcpyDeviceToHost));
        sum_d_up = 0.0;
        for (int i = 0; i < LD; i++) sum_d_up += (h_diag_up[i] > 0.0f ? (double)h_diag_up[i] : 0.0);
    }

    double tr_emp = sum_d_up / (double)N_train;
    double mean_d_up = tr_emp / (double)LD;
    float damp_val_up = (float)(damp_up * mean_d_up);
    if (damp_val_up < 1e-12f) damp_val_up = 1e-12f;
    float alpha_up = (shrink_c_up > 0.0f) ? (shrink_c_up * (float)LD / ((float)N_train + shrink_c_up * (float)LD)) : 0.0f;

    /* Note: layer_prior_tau > 0 is used ONLY for N_train < min_samples (dead/near-dead experts).
     * Blending H_layer_up into experts with N_train >= min_samples degrades held-out MSE (+56.6%
     * on ultra-rare cohort) because each routed expert occupies a specialized latent subspace. */
    k_regularize_hessian<<<((size_t)LD * LD + 255) / 256, 256>>>(
        c->d_H, c->d_diag, LD, 1.0f / (float)N_train, alpha_up, damp_val_up);

    /* 3. Quantize UP [FE, LD] (+ optional fast exact per-neuron non-linear ReLU^2 CD) */
    int use_gptq = (mode >= 1) ? 1 : 0;
    int cur_cd = (mode >= 2) ? cd_sweeps : 0;
    const int do_up_nl = (v2.up_nl_sweeps > 0 && mode >= 1);
    if (quantize_matrix_gpu(c, c->d_W_up, c->d_H, c->d_diag, c->d_Q_up,
                            do_up_nl ? NULL : h_q3k_up_out,
                            FE, LD, use_gptq, dynamic_subscale, use_schur_diag_w, cur_cd, polish_scales) != 0)
        return -1;

    if (do_up_nl) {
        int max_nl = (v2.up_nl_max_tok > 0) ? v2.up_nl_max_tok : 2048;
        if (max_nl > c->max_chunk_tok) max_nl = c->max_chunk_tok;
        if (max_nl > 4096) max_nl = 4096;
        int M = (N_train < max_nl) ? N_train : max_nl;
        const uint16_t *src_lat = lat_fp16;
        const float    *src_w   = w_route;
        if (N_train > M) {
            for (int i = 0; i < M; i++) {
                int idx = (int)((int64_t)i * N_train / M);
                memcpy(c->h_nl_lat + (size_t)i * LD, lat_fp16 + (size_t)idx * LD, (size_t)LD * sizeof(uint16_t));
                c->h_nl_w[i] = w_route[idx];
            }
            src_lat = c->h_nl_lat;
            src_w   = c->h_nl_w;
        }
        CUDA_CHECK(cudaMemcpy(c->d_lat_fp16, src_lat, (size_t)M * LD * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(c->d_w_route,  src_w,   (size_t)M * sizeof(float), cudaMemcpyHostToDevice));
        k_transpose_fp16<<<((size_t)M * LD + 255) / 256, 256>>>(c->d_lat_fp16, c->d_X_T, M, LD);
        k_gather_x<<<((size_t)M * LD + 255) / 256, 256>>>(c->d_lat_fp16, c->d_w_route, c->d_X_raw, M, LD, 0);

        /* Compute full-Hessian gradient G_init[FE, LD] = (W_up - Q_up) @ H_up into c->d_G */
        cublasSetMathMode(c->cublas, CUBLAS_DEFAULT_MATH);
        CUDA_CHECK(cudaMemcpy(c->d_W_work, c->d_W_up, nW * sizeof(float), cudaMemcpyDeviceToDevice));
        k_sub_inplace<<<(nW + 255) / 256, 256>>>(c->d_W_work, c->d_Q_up, (int)nW);
        CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 LD, FE, LD, &one, c->d_H, LD, c->d_W_work, LD, &zero, c->d_G, LD));

        /* Exact FP32 pre-activations Z_fp and Z_q_init so incremental zq += dq * x matches exactly */
        CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 FE, M, LD, &one, c->d_W_up, LD, c->d_X_raw, LD, &zero, c->d_H_fp, FE));
        CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 FE, M, LD, &one, c->d_Q_up, LD, c->d_X_raw, LD, &zero, c->d_H_q, FE));
        size_t shmem = (size_t)LD * sizeof(float);
        if (M <= 2048) {
            k_q3k_up_relu2_cd<8><<<FE, 256, shmem>>>(
                c->d_X_T, c->d_w_route, c->d_H_fp, c->d_H_q, c->d_H, c->d_G,
                c->d_hd, c->d_s, c->d_l, c->d_Q_up, FE, LD, M, sqrelu_clamp,
                v2.up_nl_sweeps, v2.up_nl_polish_scales, v2.up_nl_reg);
        } else {
            k_q3k_up_relu2_cd<16><<<FE, 256, shmem>>>(
                c->d_X_T, c->d_w_route, c->d_H_fp, c->d_H_q, c->d_H, c->d_G,
                c->d_hd, c->d_s, c->d_l, c->d_Q_up, FE, LD, M, sqrelu_clamp,
                v2.up_nl_sweeps, v2.up_nl_polish_scales, v2.up_nl_reg);
        }
        CUDA_CHECK(cudaGetLastError());
        cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);

        /* Pack UP strictly AFTER non-linear ReLU^2 CD updates d_hd/d_s/d_l! */
        if (h_q3k_up_out) {
            int tot_blk = FE * (LD / QK_K);
            k_pack_q3k<<<(tot_blk + 255) / 256, 256>>>(c->d_hd, c->d_s, c->d_l, c->d_q3k, FE, LD);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(h_q3k_up_out, c->d_q3k, (size_t)tot_blk * Q3K_BLOCK_BYTES, cudaMemcpyDeviceToHost));
        }
    }

    /* 4. Accumulate H_down [FE, FE] (and optional GPTAQ cross-term) on quantized UP activations */
    const int do_gptaq = (mode >= 3 && gptaq_alpha > 0.0f);
    CUDA_CHECK(cudaMemset(c->d_H, 0, (size_t)FE * FE * sizeof(float)));
    if (do_gptaq) CUDA_CHECK(cudaMemset(c->d_C_cross, 0, (size_t)FE * FE * sizeof(float)));

    cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    for (int off = 0; off < N_train; off += c->max_chunk_tok) {
        int B = N_train - off;
        if (B > c->max_chunk_tok) B = c->max_chunk_tok;
        CUDA_CHECK(cudaMemcpy(c->d_lat_fp16, lat_fp16 + (size_t)off * LD, (size_t)B * LD * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(c->d_w_route, w_route + off, (size_t)B * sizeof(float), cudaMemcpyHostToDevice));
        k_gather_x<<<((size_t)B * LD + 255) / 256, 256>>>(c->d_lat_fp16, c->d_w_route, c->d_X_raw, B, LD, 0);

        const float *W_for_h = (use_q_up_for_h_dn || do_gptaq) ? c->d_Q_up : c->d_W_up;
        CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                 FE, B, LD, &one, W_for_h, LD, c->d_X_raw, LD, &zero, c->d_H_q, FE));
        k_sqrelu_weighted<<<((size_t)B * FE + 255) / 256, 256>>>(c->d_H_q, c->d_w_route, B, FE, sqrelu_clamp);

        CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                 FE, FE, B, &one, c->d_H_q, FE, c->d_H_q, FE, &one, c->d_H, FE));

        if (do_gptaq) {
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     FE, B, LD, &one, c->d_W_up, LD, c->d_X_raw, LD, &zero, c->d_H_fp, FE));
            k_sqrelu_weighted<<<((size_t)B * FE + 255) / 256, 256>>>(c->d_H_fp, c->d_w_route, B, FE, sqrelu_clamp);
            k_sub_inplace<<<((size_t)B * FE + 255) / 256, 256>>>(c->d_H_fp, c->d_H_q, B * FE);
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                     FE, FE, B, &one, c->d_H_q, FE, c->d_H_fp, FE, &one, c->d_C_cross, FE));
        }
    }

    /* Regularize H_down */
    float *h_diag_dn = (float *)malloc((size_t)FE * sizeof(float));
    if (!h_diag_dn) return -1;
    CUBLAS_CHECK(cublasScopy(c->cublas, FE, c->d_H, FE + 1, c->d_diag, 1));
    CUDA_CHECK(cudaMemcpy(h_diag_dn, c->d_diag, (size_t)FE * sizeof(float), cudaMemcpyDeviceToHost));
    double mean_d_dn = 0.0;
    for (int i = 0; i < FE; i++) {
        if (!isfinite(h_diag_dn[i])) {
            free(h_diag_dn);
            fprintf(stderr, "m5_gptq_process_expert: non-finite H_dn diag[%d]\n", i);
            return -1;
        }
        mean_d_dn += (h_diag_dn[i] > 0.0f ? (double)h_diag_dn[i] : 0.0);
    }
    free(h_diag_dn);
    mean_d_dn /= ((double)FE * (double)N_train);
    float damp_val_dn = (float)(damp_dn * mean_d_dn);
    if (damp_val_dn < 1e-12f) damp_val_dn = 1e-12f;
    float alpha_dn = (shrink_c_dn > 0.0f) ? (shrink_c_dn * (float)FE / ((float)N_train + shrink_c_dn * (float)FE)) : 0.0f;

    k_regularize_hessian<<<((size_t)FE * FE + 255) / 256, 256>>>(
        c->d_H, c->d_diag, FE, 1.0f / (float)N_train, alpha_dn, damp_val_dn);

    /* Optional GPTAQ target adjustment (with C0-continuous rare-expert regularization below FE/2):
     * For N_train >= FE/2 (2048): exact full-strength GPTAQ (zero perturbation to frequent experts).
     * For min_n_gptaq <= N_train < FE/2: smooth deficit-scaled shrinkage + ridge + alpha ramp. */
    const float *d_W_dn_target = c->d_W_dn;
    const int min_n_gptaq = (v2.gptaq_min_n > 0) ? v2.gptaq_min_n : (FE / 2);
    if (do_gptaq && N_train >= min_n_gptaq) {
        const float n_thr = (float)(FE / 2);
        const float deficit = (N_train < FE / 2) ? (1.0f - (float)N_train / n_thr) : 0.0f;
        float alpha_eff = (v2.gptaq_n0 > 0.0f && deficit > 0.0f)
            ? (gptaq_alpha * (float)N_train / ((float)N_train + v2.gptaq_n0 * deficit))
            : gptaq_alpha;
        if (v2.gptaq_c_shrink > 0.0f && deficit > 0.0f) {
            float beta_c = v2.gptaq_c_shrink * deficit;
            if (beta_c > 1.0f) beta_c = 1.0f;
            k_shrink_offdiag_inplace<<<((size_t)FE * FE + 255) / 256, 256>>>(
                c->d_C_cross, FE, 1.0f, 1.0f - beta_c);
        }
        float scale_c = alpha_eff / (float)N_train;
        CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 FE, LD, FE, &scale_c, c->d_C_cross, FE, c->d_W_dn, FE, &zero, c->d_W_work, FE));
        CUDA_CHECK(cudaMemcpy(c->d_Hinv, c->d_H, (size_t)FE * FE * sizeof(float), cudaMemcpyDeviceToDevice));
        if (v2.gptaq_damp > 0.0f && deficit > 0.0f && mean_d_dn > 0.0) {
            float extra_damp = (float)(v2.gptaq_damp * ((double)(FE / 2) / (double)N_train - 1.0) * mean_d_dn);
            if (extra_damp > 0.0f && isfinite(extra_damp)) {
                k_add_diag_inplace<<<(FE + 255) / 256, 256>>>(c->d_Hinv, FE, extra_damp);
            }
        }
        cublasSetMathMode(c->cublas, CUBLAS_DEFAULT_MATH);
        CUSOLVER_CHECK(cusolverDnSpotrf(c->cusolver, CUBLAS_FILL_MODE_LOWER, FE, c->d_Hinv, FE,
                                        c->d_sol_work, c->sol_lwork, c->d_dev_info));
        int h_info = 0;
        CUDA_CHECK(cudaMemcpy(&h_info, c->d_dev_info, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_info == 0) {
            CUSOLVER_CHECK(cusolverDnSpotrs(c->cusolver, CUBLAS_FILL_MODE_LOWER, FE, LD,
                                            c->d_Hinv, FE, c->d_W_work, FE, c->d_dev_info));
            int h_nf_adj = 0;
            CUDA_CHECK(cudaMemset(c->d_dev_info, 0, sizeof(int)));
            k_count_nonfinite<<<(nW + 255) / 256, 256>>>(c->d_W_work, c->d_dev_info, (int)nW);
            CUDA_CHECK(cudaMemcpy(&h_nf_adj, c->d_dev_info, sizeof(int), cudaMemcpyDeviceToHost));
            if (h_nf_adj == 0) {
                const float alpha_add = 1.0f;
                CUDA_CHECK(cudaMemcpy(c->d_W_dn_adj, c->d_W_dn, nW * sizeof(float), cudaMemcpyDeviceToDevice));
                CUBLAS_CHECK(cublasSaxpy(c->cublas, (int)nW, &alpha_add, c->d_W_work, 1, c->d_W_dn_adj, 1));
                d_W_dn_target = c->d_W_dn_adj;
            }
        }
        cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    }

    /* 5. Quantize DOWN [LD, FE] */
    if (quantize_matrix_gpu(c, d_W_dn_target, c->d_H, c->d_diag, c->d_Q_dn, h_q3k_dn_out,
                            LD, FE, use_gptq, dynamic_subscale, use_schur_diag_w, cur_cd, polish_scales) != 0)
        return -1;
    }

    /* 6. Optional Held-Out Validation on unseen tokens! */
    if (val_stats_out && val_lat_fp16 && N_val > 0) {
        double acc[6] = {0, 0, 0, 0, 0, 0};
        cublasSetMathMode(c->cublas, CUBLAS_DEFAULT_MATH);
        for (int off = 0; off < N_val; off += c->max_chunk_tok) {
            int B = N_val - off;
            if (B > c->max_chunk_tok) B = c->max_chunk_tok;
            CUDA_CHECK(cudaMemcpy(c->d_lat_fp16, val_lat_fp16 + (size_t)off * LD, (size_t)B * LD * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(c->d_w_route, val_w_route + off, (size_t)B * sizeof(float), cudaMemcpyHostToDevice));
            k_gather_x<<<((size_t)B * LD + 255) / 256, 256>>>(c->d_lat_fp16, c->d_w_route, c->d_X_raw, B, LD, 0);

            /* True H_fp and Quantized H_q */
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, FE, B, LD, &one, c->d_W_up, LD, c->d_X_raw, LD, &zero, c->d_H_fp, FE));
            k_sqrelu_weighted<<<((size_t)B * FE + 255) / 256, 256>>>(c->d_H_fp, c->d_w_route, B, FE, sqrelu_clamp);
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, FE, B, LD, &one, c->d_Q_up, LD, c->d_X_raw, LD, &zero, c->d_H_q, FE));
            k_sqrelu_weighted<<<((size_t)B * FE + 255) / 256, 256>>>(c->d_H_q, c->d_w_route, B, FE, sqrelu_clamp);

            /* 6a: UP error in hidden space (w * h) */
            double tmp[2];
            CUDA_CHECK(cudaMemset(c->d_val_acc, 0, 2 * sizeof(double)));
            k_sum_sq_diff<<<128, 256>>>(c->d_H_fp, c->d_H_q, c->d_val_acc, c->d_val_acc + 1, B * FE);
            CUDA_CHECK(cudaMemcpy(tmp, c->d_val_acc, 2 * sizeof(double), cudaMemcpyDeviceToHost));
            acc[0] += tmp[0]; acc[1] += tmp[1];

            /* 6b: True output Y_fp = H_fp @ W_dn^T */
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, LD, B, FE, &one, c->d_W_dn, FE, c->d_H_fp, FE, &zero, c->d_Y_fp, LD));

            /* DOWN-only error: Y_dn = H_fp @ Q_dn^T vs Y_fp */
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, LD, B, FE, &one, c->d_Q_dn, FE, c->d_H_fp, FE, &zero, c->d_Y_q, LD));
            CUDA_CHECK(cudaMemset(c->d_val_acc, 0, 2 * sizeof(double)));
            k_sum_sq_diff<<<64, 256>>>(c->d_Y_fp, c->d_Y_q, c->d_val_acc, c->d_val_acc + 1, B * LD);
            CUDA_CHECK(cudaMemcpy(tmp, c->d_val_acc, 2 * sizeof(double), cudaMemcpyDeviceToHost));
            acc[2] += tmp[0]; acc[3] += tmp[1];

            /* End-to-end expert error: Y_e2e = H_q @ Q_dn^T vs Y_fp */
            CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_T, CUBLAS_OP_N, LD, B, FE, &one, c->d_Q_dn, FE, c->d_H_q, FE, &zero, c->d_Y_q, LD));
            CUDA_CHECK(cudaMemset(c->d_val_acc, 0, 2 * sizeof(double)));
            k_sum_sq_diff<<<64, 256>>>(c->d_Y_fp, c->d_Y_q, c->d_val_acc, c->d_val_acc + 1, B * LD);
            CUDA_CHECK(cudaMemcpy(tmp, c->d_val_acc, 2 * sizeof(double), cudaMemcpyDeviceToHost));
            acc[4] += tmp[0]; acc[5] += tmp[1];
        }
        for (int i = 0; i < 6; i++) val_stats_out[i] = acc[i];
    }
    return 0;
}

extern "C" int m5_gptq_process_expert(
        const uint8_t *up_packed, const uint8_t *up_scales,
        const uint8_t *dn_packed, const uint8_t *dn_scales,
        const uint16_t *lat_fp16, const float *w_route, int N_train,
        const uint16_t *val_lat_fp16, const float *val_w_route, int N_val,
        int mode,
        float damp_up, float damp_dn,
        float shrink_c_up, float shrink_c_dn,
        int weight_up_by_router,
        int use_q_up_for_h_dn,
        int dynamic_subscale,
        int use_schur_diag_w,
        int cd_sweeps,
        int polish_scales,
        float gptaq_alpha,
        float sqrelu_clamp,
        int min_samples,
        uint8_t *h_q3k_up_out,
        uint8_t *h_q3k_dn_out,
        double *val_stats_out) {
    return m5_gptq_process_expert_v2(
        up_packed, up_scales, dn_packed, dn_scales,
        lat_fp16, w_route, N_train, val_lat_fp16, val_w_route, N_val,
        mode, damp_up, damp_dn, shrink_c_up, shrink_c_dn,
        weight_up_by_router, use_q_up_for_h_dn, dynamic_subscale, use_schur_diag_w,
        cd_sweeps, polish_scales, gptaq_alpha, sqrelu_clamp, min_samples,
        NULL, h_q3k_up_out, h_q3k_dn_out, val_stats_out);
}

/* ============================================================================
 * Fast C Layer Activation Loader + CSR Per-Expert Indexer + Self-Test
 * ============================================================================ */

typedef struct {
    int n_tokens;
    int LD;
    int K;
    int NE;
    uint16_t *raw;        /* [n_tokens, LD + 2*K] */
    int      *exp_off;    /* [NE + 1] */
    int      *exp_tok;    /* [n_tokens * K] */
    float    *exp_w;      /* [n_tokens * K] */
    uint16_t *gather_lat; /* scratch [max_cap, LD] */
    float    *gather_w;   /* scratch [max_cap] */
    int       gather_cap;
} m5_layer_acts;

static inline float h_f16_to_f32(uint16_t bits) {
    const uint32_t w = (uint32_t)bits << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = 0x1.0p-112f;
    union { uint32_t u; float f; } v1, v2, v3;
    v1.u = (two_w >> 4) + exp_offset;
    float norm = v1.f * exp_scale;
    v2.u = (two_w >> 17) | (126u << 23);
    float denorm = v2.f - 0.5f;
    v1.f = norm; v2.f = denorm;
    v3.u = sign | (two_w < (1u << 27) ? v2.u : v1.u);
    return v3.f;
}

extern "C" void *m5_acts_load(const char *path, int LD, int K, int NE, int max_tok_per_exp) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "m5_acts_load: cannot open %s\n", path); return NULL; }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    const size_t stride = (size_t)LD + 2u * (size_t)K;
    const size_t rec_bytes = stride * sizeof(uint16_t);
    if (fsz <= 0 || (size_t)fsz % rec_bytes != 0) {
        fprintf(stderr, "m5_acts_load: bad file size %ld for stride %zu\n", fsz, stride);
        fclose(fp);
        return NULL;
    }
    const int n_tokens = (int)((size_t)fsz / rec_bytes);
    m5_layer_acts *a = (m5_layer_acts *)calloc(1, sizeof(m5_layer_acts));
    a->n_tokens = n_tokens;
    a->LD = LD; a->K = K; a->NE = NE;
    a->raw = (uint16_t *)malloc((size_t)fsz);
    if (!a->raw || fread(a->raw, 1, (size_t)fsz, fp) != (size_t)fsz) {
        fprintf(stderr, "m5_acts_load: read failed on %s\n", path);
        fclose(fp);
        free(a->raw); free(a);
        return NULL;
    }
    fclose(fp);

    /* Count occurrences per expert */
    a->exp_off = (int *)calloc((size_t)(NE + 1), sizeof(int));
    for (int t = 0; t < n_tokens; t++) {
        const uint16_t *idx = a->raw + (size_t)t * stride + LD;
        for (int k = 0; k < K; k++) {
            uint16_t e = idx[k];
            if (e < (uint16_t)NE) a->exp_off[e + 1]++;
        }
    }
    for (int e = 0; e < NE; e++) a->exp_off[e + 1] += a->exp_off[e];
    const int total_pairs = a->exp_off[NE];
    a->exp_tok = (int *)malloc((size_t)total_pairs * sizeof(int));
    a->exp_w   = (float *)malloc((size_t)total_pairs * sizeof(float));
    int *cursor = (int *)malloc((size_t)NE * sizeof(int));
    memcpy(cursor, a->exp_off, (size_t)NE * sizeof(int));

    for (int t = 0; t < n_tokens; t++) {
        const uint16_t *idx = a->raw + (size_t)t * stride + LD;
        const uint16_t *w16 = idx + K;
        for (int k = 0; k < K; k++) {
            uint16_t e = idx[k];
            if (e < (uint16_t)NE) {
                int pos = cursor[e]++;
                a->exp_tok[pos] = t;
                a->exp_w[pos] = h_f16_to_f32(w16[k]);
            }
        }
    }
    free(cursor);

    int cap = max_tok_per_exp > 0 ? max_tok_per_exp : 32768;
    a->gather_cap = cap;
    a->gather_lat = (uint16_t *)malloc((size_t)cap * LD * sizeof(uint16_t));
    a->gather_w   = (float *)malloc((size_t)cap * sizeof(float));
    return (void *)a;
}

extern "C" void m5_acts_free(void *ptr) {
    if (!ptr) return;
    m5_layer_acts *a = (m5_layer_acts *)ptr;
    free(a->raw); free(a->exp_off); free(a->exp_tok); free(a->exp_w);
    free(a->gather_lat); free(a->gather_w);
    free(a);
}

extern "C" int m5_acts_expert_count(void *ptr, int e) {
    m5_layer_acts *a = (m5_layer_acts *)ptr;
    if (!a || e < 0 || e >= a->NE) return 0;
    return a->exp_off[e + 1] - a->exp_off[e];
}

extern "C" void m5_gptq_clear_layer_prior(void) {
    if (!g_ctx) return;
    g_ctx->has_layer_prior = 0;
    g_ctx->layer_up_trace = 0.0;
}

/* Compute layer-shared latent Hessian H_layer_up = (1/M) sum x_t x_t^T once per layer.
 * When val_frac > 0, strictly excludes EVERY token belonging to ANY expert's held-out tail
 * so zero held-out validation tokens can leak into the layer prior. */
extern "C" int m5_gptq_set_layer_prior(void *acts_ptr, int max_layer_tok, float val_frac) {
    m5_gptq_ctx *c = g_ctx;
    m5_layer_acts *a = (m5_layer_acts *)acts_ptr;
    if (!c || !a || a->n_tokens <= 0 || a->LD != c->LD) return -1;

    const int LD = c->LD;
    const size_t stride = (size_t)a->LD + 2u * (size_t)a->K;
    const float one = 1.0f;

    uint8_t *is_val = NULL;
    int *elig = NULL;
    int n_elig = a->n_tokens;
    if (val_frac > 0.0f) {
        is_val = (uint8_t *)calloc((size_t)a->n_tokens, 1);
        if (!is_val) return -1;
        for (int e = 0; e < a->NE; e++) {
            int start = a->exp_off[e];
            int n_tot = a->exp_off[e + 1] - start;
            int n_val_raw = (n_tot >= 20) ? (int)(n_tot * val_frac) : 0;
            int n_train_raw = n_tot - n_val_raw;
            for (int i = n_train_raw; i < n_tot; i++) {
                int tok = a->exp_tok[start + i];
                if (tok >= 0 && tok < a->n_tokens) is_val[tok] = 1;
            }
        }
        elig = (int *)malloc((size_t)a->n_tokens * sizeof(int));
        if (!elig) { free(is_val); return -1; }
        n_elig = 0;
        for (int t = 0; t < a->n_tokens; t++) {
            if (!is_val[t]) elig[n_elig++] = t;
        }
        free(is_val);
        if (n_elig <= 0) {
            free(elig);
            c->has_layer_prior = 0;
            c->layer_up_trace = 0.0;
            return 0;
        }
    }

    int M = (max_layer_tok > 0 && max_layer_tok < n_elig) ? max_layer_tok : n_elig;
    CUDA_CHECK(cudaMemset(c->d_H_layer_up, 0, (size_t)LD * LD * sizeof(float)));
    cublasSetMathMode(c->cublas, CUBLAS_TF32_TENSOR_OP_MATH);

    for (int off = 0; off < M; off += c->max_chunk_tok) {
        int B = M - off;
        if (B > c->max_chunk_tok) B = c->max_chunk_tok;
        for (int i = 0; i < B; i++) {
            int pos = (int)((int64_t)(off + i) * n_elig / M);
            int tok = elig ? elig[pos] : pos;
            memcpy(c->h_nl_lat + (size_t)i * LD, a->raw + (size_t)tok * stride, (size_t)LD * sizeof(uint16_t));
        }
        CUDA_CHECK(cudaMemcpy(c->d_lat_fp16, c->h_nl_lat, (size_t)B * LD * sizeof(uint16_t), cudaMemcpyHostToDevice));
        k_gather_x<<<((size_t)B * LD + 255) / 256, 256>>>(c->d_lat_fp16, NULL, c->d_X_raw, B, LD, 0);
        CUBLAS_CHECK(cublasSgemm(c->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                 LD, LD, B, &one, c->d_X_raw, LD, c->d_X_raw, LD, &one, c->d_H_layer_up, LD));
    }
    if (elig) free(elig);

    float inv_M = 1.0f / (float)M;
    CUBLAS_CHECK(cublasSscal(c->cublas, LD * LD, &inv_M, c->d_H_layer_up, 1));
    float h_diag[1024];
    CUBLAS_CHECK(cublasScopy(c->cublas, LD, c->d_H_layer_up, LD + 1, c->d_diag, 1));
    CUDA_CHECK(cudaMemcpy(h_diag, c->d_diag, (size_t)LD * sizeof(float), cudaMemcpyDeviceToHost));
    double tr = 0.0;
    for (int i = 0; i < LD; i++) {
        if (!isfinite(h_diag[i])) {
            c->has_layer_prior = 0;
            c->layer_up_trace = 0.0;
            return -1;
        }
        if (h_diag[i] > 0.0f) tr += (double)h_diag[i];
    }
    c->layer_up_trace = tr;
    c->has_layer_prior = (tr > 1e-20) ? 1 : 0;
    return 0;
}

extern "C" int m5_gptq_process_layer_expert_v2(
        void *acts_ptr, int e,
        const uint8_t *up_packed, const uint8_t *up_scales,
        const uint8_t *dn_packed, const uint8_t *dn_scales,
        float val_frac,
        int mode,
        float damp_up, float damp_dn,
        float shrink_c_up, float shrink_c_dn,
        int weight_up_by_router,
        int use_q_up_for_h_dn,
        int dynamic_subscale,
        int use_schur_diag_w,
        int cd_sweeps,
        int polish_scales,
        float gptaq_alpha,
        float sqrelu_clamp,
        int min_samples,
        const m5_gptq_v2_cfg *v2_in,
        uint8_t *h_q3k_up_out,
        uint8_t *h_q3k_dn_out,
        double *val_stats_out) {
    m5_layer_acts *a = (m5_layer_acts *)acts_ptr;
    if (!a || e < 0 || e >= a->NE) return -1;

    const int start = a->exp_off[e];
    const int n_tot = a->exp_off[e + 1] - start;
    const size_t stride = (size_t)a->LD + 2u * (size_t)a->K;

    int n_val_raw = (val_frac > 0.0f && n_tot >= 20) ? (int)(n_tot * val_frac) : 0;
    int n_train_raw = n_tot - n_val_raw;

    /* Uniform strided subsampling if n_train_raw or n_val_raw exceeds gather_cap */
    int n_train = n_train_raw;
    int max_tr = (n_val_raw > 0) ? (a->gather_cap * 4 / 5) : a->gather_cap;
    if (n_train > max_tr) n_train = max_tr;
    int n_val = n_val_raw;
    int max_va = a->gather_cap - n_train;
    if (n_val > max_va) n_val = max_va;

    for (int i = 0; i < n_train; i++) {
        int idx = start + (int)((int64_t)i * n_train_raw / n_train);
        int tok = a->exp_tok[idx];
        memcpy(a->gather_lat + (size_t)i * a->LD, a->raw + (size_t)tok * stride, (size_t)a->LD * sizeof(uint16_t));
        a->gather_w[i] = a->exp_w[idx];
    }
    const uint16_t *val_lat = NULL;
    const float    *val_w   = NULL;
    if (n_val > 0) {
        val_lat = a->gather_lat + (size_t)n_train * a->LD;
        val_w   = a->gather_w + n_train;
        for (int i = 0; i < n_val; i++) {
            int idx = start + n_train_raw + (int)((int64_t)i * n_val_raw / n_val);
            int tok = a->exp_tok[idx];
            memcpy(a->gather_lat + (size_t)(n_train + i) * a->LD, a->raw + (size_t)tok * stride, (size_t)a->LD * sizeof(uint16_t));
            a->gather_w[n_train + i] = a->exp_w[idx];
        }
    }

    return m5_gptq_process_expert_v2(
        up_packed, up_scales, dn_packed, dn_scales,
        a->gather_lat, a->gather_w, n_train,
        val_lat, val_w, n_val,
        mode, damp_up, damp_dn, shrink_c_up, shrink_c_dn,
        weight_up_by_router, use_q_up_for_h_dn, dynamic_subscale, use_schur_diag_w,
        cd_sweeps, polish_scales, gptaq_alpha, sqrelu_clamp, min_samples,
        v2_in, h_q3k_up_out, h_q3k_dn_out, val_stats_out);
}

extern "C" int m5_gptq_process_layer_expert(
        void *acts_ptr, int e,
        const uint8_t *up_packed, const uint8_t *up_scales,
        const uint8_t *dn_packed, const uint8_t *dn_scales,
        float val_frac,
        int mode,
        float damp_up, float damp_dn,
        float shrink_c_up, float shrink_c_dn,
        int weight_up_by_router,
        int use_q_up_for_h_dn,
        int dynamic_subscale,
        int use_schur_diag_w,
        int cd_sweeps,
        int polish_scales,
        float gptaq_alpha,
        float sqrelu_clamp,
        int min_samples,
        uint8_t *h_q3k_up_out,
        uint8_t *h_q3k_dn_out,
        double *val_stats_out) {
    return m5_gptq_process_layer_expert_v2(
        acts_ptr, e, up_packed, up_scales, dn_packed, dn_scales, val_frac,
        mode, damp_up, damp_dn, shrink_c_up, shrink_c_dn,
        weight_up_by_router, use_q_up_for_h_dn, dynamic_subscale, use_schur_diag_w,
        cd_sweeps, polish_scales, gptaq_alpha, sqrelu_clamp, min_samples,
        NULL, h_q3k_up_out, h_q3k_dn_out, val_stats_out);
}

/* Copy last quantized GPU float matrices d_Q_up [FE, LD] and d_Q_dn [LD, FE] for exact CPU/GPU parity check */
extern "C" int m5_gptq_get_last_Q(float *h_Q_up, float *h_Q_dn) {
    m5_gptq_ctx *c = g_ctx;
    if (!c) return -1;
    const size_t nW = (size_t)c->FE * c->LD;
    if (h_Q_up) CUDA_CHECK(cudaMemcpy(h_Q_up, c->d_Q_up, nW * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_Q_dn) CUDA_CHECK(cudaMemcpy(h_Q_dn, c->d_Q_dn, nW * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

/* Quantize an expert with uniform importance (for MTP experts or fallback) */
extern "C" int m5_gptq_quantize_uniform_mxfp4(
        const uint8_t *packed, const uint8_t *scales,
        int R, int K, uint8_t *h_q3k_out) {
    m5_gptq_ctx *c = g_ctx;
    if (!c) return -1;
    const size_t nW = (size_t)R * K;
    CUDA_CHECK(cudaMemcpy(c->d_mx_packed, packed, nW / 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(c->d_mx_scales, scales, nW / 32, cudaMemcpyHostToDevice));
    k_dequant_ocp_mxfp4<<<((nW / 32) + 255) / 256, 256>>>(c->d_mx_packed, c->d_mx_scales, c->d_W_work, R, K);
    float *h_ones = (float *)malloc((size_t)K * sizeof(float));
    for (int i = 0; i < K; i++) h_ones[i] = 1.0f;
    CUDA_CHECK(cudaMemcpy(c->d_diag, h_ones, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
    free(h_ones);
    return quantize_matrix_gpu(c, c->d_W_work, c->d_H, c->d_diag, c->d_Q_up, h_q3k_out, R, K, 0, 0, 0, 0, 0);
}
