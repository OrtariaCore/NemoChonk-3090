/*
 * DS4 quantization facade.
 *
 * These are the small quantization pieces needed by our DeepSeek V4, GLM-5.3,
 * and Qwen3.8 Flash recipes: float conversion, q4_1, q8_0, q2_K, q4_K, and
 * iq2_xxs.  The code is local C and deliberately narrow; other GGUF type IDs
 * are named for metadata compatibility, but cannot be emitted by this tool.
 *
 * The quantized block layouts and search procedures are derived from the
 * MIT-licensed GGML/llama.cpp quantizers.  Keep changes conservative: byte
 * layout compatibility is more important here than generality.
 */

#include "quants.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t ds4q_init_mutex = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    const char *name;
    int64_t block_size;
    size_t type_size;
    bool can_quantize;
    bool requires_imatrix;
} ds4q_traits;

#define QK_K 256
#define DS4Q_GROUP_MAX_EPS 1e-15f
#define DS4Q_MIN(a, b) ((a) < (b) ? (a) : (b))
#define DS4Q_MAX(a, b) ((a) > (b) ? (a) : (b))

static const ds4q_traits ds4q_type_traits[DS4Q_TYPE_COUNT] = {
    [DS4Q_TYPE_F32]     = { "f32",      1,   4, false, false },
    [DS4Q_TYPE_F16]     = { "f16",      1,   2, false, false },
    [DS4Q_TYPE_Q4_0]    = { "q4_0",    32,  18, false, false },
    [DS4Q_TYPE_Q4_1]    = { "q4_1",    32,  20, true,  false },
    [DS4Q_TYPE_Q5_0]    = { "q5_0",    32,  22, false, false },
    [DS4Q_TYPE_Q5_1]    = { "q5_1",    32,  24, false, false },
    [DS4Q_TYPE_Q8_0]    = { "q8_0",    32,  34, true,  false },
    [DS4Q_TYPE_Q8_1]    = { "q8_1",    32,  36, false, false },
    [DS4Q_TYPE_Q2_K]    = { "q2_K",  QK_K,  84, true,  false },
    [DS4Q_TYPE_Q3_K]    = { "q3_K",  QK_K, 110, false, false },
    [DS4Q_TYPE_Q4_K]    = { "q4_K",  QK_K, 144, true,  false },
    [DS4Q_TYPE_Q5_K]    = { "q5_K",  QK_K, 176, false, false },
    [DS4Q_TYPE_Q6_K]    = { "q6_K",  QK_K, 210, false, false },
    [DS4Q_TYPE_Q8_K]    = { "q8_K",  QK_K, 292, true,  false },
    [DS4Q_TYPE_IQ2_XXS] = { "iq2_xxs", QK_K,  66, true,  true  },
    [DS4Q_TYPE_IQ2_XS]  = { "iq2_xs",  QK_K,  74, false, true  },
    [DS4Q_TYPE_IQ3_XXS] = { "iq3_xxs", QK_K,  98, false, false },
    [DS4Q_TYPE_IQ1_S]   = { "iq1_s",   QK_K,  50, false, true  },
    [DS4Q_TYPE_IQ4_NL]  = { "iq4_nl",     32,  18, false, false },
    [DS4Q_TYPE_IQ3_S]   = { "iq3_s",   QK_K, 110, false, false },
    [DS4Q_TYPE_IQ2_S]   = { "iq2_s",   QK_K,  82, false, false },
    [DS4Q_TYPE_IQ4_XS]  = { "iq4_xs",  QK_K, 136, false, false },
    [DS4Q_TYPE_I8]      = { "i8",          1,   1, false, false },
    [DS4Q_TYPE_I16]     = { "i16",         1,   2, false, false },
    [DS4Q_TYPE_I32]     = { "i32",         1,   4, false, false },
    [DS4Q_TYPE_I64]     = { "i64",         1,   8, false, false },
    [DS4Q_TYPE_F64]     = { "f64",         1,   8, false, false },
    [DS4Q_TYPE_IQ1_M]   = { "iq1_m",   QK_K,  56, false, false },
    [DS4Q_TYPE_BF16]    = { "bf16",        1,   2, false, false },
    [DS4Q_TYPE_TQ1_0]   = { "tq1_0",   QK_K,  54, false, false },
    [DS4Q_TYPE_TQ2_0]   = { "tq2_0",   QK_K,  66, false, false },
    [DS4Q_TYPE_MXFP4]   = { "mxfp4",      32,  17, true,  false },
    [DS4Q_TYPE_NVFP4]   = { "nvfp4",      64,  36, false, false },
    [DS4Q_TYPE_Q1_0]    = { "q1_0",      128,  18, false, false },
};

static float ds4q_f32_from_bits(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v = { .u = bits };
    return v.f;
}

static uint32_t ds4q_f32_to_bits(float f) {
    union {
        float f;
        uint32_t u;
    } v = { .f = f };
    return v.u;
}

static uint16_t ds4q_f32_to_f16(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;

    const uint32_t w = ds4q_f32_to_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & UINT32_C(0x80000000);
    uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000)) bias = UINT32_C(0x71000000);

    base = ds4q_f32_from_bits((bias >> 1) + UINT32_C(0x07800000)) + base;
    const uint32_t out = ds4q_f32_to_bits(base);
    const uint32_t exp_bits = (out >> 13) & UINT32_C(0x00007C00);
    const uint32_t mantissa_bits = out & UINT32_C(0x00000FFF);
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign));
}

static int ds4q_nearest_int(float fval) {
    assert(fabsf(fval) <= 4194303.f);
    float val = fval + 12582912.f;
    int i;
    memcpy(&i, &val, sizeof(i));
    return (i & 0x007fffff) - 0x00400000;
}

static float ds4q_make_qkx2_quants(int n, int nmax, const float *x, const float *weights,
                                   uint8_t *L, float *the_min, uint8_t *Laux,
                                   float rmin, float rdelta, int nstep, bool use_mad) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    /*
     * Match llama.cpp's HAVE_BUGGY_APPLE_LINKER reference semantics on every
     * host.  The volatile induction variable prevents Apple Clang from
     * reassociating this accumulation and also keeps DS4 pack bytes portable.
     */
    for (volatile int i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        memset(L, 0, (size_t)n);
        *the_min = -min;
        return 0.0f;
    }
    float iscale = nmax / (max - min);
    float scale = 1 / iscale;
    float best_error = 0;
    for (int i = 0; i < n; i++) {
        int l = ds4q_nearest_int(iscale * (x[i] - min));
        L[i] = DS4Q_MAX(0, DS4Q_MIN(nmax, l));
        float diff = scale * L[i] + min - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        best_error += weights[i] * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; is++) {
        if (max <= min) break;
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; i++) {
            int l = ds4q_nearest_int(iscale * (x[i] - min));
            l = DS4Q_MAX(0, DS4Q_MIN(nmax, l));
            Laux[i] = l;
            float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; i++) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                cur_error += weights[i] * diff;
            }
            if (cur_error < best_error) {
                memcpy(L, Laux, (size_t)n);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

static float ds4q_make_qkx3_quants(int n, int nmax, const float *x, const float *weights,
                                   uint8_t *L, float *the_min, uint8_t *Laux,
                                   float rmin, float rdelta, int nstep, bool use_mad) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights ? weights[0] : x[0] * x[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights ? weights[i] : x[i] * x[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max <= min) {
        memset(L, 0, (size_t)n);
        *the_min = -min;
        return 0.0f;
    }
    float iscale = nmax / (max - min);
    float scale = 1 / iscale;
    float best_mad = 0;
    for (int i = 0; i < n; i++) {
        int l = ds4q_nearest_int(iscale * (x[i] - min));
        L[i] = DS4Q_MAX(0, DS4Q_MIN(nmax, l));
        float diff = scale * L[i] + min - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights ? weights[i] : x[i] * x[i];
        best_mad += w * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; is++) {
        if (max <= min) break;
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; i++) {
            int l = ds4q_nearest_int(iscale * (x[i] - min));
            l = DS4Q_MAX(0, DS4Q_MIN(nmax, l));
            Laux[i] = l;
            float w = weights ? weights[i] : x[i] * x[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float mad = 0;
            for (int i = 0; i < n; i++) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                float w = weights ? weights[i] : x[i] * x[i];
                mad += w * diff;
            }
            if (mad < best_mad) {
                memcpy(L, Laux, (size_t)n);
                best_mad = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

static float ds4q_make_qp_quants(int n, int nmax, const float *x, uint8_t *L, const float *quant_weights) {
    float max = 0;
    for (int i = 0; i < n; i++) max = DS4Q_MAX(max, x[i]);
    if (max < DS4Q_GROUP_MAX_EPS) {
        memset(L, 0, (size_t)n);
        return 0.0f;
    }
    float iscale = nmax / max;
    for (int i = 0; i < n; i++) L[i] = ds4q_nearest_int(iscale * x[i]);
    float scale = 1 / iscale;
    float best_mse = 0;
    for (int i = 0; i < n; i++) {
        float diff = x[i] - scale * L[i];
        best_mse += quant_weights[i] * diff * diff;
    }
    for (int is = -4; is <= 4; is++) {
        if (is == 0) continue;
        float iscale_is = (0.1f * is + nmax) / max;
        float scale_is = 1 / iscale_is;
        float mse = 0;
        for (int i = 0; i < n; i++) {
            int l = ds4q_nearest_int(iscale_is * x[i]);
            l = DS4Q_MIN(nmax, l);
            float diff = x[i] - scale_is * l;
            mse += quant_weights[i] * diff * diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            iscale = iscale_is;
        }
    }
    float sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; i++) {
        int l = ds4q_nearest_int(iscale * x[i]);
        l = DS4Q_MIN(nmax, l);
        L[i] = l;
        float w = quant_weights[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    for (int itry = 0; itry < 5; itry++) {
        int n_changed = 0;
        for (int i = 0; i < n; i++) {
            float w = quant_weights[i];
            float slx = sumlx - w * x[i] * L[i];
            float sl2 = suml2 - w * L[i] * L[i];
            if (slx > 0 && sl2 > 0) {
                int new_l = ds4q_nearest_int(x[i] * sl2 / slx);
                new_l = DS4Q_MIN(nmax, new_l);
                if (new_l != L[i]) {
                    slx += w * x[i] * new_l;
                    sl2 += w * new_l * new_l;
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) {
                        L[i] = new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        n_changed++;
                    }
                }
            }
        }
        if (!n_changed) break;
    }
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

static void ds4q_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

static size_t ds4q_quantize_q4_1(const float *src, void *dst, int64_t start,
                                 int64_t nrows, int64_t ncols) {
    const int64_t qk = 32;
    const size_t row_size = ds4q_row_size(DS4Q_TYPE_Q4_1, ncols);
    const int64_t start_row = start / ncols;
    uint8_t *out = (uint8_t *)dst + (size_t)start_row * row_size;
    const int64_t nblocks = nrows * (ncols / qk);

    for (int64_t b = 0; b < nblocks; b++) {
        const float *x = src + start + (size_t)b * qk;
        float min = FLT_MAX;
        float max = -FLT_MAX;
        for (int j = 0; j < qk; j++) {
            const float v = x[j];
            if (v < min) min = v;
            if (v > max) max = v;
        }

        const float d = (max - min) / 15.0f;
        const float id = d ? 1.0f / d : 0.0f;
        const uint16_t hd = ds4q_f32_to_f16(d);
        const uint16_t hm = ds4q_f32_to_f16(min);
        memcpy(out, &hd, sizeof(hd));
        memcpy(out + sizeof(hd), &hm, sizeof(hm));

        uint8_t *qs = out + sizeof(hd) + sizeof(hm);
        for (int j = 0; j < qk / 2; j++) {
            const float x0 = (x[j] - min) * id;
            const float x1 = (x[j + qk / 2] - min) * id;
            const uint8_t q0 = DS4Q_MIN(15, (int8_t)(x0 + 0.5f));
            const uint8_t q1 = DS4Q_MIN(15, (int8_t)(x1 + 0.5f));
            qs[j] = q0 | (q1 << 4);
        }
        out += ds4q_type_traits[DS4Q_TYPE_Q4_1].type_size;
    }
    return (size_t)nrows * row_size;
}

static size_t ds4q_quantize_q8_0(const float *src, void *dst, int64_t start,
                                 int64_t nrows, int64_t ncols) {
    const int64_t qk = 32;
    const size_t row_size = ds4q_row_size(DS4Q_TYPE_Q8_0, ncols);
    const int64_t start_row = start / ncols;
    uint8_t *out = (uint8_t *)dst + (size_t)start_row * row_size;
    const int64_t nblocks = nrows * (ncols / qk);

    for (int64_t b = 0; b < nblocks; b++) {
        const float *x = src + start + (size_t)b * qk;
        float amax = 0.0f;
        for (int j = 0; j < qk; j++) {
            const float av = fabsf(x[j]);
            if (av > amax) amax = av;
        }

        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        const uint16_t hd = ds4q_f32_to_f16(d);
        memcpy(out, &hd, sizeof(hd));

        int8_t *qs = (int8_t *)(out + sizeof(hd));
        for (int j = 0; j < qk; j++) qs[j] = (int8_t)roundf(x[j] * id);
        out += sizeof(hd) + qk;
    }
    return (size_t)nrows * row_size;
}

static void ds4q_write_q8_k_block(const float *x, uint8_t *y) {
    enum { d_off = 0, qs_off = 4, bsums_off = 260 };
    int8_t qs[QK_K];
    int16_t bsums[QK_K / 16];

    float max = 0.0f;
    float amax = 0.0f;
    for (int j = 0; j < QK_K; j++) {
        const float ax = fabsf(x[j]);
        if (ax > amax) {
            amax = ax;
            max = x[j];
        }
    }

    if (amax == 0.0f) {
        memset(y, 0, ds4q_type_traits[DS4Q_TYPE_Q8_K].type_size);
        return;
    }

    const float iscale = -127.0f / max;
    for (int j = 0; j < QK_K; j++) {
        int v = (int)lrintf(iscale * x[j]);
        if (v > 127) v = 127;
        if (v < -128) v = -128;
        qs[j] = (int8_t)v;
    }
    for (int j = 0; j < QK_K / 16; j++) {
        int sum = 0;
        for (int i = 0; i < 16; i++) sum += qs[j * 16 + i];
        bsums[j] = (int16_t)sum;
    }

    const float d = 1.0f / iscale;
    memcpy(y + d_off, &d, sizeof(d));
    memcpy(y + qs_off, qs, sizeof(qs));
    memcpy(y + bsums_off, bsums, sizeof(bsums));
}

static size_t ds4q_quantize_q8_k(const float *src, void *dst, int64_t start,
                                 int64_t nrows, int64_t ncols) {
    const size_t row_size = ds4q_row_size(DS4Q_TYPE_Q8_K, ncols);
    const int64_t start_row = start / ncols;
    uint8_t *out = (uint8_t *)dst + (size_t)start_row * row_size;
    const int64_t blocks_per_row = ncols / QK_K;

    for (int64_t row = 0; row < nrows; row++) {
        const float *xrow = src + start + (size_t)row * (size_t)ncols;
        for (int64_t b = 0; b < blocks_per_row; b++) {
            uint8_t *block = out + (size_t)row * row_size +
                             (size_t)b * ds4q_type_traits[DS4Q_TYPE_Q8_K].type_size;
            ds4q_write_q8_k_block(xrow + (size_t)b * QK_K, block);
        }
    }
    return (size_t)nrows * row_size;
}

static void ds4q_write_q4_k_block_ref(const float *x, uint8_t *y) {
    enum { scales_off = 4, qs_off = 16 };
    uint8_t L[QK_K];
    uint8_t Laux[32];
    float weights[32];
    float mins[QK_K / 32];
    float scales[QK_K / 32];
    uint8_t *scales_out = y + scales_off;
    uint8_t *qs_out = y + qs_off;

    float max_scale = 0;
    float max_min = 0;
    for (int j = 0; j < QK_K / 32; j++) {
        float sum_x2 = 0;
        for (int l = 0; l < 32; l++) sum_x2 += x[32 * j + l] * x[32 * j + l];
        float av_x = sqrtf(sum_x2 / 32);
        for (int l = 0; l < 32; l++) weights[l] = av_x + fabsf(x[32 * j + l]);
        scales[j] = ds4q_make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j,
                                           &mins[j], Laux, -1.0f, 0.1f, 20, false);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }

    float inv_scale = max_scale > 0 ? 63.0f / max_scale : 0.0f;
    float inv_min = max_min > 0 ? 63.0f / max_min : 0.0f;
    for (int j = 0; j < QK_K / 32; j++) {
        uint8_t ls = ds4q_nearest_int(inv_scale * scales[j]);
        uint8_t lm = ds4q_nearest_int(inv_min * mins[j]);
        ls = DS4Q_MIN(63, ls);
        lm = DS4Q_MIN(63, lm);
        if (j < 4) {
            scales_out[j] = ls;
            scales_out[j + 4] = lm;
        } else {
            scales_out[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            scales_out[j - 4] |= ((ls >> 4) << 6);
            scales_out[j - 0] |= ((lm >> 4) << 6);
        }
    }

    uint16_t d = ds4q_f32_to_f16(max_scale / 63.0f);
    uint16_t dmin = ds4q_f32_to_f16(max_min / 63.0f);
    memcpy(y + 0, &d, sizeof(d));
    memcpy(y + 2, &dmin, sizeof(dmin));

    uint8_t sc, m;
    for (int j = 0; j < QK_K / 32; j++) {
        ds4q_get_scale_min_k4(j, scales_out, &sc, &m);
        const float dd = ds4q_f16_to_f32(d) * sc;
        if (!dd) continue;
        const float dm = ds4q_f16_to_f32(dmin) * m;
        for (int ii = 0; ii < 32; ii++) {
            int l = ds4q_nearest_int((x[32 * j + ii] + dm) / dd);
            l = DS4Q_MAX(0, DS4Q_MIN(15, l));
            L[32 * j + ii] = l;
        }
    }

    uint8_t *q = qs_out;
    for (int j = 0; j < QK_K; j += 64) {
        for (int l = 0; l < 32; l++) q[l] = L[j + l] | (L[j + l + 32] << 4);
        q += 32;
    }
}

static void ds4q_write_q4_k_block_weighted(const float *x, uint8_t *y, const float *quant_weights) {
    enum { scales_off = 4, qs_off = 16 };
    uint8_t L[QK_K];
    uint8_t Laux[32];
    uint8_t Ls[QK_K / 32];
    uint8_t Lm[QK_K / 32];
    float weights[32];
    float sw[QK_K / 32];
    float mins[QK_K / 32];
    float scales[QK_K / 32];
    uint8_t *scales_out = y + scales_off;
    uint8_t *qs_out = y + qs_off;

    float sum_x2 = 0;
    for (int l = 0; l < QK_K; l++) sum_x2 += x[l] * x[l];
    float sigma2 = 2 * sum_x2 / QK_K;
    float av_x = sqrtf(sigma2);

    for (int j = 0; j < QK_K / 32; j++) {
        if (quant_weights) {
            const float *qw = quant_weights + 32 * j;
            for (int l = 0; l < 32; l++) weights[l] = qw[l] * sqrtf(sigma2 + x[32 * j + l] * x[32 * j + l]);
        } else {
            for (int l = 0; l < 32; l++) weights[l] = av_x + fabsf(x[32 * j + l]);
        }
        float sumw = 0;
        for (int l = 0; l < 32; l++) sumw += weights[l];
        sw[j] = sumw;
        scales[j] = ds4q_make_qkx3_quants(32, 15, x + 32 * j, weights, L + 32 * j,
                                           &mins[j], Laux, -0.9f, 0.05f, 36, false);
    }

    float d_block = ds4q_make_qp_quants(QK_K / 32, 63, scales, Ls, sw);
    float m_block = ds4q_make_qp_quants(QK_K / 32, 63, mins, Lm, sw);
    for (int j = 0; j < QK_K / 32; j++) {
        uint8_t ls = Ls[j];
        uint8_t lm = Lm[j];
        if (j < 4) {
            scales_out[j] = ls;
            scales_out[j + 4] = lm;
        } else {
            scales_out[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            scales_out[j - 4] |= ((ls >> 4) << 6);
            scales_out[j - 0] |= ((lm >> 4) << 6);
        }
    }

    uint16_t d = ds4q_f32_to_f16(d_block);
    uint16_t dmin = ds4q_f32_to_f16(m_block);
    memcpy(y + 0, &d, sizeof(d));
    memcpy(y + 2, &dmin, sizeof(dmin));

    uint8_t sc, m;
    for (int j = 0; j < QK_K / 32; j++) {
        ds4q_get_scale_min_k4(j, scales_out, &sc, &m);
        const float dd = ds4q_f16_to_f32(d) * sc;
        if (!dd) continue;
        const float dm = ds4q_f16_to_f32(dmin) * m;
        for (int ii = 0; ii < 32; ii++) {
            int l = ds4q_nearest_int((x[32 * j + ii] + dm) / dd);
            l = DS4Q_MAX(0, DS4Q_MIN(15, l));
            L[32 * j + ii] = l;
        }
    }

    uint8_t *q = qs_out;
    for (int j = 0; j < QK_K; j += 64) {
        for (int l = 0; l < 32; l++) q[l] = L[j + l] | (L[j + l + 32] << 4);
        q += 32;
    }
}

static size_t ds4q_quantize_q4_k(const float *src, void *dst, int64_t start,
                                 int64_t nrows, int64_t ncols, const float *quant_weights) {
    const size_t row_size = ds4q_row_size(DS4Q_TYPE_Q4_K, ncols);
    const int64_t start_row = start / ncols;
    uint8_t *out = (uint8_t *)dst + (size_t)start_row * row_size;
    const int64_t blocks_per_row = ncols / QK_K;

    for (int64_t row = 0; row < nrows; row++) {
        const float *xrow = src + start + (size_t)row * (size_t)ncols;
        for (int64_t b = 0; b < blocks_per_row; b++) {
            uint8_t *block = out + (size_t)row * row_size + (size_t)b * ds4q_type_traits[DS4Q_TYPE_Q4_K].type_size;
            const float *x = xrow + (size_t)b * QK_K;
            if (quant_weights) {
                ds4q_write_q4_k_block_weighted(x, block, quant_weights + (size_t)b * QK_K);
            } else {
                ds4q_write_q4_k_block_ref(x, block);
            }
        }
    }
    return (size_t)nrows * row_size;
}

static void ds4q_write_q2_k_block_ref(const float *x, uint8_t *y) {
    enum { scales_off = 0, qs_off = 16, d_off = 80, dmin_off = 82 };
    const float q4scale = 15.0f;
    uint8_t L[QK_K];
    uint8_t Laux[16];
    float weights[16];
    float mins[QK_K / 16];
    float scales[QK_K / 16];
    uint8_t *scales_out = y + scales_off;
    uint8_t *qs_out = y + qs_off;

    float max_scale = 0;
    float max_min = 0;
    for (int j = 0; j < QK_K / 16; j++) {
        for (int l = 0; l < 16; l++) weights[l] = fabsf(x[16 * j + l]);
        scales[j] = ds4q_make_qkx2_quants(16, 3, x + 16 * j, weights, L + 16 * j,
                                           &mins[j], Laux, -0.5f, 0.1f, 15, true);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }

    uint16_t hd, hmin;
    if (max_scale > 0) {
        float iscale = q4scale / max_scale;
        for (int j = 0; j < QK_K / 16; j++) scales_out[j] = ds4q_nearest_int(iscale * scales[j]);
        hd = ds4q_f32_to_f16(max_scale / q4scale);
    } else {
        memset(scales_out, 0, QK_K / 16);
        hd = ds4q_f32_to_f16(0.0f);
    }
    if (max_min > 0) {
        float iscale = q4scale / max_min;
        for (int j = 0; j < QK_K / 16; j++) scales_out[j] |= ds4q_nearest_int(iscale * mins[j]) << 4;
        hmin = ds4q_f32_to_f16(max_min / q4scale);
    } else {
        hmin = ds4q_f32_to_f16(0.0f);
    }
    memcpy(y + d_off, &hd, sizeof(hd));
    memcpy(y + dmin_off, &hmin, sizeof(hmin));

    for (int j = 0; j < QK_K / 16; j++) {
        const float d = ds4q_f16_to_f32(hd) * (scales_out[j] & 0xF);
        if (!d) continue;
        const float dm = ds4q_f16_to_f32(hmin) * (scales_out[j] >> 4);
        for (int ii = 0; ii < 16; ii++) {
            int l = ds4q_nearest_int((x[16 * j + ii] + dm) / d);
            l = DS4Q_MAX(0, DS4Q_MIN(3, l));
            L[16 * j + ii] = l;
        }
    }

    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; l++) {
            qs_out[j / 4 + l] = L[j + l] | (L[j + l + 32] << 2) |
                                (L[j + l + 64] << 4) | (L[j + l + 96] << 6);
        }
    }
}

static void ds4q_write_q2_k_block_weighted(const float *x, uint8_t *y, const float *quant_weights) {
    enum { scales_off = 0, qs_off = 16, d_off = 80, dmin_off = 82 };
    uint8_t L[QK_K];
    uint8_t Laux[16];
    float mins[QK_K / 16];
    float scales[QK_K / 16];
    float sw[QK_K / 16];
    float weight[16];
    uint8_t Ls[QK_K / 16], Lm[QK_K / 16];
    uint8_t *scales_out = y + scales_off;
    uint8_t *qs_out = y + qs_off;

    memset(sw, 0, sizeof(sw));
    float sumx2 = 0;
    for (int j = 0; j < QK_K; j++) sumx2 += x[j] * x[j];
    float sigma2 = sumx2 / QK_K;
    for (int j = 0; j < QK_K / 16; j++) {
        const float *qw = quant_weights + 16 * j;
        for (int l = 0; l < 16; l++) weight[l] = qw[l] * sqrtf(sigma2 + x[16 * j + l] * x[16 * j + l]);
        for (int l = 0; l < QK_K / 16; l++) sw[j] += weight[l];
        scales[j] = ds4q_make_qkx3_quants(16, 3, x + 16 * j, weight, L + 16 * j,
                                           &mins[j], Laux, -0.9f, 0.05f, 36, false);
    }

    float dm = ds4q_make_qp_quants(QK_K / 16, 15, scales, Ls, sw);
    float mm = ds4q_make_qp_quants(QK_K / 16, 15, mins, Lm, sw);
    uint16_t hd = ds4q_f32_to_f16(dm);
    uint16_t hmin = ds4q_f32_to_f16(mm);
    memcpy(y + d_off, &hd, sizeof(hd));
    memcpy(y + dmin_off, &hmin, sizeof(hmin));
    dm = ds4q_f16_to_f32(hd);
    mm = ds4q_f16_to_f32(hmin);

    for (int j = 0; j < QK_K / 16; j++) scales_out[j] = Ls[j] | (Lm[j] << 4);

    for (int j = 0; j < QK_K / 16; j++) {
        const float d = dm * (scales_out[j] & 0xF);
        if (!d) continue;
        const float m = mm * (scales_out[j] >> 4);
        for (int ii = 0; ii < 16; ii++) {
            int l = ds4q_nearest_int((x[16 * j + ii] + m) / d);
            l = DS4Q_MAX(0, DS4Q_MIN(3, l));
            L[16 * j + ii] = l;
        }
    }

    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; l++) {
            qs_out[j / 4 + l] = L[j + l] | (L[j + l + 32] << 2) |
                                (L[j + l + 64] << 4) | (L[j + l + 96] << 6);
        }
    }
}

static size_t ds4q_quantize_q2_k(const float *src, void *dst, int64_t start,
                                 int64_t nrows, int64_t ncols, const float *quant_weights) {
    const size_t row_size = ds4q_row_size(DS4Q_TYPE_Q2_K, ncols);
    const int64_t start_row = start / ncols;
    uint8_t *out = (uint8_t *)dst + (size_t)start_row * row_size;
    const int64_t blocks_per_row = ncols / QK_K;

    for (int64_t row = 0; row < nrows; row++) {
        const float *xrow = src + start + (size_t)row * (size_t)ncols;
        for (int64_t b = 0; b < blocks_per_row; b++) {
            uint8_t *block = out + (size_t)row * row_size + (size_t)b * ds4q_type_traits[DS4Q_TYPE_Q2_K].type_size;
            const float *x = xrow + (size_t)b * QK_K;
            if (quant_weights) {
                ds4q_write_q2_k_block_weighted(x, block, quant_weights + (size_t)b * QK_K);
            } else {
                ds4q_write_q2_k_block_ref(x, block);
            }
        }
    }
    return (size_t)nrows * row_size;
}

/* ---- Q3_K (ggml block_q3_K: hmask[32] qs[64] scales[12] f16 d = 110 B / 256) ----
 * Port of ggml make_q3_quants / make_qx_quants / quantize_row_q3_K_{ref,impl}.
 * Default is the ggml reference path (what llama.cpp uses without imatrix).
 * DS4Q_Q3K_MODE=w2 selects the weighted path with importance = x^2 (or the
 * imatrix when one is provided). */
static float ds4q_make_q3_quants(int n, int nmax, const float *x, int8_t *L, bool do_rmse) {
    float max = 0, amax = 0;
    for (int i = 0; i < n; i++) {
        const float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max = x[i]; }
    }
    if (amax < DS4Q_GROUP_MAX_EPS) {
        for (int i = 0; i < n; i++) L[i] = 0;
        return 0.0f;
    }
    const float iscale = -nmax / max;
    if (do_rmse) {
        float sumlx = 0, suml2 = 0;
        for (int i = 0; i < n; i++) {
            int l = ds4q_nearest_int(iscale * x[i]);
            l = DS4Q_MAX(-nmax, DS4Q_MIN(nmax - 1, l));
            L[i] = (int8_t)l;
            const float w = x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        for (int itry = 0; itry < 5; itry++) {
            int n_changed = 0;
            for (int i = 0; i < n; i++) {
                const float w = x[i] * x[i];
                float slx = sumlx - w * x[i] * L[i];
                if (slx > 0) {
                    float sl2 = suml2 - w * L[i] * L[i];
                    int new_l = ds4q_nearest_int(x[i] * sl2 / slx);
                    new_l = DS4Q_MAX(-nmax, DS4Q_MIN(nmax - 1, new_l));
                    if (new_l != L[i]) {
                        slx += w * x[i] * new_l;
                        sl2 += w * new_l * new_l;
                        if (sl2 > 0 && slx * slx * suml2 > sumlx * sumlx * sl2) {
                            L[i] = (int8_t)new_l;
                            sumlx = slx;
                            suml2 = sl2;
                            n_changed++;
                        }
                    }
                }
            }
            if (!n_changed) break;
        }
        for (int i = 0; i < n; i++) L[i] += nmax;
        return sumlx / suml2;
    }
    for (int i = 0; i < n; i++) {
        int l = ds4q_nearest_int(iscale * x[i]);
        l = DS4Q_MAX(-nmax, DS4Q_MIN(nmax - 1, l));
        L[i] = (int8_t)(l + nmax);
    }
    return 1 / iscale;
}

static float ds4q_make_qx_quants(int n, int nmax, const float *x, int8_t *L, const float *qw) {
    float max = 0, amax = 0;
    for (int i = 0; i < n; i++) {
        const float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max = x[i]; }
    }
    if (amax < DS4Q_GROUP_MAX_EPS) {
        for (int i = 0; i < n; i++) L[i] = 0;
        return 0.0f;
    }
    float iscale = -nmax / max;
    float sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; i++) {
        int l = ds4q_nearest_int(iscale * x[i]);
        l = DS4Q_MAX(-nmax, DS4Q_MIN(nmax - 1, l));
        L[i] = (int8_t)(l + nmax);
        const float w = qw ? qw[i] : x[i] * x[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.0f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; is++) {
        if (is == 0) continue;
        iscale = -(nmax + 0.1f * is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; i++) {
            int l = ds4q_nearest_int(iscale * x[i]);
            l = DS4Q_MAX(-nmax, DS4Q_MIN(nmax - 1, l));
            const float w = qw ? qw[i] : x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        if (suml2 > 0 && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; i++) {
                int l = ds4q_nearest_int(iscale * x[i]);
                L[i] = (int8_t)(nmax + DS4Q_MAX(-nmax, DS4Q_MIN(nmax - 1, l)));
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

static void ds4q_q3_k_finish_block(const float *x, uint8_t *y, int8_t *L) {
    enum { hmask_off = 0, qs_off = 32, scales_off = 96, d_off = 108 };
    uint8_t *sc_out = y + scales_off;
    uint16_t hd;
    memcpy(&hd, y + d_off, sizeof(hd));
    const float d_all = ds4q_f16_to_f32(hd);
    for (int j = 0; j < QK_K / 16; j++) {
        int sc = j < 8 ? (sc_out[j] & 0xF) : (sc_out[j - 8] >> 4);
        sc = (sc | (((sc_out[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32;
        const float d = d_all * sc;
        if (!d) continue;
        for (int ii = 0; ii < 16; ii++) {
            int l = ds4q_nearest_int(x[16 * j + ii] / d);
            l = DS4Q_MAX(-4, DS4Q_MIN(3, l));
            L[16 * j + ii] = (int8_t)(l + 4);
        }
    }
    uint8_t *hmask = y + hmask_off;
    memset(hmask, 0, QK_K / 8);
    int m = 0;
    uint8_t hm = 1;
    for (int j = 0; j < QK_K; j++) {
        if (L[j] > 3) {
            hmask[m] |= hm;
            L[j] -= 4;
        }
        if (++m == QK_K / 8) { m = 0; hm <<= 1; }
    }
    uint8_t *qs = y + qs_off;
    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; l++) {
            qs[j / 4 + l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 2) |
                                      (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }
}

static void ds4q_q3_k_pack_scale(uint8_t *sc_out, int j, int l) {
    if (j < 8) sc_out[j] = (uint8_t)(l & 0xF);
    else sc_out[j - 8] |= (uint8_t)((l & 0xF) << 4);
    l >>= 4;
    sc_out[j % 4 + 8] |= (uint8_t)(l << (2 * (j / 4)));
}

static void ds4q_write_q3_k_block_ref(const float *x, uint8_t *y) {
    int8_t L[QK_K];
    float scales[QK_K / 16];
    float max_scale = 0, amax = 0;
    for (int j = 0; j < QK_K / 16; j++) {
        scales[j] = ds4q_make_q3_quants(16, 4, x + 16 * j, L + 16 * j, true);
        const float scale = fabsf(scales[j]);
        if (scale > amax) { amax = scale; max_scale = scales[j]; }
    }
    uint8_t *sc_out = y + 96;
    memset(sc_out, 0, 12);
    uint16_t hd;
    if (max_scale) {
        const float iscale = -32.f / max_scale;
        for (int j = 0; j < QK_K / 16; j++) {
            int l = ds4q_nearest_int(iscale * scales[j]);
            l = DS4Q_MAX(-32, DS4Q_MIN(31, l)) + 32;
            ds4q_q3_k_pack_scale(sc_out, j, l);
        }
        hd = ds4q_f32_to_f16(1 / iscale);
    } else {
        hd = ds4q_f32_to_f16(0.0f);
    }
    memcpy(y + 108, &hd, sizeof(hd));
    ds4q_q3_k_finish_block(x, y, L);
}

static void ds4q_write_q3_k_block_weighted(const float *x, uint8_t *y, const float *quant_weights) {
    int8_t L[QK_K];
    float scales[QK_K / 16];
    float weight[16];
    float sw[QK_K / 16];
    int8_t Ls[QK_K / 16];
    float sumx2 = 0;
    for (int j = 0; j < QK_K; j++) sumx2 += x[j] * x[j];
    const float sigma2 = 2 * sumx2 / QK_K;
    for (int j = 0; j < QK_K / 16; j++) {
        if (quant_weights) {
            const float *qw = quant_weights + 16 * j;
            for (int l = 0; l < 16; l++) weight[l] = qw[l] * sqrtf(sigma2 + x[16 * j + l] * x[16 * j + l]);
        } else {
            for (int l = 0; l < 16; l++) weight[l] = x[16 * j + l] * x[16 * j + l];
        }
        float sumw = 0;
        for (int l = 0; l < 16; l++) sumw += weight[l];
        sw[j] = sumw;
        scales[j] = ds4q_make_qx_quants(16, 4, x + 16 * j, L + 16 * j, weight);
    }
    uint8_t *sc_out = y + 96;
    memset(sc_out, 0, 12);
    const float d_block = ds4q_make_qx_quants(QK_K / 16, 32, scales, Ls, sw);
    for (int j = 0; j < QK_K / 16; j++) ds4q_q3_k_pack_scale(sc_out, j, Ls[j]);
    const uint16_t hd = ds4q_f32_to_f16(d_block);
    memcpy(y + 108, &hd, sizeof(hd));
    ds4q_q3_k_finish_block(x, y, L);
}

/* Optimized Q3_K block encoder (Lever 2):
 * Directly minimizes sum_{j=0..15} sum_{i=0..15} w[16*j+i] * (x[16*j+i] - d_all * s_j * q_{j,i})^2
 * over FP16 super-scale d_all, signed 6-bit sub-scales s_j in [-32, 31],
 * and signed 3-bit quants q_{j,i} in [-4, 3].
 *   opt_mode == 1: pure imatrix weights w = qw (exact diagonal Hessian MSE)
 *   opt_mode == 2: mild weight blend w = qw * (sigma2 + x^2)^0.25
 *   opt_mode == 3: llama.cpp blend w = qw * sqrt(sigma2 + x^2)
 */
static inline int ds4q_clamped_nearest_int(float fval, int lo, int hi) {
    if (!isfinite(fval)) return 0;
    if (fval <= (float)lo) return lo;
    if (fval >= (float)hi) return hi;
    int l = ds4q_nearest_int(fval);
    if (l < lo) l = lo;
    if (l > hi) l = hi;
    return l;
}

static inline float ds4q_q3k_sub_err(const float *x, const float *w, float d) {
    if (!isfinite(d) || d == 0.0f) {
        float err = 0.0f;
        for (int i = 0; i < 16; i++) err += w[i] * x[i] * x[i];
        return err;
    }
    const float id = 1.0f / d;
    float err = 0.0f;
    for (int i = 0; i < 16; i++) {
        const int l = ds4q_clamped_nearest_int(x[i] * id, -4, 3);
        const float diff = x[i] - d * (float)l;
        err += w[i] * diff * diff;
    }
    return err;
}

static float ds4q_q3k_best_sub_scale(const float *x, const float *w, float *out_wq2) {
    float amax = 0.0f;
    float sum_w = 0.0f, sum_wx2 = 0.0f;
    for (int i = 0; i < 16; i++) {
        const float ax = fabsf(x[i]);
        if (ax > amax) amax = ax;
        sum_w += w[i];
        sum_wx2 += w[i] * x[i] * x[i];
    }
    if (amax < DS4Q_GROUP_MAX_EPS || sum_wx2 <= 0.0f || sum_w <= 0.0f) {
        *out_wq2 = 0.0f;
        return 0.0f;
    }
    const float rms = sqrtf(sum_wx2 / sum_w);
    /* Candidate positive magnitudes covering both weighted-RMS scale (handles
     * low-importance outliers!) and max-abs scale (standard range). */
    float cands[11];
    static const float rms_mult[7] = { 0.32f, 0.42f, 0.52f, 0.64f, 0.78f, 0.96f, 1.20f };
    for (int k = 0; k < 7; k++) cands[k] = rms * rms_mult[k];
    cands[7]  = amax / 4.4f;
    cands[8]  = amax / 3.7f;
    cands[9]  = amax / 3.1f;
    cands[10] = amax / 2.5f;

    float best_score = -1.0f;
    float best_scale = 0.0f;
    float best_wq2 = 0.0f;

    for (int k = 0; k < 11; k++) {
        const float d0 = cands[k];
        if (d0 < DS4Q_GROUP_MAX_EPS) continue;
        for (int sgn = 0; sgn < 2; sgn++) {
            const float inv_d = (sgn == 0 ? 1.0f : -1.0f) / d0;
            float sum_wxq = 0.0f, sum_wq2 = 0.0f;
            for (int i = 0; i < 16; i++) {
                const int l = ds4q_clamped_nearest_int(x[i] * inv_d, -4, 3);
                const float wi = w[i];
                sum_wxq += wi * x[i] * (float)l;
                sum_wq2 += wi * (float)(l * l);
            }
            if (sum_wq2 > 0.0f) {
                const float sc = (sum_wxq * sum_wxq) / sum_wq2;
                if (isfinite(sc) && sc > best_score) {
                    best_score = sc;
                    best_scale = sum_wxq / sum_wq2;
                    best_wq2 = sum_wq2;
                }
            }
        }
    }

    /* 2 Lloyd-Max refinement steps on the winning scale */
    for (int it = 0; it < 2 && isfinite(best_scale) && fabsf(best_scale) > DS4Q_GROUP_MAX_EPS; it++) {
        const float inv_d = 1.0f / best_scale;
        float sum_wxq = 0.0f, sum_wq2 = 0.0f;
        for (int i = 0; i < 16; i++) {
            const int l = ds4q_clamped_nearest_int(x[i] * inv_d, -4, 3);
            const float wi = w[i];
            sum_wxq += wi * x[i] * (float)l;
            sum_wq2 += wi * (float)(l * l);
        }
        if (sum_wq2 <= 0.0f) break;
        const float sc = (sum_wxq * sum_wxq) / sum_wq2;
        if (isfinite(sc) && sc > best_score * (1.0f + 1e-6f)) {
            best_score = sc;
            best_scale = sum_wxq / sum_wq2;
            best_wq2 = sum_wq2;
        } else {
            break;
        }
    }

    *out_wq2 = isfinite(best_wq2) ? best_wq2 : 0.0f;
    return isfinite(best_scale) ? best_scale : 0.0f;
}

static inline int ds4q_q3k_best_sub_int_scale(const float *x, const float *w, float d_all,
                                              float target_scale, int rad, float *out_err) {
    int s0 = 0;
    if (isfinite(d_all) && fabsf(d_all) > DS4Q_GROUP_MAX_EPS && isfinite(target_scale)) {
        s0 = ds4q_clamped_nearest_int(target_scale / d_all, -32, 31);
    }
    int best_s = s0;
    float best_e = ds4q_q3k_sub_err(x, w, d_all * (float)s0);

    /* Local neighborhood around s0 */
    const int lo = DS4Q_MAX(-32, s0 - rad);
    const int hi = DS4Q_MIN(31, s0 + rad);
    for (int s = lo; s <= hi; s++) {
        if (s == s0) continue;
        const float e = ds4q_q3k_sub_err(x, w, d_all * (float)s);
        if (e < best_e) { best_e = e; best_s = s; }
    }
    /* Also check negated neighborhood (flips -4/+3 asymmetry!) */
    const int ns0 = DS4Q_MAX(-32, DS4Q_MIN(31, -s0));
    const int nlo = DS4Q_MAX(-32, ns0 - 1);
    const int nhi = DS4Q_MIN(31, ns0 + 1);
    for (int s = nlo; s <= nhi; s++) {
        if (s >= lo && s <= hi) continue;
        const float e = ds4q_q3k_sub_err(x, w, d_all * (float)s);
        if (e < best_e) { best_e = e; best_s = s; }
    }
    *out_err = best_e;
    return best_s;
}

static void ds4q_write_q3_k_block_opt(const float *x, uint8_t *y, const float *quant_weights, int opt_mode) {
    float w[QK_K];
    float deltas[16];
    float sw[16];
    int8_t Ls_init[16];

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; i++) {
        if (!isfinite(x[i])) {
            memset(y, 0, 110);
            return;
        }
        sumx2 += x[i] * x[i];
    }
    if (!isfinite(sumx2) || sumx2 <= 0.0f) {
        memset(y, 0, 110);
        return;
    }
    const float sigma2 = 2.0f * sumx2 / (float)QK_K;
    if (quant_weights) {
        for (int i = 0; i < QK_K; i++) {
            const float qwi = (isfinite(quant_weights[i]) && quant_weights[i] > 0.0f) ? quant_weights[i] : 0.0f;
            if (opt_mode == 1) {
                w[i] = qwi;
            } else if (opt_mode == 2) {
                w[i] = qwi * sqrtf(sqrtf(sigma2 + x[i] * x[i]));
            } else {
                w[i] = qwi * sqrtf(sigma2 + x[i] * x[i]);
            }
        }
    } else {
        for (int i = 0; i < QK_K; i++) w[i] = x[i] * x[i] + 1e-12f;
    }

    for (int j = 0; j < 16; j++) {
        deltas[j] = ds4q_q3k_best_sub_scale(x + 16 * j, w + 16 * j, &sw[j]);
    }

    /* Initial super-scale via exact second-order weighted scale quantizer */
    const float d_init = ds4q_make_qx_quants(16, 32, deltas, Ls_init, sw);
    if (!isfinite(d_init) || fabsf(d_init) < DS4Q_GROUP_MAX_EPS) {
        memset(y, 0, 110);
        return;
    }

    /* Search candidate super-scales (including sign flip) on TRUE weighted block MSE */
    static const float d_mults[9] = { 1.00f, -1.00f, 0.88f, 0.94f, 1.06f, 1.14f, 0.80f, 1.24f, -0.94f };
    float best_total_err = FLT_MAX;
    uint16_t best_hd = ds4q_f32_to_f16(d_init);
    int best_s[16];
    memset(best_s, 0, sizeof(best_s));

    for (int m = 0; m < 9; m++) {
        const uint16_t hd = ds4q_f32_to_f16(d_init * d_mults[m]);
        const float d_all = ds4q_f16_to_f32(hd);
        if (fabsf(d_all) < DS4Q_GROUP_MAX_EPS) continue;
        float tot_e = 0.0f;
        int cur_s[16];
        for (int j = 0; j < 16; j++) {
            float ej;
            cur_s[j] = ds4q_q3k_best_sub_int_scale(x + 16 * j, w + 16 * j, d_all, deltas[j], 2, &ej);
            tot_e += ej;
            if (tot_e >= best_total_err) break;
        }
        if (tot_e < best_total_err) {
            best_total_err = tot_e;
            best_hd = hd;
            memcpy(best_s, cur_s, sizeof(cur_s));
        }
    }

    /* Alternating coordinate descent: closed-form d_all <-> per-subblock s_j */
    for (int it = 0; it < 4; it++) {
        const float d_cur = ds4q_f16_to_f32(best_hd);
        if (fabsf(d_cur) < DS4Q_GROUP_MAX_EPS) break;
        double num = 0.0, den = 0.0;
        for (int j = 0; j < 16; j++) {
            const int sj = best_s[j];
            if (sj == 0) continue;
            const float dj = d_cur * (float)sj;
            const float idj = 1.0f / dj;
            const float *xj = x + 16 * j;
            const float *wj = w + 16 * j;
            double s_wxq = 0.0, s_wq2 = 0.0;
            for (int i = 0; i < 16; i++) {
                const int l = ds4q_clamped_nearest_int(xj[i] * idj, -4, 3);
                const double wi = (double)wj[i];
                s_wxq += wi * (double)xj[i] * (double)l;
                s_wq2 += wi * (double)(l * l);
            }
            num += (double)sj * s_wxq;
            den += (double)(sj * sj) * s_wq2;
        }
        if (!(den > 0.0)) break;
        const uint16_t new_hd = ds4q_f32_to_f16((float)(num / den));
        const float new_d = ds4q_f16_to_f32(new_hd);
        if (fabsf(new_d) < DS4Q_GROUP_MAX_EPS) break;

        float tot_e = 0.0f;
        int cur_s[16];
        for (int j = 0; j < 16; j++) {
            float ej;
            cur_s[j] = ds4q_q3k_best_sub_int_scale(x + 16 * j, w + 16 * j, new_d, new_d * (float)best_s[j], 2, &ej);
            tot_e += ej;
        }
        if (tot_e < best_total_err * (1.0f - 1e-6f)) {
            best_total_err = tot_e;
            best_hd = new_hd;
            memcpy(best_s, cur_s, sizeof(cur_s));
        } else {
            break;
        }
    }

    /* Pack exact block_q3_K: hmask[32], qs[64], scales[12], f16 d */
    uint8_t *sc_out = y + 96;
    memset(sc_out, 0, 12);
    for (int j = 0; j < 16; j++) ds4q_q3_k_pack_scale(sc_out, j, best_s[j] + 32);
    memcpy(y + 108, &best_hd, sizeof(best_hd));

    int8_t L[QK_K];
    const float d_all = ds4q_f16_to_f32(best_hd);
    for (int j = 0; j < 16; j++) {
        const float dj = d_all * (float)best_s[j];
        if (dj == 0.0f || !isfinite(dj)) {
            for (int i = 0; i < 16; i++) L[16 * j + i] = 4;
        } else {
            const float idj = 1.0f / dj;
            for (int i = 0; i < 16; i++) {
                const int l = ds4q_clamped_nearest_int(x[16 * j + i] * idj, -4, 3);
                L[16 * j + i] = (int8_t)(l + 4);
            }
        }
    }
    uint8_t *hmask = y;
    memset(hmask, 0, QK_K / 8);
    int m = 0;
    uint8_t hm = 1;
    for (int j = 0; j < QK_K; j++) {
        if (L[j] > 3) {
            hmask[m] |= hm;
            L[j] -= 4;
        }
        if (++m == QK_K / 8) { m = 0; hm <<= 1; }
    }
    uint8_t *qs = y + 32;
    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; l++) {
            qs[j / 4 + l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 2) |
                                      (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }
}

static int g_ds4q_q3k_weighted_mode = 0;
static pthread_once_t g_ds4q_q3k_mode_once = PTHREAD_ONCE_INIT;

static void ds4q_q3k_mode_init_once(void) {
    const char *s = getenv("DS4Q_Q3K_MODE");
    g_ds4q_q3k_weighted_mode = (s && !strcmp(s, "w2")) ? 1 : 0;
}

static int ds4q_q3k_opt_mode(void) {
    const char *s = getenv("DS4Q_Q3K_OPT");
    if (!s || !s[0]) return 0;
    return atoi(s);
}

static int ds4q_q3k_weighted_mode(void) {
    pthread_once(&g_ds4q_q3k_mode_once, ds4q_q3k_mode_init_once);
    return g_ds4q_q3k_weighted_mode;
}

static size_t ds4q_quantize_q3_k(const float *src, void *dst, int64_t start,
                                 int64_t nrows, int64_t ncols, const float *quant_weights) {
    const size_t row_size = ds4q_row_size(DS4Q_TYPE_Q3_K, ncols);
    const int64_t start_row = start / ncols;
    uint8_t *out = (uint8_t *)dst + (size_t)start_row * row_size;
    const int64_t blocks_per_row = ncols / QK_K;
    const int opt_mode = ds4q_q3k_opt_mode();
    const bool weighted = quant_weights || ds4q_q3k_weighted_mode();
    for (int64_t row = 0; row < nrows; row++) {
        const float *xrow = src + start + (size_t)row * (size_t)ncols;
        for (int64_t b = 0; b < blocks_per_row; b++) {
            uint8_t *block = out + (size_t)row * row_size + (size_t)b * 110;
            const float *x = xrow + (size_t)b * QK_K;
            if (opt_mode > 0) {
                ds4q_write_q3_k_block_opt(x, block, quant_weights ? quant_weights + (size_t)b * QK_K : NULL, opt_mode);
            } else if (weighted) {
                ds4q_write_q3_k_block_weighted(x, block, quant_weights ? quant_weights + (size_t)b * QK_K : NULL);
            } else {
                ds4q_write_q3_k_block_ref(x, block);
            }
        }
    }
    return (size_t)nrows * row_size;
}

void ds4q_dequantize_q3_k_row(const uint8_t *src, float *dst, int64_t ncols) {
    for (int64_t b = 0; b < ncols / QK_K; b++) {
        const uint8_t *blk = src + (size_t)b * 110;
        const uint8_t *hm = blk, *q = blk + 32, *sc = blk + 96;
        uint16_t hd;
        memcpy(&hd, blk + 108, sizeof(hd));
        const float d_all = ds4q_f16_to_f32(hd);
        float *y = dst + b * QK_K;
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                for (int half = 0; half < 2; half++) {
                    int s6 = is < 8 ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
                    s6 |= ((sc[8 + is % 4] >> (2 * (is / 4))) & 3) << 4;
                    const float dl = d_all * (s6 - 32);
                    is++;
                    for (int l = 0; l < 16; l++) {
                        const int ll = half * 16 + l;
                        *y++ = dl * ((int8_t)((q[ll] >> shift) & 3) - ((hm[ll] & m) ? 0 : 4));
                    }
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

typedef struct {
    uint64_t *grid;
    int *map;
    uint16_t *neighbours;
} ds4q_iq2_data;

static ds4q_iq2_data ds4q_iq2_xxs_data;

static int ds4q_iq2_compare_func(const void *left, const void *right) {
    const int *l = (const int *)left;
    const int *r = (const int *)right;
    return l[0] < r[0] ? -1 :
           l[0] > r[0] ?  1 :
           l[1] < r[1] ? -1 :
           l[1] > r[1] ?  1 : 0;
}

/*
 * IQ2_XXS quantizes a 256-value row block as eight 32-value groups.  Each
 * group stores four 8-value grid indices plus four 7-bit sign masks; the
 * single f16 block scale is refined by 4-bit per-group scale nibbles.
 *
 * The grid is tiny, but not every possible 2-bit 8-tuple is allowed.  During
 * initialization we build the direct map for allowed tuples and a nearest-grid
 * list for the missing ones, matching the GGML search exactly.
 */
static void ds4q_iq2_xxs_init(void) {
    if (ds4q_iq2_xxs_data.grid) return;
    pthread_mutex_lock(&ds4q_init_mutex);
    if (ds4q_iq2_xxs_data.grid) {
        pthread_mutex_unlock(&ds4q_init_mutex);
        return;
    }

    enum { grid_size = 256, map_size = 43692, neighbour_shells = 2 };
    static const uint16_t kgrid[256] = {
            0,     2,     5,     8,    10,    17,    20,    32,    34,    40,    42,    65,    68,    80,    88,    97,
          100,   128,   130,   138,   162,   257,   260,   272,   277,   320,   388,   408,   512,   514,   546,   642,
         1025,  1028,  1040,  1057,  1060,  1088,  1090,  1096,  1120,  1153,  1156,  1168,  1188,  1280,  1282,  1288,
         1312,  1350,  1385,  1408,  1425,  1545,  1552,  1600,  1668,  1700,  2048,  2053,  2056,  2068,  2088,  2113,
         2116,  2128,  2130,  2184,  2308,  2368,  2562,  2580,  4097,  4100,  4112,  4129,  4160,  4192,  4228,  4240,
         4245,  4352,  4360,  4384,  4432,  4442,  4480,  4644,  4677,  5120,  5128,  5152,  5157,  5193,  5248,  5400,
         5474,  5632,  5654,  6145,  6148,  6160,  6208,  6273,  6400,  6405,  6560,  6737,  8192,  8194,  8202,  8260,
         8289,  8320,  8322,  8489,  8520,  8704,  8706,  9217,  9220,  9232,  9280,  9302,  9472,  9537,  9572,  9872,
        10248, 10272, 10388, 10820, 16385, 16388, 16400, 16408, 16417, 16420, 16448, 16456, 16470, 16480, 16513, 16516,
        16528, 16640, 16672, 16737, 16768, 16773, 16897, 16912, 16968, 16982, 17000, 17408, 17416, 17440, 17536, 17561,
        17682, 17700, 17920, 18433, 18436, 18448, 18496, 18501, 18688, 18776, 18785, 18818, 19013, 19088, 20480, 20488,
        20497, 20505, 20512, 20608, 20616, 20740, 20802, 20900, 21137, 21648, 21650, 21770, 22017, 22100, 22528, 22545,
        22553, 22628, 22848, 23048, 24580, 24592, 24640, 24680, 24832, 24917, 25112, 25184, 25600, 25605, 25872, 25874,
        25988, 26690, 32768, 32770, 32778, 32833, 32898, 33028, 33048, 33088, 33297, 33793, 33796, 33808, 33813, 33856,
        33888, 34048, 34118, 34196, 34313, 34368, 34400, 34818, 35076, 35345, 36868, 36880, 36900, 36928, 37025, 37142,
        37248, 37445, 37888, 37922, 37956, 38225, 39041, 39200, 40962, 41040, 41093, 41225, 41472, 42008, 43088, 43268,
    };

    uint64_t *grid = malloc((size_t)grid_size * sizeof(grid[0]));
    int *map = malloc((size_t)map_size * sizeof(map[0]));
    int *dist2 = malloc((size_t)2 * grid_size * sizeof(dist2[0]));
    assert(grid && map && dist2);

    for (int k = 0; k < grid_size; k++) {
        int8_t *pos = (int8_t *)(grid + k);
        for (int i = 0; i < 8; i++) {
            int l = (kgrid[k] >> (2 * i)) & 3;
            pos[i] = 2 * l + 1;
        }
    }

    for (int i = 0; i < map_size; i++) map[i] = -1;
    for (int i = 0; i < grid_size; i++) map[kgrid[i]] = i;

    int8_t pos[8];
    int num_neighbors = 0;
    int num_not_in_map = 0;
    for (int i = 0; i < map_size; i++) {
        if (map[i] >= 0) continue;
        num_not_in_map++;
        for (int k = 0; k < 8; k++) pos[k] = 2 * ((i >> (2 * k)) & 3) + 1;
        for (int j = 0; j < grid_size; j++) {
            const int8_t *pg = (const int8_t *)(grid + j);
            int d2 = 0;
            for (int k = 0; k < 8; k++) d2 += (pg[k] - pos[k]) * (pg[k] - pos[k]);
            dist2[2 * j + 0] = d2;
            dist2[2 * j + 1] = j;
        }
        qsort(dist2, grid_size, 2 * sizeof(int), ds4q_iq2_compare_func);
        int d2 = dist2[0], have = 1;
        for (int j = 0; j < grid_size; j++) {
            if (dist2[2 * j] > d2) {
                if (have == neighbour_shells) break;
                d2 = dist2[2 * j];
                have++;
            }
            num_neighbors++;
        }
    }

    uint16_t *neighbours = malloc((size_t)(num_neighbors + num_not_in_map) * sizeof(neighbours[0]));
    assert(neighbours);
    int counter = 0;
    for (int i = 0; i < map_size; i++) {
        if (map[i] >= 0) continue;
        for (int k = 0; k < 8; k++) pos[k] = 2 * ((i >> (2 * k)) & 3) + 1;
        for (int j = 0; j < grid_size; j++) {
            const int8_t *pg = (const int8_t *)(grid + j);
            int d2 = 0;
            for (int k = 0; k < 8; k++) d2 += (pg[k] - pos[k]) * (pg[k] - pos[k]);
            dist2[2 * j + 0] = d2;
            dist2[2 * j + 1] = j;
        }
        qsort(dist2, grid_size, 2 * sizeof(int), ds4q_iq2_compare_func);
        map[i] = -(counter + 1);
        int d2 = dist2[0], have = 1;
        uint16_t *start = &neighbours[counter++];
        int n = 0;
        for (int j = 0; j < grid_size; j++) {
            if (dist2[2 * j] > d2) {
                if (have == neighbour_shells) break;
                d2 = dist2[2 * j];
                have++;
            }
            neighbours[counter++] = (uint16_t)dist2[2 * j + 1];
            n++;
        }
        *start = (uint16_t)n;
    }

    free(dist2);
    ds4q_iq2_xxs_data.map = map;
    ds4q_iq2_xxs_data.neighbours = neighbours;
    ds4q_iq2_xxs_data.grid = grid;
    pthread_mutex_unlock(&ds4q_init_mutex);
}

static int ds4q_iq2_find_best_neighbour(const uint16_t *neighbours, const uint64_t *grid,
                                        const float *xval, const float *weight,
                                        float scale, uint8_t *L) {
    int num_neighbors = neighbours[0];
    assert(num_neighbors > 0);
    float best_d2 = FLT_MAX;
    int grid_index = -1;
    for (int j = 1; j <= num_neighbors; j++) {
        const int8_t *pg = (const int8_t *)(grid + neighbours[j]);
        float d2 = 0;
        for (int i = 0; i < 8; i++) {
            float q = pg[i];
            float diff = scale * q - xval[i];
            d2 += weight[i] * diff * diff;
        }
        if (d2 < best_d2) {
            best_d2 = d2;
            grid_index = neighbours[j];
        }
    }
    assert(grid_index >= 0);
    const int8_t *pg = (const int8_t *)(grid + grid_index);
    for (int i = 0; i < 8; i++) L[i] = (uint8_t)((pg[i] - 1) / 2);
    return grid_index;
}

static void ds4q_write_iq2_xxs_block(const float *x, uint8_t *y, const float *quant_weights) {
    enum { d_off = 0, qs_off = 2, block_size = 32, k_max_q = 3 };
    assert(quant_weights);

    uint32_t q2[2 * (QK_K / block_size)];
    float scales[QK_K / block_size];
    float weight[block_size];
    float xval[block_size];
    uint8_t L[block_size];
    uint8_t Laux[block_size];
    float waux[block_size];
    uint8_t block_signs[4];

    uint16_t hd = ds4q_f32_to_f16(0.0f);
    memcpy(y + d_off, &hd, sizeof(hd));
    memset(q2, 0, sizeof(q2));

    const uint64_t *grid = ds4q_iq2_xxs_data.grid;
    const int *map = ds4q_iq2_xxs_data.map;
    const uint16_t *neighbours = ds4q_iq2_xxs_data.neighbours;
    assert(grid && map && neighbours);

    float sumx2 = 0;
    for (int i = 0; i < QK_K; i++) sumx2 += x[i] * x[i];
    float sigma2 = sumx2 / QK_K;
    float max_scale = 0;

    for (int ib = 0; ib < QK_K / block_size; ib++) {
        const float *xb = x + block_size * ib;
        const float *qw = quant_weights + block_size * ib;
        for (int i = 0; i < block_size; i++) {
            weight[i] = qw[i] * sqrtf(sigma2 + xb[i] * xb[i]);
            waux[i] = sqrtf(weight[i]);
        }
        for (int k = 0; k < 4; k++) {
            int nflip = 0;
            uint8_t s = 0;
            for (int i = 0; i < 8; i++) {
                float v = xb[8 * k + i];
                if (v >= 0) {
                    xval[8 * k + i] = v;
                } else {
                    xval[8 * k + i] = -v;
                    nflip++;
                    s |= (uint8_t)(1u << i);
                }
            }
            if (nflip % 2) {
                int imin = 0;
                float min = weight[8 * k] * xb[8 * k] * xb[8 * k];
                for (int i = 1; i < 8; i++) {
                    float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                    if (ax < min) {
                        min = ax;
                        imin = i;
                    }
                }
                xval[8 * k + imin] = -xval[8 * k + imin];
                s ^= (uint8_t)(1u << imin);
            }
            block_signs[k] = s & 127;
        }

        float max = xval[0];
        for (int i = 1; i < block_size; i++) max = DS4Q_MAX(max, xval[i]);
        if (max < DS4Q_GROUP_MAX_EPS) {
            scales[ib] = 0;
            memset(L, 0, sizeof(L));
            continue;
        }

        float scale = ds4q_make_qp_quants(block_size, k_max_q + 1, xval, L, weight);
        float eff_max = scale * k_max_q;
        if (eff_max <= 0) {
            scales[ib] = 0;
            memset(L, 0, sizeof(L));
            continue;
        }

        float best = 0;
        for (int is = -6; is <= 6; is++) {
            float id = (2 * k_max_q - 1 + is * 0.1f) / eff_max;
            float this_scale = 1 / id;
            for (int k = 0; k < 4; k++) {
                uint16_t u = 0;
                for (int i = 0; i < 8; i++) {
                    int l = ds4q_nearest_int(0.5f * (id * xval[8 * k + i] - 1));
                    l = DS4Q_MAX(0, DS4Q_MIN(k_max_q - 1, l));
                    Laux[8 * k + i] = (uint8_t)l;
                    u |= (uint16_t)(l << (2 * i));
                }
                int grid_index = map[u];
                if (grid_index < 0) {
                    const uint16_t *nbs = neighbours - map[u] - 1;
                    ds4q_iq2_find_best_neighbour(nbs, grid, xval + 8 * k, waux + 8 * k,
                                                 this_scale, Laux + 8 * k);
                }
            }
            float sumqx = 0, sumq2 = 0;
            for (int i = 0; i < block_size; i++) {
                float w = weight[i];
                float q = 2 * Laux[i] + 1;
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0 && sumqx * sumqx > best * sumq2) {
                scale = sumqx / sumq2;
                best = scale * sumqx;
                memcpy(L, Laux, sizeof(L));
            }
        }

        if (scale > 0) {
            float id = 1 / scale;
            for (int k = 0; k < 4; k++) {
                uint16_t u = 0;
                for (int i = 0; i < 8; i++) {
                    int l = ds4q_nearest_int(0.5f * (id * xval[8 * k + i] - 1));
                    l = DS4Q_MAX(0, DS4Q_MIN(k_max_q - 1, l));
                    u |= (uint16_t)(l << (2 * i));
                }
                int grid_index = map[u];
                if (grid_index < 0) {
                    const uint16_t *nbs = neighbours - map[u] - 1;
                    grid_index = ds4q_iq2_find_best_neighbour(nbs, grid, xval + 8 * k,
                                                              waux + 8 * k, scale, L + 8 * k);
                }
                const int8_t *pg = (const int8_t *)(grid + grid_index);
                for (int i = 0; i < 8; i++) L[8 * k + i] = (uint8_t)((pg[i] - 1) / 2);
            }
            float sumqx = 0, sumq2 = 0;
            for (int i = 0; i < block_size; i++) {
                float w = weight[i];
                float q = 2 * L[i] + 1;
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0) scale = sumqx / sumq2;
        }

        if (scale < 0) {
            scale = -scale;
            for (int k = 0; k < 4; k++) block_signs[k] = (~block_signs[k]) & 127;
        }

        for (int k = 0; k < 4; k++) {
            uint16_t u = 0;
            for (int i = 0; i < 8; i++) u |= (uint16_t)(L[8 * k + i] << (2 * i));
            int grid_index = map[u];
            assert(grid_index >= 0);
            q2[2 * ib + 0] |= (uint32_t)grid_index << (8 * k);
            q2[2 * ib + 1] |= (uint32_t)block_signs[k] << (7 * k);
        }
        assert(scale >= 0);
        scales[ib] = scale;
        max_scale = DS4Q_MAX(max_scale, scale);
    }

    if (!max_scale) {
        memset(y + qs_off, 0, QK_K / 4);
        return;
    }

    float d = max_scale / 31;
    hd = ds4q_f32_to_f16(d);
    memcpy(y + d_off, &hd, sizeof(hd));
    float id = 1 / d;
    for (int ib = 0; ib < QK_K / block_size; ib++) {
        int l = ds4q_nearest_int(0.5f * (id * scales[ib] - 1));
        l = DS4Q_MAX(0, DS4Q_MIN(15, l));
        q2[2 * ib + 1] |= (uint32_t)l << 28;
    }
    memcpy(y + qs_off, q2, QK_K / 4);
}

static size_t ds4q_quantize_iq2_xxs(const float *src, void *dst, int64_t start,
                                    int64_t nrows, int64_t ncols, const float *quant_weights) {
    assert(quant_weights);
    ds4q_iq2_xxs_init();
    const size_t row_size = ds4q_row_size(DS4Q_TYPE_IQ2_XXS, ncols);
    const int64_t start_row = start / ncols;
    uint8_t *out = (uint8_t *)dst + (size_t)start_row * row_size;
    const int64_t blocks_per_row = ncols / QK_K;

    for (int64_t row = 0; row < nrows; row++) {
        const float *xrow = src + start + (size_t)row * (size_t)ncols;
        for (int64_t b = 0; b < blocks_per_row; b++) {
            uint8_t *block = out + (size_t)row * row_size + (size_t)b * ds4q_type_traits[DS4Q_TYPE_IQ2_XXS].type_size;
            ds4q_write_iq2_xxs_block(xrow + (size_t)b * QK_K, block,
                                     quant_weights + (size_t)b * QK_K);
        }
    }
    return (size_t)nrows * row_size;
}

const char *ds4q_type_name(ds4q_type type) {
    if (type < 0 || type >= DS4Q_TYPE_COUNT) return NULL;
    return ds4q_type_traits[type].name;
}

bool ds4q_can_quantize(ds4q_type type) {
    if (type < 0 || type >= DS4Q_TYPE_COUNT) return false;
    return ds4q_type_traits[type].can_quantize;
}

int64_t ds4q_block_size(ds4q_type type) {
    if (type < 0 || type >= DS4Q_TYPE_COUNT) return 0;
    return ds4q_type_traits[type].block_size;
}

size_t ds4q_row_size(ds4q_type type, int64_t ne) {
    if (type < 0 || type >= DS4Q_TYPE_COUNT) return 0;
    const ds4q_traits *tr = &ds4q_type_traits[type];
    if (tr->block_size <= 0 || tr->type_size == 0 || ne % tr->block_size != 0) return 0;
    return tr->type_size * (size_t)(ne / tr->block_size);
}

bool ds4q_requires_imatrix(ds4q_type type) {
    if (type < 0 || type >= DS4Q_TYPE_COUNT) return false;
    return ds4q_type_traits[type].requires_imatrix;
}

void ds4q_quantize_init(ds4q_type type) {
    if (type == DS4Q_TYPE_IQ2_XXS) {
        ds4q_iq2_xxs_init();
    }
}

static inline uint8_t ds4q_mxfp4_nibble(float v) {
    uint8_t sign = 0;
    if (v < 0.0f) {
        sign = 8;
        v = -v;
    }
    uint8_t idx = 0;
    if (v >= 0.25f) idx = 1;
    if (v >= 0.75f) idx = 2;
    if (v >= 1.25f) idx = 3;
    if (v >= 1.75f) idx = 4;
    if (v >= 2.50f) idx = 5;
    if (v >= 3.50f) idx = 6;
    if (v >= 5.00f) idx = 7;
    return (uint8_t)(sign | idx);
}

static size_t ds4q_quantize_mxfp4(const float *src, void *dst, int64_t start,
                                  int64_t nrows, int64_t ncols) {
    assert(ncols % 32 == 0);
    const int64_t nblocks = ncols / 32;
    const size_t row_bytes = (size_t)nblocks * 17;
    uint8_t *out = (uint8_t *)dst;
    for (int64_t r = 0; r < nrows; r++) {
        const float *x = src + (start + r) * ncols;
        uint8_t *o = out + (size_t)r * row_bytes;
        for (int64_t b = 0; b < nblocks; b++) {
            const float *xb = x + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(xb[i]);
                if (a > amax) amax = a;
            }
            uint8_t e = 0;
            float inv_d = 0.0f;
            if (amax > 0.0f) {
                int exp_i = (int)ceilf(log2f(amax / 6.0f));
                int ei = 127 + exp_i;
                if (ei < 0) ei = 0;
                if (ei > 254) ei = 254;
                e = (uint8_t)ei;
                float d = (e > 0) ? ldexpf(1.0f, (int)e - 127) : ldexpf(1.0f, -127);
                inv_d = 1.0f / d;
            }
            o[0] = e;
            for (int j = 0; j < 16; j++) {
                uint8_t lo = ds4q_mxfp4_nibble(xb[j] * inv_d);
                uint8_t hi = ds4q_mxfp4_nibble(xb[16 + j] * inv_d);
                o[1 + j] = (uint8_t)(lo | (hi << 4));
            }
            o += 17;
        }
    }
    return (size_t)nrows * row_bytes;
}

/* ---- Native MXFP4 checkpoints (OCP / compressed-tensors packing) ----
 * Source layout (Mistral 5 "PackMxfp4RoutedExperts", gpt-oss style):
 *   packed [nrows, ncols/2] u8: byte j of a row holds element 2j in the low
 *   nibble and element 2j+1 in the high nibble (E2M1 codes);
 *   scales [nrows, ncols/32] u8: E8M0 exponent, value = 2^(e-127).
 * ds4/GGML block_mxfp4 (17 bytes): e (same E8M0 byte) + qs[16] where qs[j]
 * low nibble = element j and high nibble = element j+16.
 * The repack only moves nibbles: it is bit-exact (no dequantization). */
size_t ds4q_mxfp4_ocp_repack(const uint8_t *packed, const uint8_t *scales, void *dst,
                             int64_t nrows, int64_t ncols) {
    if (ncols % 32 != 0) return 0;
    const int64_t nb = ncols / 32;
    uint8_t *o = (uint8_t *)dst;
    for (int64_t r = 0; r < nrows; r++) {
        const uint8_t *pr = packed + (size_t)r * (size_t)(ncols / 2);
        const uint8_t *sr = scales + (size_t)r * (size_t)nb;
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *pb = pr + b * 16;
            uint8_t nib[32];
            for (int j = 0; j < 16; j++) {
                nib[2 * j]     = pb[j] & 0x0f;
                nib[2 * j + 1] = pb[j] >> 4;
            }
            o[0] = sr[b];
            for (int j = 0; j < 16; j++) o[1 + j] = (uint8_t)(nib[j] | (nib[j + 16] << 4));
            o += 17;
        }
    }
    return (size_t)nrows * (size_t)nb * 17;
}

static const float ds4q_mxfp4_values[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/* Same decoding as ds4.c (ds4_e8m0_to_f32 + ds4_vec_dot_mxfp4_f32). */
static inline float ds4q_e8m0_to_f32(uint8_t e) {
    return ds4q_f32_from_bits(e == 0 ? UINT32_C(0x00400000) : (uint32_t)e << 23);
}

void ds4q_dequantize_mxfp4_row(const void *src, float *dst, int64_t ncols) {
    const uint8_t *b = (const uint8_t *)src;
    for (int64_t i = 0; i < ncols; i += 32, b += 17) {
        const float d = ds4q_e8m0_to_f32(b[0]);
        for (int j = 0; j < 16; j++) {
            dst[i + j]      = d * ds4q_mxfp4_values[b[1 + j] & 0x0f];
            dst[i + j + 16] = d * ds4q_mxfp4_values[b[1 + j] >> 4];
        }
    }
}

size_t ds4q_quantize_chunk(ds4q_type type, const float *src, void *dst,
                           int64_t start, int64_t nrows, int64_t ncols,
                           const float *imatrix) {
    if (type == DS4Q_TYPE_Q4_1) {
        (void)imatrix;
        return ds4q_quantize_q4_1(src, dst, start, nrows, ncols);
    }
    if (type == DS4Q_TYPE_Q8_0) {
        (void)imatrix;
        return ds4q_quantize_q8_0(src, dst, start, nrows, ncols);
    }
    if (type == DS4Q_TYPE_MXFP4) {
        (void)imatrix;
        return ds4q_quantize_mxfp4(src, dst, start, nrows, ncols);
    }
    if (type == DS4Q_TYPE_Q8_K) {
        (void)imatrix;
        return ds4q_quantize_q8_k(src, dst, start, nrows, ncols);
    }
    if (type == DS4Q_TYPE_Q2_K) {
        return ds4q_quantize_q2_k(src, dst, start, nrows, ncols, imatrix);
    }
    if (type == DS4Q_TYPE_Q4_K) {
        return ds4q_quantize_q4_k(src, dst, start, nrows, ncols, imatrix);
    }
    if (type == DS4Q_TYPE_Q3_K) {
        return ds4q_quantize_q3_k(src, dst, start, nrows, ncols, imatrix);
    }
    if (type == DS4Q_TYPE_IQ2_XXS) {
        return ds4q_quantize_iq2_xxs(src, dst, start, nrows, ncols, imatrix);
    }
    (void)src;
    (void)dst;
    (void)start;
    (void)nrows;
    (void)ncols;
    (void)imatrix;
    assert(!"unsupported DS4 quantization target");
    return 0;
}

float ds4q_f16_to_f32(uint16_t bits) {
    const uint32_t w = (uint32_t)bits << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = ds4q_f32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = ds4q_f32_from_bits((two_w >> 17) | magic_mask) - magic_bias;
    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff ? ds4q_f32_to_bits(denormalized_value) : ds4q_f32_to_bits(normalized_value));
    return ds4q_f32_from_bits(result);
}

float ds4q_bf16_to_f32(uint16_t bits) {
    return ds4q_f32_from_bits((uint32_t)bits << 16);
}

void ds4q_f32_to_f16_row(const float *src, uint16_t *dst, int64_t n) {
    for (int64_t i = 0; i < n; i++) dst[i] = ds4q_f32_to_f16(src[i]);
}

void ds4q_f32_to_bf16_row(const float *src, uint16_t *dst, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint32_t bits = ds4q_f32_to_bits(src[i]);
        if ((bits & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000)) {
            dst[i] = (uint16_t)((bits >> 16) | 64);
        } else {
            dst[i] = (uint16_t)((bits + (UINT32_C(0x7fff) + ((bits >> 16) & 1))) >> 16);
        }
    }
}

typedef struct {
    ds4q_type   dst_type;
    int         src_fmt; /* 0=F32, 1=F16, 2=BF16, 3=ds4 MXFP4 blocks */
    const void *src;
    uint8_t    *dst;
    int64_t     row_start;
    int64_t     row_end;
    int64_t     ncols;
    size_t      dst_row_bytes;
    const float *imx;            /* optional [groups][ncols] importance (processed) */
    int64_t     imx_rows_per_group;
    int         err;
} ds4q_mt_task;

static void *ds4q_mt_worker(void *arg) {
    ds4q_mt_task *t = (ds4q_mt_task *)arg;
    const int64_t ncols = t->ncols;
    float *row_f32 = NULL;
    const bool need_f32 = !(t->src_fmt == 0 && t->dst_type == DS4Q_TYPE_F32) &&
                          !(t->src_fmt == 1 && t->dst_type == DS4Q_TYPE_F16) &&
                          !(t->src_fmt == 2 && t->dst_type == DS4Q_TYPE_BF16);
    if (need_f32 && t->src_fmt != 0) {
        row_f32 = (float *)malloc((size_t)ncols * sizeof(float));
        if (!row_f32) {
            t->err = 1;
            return NULL;
        }
    }
    for (int64_t r = t->row_start; r < t->row_end; r++) {
        uint8_t *dst_row = t->dst + (size_t)r * t->dst_row_bytes;
        if (t->src_fmt == 3 && t->dst_type == DS4Q_TYPE_MXFP4) {
            const size_t rb = (size_t)(ncols / 32) * 17;
            memcpy(dst_row, (const uint8_t *)t->src + (size_t)r * rb, rb);
            continue;
        }
        if (!need_f32) {
            const size_t elem_sz = (t->src_fmt == 0) ? 4 : 2;
            memcpy(dst_row, (const uint8_t *)t->src + (size_t)r * (size_t)ncols * elem_sz,
                   (size_t)ncols * elem_sz);
            continue;
        }
        const float *fsrc = NULL;
        if (t->src_fmt == 0) {
            fsrc = (const float *)t->src + (size_t)r * (size_t)ncols;
        } else if (t->src_fmt == 1) {
            const uint16_t *hsrc = (const uint16_t *)t->src + (size_t)r * (size_t)ncols;
            for (int64_t c = 0; c < ncols; c++) row_f32[c] = ds4q_f16_to_f32(hsrc[c]);
            fsrc = row_f32;
        } else if (t->src_fmt == 3) {
            const uint8_t *msrc = (const uint8_t *)t->src + (size_t)r * (size_t)(ncols / 32) * 17;
            ds4q_dequantize_mxfp4_row(msrc, row_f32, ncols);
            fsrc = row_f32;
        } else {
            const uint16_t *bsrc = (const uint16_t *)t->src + (size_t)r * (size_t)ncols;
            for (int64_t c = 0; c < ncols; c++) row_f32[c] = ds4q_bf16_to_f32(bsrc[c]);
            fsrc = row_f32;
        }
        if (t->dst_type == DS4Q_TYPE_F32) {
            memcpy(dst_row, fsrc, (size_t)ncols * sizeof(float));
        } else if (t->dst_type == DS4Q_TYPE_F16) {
            ds4q_f32_to_f16_row(fsrc, (uint16_t *)dst_row, ncols);
        } else if (t->dst_type == DS4Q_TYPE_BF16) {
            ds4q_f32_to_bf16_row(fsrc, (uint16_t *)dst_row, ncols);
        } else {
            const float *qw = t->imx ? t->imx + (size_t)(r / t->imx_rows_per_group) * (size_t)ncols : NULL;
            ds4q_quantize_chunk(t->dst_type, fsrc, dst_row, 0, 1, ncols, qw);
        }
    }
    free(row_f32);
    return NULL;
}

static size_t ds4q_quantize_raw_mt_impl(ds4q_type dst_type, int src_fmt, const void *src, void *dst,
                                        int64_t nrows, int64_t ncols, int n_threads,
                                        const float *imx, int64_t rows_per_group);

size_t ds4q_quantize_raw_mt(ds4q_type dst_type, int src_fmt, const void *src, void *dst,
                            int64_t nrows, int64_t ncols, int n_threads) {
    return ds4q_quantize_raw_mt_impl(dst_type, src_fmt, src, dst, nrows, ncols, n_threads, NULL, 1);
}

/* Like ds4q_quantize_raw_mt, with a per-group importance matrix (imatrix):
 * rows [g*rows_per_group, (g+1)*rows_per_group) are quantized with the
 * importance vector imx[g][0:ncols] (one group = one routed expert).
 * Per group: an all-zero vector (no calibration data) becomes uniform
 * importance (all ones); otherwise each column is floored at
 * floor_frac * mean so a column never seen active keeps a small weight.
 * imx == NULL is exactly ds4q_quantize_raw_mt. */
size_t ds4q_quantize_raw_mt_imx(ds4q_type dst_type, int src_fmt, const void *src, void *dst,
                                int64_t nrows, int64_t ncols, int n_threads,
                                const float *imx, int64_t rows_per_group, float floor_frac) {
    if (!imx) return ds4q_quantize_raw_mt(dst_type, src_fmt, src, dst, nrows, ncols, n_threads);
    if (rows_per_group <= 0 || nrows % rows_per_group != 0) return 0;
    const int64_t groups = nrows / rows_per_group;
    float *w = (float *)malloc((size_t)groups * (size_t)ncols * sizeof(float));
    if (!w) return 0;
    for (int64_t g = 0; g < groups; g++) {
        const float *v = imx + (size_t)g * (size_t)ncols;
        float *o = w + (size_t)g * (size_t)ncols;
        double sum = 0.0;
        for (int64_t c = 0; c < ncols; c++) sum += v[c] > 0.0f ? v[c] : 0.0f;
        if (!(sum > 0.0)) {
            for (int64_t c = 0; c < ncols; c++) o[c] = 1.0f;
            continue;
        }
        const float fl = (float)(floor_frac * sum / (double)ncols);
        for (int64_t c = 0; c < ncols; c++) o[c] = v[c] > fl ? v[c] : fl;
    }
    const size_t r = ds4q_quantize_raw_mt_impl(dst_type, src_fmt, src, dst, nrows, ncols, n_threads, w, rows_per_group);
    free(w);
    return r;
}

static size_t ds4q_quantize_raw_mt_impl(ds4q_type dst_type, int src_fmt, const void *src, void *dst,
                                        int64_t nrows, int64_t ncols, int n_threads,
                                        const float *imx, int64_t rows_per_group) {
    if (nrows <= 0 || ncols <= 0) return 0;
    const size_t row_bytes = ds4q_row_size(dst_type, ncols);
    if (row_bytes == 0) return 0;
    if (dst_type == DS4Q_TYPE_IQ2_XXS) ds4q_quantize_init(dst_type);
    if (dst_type == DS4Q_TYPE_Q3_K) (void)ds4q_q3k_weighted_mode();
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    if ((int64_t)n_threads > nrows) n_threads = (int)nrows;
    if (n_threads == 1 || nrows < 8) {
        ds4q_mt_task task = { dst_type, src_fmt, src, (uint8_t *)dst, 0, nrows, ncols, row_bytes, imx, rows_per_group, 0 };
        ds4q_mt_worker(&task);
        return task.err ? 0 : (size_t)nrows * row_bytes;
    }
    pthread_t th[64];
    ds4q_mt_task tasks[64];
    const int64_t base = nrows / n_threads;
    const int64_t rem = nrows % n_threads;
    int64_t cur = 0;
    int created = 0;
    int failed = 0;
    for (int i = 0; i < n_threads; i++) {
        const int64_t cnt = base + (i < rem ? 1 : 0);
        tasks[i] = (ds4q_mt_task){ dst_type, src_fmt, src, (uint8_t *)dst, cur, cur + cnt, ncols, row_bytes, imx, rows_per_group, 0 };
        cur += cnt;
        if (pthread_create(&th[i], NULL, ds4q_mt_worker, &tasks[i]) != 0) {
            failed = 1;
            break;
        }
        created++;
    }
    for (int i = 0; i < created; i++) {
        pthread_join(th[i], NULL);
        if (tasks[i].err) failed = 1;
    }
    return failed ? 0 : (size_t)nrows * row_bytes;
}
