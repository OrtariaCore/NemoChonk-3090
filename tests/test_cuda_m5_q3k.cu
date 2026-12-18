/* Mistral 5 Q3_K routed experts: CUDA kernels vs the gguf-tools reference.
 *
 * Weights are quantized to Q3_K with gguf-tools/quants.c and dequantized on
 * the CPU with ds4q_dequantize_q3_k_row (ggml dequantize_row_q3_K order).
 *
 *  - DS4_CUDA_MMQ=0: the generic Mistral 5 path decodes every weight with
 *    qwen4_cuda::value<11>.  Driving the routed down projection with one-hot
 *    activations (top_k=1, weight 1) reads back each dequantized weight, which
 *    must equal the CPU dequantization bit for bit.
 *  - default (MMQ on): the routed up (+SqReLU) and down (+weighted sum) go
 *    through ds4_mmq_q3_K_moe_vec / ds4_mmq_q3_K_moe (ggml vec_dot_q3_K_q8_1 /
 *    mul_mat_q on Q8_1 activations), at 1 token (MMVQ) and 16 tokens (MMQ).
 *    They must match an fp64 CPU reference on the dequantized weights within
 *    the Q8_1 activation-rounding error. */
#include "ds4_gpu.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "gguf-tools/quants.h"
}

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static uint32_t rng = 2463534242u;
static uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float uniform(float lo, float hi) { return lo + (hi - lo) * (float)(rnd() >> 8) / 16777216.0f; }
static float gauss() {
    float u1 = uniform(1e-7f, 1.0f), u2 = uniform(0.0f, 1.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

/* NE experts of [rows][cols] weights -> Q3_K (11) or MXFP4 (39, control)
 * bytes + CPU dequantization. */
static void make_experts(int NE, int rows, int cols, std::vector<uint8_t> &q, std::vector<float> &deq,
                         uint32_t type = 11u) {
    const size_t row_bytes = type == 11u ? (size_t)cols / 256 * 110 : (size_t)cols / 32 * 17;
    q.assign((size_t)NE * rows * row_bytes, 0);
    deq.assign((size_t)NE * rows * cols, 0.0f);
    std::vector<float> w((size_t)cols);
    for (int r = 0; r < NE * rows; r++) {
        for (int c = 0; c < cols; c++) {
            float v = 0.02f * gauss();
            if (rnd() % 997 == 0) v *= 12.0f;          /* outliers */
            if (r % 37 == 5 && c < 256) v = 0.0f;       /* all-zero block */
            w[c] = v;
        }
        const size_t got = ds4q_quantize_chunk(type == 11u ? DS4Q_TYPE_Q3_K : DS4Q_TYPE_MXFP4,
                                               w.data(), q.data() + (size_t)r * row_bytes, 0, 1, cols, NULL);
        CHECK(got == row_bytes);
        if (type == 11u) ds4q_dequantize_q3_k_row(q.data() + (size_t)r * row_bytes, deq.data() + (size_t)r * cols, cols);
        else ds4q_dequantize_mxfp4_row(q.data() + (size_t)r * row_bytes, deq.data() + (size_t)r * cols, cols);
    }
}

static ds4_gpu_tensor *upload(const void *p, size_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    CHECK(t && ds4_gpu_tensor_write(t, 0, p, bytes) != 0);
    return t;
}
static std::vector<float> download(ds4_gpu_tensor *t, size_t n) {
    std::vector<float> v(n);
    CHECK(ds4_gpu_synchronize() != 0);
    CHECK(ds4_gpu_tensor_read(t, 0, v.data(), n * sizeof(float)) != 0);
    return v;
}

/* Returns rms(err)/rms(ref); *max_rel = max|err|/rms(ref). */
static double rel_err(const std::vector<double> &want, const std::vector<float> &got, double *max_rel) {
    double ss = 0, se = 0, worst = 0;
    for (size_t i = 0; i < want.size(); i++) {
        const double e = want[i] - (double)got[i];
        ss += want[i] * want[i];
        se += e * e;
        worst = fmax(worst, fabs(e));
    }
    const double rms = sqrt(ss / (double)want.size());
    *max_rel = rms > 0 ? worst / rms : worst;
    return rms > 0 ? sqrt(se / ss) : sqrt(se);
}

static int exact_dequant_check(void) {
    /* Down projection as a weight reader: out[t][row] = W[e][row][t]. */
    const int NE = 3, LD = 256, FE = 512;
    std::vector<uint8_t> q; std::vector<float> deq;
    make_experts(NE, LD, FE, q, deq);
    ds4_gpu_tensor *W = upload(q.data(), q.size());
    std::vector<float> h((size_t)FE * FE, 0.0f);
    for (int t = 0; t < FE; t++) h[(size_t)t * FE + t] = 1.0f;
    ds4_gpu_tensor *H = upload(h.data(), h.size() * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((size_t)FE * LD * sizeof(float));
    std::vector<float> ones(FE, 1.0f);
    ds4_gpu_tensor *TW = upload(ones.data(), ones.size() * sizeof(float));
    size_t mismatches = 0, checked = 0;
    for (int e = 0; e < NE; e++) {
        std::vector<int32_t> ids(FE, e);
        ds4_gpu_tensor *I = upload(ids.data(), ids.size() * sizeof(int32_t));
        CHECK(ds4_gpu_m5_moe_experts_down_accum_buf_tensor(out, H, I, TW, W, 11u, FE, NE, 1, FE, LD) != 0);
        std::vector<float> got = download(out, (size_t)FE * LD);
        for (int t = 0; t < FE; t++)
            for (int r = 0; r < LD; r++) {
                const float want = deq[((size_t)e * LD + r) * FE + t];
                const float g = got[(size_t)t * LD + r];
                checked++;
                if (memcmp(&want, &g, 4) && !(want == 0.0f && g == 0.0f)) {
                    if (mismatches++ < 5)
                        fprintf(stderr, "  mismatch e=%d row=%d col=%d want=%.9g got=%.9g\n", e, r, t, want, g);
                }
            }
        ds4_gpu_tensor_free(I);
    }
    printf("q3_K value<11> dequant vs quants.c: %zu weights (%zu blocks), %zu mismatches\n",
           checked, checked / 256, mismatches);
    ds4_gpu_tensor_free(W); ds4_gpu_tensor_free(H); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(TW);
    return mismatches == 0;
}

static void mmq_check(int T, uint32_t type, double *up_rel, double *dn_rel) {
    const int NE = 16, LD = 768, FE = 1024, K = 4;
    rng = 99991u + (uint32_t)T;   /* same weights/activations for Q3_K and the MXFP4 control */
    std::vector<uint8_t> qu, qd; std::vector<float> du, dd;
    make_experts(NE, FE, LD, qu, du, type);   /* up:   [FE rows][LD cols] */
    make_experts(NE, LD, FE, qd, dd, type);   /* down: [LD rows][FE cols] */
    std::vector<float> x((size_t)T * LD);
    for (float &v : x) v = gauss();
    std::vector<int32_t> ids((size_t)T * K);
    std::vector<float> tw((size_t)T * K);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            int e;
            bool dup;
            do {
                e = (int)(rnd() % NE);
                dup = false;
                for (int j = 0; j < k; j++) dup |= ids[(size_t)t * K + j] == e;
            } while (dup);
            ids[(size_t)t * K + k] = e;
            tw[(size_t)t * K + k] = uniform(0.1f, 1.0f);
        }
    const float clamp = 0.0f;
    /* CPU reference (fp64 accumulate over the dequantized weights). */
    std::vector<double> h_ref((size_t)T * K * FE), out_ref((size_t)T * LD, 0.0);
    std::vector<float> h_f32((size_t)T * K * FE);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            const int e = ids[(size_t)t * K + k];
            for (int r = 0; r < FE; r++) {
                double acc = 0;
                const float *wr = &du[((size_t)e * FE + r) * LD];
                for (int c = 0; c < LD; c++) acc += (double)wr[c] * x[(size_t)t * LD + c];
                const double v = acc > 0 ? acc * acc : 0.0;
                h_ref[((size_t)t * K + k) * FE + r] = v;
                h_f32[((size_t)t * K + k) * FE + r] = (float)v;
            }
        }
    for (int t = 0; t < T; t++)
        for (int k = 0; k < K; k++) {
            const int e = ids[(size_t)t * K + k];
            for (int r = 0; r < LD; r++) {
                double acc = 0;
                const float *wr = &dd[((size_t)e * LD + r) * FE];
                for (int c = 0; c < FE; c++) acc += (double)wr[c] * h_f32[((size_t)t * K + k) * FE + c];
                out_ref[(size_t)t * LD + r] += tw[(size_t)t * K + k] * acc;
            }
        }
    ds4_gpu_tensor *WU = upload(qu.data(), qu.size()), *WD = upload(qd.data(), qd.size());
    ds4_gpu_tensor *X = upload(x.data(), x.size() * 4), *I = upload(ids.data(), ids.size() * 4);
    ds4_gpu_tensor *TW = upload(tw.data(), tw.size() * 4);
    ds4_gpu_tensor *Hg = upload(h_f32.data(), h_f32.size() * 4);   /* down input = CPU h (isolates down) */
    ds4_gpu_tensor *H = ds4_gpu_tensor_alloc(h_f32.size() * 4);
    ds4_gpu_tensor *O = ds4_gpu_tensor_alloc((size_t)T * LD * 4);
    CHECK(ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(H, X, I, WU, type, T, NE, K, LD, FE, clamp) != 0);
    std::vector<float> h_got = download(H, h_f32.size());
    CHECK(ds4_gpu_m5_moe_experts_down_accum_buf_tensor(O, Hg, I, TW, WD, type, T, NE, K, FE, LD) != 0);
    std::vector<float> o_got = download(O, (size_t)T * LD);
    double up_max, dn_max;
    *up_rel = rel_err(h_ref, h_got, &up_max);
    *dn_rel = rel_err(out_ref, o_got, &dn_max);
    printf("%-5s routed MoE T=%2d (%s): up+sqrelu rel_rms=%.5f (max/rms %.4f)  down+sum rel_rms=%.5f (max/rms %.4f)\n",
           type == 11u ? "q3_K" : "mxfp4", T, T <= 8 ? "MMVQ" : "MMQ ", *up_rel, up_max, *dn_rel, dn_max);
    ds4_gpu_tensor_free(WU); ds4_gpu_tensor_free(WD); ds4_gpu_tensor_free(X); ds4_gpu_tensor_free(I);
    ds4_gpu_tensor_free(TW); ds4_gpu_tensor_free(Hg); ds4_gpu_tensor_free(H); ds4_gpu_tensor_free(O);
}

/* Q8_1 activation rounding gives a few 1e-3 rel_rms; the production MXFP4
 * path on the same weights is the control. A wrong block layout or scale
 * unpack lands at O(1). */
static int mmq_compare(int T) {
    double qu, qd, mu, md;
    mmq_check(T, 11u, &qu, &qd);
    mmq_check(T, 39u, &mu, &md);
    return qu < 0.02 && qd < 0.02 && qu < 2.0 * mu + 0.002 && qd < 2.0 * md + 0.002;
}

int main(void) {
    CHECK(ds4_gpu_init() != 0);
    ds4q_quantize_init(DS4Q_TYPE_Q3_K);
    const char *mmq = getenv("DS4_CUDA_MMQ");
    int ok = 1;
    if (mmq && mmq[0] == '0') {
        ok &= exact_dequant_check();
    } else {
        ok &= mmq_compare(1);
        ok &= mmq_compare(3);
        ok &= mmq_compare(16);
        ok &= mmq_compare(64);
    }
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
