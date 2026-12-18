/*
 * Strict FP64 exact full-vocabulary KL(P_ref || Q_cand) evaluator for DS4L v1 logit dumps.
 * Compiled with strict IEEE-754 FP64 (-O3 -march=native -fno-fast-math).
 */
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t n_vocab;
    uint32_t n_steps;
    uint32_t dtype;
    uint32_t flags;
    int32_t  prompt_tokens;
    uint32_t reserved;
} ds4l_file_hdr;

typedef struct {
    int32_t step_idx;
    int32_t selected_id;
    int32_t forced_id;
    float   max_logit;
} ds4l_step_hdr;

typedef struct {
    double  exact_kld;
    int32_t ref_top1;
    int32_t cand_top1;
    int32_t forced_id;
    int32_t ref_top1_in_cand_top5;
    int32_t top5_overlap;
    int32_t top5_exact_set;
} m5_step_res;

static inline double f16_to_f64(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15);
    const uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    const uint32_t frac = (uint32_t)(h & 0x03FFu);
    double val;
    if (exp == 0u) {
        val = ldexp((double)frac, -24);
    } else if (exp == 31u) {
        return frac ? NAN : (sign ? -INFINITY : INFINITY);
    } else {
        val = ldexp((double)(1024u + frac), (int)exp - 25);
    }
    return sign ? -val : val;
}

static uint8_t *read_whole_file(const char *path, size_t *out_sz) {
    struct stat st;
    if (stat(path, &st) != 0 || st.st_size < (off_t)sizeof(ds4l_file_hdr)) {
        fprintf(stderr, "m5_exact_kld: FATAL cannot stat or too small: %s\n", path);
        return NULL;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "m5_exact_kld: FATAL cannot open: %s\n", path);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf) {
        fclose(fp);
        fprintf(stderr, "m5_exact_kld: FATAL OOM allocating %zu bytes\n", sz);
        return NULL;
    }
    if (fread(buf, 1, sz, fp) != sz) {
        free(buf);
        fclose(fp);
        fprintf(stderr, "m5_exact_kld: FATAL short read: %s\n", path);
        return NULL;
    }
    fclose(fp);
    *out_sz = sz;
    return buf;
}

static inline void top5_insert(double v, int32_t id, double vals[5], int32_t ids[5]) {
    if (v <= vals[4]) return;
    int pos = 4;
    while (pos > 0 && v > vals[pos - 1]) {
        vals[pos] = vals[pos - 1];
        ids[pos]  = ids[pos - 1];
        pos--;
    }
    vals[pos] = v;
    ids[pos]  = id;
}

typedef struct {
    const uint8_t *ref_buf;
    const uint8_t *cand_buf;
    uint32_t       ref_dtype;
    uint32_t       cand_dtype;
    uint32_t       n_vocab;
    uint32_t       step_start;
    uint32_t       step_end;
    int            require_forced;
    m5_step_res   *out;
    int            err;
    char           err_msg[256];
} kld_worker_ctx;

static void *kld_worker(void *arg) {
    kld_worker_ctx *w = (kld_worker_ctx *)arg;
    const uint32_t V = w->n_vocab;
    const size_t ref_stride  = sizeof(ds4l_step_hdr) + (size_t)V * (w->ref_dtype / 8u);
    const size_t cand_stride = sizeof(ds4l_step_hdr) + (size_t)V * (w->cand_dtype / 8u);

    double *a = (double *)malloc((size_t)V * sizeof(double));
    double *b = (double *)malloc((size_t)V * sizeof(double));
    if (!a || !b) {
        free(a); free(b);
        w->err = 1;
        snprintf(w->err_msg, sizeof(w->err_msg), "OOM in worker");
        return NULL;
    }

    for (uint32_t s = w->step_start; s < w->step_end; s++) {
        const uint8_t *rp = w->ref_buf  + sizeof(ds4l_file_hdr) + (size_t)s * ref_stride;
        const uint8_t *cp = w->cand_buf + sizeof(ds4l_file_hdr) + (size_t)s * cand_stride;
        ds4l_step_hdr rh, ch;
        memcpy(&rh, rp, sizeof(rh));
        memcpy(&ch, cp, sizeof(ch));
        if (rh.step_idx != (int32_t)s || ch.step_idx != (int32_t)s) {
            w->err = 1;
            snprintf(w->err_msg, sizeof(w->err_msg), "step_idx mismatch at %u (ref=%d cand=%d)", s, rh.step_idx, ch.step_idx);
            break;
        }
        if (w->require_forced && ch.forced_id != rh.selected_id) {
            w->err = 1;
            snprintf(w->err_msg, sizeof(w->err_msg), "forced_id mismatch at step %u (cand_forced=%d ref_sel=%d)",
                     s, ch.forced_id, rh.selected_id);
            break;
        }

        const uint8_t *rdata = rp + sizeof(ds4l_step_hdr);
        const uint8_t *cdata = cp + sizeof(ds4l_step_hdr);

        double max_a = -INFINITY, max_b = -INFINITY;
        double top5_av[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t top5_ai[5] = {-1, -1, -1, -1, -1};
        double top5_bv[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int32_t top5_bi[5] = {-1, -1, -1, -1, -1};
        bool nonfinite = false;

        if (w->ref_dtype == 16u) {
            const uint16_t *u = (const uint16_t *)rdata;
            for (uint32_t i = 0; i < V; i++) {
                double v = f16_to_f64(u[i]);
                if (!isfinite(v)) { nonfinite = true; break; }
                a[i] = v;
                if (v > max_a) max_a = v;
                top5_insert(v, (int32_t)i, top5_av, top5_ai);
            }
        } else {
            const float *f = (const float *)rdata;
            for (uint32_t i = 0; i < V; i++) {
                double v = (double)f[i];
                if (!isfinite(v)) { nonfinite = true; break; }
                a[i] = v;
                if (v > max_a) max_a = v;
                top5_insert(v, (int32_t)i, top5_av, top5_ai);
            }
        }
        if (nonfinite) {
            w->err = 1;
            snprintf(w->err_msg, sizeof(w->err_msg), "non-finite ref logit at step %u", s);
            break;
        }

        if (w->cand_dtype == 16u) {
            const uint16_t *u = (const uint16_t *)cdata;
            for (uint32_t i = 0; i < V; i++) {
                double v = f16_to_f64(u[i]);
                if (!isfinite(v)) { nonfinite = true; break; }
                b[i] = v;
                if (v > max_b) max_b = v;
                top5_insert(v, (int32_t)i, top5_bv, top5_bi);
            }
        } else {
            const float *f = (const float *)cdata;
            for (uint32_t i = 0; i < V; i++) {
                double v = (double)f[i];
                if (!isfinite(v)) { nonfinite = true; break; }
                b[i] = v;
                if (v > max_b) max_b = v;
                top5_insert(v, (int32_t)i, top5_bv, top5_bi);
            }
        }
        if (nonfinite) {
            w->err = 1;
            snprintf(w->err_msg, sizeof(w->err_msg), "non-finite cand logit at step %u", s);
            break;
        }

        double sum_a = 0.0, sum_b = 0.0;
        for (uint32_t i = 0; i < V; i++) {
            double ea = exp(a[i] - max_a);
            double eb = exp(b[i] - max_b);
            sum_a += ea;
            sum_b += eb;
        }
        const double logZ_a = max_a + log(sum_a);
        const double logZ_b = max_b + log(sum_b);
        const double inv_sum_a = 1.0 / sum_a;

        double kl = 0.0;
        for (uint32_t i = 0; i < V; i++) {
            double p = exp(a[i] - max_a) * inv_sum_a;
            if (p > 0.0) {
                double log_p = a[i] - logZ_a;
                double log_q = b[i] - logZ_b;
                kl += p * (log_p - log_q);
            }
        }
        if (!isfinite(kl) || kl < -1e-9) {
            w->err = 1;
            snprintf(w->err_msg, sizeof(w->err_msg), "invalid KLD=%.12g at step %u", kl, s);
            break;
        }
        if (kl < 0.0) kl = 0.0;

        /* Top-5 metrics */
        int in_top5 = 0;
        for (int j = 0; j < 5; j++) {
            if (top5_bi[j] == rh.selected_id) { in_top5 = 1; break; }
        }
        int overlap = 0;
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 5; j++) {
                if (top5_ai[i] == top5_bi[j]) { overlap++; break; }
            }
        }

        w->out[s].exact_kld = kl;
        w->out[s].ref_top1 = rh.selected_id;
        w->out[s].cand_top1 = ch.selected_id;
        w->out[s].forced_id = ch.forced_id;
        w->out[s].ref_top1_in_cand_top5 = in_top5;
        w->out[s].top5_overlap = overlap;
        w->out[s].top5_exact_set = (overlap == 5) ? 1 : 0;
    }

    free(a);
    free(b);
    return NULL;
}

int m5_exact_kld_pair(
        const char  *ref_path,
        const char  *cand_path,
        int          expected_vocab,
        int          require_forced,
        int          n_threads,
        m5_step_res *out_steps,
        int          max_steps,
        int         *out_n_steps,
        int         *out_prompt_tokens) {
    size_t rsz = 0, csz = 0;
    uint8_t *rbuf = read_whole_file(ref_path, &rsz);
    if (!rbuf) return -1;
    uint8_t *cbuf = read_whole_file(cand_path, &csz);
    if (!cbuf) { free(rbuf); return -1; }

    ds4l_file_hdr rh, ch;
    memcpy(&rh, rbuf, sizeof(rh));
    memcpy(&ch, cbuf, sizeof(ch));

    if (memcmp(rh.magic, "DS4L", 4) != 0 || memcmp(ch.magic, "DS4L", 4) != 0 ||
        rh.version != 1u || ch.version != 1u) {
        fprintf(stderr, "m5_exact_kld: FATAL bad magic/version (%s / %s)\n", ref_path, cand_path);
        free(rbuf); free(cbuf); return -2;
    }
    if ((rh.dtype != 16u && rh.dtype != 32u) || (ch.dtype != 16u && ch.dtype != 32u)) {
        fprintf(stderr, "m5_exact_kld: FATAL bad dtype ref=%u cand=%u\n", rh.dtype, ch.dtype);
        free(rbuf); free(cbuf); return -3;
    }
    if (rh.n_vocab != ch.n_vocab || (expected_vocab > 0 && rh.n_vocab != (uint32_t)expected_vocab)) {
        fprintf(stderr, "m5_exact_kld: FATAL vocab mismatch ref=%u cand=%u exp=%d\n",
                rh.n_vocab, ch.n_vocab, expected_vocab);
        free(rbuf); free(cbuf); return -4;
    }
    if (rh.n_steps == 0u || rh.n_steps != ch.n_steps || (int)rh.n_steps > max_steps) {
        fprintf(stderr, "m5_exact_kld: FATAL n_steps mismatch ref=%u cand=%u max=%d\n",
                rh.n_steps, ch.n_steps, max_steps);
        free(rbuf); free(cbuf); return -5;
    }
    if (rh.prompt_tokens != ch.prompt_tokens || rh.prompt_tokens <= 0) {
        fprintf(stderr, "m5_exact_kld: FATAL prompt_tokens mismatch ref=%d cand=%d\n",
                rh.prompt_tokens, ch.prompt_tokens);
        free(rbuf); free(cbuf); return -6;
    }
    const size_t exp_rsz = sizeof(ds4l_file_hdr) + (size_t)rh.n_steps * (sizeof(ds4l_step_hdr) + (size_t)rh.n_vocab * (rh.dtype / 8u));
    const size_t exp_csz = sizeof(ds4l_file_hdr) + (size_t)ch.n_steps * (sizeof(ds4l_step_hdr) + (size_t)ch.n_vocab * (ch.dtype / 8u));
    if (rsz != exp_rsz || csz != exp_csz) {
        fprintf(stderr, "m5_exact_kld: FATAL file size mismatch ref=%zu(exp %zu) cand=%zu(exp %zu)\n",
                rsz, exp_rsz, csz, exp_csz);
        free(rbuf); free(cbuf); return -7;
    }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if ((uint32_t)n_threads > rh.n_steps) n_threads = (int)rh.n_steps;

    pthread_t th[32];
    kld_worker_ctx ctx[32];
    uint32_t base = rh.n_steps / (uint32_t)n_threads;
    uint32_t rem  = rh.n_steps % (uint32_t)n_threads;
    uint32_t cur  = 0;
    int created = 0, failed = 0;

    for (int i = 0; i < n_threads; i++) {
        uint32_t cnt = base + ((uint32_t)i < rem ? 1u : 0u);
        memset(&ctx[i], 0, sizeof(ctx[i]));
        ctx[i].ref_buf = rbuf;
        ctx[i].cand_buf = cbuf;
        ctx[i].ref_dtype = rh.dtype;
        ctx[i].cand_dtype = ch.dtype;
        ctx[i].n_vocab = rh.n_vocab;
        ctx[i].step_start = cur;
        ctx[i].step_end = cur + cnt;
        ctx[i].require_forced = require_forced;
        ctx[i].out = out_steps;
        cur += cnt;
        if (pthread_create(&th[i], NULL, kld_worker, &ctx[i]) != 0) {
            failed = 1;
            break;
        }
        created++;
    }
    for (int i = 0; i < created; i++) {
        pthread_join(th[i], NULL);
        if (ctx[i].err) {
            fprintf(stderr, "m5_exact_kld: FATAL %s (%s vs %s)\n", ctx[i].err_msg, ref_path, cand_path);
            failed = 1;
        }
    }

    free(rbuf);
    free(cbuf);
    if (failed) return -8;

    if (out_n_steps) *out_n_steps = (int)rh.n_steps;
    if (out_prompt_tokens) *out_prompt_tokens = rh.prompt_tokens;
    return 0;
}
