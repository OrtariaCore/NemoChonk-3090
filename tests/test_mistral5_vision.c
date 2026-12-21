/* Run with the external Nano vision GGUF and one or more PNG/JPEG files.
 * The CPU oracle can take minutes on large grids. */
#include "../ds4.c"

int main(int argc, char **argv) {
    if (argc < 3 || getenv("DS4_M5_VISION_CPU")) {
        fprintf(stderr, "usage: %s vision-q8_0.gguf image... (unset DS4_M5_VISION_CPU)\n", argv[0]);
        return 2;
    }
    ds4_model vm = {0};
    ds4_mistral5_vision_weights vw;
    ds4_m5_vit weights;
    model_open(&vm, argv[1], false, false);
    mistral5_vision_weights_bind(&vw, &vm);
    const uint64_t cache = m5_vit_cache_size(&vm);
    if (!m5_vit_cuda_weights(&weights, &vw) || !ds4_gpu_init() ||
        (cache && !ds4_gpu_set_aux_model_map_range(vm.map, vm.size, vm.tensor_data_pos, cache))) return 2;

    int failed = 0;
    for (int a = 2; a < argc; a++) {
        ds4_image im = {0};
        char err[512] = {0};
        if (!ds4_image_decode_file(&im, argv[a], err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            return 2;
        }
        float *emb[2];
        uint32_t grid[2][5];
        double elapsed[2];
        for (int gpu = 0; gpu < 2; gpu++) {
            double t = now_sec();
            uint32_t *g = grid[gpu];
            if (!mistral5_vision_encode_image(gpu, &vm, &vw, &im, &emb[gpu],
                    g, g+1, g+2, g+3, g+4, err, sizeof(err))) {
                fprintf(stderr, "%s\n", err);
                return 2;
            }
            elapsed[gpu] = now_sec() - t;
        }
        if (!grid[0][0] || memcmp(grid[0], grid[1], sizeof(grid[0]))) return 1;
        double worst = 1, peak = 0;
        for (uint32_t t = 0; t < grid[0][0]; t++) {
            double xx = 0, yy = 0, xy = 0;
            for (uint32_t i = 0; i < vw.proj_dim; i++) {
                size_t j = (size_t)t * vw.proj_dim + i;
                double x = emb[0][j], y = emb[1][j];
                xx += x*x;
                yy += y*y;
                xy += x*y;
                peak = fmax(peak, fabs(x-y));
            }
            double cosine = xy / sqrt(xx*yy);
            if (!isfinite(cosine) || cosine < 0.999) failed = 1;
            worst = fmin(worst, cosine);
        }
        printf("%s tokens=%u cpu=%.6fs cuda=%.6fs min_cos=%.10f max_abs=%.9g\n",
               argv[a], grid[0][0], elapsed[0], elapsed[1], worst, peak);
        fflush(stdout);
        free(emb[0]);
        free(emb[1]);
        ds4_image_free(&im);
    }
    ds4_gpu_cleanup();
    model_close(&vm);
    return failed;
}
