/* Research-only reference: call Qwen's actual dense-int8 kernel, not an NPU. */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static int read_exact(void *p, size_t size) {
    return fread(p, 1, size, stdin) == size;
}

int main(void) {
    uint32_t dims[4];
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (!read_exact(dims, sizeof dims) || !dims[0] || dims[0] > 256 ||
        !dims[1] || dims[1] > 4096 || !dims[2] || dims[2] > 4096 ||
        !dims[3] || dims[3] > 100) {
        fputs("invalid dimensions or iteration count\n", stderr);
        return 2;
    }
    int rows = (int)dims[0], in = (int)dims[1], out = (int)dims[2], reps = (int)dims[3];
    size_t nw = (size_t)in * out, nx = (size_t)rows * in, ny = (size_t)rows * out;
    float *weights = malloc(nw * sizeof(float)), *x = malloc(nx * sizeof(float));
    float *y = malloc(ny * sizeof(float));
    if (!weights || !x || !y || !read_exact(weights, nw * sizeof(float)) ||
        !read_exact(x, nx * sizeof(float))) {
        fputs("allocation failed or input truncated\n", stderr);
        free(weights); free(x); free(y);
        return 2;
    }

    QW w = {0};
    double t = now_s();
    qw_quantize(weights, in, out, NULL, &w);
    double quant_ms = (now_s() - t) * 1000;
    t = now_s();
    matmul_d(y, x, &w, rows, in, out);
    double first_ms = (now_s() - t) * 1000;
    double samples[100];
    for (int i = 0; i < reps; i++) {
        t = now_s();
        matmul_d(y, x, &w, rows, in, out);
        samples[i] = (now_s() - t) * 1000;
    }
    int ok = fwrite(w.q, 1, nw, stdout) == nw &&
             fwrite(w.sc, sizeof(float), out, stdout) == (size_t)out &&
             fwrite(y, sizeof(float), ny, stdout) == ny && fflush(stdout) == 0;
    if (ok) {
        fprintf(stderr, "{\"quant_ms\":%.6f,\"first_ms\":%.6f,\"samples_ms\":[",
                quant_ms, first_ms);
        for (int i = 0; i < reps; i++) fprintf(stderr, "%s%.6f", i ? "," : "", samples[i]);
        fputs("]}\n", stderr);
    } else {
        fputs("failed to write reference output\n", stderr);
    }
    qw_free(&w);
    free(weights); free(x); free(y);
    return ok ? 0 : 2;
}
