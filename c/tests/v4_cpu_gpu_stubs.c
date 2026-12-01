#define COLI_V4_GPU_TIER
#include "../native_quant.h"
#include <stdio.h>
#include <stdlib.h>

static void unexpected_gpu_call(void) {
    fputs("DeepSeek V4 CPU test unexpectedly called the GPU backend\n", stderr);
    abort();
}

/* This harness exercises the CPU prefill union, including mock mirror state. */
int coli_v4_gpu_moe_batch_wanted(void) {
    return 0;
}

int coli_v4_gpu_fp8_matvec(const ColiTensorView *w, float *out, const float *in) {
    (void)w; (void)out; (void)in;
    unexpected_gpu_call();
    return -1;
}

int coli_v4_gpu_matvec_grouped(const ColiTensorView *w, float *out, const float *in, int groups) {
    (void)w; (void)out; (void)in; (void)groups;
    unexpected_gpu_call();
    return -1;
}

int coli_v4_gpu_fp8_matmul_batch(const ColiTensorView *w, float *out, const float *in, int batch) {
    (void)w; (void)out; (void)in; (void)batch;
    unexpected_gpu_call();
    return -1;
}
