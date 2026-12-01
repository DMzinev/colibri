#ifndef COLI_NPU_EXECUTOR_H
#define COLI_NPU_EXECUTOR_H

#include "registry.h"
#include "scheduler.h"

#define COLI_NPU_BREAKER_SLOTS 16
#define COLI_NPU_BREAKER_KEY_BYTES 2048

typedef struct {
    size_t key_bytes;
    unsigned failures;
    unsigned char key[COLI_NPU_BREAKER_KEY_BYTES];
} ColiNpuBreakerEntry;

typedef struct {
    int enabled;
    unsigned max_failures;
    size_t staging_budget;
    size_t entry_count;
    ColiNpuBreakerEntry entries[COLI_NPU_BREAKER_SLOTS];
} ColiNpuExecutor;

typedef ColiNpuStatus (*ColiNpuFallback)(void *context, const ColiNpuInput *inputs,
                                         size_t count, ColiNpuOutput *output);

/* Zero-initialized state is disabled. A zero failure threshold means three.
 * The budget covers both copied inputs and staged output, including alignment.
 * State is session-local and callers must serialize access. Native adapter
 * crashes and hangs are not isolated; this API is not yet an inference hook.
 * Report strings are borrowed from the operation and device. */
void coli_npu_executor_init(ColiNpuExecutor *, int enabled, unsigned max_failures,
                            size_t staging_budget);
ColiNpuStatus coli_npu_execute(ColiNpuExecutor *, const ColiNpuRegistryDevice *,
                               const ColiNpuOpSignature *, const ColiNpuPrecisionPolicy *,
                               const ColiNpuScheduleRequest *,
                               const ColiNpuInput *, size_t, ColiNpuOutput *,
                               ColiNpuFallback, void *, ColiNpuExecutionReport *);

#endif
