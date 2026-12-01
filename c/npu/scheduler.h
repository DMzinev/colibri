#ifndef COLI_NPU_SCHEDULER_H
#define COLI_NPU_SCHEDULER_H

#include "adapter.h"

typedef struct {
    double baseline_ms;
    /* Use more than one only if the adapter actually reuses compiled work. */
    unsigned expected_reuse;
} ColiNpuScheduleRequest;

/* Compare an adapter estimate with a caller-provided comparable baseline.
 * Unknown costs are not profitable; this does not schedule concurrent work. */
ColiNpuStatus coli_npu_schedule(const ColiNpuCost *, const ColiNpuScheduleRequest *,
                                ColiNpuScheduleDecision *);

#endif
