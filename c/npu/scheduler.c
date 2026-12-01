#include "scheduler.h"
#include <math.h>

ColiNpuStatus coli_npu_schedule(const ColiNpuCost *cost, const ColiNpuScheduleRequest *request,
                                ColiNpuScheduleDecision *decision) {
    if (!decision) return COLI_NPU_INVALID;
    *decision = (ColiNpuScheduleDecision){.target = COLI_NPU_EXISTING_PATH,
                                          .reason = COLI_NPU_REASON_UNPROFITABLE};
    if (!cost || !request || !isfinite(request->baseline_ms) ||
        request->baseline_ms <= 0 || !request->expected_reuse) return COLI_NPU_INVALID;
    decision->baseline_ms = request->baseline_ms;
    if (!cost->known) return COLI_NPU_OK;
    if (cost->known != 1 || !isfinite(cost->compile_ms) || cost->compile_ms < 0 ||
        !isfinite(cost->transfer_in_ms) || cost->transfer_in_ms < 0 ||
        !isfinite(cost->execute_ms) || cost->execute_ms <= 0 ||
        !isfinite(cost->transfer_out_ms) || cost->transfer_out_ms < 0)
        return COLI_NPU_INVALID;
    double expected = cost->compile_ms / request->expected_reuse +
                      cost->transfer_in_ms + cost->execute_ms + cost->transfer_out_ms;
    if (!isfinite(expected)) return COLI_NPU_INVALID;
    decision->expected_ms = expected;
    if (expected < request->baseline_ms / 1.15) {
        decision->target = COLI_NPU_DEVICE;
        decision->reason = COLI_NPU_REASON_NONE;
    }
    return COLI_NPU_OK;
}
