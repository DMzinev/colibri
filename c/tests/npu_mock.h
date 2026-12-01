#ifndef COLI_NPU_MOCK_H
#define COLI_NPU_MOCK_H

#include "../npu/adapter.h"

typedef struct {
    int present;
    ColiNpuStatus detect_result, prepare_result, execute_result;
    unsigned latency_ms;
    void (*wait_ms)(unsigned);
    ColiNpuDeviceInfo device;
    ColiNpuCapability capability;
    ColiNpuCost cost;
    int prepared;
    size_t prepared_bytes;
    int dirty_on_failure, mutate_input_on_failure, alter_output_descriptor;
    int invalidate_capabilities_on_estimate, handle_on_prepare_failure;
    unsigned prepare_calls, execute_calls;
} ColiNpuMock;

void coli_npu_mock_init(ColiNpuMock *mock, ColiNpuAdapter *adapter);

#endif
