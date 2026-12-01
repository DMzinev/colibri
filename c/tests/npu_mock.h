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
} ColiNpuMock;

void coli_npu_mock_init(ColiNpuMock *mock, ColiNpuAdapter *adapter);

#endif
