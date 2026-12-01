#include "npu_mock.h"
#include <stdio.h>
#include <string.h>

static int failures;
static unsigned waited;
static void check(int ok, const char *name) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", name); failures++; }
}
static void wait_fake(unsigned ms) { waited += ms; }

static ColiNpuOpSignature copy_op(void) {
    ColiNpuOpSignature op = {0};
    op.semantic_id = "mock.copy";
    op.input_count = 1;
    op.inputs[0].dtype = COLI_NPU_F32;
    op.inputs[0].layout = "contiguous";
    op.inputs[0].rank = 1;
    op.inputs[0].dims[0] = 4;
    op.output = op.inputs[0];
    return op;
}

int main(void) {
    ColiNpuMock mock;
    ColiNpuAdapter a;
    coli_npu_mock_init(&mock, &a);
    check(a.contract_version == COLI_NPU_ADAPTER_CONTRACT_VERSION &&
          a.struct_size == sizeof a, "contract version and size");
    ColiNpuDeviceInfo device;
    size_t count = 99;
    mock.present = 0;
    check(a.detect(a.context, &device, 1, &count) == COLI_NPU_OK && count == 0,
          "absent device is an empty inventory");
    mock.present = 1;
    check(a.detect(a.context, NULL, 0, &count) == COLI_NPU_INVALID && count == 1,
          "insufficient device capacity reports required count");
    check(a.detect(a.context, &device, 1, &count) == COLI_NPU_OK &&
          count == 1 && !strcmp(device.device_id, "mock-0"), "device detection");
    mock.detect_result = COLI_NPU_RUNTIME_ERROR;
    check(a.detect(a.context, &device, 1, &count) == COLI_NPU_RUNTIME_ERROR && count == 0,
          "detect fault clears count");
    mock.detect_result = COLI_NPU_OK;

    const ColiNpuCapability *caps = NULL;
    check(a.capabilities(a.context, 0, &caps, &count) == COLI_NPU_OK &&
          count == 1 && caps->inputs[0].dims[0].max == 16, "capability exposure");
    mock.capability.inputs[0].dims[0].max = 3;
    ColiNpuOpSignature op = copy_op();
    void *handle = NULL;
    check(a.prepare(a.context, 0, &op, &mock.capability, &handle) == COLI_NPU_UNSUPPORTED && !handle,
          "configured shape is enforced");
    mock.capability.inputs[0].dims[0].max = 16;
    op.inputs[0].dtype = COLI_NPU_F16;
    check(a.prepare(a.context, 0, &op, &mock.capability, &handle) == COLI_NPU_UNSUPPORTED && !handle,
          "dtype mismatch is refused");
    op = copy_op();
    const char attributes[] = "variant";
    op.attributes = attributes; op.attributes_bytes = sizeof attributes;
    check(a.prepare(a.context, 0, &op, &mock.capability, &handle) == COLI_NPU_UNSUPPORTED && !handle,
          "unqualified attributes are refused");
    mock.capability.attributes = attributes;
    mock.capability.attributes_bytes = sizeof attributes;
    mock.prepare_result = COLI_NPU_TIMEOUT;
    check(a.prepare(a.context, 0, &op, &mock.capability, &handle) == COLI_NPU_TIMEOUT && !handle,
          "prepare timeout is surfaced");
    mock.prepare_result = COLI_NPU_OK;
    check(a.prepare(a.context, 0, &op, &mock.capability, &handle) == COLI_NPU_OK && handle,
          "supported operation prepares");

    mock.cost = (ColiNpuCost){1, 2, 3, 4, 1};
    ColiNpuCost cost = {0};
    check(a.estimate_cost(a.context, 0, &op, &mock.capability, &cost) == COLI_NPU_OK &&
          cost.known && cost.execute_ms == 3, "configured cost");
    float src[] = {1, 2, 3, 4}, dst[] = {-1, -1, -1, -1};
    ColiNpuInput input = {src, sizeof src};
    ColiNpuOutput output = {dst, sizeof dst};
    output.bytes--;
    check(a.execute(a.context, handle, &input, 1, &output) == COLI_NPU_INVALID &&
          dst[0] == -1, "wrong buffer size is refused");
    output.bytes++;
    mock.latency_ms = 25; mock.wait_ms = wait_fake;
    mock.execute_result = COLI_NPU_OUT_OF_MEMORY;
    check(a.execute(a.context, handle, &input, 1, &output) == COLI_NPU_OUT_OF_MEMORY &&
          dst[0] == -1 && waited == 25, "failure and latency injection preserve output");
    mock.execute_result = COLI_NPU_OK;
    check(a.execute(a.context, handle, &input, 1, &output) == COLI_NPU_OK &&
          !memcmp(src, dst, sizeof src) && waited == 50, "successful execution");
    a.release(a.context, handle);
    check(a.execute(a.context, handle, &input, 1, &output) == COLI_NPU_INVALID,
          "released handle cannot execute");
    if (failures) return 1;
    puts("test_npu_contract: ok");
    return 0;
}
