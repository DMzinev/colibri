#include "../npu/executor.h"
#include "npu_mock.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures;
static void check(int ok, const char *name) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", name); failures++; }
}

typedef struct {
    unsigned calls;
    int untouched, inputs_intact, fail;
    const void *expected;
} Baseline;

static ColiNpuStatus cpu_copy(void *context, const ColiNpuInput *inputs,
                              size_t count, ColiNpuOutput *output) {
    Baseline *base = context;
    base->calls++;
    base->untouched = ((const float *)output->data)[0] == -7.0f;
    base->inputs_intact = count == 1 && !memcmp(inputs[0].data, base->expected, output->bytes);
    if (base->fail) return COLI_NPU_RUNTIME_ERROR;
    if (count != 1 || inputs[0].bytes != output->bytes) return COLI_NPU_INVALID;
    memmove(output->data, inputs[0].data, output->bytes);
    return COLI_NPU_OK;
}

int main(void) {
    ColiNpuMock mock;
    ColiNpuAdapter adapter;
    ColiNpuRegistry registry;
    ColiNpuExecutor state;
    ColiNpuExecutionReport report;
    coli_npu_mock_init(&mock, &adapter);
    mock.device.fingerprint = "mock-driver-runtime";
    mock.device.driver_version = "1";
    mock.device.runtime_version = "1";
    const ColiNpuAdapter *adapters[] = {&adapter};
    check(coli_npu_registry_init(&registry, adapters, 1) == COLI_NPU_OK &&
          coli_npu_registry_probe(&registry, 0) == COLI_NPU_OK, "registry probe");
    const ColiNpuRegistryDevice *device = coli_npu_registry_candidate(&registry);
    check(device != NULL, "healthy mock device");
    if (!device) return 1;
    ColiNpuOpSignature op = {0};
    op.semantic_id = "mock.copy";
    op.input_count = 1;
    op.inputs[0].dtype = COLI_NPU_F32;
    op.inputs[0].layout = "contiguous";
    op.inputs[0].rank = 1;
    op.inputs[0].dims[0] = 4;
    op.output = op.inputs[0];
    _Alignas(64) float source[] = {1, 2, 3, 4};
    _Alignas(64) float target[] = {-7, -7, -7, -7};
    const float expected[] = {1, 2, 3, 4};
    ColiNpuInput input = {source, sizeof source};
    ColiNpuOutput output = {target, sizeof target};
    Baseline base = {0, 0, 0, 0, expected};
    ColiNpuScheduleRequest schedule = {10.0, 4};
    mock.cost = (ColiNpuCost){1.0, 0.1, 1.0, 0.1, 1};

    coli_npu_executor_init(&state, 0, 0, 1024);
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && base.calls == 1 && !mock.prepare_calls &&
          report.target == COLI_NPU_EXISTING_PATH && report.reason == COLI_NPU_REASON_DISABLED &&
          report.completed && !memcmp(target, expected, sizeof target), "disabled is existing path");

    coli_npu_executor_init(&state, 1, 3, 1024);
    target[0] = -7;
    check(coli_npu_execute(&state, NULL, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_NO_DEVICE &&
          report.npu_status == COLI_NPU_UNAVAILABLE, "absent device falls back");
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE && report.completed &&
          report.npu_status == COLI_NPU_OK && !memcmp(target, expected, sizeof target) &&
          report.requested_dtype == COLI_NPU_F32 && report.execution_dtype == COLI_NPU_F32 &&
          report.executed_inputs[0] == COLI_NPU_F32 && report.executed_output == COLI_NPU_F32 &&
          report.estimate_known && report.estimated_npu_ms > 1.44 &&
          report.estimated_npu_ms < 1.46 && report.baseline_ms == 10.0 &&
          !strcmp(report.adapter, "mock") && !strcmp(report.device_id, "mock-0") &&
          state.entry_count == 0 && !mock.prepared, "mock operation executes and reports actual path");

    mock.invalidate_capabilities_on_estimate = 1;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE,
          "capability snapshot survives invalidation by adapter");
    mock.invalidate_capabilities_on_estimate = 0;
    mock.capability.semantic_id = "mock.copy";
    mock.capability.inputs[0].dims[0].max = 16;

    unsigned calls = mock.prepare_calls;
    mock.cost.known = 0;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_UNPROFITABLE &&
          !report.estimate_known && mock.prepare_calls == calls, "unknown cost uses existing path");
    mock.cost = (ColiNpuCost){0, 0, 8.7, 0, 1};
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_UNPROFITABLE &&
          mock.prepare_calls == calls, "cost margin rejects marginal savings");
    mock.cost.execute_ms = 8.6;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE, "cost margin permits profitable operation");
    mock.cost = (ColiNpuCost){8, 0, 1, 0, 1};
    schedule.baseline_ms = 3; schedule.expected_reuse = 1;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_UNPROFITABLE, "compile cost affects cold placement");
    schedule.expected_reuse = 8;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE, "compile cost is amortized across reuse");
    mock.cost.execute_ms = NAN;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_EXISTING_PATH &&
          report.npu_status == COLI_NPU_INVALID, "non-finite cost rejected");
    mock.cost = (ColiNpuCost){1.0, 0.1, 1.0, 0.1, 1};
    schedule = (ColiNpuScheduleRequest){10.0, 4};
    ColiNpuScheduleDecision decision;
    ColiNpuCost threshold = {0, 0, 10.0 / 1.15, 0, 1};
    check(coli_npu_schedule(&threshold, &schedule, &decision) == COLI_NPU_OK &&
          decision.target == COLI_NPU_EXISTING_PATH, "exact margin stays on existing path");
    threshold.execute_ms = -1;
    check(coli_npu_schedule(&threshold, &schedule, &decision) == COLI_NPU_INVALID,
          "negative cost rejected");
    threshold.execute_ms = 1;
    ColiNpuScheduleRequest invalid = {NAN, 1};
    check(coli_npu_schedule(&threshold, &invalid, &decision) == COLI_NPU_INVALID,
          "non-finite baseline rejected");
    invalid = (ColiNpuScheduleRequest){10, 0};
    check(coli_npu_schedule(&threshold, &invalid, &decision) == COLI_NPU_INVALID,
          "zero expected reuse rejected");

    mock.capability.inputs[0].dims[0].max = 3;
    calls = mock.prepare_calls;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_UNSUPPORTED &&
          mock.prepare_calls == calls, "unsupported shape stays on existing path");
    mock.capability.inputs[0].dims[0].max = 16;
    mock.present = 0;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_RUNTIME_FAILURE &&
          report.npu_status == COLI_NPU_UNAVAILABLE, "missing runtime is reported and falls back");
    mock.present = 1;
    coli_npu_executor_init(&state, 1, 3, 1024);
    mock.capability.execution_dtype = COLI_NPU_F16;
    mock.capability.exact_arithmetic = 0;
    calls = mock.prepare_calls;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_EXISTING_PATH &&
          report.reason == COLI_NPU_REASON_PRECISION_DENIED && mock.prepare_calls == calls &&
          report.execution_dtype == COLI_NPU_F32, "strict precision falls back without execution");
    ColiNpuPrecisionPolicy fp16 = {UINT32_C(1) << COLI_NPU_F16};
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, &fp16, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE &&
          report.requested_dtype == COLI_NPU_F32 && report.execution_dtype == COLI_NPU_F16 &&
          !strcmp(report.adapter, "mock"), "permitted simulated precision is reported");
    mock.capability.execution_dtype = COLI_NPU_F32;
    mock.capability.exact_arithmetic = 1;
    mock.prepare_result = COLI_NPU_UNSUPPORTED;
    for (unsigned i = 0; i < 4; i++) {
        target[0] = -7;
        check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
              COLI_NPU_OK && report.reason == COLI_NPU_REASON_UNSUPPORTED &&
              report.npu_status == COLI_NPU_UNSUPPORTED && !state.entry_count,
              "unsupported prepare does not trip the circuit breaker");
    }
    mock.prepare_result = COLI_NPU_OK;

    mock.execute_result = COLI_NPU_RUNTIME_ERROR;
    mock.dirty_on_failure = mock.mutate_input_on_failure = 1;
    for (int i = 0; i < 3; i++) {
        target[0] = -7;
        check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
              COLI_NPU_OK && report.reason == COLI_NPU_REASON_RUNTIME_FAILURE &&
              report.npu_status == COLI_NPU_RUNTIME_ERROR && base.untouched && base.inputs_intact &&
              !memcmp(source, expected, sizeof source) && !memcmp(target, expected, sizeof target) &&
              !mock.prepared, "failed adapter cannot corrupt fallback inputs or output");
    }
    calls = mock.prepare_calls;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_CIRCUIT_OPEN &&
          mock.prepare_calls == calls && base.untouched, "breaker suppresses repeated attempt");
    mock.execute_result = COLI_NPU_OK;
    mock.dirty_on_failure = mock.mutate_input_on_failure = 0;
    op.inputs[0].dims[0] = op.output.dims[0] = 3;
    input.bytes = output.bytes = 3 * sizeof(float);
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE,
          "breaker isolates different full operation signatures");
    op.inputs[0].dims[0] = op.output.dims[0] = 4;
    input.bytes = output.bytes = sizeof source;
    mock.device.driver_version = "2";
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_OK, "refresh driver");
    device = coli_npu_registry_candidate(&registry);
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE, "driver change gets independent breaker");

    coli_npu_executor_init(&state, 1, 3, 1024);
    mock.prepare_result = COLI_NPU_TIMEOUT;
    mock.handle_on_prepare_failure = 1;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.npu_status == COLI_NPU_TIMEOUT && base.untouched && !mock.prepared,
          "prepare failure releases partial handle and falls back");
    mock.handle_on_prepare_failure = 0;
    mock.prepare_result = COLI_NPU_OK;
    mock.alter_output_descriptor = 1;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.npu_status == COLI_NPU_INVALID && base.untouched,
          "adapter cannot publish a substituted output descriptor");
    mock.alter_output_descriptor = 0;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE && state.entry_count == 0,
          "success clears consecutive failures");

    mock.capability.inputs[0].alignment_bytes = mock.capability.output.alignment_bytes = 64;
    op.inputs[0].alignment_bytes = op.output.alignment_bytes = 64;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.target == COLI_NPU_DEVICE, "staging satisfies adapter alignment");
    coli_npu_executor_init(&state, 1, 3, 1);
    target[0] = -7;
    calls = mock.prepare_calls;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_RESOURCE_LIMIT &&
          mock.prepare_calls == calls && state.entry_count == 0, "bounded staging falls back");
    base.fail = 1;
    target[0] = -7;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_RUNTIME_ERROR && !report.completed && target[0] == -7,
          "baseline failure is surfaced, not reported as success");
    base.fail = 0;
    mock.capability.inputs[0].alignment_bytes = mock.capability.output.alignment_bytes = 0;
    op.inputs[0].alignment_bytes = op.output.alignment_bytes = 0;
    coli_npu_executor_init(&state, 1, 3, 1024);
    mock.execute_result = COLI_NPU_RUNTIME_ERROR;
    for (unsigned i = 0; i < COLI_NPU_BREAKER_SLOTS; i++) {
        op.attributes = mock.capability.attributes = &i;
        op.attributes_bytes = mock.capability.attributes_bytes = sizeof i;
        target[0] = -7;
        check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
              COLI_NPU_OK && report.reason == COLI_NPU_REASON_RUNTIME_FAILURE, "bounded breaker entries");
    }
    unsigned extra = COLI_NPU_BREAKER_SLOTS;
    op.attributes = mock.capability.attributes = &extra;
    calls = mock.prepare_calls;
    check(coli_npu_execute(&state, device, &op, NULL, &schedule, &input, 1, &output, cpu_copy, &base, &report) ==
          COLI_NPU_OK && report.reason == COLI_NPU_REASON_RESOURCE_LIMIT &&
          mock.prepare_calls == calls, "full breaker fails closed without untracked attempt");
    if (failures) return 1;
    puts("test_npu_executor: ok");
    return 0;
}
