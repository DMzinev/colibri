#include "npu_mock.h"
#include <string.h>

static ColiNpuStatus detect(void *ctx, ColiNpuDeviceInfo *devices, size_t capacity, size_t *count) {
    ColiNpuMock *m = ctx;
    if (!count) return COLI_NPU_INVALID;
    *count = 0;
    if (m->detect_result != COLI_NPU_OK) return m->detect_result;
    if (!m->present) return COLI_NPU_OK;
    *count = 1;
    if (!devices || capacity < 1) return COLI_NPU_INVALID;
    devices[0] = m->device;
    return COLI_NPU_OK;
}

static ColiNpuStatus capabilities(void *ctx, size_t device,
                                  const ColiNpuCapability **caps, size_t *count) {
    ColiNpuMock *m = ctx;
    if (!caps || !count) return COLI_NPU_INVALID;
    *caps = NULL; *count = 0;
    if (!m->present || device != 0) return COLI_NPU_UNAVAILABLE;
    *caps = &m->capability; *count = 1;
    return COLI_NPU_OK;
}

static ColiNpuStatus estimate(void *ctx, size_t device,
                              const ColiNpuOpSignature *op, const ColiNpuCapability *selected,
                              ColiNpuCost *cost) {
    ColiNpuMock *m = ctx;
    if (!op || !selected || !cost) return COLI_NPU_INVALID;
    if (!m->present || device != 0) return COLI_NPU_UNAVAILABLE;
    *cost = m->cost;
    if (m->invalidate_capabilities_on_estimate) {
        m->capability.semantic_id = "invalidated";
        m->capability.inputs[0].dims[0].max = 0;
    }
    return COLI_NPU_OK;
}

static int tensor_matches(const ColiNpuTensorSpec *t, const ColiNpuTensorConstraint *c) {
    if (t->dtype != c->dtype || t->rank != c->rank || t->rank > COLI_NPU_MAX_RANK ||
        !t->layout || !c->layout || strcmp(t->layout, c->layout) ||
        (c->alignment_bytes && (!t->alignment_bytes ||
         t->alignment_bytes % c->alignment_bytes))) return 0;
    for (unsigned i = 0; i < t->rank; i++) {
        const ColiNpuDimConstraint *d = &c->dims[i];
        if (!d->multiple || t->dims[i] < d->min || t->dims[i] > d->max ||
            t->dims[i] % d->multiple) return 0;
    }
    return 1;
}

static int tensor_bytes(const ColiNpuTensorSpec *t, size_t *bytes) {
    size_t n = 1, element;
    switch (t->dtype) {
    case COLI_NPU_F32: element = 4; break;
    case COLI_NPU_F16: case COLI_NPU_BF16: element = 2; break;
    case COLI_NPU_I8: element = 1; break;
    default: return 0;
    }
    for (unsigned i = 0; i < t->rank; i++) {
        if (!t->dims[i] || t->dims[i] > SIZE_MAX / n) return 0;
        n *= (size_t)t->dims[i];
    }
    if (n > SIZE_MAX / element) return 0;
    *bytes = n * element;
    return 1;
}

static ColiNpuStatus prepare(void *ctx, size_t device, const ColiNpuOpSignature *op,
                             const ColiNpuCapability *selected, void **handle) {
    ColiNpuMock *m = ctx;
    m->prepare_calls++;
    if (!handle) return COLI_NPU_INVALID;
    *handle = NULL;
    if (!op || !op->semantic_id || !selected ||
        selected->execution_dtype != m->capability.execution_dtype) return COLI_NPU_INVALID;
    if (!m->present || device != 0) return COLI_NPU_UNAVAILABLE;
    if (m->prepare_result != COLI_NPU_OK) {
        if (m->handle_on_prepare_failure) { m->prepared = 1; *handle = m; }
        return m->prepare_result;
    }
    const ColiNpuCapability *cap = selected;
    if (!cap->semantic_id || strcmp(op->semantic_id, cap->semantic_id) ||
        op->attributes_bytes != cap->attributes_bytes ||
        (op->attributes_bytes && (!op->attributes || !cap->attributes ||
         memcmp(op->attributes, cap->attributes, op->attributes_bytes))) ||
        op->input_count != 1 || op->input_count != cap->input_count ||
        op->input_count > COLI_NPU_MAX_INPUTS ||
        (op->dynamic_shapes && !cap->supports_dynamic_shapes) ||
        !tensor_matches(&op->output, &cap->output))
        return COLI_NPU_UNSUPPORTED;
    for (unsigned i = 0; i < op->input_count; i++)
        if (!tensor_matches(&op->inputs[i], &cap->inputs[i])) return COLI_NPU_UNSUPPORTED;
    size_t in_bytes, out_bytes;
    if (!tensor_bytes(&op->inputs[0], &in_bytes) || !tensor_bytes(&op->output, &out_bytes) ||
        in_bytes != out_bytes) return COLI_NPU_UNSUPPORTED;
    if (m->prepared) return COLI_NPU_RUNTIME_ERROR;
    m->prepared = 1;
    m->prepared_bytes = out_bytes;
    *handle = m;
    return COLI_NPU_OK;
}

static ColiNpuStatus execute(void *ctx, void *handle, const ColiNpuInput *inputs,
                             size_t count, ColiNpuOutput *output) {
    ColiNpuMock *m = ctx;
    m->execute_calls++;
    if (handle != m || !m->prepared || !inputs || count != 1 || !output ||
        !inputs[0].data || !output->data || inputs[0].bytes != m->prepared_bytes ||
        output->bytes != m->prepared_bytes ||
        (m->capability.inputs[0].alignment_bytes &&
         (uintptr_t)inputs[0].data % m->capability.inputs[0].alignment_bytes) ||
        (m->capability.output.alignment_bytes &&
         (uintptr_t)output->data % m->capability.output.alignment_bytes))
        return COLI_NPU_INVALID;
    if (m->wait_ms) m->wait_ms(m->latency_ms);
    if (m->execute_result != COLI_NPU_OK) {
        if (m->dirty_on_failure) memset(output->data, 0xcc, output->bytes);
        if (m->mutate_input_on_failure) memset((void *)inputs[0].data, 0xee, inputs[0].bytes);
        return m->execute_result;
    }
    memmove(output->data, inputs[0].data, output->bytes);
    if (m->alter_output_descriptor) output->bytes--;
    return COLI_NPU_OK;
}

static void release(void *ctx, void *handle) {
    ColiNpuMock *m = ctx;
    if (handle == m) { m->prepared = 0; m->prepared_bytes = 0; }
}

void coli_npu_mock_init(ColiNpuMock *m, ColiNpuAdapter *adapter) {
    memset(m, 0, sizeof *m);
    m->present = 1;
    m->device.vendor = "mock";
    m->device.device_id = "mock-0";
    m->device.health = COLI_NPU_HEALTHY;
    m->capability.semantic_id = "mock.copy";
    m->capability.input_count = 1;
    m->capability.inputs[0].dtype = COLI_NPU_F32;
    m->capability.inputs[0].layout = "contiguous";
    m->capability.inputs[0].rank = 1;
    m->capability.inputs[0].dims[0] = (ColiNpuDimConstraint){1, 16, 1};
    m->capability.output = m->capability.inputs[0];
    m->capability.execution_dtype = COLI_NPU_F32;
    m->capability.correctness_qualified = 1;
    m->capability.exact_arithmetic = 1;
    *adapter = (ColiNpuAdapter){
        .contract_version = COLI_NPU_ADAPTER_CONTRACT_VERSION,
        .struct_size = sizeof *adapter,
        .context = m,
        .name = "mock",
        .detect = detect,
        .capabilities = capabilities,
        .estimate_cost = estimate,
        .prepare = prepare,
        .execute = execute,
        .release = release
    };
}
