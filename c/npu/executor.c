#include "executor.h"
#include "matcher.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    unsigned char bytes[COLI_NPU_BREAKER_KEY_BYTES];
    size_t used;
} Key;

static int key_add(Key *key, const void *value, size_t size) {
    if (size > sizeof key->bytes - key->used) return 0;
    if (size) memcpy(key->bytes + key->used, value, size);
    key->used += size;
    return 1;
}

static int key_text(Key *key, const char *text) {
    size_t length = 0;
    if (!text) {
        size_t absent = SIZE_MAX;
        return key_add(key, &absent, sizeof absent);
    }
    while (length < sizeof key->bytes && text[length]) length++;
    return length < sizeof key->bytes &&
           key_add(key, &length, sizeof length) && key_add(key, text, length);
}

static int key_tensor(Key *key, const ColiNpuTensorSpec *t) {
    return key_add(key, &t->dtype, sizeof t->dtype) &&
           key_text(key, t->layout) && key_add(key, &t->rank, sizeof t->rank) &&
           key_add(key, t->dims, t->rank * sizeof t->dims[0]) &&
           key_add(key, &t->alignment_bytes, sizeof t->alignment_bytes);
}

static int make_key(Key *key, const ColiNpuRegistryDevice *device,
                    const ColiNpuOpSignature *op) {
    const ColiNpuDeviceInfo *d = &device->info;
    uintptr_t adapter_id = (uintptr_t)device->adapter;
    memset(key, 0, sizeof *key);
    if (!d->fingerprint || !d->fingerprint[0] || !d->vendor || !d->vendor[0] ||
        !d->device_id || !d->device_id[0]) return 0;
    if (!key_add(key, &adapter_id, sizeof adapter_id) ||
        !key_add(key, &device->device_index, sizeof device->device_index) ||
        !key_text(key, d->vendor) || !key_text(key, d->device_id) ||
        !key_text(key, d->fingerprint) || !key_text(key, d->driver_version) ||
        !key_text(key, d->runtime_name) || !key_text(key, d->runtime_version) ||
        !key_text(key, op->semantic_id) ||
        !key_add(key, &op->attributes_bytes, sizeof op->attributes_bytes) ||
        !key_add(key, op->attributes, op->attributes_bytes) ||
        !key_add(key, &op->input_count, sizeof op->input_count) ||
        !key_add(key, &op->dynamic_shapes, sizeof op->dynamic_shapes)) return 0;
    for (unsigned i = 0; i < op->input_count; i++)
        if (!key_tensor(key, &op->inputs[i])) return 0;
    return key_tensor(key, &op->output);
}

static size_t find_entry(const ColiNpuExecutor *state, const Key *key) {
    for (size_t i = 0; i < state->entry_count; i++)
        if (state->entries[i].key_bytes == key->used &&
            !memcmp(state->entries[i].key, key->bytes, key->used)) return i;
    return state->entry_count;
}

static void remove_entry(ColiNpuExecutor *state, size_t index) {
    state->entry_count--;
    if (index != state->entry_count) state->entries[index] = state->entries[state->entry_count];
    memset(&state->entries[state->entry_count], 0, sizeof state->entries[0]);
}

typedef struct { void *base, *data; } Stage;

static int stage_alloc(Stage *stage, size_t bytes, uint64_t alignment, size_t *remaining) {
    if (!alignment) alignment = 1;
    if (alignment > SIZE_MAX || (size_t)alignment - 1 > SIZE_MAX - bytes) return 0;
    size_t allocation = bytes + (size_t)alignment - 1;
    if (allocation > *remaining) return 0;
    stage->base = malloc(allocation);
    if (!stage->base) return 0;
    size_t rem = (size_t)((uintptr_t)stage->base % (size_t)alignment);
    size_t offset = rem ? (size_t)alignment - rem : 0;
    stage->data = (unsigned char *)stage->base + offset;
    *remaining -= allocation;
    return 1;
}

void coli_npu_executor_init(ColiNpuExecutor *state, int enabled, unsigned max_failures,
                            size_t staging_budget) {
    if (!state) return;
    memset(state, 0, sizeof *state);
    state->enabled = enabled != 0;
    state->max_failures = max_failures ? max_failures : 3;
    state->staging_budget = staging_budget;
}

static ColiNpuStatus fallback(ColiNpuFallback fn, void *ctx, const ColiNpuInput *inputs,
                             size_t count, ColiNpuOutput *output, ColiNpuExecutionReport *report) {
    ColiNpuStatus status = fn(ctx, inputs, count, output);
    report->completed = status == COLI_NPU_OK;
    return status;
}

ColiNpuStatus coli_npu_execute(ColiNpuExecutor *state, const ColiNpuRegistryDevice *device,
                               const ColiNpuOpSignature *op, const ColiNpuPrecisionPolicy *policy,
                               const ColiNpuScheduleRequest *schedule,
                               const ColiNpuInput *inputs, size_t count, ColiNpuOutput *output,
                               ColiNpuFallback fallback_fn, void *fallback_context,
                               ColiNpuExecutionReport *report) {
    if (!state || !op || !output || !output->data || !output->bytes || !fallback_fn || !report ||
        count != op->input_count || count > COLI_NPU_MAX_INPUTS || (count && !inputs))
        return COLI_NPU_INVALID;
    for (size_t i = 0; i < count; i++)
        if (!inputs[i].data || !inputs[i].bytes) return COLI_NPU_INVALID;
    memset(report, 0, sizeof *report);
    report->semantic_id = op->semantic_id;
    report->target = COLI_NPU_EXISTING_PATH;
    report->npu_status = COLI_NPU_UNAVAILABLE;
    report->requested_dtype = report->execution_dtype = report->executed_output = op->output.dtype;
    report->input_count = (unsigned)count;
    for (size_t i = 0; i < count; i++)
        report->requested_inputs[i] = report->executed_inputs[i] = op->inputs[i].dtype;
    report->reason = COLI_NPU_REASON_DISABLED;
    if (!state->enabled)
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    report->reason = COLI_NPU_REASON_NO_DEVICE;
    if (!device || !device->adapter || device->info.health != COLI_NPU_HEALTHY)
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    const ColiNpuAdapter *a = device->adapter;
    if (a->struct_size < sizeof *a || a->contract_version != COLI_NPU_ADAPTER_CONTRACT_VERSION ||
        !a->name || !a->name[0] || !a->capabilities || !a->estimate_cost ||
        !a->prepare || !a->execute || !a->release) {
        report->reason = COLI_NPU_REASON_RUNTIME_FAILURE;
        report->npu_status = COLI_NPU_INVALID;
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    }
    report->adapter = a->name;
    report->device_id = device->info.device_id;
    ColiNpuMatchDecision match;
    size_t selected;
    if (coli_npu_match(op, NULL, 0, policy, &match, &selected) != COLI_NPU_OK) {
        report->reason = COLI_NPU_REASON_UNSUPPORTED;
        report->npu_status = COLI_NPU_INVALID;
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    }
    Key key;
    if (!make_key(&key, device, op)) {
        report->reason = COLI_NPU_REASON_UNQUALIFIED;
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    }
    size_t entry = find_entry(state, &key);
    if (entry == state->entry_count) {
        if (entry == COLI_NPU_BREAKER_SLOTS) {
            report->reason = COLI_NPU_REASON_RESOURCE_LIMIT;
            return fallback(fallback_fn, fallback_context, inputs, count, output, report);
        }
        ColiNpuBreakerEntry *added = &state->entries[state->entry_count++];
        added->key_bytes = key.used;
        memcpy(added->key, key.bytes, key.used);
    }
    unsigned threshold = state->max_failures ? state->max_failures : 3;
    if (state->entries[entry].failures >= threshold) {
        report->reason = COLI_NPU_REASON_CIRCUIT_OPEN;
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    }
    const ColiNpuCapability *caps = NULL;
    size_t cap_count = 0;
    ColiNpuStatus status = a->capabilities(a->context, device->device_index, &caps, &cap_count);
    if (status != COLI_NPU_OK) goto adapter_failure;
    status = coli_npu_match(op, caps, cap_count, policy, &match, &selected);
    if (status != COLI_NPU_OK) goto adapter_failure;
    if (!match.eligible) {
        report->reason = match.reason;
        report->npu_status = COLI_NPU_UNSUPPORTED;
        if (!state->entries[entry].failures) remove_entry(state, entry);
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    }
    ColiNpuCapability selected_cap = caps[selected];
    selected_cap.semantic_id = op->semantic_id;
    selected_cap.attributes = op->attributes;
    for (size_t i = 0; i < count; i++) selected_cap.inputs[i].layout = op->inputs[i].layout;
    selected_cap.output.layout = op->output.layout;
    const ColiNpuCapability *cap = &selected_cap;
    ColiNpuCost cost = {0};
    status = a->estimate_cost(a->context, device->device_index, op, cap, &cost);
    if (status != COLI_NPU_OK) goto adapter_failure;
    ColiNpuScheduleDecision placement;
    status = coli_npu_schedule(&cost, schedule, &placement);
    if (status != COLI_NPU_OK) {
        if (!state->entries[entry].failures) remove_entry(state, entry);
        report->reason = COLI_NPU_REASON_UNPROFITABLE;
        report->npu_status = status;
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    }
    report->baseline_ms = placement.baseline_ms;
    report->estimated_npu_ms = placement.expected_ms;
    report->estimate_known = cost.known == 1;
    if (placement.target != COLI_NPU_DEVICE) {
        if (!state->entries[entry].failures) remove_entry(state, entry);
        report->reason = placement.reason;
        return fallback(fallback_fn, fallback_context, inputs, count, output, report);
    }
    Stage stages[COLI_NPU_MAX_INPUTS + 1] = {{0}};
    ColiNpuInput staged_inputs[COLI_NPU_MAX_INPUTS] = {{0}};
    ColiNpuOutput staged_output = {0};
    size_t remaining = state->staging_budget;
    for (size_t i = 0; i < count; i++) {
        if (!stage_alloc(&stages[i], inputs[i].bytes, cap->inputs[i].alignment_bytes, &remaining))
            goto resource_failure;
        memcpy(stages[i].data, inputs[i].data, inputs[i].bytes);
        staged_inputs[i] = (ColiNpuInput){stages[i].data, inputs[i].bytes};
    }
    if (!stage_alloc(&stages[count], output->bytes, cap->output.alignment_bytes, &remaining))
        goto resource_failure;
    staged_output = (ColiNpuOutput){stages[count].data, output->bytes};
    void *handle = NULL;
    status = a->prepare(a->context, device->device_index, op, cap, &handle);
    if (status == COLI_NPU_OK && !handle) status = COLI_NPU_INVALID;
    if (status == COLI_NPU_OK) {
        status = a->execute(a->context, handle, staged_inputs, count, &staged_output);
        if (staged_output.data != stages[count].data || staged_output.bytes != output->bytes)
            status = COLI_NPU_INVALID;
    }
    if (handle) a->release(a->context, handle);
    if (status == COLI_NPU_OK) {
        memcpy(output->data, staged_output.data, output->bytes);
        report->target = COLI_NPU_DEVICE;
        report->reason = COLI_NPU_REASON_NONE;
        report->completed = 1;
        report->npu_status = COLI_NPU_OK;
        report->execution_dtype = match.execution_dtype;
        report->executed_output = match.output_dtype;
        for (size_t i = 0; i < count; i++) report->executed_inputs[i] = match.input_dtypes[i];
    }
    for (size_t i = 0; i <= count; i++) free(stages[i].base);
    if (status == COLI_NPU_OK) {
        remove_entry(state, entry);
        return COLI_NPU_OK;
    }
    goto adapter_failure;

resource_failure:
    for (size_t i = 0; i <= count; i++) free(stages[i].base);
    if (!state->entries[entry].failures) remove_entry(state, entry);
    report->reason = COLI_NPU_REASON_RESOURCE_LIMIT;
    report->npu_status = COLI_NPU_OUT_OF_MEMORY;
    return fallback(fallback_fn, fallback_context, inputs, count, output, report);

adapter_failure:
    report->npu_status = status;
    if (status == COLI_NPU_UNSUPPORTED) {
        report->reason = COLI_NPU_REASON_UNSUPPORTED;
        if (!state->entries[entry].failures) remove_entry(state, entry);
    } else {
        report->reason = COLI_NPU_REASON_RUNTIME_FAILURE;
        if (state->entries[entry].failures < threshold) state->entries[entry].failures++;
    }
    return fallback(fallback_fn, fallback_context, inputs, count, output, report);
}
