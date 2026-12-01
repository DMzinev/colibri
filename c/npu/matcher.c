#include "matcher.h"
#include <string.h>

static int dtype_valid(ColiNpuDtype dtype) {
    return dtype >= COLI_NPU_F32 && dtype <= COLI_NPU_I4;
}

static int tensor_valid(const ColiNpuTensorSpec *t) {
    if (!dtype_valid(t->dtype) || !t->layout || !t->layout[0] || t->rank > COLI_NPU_MAX_RANK)
        return 0;
    for (unsigned i = 0; i < t->rank; i++)
        if (!t->dims[i]) return 0;
    return 1;
}

static int constraint_valid(const ColiNpuTensorConstraint *t) {
    if (!dtype_valid(t->dtype) || !t->layout || !t->layout[0] || t->rank > COLI_NPU_MAX_RANK)
        return 0;
    for (unsigned i = 0; i < t->rank; i++)
        if (!t->dims[i].min || t->dims[i].min > t->dims[i].max || !t->dims[i].multiple)
            return 0;
    return 1;
}

static int op_valid(const ColiNpuOpSignature *op) {
    if (!op || !op->semantic_id || !op->semantic_id[0] ||
        (op->attributes_bytes && !op->attributes) || op->input_count > COLI_NPU_MAX_INPUTS ||
        (op->dynamic_shapes != 0 && op->dynamic_shapes != 1) || !tensor_valid(&op->output))
        return 0;
    for (unsigned i = 0; i < op->input_count; i++)
        if (!tensor_valid(&op->inputs[i])) return 0;
    return 1;
}

static int capability_valid(const ColiNpuCapability *cap) {
    if (!cap->semantic_id || !cap->semantic_id[0] ||
        (cap->attributes_bytes && !cap->attributes) || cap->input_count > COLI_NPU_MAX_INPUTS ||
        !dtype_valid(cap->execution_dtype) ||
        (cap->correctness_qualified != 0 && cap->correctness_qualified != 1) ||
        (cap->exact_arithmetic != 0 && cap->exact_arithmetic != 1) ||
        (cap->supports_dynamic_shapes != 0 && cap->supports_dynamic_shapes != 1) ||
        !constraint_valid(&cap->output)) return 0;
    for (unsigned i = 0; i < cap->input_count; i++)
        if (!constraint_valid(&cap->inputs[i])) return 0;
    return 1;
}

static int tensor_shape_matches(const ColiNpuTensorSpec *t, const ColiNpuTensorConstraint *c) {
    if (t->rank != c->rank || strcmp(t->layout, c->layout) ||
        (c->alignment_bytes && (!t->alignment_bytes ||
         t->alignment_bytes % c->alignment_bytes))) return 0;
    for (unsigned i = 0; i < t->rank; i++)
        if (t->dims[i] < c->dims[i].min || t->dims[i] > c->dims[i].max ||
            t->dims[i] % c->dims[i].multiple) return 0;
    return 1;
}

/* Only explicitly enumerated lower-precision transitions are eligible. */
static int reduction(ColiNpuDtype from, ColiNpuDtype to) {
    if (from == COLI_NPU_F32)
        return to == COLI_NPU_F16 || to == COLI_NPU_BF16 || to == COLI_NPU_I8 || to == COLI_NPU_I4;
    if (from == COLI_NPU_F16 || from == COLI_NPU_BF16)
        return to == COLI_NPU_I8 || to == COLI_NPU_I4;
    return from == COLI_NPU_I8 && to == COLI_NPU_I4;
}

/* Return -1 for an unsupported conversion, 0 for exact, 1 for permitted,
 * and 2 for an otherwise valid conversion lacking consent. */
static int precision(ColiNpuDtype from, ColiNpuDtype to, uint32_t allowed) {
    if (from == to) return 0;
    if (!reduction(from, to)) return -1;
    return (allowed & (UINT32_C(1) << (unsigned)to)) ? 1 : 2;
}

ColiNpuStatus coli_npu_match(const ColiNpuOpSignature *op,
                             const ColiNpuCapability *caps, size_t count,
                             const ColiNpuPrecisionPolicy *policy,
                             ColiNpuMatchDecision *decision, size_t *selected) {
    if (!decision || !selected) return COLI_NPU_INVALID;
    *decision = (ColiNpuMatchDecision){.reason = COLI_NPU_REASON_UNSUPPORTED};
    *selected = COLI_NPU_NO_CAPABILITY;
    if (!op_valid(op) || count > COLI_NPU_MAX_CAPABILITIES || (count && !caps))
        return COLI_NPU_INVALID;
    for (size_t i = 0; i < count; i++)
        if (!capability_valid(&caps[i])) return COLI_NPU_INVALID;
    uint32_t allowed = policy ? policy->allowed_reduced_dtypes : 0;
    ColiNpuFallbackReason reason = COLI_NPU_REASON_UNSUPPORTED;
    for (size_t i = 0; i < count; i++) {
        const ColiNpuCapability *cap = &caps[i];
        if (strcmp(op->semantic_id, cap->semantic_id) ||
            op->input_count != cap->input_count ||
            op->attributes_bytes != cap->attributes_bytes ||
            (op->attributes_bytes && memcmp(op->attributes, cap->attributes, op->attributes_bytes)) ||
            (op->dynamic_shapes && !cap->supports_dynamic_shapes) ||
            !tensor_shape_matches(&op->output, &cap->output)) continue;
        unsigned j;
        for (j = 0; j < op->input_count; j++)
            if (!tensor_shape_matches(&op->inputs[j], &cap->inputs[j])) break;
        if (j != op->input_count) continue;

        int p = precision(op->output.dtype, cap->execution_dtype, allowed);
        if (p < 0) continue;
        int reduced = p != 0, denied = p == 2;
        p = precision(op->output.dtype, cap->output.dtype, allowed);
        if (p < 0) continue;
        reduced |= p != 0; denied |= p == 2;
        for (j = 0; j < op->input_count; j++) {
            p = precision(op->inputs[j].dtype, cap->inputs[j].dtype, allowed);
            if (p < 0) break;
            reduced |= p != 0; denied |= p == 2;
        }
        if (j != op->input_count) continue;
        if (denied) { reason = COLI_NPU_REASON_PRECISION_DENIED; continue; }
        if (!cap->correctness_qualified || (!reduced && !cap->exact_arithmetic)) {
            if (reason != COLI_NPU_REASON_PRECISION_DENIED) reason = COLI_NPU_REASON_UNQUALIFIED;
            continue;
        }
        if (!decision->eligible || (decision->reduced_precision && !reduced)) {
            *decision = (ColiNpuMatchDecision){.eligible = 1, .reduced_precision = reduced,
                .execution_dtype = cap->execution_dtype, .reason = COLI_NPU_REASON_NONE,
                .input_count = cap->input_count, .output_dtype = cap->output.dtype};
            for (unsigned k = 0; k < cap->input_count; k++)
                decision->input_dtypes[k] = cap->inputs[k].dtype;
            *selected = i;
        }
    }
    if (!decision->eligible) decision->reason = reason;
    return COLI_NPU_OK;
}
