#include "../npu/matcher.h"
#include "npu_mock.h"
#include <stdio.h>

static int failures;
static void check(int ok, const char *name) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", name); failures++; }
}

int main(void) {
    ColiNpuMock mock;
    ColiNpuAdapter adapter;
    coli_npu_mock_init(&mock, &adapter);
    ColiNpuOpSignature op = {0};
    op.semantic_id = "mock.copy";
    op.input_count = 1;
    op.inputs[0].dtype = COLI_NPU_F32;
    op.inputs[0].layout = "contiguous";
    op.inputs[0].rank = 1;
    op.inputs[0].dims[0] = 4;
    op.output = op.inputs[0];
    ColiNpuCapability cap = mock.capability, caps[2];
    ColiNpuMatchDecision d;
    size_t index;
    ColiNpuPrecisionPolicy fp16 = {UINT32_C(1) << COLI_NPU_F16};
    ColiNpuPrecisionPolicy int8 = {UINT32_C(1) << COLI_NPU_I8};

    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK &&
          d.eligible && !d.reduced_precision && d.execution_dtype == COLI_NPU_F32 &&
          d.reason == COLI_NPU_REASON_NONE && index == 0, "exact qualified match");
    cap.execution_dtype = COLI_NPU_F16;
    cap.inputs[0].dtype = COLI_NPU_F16; cap.output.dtype = COLI_NPU_F16;
    cap.exact_arithmetic = 0;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_PRECISION_DENIED &&
          index == COLI_NPU_NO_CAPABILITY, "strict rejects fp16");
    check(coli_npu_match(&op, &cap, 1, &int8, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_PRECISION_DENIED,
          "permission is specific to target dtype");
    check(coli_npu_match(&op, &cap, 1, &fp16, &d, &index) == COLI_NPU_OK &&
          d.eligible && d.reduced_precision && d.execution_dtype == COLI_NPU_F16 &&
          d.input_count == 1 && d.input_dtypes[0] == COLI_NPU_F16 &&
          d.output_dtype == COLI_NPU_F16 && index == 0, "approved qualified fp16 match");
    caps[0] = cap; caps[1] = mock.capability;
    check(coli_npu_match(&op, caps, 2, &fp16, &d, &index) == COLI_NPU_OK &&
          d.eligible && !d.reduced_precision && index == 1, "prefer exact capability");
    cap.correctness_qualified = 0;
    check(coli_npu_match(&op, &cap, 1, &fp16, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_UNQUALIFIED,
          "consent does not override qualification");
    cap = mock.capability; cap.exact_arithmetic = 0;
    check(coli_npu_match(&op, &cap, 1, &fp16, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_UNQUALIFIED,
          "same dtype is not sufficient for strict arithmetic");
    cap = mock.capability;
    cap.execution_dtype = COLI_NPU_F16;
    cap.inputs[0].dtype = COLI_NPU_I8;
    check(coli_npu_match(&op, &cap, 1, &fp16, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_PRECISION_DENIED,
          "every converted dtype needs consent");
    ColiNpuPrecisionPolicy both = {fp16.allowed_reduced_dtypes | int8.allowed_reduced_dtypes};
    check(coli_npu_match(&op, &cap, 1, &both, &d, &index) == COLI_NPU_OK &&
          d.eligible && d.reduced_precision, "mixed precision consent");
    op.input_count = 2; op.inputs[1] = op.inputs[0];
    cap.input_count = 2; cap.inputs[1] = cap.inputs[0];
    cap.inputs[0].dtype = COLI_NPU_F16;
    check(coli_npu_match(&op, &cap, 1, &fp16, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_PRECISION_DENIED,
          "all input tensor conversions require consent");
    check(coli_npu_match(&op, &cap, 1, &both, &d, &index) == COLI_NPU_OK &&
          d.eligible && d.input_count == 2 && d.input_dtypes[0] == COLI_NPU_F16 &&
          d.input_dtypes[1] == COLI_NPU_I8 && d.output_dtype == COLI_NPU_F32,
          "individually authorized input conversions match");
    op.input_count = 1;
    cap = mock.capability;
    op.inputs[0].dtype = COLI_NPU_F16;
    check(coli_npu_match(&op, &cap, 1, &fp16, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_UNSUPPORTED,
          "unrecognized conversion is not silently allowed");
    op.inputs[0].dtype = COLI_NPU_F32;
    op.inputs[0].dims[0] = 17;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_UNSUPPORTED, "shape bounds");
    op.inputs[0].dims[0] = 3; cap.inputs[0].dims[0].multiple = 2;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK &&
          !d.eligible, "dimension multiple");
    cap = mock.capability; op.inputs[0].dims[0] = 4;
    cap.inputs[0].alignment_bytes = 16;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK && !d.eligible,
          "unknown alignment rejected");
    op.inputs[0].alignment_bytes = 32;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK && d.eligible,
          "known sufficient alignment");
    op.dynamic_shapes = 1;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK && !d.eligible,
          "dynamic shapes require explicit support");
    cap.supports_dynamic_shapes = 1;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK && d.eligible,
          "supported dynamic shape");
    op.dynamic_shapes = 0;
    op.output.layout = "different";
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK && !d.eligible,
          "output layout mismatch");
    op.output.layout = "contiguous";
    op.attributes = "a"; op.attributes_bytes = 1;
    cap.attributes = "b"; cap.attributes_bytes = 1;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK && !d.eligible,
          "attribute mismatch");
    cap.attributes = "a";
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK && d.eligible,
          "attribute match");
    cap.semantic_id = "other";
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_OK && !d.eligible,
          "semantic mismatch");
    cap = mock.capability; op.attributes = NULL; op.attributes_bytes = 0;
    check(coli_npu_match(&op, &cap, 1, NULL, NULL, &index) == COLI_NPU_INVALID &&
          coli_npu_match(&op, &cap, 1, NULL, &d, NULL) == COLI_NPU_INVALID,
          "missing result storage rejected");
    check(coli_npu_match(&op, NULL, 0, NULL, &d, &index) == COLI_NPU_OK &&
          !d.eligible && d.reason == COLI_NPU_REASON_UNSUPPORTED, "empty capability set");
    op.input_count = COLI_NPU_MAX_INPUTS + 1;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_INVALID &&
          !d.eligible && index == COLI_NPU_NO_CAPABILITY, "invalid signature fails closed");
    op.input_count = 1; cap.inputs[0].dims[0].multiple = 0;
    check(coli_npu_match(&op, &cap, 1, NULL, &d, &index) == COLI_NPU_INVALID &&
          !d.eligible, "invalid capability fails closed");
    check(coli_npu_match(&op, &cap, COLI_NPU_MAX_CAPABILITIES + 1, NULL, &d, &index) ==
          COLI_NPU_INVALID && !d.eligible, "capability count bounded");
    if (failures) return 1;
    puts("test_npu_matcher: ok");
    return 0;
}
