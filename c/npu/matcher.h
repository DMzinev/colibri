#ifndef COLI_NPU_MATCHER_H
#define COLI_NPU_MATCHER_H

#include "adapter.h"

#define COLI_NPU_MAX_CAPABILITIES 256
#define COLI_NPU_NO_CAPABILITY ((size_t)-1)

/* This is a placement precondition, not an execution or provenance report.
 * The selected index is borrowed from caps and valid only while caps is valid.
 * A NULL policy is strict. Adapters must independently validate actual buffer
 * alignment and implement any authorized conversions before execution. */
ColiNpuStatus coli_npu_match(const ColiNpuOpSignature *op,
                             const ColiNpuCapability *caps, size_t count,
                             const ColiNpuPrecisionPolicy *policy,
                             ColiNpuMatchDecision *decision, size_t *selected);

#endif
