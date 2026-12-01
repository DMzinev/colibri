#ifndef COLI_NPU_ADAPTER_H
#define COLI_NPU_ADAPTER_H

#include <stddef.h>
#include <stdint.h>

/* Internal C contract; not yet a stable external plugin ABI. */
#define COLI_NPU_MAX_RANK 8
#define COLI_NPU_MAX_INPUTS 4
#define COLI_NPU_ADAPTER_CONTRACT_VERSION 4u

typedef enum {
    COLI_NPU_DTYPE_UNKNOWN = 0,
    COLI_NPU_F32,
    COLI_NPU_F16,
    COLI_NPU_BF16,
    COLI_NPU_I8,
    COLI_NPU_I4
} ColiNpuDtype;

typedef enum {
    COLI_NPU_OK = 0,
    COLI_NPU_UNAVAILABLE,
    COLI_NPU_UNSUPPORTED,
    COLI_NPU_INVALID,
    COLI_NPU_OUT_OF_MEMORY,
    COLI_NPU_TIMEOUT,
    COLI_NPU_RUNTIME_ERROR,
    COLI_NPU_PARTIAL
} ColiNpuStatus;

typedef enum {
    COLI_NPU_REASON_NONE = 0,
    COLI_NPU_REASON_DISABLED,
    COLI_NPU_REASON_NO_DEVICE,
    COLI_NPU_REASON_UNSUPPORTED,
    COLI_NPU_REASON_PRECISION_DENIED,
    COLI_NPU_REASON_UNQUALIFIED,
    COLI_NPU_REASON_UNPROFITABLE,
    COLI_NPU_REASON_CIRCUIT_OPEN,
    COLI_NPU_REASON_RUNTIME_FAILURE,
    COLI_NPU_REASON_RESOURCE_LIMIT
} ColiNpuFallbackReason;

typedef enum {
    COLI_NPU_HEALTH_UNKNOWN = 0,
    COLI_NPU_HEALTHY,
    COLI_NPU_UNHEALTHY
} ColiNpuHealth;

typedef struct {
    const char *vendor, *device_id, *architecture;
    const char *driver_version, *runtime_name, *runtime_version;
    const char *fingerprint;
    uint64_t memory_bytes;
    int memory_known;
    ColiNpuHealth health;
} ColiNpuDeviceInfo;

typedef struct {
    ColiNpuDtype dtype;
    const char *layout;
    unsigned rank;
    uint64_t dims[COLI_NPU_MAX_RANK];
    /* Guaranteed buffer alignment in bytes; zero means unknown. */
    uint64_t alignment_bytes;
} ColiNpuTensorSpec;

typedef struct {
    const char *semantic_id;
    const void *attributes;
    size_t attributes_bytes;
    unsigned input_count;
    ColiNpuTensorSpec inputs[COLI_NPU_MAX_INPUTS];
    ColiNpuTensorSpec output;
    int dynamic_shapes;
} ColiNpuOpSignature;

typedef struct {
    const char *device_fingerprint;
    ColiNpuOpSignature operation;
    const char *shape_bucket;
    ColiNpuDtype execution_dtype;
} ColiNpuCalibrationKey;

typedef struct {
    uint64_t min, max, multiple;
} ColiNpuDimConstraint;

typedef struct {
    ColiNpuDtype dtype;
    const char *layout;
    unsigned rank;
    ColiNpuDimConstraint dims[COLI_NPU_MAX_RANK];
    uint64_t alignment_bytes;
} ColiNpuTensorConstraint;

typedef struct {
    const char *semantic_id;
    const void *attributes;
    size_t attributes_bytes;
    unsigned input_count;
    ColiNpuTensorConstraint inputs[COLI_NPU_MAX_INPUTS];
    ColiNpuTensorConstraint output;
    ColiNpuDtype execution_dtype;
    int correctness_qualified;
    int exact_arithmetic;
    int supports_dynamic_shapes;
} ColiNpuCapability;

/* Zero permits no reduced dtype; bit (1u << ColiNpuDtype) grants that dtype. */
typedef struct { uint32_t allowed_reduced_dtypes; } ColiNpuPrecisionPolicy;

typedef struct {
    int eligible, reduced_precision;
    ColiNpuDtype execution_dtype;
    ColiNpuFallbackReason reason;
    unsigned input_count;
    ColiNpuDtype input_dtypes[COLI_NPU_MAX_INPUTS], output_dtype;
} ColiNpuMatchDecision;

typedef enum { COLI_NPU_EXISTING_PATH = 0, COLI_NPU_DEVICE } ColiNpuTarget;
typedef struct {
    ColiNpuTarget target;
    double expected_ms, baseline_ms, confidence;
    ColiNpuFallbackReason reason;
} ColiNpuScheduleDecision;

typedef struct {
    const char *adapter, *device_id, *semantic_id;
    ColiNpuTarget target;
    ColiNpuDtype requested_dtype, execution_dtype;
    ColiNpuFallbackReason reason;
    double latency_delta_ms;
    int latency_delta_known;
    ColiNpuStatus npu_status;
    int completed;
    unsigned input_count;
    ColiNpuDtype requested_inputs[COLI_NPU_MAX_INPUTS];
    ColiNpuDtype executed_inputs[COLI_NPU_MAX_INPUTS];
    ColiNpuDtype executed_output;
    double estimated_npu_ms, baseline_ms;
    int estimate_known;
} ColiNpuExecutionReport;

typedef struct {
    double compile_ms, transfer_in_ms, execute_ms, transfer_out_ms;
    int known;
} ColiNpuCost;

typedef struct { const void *data; size_t bytes; } ColiNpuInput;
typedef struct { void *data; size_t bytes; } ColiNpuOutput;

/* The engine owns all buffers and must stage output before publication.
 * Input metadata is borrowed for the duration of a call. Returned metadata
 * and capabilities are borrowed from the adapter and must be copied to persist.
 * The selected capability passed to estimate and prepare is a value snapshot,
 * borrowed only for that call; adapters must not depend on pointer identity.
 * The adapter must execute that capability and return the requested output
 * format, including any explicitly authorized conversions.
 * Prepared handles are adapter-owned. On any return, prepare must set the
 * handle to NULL or a releasable handle; the caller releases any non-NULL
 * handle exactly once, including after a failed prepare. */
typedef struct {
    uint32_t contract_version;
    size_t struct_size;
    void *context;
    const char *name;
    ColiNpuStatus (*detect)(void *, ColiNpuDeviceInfo *, size_t, size_t *);
    ColiNpuStatus (*capabilities)(void *, size_t, const ColiNpuCapability **, size_t *);
    ColiNpuStatus (*estimate_cost)(void *, size_t, const ColiNpuOpSignature *,
                                   const ColiNpuCapability *, ColiNpuCost *);
    ColiNpuStatus (*prepare)(void *, size_t, const ColiNpuOpSignature *,
                             const ColiNpuCapability *, void **);
    ColiNpuStatus (*execute)(void *, void *, const ColiNpuInput *, size_t, ColiNpuOutput *);
    void (*release)(void *, void *);
} ColiNpuAdapter;

#endif
