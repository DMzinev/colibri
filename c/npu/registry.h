#ifndef COLI_NPU_REGISTRY_H
#define COLI_NPU_REGISTRY_H

#include "adapter.h"

#define COLI_NPU_REGISTRY_MAX_ADAPTERS 8
#define COLI_NPU_REGISTRY_MAX_DEVICES 32
#define COLI_NPU_REGISTRY_TEXT_CAP 128

typedef struct {
    ColiNpuDeviceInfo info;
    const ColiNpuAdapter *adapter;
    size_t adapter_index, device_index;
    char text[7][COLI_NPU_REGISTRY_TEXT_CAP];
} ColiNpuRegistryDevice;

typedef struct {
    const ColiNpuAdapter *adapters[COLI_NPU_REGISTRY_MAX_ADAPTERS];
    ColiNpuStatus adapter_status[COLI_NPU_REGISTRY_MAX_ADAPTERS];
    size_t adapter_count, device_count;
    int probed;
    ColiNpuStatus result;
    ColiNpuRegistryDevice devices[COLI_NPU_REGISTRY_MAX_DEVICES];
} ColiNpuRegistry;

/* Call only outside inference: probes may block. The registry and borrowed
 * adapters must remain at stable addresses until no cached device is in use.
 * Refresh invalidates all returned devices. Callers must synchronize access. */
ColiNpuStatus coli_npu_registry_init(ColiNpuRegistry *, const ColiNpuAdapter *const *, size_t);
ColiNpuStatus coli_npu_registry_probe(ColiNpuRegistry *, int refresh);
/* Registration order is priority; within an adapter use vendor/device ID
 * and fingerprint order. A candidate is not an operation placement decision. */
const ColiNpuRegistryDevice *coli_npu_registry_candidate(const ColiNpuRegistry *);

#endif
