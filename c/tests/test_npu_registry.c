#include "../npu/registry.h"
#include "npu_mock.h"
#include <stdio.h>
#include <string.h>

static int failures;
static void check(int ok, const char *name) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", name); failures++; }
}

typedef struct {
    ColiNpuDeviceInfo devices[COLI_NPU_REGISTRY_MAX_DEVICES];
    size_t count;
    unsigned calls;
    int lie_about_count;
} MultiMock;

static ColiNpuStatus detect_many(void *context, ColiNpuDeviceInfo *devices,
                                 size_t capacity, size_t *count) {
    MultiMock *mock = context;
    mock->calls++;
    *count = mock->count;
    if (mock->lie_about_count) { *count = capacity + 1; return COLI_NPU_OK; }
    if (mock->count > capacity) return COLI_NPU_INVALID;
    for (size_t i = 0; i < mock->count; i++) devices[i] = mock->devices[i];
    return COLI_NPU_OK;
}

int main(void) {
    ColiNpuRegistry registry;
    ColiNpuMock mock;
    ColiNpuAdapter single, multi_adapter;
    MultiMock multi = {0};
    coli_npu_mock_init(&mock, &single);
    multi_adapter = single;
    multi_adapter.context = &multi;
    multi_adapter.detect = detect_many;
    const ColiNpuAdapter *adapters[] = {&multi_adapter, &single};
    check(coli_npu_registry_init(NULL, adapters, 2) == COLI_NPU_INVALID &&
          coli_npu_registry_init(&registry, NULL, 1) == COLI_NPU_INVALID &&
          coli_npu_registry_init(&registry, adapters, COLI_NPU_REGISTRY_MAX_ADAPTERS + 1) == COLI_NPU_INVALID,
          "invalid registry initialization");
    check(coli_npu_registry_init(&registry, NULL, 0) == COLI_NPU_OK &&
          coli_npu_registry_probe(&registry, 0) == COLI_NPU_OK &&
          !coli_npu_registry_candidate(&registry), "empty registry");

    mock.present = 0;
    check(coli_npu_registry_init(&registry, adapters, 2) == COLI_NPU_OK &&
          !coli_npu_registry_candidate(&registry) &&
          coli_npu_registry_probe(&registry, 0) == COLI_NPU_OK &&
          registry.device_count == 0 && !coli_npu_registry_candidate(&registry),
          "absent hardware");
    mock.present = 1;
    multi.devices[0] = mock.device; multi.devices[0].device_id = "z";
    multi.devices[1] = mock.device; multi.devices[1].device_id = "a";
    multi.count = 2;
    unsigned calls = multi.calls;
    check(coli_npu_registry_probe(&registry, 0) == COLI_NPU_OK &&
          multi.calls == calls && registry.device_count == 0, "cached absence");
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_OK &&
          registry.device_count == 3 && multi.calls == calls + 1, "refresh detects devices");
    const ColiNpuRegistryDevice *candidate = coli_npu_registry_candidate(&registry);
    check(candidate && candidate->adapter_index == 0 && candidate->device_index == 1 &&
          !strcmp(candidate->info.device_id, "a"), "priority and stable device identity");
    multi.devices[1].device_id = "changed";
    check(!strcmp(candidate->info.device_id, "a"), "snapshot owns metadata");
    multi.devices[0].health = COLI_NPU_HEALTH_UNKNOWN;
    multi.devices[1].health = COLI_NPU_UNHEALTHY;
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_OK &&
          coli_npu_registry_candidate(&registry)->adapter_index == 1,
          "unknown and unhealthy devices not candidates");

    mock.detect_result = COLI_NPU_UNAVAILABLE;
    multi.devices[0].health = COLI_NPU_HEALTHY;
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_PARTIAL &&
          registry.adapter_status[1] == COLI_NPU_UNAVAILABLE &&
          registry.device_count == 2 && coli_npu_registry_candidate(&registry),
          "missing runtime reports error and retains independent devices");
    mock.detect_result = COLI_NPU_RUNTIME_ERROR;
    check(coli_npu_registry_probe(&registry, 0) == COLI_NPU_PARTIAL &&
          registry.adapter_status[1] == COLI_NPU_UNAVAILABLE, "cached failure is retained");
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_PARTIAL &&
          registry.adapter_status[1] == COLI_NPU_RUNTIME_ERROR, "probe error after refresh");

    mock.detect_result = COLI_NPU_OK;
    multi_adapter.contract_version++;
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_PARTIAL &&
          registry.adapter_status[0] == COLI_NPU_INVALID && registry.device_count == 1,
          "invalid adapter version rejected");
    multi_adapter.contract_version--;
    multi_adapter.struct_size = 0;
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_PARTIAL &&
          registry.adapter_status[0] == COLI_NPU_INVALID, "invalid adapter size rejected");
    multi_adapter.struct_size = sizeof multi_adapter;
    multi.devices[1].device_id = NULL;
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_PARTIAL &&
          registry.adapter_status[0] == COLI_NPU_INVALID && registry.device_count == 1,
          "malformed adapter snapshot discarded");
    char oversized[COLI_NPU_REGISTRY_TEXT_CAP + 1];
    memset(oversized, 'x', sizeof oversized - 1); oversized[sizeof oversized - 1] = '\0';
    multi.devices[1].device_id = oversized;
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_PARTIAL &&
          registry.adapter_status[0] == COLI_NPU_INVALID && registry.device_count == 1,
          "oversized identity rejected");
    multi.lie_about_count = 1;
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_PARTIAL &&
          registry.adapter_status[0] == COLI_NPU_INVALID && registry.device_count == 1,
          "invalid returned count rejected");
    multi.lie_about_count = 0;
    multi.count = COLI_NPU_REGISTRY_MAX_DEVICES;
    for (size_t i = 0; i < multi.count; i++) multi.devices[i] = mock.device;
    check(coli_npu_registry_probe(&registry, 1) == COLI_NPU_PARTIAL &&
          registry.device_count == COLI_NPU_REGISTRY_MAX_DEVICES &&
          registry.adapter_status[1] == COLI_NPU_INVALID, "device capacity reported");
    if (failures) return 1;
    puts("NPU registry tests passed");
    return 0;
}
