#include "registry.h"
#include <string.h>

static int copy_text(const char *source, char *buffer, const char **out, int required) {
    *out = NULL;
    if (!source) return !required;
    size_t n = 0;
    while (n < COLI_NPU_REGISTRY_TEXT_CAP && source[n]) n++;
    if (n == COLI_NPU_REGISTRY_TEXT_CAP || (required && !n)) return 0;
    memcpy(buffer, source, n + 1);
    *out = buffer;
    return 1;
}

static int copy_device(ColiNpuRegistryDevice *dst, const ColiNpuDeviceInfo *src,
                       const ColiNpuAdapter *adapter, size_t adapter_index, size_t device_index) {
    memset(dst, 0, sizeof *dst);
    if (src->health != COLI_NPU_HEALTH_UNKNOWN && src->health != COLI_NPU_HEALTHY &&
        src->health != COLI_NPU_UNHEALTHY) return 0;
    dst->adapter = adapter;
    dst->adapter_index = adapter_index;
    dst->device_index = device_index;
    dst->info.health = src->health;
    dst->info.memory_bytes = src->memory_bytes;
    dst->info.memory_known = src->memory_known;
    return copy_text(src->vendor,          dst->text[0], &dst->info.vendor, 1) &&
           copy_text(src->device_id,       dst->text[1], &dst->info.device_id, 1) &&
           copy_text(src->architecture,    dst->text[2], &dst->info.architecture, 0) &&
           copy_text(src->driver_version,  dst->text[3], &dst->info.driver_version, 0) &&
           copy_text(src->runtime_name,    dst->text[4], &dst->info.runtime_name, 0) &&
           copy_text(src->runtime_version, dst->text[5], &dst->info.runtime_version, 0) &&
           copy_text(src->fingerprint,     dst->text[6], &dst->info.fingerprint, 0);
}

ColiNpuStatus coli_npu_registry_init(ColiNpuRegistry *r, const ColiNpuAdapter *const *adapters,
                                     size_t count) {
    if (!r || count > COLI_NPU_REGISTRY_MAX_ADAPTERS || (count && !adapters))
        return COLI_NPU_INVALID;
    memset(r, 0, sizeof *r);
    r->adapter_count = count;
    for (size_t i = 0; i < count; i++) r->adapters[i] = adapters[i];
    return COLI_NPU_OK;
}

ColiNpuStatus coli_npu_registry_probe(ColiNpuRegistry *r, int refresh) {
    if (!r) return COLI_NPU_INVALID;
    if (r->probed && !refresh) return r->result;
    r->device_count = 0;
    r->result = COLI_NPU_OK;
    for (size_t i = 0; i < r->adapter_count; i++) {
        const ColiNpuAdapter *a = r->adapters[i];
        ColiNpuStatus status = COLI_NPU_INVALID;
        size_t count = 0, start = r->device_count;
        ColiNpuDeviceInfo found[COLI_NPU_REGISTRY_MAX_DEVICES] = {{0}};
        size_t capacity = COLI_NPU_REGISTRY_MAX_DEVICES - start;
        if (a && a->struct_size >= sizeof *a &&
            a->contract_version == COLI_NPU_ADAPTER_CONTRACT_VERSION && a->detect) {
            status = a->detect(a->context, found, capacity, &count);
            if (status == COLI_NPU_OK && count > capacity) status = COLI_NPU_INVALID;
            if (status == COLI_NPU_OK) {
                for (size_t j = 0; j < count; j++) {
                    if (!copy_device(&r->devices[r->device_count], &found[j], a, i, j)) {
                        status = COLI_NPU_INVALID;
                        break;
                    }
                    r->device_count++;
                }
            }
        }
        if (status != COLI_NPU_OK) {
            r->device_count = start;
            r->result = COLI_NPU_PARTIAL;
        }
        r->adapter_status[i] = status;
    }
    r->probed = 1;
    return r->result;
}

static int text_order(const char *a, const char *b) {
    return strcmp(a ? a : "", b ? b : "");
}

const ColiNpuRegistryDevice *coli_npu_registry_candidate(const ColiNpuRegistry *r) {
    if (!r || !r->probed) return NULL;
    const ColiNpuRegistryDevice *best = NULL;
    for (size_t i = 0; i < r->device_count; i++) {
        const ColiNpuRegistryDevice *d = &r->devices[i];
        if (d->info.health != COLI_NPU_HEALTHY) continue;
        if (!best || d->adapter_index < best->adapter_index ||
            (d->adapter_index == best->adapter_index &&
             (text_order(d->info.vendor, best->info.vendor) < 0 ||
              (text_order(d->info.vendor, best->info.vendor) == 0 &&
               (text_order(d->info.device_id, best->info.device_id) < 0 ||
                (text_order(d->info.device_id, best->info.device_id) == 0 &&
                 text_order(d->info.fingerprint, best->info.fingerprint) < 0))))))
            best = d;
    }
    return best;
}
