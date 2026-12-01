## Universal NPU layer

Before changing `c/npu/`, read `specs/universal-npu-layer/00-constitution.md`
and `01-spec.md`. Keep vendor SDKs inside their adapter modules. Never silently
reduce precision; enforce explicit policy and record approved changes. Preserve
the existing fallback path and add hardware-free tests for NPU changes.
