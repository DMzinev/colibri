# Universal NPU layer specification

## Context

The feature branch inventories Windows compute accelerators in `c/setup_hw.py`
and exposes it in `c/doctor.py` and `c/mcp_server.py`. This is inventory, not
proof of NPU readiness. The separate `c/tools/qwen_npu_pilot.py` measures a
single Qwen projection on OpenVINO; it is not an engine adapter. The existing
`c/backend_xdna.c` lane is an independently opt-in AMD XDNA2 GLM path, with
qualified artifacts and BF16 computation. It is not Intel support.

The intended system discovers devices, matches qualified operations, schedules
profitable work, falls back safely, and adapts using local measurements. It is
not a second inference engine. Device and model coverage are incremental.

## Functional requirements

| ID | Requirement |
|---|---|
| FR-1 | Probe registered adapters and report vendor, device, architecture, driver, runtime, memory budget and health where verified; report unknown explicitly. |
| FR-2 | Handle absent drivers, unsupported OS and multiple devices with deterministic selection and failure isolation. |
| FR-3 | Match semantic operation, dtypes, shapes, alignment, layout, attributes and static/dynamic constraints to qualified capabilities. |
| FR-4 | Apply explicit per-target-dtype precision consent; record any approved change. Strict mode also requires the defined arithmetic and correctness qualification, not only equal dtype labels. |
| FR-5 | Estimate transfer in, amortized compile, execution and transfer out against the existing CPU/GPU route, considering concurrent resource contention. |
| FR-6 | Support asynchronous dispatch of independent work without exposing unfinished output. |
| FR-7 | On rejection or execution failure, preserve inputs and recompute on the existing path; provide a structured reason. |
| FR-8 | Suppress repeated failures by device, driver, runtime and full operation signature for the session after a configurable threshold. |
| FR-9 | Record compile, transfer, execution and failure measurements by device fingerprint, qualified operation, shape bucket and dtype. |
| FR-10 | Persist bounded, local calibration keyed by device, driver and runtime versions; refine scheduling with measured data. |

The proposed default precision policy is `STRICT`; `ALLOW_FP16`, `ALLOW_INT8`
and a custom list grant explicit target-dtype permissions. Matching a dtype is
necessary but insufficient: qualification must also address accumulation,
rounding, quantization and model-level correctness.

An execution provenance summary records the actual device and adapter, each
offloaded or rejected operation and reason, requested and executed dtypes,
and measured baseline deltas when available. The disabled default must not
change existing command output; expose summaries through an explicit
diagnostic/reporting interface.

## Acceptance criteria

* **AC-1:** With no NPU or runtime, detection completes in under 200 ms and
  model execution stays on the existing path without user-facing errors.
  Measure cold and warm discovery separately on supported systems. The current
  Windows CIM subprocess is bounded at 20 seconds, so this is a target, not a
  verified baseline; unknown or pending discovery must not block inference.
* **AC-2:** An FP32 operation requiring FP16 is rejected under `STRICT`, uses
  the existing path and records `PRECISION_DENIED`.
* **AC-3:** With FP16 permission, a qualified and scheduled operation executes
  on the NPU and reports FP32 requested, FP16 executed and the adapter. Consent
  does not override capability, correctness, health or profitability checks.
* **AC-4:** On a simulated execution fault, staged output is discarded, the
  existing path completes the operation, and repeated failures trip the
  configured signature-specific breaker. Prove native crash/hang isolation
  separately; OS-wide failures cannot be promised recoverable.
* **AC-5:** After `K` valid comparable measurements show NPU cost exceeding the
  baseline, subsequent matching operations return to the existing path.

## Out of scope for v1

Whole-graph heterogeneous fusion, custom kernels for every vendor, multi-host
scheduling, and claims that all models or NPUs are supported.
