# Phased implementation tasks

Each phase is a reviewable change; do not mark a hardware or full-suite gate
complete using mocks alone.

## Phase 0: baseline and contracts

- [x] T0.1 Audit inventory, Intel pilot and C engine integration hooks.
- [x] T0.2 Define common C data types and an internal adapter contract.
- [x] T0.3 Add a configurable fault/latency mock and hardware-free tests.

The Phase 0 contract is not connected to inference. The Windows DeepSeek V4
CPU test harness now links and runs separately from the real-GPU test path.
The native suite passed on the current toolchain. The full suite remains
incomplete: Python tests exposed Windows path and symlink-privilege failures;
the full-run environment also affected UTF-8 and OpenMP-related tests.

## Phase 1: discovery

- [x] T1.1 Add a registry, deterministic multi-device selection and cached probes.
- [ ] T1.2 Integrate inventory without breaking existing doctor/MCP outputs;
  expose structured NPU information through the existing CLI conventions.
- [ ] T1.3 Test absent hardware, multiple devices, missing runtime and probe
  failures; measure cold and warm AC-1 timing.

The internal registry has no production adapters and is not connected to the
Python inventory or inference. `coli npu info --json` exposes the existing
inventory and explicitly reports this separation. Mock discovery tests cover
absent devices, priority, probe failures, cache/refresh, malformed metadata and
capacity limits. The no-NPU timing criterion remains unverified: on the Intel
AI Boost machine, three successive Windows inventory probes took 841, 720 and
809 ms; those calls were not cached and did not measure a no-NPU machine.
Native adapter probing is synchronous and is not isolated against driver
crashes or hangs; it must not be put on the inference path.

## Phase 2: matching and precision

- [x] T2.1 Match operation signatures against qualified capabilities.
- [ ] T2.2 Enforce strict default precision and explicit target-dtype consent;
  generate provenance without changing default output.
- [ ] T2.3 Test denied and permitted paths and exact provenance fields.

The matcher and precision gate are tested with mock capabilities, including
mixed tensor dtypes, alignment, dynamic shapes, and exact-capability priority.
The experimental executor reports per-operation mock outcomes and dtypes, but
is not connected to inference or a run-level report. AC-3 remains open until a
qualified real adapter demonstrates device execution and provenance.

## Phase 3: Intel and fallback

- [ ] T3.1 Implement an optional Intel adapter informed by the pilot; the
  standalone Python experiment is not itself a production adapter.
- [ ] T3.2 Implement staged output, isolation, fallback and circuit breaker.
- [ ] T3.3 Test fault paths and numerical behavior; qualify real Intel hardware.

An experimental synchronous executor now stages buffers, invokes an existing
path callback on ordinary adapter failures, and applies a bounded session
circuit breaker. Mock tests cover partial writes, changed descriptors, missing
runtime, resource limits and fallback failure. This does not isolate a native
crash or hang, implement the Intel adapter, or integrate the engine fallback.

## Phase 4: scheduling and concurrency

- [ ] T4.1 Add conservative cost-based placement behind explicit enablement.
- [ ] T4.2 Dispatch independent NPU work asynchronously with bounded resources.
- [ ] T4.3 Test concurrency and unprofitable-placement fallback.

The experimental cost gate uses caller-provided baselines and adapter
estimates; mock tests exercise unknown costs, the safety margin and compile
amortization. It is not adaptive or asynchronous and has no inference hook.

## Phase 5: telemetry and adaptation

- [ ] T5.1 Record compile, transfer, execution and failure measurements.
- [ ] T5.2 Add bounded, atomic local calibration and version invalidation.
- [ ] T5.3 Test EWMA placement and AC-5 using reproducible mock observations.

## Phase 6: AMD and additional vendors

- [ ] T6.1 Integrate existing AMD XDNA capabilities without changing `--xdna`
  defaults, artifacts, explicit precision consent or fallback.
- [ ] T6.2 Run shared adapter tests and qualify physical AMD hardware.
- [ ] T6.3 Write `docs/npu-adapters.md` for incremental adapter qualification.

Before upstream PRs, refresh `upstream/dev`, run the available full build and
test suite, report blockers, and include exact real-hardware benchmarks. Do
not claim a vendor, model or performance result without corresponding evidence.
