# Architecture and verification plan

## Existing integration points

* `c/setup_hw.py:detect_compute_accelerators`, `c/doctor.py` and
  `c/mcp_server.py`: Windows inventory and diagnostics, not backend validation.
* `c/backend_xdna.c` and `c/backend_xdna.h`: lazy AMD helper binding,
  artifact qualification, prepared weights and fallback; preserve their
  existing public behavior and reduced-precision opt-in.
* `c/colibri.c`: GLM shared-expert gate/up has an explicit XDNA seam and
  declines inside OpenMP teams because its staging is process-wide.
* `c/qwen36.c:matmul_d` and its shared-expert callers: possible future Qwen
  seam. It has distinct quantized, float, GGUF, GPU and interleaved layouts;
  no operation is qualified solely because dimensions match.
* `c/tools/qwen_npu_pilot.py` and `c/tools/qwen_npu_cpu_reference.c`:
  isolated OpenVINO experiment and the real CPU kernel reference. They are
  not production dispatch and do not establish end-to-end gains.
* `c/Makefile`, `c/tools/run_tests.py` and `c/tests/`: native test rules feed
  `test-c`; Python `test_*.py` files are discovered by `test-python`.

## Boundaries

Use an engine-owned C contract under `c/npu/`; keep vendor runtime dependencies
in optional adapters and mocks under tests. Device presence, helper ABI,
runtime readiness, artifact validity, execution health and operation
qualification are distinct states. Unknown does not mean available.

Adapters detect devices, declare capabilities, estimate cost, prepare,
execute and release. Their inputs are borrowed under documented lifetimes;
the engine owns model weights, output publication, routing and fallback.
Capability identities include semantic operation and full tensor properties.
Avoid a stable external plugin ABI until ownership, error handling and
versioning have been exercised by real adapters.

The Phase 1 internal registry probes registered adapters only on explicit
request, caches both results and per-adapter errors, and preserves successful
adapters when another probe fails. Its fixed limits are eight adapters, 32
devices, and 127 bytes per metadata field; overflow or malformed identity is
reported rather than silently truncated. Registration order is priority and
healthy candidates within an adapter are ordered by vendor, device ID and
fingerprint. A candidate is not a qualified operation or a routing decision.
Registry and adapter storage must remain at stable addresses, callers must
synchronize access, and refresh invalidates borrowed registry results.
`coli npu info` currently reports the independent Python inventory only; no
real adapter is registered or connected to it.

The internal matcher checks semantic ID, exact attributes, every input and
output tensor's dtype, layout, concrete shape, dimension multiples and buffer
alignment guarantee, plus dynamic-shape support. Adapters must check actual
buffer alignment again before execution. NULL policy means strict. The matcher
only permits explicitly enumerated lower-precision conversions, and requires
consent for each distinct converted dtype; unknown conversions fail closed.
Equal-dtype strict matching also requires qualified exact arithmetic. When
several capabilities qualify, exact precision is preferred. A match decision
records the proposed compute and per-tensor dtypes, not an execution report:
the experimental executor reports actual placement and dtypes only after a
path completes.

The synchronous, disabled-by-default experimental executor accepts a
caller-supplied existing-path callback. It stages input and output buffers
within a caller-supplied limit, falls back on ordinary adapter errors, reports
the outcome, and maintains a bounded per-device/per-signature session breaker.
It snapshots a matched capability before further adapter calls. This executor
is currently used only by mock tests; no engine operation, production adapter,
or run-level provenance summary uses it.

The experimental cost gate requires a finite positive caller-supplied baseline
and known, nonnegative adapter costs for the selected capability. It compares
transfer plus execution plus amortized compile against the baseline with a 15%
margin; unknown or unprofitable costs use the existing path. Callers must set
expected reuse to one unless the adapter really reuses compiled work. These are
estimates, not measurements or a throughput guarantee.

`DeviceInfo`, `OpSignature`, `PrecisionPolicy`, `MatchDecision`,
`ScheduleDecision`, `FallbackReason` and `ExecutionReport` are shared concepts.
Calibration keys include device identity, driver, runtime, semantic operation,
attributes, shape bucket, layout and dtypes. Do not put prompts or weights in
provenance or telemetry.

## Scheduling and isolation

Start disabled. For explicit NPU enablement, only select qualified operations
with known comparable costs; a possible initial margin is 15%, subject to
measurement rather than a universal guarantee. Track compile separately from
steady-state cost, and use an EWMA such as alpha 0.2 only after sufficient
representative samples. Unknown costs use the existing route. Bound queues,
memory and concurrency; avoid starving expert streaming or decode.

Stage output until completion succeeds. A subprocess or equivalent isolation
boundary is required before claiming that a native runtime crash or hang
cannot terminate the engine. A timed-out worker must be stopped before fallback
and must not retain access to buffers that the fallback or later work uses.
The experimental session breaker defaults to three consecutive failures for
the full signature and device/runtime identity. It has 16 entries and rejects
new attempts when full. Persist calibration atomically,
invalidate it on fingerprint changes and bound its size.

## Verification

Run shared mock contract, capability, precision, fallback, circuit-breaker,
concurrency and calibration tests without NPU hardware. Use fault injection for
missing runtimes, incompatible helpers, bad artifacts, OOM, resets and hangs.
Compare actual device results with the existing engine reference using
predeclared tolerances and model-level correctness checks. Record numerical
differences rather than treating dispatch success as correctness.

Measure representative cold/warm runs on physical hardware with identical
models, prompts and runtime settings: first-token and total latency, tokens/s,
transfer/compile costs, CPU/GPU/NPU utilization and power where available.
Interleave baseline and candidate runs, record sample counts and uncertainty,
and preserve exact logs. Never infer end-to-end speedup from an isolated
projection. Keep CPU/GPU regression tests and the existing AMD tests intact.
