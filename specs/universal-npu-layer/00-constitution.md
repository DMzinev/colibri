# Universal NPU layer constitution

1. **CPU/GPU baseline:** The current engine owns model semantics, routing,
   weights and fallback. With the new layer disabled, behavior and output are
   unchanged. Preserve the existing separately opt-in AMD `--xdna` behavior.
2. **Precision consent:** Never silently downcast or quantize. Any reduced
   precision requires explicit permission for the actual target dtype and must
   be recorded in execution provenance. Equal dtype alone does not establish
   equivalent arithmetic or numerical qualification.
3. **Vendor isolation:** Core matching and scheduling depend only on a common
   interface; vendor SDKs and runtime-specific imports stay inside adapters.
4. **Fail closed:** Unsupported or unqualified work, unavailable runtimes,
   timeouts, resets, allocation and execution failures must not commit partial
   output. Recompute using the pre-existing CPU/GPU route and report the reason.
   Native crashes and hangs require an isolation boundary to meet this goal;
   in-process error handling alone cannot guarantee survival of driver faults.
5. **Hardware-free CI:** Core decisions and failure paths must be testable with
   deterministic mock adapters; real device qualification is a separate gate.
6. **Incremental compatibility:** Qualify a semantic operation, dtypes, layout,
   shape constraints and target device, not a whole model by association.
7. **Privacy and resources:** Measurements stay local by default, contain no
   model inputs or weights, use bounded resources and have an explicit lifetime.
   No silent downloads, driver changes or production configuration changes.
