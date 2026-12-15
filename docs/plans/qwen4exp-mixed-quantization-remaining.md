# Qwen4exp mixed-quantization remaining plan

Status: working plan for the work after commit `3a71b05` on branch
`model/qwen4exp`. The completed baseline is recorded in
[the GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md):
external PLE shard loading, IQ2_XS/IQ1_M support, mixed expert gate/down route
selection, IQ2_XS flat descriptor scheduling, and the wide F16 dense route for
Q4_K/Q5_K/Q6_K/IQ4_XS with the fused SSM convolution epilogue.

## 1. Unified quantization traits and data-driven route policy

Goal: make adding a quantization a data change instead of scattered dtype
branches in planners and kernel launchers.

- Introduce one shared Go/HIP quantization descriptor: block layout, decode
  kind/codebook, int8-digit eligibility, F16-decode eligibility, alignment
  requirements, and minimum K/N constraints.
- Replace dtype switches in `engine/gpu/plan_qwen4exp_prefill*.go`,
  `backend/hip/dispatch.go`, and `backend/hip/bridge/bridge_*.cpp` with route
  candidates derived from those descriptors.
- Convert the measured shape/dtype cells in
  `backend/hip/bridge/mmq_policy.cpp` and `qwen4DenseF16ShapeEligible` into a
  route table keyed by `(device, op class, dtype, shape bucket, rows bucket)`,
  with a portable cost-model fallback and explicit fallback reporting.
- Keep numerical classes attached to each route (tier-1 parity vs fast diverse
  criteria) so per-tensor fast routes stay explicit.
- Acceptance: existing Go/native route tests and the Qwen4/Qwen3.5 selectors
  match the previous behavior bit-for-bit at the plan level; a table-driven test
  asserts every supported `(dtype, operator class)` has at least one candidate
  route.

## 2. Expert kernel coverage and tune tables

- Extend the F16 WMMA grouped expert route (`kernels/hip/moe/moe_f16.hip`) to
  the IQ codebooks if measurement beats the current int8 WMMA route on GSQ
  expert shapes; otherwise record the rejection in the GSQ report.
- Optimize the `IQ1_M` FP32 grouped layer (one trunk layer of GSQ costs about
  9.8 ms at 512 rows): hoist per-block scale decoding, or add a measured typed
  path, and check whether the typed grouped-WS form wins there.
- Re-sweep the assignment-tile table per codebook family on the GSQ geometry
  (256 experts, top-8, hidden 2048, FFN 512) instead of inheriting the
  qwen3.6/Qwen4 UD table; update `moeAssignmentTile` and `qwen4MoEPrefillTile`
  only with recorded measurements.
- Acceptance: native IQ MoE correctness/tile-invariance tests cover every
  instantiated codebook, and the GSQ attribution shows the measured delta.

## 3. Remaining dense and decode fusions

- Add a paired narrow projection for BF16 and K-quant `ssm_beta`/`ssm_alpha`
  (prefill and decode). The current fast prefill runs two separate 2048->32
  projections; reuse the paired matvec/GEMM family or add a measured variant.
- Cover hyper-connection fusion on the non-Q8_0 outlier layer (GSQ has one
  Q4_K down/inject layer) so mixed checkpoints do not drop the whole fused HC
  path; verify whether the fused route is measured faster or should stay split.
- Generalize the shared-expert SwiGLU gate/up pair beyond Q8_0/BF16 where the
  mixed checkpoint's shared expert dtype requires it.
- Verify decode streaming routes for every mixed dense dtype and evaluate
  paired beta/alpha on decode without changing the tier-1 exact-output
  contract (gate any numerical route change behind the fast-route option).
- Acceptance: fast-vs-exact greedy smoke and native operator tests pass; each
  fusion has a measured attribution cell and documented fallback.

## 4. Optional load-time re-encode fallback

- For future codebook dtypes without a fast direct kernel, add an opt-in
  load-time re-encode path to a GEMM-friendly quantized layout (blocked int8
  or Q8_0 with group scales), keeping decode on the original packed weights.
- Account for the extra device memory in admission and the model report; keep
  original weights available when the option is off.
- Acceptance: a new dtype can use a fast prefill route without a bespoke
  prefill kernel, with correctness and memory-cost tests.

## 5. Correctness gates and benchmark completion

- Add an opt-in real-model GSQ test using `YUUKA_TEST_QWEN4_MODEL` +
  `YUUKA_TEST_QWEN4_SHARD` for GPU-vs-CPU logits at small row counts and a
  multi-prompt greedy continuation comparison.
- Run the fast-route diverse-criteria gate on the GSQ checkpoint across
  multiple prompt lengths (logit cosine, top-10 overlap, greedy continuation,
  teacher-forced PPL drift), and compare against llama.cpp if a shard-aware
  reference build is available.
- Complete the benchmark matrix: 256-token decode, 32768-token prompts where
  supported, serving/concurrency, graph replay, KV-format variants, and MTP;
  record power/thermal/clock state and pin the environment for a re-measurement.
- Update [docs/kernels.md](../kernels.md), [docs/gguf.md](../gguf.md),
  [docs/testing.md](../testing.md), and the GSQ report in the same change as
  each route/default update.

## Suggested order

1. Traits/descriptor and route-candidate plumbing (behavior-preserving).
2. Paired beta/alpha and HC outlier fusion (localized, measurable).
3. Expert route sweep and IQ1_M optimization.
4. Real-model GSQ gates and full benchmark matrix.
5. Load-time re-encode fallback only when a concrete checkpoint needs it.
