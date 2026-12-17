# Qwen4exp MTP decode performance plan

Status: working plan for reducing the `qwen4exp` MTP speculative decode gap on
`gfx1151` while keeping greedy token equivalence and the existing correctness
gates. The current single-request numbers and protocol are recorded in
[the GSQ-RCO benchmark](../benchmarks/qwen4_35b_a3b_gsq_rco_iq3_xxs.md) and
[the Qwen4-35B-A3B benchmark](../benchmarks/qwen4_35b_a3b.md).

Implementation status (2026-12-17): all work packages are implemented and
measured. Work package 3.1 adds the small-batch packed-span verify routes, the
selected-expert MoE route, and the multi-row pair fusion. The packed-span
multi-row single route keeps its two-to-five-row window, while the pair route
covers verify rows 2..16: rows 2..5 use the packed-span pair kernel and rows
6..16 use a multi-row streaming pair tile that mirrors `lm_head_kernel`'s
shared staging and per-channel accumulation order, so the pair stays bitwise
equal to the separate `AddLMHeadAt` submissions. The planner keeps the
shared-expert SwiGLU pair and beta/alpha pair for every verify row block. Work
package 3.2 adds the batched
K/V-only rebuild, device checkpoints, and device draft token chaining;
`EnableGraph` additionally captures the qwen4exp draft step and replays it
through the device token slot and the ABI 36 `DYNAMIC_ADVANCE` position update,
with fallback to the plain draft plans. The post-cycle draft state now matches
a fresh prompt replay (the pending hidden row is the target row before the last
emitted token, and the next draft position is `base.pos + len(emit) - 1`),
which `TestQwen4MTPCycleStateMatchesCPU` pins. Work package 3.3's adaptive
controller uses measured cycle wall time/emitted tokens for long-context
depth-2 probes, and aligned F16 selection shares staged keys across strips of
two or more rows; the packed four-query QSA attention tile remains the maximum
query packing because a wider workgroup exceeds the measured 198 VGPR /
30,152 B LDS budget. Work package 3.4 wires the loop into the engine and adds
an opt-in per-request serving contract (`MTPSequence`/`MTPBackend`,
`Request.MTP`, a per-session checkpoint/draft-state byte budget, and the
`yuuka-server --mtp-draft`/`--mtp-checkpoint-mb` flags). MTP serving requests
now reuse prefix-cache entries that carry the MTP prompt snapshot: the manager
copies the last cached block before writing the draft KV row at position-1,
exact prompt hits resume decode from the cached anchor, partial prefix hits
resume the draft boundary and prefill only the suffix, and plain-only snapshots
make the MTP lookup miss and prefill fresh. Plain requests can still restore
the embedded YQ4S state from an MTP entry and ignore its draft sidecar. Work
package 3.5 records the route attribution, A/B measurements, and rejected
experiments in the GSQ-RCO benchmark document. MTP serving keeps one
verification band per scheduler decode opportunity so stop/cancellation
handling and other sequences interleave per band; the scheduler loop immediately
offers the next decode opportunity.

## 1. Measured baseline and attribution

Diagnostic run on 2026-12-17 at commit `7d5b90d` with the mixed-quantization
checkpoint `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` plus the
`Qwen4-35B-A3B-ngram-Q8_0.gguf` PLE shard, prompt 128 tokens, 16 generated
tokens, MTP depth 4, production fast prefill route, and 16/16 drafts accepted.
The diagnostic uses the existing `YUUKA_QWEN4_MTP_PROFILE=1` hook in
`engine/gpu/qwen4_mtp.go`; these are attribution timings, not release results.

Per four-token MTP cycle (about 63.5 ms total):

| Phase | Time per cycle | Share |
| --- | ---: | ---: |
| Target verify (40 layers, 4 rows) | 48.7 ms | 76.7% |
| Draft (4 serial steps) | 11.6 ms | 18.3% |
| Draft KV rebuild (4 emitted rows) | 2.9 ms | 4.6% |
| Target checkpoint snapshot | 0.3 ms | 0.4% |

Verify opcode buckets (the profile groups by opcode, so `lm_head` includes
wide projections routed through `AddLMHeadAt` as well as the output head):

| Operation bucket | Time per verify | Share |
| --- | ---: | ---: |
| `gemv` | 14.3 ms | 28.2% |
| `lm_head` | 12.6 ms | 24.7% |
| `moe_down` | 9.5 ms | 18.7% |
| `moe_gate_up` | 7.0 ms | 13.7% |
| `recurrent_chunk` | 1.2 ms | 2.4% |
| `qsa_attention` | 1.1 ms | 2.2% |
| `moe_route` | 0.9 ms | 1.7% |
| `hc_norm` | 0.8 ms | 1.6% |

For comparison, one single-token decode step at prompt context 128 attributes
about 16.3 ms to dense/projection/HC/output-head work and about 4.5 ms to
routed MoE including routing and the shared expert. Four verify rows therefore
cost about 1.65x the single-token dense work and about 3.9x the single-token
MoE work. The routed-expert four-row union ratio is 0.628
(`BenchmarkRealQwen4MoEVerifyUnion`), so the unique expert count per layer is
about 20 against 8 for one token, a 2.5x weight-traffic floor before kernel
efficiency.

Reproduction:

```bash
MODEL="$HOME/llm/models/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE="$HOME/llm/models/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-ngram-Q8_0.gguf"
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_MTP_PROMPT=128 YUUKA_QWEN4_MTP_DECODE=16 \
YUUKA_QWEN4_MTP_DRAFT=4 YUUKA_QWEN4_MTP_PROFILE=1 \
  go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4GPUMTP \
    -benchtime=1x -v ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
  go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4MoEVerifyUnion \
    -benchtime=1x -v ./engine/gpu
```

## 2. Root causes

### 2.1 Verify rows fall between the optimized single-row and fast-prefill paths

The single-token decode path uses the remapped `gemv_row` family, paired
projections, fused hyper-connection decode ops, and selected-expert MoE kernels.
The fast prefill route requires at least `qwen4FastPrefillMinRows` (128) rows
(`engine/gpu/plan_qwen4exp_prefill.go`). MTP verify runs two to four rows, so it
takes neither path:

- `fastPrefill(rows)` is false, disabling the wide F16 dense route, the fused
  hyper-connection norm/read-mix, the fused reduce/combine pass, the fused SSM
  convolution epilogue, paired `ssm_beta`/`ssm_alpha`, and the shared-expert
  SwiGLU pair.
- `addQwen4PrefillMoE` forces `MoEPrefillF32Grouped` whenever
  `mode == prefillAllLogits`, so speculative verification never reaches the
  F16/MMQ/typed grouped expert routes even at larger rows.
- Wide projections use the streaming multi-row path, but narrow projections,
  the router, hyper-connection projections, and several shared-expert
  projections fall through to `AddGemvBatchAt` and the scalar `weight_at`
  decode in `gemv_batch_kernel`, not the packed-span `gemv_row_multi` path.
- The `Options.MoEVerifySelected` A/B arm is slower than the grouped route in
  the measured depth-4 cell; switching the selector alone does not solve the
  small-batch expert cost.

Consequence: verify executes the conservative tier-1 arithmetic and an
unfused 40-layer plan for four rows. The arithmetic choice was deliberate to
keep all-row verification close to the exact greedy path; any new small-batch
route must be gated and validated rather than silently substituted.

### 2.2 Routed MoE verification cannot amortize disjoint experts

Four speculative rows select about 20 unique experts per layer on the measured
prompt instead of 8, so expert weight traffic is about 2.5x a single token even
with an ideal grouped union. The current grouped fallback then adds scalar
decode and unoptimized scheduling overhead on top of that floor. Improvements
must therefore target both the grouped union kernel and the underlying
selected-expert decode kernels for the checkpoint's IQ codebooks.

### 2.3 Draft, rebuild, and checkpoint work still crosses the host

- Each draft token runs the full draft block and full 248,320-row output head,
  waits on the event, and downloads a four-byte device argmax before the next
  token is submitted (`mtpStepDraftTokenLocked`). Four draft tokens mean four
  full serial draft steps and four host synchronizations per cycle.
- After each cycle, `mtpStepCopyLocked` runs the complete draft block once per
  emitted token even though only the key, value, and indexer-key writes are
  needed; each call waits on its event. The batched K/V-only MTP plan already
  exists for prefill (`plan_qwen4exp_mtp_prefill.go`) but is not used for
  decode rebuild.
- Draft `idxTail` checkpoint save/restore still downloads to and uploads from
  the host every cycle, while only the target checkpoint is device-resident.
- Partial acceptance restores the target checkpoint and replays the accepted
  prefix plus correction. The repetitive benchmark prompt hides most of this
  cost through near-100% acceptance; real prompts with lower acceptance pay a
  larger penalty.

### 2.4 Long-context verify attention grows with draft rows

The four-row `qsa_attention` step is about 5.7x the single-row step at short
context and grows with the visible sparse window. The recorded sweep already
shows MTP below plain decode at 2048 prompt tokens. Even after fixing
small-batch projections and MoE, long-context verification needs cross-row
sharing or a more responsive depth policy.

### 2.5 Production serving does not use the MTP loop yet

`MTPDecode` and `MTPDecodeTimed` are session/benchmark APIs. The engine
speculative path still uses prompt-lookup n-gram drafts with generic host
snapshots, and the server does not schedule MTP drafts. If the comparison is
server throughput or concurrency, wiring MTP into the runtime and scheduler is
a separate prerequisite from kernel tuning.

## 3. Work packages

### 3.1 Small-batch verify kernel path (P0)

Goal: make a two-to-five-row verify run close to one-token bandwidth instead
of falling back to generic batched GEMV and scalar grouped MoE.

- Extend the packed-span multi-row decode kernel (`gemv_row_multi`) or an
  equivalent to every projection class used by small-batch verify: attention
  and recurrent projections, hyper-connection projections, shared experts, the
  router, and paired narrow projections. Keep the single-row and tier-1
  arithmetic contracts explicit.
- Add a dedicated verify route selector for rows 2..`maxSpecDraft` so MTP does
  not depend on the `rows >= 128` fast-prefill gate. Gate numerical classes per
  op family and keep `Options` A/B switches for each changed route.
- Re-enable eligible fusions for the verify row block with measured A/B cells:
  paired beta/alpha, hyper-connection norm/read-mix, fused reduce/combine, SSM
  convolution epilogue, and shared-expert SwiGLU pair. Do not enable a fusion
  unless its greedy token equivalence and existing native tests pass.
- Optimize grouped MoE verification over the union counts. Evaluate typed
  grouped-WS, int8 MMQ, and F16 routes against the current F32 grouped path at
  rows 2..16, including per-codebook IQ behavior. Optimize the selected-expert
  multi-row form as an alternative only if it beats the grouped union.
- Remove the `mode == prefillAllLogits` blanket exclusion from fast MoE only
  through an explicit numerically gated verify option; record the effect on
  logit agreement and greedy continuations.
- Verify the four-row output head and all wide projection shapes use the
  intended multi-row path and measure them separately from the opcode bucket in
  diagnostics.

Acceptance:

- A real-model MTP sweep at depth 2/3/4 records separate verify, draft, and
  rebuild times; four-row verify drops materially from the current baseline.
- Greedy outputs match the plain decode baseline across the real-model gate
  prompts; fast-vs-exact logits meet the documented criteria or record any
  unmet criterion explicitly.
- Native kernel tests cover every new small-row route and any changed fused
  operator.

### 3.2 Draft and rebuild orchestration (P1)

- Reuse the batched K/V-only plan idea for decode rebuild: after verification,
  build or copy only key, value, and indexer-key writes for the emitted rows,
  preferably in one batched submission without per-row host waits.
- Keep the draft indexer-tail checkpoint on device. Replace the host download
  and upload in `saveMTPCheckpointLocked` / `restoreMTPCheckpointLocked` with
  device copies ordered on the model stream.
- Keep draft token selection and the next draft input on device where the ABI
  permits it: define a device token buffer for embedding and argmax, or capture
  a fixed-depth draft plan in a HIP Graph. At minimum remove the host argmax
  round trip and event wait from the draft loop.
- Measure draft LM-head cost separately from the draft block; optimize the
  single-row Q6_K multi-step path if the output head dominates the draft phase.
- Validate rollback on partial acceptance and ensure the emitted token sequence
  remains identical to plain greedy decoding.

### 3.3 Long-context and adaptive depth (P1/P2)

- Re-benchmark the depth sweep at contexts 128, 512, 2048, and 8192.
- Quantify QSA selection and attention cost per verify row, and evaluate
  sharing selected KV blocks or a packed query tile across draft rows.
- Improve the adaptive depth controller to account for context length,
  verify-row attention cost, and per-sequence acceptance history rather than
  relying only on a short/long context prior.
- Record both pure decode throughput and acceptance ratios on diverse prompts,
  not only repetitive prompts with near-100% acceptance.

### 3.4 Engine and server integration (P2)

- Wire the device-resident MTP loop into the engine runtime instead of the
  n-gram lookup draft path for `qwen4exp`, while retaining an explicit fallback
  for runtimes without an MTP block.
- Decide whether `yuuka-server` supports speculative MTP per request, what the
  cancellation/rollback contract is, and how continuous scheduling interacts
  with per-session checkpoints and draft KV state.
- Add regression tests for cancellation, partial acceptance, capacity limits,
  and state cleanup in the serving path.

### 3.5 Diagnostics and benchmark record (all phases)

- Split MTP verify attribution by opcode, route, shape, and row count so the
  `gemv` and `lm_head` buckets cannot hide individual projection costs.
- Add draft and rebuild opcode timing next to the existing cycle profile.
- Record the environment, model hashes, acceptance counts, clocks/power state,
  and repetition protocol in the benchmark document for every accepted route
  change.

## 4. Suggested order

1. Split verify diagnostics by route and shape; pin the current route table in
   tests.
2. Implement and measure the small-batch packed-span matvec path across all
   projection classes.
3. Re-enable and gate the small-batch fusions one at a time.
4. Optimize grouped MoE verification for the measured union ratios and expert
   dtypes.
5. Add batched K/V-only rebuild and device-resident draft checkpoints/token
   chaining.
6. Re-run long-context depth sweeps and tune the adaptive policy.
7. Integrate the MTP loop into the engine and server paths, then rerun the full
   correctness and benchmark gates.

## 5. Acceptance criteria

- `go test ./...`, `go test -race ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go build ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
- `ctest --test-dir build --output-on-failure` passes, including new native
  cases for every changed small-row kernel and fusion.
- Real-model MTP greedy output is token-identical to plain greedy decode across
  the documented prompts and partial-acceptance cases.
- The MTP prefill remains free of per-token host round trips and does not
  regress beyond the recorded 5-6% overhead.
- An MTP depth 4 cell at prompt 128 shows a clear improvement in verify time
  and decode throughput over the current record, with all changed routes and
  measured deltas recorded in the benchmark document.
- No change introduces a silent numerical fallback, a hidden synchronization in
  the hot path, or a GPU host-pointer lifetime violation.

## 6. Open questions and risks

- Fast small-batch verify arithmetic may move greedy tokens on near ties. The
  accept/reject verifier only guarantees speed, not token identity, so exposing
  a faster verify route changes the public greedy-continuation contract unless
  equivalence is proven or the route is documented as opt-in.
- The routed-expert union remains at least about 2.5x the single-token weight
  traffic at depth 4; target speedups must not assume dense-like amortization
  for MoE.
- HIP Graph capture of variable-depth draft chains is resolved for the qwen4exp
  draft step: the captured graph reads the token and position from device slots,
  and `DYNAMIC_ADVANCE` increments the position per replay so any draft depth can
  be chained without host scalar arguments. A whole-chain fixed-depth graph was
  not needed because the per-step graph replay already removes the host round
  trips and measured within noise of the direct chain.
- Per-session MTP checkpoints grow with recurrent state and draft KV. Serving
  admission now budgets the checkpoint and draft-state bytes through
  `MTPBackend.MTPSessionBytes` and `Options.MTPCheckpointBudgetBytes`. An MTP
  prompt snapshot wraps the YQ4S state with the draft position, last prompt
  token, and two pending target hidden rows, adding a small fixed sidecar to an
  MTP-created prefix entry. MTP requests reuse only entries whose sidecar is
  present (`MTPBackend.MTPPrefixReady`), copy the last cached block so the draft
  KV row at position-1 stays private, and resume exact or suffix prompts; an
  entry last written by a plain request has no draft state and causes an MTP
  miss/fresh prefill. Plain requests restore the embedded YQ4S state from an MTP
  entry and ignore the draft fields.
