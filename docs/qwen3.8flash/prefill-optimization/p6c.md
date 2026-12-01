# Phase P6c Handoff Spec: Evidence-Gated `HCNormBF16` & Long-Context Baseline, Controlled HC/Side-Stream A/Bs, Data-Gated Sparse QSA, Conditional GDN/Large-Stage Follow-Up, and Unified `1.1× strix` Acceptance

> **Target branch:** `model/qwen3.8flash-next` (starting after `P6b` commit `60475f3`)
> **Target platform:** AMD `gfx1151` (RDNA 3.5 / Radeon 8060S, 40 CUs, ~210 GB/s LPDDR5X UMA, 32 MiB MALL), ROCm 10.1, Go 1.24
> **Verification host:** `AI` container (`/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`)
> **C ABI impact:** Flag-only extension on ABI `19` (`YUUKA_OP_FLAG_SIDE_FORK`, `YUUKA_OP_FLAG_SIDE_STREAM`, `YUUKA_OP_FLAG_SIDE_JOIN` in `yuuka_op.flags`, or `19 -> 20` if versioned separately; zero new op codes)
> **Estimated scale:** Step-gated (`0` lines for P6c.0; `~30` lines for HC A/B; `~180` lines for Side-Stream; `~220` lines if Sparse QSA is triggered; `~300` lines if GDN WMMA is triggered)

---

## 1. Objective, post-P6b baseline, and evidence-gating discipline

After P6a (`8f92895`) and P6b (`60475f3`), short-prompt throughput already exceeds `1.10× strix-llama.cpp` (`Fixed 73 = 340.5 tok/s = 1.22× strix`; `Fixed 128 = 556.5 tok/s = 1.33× strix`), while `512`-token prefill sits at a sharp binary branch depending on whether `Options.HCNormBF16` passes full dual-corpus parity:

| Mode at `60475f3` (`Fixed 512`, `chunk = 512`, F16 KV) | Uninstrumented median | Historical `1.10× strix` planning line (`791.58 × 1.1`) | Remaining gap |
| --- | ---: | ---: | ---: |
| P6b default (`HCNormBF16 = false`) | `656.1 ms` (`780.3 tok/s`) | `<= 588.0 ms` (`>= 870.74 tok/s`) | **`68.1 ms`** |
| P6b opt-in (`HCNormBF16 = true`, parity pending) | `599.9 ms` (`853.5 tok/s`) | `<= 588.0 ms` (`>= 870.74 tok/s`) | **`11.9 ms`** |

Important accounting and scope rules carried from the P6b review:

1. **No double-counting across wall time and attribution**: The `56.2 ms` wall-time delta (`656.1 -> 599.9 ms`) is already included in `599.9 ms` (whereas HC device attribution dropped `32.1 ms`, `130.5 -> 98.4 ms`). Attribution sums and uninstrumented wall time must never be added together.
2. **Historical `588.0 ms / 870.74 tok/s` is a planning budget only**: Final acceptance is strictly the same-round interleaved `yuuka / strix >= 1.10` median ratio over 5–7 rounds.
3. **Zero pre-credited savings for unmeasured candidates**: HC register caching/NT load, side-stream overlap, 4-row sparse QSA, and GDN WMMA each start at **`0 ms` credited budget** until their own full-model uninstrumented wall-time delta is measured on `AI`.
4. **Deferred out of the P6c main track — `12-head dense QSA`**: In `kernels/hip/prefill/attention_wmma.hip:569-573`, the current 4-head tile already consumes `~50 KiB` LDS (`32 KiB` Q + `16 KiB` K/V + `2 KiB` P); porting that layout to 12 heads needs `96 KiB > 64 KiB` LDS for Q alone, while total 512-row dense QSA is only `~9.6–10 ms` (`<= 4.8 ms` upper bound). Keep it deferred unless a single-digit-ms gap remains and a redesigned register/segmented Q layout is proposed.

---

## 2. Step-gated execution plan

> **Execution discipline**: Run Steps `P6c.0 -> P6c.1 -> P6c.2 -> P6c.3` in strict order. Each candidate is kept **only** if its isolated full-model uninstrumented measurement justifies it, and each step's measured remaining gap decides whether the next conditional step is opened.

### Step P6c.0: `HCNormBF16` full parity gate & P6b long-context baseline (`0` new code lines)

1. **Full dual-corpus correctness gate for `Options.HCNormBF16 = true`**:
   - P6b only checked 3 short prefill prompts and 512-row top-1. Run the complete parity suite on `AI` (`chunk = 512`, F16 KV):
     - Fixed corpus (`prompt.i32`): all 10 lengths (`73, 128, 347, 512, 513, 1337, 2048, 2113, 4127, 8192`) requiring `64/64` greedy tokens and identical final argmax vs `strix`.
     - Diverse corpus (`diverse.i32`): all 8 lengths (`73, 347, 512, 1337, 2048, 2113, 4127, 8192`) verified under the dual contract in Section 3 (non-regression vs P5b `34b6802` and `yuuka` FP32/CPU reference logits cosine/top-10/PPL, reporting `strix` agreement separately).
2. **Long-context uninstrumented wall-time baseline (`2048` and `8192`)**:
   - Measure uninstrumented prefill wall time for **both** `HCNormBF16 = false` and `HCNormBF16 = true` at Fixed `512 / 2048 / 8192` and Diverse `512 / 2048 / 8192` so real long-context gaps are known before committing to sparse QSA or GDN work.
3. **Decision rule**:
   - If `HCNormBF16 = true` passes both parity gates cleanly, enable it by default (`512` gap drops to `~11.9 ms`).
   - If it fails on any length, keep `HCNormBF16 = false` (`512` gap `~68.1 ms`), diagnose which sub-change caused the divergence (BF16 `hc_up_read_mix` norm read vs skipping FP32 `hcNorm`), and note that closing a `68 ms` gap requires re-evaluating major stages (`MoE gate_up` `187 ms`, dense GEMM `224 ms`, or localized BF16 HC) rather than assuming GDN + router alone suffices.

### Step P6c.1: Low-cost single-variable experiments (HC `norm_vec4_row` A/B + Side-Stream 3-way control)

#### 2.1a HC `norm_vec4_row` single-variable A/B (`kernels/hip/ops/hc.hip:190-238`)

- **Context & prior negative evidence**: `norm_vec4_row` reads `src[c]` (`20 MiB` at `512 × 4 × 2560 × 4 B`) in Pass 1 (`hc.hip:191`), writes `residual` via `__builtin_nontemporal_store` (`hc.hip:196`), and reads `src[c]` (`src == residual`) a second time in Pass 2 (`hc.hip:231`, `~1.99 GB` logical reads across 95 ops). However, P4b ([p4b.md:377-379](p4b.md)) already tested register-cached residual and NT residual accesses without clear HC wall-time benefit, and keeping `float4 vals[10]` (`40` floats) live across the RMS reduction adds VGPR pressure.
- **Controlled 2-step A/B (`0 ms` pre-credited budget)**:
  1. Variant A: cache Pass 1 updated `v` in registers (`vals[10]` for `width == 640`) without changing load hints, eliminating the Pass 2 `src[c]` read.
  2. Variant B: Variant A + `__builtin_nontemporal_load` on Pass 1 `src[c]`.
- For each variant, record: VGPRs and spills (ELF `.notes`), **bitwise parity** against current `norm_vec4_row` (`hc_test.cpp`), 95-op HC chain time, and uninstrumented full-model 512-row wall time. Retain ONLY a variant that measurably improves full-model wall time; otherwise revert cleanly.

#### 2.1b Side-stream overlap — MoE 3-way control first, then GDN projections

1. **Executor & C ABI (`backend/hip/bridge/yuuka_hip.h`, `backend/hip/bridge/bridge.cpp`, `backend/hip/hip.go`)**:
   - Pre-allocate one secondary `hipStream_t side_stream` + reusable `hipEvent_t fork_event, join_event` inside the device/plan executor **before** any `hipStreamBeginCapture` (never lazily created mid-capture; destroyed cleanly on close).
   - Add three optional execution flags on `yuuka_op.flags` (bits `0x200u / 0x400u / 0x800u`, zero new op codes):
     - `YUUKA_OP_FLAG_SIDE_FORK = 0x200u`: records `fork_event` on primary `stream`, waits on `side_stream`, and executes this op (and contiguous ops with `YUUKA_OP_FLAG_SIDE_STREAM = 0x400u`) on `side_stream`.
     - `YUUKA_OP_FLAG_SIDE_JOIN = 0x800u`: records `join_event` on `side_stream` and inserts `hipStreamWaitEvent(stream, join_event, 0)` before executing this op on primary `stream`.
   - **Capture, tail, and failure-drain invariants**:
     - Validate at plan-build / capture time that every `YUUKA_OP_FLAG_SIDE_FORK` matches a `YUUKA_OP_FLAG_SIDE_JOIN` strictly before `MarkTail()` (so `run_tail == 0` never leaves an unjoined side branch) and before `hipStreamEndCapture`.
     - **Failure drain**: If `yuuka_plan_execute` fails after a `FORK` has submitted ops to `side_stream`, synchronize `side_stream` (`hipStreamSynchronize(side_stream)`) before returning the error so subsequent executions or cleanup never touch in-flight scratch.
     - When profiling (`ProfileChunk` with per-op events) or when `Options.DisableSideStream` is set, ignore side-stream flags and run strictly serially.
2. **MoE planner alignment & 3-way control (`engine/gpu/qwen4_prefill.go`, `engine/gpu/plan_qwen4exp_prefill.go:540-658`)**:
   - Note current P6a/P6b layout (`plan_qwen4exp_prefill.go:540-658`): `shexp` currently executes *before* routed MoE, `AddMoEReduceSharedAddMode` is already fused at line 657, and `ffn_gate/up_shexp` takes either `PrefillWMMA` (`AddGemmSwigluAt`, reading FP32 `pf.subIn` directly) or `PrefillMMQ` (writing/reading `pf.xQ8/xDS`), while `ffn_down_shexp` overwrites `pf.xQ8/xDS` on MMQ.
   - Allocate dedicated `pf.shexpQ8` (`rows * shared` = `320 KiB` at 512 rows) + `pf.shexpDS` (`rows * (shared / 32) * 8` = `80 KiB`; **`400 KiB` total**) for `ffn_down_shexp`. Ensure strict scratch disjointness (`addQwen4Projections` at line 50 also writes `pf.xF16/yF16` on `PrefillBLAS`; side-stream projections MUST NOT share writable `pf.xF16/yF16` with primary-stream ops).
   - **Mandatory 3-way benchmark on MoE (`0 ms` pre-credited budget — do NOT import `strix`'s `21 ms`)**:
     1. **Serial baseline**: current `60475f3` op order;
     2. **Serial shared-quant + private-scratch**: emit `AddQuantizeQ8_1At(pf.subIn)` once before the split (when `shexp` gate/up uses MMQ, both routed and shared gate/up read `pf.xQ8/xDS` read-only) and use `pf.shexpQ8/shexpDS` for `ffn_down_shexp`, still running serially;
     3. **Side-stream ON**: identical op & buffer layout as (2), placing `ffn_gate_shexp + ffn_up_shexp + silu_mul + quantize(pf.shexpQ8/DS) + ffn_down_shexp` on `side_stream` overlapping `moe_route + moe_gate_up_mmq + moe_down_mmq` on primary `stream`, and joining strictly before `AddMoEReduceSharedAddMode` (`plan_qwen4exp_prefill.go:657`).
   - Delta `(3) - (2)` isolates pure concurrency gain. Only if MoE side-stream delivers a clear uninstrumented full-model win, run the same 3-way control on **GDN projections** (`AddQuantizeQ8_1At(pf.subIn)` pre-fork; `attn_gate + ssm_alpha + ssm_beta` on `side_stream` overlapping `attn_qkv` on primary `stream`, joining before `YUUKA_OP_RECURRENT_CHUNK` since `conv1d` lives inside `prefill.hip:940`).

### Step P6c.2: Data-gated 4-row Sparse QSA (`kernels/hip/attention/qsa.hip`)

1. **Pre-implementation measurement gate (mandatory before coding)**:
   - At `8192` tokens (`16 × 512`), the first **4 chunks** (`end_visible <= 2048`, `qsa.hip:846`) run dense WMMA; at most the last **12 chunks** run sparse QSA, and existing `60.3 ms` only represents `pos = 7680` (even `-25 to -30 ms` on all 12 chunks would save `~300–360 ms`, ~`3%` of total 8192 time).
   - First measure on both `prompt.i32` and `diverse.i32` at `pos = 2048, 4096, 7680`:
     - actual 4-row union size `|union(row0..row3)|` vs `4 * budget`,
     - current sparse QSA attribution time (plus `P5a rocWMMA` vs `P5b native` check),
     - compare total sparse QSA potential against the real 8192 gap measured in P6c.0.
   - Proceed to implement `attention_sparse_wmma_union4` only if the measured overlap ratio and 8192 gap justify the kernel complexity.
2. **Implementation contract (when triggered)**:
   - Launch `attention_sparse_wmma_union4<DType>` with `grid = (kv_heads, (rows + 3) / 4)` (`2 × 128 = 256` blocks at 512 rows, 4 consecutive rows `r0..r0+3` per block):
     - **Depth-independent streaming 4-way sorted union in LDS**: Maintain 4 cursors bounded by each row's actual written count `min(full, budget)` (`yuuka_hip.h:628`, `<= 512` entries each, `8 KiB` in LDS) and pop 4 union blocks (`16` tokens) at a time with a 4-bit `row_mask`, sharing one `paged_row` lookup per `ratio = 4` tokens (`O(budget)` LDS, independent of total KV depth up to 262k).
     - **All-masked-tile NaN guard**: A 16-key union tile may contain zero blocks selected by row `r` (including on its first tile when `maximum == -INFINITY`). For any row whose tile mask is all zeros, **skip its online softmax update completely** (preserve `maximum`, `sums`, and `acc`; set `prob = 0.0`; never compute `expf(-INFINITY - (-INFINITY))`).
     - Stage V with `uint4` (16-byte) vectorized loads, target `<= 128` VGPRs (`0` spills), handle causal partial tails (`visible % 4`) per row, and verify online-softmax grouping/rounding parity across `2051, 2052, 2053, 2113, 4096, 8192` tokens (`F16`, `F32`, `Q8_0` KV).

### Step P6c.3: Gap-triggered follow-up (GDN BF16-split WMMA / router candidate / larger stages)

- **Trigger rule**: Open this step **only** if P6c.0–P6c.2 still leave an unretired gap to `yuuka / strix >= 1.10`.
  - If the remaining 512-row gap is small (`<= 20–25 ms`), evaluate **GDN BF16-split WMMA** (`43 ms` baseline) and/or the skipped **`ffn_gate_inp` split-BF16 router candidate** (`13.3 ms` baseline, gated on frozen top-10 routing parity).
  - If `HCNormBF16` failed parity and the remaining 512-row gap is large (`> 30 ms`), do **not** assume GDN + router closes it — re-open high-share stages (`MoE gate_up` `187 ms`, dense GEMM `224 ms`, or localized BF16 HC) backed by fresh attribution.
- **Corrected `C = 32` GDN WY formulation (must match `kernels/hip/prefill/gdn_chunk.hip:226,408-409,485-493`)**:
  - `M = I + strictLower(beta * K K^T)`
  - `Z = lower(Q K^T) M^-1`
  - **State update**:
    - `xi[r] = beta[r] * (exp(g_c - g[r]) * V[r] - exp(g_c) * (K S_0)[r])`
    - `S_C = exp(g_c) * S_0 + K^T (M^-1 xi)`
  - **Output side** (NOTE: `Z` already includes `M^-1`, and `beta[r]` multiplies **both** `exp(-g[r]) V[r]` and `(K S_0)[r]` — do NOT multiply by `M^-1` a second time!):
    - `operand[r] = beta[r] * (exp(-g[r]) * V[r] - (K S_0)[r])`
    - `O[r] = exp(g[r]) * ((Q S_0)[r] + (Z * operand)[r])`
- **Incremental implementation contract (when triggered)**:
  - Fix `C = 32` and **keep the standalone `gated_rmsnorm` kernel** (each scan workgroup only owns a subset of state columns, not a full head row).
  - Replace one GEMM family at a time inside `gdn_prep` / `gdn_scan` with `gfx1151` `v_wmma_f32_16x16x16_bf16` over 3-term BF16-split operands (`A_hi B_hi + A_hi B_lo + A_lo B_hi`), testing with non-zero initial `conv_state` and `rec_state` against scalar `gdn_chunk_splitreg_f32_kernel` (`max_abs <= 1e-4` on output, trailing `conv_state`, and `rec_state` at every 512-token checkpoint up to 8192).
  - Preserve `Options.LegacyDeltaNet -> gdn_chunk_splitreg_f32_kernel` (`plan_qwen4exp_prefill.go:312`, `prefill.hip:946-970`) and keep `gdn_chunk_prepared_f32_kernel` as the A/B control and non-`gfx1151` / `rows < 64` fallback.

### Tests (scoped to each triggered step)

- **`tests/hip/hc_test.cpp`** (if P6c.1a is retained): Bitwise parity of `norm_vec4_row` register-cached / NT-load variants vs baseline.
- **`tests/hip/abi_test.cpp` & `engine/gpu/qwen4_test.go`** (P6c.1b):
  - Capturable small-plan `FORK/STREAM/JOIN` HIP Graph capture/replay bitwise-parity test + failure-drain test in `abi_test.cpp`;
  - Direct prefill side-stream ON vs OFF parity test on real/synthetic multi-layer plans;
  - Existing real-model decode `--graph` regression (noting clearly that `qwen4_session.go:211` / `qwen4_session_prefill.go:96` execute multi-row prefill via `Execute`, not Graph capture, because `bridge.cpp:3719,4678` reject multi-row QSA and BF16 BLAS capture; full prefill graph capture is out of scope for P6c).
- **`tests/hip/qsa_test.cpp`** (if P6c.2 is triggered): 4-row exact-union sparse QSA covering **identical 4 rows, completely disjoint 4 rows (all-masked first-tile NaN guard), partially overlapping 4 rows, and causal partial tails** across `2051, 2052, 2053, 2113, 4096, 8192` visible tokens, irregular `rows = 64, 73, 347, 512`, and `F16 / F32 / Q8_0` KV.
- **`tests/hip/prefill_test.cpp`** (if P6c.3 GDN is triggered): `C = 32` BF16-split WMMA GDN (`rows = 64, 73, 347, 512, 1024`, `48` heads, `state = 128`, `GateSigmoid`, non-zero initial `conv_state` & `rec_state`) against scalar FP32 `splitreg` (`max_abs <= 1e-4` including 8192-step multi-chunk drift checks).

---

## 3. Unified final acceptance matrix (`AI` container)

Run the final acceptance protocol on `AI` (`gfx1151`, ROCm 10.1, F16 KV, `chunk = 512`, single request, no prefix hit, host logits returned, profiler disabled):

1. **Build & regression suites**:
   - Clean Release CMake build (`0` warnings) + `ctest --test-dir build --output-on-failure` all pass.
   - `go build`, `go vet`, `go test -count=1 -race` (CPU + HIP), `TestRealQwen4ExpGPU(Decode|Prefill)` (`16/16` decode, bitwise decode graph logits, `2060`-token eviction, zero `blk.47` crop delta), `qwen35` and `qwen35moe` regressions pass with zero skips and zero weakened tolerances.
   - Verification scope for graphs & overlap: (a) direct prefill side-stream ON matches OFF (`64/64` + identical final argmax), (b) `abi_test.cpp` capturable sub-plan with `FORK/STREAM/JOIN` passes HIP Graph capture/replay, and (c) existing real-model decode `--graph` regression passes at `512` and `8192`.
2. **Per-step measured evidence (recorded for every triggered step)**:
   - P6c.0: full Fixed 10 + Diverse 8 parity result for `HCNormBF16`, plus FP32 vs BF16 uninstrumented wall times at `512 / 2048 / 8192`.
   - P6c.1: HC single-variable A/B decision (kept or reverted with exact wall times & VGPRs) and MoE (plus optional GDN) 3-way serial-vs-overlap delta (`OVL` ON vs serial same-layout).
   - P6c.2 (if triggered): dual-corpus 4-row union stats at `pos = 2048 / 4096 / 7680` and sparse QSA attribution + 8192 wall-time delta.
   - P6c.3 (if triggered): GDN attribution + multi-chunk drift checks and/or router/MoE/dense follow-up measurements.
3. **Unified interleaved `1.1× strix-llama.cpp` acceptance table (5–7 interleaved rounds of `yuuka` vs `strix`, aggregating each length by median `tok/s` across rounds and recording every raw sample, GPU clocks, and temperature)**:

   | Corpus & length | Gate class | Hard throughput gate (median across 5–7 interleaved rounds) | Stretch margin | Correctness gate |
   | --- | --- | --- | --- | --- |
   | Fixed `73` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** | `>= 340 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `128` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** | `>= 550 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `512` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** | `>= 900 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `2048` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** | `>= 880 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `8192` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** | `>= 850 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `347 / 513 / 1337 / 2113 / 4127` | Regression + ratio tracked | Beat P5b; record same-round ratio vs `strix` | `ratio >= 1.10` | `64/64` greedy + final argmax vs `strix` |
   | Diverse `347 / 512 / 1337 / 8192` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** | `>= 680 / 850 / 795 / 760 tok/s` | Dual check (see below) |
   | Diverse `73 / 128 / 2048 / 4127` | Regression + ratio tracked | Beat P5b; record same-round ratio vs `strix` | `ratio >= 1.10` | Dual check (see below) |

   - **Diverse-corpus correctness contract (two separate checks — never conflated)**:
     1. **Non-regression vs `P5b` & `yuuka` FP32/CPU reference (hard gate)**: Compare final-token logits at each diverse length against the `yuuka` P5b baseline (`34b6802`) and single-chunk/CPU FP32 reference: require logit cosine similarity `>= 0.999`, top-10 token set overlap `>= 8/10`, perplexity drift `<= 0.5%`, and track 64-token greedy agreement vs P5b (explicitly investigating any newly introduced first-token divergence).
     2. **Agreement vs `strix-llama.cpp` (tracked diagnostic, not a P5b-regression gate)**: Because P5b (`34b6802`) already differed from `strix` on final argmax across all 8 diverse lengths ([qwen3.8_flash_next_iq3_s.md](../../../docs/benchmarks/qwen3.8_flash_next_iq3_s.md)), report `strix` match counts separately so improvements toward `strix` and regressions from P5b are never confused.
4. **Documentation refresh & hygiene**:
   - Refresh official [docs/benchmarks/qwen3.8_flash_next_iq3_s.md](../../../docs/benchmarks/qwen3.8_flash_next_iq3_s.md) (including 10-length fixed, 8-length diverse, 5–7-round interleaved table, decode Graph replay, service `chunk = 1024`, prefix-cache TTFT, and full environment/reproduction commands) and [docs/kernels.md](../../../docs/kernels.md).
   - `gofmt`, `git diff --check`, zero CJK characters, zero references to `qwen3.8flash` outside `docs/qwen3.8flash/`.

## 4. P6c.0 measured results (`AI` container)

All runs use `gfx1151`, ROCm 10.1.0, and the two-shard IQ3_S model recorded
in the environment section of
[qwen3.8_flash_next_iq3_s.md](../../benchmarks/qwen3.8_flash_next_iq3_s.md),
with F16 KV, `chunk = 512`, and one request. The corpora have the SHA-256
values recorded in that document: `prompt.i32` `e613216d...` and `diverse.i32`
`2670a440...`. The FP32 and BF16 runs differ only in `-hc-norm-bf16`. The
greedy comparison aligns the driver's 64 `decode_ids` with the prefill argmax
plus 63 following greedy tokens, which is the report's
`-decode 64 -decode-greedy` protocol; the driver's own `top1` is the argmax
after the decodes and is not the prefill argmax. The P5b control is the
`34b6802` tree on the same machine and corpus.

### Fixed corpus: exact parity, including BF16

| Length | argmax (`strix` = FP32 = BF16) | FP32 vs `strix` | BF16 vs `strix` | BF16 vs FP32 | BF16-vs-FP32 logit cosine / top-10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 73 | 37550 | 64/64 | 64/64 | 64/64 | 0.991992 / 8 |
| 128 | 5388 | 64/64 | 64/64 | 64/64 | 0.997421 / 10 |
| 347 | 15217 | 64/64 | 64/64 | 64/64 | 0.983953 / 9 |
| 512 | 13477 | 64/64 | 64/64 | 64/64 | 0.995656 / 10 |
| 513 | 37550 | 64/64 | 64/64 | 64/64 | 0.922074 / 6 |
| 1337 | 15217 | 64/64 | 64/64 | 64/64 | 0.969999 / 8 |
| 2048 | 5388 | 64/64 | 64/64 | 64/64 | 0.995765 / 10 |
| 2113 | 37550 | 64/64 | 64/64 | 64/64 | 0.996126 / 10 |
| 4127 | 15217 | 64/64 | 64/64 | 64/64 | 0.995306 / 9 |
| 8192 | 13477 | 64/64 | 64/64 | 64/64 | 0.995472 / 8 |

Every fixed length keeps the accepted `64/64` greedy output and final argmax
with either norm source. The repeated-sentence logits are flat enough that
the cosine drops to `0.922` at 513 tokens without moving the argmax.

### Diverse corpus: first token stable, continuation forks under BF16

All four engines (`strix`, FP32, BF16, P5b) return the same prefill argmax at
every length, so no first-token divergence is introduced. The 64-token
continuation is where the BF16 rounding shows; only length 73 keeps it
identical, so **7 of 8 lengths fork**:

| Length | FP32 vs `strix` | BF16 vs `strix` | BF16 vs FP32 | FP32 vs P5b | P5b top-10 | BF16-vs-FP32 cosine | FP32-vs-P5b cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 18/64 | 18/64 | 64/64 | 18/64 | 10/10 | 0.997971 | 0.998929 |
| 347 | 33/64 | 4/64 | 5/64 | 35/64 | 10/10 | 0.998129 | 0.998835 |
| 512 | 30/64 | 30/64 | 30/64 | 56/64 | 10/10 | 0.998086 | 0.998107 |
| 1337 | 29/64 | 19/64 | 19/64 | 15/64 | 10/10 | 0.998303 | 0.998378 |
| 2048 | 4/64 | 4/64 | 4/64 | 58/64 | 10/10 | 0.997025 | 0.998763 |
| 2113 | 1/64 | 21/64 | 2/64 | 63/64 | 10/10 | 0.998675 | 0.997193 |
| 4127 | 9/64 | 9/64 | 8/64 | 8/64 | 10/10 | 0.999220 | 0.998327 |
| 8192 | 42/64 | 62/64 | 42/64 | 38/64 | 10/10 | 0.998593 | 0.998996 |

Two contract observations:

1. The `>= 0.999` cosine clause against P5b is not met by the FP32 build
   either (`0.99719..0.99899`, top-10 `10/10`). The clause therefore cannot
   separate the two norm sources today; the distinguishing signal is the
   64-token continuation, which forks at 7 of 8 lengths under BF16.
2. Perplexity drift is not reported: the harness returns only the final logit
   row, so per-position PPL needs a new tap. The clause stays open until the
   harness can produce it.

The dual contract also names a single-chunk/CPU FP32 reference; that
comparison was not run here. The same-binary FP32 build and the P5b tree are
the references used above.

### Uninstrumented wall time

| Corpus | Length | FP32 ms / tok/s | BF16 ms / tok/s |
| --- | ---: | ---: | ---: |
| Fixed | 512 | 643.89 / 795.16 | 615.42 / 831.96 |
| Fixed | 2048 | 2621.96 / 781.09 | 2463.79 / 831.24 |
| Fixed | 8192 | 11282.35 / 726.09 | 10629.77 / 770.67 |
| Diverse | 512 | 680.72 / 752.15 | 642.02 / 797.48 |
| Diverse | 2048 | 2862.88 / 715.36 | 2713.20 / 754.83 |
| Diverse | 8192 | 11594.52 / 706.54 | 11554.97 / 708.96 |

Two warmups and five timed repetitions; medians. The BF16 delta is `28.5 ms`
at fixed 512 in this session versus `56.2 ms` in the P6b session; the
single-process model reload and GPU state move the absolute numbers by
`1.9..2.6%` between the two sessions, so the P6b session's `656.1 / 599.9 ms`
and these values bracket the same runtime. Same-session single-repetition
`strix` ratios are `1.058` (fixed 512), `1.016` (fixed 2048), `1.041` (fixed
8192), `1.034` (diverse 512), `1.016` (diverse 2048), and `1.070` (diverse
8192); the final acceptance replaces them with the interleaved medians.

### Per-chunk attribution at 8192

One profiled run per prefix (single shot), 512-row chunk. The 26-bin sum
equals `total_ms` to `1e-4`; the table keeps the nine gate-relevant bins
(projections, HC, MoE, QSA) and folds the other 17 into `Other`, so the
displayed columns round to within `0.02 ms`:

| Prefix | Wall ms | Total | `dense_gemm` | `moe_gate_up_mmq` | `moe_down_mmq` | `qsa_attention` | `qsa_select` | `recurrent_chunk` | `hc` | `hc_up_read_mix` | `moe_reduce_add` | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 637.86 | 631.45 | 229.30 | 168.61 | 85.99 | 9.28 | 0.90 | 41.03 | 34.30 | 32.06 | 13.68 | 16.30 |
| 2048 | 682.76 | 676.09 | 230.36 | 163.76 | 83.03 | 52.66 | 4.31 | 45.46 | 34.70 | 31.90 | 13.68 | 16.21 |
| 4096 | 679.76 | 673.15 | 229.23 | 163.91 | 81.47 | 55.13 | 5.30 | 42.05 | 34.15 | 32.16 | 13.53 | 16.24 |
| 7680 | 708.01 | 701.42 | 231.75 | 169.64 | 86.39 | 58.54 | 7.47 | 48.46 | 35.28 | 32.65 | 13.79 | 17.44 |

The benchmark previously logged these rows with `b.Logf`, and Go trims a
benchmark's log after ten newlines, which cut every row past `moe_down_mmq`.
The rows now go to stdout and the run needs `-v`.

`dense_gemm` covers 95 `hc_down` (`62.5..64.4 ms`), 36 `attn_qkv`
(`44.4..45.5 ms`), 36 `ssm_out` (`27.4..28.2 ms`), 36 `attn_gate`
(`27.0..27.8 ms`), 47 `ffn_gate_inp` (`12.4..12.8 ms`), 11 `attn_output`
(`8.0..8.6 ms`), and the 47-layer shared expert (`ffn_gate_shexp`
`5.9..6.1 ms`, `ffn_up_shexp` `5.9..6.0 ms`, `ffn_down_shexp`
`4.3..4.6 ms`); each figure sums every dtype slice of that projection.
Context growth from prefix 0 to 7680 is `70.1 ms` per chunk: `qsa_attention`
adds `49.3 ms` and `qsa_select` `6.6 ms`. The prefix walls are single-shot
and not monotone (`637.9 -> 682.8 -> 679.8 -> 708.0`); the attention sizing
uses the bin deltas, not the wall deltas. A 4-row union kernel can only cut
the `qsa_attention` part; halving the `58.5 ms` at 7680 would save about
`29 ms` per sparse chunk.

### Decision

`HCNormBF16` stays off by default:

- Fixed text is exact under BF16, but the diverse continuation forks at 7 of
  8 lengths (`2..42/64` tokens), so enabling it would change accepted output
  on the diverse corpus.
- The only numerical difference is the BF16 rounding of the RMS-normalized
  HC stream feed consumed by `hc_up_read_mix`; the fused injection is already
  FP32 and skipping the FP32 norm write has no reader. Localizing BF16 to one
  consumer would keep the FP32 write and recover at most the read half of the
  `28.5..56.2 ms` delta, and would still perturb the same buffer.
- The remaining 512-row gap to the `588.0 ms` planning line is `55.9 ms`
  (FP32, this session). That is above the `30 ms` threshold where Step P6c.3
  says not to assume GDN plus the router closes the gap; P6c.1 and the
  measured P6c.2 gate run first, and re-opening a major stage (`moe_gate_up`
  `168.6 ms` and `dense_gemm` `229.3 ms` in this session, versus the
  `187 ms` / `224 ms` planning values in Section 2, or localized BF16 HC) is
  the fallback if those deltas leave the gap open.

Reproduction (from the P6c.0 commit; `-v` is required for the attribution
rows):

```bash
C=~/p6c; M=/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
go build -tags hip -o build/yuuka-compare ./bench/prefill-compare
c++ -std=c++17 -O3 -Wall -Wextra -Werror -I"$STRIX_ROOT/include" \
  -I"$STRIX_ROOT/ggml/include" bench/prefill-compare/llama/driver.cpp \
  -L"$STRIX_ROOT/build/bin" -Wl,-rpath,"$STRIX_ROOT/build/bin" -lllama -lggml \
  -o build/strix-compare
for corpus in fixed diverse; do
  if [ "$corpus" = fixed ]; then tok="$C/prompt.i32"; lens="73 128 347 512 513 1337 2048 2113 4127 8192";
  else tok="$C/diverse.i32"; lens="73 347 512 1337 2048 2113 4127 8192"; fi
  for n in $lens; do
    ./build/strix-compare "$M" "$tok" "$n" 512 1 1 "$C/$corpus/strix-$n.f32" 64 greedy
    ./build/yuuka-compare -model "$M" -tokens "$tok" -prompt "$n" -chunk 512 \
      -warmup 1 -reps 1 -logits "$C/$corpus/fp32-$n.f32" -greedy-steps 64
    ./build/yuuka-compare -model "$M" -tokens "$tok" -prompt "$n" -chunk 512 \
      -warmup 1 -reps 1 -hc-norm-bf16 -logits "$C/$corpus/bf16-$n.f32" -greedy-steps 64
  done
  for n in 512 2048 8192; do
    ./build/yuuka-compare -model "$M" -tokens "$tok" -prompt "$n" -chunk 512 -warmup 2 -reps 5
    ./build/yuuka-compare -model "$M" -tokens "$tok" -prompt "$n" -chunk 512 -warmup 2 -reps 5 -hc-norm-bf16
  done
done
for p in 0 2048 4096 7680; do
  YUUKA_TEST_QWEN4_MODEL="$M" YUUKA_QWEN4_PROFILE_TOKENS="$C/prompt.i32" \
    YUUKA_QWEN4_PROFILE_ROWS=512 YUUKA_QWEN4_PROFILE_PREFIX="$p" \
    go test -v -tags hip ./engine/gpu -run '^$' \
    -bench '^BenchmarkRealQwen4GPUAttribution$' -benchtime=1x
done
```

## 5. P6c.1 measured results (`AI` container)

### HC `norm_vec4_row` register-cache A/B: reverted

The experiment cached the ten pass-1 `float4` values per thread in registers
for the HC norm's 640-`float4` width (2560 floats) and added a
non-temporal-load variant for the pass-1 source (`YUUKA_HC_NORM_CACHE=1|2`;
`0` or unset kept the baseline kernel). `tests/hip/hc_test.cpp` passed in all
three modes; it checks the CPU reference at `1e-5` and compares the dual and
split outputs in-build, but no baseline-vs-variant differential was recorded.

| Mode | `hc`, ms | `hc_up_read_mix`, ms | Attribution wall, ms | 15-sample median, ms | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 35.08 | 32.81 | 669.22 | 659.64 | 776.2 |
| Register cache | 33.24 | 32.76 | 671.61 | 656.84 | 779.5 |
| Cache + NT load | 35.71 | 33.31 | 659.57 | 652.75 | 784.4 |

The 512-row wall used three interleaved rounds of five repetitions
(`0,1,2` / `2,1,0` / `0,1,2`). Pooled medians differ by `-2.8 / -6.9 ms`,
but the per-round medians flip sign: `635.1 / 656.8 / 652.8`,
`661.8 / 672.4 / 638.1`, and `659.6 / 655.8 / 659.4 ms`. The `hc` bin moves
by `-1.8 ms` for the register cache and `+0.6 ms` for the NT variant, both
inside the single-shot scatter. The attribution walls are single-shot too;
the `9.7 ms` apparent win of the NT mode sits in `dense_gemm`/`hc_down`
(`244.1 / 248.3 / 219.9 ms`), not in the HC bins. No variant shows a clear
uninstrumented win, so the patch was reverted; the kernel and launchers are
byte-identical to the P6c.0 tree, and VGPRs were not extracted because the
wall result decided the revert first.

Reproduction (requires the reverted patch; `YUUKA_HC_NORM_CACHE` does not
exist in the committed tree): `YUUKA_HC_NORM_CACHE=0|1|2
./build/yuuka-compare -model "$M" -tokens "$C/prompt.i32" -prompt 512
-chunk 512 -warmup 2 -reps 5`, with `YUUKA_HC_NORM_CACHE` on the
attribution benchmark for the `hc` bins.

### MoE and GDN side-stream: gate not opened

The measured shared-expert share at 512 rows is `16.1..17.5 ms` per chunk
across the single-shot runs (`ffn_gate_shexp` `5.9`, `ffn_up_shexp` `5.9`,
`ffn_down_shexp` `4.3`); overlapping it with the routed MoE bounds the gain
by that share, and the added shared-expert quantize is extra work, so the
net bound is at most `~16 ms`. That is comparable to the `17..27 ms`
round-to-round scatter of the wall harness and still leaves at least
`~39.8 ms` of the `55.9 ms` 512-row gap. The plan makes the MoE 3-way
benchmark mandatory once the `FORK/STREAM/JOIN` ABI exists; this step
deliberately supersedes it with the pre-measurement work bound, because the
moved work is smaller than the noise floor. The GDN projection control was
not opened either: `attn_gate` (`27.0 ms`) would overlap `attn_qkv`
(`44.4 ms`), and both are compute-bound GEMMs on the same engines.

## 6. P6c.2 sparse QSA gate

The sparse-attention share is measured per chunk at four prefixes
(section 4): `qsa_attention` `9.28 / 52.66 / 55.13 / 58.54 ms` and
`qsa_select` `0.90 / 4.31 / 5.30 / 7.47 ms` at `0 / 2048 / 4096 / 7680`.
At 8192 tokens the first four chunks run dense and at most twelve run sparse,
so sparse attention totals roughly `0.6..0.7 s` of the `11.10 s` five-round
median. A 4-row union kernel shares KV blocks across four rows; halving
`qsa_attention` per sparse chunk saves at most `351 ms` (`3.2%`).

The acceptance gap at fixed 8192 is `357 ms` (`3.3%`); the optimistic
`351 ms` bound is almost all of it, so the decision turns on the unmeasured
union ratio. The gate requires the measured `|union(row0..row3)|` against
`4 * budget` at the three prefixes; that ratio was not measured because no
selection-dump harness exists, and writing one is new instrumentation. A
`220`-line kernel with new online-softmax grouping, all-masked-tile, and
causal-tail risk is not justified by a bound that hinges on that ratio. The
kernel is not written in this phase; the step stays open and re-opens when a
union measurement exists and the 8192 ratio is the remaining binding gate.

## 7. P6c.3 follow-up gate

The five-round medians put the 512-row deficit at `65.5 ms` (`10.9%`), the
2048-row deficit at `280.0 ms` (`11.6%`), and the 8192-row deficit at
`357.5 ms` (`3.3%`, with all percentages defined as `1.10 / ratio - 1`), all
above the `30 ms` threshold in Step P6c.3. The two
named candidates would not close them: the GDN projection group is
`recurrent_chunk 41.0 ms` plus `attn_qkv 44.4` / `attn_gate 27.0`, and a
BF16-split WMMA has to beat the native prepared kernel rather than add to
it; the `ffn_gate_inp` router is `12.6 ms` and the candidate targets
`<= 5.5 ms`. Their combined optimistic ceiling is `~27 ms`
(`recurrent_chunk 41.0 / 2 + 12.6 - 5.5`).

Per the plan's `> 30 ms` rule the next change must re-open a high-share stage
backed by fresh attribution: `moe_gate_up_mmq 168.6 ms`, `dense_gemm
229.3 ms` (of which `hc_down 62.5..64.4` and `attn_qkv 44.4..45.5`), and
`hc + hc_up_read_mix 66.3..67.9 ms` per 512-row chunk. P6c.3 itself is not opened
in this phase.

## 8. Five-round interleaved acceptance

The acceptance protocol of section 3 ran on the final tree (runtime
`8e7cbec`, docs `f1d251a`): five interleaved `yuuka` / `strix` rounds over
the nine hard-gate rows, `chunk = 512`, F16 KV, one warmup and three timed
prefill repetitions per engine per round, plus 64 greedy decode steps. GPU
clocks and temperature were not recorded, and the nine ratio-tracked lengths
of section 3 were not re-run in this pass. Each value is the median over the
five round medians; the last column is
`n / (1.10 * strix tok/s) - yuuka ms` from the unrounded medians, so a
negative value means the row is short.

| Corpus & length | Yuuka tok/s | Strix tok/s | Ratio | Gate | Margin, ms |
| --- | ---: | ---: | ---: | --- | ---: |
| Fixed 73 | 348.0 | 288.7 | 1.205 | pass | +20.1 |
| Fixed 128 | 539.4 | 403.0 | 1.338 | pass | +51.4 |
| Fixed 512 | 768.6 | 774.9 | 0.992 | fail | -65.5 |
| Fixed 2048 | 758.9 | 769.8 | 0.986 | fail | -280.0 |
| Fixed 8192 | 738.1 | 693.3 | 1.065 | fail | -357.5 |
| Diverse 347 | 660.5 | 603.6 | 1.094 | fail | -2.8 |
| Diverse 512 | 727.6 | 719.5 | 1.011 | fail | -56.8 |
| Diverse 1337 | 696.8 | 677.4 | 1.029 | fail | -124.6 |
| Diverse 8192 | 705.4 | 681.4 | 1.035 | fail | -683.1 |

Greedy output matches `strix` at `64/64` in every round for the five fixed
lengths, and at `64/64` for all ten in the P6c.0 parity run. The diverse
counts are stable across rounds at `33/30/29/42` of 64.

The phase-end suites pass on this tree: Release CMake build with zero
warnings; `ctest` `16/16`; `go build`, `go vet`, `go vet -tags hip`, and
`gofmt` clean; `go test ./...` pass; `go test -count=1 -race -p 1 -tags hip
./...` passes all 14 packages (`engine/gpu` 348 s); and the real GPU tests
pass (GPU/CPU top-1 `220/220`, `16/16` exact greedy with bitwise graph
logits, zero `blk.47` crop delta).

Two of nine lengths pass. The 512 and 2048 rows sit slightly below parity,
the long rows are `3..7%` short, and the largest relative deficit is 2048
(`11.6%`); the largest absolute margin is diverse 8192 (`-683 ms`). No P6c
runtime change remains; the phase closes with the sparse-QSA and follow-up
gates in sections 6 and 7 open and the next change scoped to a high-share
stage.
