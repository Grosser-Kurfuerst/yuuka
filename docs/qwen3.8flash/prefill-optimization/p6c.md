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
