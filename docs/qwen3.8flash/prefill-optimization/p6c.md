# Phase P6c Handoff Spec: GDN BF16-Split WMMA, 4-Row Exact-Union Sparse QSA, 12-Head Dense QSA, Side-Stream Overlap, and Final `1.1× strix` Acceptance

> **Target branch:** `model/qwen3.8flash-next` (starting after `P6b`)
> **Target platform:** AMD `gfx1151` (RDNA 3.5 / Radeon 8060S, 40 CUs, ~210 GB/s LPDDR5X UMA, 32 MiB MALL), ROCm 10.1, Go 1.24
> **Verification host:** `AI` container (`/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`)
> **C ABI impact:** Zero ABI version bump if stream-lane bits (`YUUKA_OP_FLAG_SIDE_FORK`, `YUUKA_OP_FLAG_SIDE_STREAM`, `YUUKA_OP_FLAG_SIDE_JOIN`) are reserved in `yuuka_op.flags` (ABI `19`, or `19 -> 20` if added separately; zero new op codes)
> **Estimated scale:** ~`450–600` net lines across `8–9` files

---

## 1. Objective and verified gap

Phase P6a and Phase P6b retire the MoE, HC, and dense GEMM deficits to reach `1.1× strix` at `512 / 2048` tokens. Phase P6c retires the remaining sequence-mixer and scheduling gaps so `yuuka` achieves a comfortable **`1.15×–1.30× strix-llama.cpp`** margin across **every canonical length (`128 / 512 / 2048 / 8192`), irregular lengths (`73 / 347 / 513 / 1337 / 2113 / 4127`), and both fixed and diverse corpora**:

1. **GDN recurrence (`48.4 ms` in `yuuka` vs `21.96 ms` in `strix` — `+26.5 ms`, `2.2×` slower)**:
   - `gdn_chunk_prepared_f32_kernel` (`kernels/hip/prefill/prefill.hip:489-544`) walks 512 tokens sequentially in scalar FP32 with 192 blocks re-reading `q`/`k` from global memory, wrapped by separate `conv1d`, `prepare`, and `norm_gate` launches (5 kernels/layer).
   - The earlier scalar chunkwise WY trial (`gdn_chunk.hip`, `154.44 ms`) failed because its `O(C^2 * D)` inner products ran on scalar VALU rather than WMMA. Splitting FP32 tiles into `hi + lo` BF16 pairs (`hi = bf16(x)`, `lo = bf16(x - hi)`) and executing chunkwise WY on `gfx1151` `v_wmma_f32_16x16x16_bf16` preserves FP32 state accuracy while bringing 36 layers down to **`<= 25 ms`**.
2. **Long-context sparse QSA (`60.32 ms` in `yuuka` vs `60.66 ms` in `strix` at `pos = 7680` — a `35 ms/chunk` opportunity to crush `strix` at 8192!)**:
   - At 8192 tokens, the entire KV cache of one QSA layer is only **`16.0 MiB`** (`8192 × 2 × 256 × 2 B × 2`), fitting comfortably inside the `32 MiB MALL`.
   - Yet `attention_sparse_wmma` (`kernels/hip/attention/qsa.hip:470-628`) launches `grid = (2, 512) = 1,024` blocks where each block handles **only 1 query row** (12 heads), occupies **`181 VGPRs`** (1 wave/SIMD), loads V with 8-byte `uint2`, and re-reads `2.0 MiB` of K+V per block (`24 GiB` across 12 layers — **`125×` redundant K/V reads!**).
   - Crucially, `indexer_select` (`qsa.hip:301-313`) **already emits `selected[0..511]` in strictly ascending block order** (zero extra sort kernel required!). Merging 4 consecutive query rows in LDS into an exact ascending block union + 4-bit `row_mask` shares every 16-token KV tile across **48 query vectors (`4 rows × 12 heads`)**, cutting K/V reads by `~3×` with **100% exact sparse-attention math** (`60.3 -> <= 28 ms`).
3. **Dense QSA (`9.58 ms` in `yuuka` vs `4.30 ms` in `strix` at 512 tokens)**:
   - `attention_wmma.hip` currently executes `12:1` GQA as three separate 4-head groups per KV head, reading K/V tiles 3×. Sharing one staged K/V tile across all 12 heads cuts dense QSA roughly in half (`9.58 -> <= 4.8 ms`).
4. **Side-stream overlap (`0 ms` in `yuuka` vs `-21 ms` measured on `strix` `OVL=1` vs `OVL=0`)**:
   - In every layer, two branches are completely data-independent (`ffn_*_shexp` alongside routed MoE; `attn_gate` + `ssm_alpha/beta` alongside `attn_qkv` + `conv1d`). Submitting them on a secondary HIP stream joined via `hipEventRecord` / `hipStreamWaitEvent` overlaps memory-bound and compute-bound waves across CUs and stays 100% HIP-Graph capturable.

---

## 2. Concrete change points and steps

> **Execution modularity**: Sub-stages `2.1` (GDN), `2.2` (Sparse/Dense QSA), and `2.3` (Side-Stream Overlap) are **independent decisions** with separate measurement gates and commits — each can be shipped or deferred on its own merit without blocking the other two.

### 2.1 GDN BF16-split (`hi + lo`) WMMA chunkwise recurrence (`48.4 -> <= 25 ms`, incremental)

1. **`kernels/hip/prefill/gdn_chunk.hip` & `kernels/hip/prefill/prefill.hip`**:
   - Keep the verified **`C = 32` chunkwise WY formulation** from `gdn_chunk.hip:14-18` intact (do **not** collapse the two distinct right-hand sides):
     - `M = I + strictLower(beta * K K^T)`
     - `Z = lower(Q K^T) M^-1`
     - **State RHS**: `U_S = M^-1 diag(beta) (exp(g_c - g) V - exp(g_c) K S_0)`, updating `S_C = exp(g_c) S_0 + K^T U_S`
     - **Output RHS**: `U_O = M^-1 (diag(beta exp(-g)) V - K S_0)`, producing `O = exp(g) (Q S_0 + Z U_O)`
   - **Incremental first version (minimal risk)**:
     - Fix `C = 32` and **keep the standalone `gated_rmsnorm` epilogue kernel** (because `gdn_scan` partitions state columns across multiple workgroups, no single scan block owns the full head width required for per-head RMSNorm).
     - Replace one matrix-multiply family at a time inside `gdn_prep` (`K K^T`, `Q K^T`) and `gdn_scan` (`K S_0`, `Q S_0`, `K^T U_S`, `Z U_O`) with `gfx1151` `v_wmma_f32_16x16x16_bf16` over `hi + lo` BF16-split operands: `A_hi B_hi + A_hi B_lo + A_lo B_hi` (**3 WMMA multiply-accumulate terms**, or 2-term only if an explicit error test proves single-sided compensation stays within threshold).
     - Only after the WMMA `prep + scan` path beats `gdn_chunk_prepared_f32_kernel` cleanly and passes multi-chunk accuracy, evaluate fusing `conv1d + prepare` as a separate follow-up commit.
   - **Fallback & `LegacyDeltaNet` contract (`plan_qwen4exp_prefill.go:312`, `prefill.hip:946-970`)**:
     - Preserve existing semantics: `Options.LegacyDeltaNet` continues to route directly to `gdn_chunk_splitreg_f32_kernel` (NOT `prepared`). Keep `gdn_chunk_prepared_f32_kernel` as the explicit A/B control and fallback for non-`gfx1151` / `rows < 64`.
2. **Numerical verification**:
   - Test with non-zero initial `conv_state` and `rec_state`, checking per-chunk output `O`, trailing `conv_state`, and final `rec_state` against scalar FP32 `gdn_chunk_splitreg_f32_kernel`: require `max_abs <= 1e-4` at every 512-token checkpoint across 16 chunks (`512, 1024, ..., 8192` tokens, zero unbounded drift).

### 2.2 4-row exact-union sparse QSA (`60.3 -> <= 28 ms`) + 12-head dense QSA (`9.58 -> <= 4.8 ms`)

1. **`kernels/hip/attention/qsa.hip` — 4-row exact-union native WMMA sparse QSA**:
   - **Pre-implementation measurement gate**: First run (a) an interleaved position sweep (`pos = 2048, 4096, 7680`) comparing `P5a rocWMMA` vs `P5b native`, and (b) a real-model instrumentation pass measuring the actual 4-row union size (`|union(row0..row3)|` vs `4 * budget`) on both `prompt.i32` and `diverse.i32` at `pos = 7680` to verify the expected KV reuse ratio before writing the full kernel.
   - Launch `attention_sparse_wmma_union4<DType>` with `grid = (kv_heads, (rows + 3) / 4)` (`2 × 128 = 256` blocks at 512 rows, 4 consecutive rows `r0..r0+3` per block):
     - **Depth-independent streaming 4-way sorted union in LDS (zero extra kernel)**: Since `indexer_select` writes each row's `min(full, budget)` selected block IDs (`yuuka_hip.h:628`) in strictly ascending order, maintain 4 cursors bounded by each row's `min(full, budget)` (`<= 512` entries each, `8 KiB` in LDS) and pop the minimum `block_id` 4 union blocks (`16` tokens) at a time with its 4-bit `row_mask`. This is `O(budget)` in LDS and completely independent of total KV depth up to 262k tokens, while sharing one `paged_row` lookup across all `ratio = 4` consecutive tokens.
     - **Shared KV staging + `uint4` V loads + all-masked-tile NaN guard**: Stage 4 union blocks (`16` tokens) of K once (`uint4`), score all 4 query rows (`4 × 12 = 48` heads) via `v_wmma_f32_16x16x16_f16_w32`, and mask any `(row, block)` whose `row_mask` bit is 0 to `-INFINITY`. **Mandatory all-masked-tile invariant**: a 16-key union tile may contain zero blocks selected by row `r` (especially on the very first tile when `maximum == -INFINITY`). For any row whose 16-key tile mask is all zeros, **skip its online softmax update completely** (keep `maximum`, `sums`, and `acc` unchanged, set its `prob` entries to `0.0`, and never evaluate `expf(-INFINITY - (-INFINITY))` which yields `NaN`). Then stage V with **`uint4` (16-byte) vectorized loads** and accumulate PV for all 4 rows.
     - Keep VGPR count **`<= 128`** (`0` spills) so at least 2 waves/SIMD stay resident.
     - Handle the partial tail (`visible % 4` uncompleted tokens) cleanly per row with exact causal visibility.
   - Preserve exact boundary behavior at `2051, 2052, 2053, 2113, 4096, 8192` tokens across `F16`, `F32`, and `Q8_0` KV.
2. **`kernels/hip/prefill/attention_wmma.hip` — 12-head shared-KV dense QSA**:
   - Specialize the `allow_ratio12` path (`heads / kv_heads == 12`, `head_dim == 256`) so one workgroup stages each 16-key K/V tile **once** and serves all 12 query heads (3 waves/groups sharing the same LDS K/V tile) instead of launching 3 independent blocks that re-read K/V 3×.

### 2.3 Lightweight side-stream overlap (`-15 ~ -22 ms`, direct prefill + capturable sub-plan support)

1. **`backend/hip/bridge/yuuka_hip.h`, `backend/hip/bridge/bridge.cpp`, `backend/hip/hip.go`**:
   - Pre-allocate one secondary `hipStream_t side_stream` + reusable `hipEvent_t fork_event, join_event` inside the device/plan executor **before** any `hipStreamBeginCapture` (never lazily created mid-capture; destroyed cleanly on close).
   - Add three optional execution flags on `yuuka_op.flags` (bits `0x200u / 0x400u / 0x800u`, zero new op codes, zero impact on existing ops):
     - `YUUKA_OP_FLAG_SIDE_FORK = 0x200u`: records `fork_event` on primary `stream`, waits on `side_stream`, and executes this op (and contiguous ops with `YUUKA_OP_FLAG_SIDE_STREAM = 0x400u`) on `side_stream`.
     - `YUUKA_OP_FLAG_SIDE_JOIN = 0x800u`: records `join_event` on `side_stream` and inserts `hipStreamWaitEvent(stream, join_event, 0)` before executing this op on primary `stream`.
   - **Capture, tail, and error-drain invariants**:
     - Validate at plan-build / capture time that every `YUUKA_OP_FLAG_SIDE_FORK` matches a `YUUKA_OP_FLAG_SIDE_JOIN` strictly before `MarkTail()` (so `run_tail == 0` never leaves an unjoined side branch) and before `hipStreamEndCapture`.
     - **Failure drain**: If `yuuka_plan_execute` fails after a `FORK` has submitted ops to `side_stream`, synchronize/drain `side_stream` (`hipStreamSynchronize(side_stream)`) before returning the error so a subsequent execution or cleanup never reuses in-flight scratch.
     - When profiling (`r.ProfileChunk` with per-op events) or when `Options.DisableSideStream` is set, ignore side-stream flags and run strictly serially so attribution timings remain exact and unskewed.
2. **`engine/gpu/qwen4_prefill.go`, `engine/gpu/plan_qwen4exp_prefill.go`**:
   - Allocate dedicated `pf.shexpQ8` (`rows * shared` = `320 KiB` at 512 rows) and `pf.shexpDS` (`rows * (shared / 32) * 8` = `80 KiB`; **`400 KiB` total**) so `ffn_down_shexp` (`plan_qwen4exp_prefill.go:506`) never overwrites `pf.xQ8`/`pf.xDS` while `moe_gate_up_mmq` reads them.
   - **Verified scratch-disjointness table** (`addQwen4Projections` in `plan_qwen4exp_prefill.go:67` writes `pf.xQ8/xDS` on MMQ and `pf.xF16/yF16` on BLAS): side-stream projections MUST only use paths whose scratch buffers are strictly disjoint from the primary stream (`pf.xQ8/xDS` read-only after pre-fork quantization; `pf.shexpQ8/shexpDS` private to `ffn_down_shexp`; never concurrent `PrefillBLAS` writers sharing `pf.xF16/yF16`).
   - Mark exactly **two** verified race-free parallel regions per layer matching the real plan boundaries:
     1. **MoE sublayer**: Emit `AddQuantizeQ8_1At(pf.subIn)` on primary `stream` **before** `FORK` so both `moe_gate_up_mmq` (primary) and `ffn_gate_shexp + ffn_up_shexp` (side, MMQ/WMMA only — no shared `xF16/yF16` write) read `pf.xQ8`/`pf.xDS` read-only; then run `ffn_gate_shexp + ffn_up_shexp + silu_mul + quantize(pf.shexpQ8/DS) + ffn_down_shexp` on `side_stream` overlapping `moe_route + moe_gate_up_mmq + moe_down_mmq` on primary `stream`, joining before `moe_reduce_add` / `moe_shared_add`.
     2. **GDN projection sublayer**: Because `conv1d_chunk_f32_kernel` currently executes *inside* `YUUKA_OP_RECURRENT_CHUNK` (`prefill.hip:940`), first-version overlap spans the **projection stage only**: emit `AddQuantizeQ8_1At(pf.subIn)` on primary `stream` **before** `FORK`, then run `attn_gate` (MMQ reading `pf.xQ8/xDS` read-only) + `ssm_alpha` + `ssm_beta` (narrow FP32 reading `pf.subIn` read-only) on `side_stream` overlapping `attn_qkv` (MMQ reading `pf.xQ8/xDS` read-only) on primary `stream`, joining before `YUUKA_OP_RECURRENT_CHUNK`. (Extending overlap to `conv1d` requires splitting `conv1d` into a standalone op and is deferred unless projection overlap leaves measurable idle bubbles.)

### Tests

- **`tests/hip/prefill_test.cpp`**: Unit tests for `C = 32` BF16-split WMMA chunkwise GDN (`rows = 64, 73, 347, 512, 1024`, `48` heads, `state = 128`, `GateSigmoid`, non-zero initial `conv_state` and `rec_state`) against scalar FP32 `splitreg` reference (`max_abs <= 1e-4` on per-chunk output, trailing `conv_state`, and final `rec_state`, including multi-chunk 8192-step drift checks).
- **`tests/hip/qsa_test.cpp`**: Unit tests for 4-row exact-union sparse QSA covering **identical 4 rows, completely disjoint 4 rows (exercising all-masked first-tile NaN protection), partially overlapping 4 rows, and causal partial tails** across `2051, 2052, 2053, 2113, 4096, 8192` visible tokens, irregular `rows = 64, 73, 347, 512`, `F16 / F32 / Q8_0` KV, and 12-head dense QSA parity against CPU reference.
- **`tests/hip/abi_test.cpp` & `engine/gpu/qwen4_test.go`**:
  - Capturable small-plan `FORK/STREAM/JOIN` HIP Graph capture/replay bitwise-parity test + failure-drain test in `abi_test.cpp`;
  - Direct prefill side-stream ON vs OFF parity test on real/synthetic multi-layer plans;
  - Existing real-model decode `--graph` regression (noting clearly that `qwen4_session.go:211` / `qwen4_session_prefill.go:96` execute multi-row prefill via `Execute`, not Graph capture, because `bridge.cpp:3719,4678` reject multi-row QSA and BF16 BLAS capture; full prefill graph capture is explicitly out of scope for P6c).

---

## 3. Unified final acceptance matrix (`AI` container)

Run the full acceptance protocol on `AI` (`gfx1151`, ROCm 10.1, F16 KV, `chunk = 512`, single request, no prefix hit, host logits returned, profiler disabled):

1. **Build & regression suites**:
   - Clean Release CMake build (`0` warnings) + `ctest --test-dir build --output-on-failure` all pass.
   - `go build`, `go vet`, `go test -count=1 -race` (CPU + HIP), `TestRealQwen4ExpGPU(Decode|Prefill)` (`16/16` decode, bitwise decode graph logits, `2060`-token eviction, zero `blk.47` crop delta), `qwen35` and `qwen35moe` regressions pass with zero skips and zero weakened tolerances.
   - Verification scope for graphs & overlap: (a) direct prefill side-stream ON matches OFF (`64/64` + identical final argmax), (b) `abi_test.cpp` capturable sub-plan with `FORK/STREAM/JOIN` passes HIP Graph capture/replay, and (c) existing real-model decode `--graph` regression passes at `512` and `8192`.
2. **Stage attribution gates (serial mode, `side_stream` off)**:
   - `recurrent_chunk` (512 rows, 36 layers): **`<= 26 ms`** (down from `48.4 ms`);
   - Sparse `qsa_attention` (512 rows at `pos = 7680`): **`<= 30 ms`** (down from `60.3 ms`, beating `strix` `60.7 ms` by `> 2×`);
   - Dense `qsa_attention` (512 rows at `pos = 0`): **`<= 5.0 ms`** (down from `9.58 ms`);
   - Side-stream overlap delta (`OVL` ON vs OFF, uninstrumented 512 direct prefill): **`>= 12 ms`** wall-time reduction with `64/64` parity.
3. **Unified interleaved `1.1× strix-llama.cpp` acceptance table (5–7 interleaved rounds of `yuuka` vs `strix`, aggregating each length by median `tok/s` across rounds and recording every raw sample, GPU clocks, and temperature)**:

   | Corpus & length | Gate class | Hard throughput gate (median across 5–7 interleaved rounds) | Stretch margin | Correctness gate |
   | --- | --- | --- | --- | --- |
   | Fixed `73` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** (`~307 tok/s`) | `>= 315 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `128` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** (`~459 tok/s`) | `>= 470 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `512` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** (`~871 tok/s`) | `>= 900 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `2048` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** (`~856 tok/s`) | `>= 880 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `8192` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** (`~802 tok/s`) | `>= 850 tok/s` | `64/64` greedy + final argmax vs `strix` |
   | Fixed `347 / 513 / 1337 / 2113 / 4127` | Regression + ratio tracked | Beat P5b; record same-round ratio vs `strix` | `ratio >= 1.10` | `64/64` greedy + final argmax vs `strix` |
   | Diverse `347 / 512 / 1337 / 8192` | **1.1× hard gate** | **Same-round median ratio `yuuka / strix >= 1.10`** (`~669 / 828 / 772 / 729 tok/s`) | `>= 680 / 850 / 795 / 760 tok/s` | Dual check (see below) |
   | Diverse `73 / 128 / 2048 / 4127` | Regression + ratio tracked | Beat P5b; record same-round ratio vs `strix` | `ratio >= 1.10` | Dual check (see below) |

   - **Diverse-corpus correctness contract (two separate checks — never conflated)**:
     1. **Non-regression vs `P5b` & `yuuka` FP32/CPU reference (hard gate)**: Compare final-token logits at each diverse length against the `yuuka` P5b baseline (`34b6802`) and single-chunk/CPU FP32 reference: require logit cosine similarity `>= 0.999`, top-10 token set overlap `>= 8/10`, perplexity drift `<= 0.5%`, and track 64-token greedy agreement vs P5b (explicitly investigating any newly introduced first-token divergence).
     2. **Agreement vs `strix-llama.cpp` (tracked diagnostic, not a P5b-regression gate)**: Because P5b (`34b6802`) already differed from `strix` on final argmax across all 8 diverse lengths ([qwen3.8_flash_next_iq3_s.md](../../../docs/benchmarks/qwen3.8_flash_next_iq3_s.md)), report `strix` match counts separately so improvements toward `strix` and regressions from P5b are never confused.
4. **Documentation refresh & hygiene**:
   - Refresh official [docs/benchmarks/qwen3.8_flash_next_iq3_s.md](../../../docs/benchmarks/qwen3.8_flash_next_iq3_s.md) (including 10-length fixed, 8-length diverse, 5–7-round interleaved table, decode Graph replay, service `chunk = 1024`, prefix-cache TTFT, and full environment/reproduction commands) and [docs/kernels.md](../../../docs/kernels.md).
   - `gofmt`, `git diff --check`, zero CJK characters, zero references to `qwen3.8flash` outside `docs/qwen3.8flash/`.
