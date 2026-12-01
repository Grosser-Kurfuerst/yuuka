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

### 2.1 GDN BF16-split (`hi + lo`) WMMA chunkwise recurrence (`48.4 -> <= 25 ms`)

1. **`kernels/hip/prefill/gdn_chunk.hip` & `kernels/hip/prefill/prefill.hip`**:
   - Implement a `gfx1151` native BF16-split (`hi + lo`) WMMA chunkwise WY kernel (`C = 32` or `64`, `State = 128`, `Heads = 48`):
     - **Step 1 (Fused `conv1d + prepare`)**: Fuse `conv1d_chunk_f32_kernel` + `gdn_prepare_splitreg_f32_kernel` so L2-normalized `q`, `k`, `decay`, `beta`, and `v` are produced directly from raw `pf.qkv` without writing a `21 MiB` intermediate `pf.conv` buffer (`conv1d_state_f32_kernel` remains a tiny 3-row trailing copy).
     - **Step 2 (Chunkwise triangular `M^-1` and `Z`)**: Compute `K K^T` and `Q K^T` (`C × C` per chunk) via `v_wmma_f32_16x16x16_bf16` over `hi + lo` BF16-split operands and invert `M = I + strictLower(beta * K K^T)` in registers/LDS per warp.
     - **Step 3 (WMMA state scan + fused gated RMSNorm)**: Walk chunks in order per head, computing `K S_0`, `S_C = exp(g_c) S_0 + K^T U`, and `O = exp(g) (Q S_0 + Z U)` via `hi + lo` BF16-split WMMA (`2` WMMA passes: `hi × hi` + `hi × lo + lo × hi` for FP32-grade accuracy with zero state drift across 8192 tokens), and apply per-head RMSNorm + `Sigmoid(z)` gate in the epilogue before writing `pf.gdnNorm` directly.
   - Keep `gdn_chunk_prepared_f32_kernel` as the clean fallback for non-`gfx1151` targets, `rows < 64`, or `Options.LegacyDeltaNet`.
2. **Numerical verification**:
   - Check state and output error against scalar FP32 GDN (`max_abs <= 1e-4` over 512 and 8192 steps, zero drift across 16 chunks of 512 tokens) before enabling by default in `plan_qwen4exp_prefill.go`.

### 2.2 4-row exact-union sparse QSA (`60.3 -> <= 28 ms`) + 12-head dense QSA (`9.58 -> <= 4.8 ms`)

1. **`kernels/hip/attention/qsa.hip` — 4-row exact-union native WMMA sparse QSA**:
   - First run a quick interleaved position sweep (`pos = 2048, 4096, 7680`) comparing `P5a rocWMMA` vs `P5b native` to establish the exact baseline per position.
   - Launch `attention_sparse_wmma_union4<DType>` with `grid = (kv_heads, (rows + 3) / 4)` (`2 × 128 = 256` blocks at 512 rows, 4 consecutive rows `r0..r0+3` per block):
     - **Depth-independent streaming 4-way sorted union in LDS (zero extra kernel)**: Since `indexer_select` writes each row's `selected[0..budget-1]` in strictly ascending block order, maintain 4 cursors over the 4 sorted lists (`<= 512` entries each, `8 KiB` in LDS) and pop the minimum `block_id` 4 union blocks (`16` tokens) at a time with its 4-bit `row_mask`. This is `O(budget)` in LDS and completely independent of total KV depth up to 262k tokens (no `O(full)` bitmask limit), while sharing one `paged_row` lookup across all `ratio = 4` consecutive tokens (removing 3/4 of redundant page-table lookups).
     - **Shared KV staging + `uint4` V loads**: Stage 4 union blocks (`16` tokens) of K once (`uint4`), score all 4 query rows (`4 × 12 = 48` heads) via `v_wmma_f32_16x16x16_f16_w32`, mask any `(row, block)` whose `row_mask` bit is 0 to `-INFINITY` before online softmax, then stage V with **`uint4` (16-byte) vectorized loads** and accumulate PV for all 4 rows.
     - Keep VGPR count **`<= 128`** (`0` spills) so at least 2 waves/SIMD stay resident.
     - Handle the partial tail (`visible % 4` uncompleted tokens) cleanly per row with exact causal visibility.
   - Preserve exact boundary behavior at `2051, 2052, 2053, 2113, 4096, 8192` tokens across `F16`, `F32`, and `Q8_0` KV.
2. **`kernels/hip/prefill/attention_wmma.hip` — 12-head shared-KV dense QSA**:
   - Specialize the `allow_ratio12` path (`heads / kv_heads == 12`, `head_dim == 256`) so one workgroup stages each 16-key K/V tile **once** and serves all 12 query heads (3 waves/groups sharing the same LDS K/V tile) instead of launching 3 independent blocks that re-read K/V 3×.

### 2.3 Lightweight side-stream overlap (`-15 ~ -22 ms`, HIP-Graph compatible)

1. **`backend/hip/bridge/yuuka_hip.h`, `backend/hip/bridge/bridge.cpp`, `backend/hip/hip.go`**:
   - Pre-allocate one secondary `hipStream_t side_stream` + reusable `hipEvent_t fork_event, join_event` inside the device/plan executor **before** any `hipStreamBeginCapture` (never lazily created mid-capture; destroyed cleanly on close).
   - Add three optional execution flags on `yuuka_op.flags` (bits `0x200u / 0x400u / 0x800u`, zero new op codes, zero impact on existing ops):
     - `YUUKA_OP_FLAG_SIDE_FORK = 0x200u`: records `fork_event` on primary `stream`, waits on `side_stream`, and executes this op (and contiguous ops with `YUUKA_OP_FLAG_SIDE_STREAM = 0x400u`) on `side_stream`.
     - `YUUKA_OP_FLAG_SIDE_JOIN = 0x800u`: records `join_event` on `side_stream` and inserts `hipStreamWaitEvent(stream, join_event, 0)` before executing this op on primary `stream`.
   - **Capture & tail safety invariants**: Validate at plan-build / capture time that every `YUUKA_OP_FLAG_SIDE_FORK` matches a `YUUKA_OP_FLAG_SIDE_JOIN` strictly before `MarkTail()` (so `run_tail == 0` never leaves an unjoined side branch) and before `hipStreamEndCapture`. Because HIP Graph capture (`hipStreamCaptureModeThreadLocal`) natively tracks cross-stream `hipEventRecord` + `hipStreamWaitEvent` dependencies, **both direct execution and HIP Graph replay work identically with zero host synchronization**!
   - When profiling (`r.ProfileChunk` with per-op events) or when `Options.DisableSideStream` is set, ignore side-stream flags and run strictly serially so attribution timings remain exact and unskewed.
2. **`engine/gpu/qwen4_prefill.go`, `engine/gpu/plan_qwen4exp_prefill.go`**:
   - Allocate dedicated `pf.shexpQ8` (`rows * shared` = `320 KiB` at 512 rows) and `pf.shexpDS` (`rows * (shared / 32) * 8` = `80 KiB`; **`400 KiB` total**) so `ffn_down_shexp` (`plan_qwen4exp_prefill.go:506`) never overwrites `pf.xQ8`/`pf.xDS` while `moe_gate_up_mmq` reads them.
   - Mark exactly **two** verified race-free parallel regions per layer:
     1. **MoE sublayer**: Emit `AddQuantizeQ8_1At(pf.subIn)` on primary `stream` **before** `FORK` so both `moe_gate_up_mmq` (primary) and `ffn_gate_shexp + ffn_up_shexp` (side) read `pf.xQ8`/`pf.xDS` read-only; then run `ffn_gate_shexp + ffn_up_shexp + silu_mul + quantize(pf.shexpQ8/DS) + ffn_down_shexp` on `side_stream` overlapping `moe_route + moe_gate_up_mmq + moe_down_mmq` on primary `stream`, joining before `moe_reduce_add` / `moe_shared_add`.
     2. **GDN sublayer**: Emit `AddQuantizeQ8_1At(pf.subIn)` on primary `stream` **before** `FORK` so `attn_qkv` (primary) and `attn_gate` (side) share `pf.xQ8`/`pf.xDS` read-only (`ssm_alpha`/`ssm_beta` read FP32 `pf.subIn` read-only); then run `attn_gate + ssm_alpha + ssm_beta` on `side_stream` overlapping `attn_qkv + conv1d` on primary `stream`, joining before `recurrent_chunk`.

### Tests

- **`tests/hip/prefill_test.cpp`**: Unit tests for BF16-split WMMA chunkwise GDN (`rows = 64, 73, 347, 512, 1024`, `48` heads, `state = 128`, `GateSigmoid`) against scalar FP32 reference (`max_abs <= 1e-4` on output and final recurrent state).
- **`tests/hip/qsa_test.cpp`**: Unit tests for 4-row exact-union sparse QSA across `2051, 2052, 2053, 2113, 4096, 8192` visible tokens, irregular `rows = 64, 73, 347, 512`, `F16 / F32 / Q8_0` KV, and 12-head dense QSA parity against CPU reference.
- **`tests/hip/abi_test.cpp` & `engine/gpu/qwen4_test.go`**: Side-stream fork/join direct + HIP Graph capture/replay bitwise-parity test (verifying `side_stream` ON matches `side_stream` OFF).

---

## 3. Final interleaved acceptance criteria (`AI` container)

Run the full acceptance protocol on `AI` (`gfx1151`, ROCm 10.1, F16 KV, `chunk = 512`, single request, no prefix hit, host logits returned, profiler disabled):

1. **Build & regression suites**:
   - Clean Release CMake build (`0` warnings) + `ctest --test-dir build --output-on-failure` all pass.
   - `go build`, `go vet`, `go test -count=1 -race` (CPU + HIP), `TestRealQwen4ExpGPU(Decode|Prefill)` (`16/16` decode, bitwise graph logits, `2060`-token eviction, zero `blk.47` crop delta), `qwen35` and `qwen35moe` regressions pass with zero skips and zero weakened tolerances.
   - HIP Graph replay (`--graph`) activates at `512` and `8192` tokens and matches direct execution `64/64` + final argmax.
2. **Stage attribution gates (serial mode, `side_stream` off)**:
   - `recurrent_chunk` (512 rows, 36 layers): **`<= 26 ms`** (down from `48.4 ms`);
   - Sparse `qsa_attention` (512 rows at `pos = 7680`): **`<= 30 ms`** (down from `60.3 ms`, beating `strix` `60.7 ms` by `> 2×`);
   - Dense `qsa_attention` (512 rows at `pos = 0`): **`<= 5.0 ms`** (down from `9.58 ms`);
   - Side-stream overlap delta (`OVL` ON vs OFF, uninstrumented 512): **`>= 12 ms`** wall-time reduction with `64/64` parity.
3. **Final interleaved `1.1× strix-llama.cpp` throughput gates (5–7 interleaved rounds of `yuuka` vs `strix`, recording every raw sample, GPU clocks, and temperature)**:
   - **Fixed corpus (`prompt.i32`, all 10 lengths `64/64` greedy match + identical final argmax vs `strix`)**:
     - `73 tok`: **`>= 307 tok/s`** (`>= 1.1× strix` `278.85`),
     - `128 tok`: **`>= 465 tok/s`** (`>= 1.1× strix` `417.24`),
     - `512 tok`: **`>= 900 tok/s`** (`>= 1.1× strix` `791.58`, target `870.74`),
     - `2048 tok`: **`>= 880 tok/s`** (`>= 1.1× strix` `778.05`, target `855.86`),
     - `8192 tok`: **`>= 850 tok/s`** (`>= 1.1× strix` `728.63`, target `801.49`),
     - Plus same-round measured ratio `yuuka / strix >= 1.10` on each canonical length (`128 / 512 / 2048 / 8192`).
   - **Diverse repo-docs corpus (`diverse.i32`, all 8 lengths verified against `yuuka` FP32 reference logit/top-k/PPL + continuous parity checks)**:
     - `347 tok`: **`>= 675 tok/s`** (`>= 1.1× strix` `607.90`),
     - `512 tok`: **`>= 850 tok/s`** (`>= 1.1× strix` `752.72`, target `827.99`),
     - `1337 tok`: **`>= 790 tok/s`** (`>= 1.1× strix` `701.41`, target `771.55`),
     - `8192 tok`: **`>= 760 tok/s`** (`>= 1.1× strix` `662.57`, target `728.83`).
4. **Documentation refresh & hygiene**:
   - Refresh official [docs/benchmarks/qwen3.8_flash_next_iq3_s.md](../../../docs/benchmarks/qwen3.8_flash_next_iq3_s.md) (including 10-length fixed, 8-length diverse, 5–7-round interleaved table, Graph replay, service `chunk = 1024`, prefix-cache TTFT, and full environment/reproduction commands) and [docs/kernels.md](../../../docs/kernels.md).
   - `gofmt`, `git diff --check`, zero CJK characters, zero references to `qwen3.8flash` outside `docs/qwen3.8flash/`.
