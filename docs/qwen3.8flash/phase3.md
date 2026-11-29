# Phase 3 Handoff: HIP Quantization Decoders and Core `qwen4exp` Kernels

## 1. Purpose and Starting State

Phase 1 (`87ba54e`..`68e8f02`) and Phase 2 (`a77e325`..`462948c`) are complete and accepted on the `gfx1151` `AI` container:

- `tensor/` decodes `BF16`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, and `IQ3_XXS` on CPU (`0.0` max abs error against `libggml-base.so` on real shard rows).
- `model/qwen4exp/` implements the complete CPU reference forward pass (`4`-stream HC, `blk.1` PLE, `Sigmoid` GDN, QSA with dual-track paged KV/indexer cache and `YQ4S` snapshots), verified against `/home/kurfuerst/strix-llama.cpp` on the real `79 GiB` `GSQ-RCO-IQ3_S` shards (`TestRealQwen4ExpCPUAlignment`: top-1 `220/220`, FP32 max logit delta `2.83e-4`, max layer relative RMS `4.25e-5` across all 48 layers).
- `backend/hip/` and `kernels/hip/` currently sit at `YUUKA_HIP_ABI_VERSION 14` with full `qwen35` and `qwen35moe` support.

**Phase 3 goal:** Implement every HIP device quantization decoder, new `qwen4exp` operator kernel (`HC`, `PLE`, `QSA`), `Sigmoid` GDN gate mode, and `512`-expert `K = 640` MoE extension on `gfx1151`, expose them through `YUUKA_HIP_ABI_VERSION 15` and the Go `backend/hip` bindings, and verify every kernel in isolation via native CTest and `go test -tags hip ./backend/hip/... ./tensor/...` on the `AI` container.

Read [design.md](design.md) and [AGENTS.md](../../AGENTS.md) before editing code.

---

## 2. Hard Guardrails and Scope Boundaries

1. **Do NOT wire `engine/gpu/` full-model plans yet.** `engine/gpu/model.go`, `engine/gpu/plan_qwen4exp.go`, `engine/gpu/session.go`, and `serving/` belong to Phases 4–6. Preserve existing Go `hip.Plan` method signatures (add new helper methods for new options/ops) so `engine/gpu/` builds and passes all existing tests with **zero edits** in Phase 3.
2. **Keep `docs/qwen3.8flash/` strictly local-only.** Never mention or link `docs/qwen3.8flash/` in `docs/README.md` or any other file outside `docs/qwen3.8flash/`.
3. **English-only repository policy (`AGENTS.md` §12–§13).** All code comments, identifiers, error messages, test output, documentation, and Conventional Commit messages must be in English (`0` non-ASCII CJK characters).
4. **Strict compiler warnings (`CMakeLists.txt:64`).** `libyuuka_hip.so` compiles with `-Wall -Wextra -Werror`. Zero warnings allowed.
5. **No silent fallbacks or relaxed tolerances.** Unsupported dtypes, unaligned widths, undersized buffers, or non-capturable ops must fail explicitly at `yuuka_plan_add` / `yuuka_graph_create`. Do not weaken any existing `qwen35` or `qwen35moe` test.
6. **Role-scoped dtype isolation.** `IQ3_XXS` and `Q2_0` must remain **MoE-only** (plus `yuuka_dequant_f16`): general `GEMV`, `GEMV_BATCH`, `LM_HEAD`, `GEMM`, and `EMBEDDING` must continue rejecting `IQ3_XXS`, `Q2_0`, `IQ2_XXS`, `IQ2_S`, and `IQ3_S`.
7. **All builds and tests run on the `AI` container (`gfx1151`).** Never declare Phase 3 complete without passing CMake Release build, `ctest --test-dir build --output-on-failure` (zero skipped tests), and `go test -tags hip ./tensor/... ./backend/hip/...` on `AI`.

---

## 3. Recommended Two-Slice Commit Plan

Split Phase 3 into two atomic, independently green commit slices (or small logical commits within each slice):

- **Slice 3A (Quantization + HC + `Sigmoid` GDN + MoE + ABI 15):**
  1. Device decoders for `BF16`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `Q2_0` across `quant.cuh`, `iq_decode.cuh`, `gemv_quant.hip`, `lm_head.hip`, `gemv_row.hip`, `wmma_gemm.hip`, `embedding.hip`, `dequant.hip`.
  2. `Sigmoid` GDN gate mode across all 4 device sites (`deltanet.hip`, `norm.hip`, `prefill.hip` ×2).
  3. 4-stream HC kernels (`kernels/hip/ops/hc.hip`, ops `53–57`).
  4. MoE extensions (`moe.hip`, `moe_mmq.hip`, `dispatch.go`): `BF16` shared gate, `MOE_REDUCE_ADD` overwrite mode + `rows=1` generalization, selected-expert tuned decode for `K=640` and new codebooks, 3-pass compact prefix-sum binning, and Int8 WMMA `K % 128 == 0` support for `IQ4_NL`/`Q2_0` + `IQ3_XXS`/`IQ4_XS` staging.
  5. `tensor/dtype.go` (`HIPSupported`, `HIPMoESupported`), C ABI 15 (`yuuka_hip.h`, `bridge.cpp`), Go bridge (`hip.go`, `opinfo.go`, `dispatch.go`), `CMakeLists.txt`, and CTest + Go HIP tests.
- **Slice 3B (PLE + QSA Kernels + CTest):**
  1. PLE kernels (`kernels/hip/ops/ple.hip`, ops `58–60`).
  2. QSA kernels (`kernels/hip/attention/qsa.hip`, ops `61–63`).
  3. C ABI / `bridge.cpp` / `hip.go` / `opinfo.go` wiring + `CMakeLists.txt` + dedicated CTest targets (`hip_ple_correctness`, `hip_qsa_correctness`, `hip_plan_validation` updates).

---

## 4. Detailed Technical Specification

### 4.1 DType Constants, Capability Predicates, and Block Decoders

#### C ABI (`backend/hip/bridge/yuuka_hip.h`) and Go (`tensor/dtype.go`)

Add the five `yuuka_dtype` values matching GGUF / `tensor.DType`:

```c
YUUKA_DTYPE_IQ3_XXS = 18,
YUUKA_DTYPE_IQ4_NL  = 20,
YUUKA_DTYPE_IQ4_XS  = 23,
YUUKA_DTYPE_BF16    = 30,
YUUKA_DTYPE_Q2_0    = 42
```

Update `tensor/dtype.go`:
- `HIPSupported()`: add `BF16`, `IQ4NL`, `IQ4XS` (total 11 general dtypes).
- `HIPMoESupported()`: add `BF16`, `IQ4NL`, `IQ4XS`, `IQ3XXS`, `Q2_0` (all 11 general dtypes plus `IQ2XXS`, `IQ2S`, `IQ3S`, `IQ3XXS`, `Q2_0`).

Update `bridge.cpp` helpers:
- `checked_row_bytes` / `check_gemv_shapes`: add `BF16` (`{1, 2}`), `IQ4_NL` (`{32, 18}`), `IQ4_XS` (`{256, 136}`).
- `check_moe_dtype` / `moe_row_bytes`: add `IQ3_XXS` (`{256, 98}`) and `Q2_0` (`{64, 18}`) in addition to `check_gemv_shapes`.

#### Device Decoder Contracts (`kernels/hip/common.cuh`, `quant.cuh`, `iq_decode.cuh`)

All device decoders must match `tensor/quant.go` and `tensor/iq_tables.go` bit-for-bit on decoded digits and scales:

1. **`BF16` (`{1, 2}`):**
   - Add `load_bf16_device(const void * ptr)` in `common.cuh`: read `uint16_t raw` via `__builtin_memcpy`, return `__uint_as_float(static_cast<uint32_t>(raw) << 16)`.
   - Add to `quant.cuh`: `packed_value`, `decode_span4<YUUKA_DTYPE_BF16>`, `decode_span16<YUUKA_DTYPE_BF16>`, `yuuka_packed_row_bytes`.
2. **`IQ4_NL` (`{32, 18}`):**
   - Constant table `k_values_iq4nl[16]` (signed `int8_t` matching `tensor/iq_tables.go`: `{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}`).
   - Block layout: `d = load_f16_device(blk)` (2 B) + `qs[16]` (16 B). Elements `0..15` use low nibbles `qs[j] & 0xF`; elements `16..31` use high nibbles `qs[j - 16] >> 4`. Value = `d * float(k_values_iq4nl[q])`.
   - Note alignment: row stride is a multiple of `18` bytes (only 2-byte aligned); use `load_u32_pair` / `load_span16` (`__builtin_memcpy`), never unaligned `uint32_t*` casts.
   - Add to `quant.cuh` (`iq4nl_value`, `packed_value`, `decode_span4`, `decode_span16`, `yuuka_packed_row_bytes`) and `iq_decode.cuh` (`iq4nl_span8`, `iq4nl_dot8`, `iq4nl_dot32`).
3. **`IQ4_XS` (`{256, 136}`):**
   - Shares `k_values_iq4nl[16]`.
   - Block layout: `d = load_f16_device(blk)` (2 B), `scales_h` (`uint16_t` at `blk + 2`, 2 B), `scales_l[4]` (`blk + 4`, 4 B), `qs[128]` (`blk + 8`, 128 B = eight 16-byte sub-blocks of 32 values each).
   - For sub-block `ib in 0..7`: `ls = ((scales_l[ib/2] >> (4*(ib&1))) & 0xF) | (((scales_h >> (2*ib)) & 3) << 4)`, `dl = d * float(ls - 32)`. Within the 32-element sub-block `qs + 16*ib`, elements `0..15` use low nibbles and `16..31` use high nibbles.
   - Add to `quant.cuh` (`iq4xs_value`, `packed_value`, `decode_span4`, `decode_span16`, `yuuka_packed_row_bytes`) and `iq_decode.cuh` (`iq4xs_span8`, `iq4xs_dot8`, `iq4xs_dot32`).
4. **`IQ3_XXS` (`{256, 98}`) — MoE + `dequant_f16` only:**
   - Add verbatim `k_iq3xxs_grid[256]` (`uint32_t`, matching `tensor/iq_tables.go`) to `iq_decode.cuh`, reusing `k_ksigns_iq2xs[128]`.
   - Block layout: `d = load_f16_device(blk)` (2 B), `qs[64]` (`blk + 2`, 64 B: 8 bytes per 32-value sub-block, each byte indexes a 4-value `k_iq3xxs_grid` entry), `scales_and_signs[32]` (`blk + 66`, 32 B: one `uint32_t aux32` per 32-value sub-block via `__builtin_memcpy` since `98` B is 2-byte aligned!).
   - For sub-block `ib32 in 0..7`: `db = d * (0.5f + float(aux32 >> 28)) * 0.5f`. Each 8-value group `l in 0..3` uses `grid0 = k_iq3xxs_grid[qs[8*ib32 + 2*l]]` (4 bytes), `grid1 = k_iq3xxs_grid[qs[8*ib32 + 2*l + 1]]` (4 bytes), and `signs = k_ksigns_iq2xs[(aux32 >> (7*l)) & 127]`. Signed int8 digits are `±grid_byte` with magnitudes from the codebook (up to `62`); scale is `db` (per-32, no minimum).
   - Implement `iq3xxs_value`, `iq3xxs_span8`, `iq3xxs_dot8`, `iq3xxs_dot32` in `iq_decode.cuh`.
5. **`Q2_0` (`{64, 18}`) — MoE + `dequant_f16` only:**
   - Block layout (verified against `tensor/quant.go:82-90`): `d = load_f16_device(blk)` (2 B) + `qs[16]` (`blk + 2`, 16 B = 64 two-bit values). Element `j in 0..63` reads `q = (qs[j/4] >> (2 * (j % 4))) & 3`.
   - Signed int8 digit is `int(q) - 1` in `{-1, 0, +1, +2}`; value = `d * float(int(q) - 1)`. Scale is `d` per 64 values (written to both 32-value scale halves in `q2_0_dot32`, no minimum).
   - Note alignment: `18` B stride is 2-byte aligned; use `__builtin_memcpy` / `load_u32_pair`.
   - Implement `q2_0_value`, `q2_0_span8`, `q2_0_dot8`, `q2_0_dot32` in `iq_decode.cuh`.

---

### 4.2 Dense Kernels (`gemv_quant`, `lm_head`, `gemv_row`, `wmma_gemm`, `embedding`, `dequant`)

1. **`kernels/hip/gemv/gemv_quant.hip`:**
   - Add `BF16`, `IQ4_NL`, and `IQ4_XS` to both single-row `launch_gemv_*` and batched `launch_gemv_batch_*`, and update **both** the plan-op dispatch switches and the standalone `yuuka_gemv` / `yuuka_gemv_batch` C API switches in `bridge.cpp`.
   - Must handle non-256-multiple `n_in` cleanly: specifically `n_in = 320` (`BF16`, HC `gate_up`) and `n_in = 640` (`IQ4_NL`, `BF16`, shared expert `down`).
2. **`kernels/hip/gemm/lm_head.hip` and `kernels/hip/gemv/gemv_row.hip`:**
   - Instantiate `YUUKA_DTYPE_BF16`, `YUUKA_DTYPE_IQ4_NL`, and `YUUKA_DTYPE_IQ4_XS` in `lm_head_kernel`, `gemv_row_kernel`, `gemv_row_pair_kernel`, and `gemv_row_available`.
   - Update `SelectLMHeadPath` in `backend/hip/dispatch.go` to include `tensor.BF16`, `tensor.IQ4NL`, `tensor.IQ4XS`.
   - Dense `YUUKA_GEMM_PATH_MMQ` (`mmq_gemm.hip`) and `YUUKA_OP_GEMV_Q8_1` (`gemv_i8.hip`) do **not** need `BF16`, `IQ4_NL`, or `IQ4_XS` (dense projections for those dtypes use FP32 streaming/per-row GEMV and FP16-operand WMMA GEMM).
3. **`kernels/hip/gemm/wmma_gemm.hip`:**
   - Add `YUUKA_DTYPE_BF16` (in the dense `F32`/`F16` branch of `load_b_tile`), `YUUKA_DTYPE_IQ4_NL`, and `YUUKA_DTYPE_IQ4_XS` (in `decode_span<DType, Span>`) and `launch_gemm_wmma_f32out` / `launch_gemm_wmma_swiglu_f32out` (converting weights and FP32 activations to FP16 operands with FP32 WMMA accumulation, matching existing `F16`/`Q4_0`/`Q8_0` precision rules).
   - Verify `n_in = 320` (`BF16`) and `n_in = 640` (`IQ4_NL`, `BF16`) work without out-of-bounds reads when `n_in % BlockK != 0` or `n_in % 256 != 0`.
4. **`kernels/hip/embedding/embedding.hip` & `kernels/hip/prefill/prefill.hip` (`embedding_batch`):**
   - Already call `packed_value`; verify `bridge.cpp` validators accept `BF16`, `IQ4_NL`, `IQ4_XS` (so `token_embd.weight` `IQ4_XS` `[2560, 248320]` works on both `YUUKA_OP_EMBEDDING` static/dynamic and `YUUKA_OP_EMBEDDING_BATCH`).
5. **`kernels/hip/gemm/dequant.hip`:**
   - Extend `launch_dequant_f16` and `validate_dequant_plan_op` to accept `IQ3_XXS` (`n_in % 256 == 0`), `IQ4_XS` (`n_in % 256 == 0`), `IQ4_NL` (`n_in % 32 == 0`), and `Q2_0` (`n_in % 64 == 0`), in addition to existing `Q4_K`/`Q5_K`/`Q6_K`/`IQ2_XXS`/`IQ2_S`/`IQ3_S`.
   - Note: update `row_stride(dtype, n_in)` in `dequant.hip` to compute `(n_in / 32) * 18` for `IQ4_NL` and `(n_in / 64) * 18` for `Q2_0` instead of assuming `n_in / 256` for every dtype.

---

### 4.3 `Sigmoid` Gated DeltaNet Mode (All 4 Kernel Sites)

Define gate activation constants in `yuuka_hip.h`:

```c
#define YUUKA_GATE_SILU    0u
#define YUUKA_GATE_SIGMOID 1u
```

Wire the gate selector cleanly with zero-default backwards compatibility (reject any value `> 1` with `YUUKA_ERR_INVALID_ARGUMENT`):

1. **`YUUKA_OP_GATED_RMSNORM`** (`kernels/hip/ops/norm.hip:161`): selector in `op.u[0]`.
2. **`YUUKA_OP_RECURRENT_TOKEN`** (`kernels/hip/ssm/deltanet.hip:127`): selector in `op.u[0]`.
3. **`YUUKA_OP_RECURRENT_CHUNK`** (`kernels/hip/prefill/prefill.hip`): selector in `op.u[1]` (`op.u[0]` is `conv_kernel`). Must propagate to **both**:
   - `gdn_norm_gate_rows_f32_kernel` (`prefill.hip:601`, used when `state_size == 128` across triangular, prepared, and split-register paths);
   - `gdn_chunk_f32_kernel` (`prefill.hip:379`, generic fallback for `state_size != 128`).

Formula per gate mode:
- `YUUKA_GATE_SILU (0)`: `g / (1.0f + expf(-g))`
- `YUUKA_GATE_SIGMOID (1)`: `1.0f / (1.0f + expf(-g))`

Go bridge (`backend/hip/hip.go`): keep existing `AddGatedRMSNorm`, `AddRecurrentToken`, `AddRecurrentChunk*` unchanged (passing `0 = SiLU`) and add explicit `GateSiLU = 0`, `GateSigmoid = 1` constants plus `AddGatedRMSNormWithGate`, `AddRecurrentTokenWithGate`, `AddRecurrentChunkWithGate` (or a `gate uint32` variant matching existing naming).

---

### 4.4 Four-Stream Hyper-Connections (`kernels/hip/ops/hc.hip`)

Add `kernels/hip/ops/hc.hip` to `CMakeLists.txt` (`yuuka_hip`). All five ops are token/position-independent (`op_is_graph_capturable == true`) and handle both `rows == 1` (decode) and `rows > 1` (prefill). Formulas must match `model/qwen4exp/hc.go` verbatim:

| Op Code | Name | Buffers | Dimensions / Params | Semantics |
| ---: | --- | --- | --- | --- |
| `53` | `YUUKA_OP_HC_REPLICATE` | `buf0` src `[rows, hidden]`, `buf1` dst `[rows, streams, hidden]` | `n={hidden, streams, rows}` | `dst[(r*streams + s)*hidden + c] = src[r*hidden + c]` |
| `54` | `YUUKA_OP_HC_NORM` | `buf0` src `[rows, streams, hidden]`, `buf1` weight `[streams, hidden]`, `buf2` dst `[rows, streams, hidden]` | `n={hidden, streams, rows}`, `f[0]=eps` | Independent RMSNorm per `(r, s)`: `dst[r,s,c] = src[r,s,c] * rsqrt(mean(src[r,s,:]^2) + eps) * weight[s,c]` (in-place `dst == src` allowed) |
| `55` | `YUUKA_OP_HC_SCALE_SILU` | `buf0` x `[elements]` (in-place) | `n={elements}`, `f[0]=scale` | `v = x[i] * scale; x[i] = v / (1.0f + expf(-v))` |
| `56` | `YUUKA_OP_HC_READ_MIX` | `buf0` norm `[rows, streams, hidden]`, `buf1` gate `[rows, streams, hidden]`, `buf2` out `[rows, hidden]` | `n={hidden, streams, rows}` | `out[r,c] = (1.0f / streams) * sum_{s=0..streams-1} norm[r,s,c] * sigmoid(gate[r,s,c])` |
| `57` | `YUUKA_OP_HC_WRITE_COMBINE` | `buf0` residual `[rows, streams, hidden]` (in-place), `buf1` sub_out `[rows, hidden]`, `buf2` inject `[rows, streams]` | `n={hidden, streams, rows}` | `w = 2.0f * sigmoid(inject[r,s] / streams); residual[r,s,c] += w * sub_out[r,c]` |

Buffer offsets `off[0..2]` should be honored on all five ops (aligned to 4 bytes) so cropped `blk.47` (`rows = 1` at the last row offset) works directly in Phase 5.

---

### 4.5 MoE Extensions (`kernels/hip/moe/moe.hip`, `moe_mmq.hip`, `backend/hip/dispatch.go`)

1. **`BF16` Shared-Expert Gate (`YUUKA_OP_MOE_SHARED_ADD`):**
   - `op.u[0]` selects the gate vector dtype: `YUUKA_DTYPE_F32` (`0`, default) or `YUUKA_DTYPE_BF16` (`30`); reject any other value with `YUUKA_ERR_UNSUPPORTED`.
   - Validate `gate_bytes = hidden * (dtype == BF16 ? 2 : 4)`.
   - In `moe_shared_add_kernel`, read `gate[i]` via `load_bf16_device` when `dtype == BF16` and accumulate the dot product in FP32.
2. **`YUUKA_OP_MOE_REDUCE_ADD` Overwrite Mode and `rows == 1` Generalization:**
   - `op.u[0]`: `0` = accumulate `x[r,c] += sum_slot w * expert_out` (legacy default); `1` = overwrite `x[r,c] = sum_slot w * expert_out` (avoids 48 `hipMemsetAsync` launches per step when writing `qwen4exp` sub-layer scratch); reject `> 1`.
   - Generalize the one-lane-per-column decode path (`moe_reduce_add_one_8_kernel`) to cover `rows == 1 && hidden % 32 == 0 && used <= 16` (covering both `qwen35moe`'s `(8, 2048)` and `qwen4exp`'s `(10, 2560)` with `80` Wave32 blocks).
3. **Selected-Expert Decode (`moe_gate_up_selected` / `moe_down_selected`):**
   - Extend `MoeCodebook` and `moe_span8` / `moe_packed_value` with `IQ3XXS`, `IQ4NL`, `IQ4XS`, `Q2_0`.
   - Extend `moe_gate_up_selected_tuned_kernel` to trigger on `rows == 1 && hidden % 256 == 0` for all codebook types (`IQ2_XXS`, `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `Q2_0`), covering `(used=10, hidden=2560, ffn=640)`.
   - Fix `moe_down_selected_tuned_kernel` to handle `ffn % 256 != 0 && ffn % 8 == 0` (specifically `ffn = 640 = 2*256 + 128`): loop `for (int64_t base = 0; base < ffn; base += kStepK)` and guard each lane with `if (idx + kLaneValues <= ffn)` (inactive lanes on the trailing 128-element step simply add `0.0f` before `warp_reduce_sum`). Trigger on `rows == 1 && ffn % 8 == 0` for all codebook types (`IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `Q2_0`).
4. **Compact Prefix-Sum Prefill Binning (Optional `offsets` Buffer, Backwards-Compatible):**
   - In `YUUKA_OP_MOE_ROUTE`: accept an optional `buf[7] = offsets` (`int32[experts]`).
     - When `buf[7] == nullptr`: keep existing legacy `[experts, rows * used]` sparse buckets untouched.
     - When `buf[7] != nullptr`: `assign_rows` (`buf[4]`), `assign_slots` (`buf[5]`), and `assign_weights` (`buf[6]`) only require `rows * used` elements (`~120 KiB` vs `60 MiB` at `1024` rows, `512` experts, top-`10`). Execute three barrier-free launches on `stream` with zero extra scratch buffers:
       1. `hipMemsetAsync(counts, 0, experts * 4, stream)` + **Pass 1 (`moe_route_count_kernel`)**: warp-per-row top-`k` + softmax, writing `ids`, `weights`, and `atomicAdd(counts + expert, 1)`.
       2. **Pass 2 (`moe_route_prefix_sum_kernel`, 1 block, up to 1024 experts)**: exclusive prefix sum of `counts[0..experts-1]` into `offsets[0..experts-1]`, AND resets `counts[e] = 0`.
       3. **Pass 3 (`moe_route_scatter_kernel`)**: over `rows * used` assignments, reads `e = ids[idx]`, claims `dst = offsets[e] + atomicAdd(counts + e, 1)`, writes `assign_rows[dst]`, `assign_slots[dst]`, `assign_weights[dst]`. When Pass 3 completes, `counts[e]` is automatically restored to the exact per-expert hit count!
   - In `YUUKA_OP_MOE_GATE_UP` (`buf[8]`), `YUUKA_OP_MOE_DOWN` (`buf[6]`), `YUUKA_OP_MOE_GATE_UP_Q8` (`buf[9]`), `YUUKA_OP_MOE_DOWN_Q8` (`buf[7]`), `YUUKA_OP_MOE_GATE_UP_MMQ` (`buf[9]`), and `YUUKA_OP_MOE_DOWN_MMQ` (`buf[7]`): accept an optional `offsets` buffer (`int32[experts]`).
     - When `offsets != nullptr`: validator requires `assign_rows`/`assign_slots` to hold at least `rows * used` int32s (instead of `experts * rows * used`), and each kernel computes `const int64_t bucket = offsets != nullptr ? static_cast<int64_t>(offsets[expert]) : static_cast<int64_t>(expert) * rows * used;`.
5. **Int8 WMMA MoE (`kernels/hip/moe/moe_mmq.hip`) + Dispatch (`backend/hip/dispatch.go`):**
   - Scope note: `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, and `Q2_0` are required in **selected-expert decode**, **FP32 grouped**, **Int8 WMMA (`MOE_GATE_UP_MMQ` / `MOE_DOWN_MMQ`)**, and **`yuuka_dequant_f16`**; they do **not** need to be added to the legacy `dp4a` `MOE_GATE_UP_Q8` / `MOE_DOWN_Q8` kernels (which remain `IQ2_XXS`/`IQ2_S`/`IQ3_S` only, while still accepting optional `offsets` in `buf[9]`/`buf[7]` for uniform compact-binning support).
   - Add `YUUKA_DTYPE_IQ3_XXS`, `YUUKA_DTYPE_IQ4_NL`, `YUUKA_DTYPE_IQ4_XS`, and `YUUKA_DTYPE_Q2_0` to `stage_iq_weights` (all four produce signed `int8_t` digits, have no minimum term, and use per-32 scales; `Q2_0` writes the same FP16 block scale `d` for both 32-value halves of its 64-value block).
   - Instantiate `YUUKA_MOE_MMQ_CASE` for tiles `16, 32, 64, 128` for all four new dtypes.
   - **Critical `K = 640` alignment relaxation:**
     - `n_in` block alignment rule for `check_moe_mmq_dtype(n_in, dtype)` in `bridge.cpp` and `MoEMMQMinK(dtype)` in `backend/hip/dispatch.go`:
       - `IQ4_NL` (`32`-block) and `Q2_0` (`64`-block): require `n_in % 128 == 0` (admitting `expert_ffn = 640 = 5 * 128`, matching `kStepK = 128` / `64`!).
       - `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_XS` (`256`-block): keep `n_in % 256 == 0`.
     - Output alignment remains `n_out % 128 == 0` (which both `ffn = 640` and `hidden = 2560` satisfy).
     - Note block lookup inside `stage_iq_weights`:
       - For `IQ4_NL`: `blk = row_ptr + (k / 32) * 18` (`j = 0`).
       - For `Q2_0`: `blk = row_ptr + (k / 64) * 18`, `j = k % 64` (`0` or `32`).
       - For `256`-block dtypes (`IQ2_XXS`, `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_XS`): `blk = row_ptr + (k / 256) * kBlockBytes`, `j = k % 256`.
     - Update `MoEMMQDType` and `SelectMoEPrefillPath` in `backend/hip/dispatch.go` (and `dispatch_test.go`) to include `IQ3XXS`, `IQ4NL`, `IQ4XS`, `Q2_0` and check `nIn % MoEMMQMinK(dtype) == 0`.

---

### 4.6 Per-Layer Embedding (`kernels/hip/ops/ple.hip`)

Add `kernels/hip/ops/ple.hip` to `CMakeLists.txt` (`yuuka_hip`). All three ops are token/position-independent (`op_is_graph_capturable == true`), support both `rows == 1` and `rows > 1`, and match `model/qwen4exp/ple.go` verbatim:

| Op Code | Name | Buffers | Dimensions / Params | Semantics |
| ---: | --- | --- | --- | --- |
| `58` | `YUUKA_OP_PLE_DEQUANT` | `buf0` staged packed rows `[rows, cols]`, `buf1` dst `F32[rows, cols]` | `n={cols, rows}`, `u[0]=dtype` | Unpack packed rows (`IQ4_NL`, `BF16`, `F16`, or `F32`; reject others; validate `cols` against block layout) into FP32. For `GSQ-RCO-IQ3_S`, `cols = 16 * 160 = 2560` (`1440` B/row in `IQ4_NL`). |
| `59` | `YUUKA_OP_PLE_GATE_MUL` | `buf0` keys_norm `[rows, streams, hidden]`, `buf1` queries_norm `[rows, streams, hidden]`, `buf2` values `[rows, hidden]`, `buf3` gated_out `[rows, streams, hidden]` | `n={hidden, streams, rows}` | For each `(r, s)`: `dot = sum_c(keys[r,s,c] * queries[r,s,c]) / sqrtf(float(hidden))`. If `dot == 0.0f`, `g = 0.5f`; else `mag = sqrtf(fmaxf(fabsf(dot), 1e-6f))`, `g = sigmoid(dot < 0.0f ? -mag : mag)`. Write `gated_out[r,s,c] = g * values[r,c]`. |
| `60` | `YUUKA_OP_PLE_CONV_ADD` | `buf0` residual `[rows, width]` (in-place), `buf1` gated `[rows, width]`, `buf2` conv_in `[rows, width]`, `buf3` conv_state `[(kernel-1)*dilation, width]` (in-place), `buf4` conv_weights `[width, kernel]` (`F16` or `F32`) | `n={width, rows, kernel, dilation}`, `u[0]=weight_dtype` (`F16` or `F32`) | Causal dilated depthwise conv1d + `SiLU` + double skip-add (`residual += gated + silu(conv_sum)`) + rolling history shift. |

**Exact `YUUKA_OP_PLE_CONV_ADD` layout and race-free multi-row algorithm:**
- Require `kernel >= 2`, `dilation >= 1`, `hist_len = (kernel - 1) * dilation`.
- `conv_weights` layout is `[width, kernel]` contiguous per channel (`w[c * kernel + tap]`), matching `model/qwen4exp/ple.go:104` and GGUF `ple_conv1d.weight` (`[4, 10240]`).
- `conv_state` layout is `[hist_len, width]` row-major by time step (`0` = oldest = `-hist_len` steps ago, `hist_len - 1` = most recent = `-1` step ago), matching `model/qwen4exp/ple.go:107` so Phase 4 snapshots require zero transpose.
- For row `r in 0..rows-1` and channel `c in 0..width-1`:
  - Tap `t in 0..kernel-1` reads logical time index `src_t = r - (kernel - 1 - t) * dilation`:
    - If `src_t < 0`: value = `conv_state[(hist_len + src_t) * width + c]`
    - If `src_t >= 0`: value = `conv_in[src_t * width + c]`
  - `conv_sum = sum_{t=0..kernel-1} w(c, t) * val(t)` (F16 weight cast to FP32 before FMA).
  - `residual[r * width + c] += gated[r * width + c] + silu(conv_sum)`.
- **Race-free state update (two launches when `rows > 1`, or single launch when `rows == 1`):**
  1. Launch 1 computes all `(r, c)` outputs reading immutable `conv_state` + `conv_in` (full `(rows, width)` parallelism, zero inter-row data hazard).
  2. Launch 2 shifts `conv_state` in-place safely (using one thread per channel `c` looping `step = 0..hist_len-1` forward): for each `step in 0..hist_len-1`, logical source index is `src = rows - hist_len + step`; if `src < 0`, read `conv_state[(hist_len + src) * width + c]` (always `>= step`, so forward loop is in-place safe!), else read `conv_in[src * width + c]`.
  - Verify in CTest that running `rows = 1` repeated `N` times is bitwise/FP32 identical (`<= 1e-6`) to running arbitrary chunk splits (e.g., `2 + 5 + 1 + 11`)!

---

### 4.7 Qwen Sparse Attention (`kernels/hip/attention/qsa.hip`)

Add `kernels/hip/attention/qsa.hip` to `CMakeLists.txt` (`yuuka_hip`). All math must match `model/qwen4exp/qsa.go` verbatim.

| Op Code | Name | Graph-Capturable? | Buffers | Dimensions / Params |
| ---: | --- | --- | --- | --- |
| `61` | `YUUKA_OP_QSA_INDEXER_WRITE` | `rows == 1` (`true`, reads `dynamic[1]` as `position`); `rows > 1` (`false`) | `buf0` raw_k `[rows, idx_dim]`, `buf1` k_norm `[idx_dim]`, `buf2` tail_raw `[ratio-1, idx_dim]`, `buf3` idx_pool (paged `F16` or `F32`), `buf4` block_table `[ceil(capacity/block_size)]` | `n={idx_dim, rot_dim, ratio, rows, displacement}`, `u={block_size, capacity, pool_dtype, 0}`, `f={eps, rope_base}` |
| `62` | `YUUKA_OP_QSA_SELECT` | `rows == 1` (`true`, reads `dynamic[1]` as `position`); `rows > 1` (`false`) | `buf0` idx_q `[rows, idx_heads, idx_dim]`, `buf1` idx_pool (paged `F16` or `F32`), `buf2` block_table, `buf3` selected_blocks `int32[rows, budget]`, `buf4` score_scratch `F32[strip_rows, max_blocks]` | `n={idx_heads, idx_dim, ratio, budget, rows, displacement}`, `u={block_size, capacity, pool_dtype, strip_rows}` |
| `63` | `YUUKA_OP_QSA_ATTENTION` | `rows == 1` (`true`, reads `dynamic[1]` as `position`); `rows > 1` (`false`) | `buf0` q_gated `[rows, heads, 2*head_dim]`, `buf1` k_pool, `buf2` v_pool, `buf3` out `[rows, heads, head_dim]`, `buf4` block_table, `buf5` selected_blocks `int32[rows, budget]`, optional `buf6` split_scratch | `n={kv_heads, heads, head_dim, ratio, budget, rows}`, `u={block_size, capacity, pool_dtype, displacement}`, `f[0]=scale` |

**Validation & Exact Algorithmic Contracts:**

1. **Shared paging invariant:** Validate `block_size > 0 && ratio > 0 && block_size % ratio == 0` (`qwen4exp` uses `block_size = 16, ratio = 4` -> `4` compressed indexer blocks per page). Physical indexer row for logical block `b`:
   ```cpp
   const int blocks_per_page = block_size / ratio;
   const int page = block_table[b / blocks_per_page];
   const int idx_row = page * blocks_per_page + (b % blocks_per_page);
   ```
   `idx_pool` accepts `YUUKA_DTYPE_F16` or `YUUKA_DTYPE_F32` (reject others). `k_pool`/`v_pool` accept `F32`, `F16`, or `Q8_0` (using `kv.cuh`).
2. **`YUUKA_OP_QSA_INDEXER_WRITE` (`61`):**
   - Validate `ratio >= 2`, `block_size % ratio == 0`, `rot_dim > 0 && rot_dim <= idx_dim && rot_dim % 2 == 0`, `rows >= 1`, `capacity >= block_size`, and `tail_raw` holds at least `(ratio - 1) * idx_dim` floats.
   - First token position is `start_pos = position + displacement` (with `start_pos + rows <= capacity` checked at execute time when `dynamic == nullptr`; when `dynamic != nullptr`, `rows == 1` and `p = dynamic[1] + displacement`).
   - Order of compression for each completed block `b` covering positions `[b*ratio .. b*ratio + ratio - 1]`:
     1. Elementwise mean of the `ratio` raw K vectors: `mean[d] = (1.0f / ratio) * sum_{o=0..ratio-1} raw(b*ratio + o, d)`, where `raw(p, d)` comes from `tail_raw[(p % ratio) * idx_dim + d]` if `p < start_pos`, or `raw_k[(p - start_pos) * idx_dim + d]` if `p >= start_pos`.
     2. `RMSNorm` with `k_norm` (`eps`): `mean[d] *= rsqrt(mean(mean^2) + eps) * k_norm[d]`.
     3. Standard half-split NeoX RoPE (`rot_dim`, `rope_base`, matching `kernels/hip/ops/rope.hip`) evaluated at **block start position `b * ratio`** (NOT per-token position!).
     4. Store into `idx_pool` at `idx_row` (`F16` or `F32`).
   - After all completed blocks are written (in a separate launch for `rows > 1` so block compression reads unmodified `tail_raw`, or single branch for `rows == 1`): update `tail_raw[0 .. new_tail - 1]` where `new_tail = (start_pos + rows) % ratio`.
   - For `rows == 1` (`dynamic != nullptr`): single-block kernel reads `p = dynamic[1] + displacement`; if `p % ratio < ratio - 1`, copies `raw_k` to `tail_raw[p % ratio]`; else averages `tail_raw[0..ratio-2]` + `raw_k`, applies `k_norm` + RoPE at `p - (ratio - 1)`, and writes `idx_pool`.
3. **`YUUKA_OP_QSA_SELECT` (`62`):**
   - For query row `r in 0..rows-1`, query position is `p = start_pos + r`, and the number of causally visible completed blocks is `full_blocks = (p + 1) / ratio`.
   - Validate `ratio >= 1`, `block_size % ratio == 0`, `capacity % ratio == 0`, `max_blocks = capacity / ratio >= 1`, `budget >= 1`, `rows >= 1`, `1 <= strip_rows <= rows` (default `min(rows, 16)` in Go helper), and `buf[4]` (`score_scratch`) non-null holding at least `strip_rows * max_blocks` floats (bounding scratch to `<= 4 MiB` even at `256K` context!).
   - Loop over strips `r0 = 0; r0 < rows; r0 += strip_rows` (for `rows == 1` with `dynamic != nullptr`, single strip of `1` row reading `dynamic[1] + displacement`):
     - **Fast path inside kernel:** if `full_blocks <= budget`, write `selected_blocks[r, i] = i` for `i in 0..full_blocks-1` directly and return.
     - **Eviction path (`full_blocks > budget`, first triggered at visible length `budget * ratio + ratio = 2052`):**
       1. **Score kernel:** for each `(r_in_strip, b in 0..full_blocks-1)`:
          ```cpp
          float score = 0.0f;
          for (int h = 0; h < idx_heads; ++h) {
              float d = dot(idx_q[r, h, :], idx_k[b, :]);
              score += d > 0.0f ? d : 0.0f;
          }
          score_scratch[r_in_strip * max_blocks + b] = (score == 0.0f) ? 0.0f : score;
          ```
       2. **Exact deterministic Top-`budget` selection kernel (1 block per query row, `256` threads, `<= 4 KiB` LDS):**
          - Every score is finite and `>= 0.0f`, so `uint32_t bits = __float_as_uint(score)` preserves exact floating-point order!
          - Run a **4-pass 8-bit MSB-to-LSB radix threshold search** (4 passes × 256-bin shared histogram) over `b in 0..full_blocks-1` to find the exact 32-bit threshold `T` of the `budget`-th largest score (in `O(full_blocks)` time, zero sorting of `65,536` items).
          - Count `gt_count` (`bits > T`), compute `eq_needed = budget - gt_count`.
          - Perform an **ascending scan** over `b in 0..full_blocks-1` (chunked prefix-sum per block of 256 threads in LDS): emit every `b` with `bits > T`, and the first `eq_needed` blocks with `bits == T`.
          - Output `selected_blocks[r, 0..budget-1]` is **guaranteed ascending** and **deterministic lowest-block-ID tie-broken**, matching `model/qwen4exp/qsa.go` identically!
4. **`YUUKA_OP_QSA_ATTENTION` (`63`):**
   - For query row `r` at position `p = start_pos + r`:
     - `full_blocks = (p + 1) / ratio`
     - `sel_blocks = min(full_blocks, budget)` (each selected block `b = selected_blocks[r, j]` contributes `ratio` contiguous logical positions `b*ratio .. b*ratio + ratio - 1`)
     - `tail_count = (p + 1) % ratio` (logical positions `full_blocks*ratio .. p`).
     - Total attended positions per query `<= budget * ratio + (ratio - 1) = 2051`.
   - Query layout is gated interleaved (`[heads, 2 * head_dim]` per row): for head `h`, `q = row + h * 2 * head_dim`, `gate = q + head_dim`. Output `out[r, h, d] = attn_val * sigmoid(gate[d])`.
   - **Split-key scratch contract (`buf[6]`):** Define `#define YUUKA_QSA_DECODE_SPLITS 8u` in `yuuka_hip.h`.
     - `buf[6] == nullptr`: single-pass online softmax (valid for both `rows == 1` and `rows > 1`).
     - `buf[6] != nullptr`: valid only when `rows == 1` (reject `rows > 1` with `YUUKA_ERR_INVALID_ARGUMENT`); must hold at least `YUUKA_QSA_DECODE_SPLITS * heads * (head_dim + 2)` floats (`acc[head_dim]`, `m`, `l` per `(split, head)`), launching `YUUKA_QSA_DECODE_SPLITS` splits per `kv_head` followed by a merge kernel that combines `(acc, m, l)` and applies `sigmoid(gate)`.
   - **Recommended kernel mapping (`12:1` GQA friendly):**
     - Group size `group = heads / kv_heads` (`12` for `qwen4exp`, validate `heads % kv_heads == 0` and `head_dim > 0`).
     - One workgroup owns `(row, kv_head)` (or `(0, kv_head, split)` when `rows == 1 && buf[6] != nullptr`): cooperatively loads K/V for each selected `ratio`-token block into LDS once and shares it across all `group` query heads via online FP32 softmax (`m, l, acc` in registers), then appends the `< ratio` open-tail positions and applies `sigmoid(gate)`.
     - Ensure `rows == 1` supports `dynamic != nullptr` (`position = dynamic[1] + displacement`) for HIP Graph capture.

---

### 4.8 C ABI (`YUUKA_HIP_ABI_VERSION 15`), Go Bridge, and CMake

1. **`backend/hip/bridge/yuuka_hip.h`:**
   - Bump `#define YUUKA_HIP_ABI_VERSION 15`.
   - Add the 5 `yuuka_dtype` constants, `YUUKA_GATE_SILU` / `YUUKA_GATE_SIGMOID`, `YUUKA_QSA_DECODE_SPLITS` (`8u`), and opcodes `53..63`.
   - Document buffer layouts, alignment rules, optional buffers, and graph capturability in header comments matching the existing style.
2. **`backend/hip/bridge/bridge.cpp`:**
   - Add validators for ops `53..63` and update validators for `GATED_RMSNORM`, `RECURRENT_TOKEN`, `RECURRENT_CHUNK`, `MOE_SHARED_ADD`, `MOE_REDUCE_ADD`, `MOE_ROUTE`, `MOE_GATE_UP*`, `MOE_DOWN*`, `DEQUANT_F16`, `GEMV*`, `LM_HEAD`, `GEMM*`, `EMBEDDING*`.
   - Update `op_is_graph_capturable`:
     - `YUUKA_OP_HC_*` (`53..57`) and `YUUKA_OP_PLE_*` (`58..60`) -> `true` (default).
     - `YUUKA_OP_QSA_INDEXER_WRITE` (`61`), `YUUKA_OP_QSA_SELECT` (`62`), `YUUKA_OP_QSA_ATTENTION` (`63`) -> `true` when `rows == 1`, `false` when `rows > 1` (just like `ATTENTION_PAGED` vs `ATTENTION_PREFILL_PAGED`).
3. **`backend/hip/hip.go` & `backend/hip/opinfo.go`:**
   - Bump `const RequiredABI = 15`.
   - Add typed Go `Plan` methods for all new ops (`AddHCReplicate*`, `AddHCNorm*`, `AddHCScaleSiLU*`, `AddHCReadMix*`, `AddHCWriteCombine*`, `AddPLEDequant*`, `AddPLEGateMul*`, `AddPLEConvAdd*`, `AddQSAIndexerWrite*`, `AddQSASelect*`, `AddQSAAttention*`) and extended variants (`AddGatedRMSNormWithGate`, `AddRecurrentTokenWithGate`, `AddRecurrentChunkWithGate`, `AddMoESharedAddTyped`, `AddMoEReduceAddMode`, `AddMoERouteCompact`, `AddMoE*Compact`), keeping all existing method signatures intact.
   - Register opcodes `53..63` in `backend/hip/opinfo.go`, update `MaxOpCode = OpQSAAttention`, and update `OpName` and `opRoles` so `go test -tags hip ./backend/hip/...` (`opinfo_test.go`) passes.
4. **`CMakeLists.txt`:**
   - Add `kernels/hip/ops/hc.hip`, `kernels/hip/ops/ple.hip`, and `kernels/hip/attention/qsa.hip` to `yuuka_hip`.
   - Add new CTest targets (with `SKIP_RETURN_CODE 77`):
     - `hip_hc_correctness` (`tests/hip/hc_test.cpp`)
     - `hip_ple_correctness` (`tests/hip/ple_test.cpp`)
     - `hip_qsa_correctness` (`tests/hip/qsa_test.cpp`)

---

## 5. Required CTest and Go HIP Test Coverage

Every new dtype and kernel must be pinned against an independent host reference (and against `yuuka_dequant_f16` where applicable) with explicit numerical tolerances:

1. **Quantization & dense tests (extend `tests/hip/gemv_test.cpp`, `gemm_test.cpp`, `prefill_test.cpp`, `embedding_test.cpp`):**
   - `BF16`: `GEMV`, `GEMV_BATCH`, `LM_HEAD`, `GEMV_RESIDUAL`, `GEMV_PAIR`, `WMMA GEMM`, `EMBEDDING` (static + dynamic + batch), including **`n_in = 320`** (`HC gate_up`) and **`n_in = 2560`**. Tolerance: `<= 1e-4` (FP32 GEMV/LM head/embedding `<= 1e-5`; FP16 WMMA `<= 2e-3` rel).
   - `IQ4_NL` & `IQ4_XS`: `GEMV`, `GEMV_BATCH`, `LM_HEAD`, `WMMA GEMM`, `EMBEDDING` (static + dynamic + batch), `DEQUANT_F16`, including **`n_in = 640`** (`IQ4_NL` shared down) and **`n_in = 2560`** (`IQ4_XS` embedding).
   - Verify `IQ3_XXS` and `Q2_0` are **explicitly rejected** (`YUUKA_ERR_UNSUPPORTED`) by `GEMV`, `LM_HEAD`, `GEMM`, and `EMBEDDING` in `plan_validation_test.cpp`.
2. **`Sigmoid` GDN tests (extend `tests/hip/deltanet_test.cpp` and `tests/hip/ops_test.cpp`):**
   - Test `YUUKA_GATE_SIGMOID` vs host reference on all 4 paths: `GATED_RMSNORM`, `RECURRENT_TOKEN` (`16` groups, `48` heads, `state = 128`), `RECURRENT_CHUNK` (`state = 128` triangular + prepared + splitreg), and `RECURRENT_CHUNK` (`state = 64` generic fallback). Tolerance: `<= 1e-4`.
   - Verify `RECURRENT_TOKEN` single-token loop matches `RECURRENT_CHUNK` (`rows = 37`) on `16:48` `Sigmoid` GDN within `<= 1e-4`.
3. **HC tests (`tests/hip/hc_test.cpp`):**
   - Test all 5 HC ops (`REPLICATE`, `NORM`, `SCALE_SILU`, `READ_MIX`, `WRITE_COMBINE`) for `rows = 1` and `rows = 19` (`streams = 4`, `hidden = 2560`), plus non-zero buffer offsets (simulating `blk.47` last-row cropping) and HIP Graph replay for `rows = 1`. Tolerance: `<= 1e-5`.
4. **MoE tests (extend `tests/hip/moe_test.cpp`, `iq_moe_test.cpp`, `iq_moe_mmq_test.cpp`):**
   - `MOE_SHARED_ADD` with `BF16` gate vector (`hidden = 2560`, `rows = 1` and `rows = 16`). Tolerance: `<= 1e-5`.
   - `MOE_REDUCE_ADD` overwrite mode (`u[0] = 1`, pre-filling output buffer with NaN/garbage to prove overwrite does not read old contents) for `(rows=1, used=10, hidden=2560)` and `rows = 16`.
   - Compact prefix-sum `MOE_ROUTE` (`experts = 512, used = 10, rows = 64`) verifying exact hit counts, non-overlapping prefix sums, and identical grouped / MMQ outputs vs legacy sparse buckets.
   - Selected-expert decode (`rows = 1, used = 10, hidden = 2560, ffn = 640`) for `IQ3_XXS` and `IQ4_XS` gate/up and `IQ4_NL` and `Q2_0` down. Verify the down projections consume all `640` input channels. The two 256-element block layouts require a divisible input width.
   - Int8 WMMA (`MOE_GATE_UP_MMQ` / `MOE_DOWN_MMQ`) for `IQ3_XXS` (`2560 -> 640`), `IQ4_XS` (`2560 -> 640`), `IQ4_NL` (`640 -> 2560`), and `Q2_0` (`640 -> 2560`) across tiles `16, 32, 64, 128` against host Q8_1 reference over `yuuka_dequant_f16`.
5. **PLE tests (`tests/hip/ple_test.cpp`):**
   - `PLE_DEQUANT` on `IQ4_NL` (`rows = 1, 17`, `cols = 2560`) vs host decode (`<= 1e-6`).
   - `PLE_GATE_MUL` (`streams = 4, hidden = 2560`, `rows = 1, 17`), explicitly testing positive dot, negative dot, tiny `|dot| < 1e-6`, and exact `dot == 0.0f` (`gate == 0.5f`). Tolerance: `<= 1e-6`.
   - `PLE_CONV_ADD` (`width = 10240, kernel = 4, dilation = 3`, both `F16` and `F32` weights): verify chunked execution (`2 + 5 + 1 + 11` tokens) matches token-by-token (`19` single steps) on BOTH final `residual` AND `conv_state` (`[9, 10240]`) within `<= 1e-5`, plus HIP Graph replay for `rows = 1`.
6. **QSA tests (`tests/hip/qsa_test.cpp`):**
   - `QSA_INDEXER_WRITE`: verify `mean -> k_norm -> block-start RoPE(64)` ordering across chunk splits (`1 + 2 + 1 + 3 + 5 + 4 + 7` tokens crossing 4-token blocks and `block_size = 16` page boundaries) and dynamic-position HIP Graph replay (`rows = 1`).
   - `QSA_SELECT` + `QSA_ATTENTION` **exact `2052`-token eviction boundary**: run a `2053`-token sequence (`ratio = 4, budget = 512, block_size = 16, heads = 24, kv_heads = 2, head_dim = 256, idx_heads = 4, idx_dim = 128`) and assert at visible lengths **`2047, 2048, 2049, 2051, 2052, 2053`** that:
     - selected block IDs match host reference exactly (evicting the lowest-scoring block at `2052`),
     - tie-breaking selects the lowest block IDs when all scores are equal (including all-zero scores),
     - selected block IDs are strictly ascending,
     - sparse attention output matches host reference within `<= 1e-3` (F16 KV) / `<= 1e-4` (F32 KV) across both decode (`rows = 1`, direct + optional split-key + HIP Graph replay) and chunked prefill (`rows = 37`, strip-bounded `strip_rows = 8`), plus `Q8_0` KV check.
7. **Plan validation & Go bridge tests (`tests/hip/plan_validation_test.cpp`, `backend/hip/*_test.go`):**
   - Validate rejection of undersized buffers, invalid `block_size % ratio != 0`, invalid gate mode `> 1`, unsupported dtypes (`IQ3_XXS`/`Q2_0` on dense ops), and non-capturable `rows > 1` QSA ops in `yuuka_graph_create`.
   - Add Go unit tests in `backend/hip/dispatch_test.go` (covering `IQ4NL`/`Q2_0` `K = 640` MMQ dispatch and `BF16`/`IQ4NL`/`IQ4XS` LM head dispatch) and verify `opinfo_test.go` and `hip_test.go` pass on `AI`.

---

## 6. Acceptance Criteria (`AI` Container)

Run all commands on the `gfx1151` `AI` container (with Go 1.24 and ROCm toolchain) and report exact outputs:

```bash
# 1. Build Release HIP library and all native tests (must succeed with zero warnings)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j"$(nproc)"

# 2. Run full native CTest suite (100% pass, 0 skipped on gfx1151)
ctest --test-dir build --output-on-failure

# 3. Run Go formatting, vet, race tests, and HIP bridge tests
gofmt -l $(find . -name '*.go' -not -path './vendor/*')
go vet ./...
go vet -tags hip ./...
go test -race ./...
go test -v -tags hip ./tensor/... ./backend/hip/...

# 4. Verify existing GPU engine tests still build & pass with zero regressions
go test -tags hip ./engine/gpu/...

# 5. Verify local-doc isolation and English-only policy
! grep -rn "qwen3.8flash" docs/ --exclude-dir=qwen3.8flash
git diff --check
```

Phase 3 is accepted when every command above exits `0` on `AI`, all new CTests and Go HIP tests pass with zero weakened tolerances, `engine/gpu/` remains untouched, and commits follow English Conventional Commits.
