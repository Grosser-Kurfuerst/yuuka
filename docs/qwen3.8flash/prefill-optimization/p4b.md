# Phase P4b Implementation Handoff: Cross-Op HC Fusion, Tiled `qsa_select`, and `moe_down` Direct WMMA

This document is the standalone implementation specification for **Phase P4b**
of the `qwen4exp` prefill optimization track (branch `model/qwen3.8flash-next`,
starting from `c95d916`). It closes the remaining Phase P4 HC `< 35 ms` gate,
eliminates the `52.95 ms` `qsa_select` cliff at 8192 tokens, brings
`moe_down_mmq` onto native `gfx1151` Direct int8 WMMA, and removes the
23-spill `IQ2_S J=16` fused regression discovered in AI ISA profiling.

**Key invariants:**

- **Single clean C ABI bump (`16 -> 17`):** Add `YUUKA_OP_HC_WRITE_NORM = 65`
  and `YUUKA_OP_HC_UP_READ_MIX = 66`, and permit an optional BF16 secondary
  output buffer (`buf[3]`) on `YUUKA_OP_HC_NORM = 54`. Phases `P5a` and `P5b`
  keep ABI `17` unchanged. Existing `qwen35`, `qwen35moe`, and `qwen4exp`
  decode plans remain source-compatible and untouched.
- **Zero numerical regressions:** Preserve the exact 4-component RMSNorm
  reduction tree ([kernels/hip/ops/hc.hip:83-127](../../../kernels/hip/ops/hc.hip#L83-L127))
  and strict ascending FP32 dot order in `indexer_scores`
  ([kernels/hip/attention/qsa.hip:94-121](../../../kernels/hip/attention/qsa.hip#L94-L121))
  so all 10 aligned + irregular prompt lengths preserve **`64/64` greedy token
  parity** with `strix-llama.cpp`.
- **Single-LDS `gfx1151` discipline:** Keep LDS compact to preserve CU
  residency; do not introduce double-buffered ping-pong LDS.
- **English-only repository text:** All code comments, identifiers, error
  messages, commit messages, and docs must be in English. Never mention
  `docs/qwen3.8flash/` outside `docs/qwen3.8flash/`.

---

## 1. Measured Bottleneck Breakdown (`c95d916` on `AI`)

From `/var/tmp/yuuka-p34.B0yiQa/p4-final/{attribution,long-attribution}.log`
and `hc-detail-vec.log` (`Radeon 8060S`, `gfx1151`, ROCm 10.1, `chunk = 512`):

| Stage | 512 rows (`pos=0`) | 512 rows (`pos=7680`) | Measured root cause | P4b target |
| --- | ---: | ---: | --- | ---: |
| `hc_read_mix` (95 ops) | `27.62 ms` | `~29 ms` | Reads `20.97 MB` `hcGate` + `20.97 MB` `hcNorm` (`4.48 GB` DRAM round-trip, `hcNorm` evicted from 32 MiB MALL) | **`0 ms`** (fused into `hc_up`) |
| `hc_write_combine` + `hc_norm` + `cast_bf16` | `35.0 ms` (`13.2 + 12.4 + 7.3` + misc) | `~37 ms` | 93/95 `write_combine` ops are immediately followed by `hc_norm` + `cast_bf16` on the same `20.97 MB` `residual`/`hcNorm` | **`<= 20 ms`** (single fused pass) |
| `hc_inject` (`10240 -> 4`, 95 ops) | `11.05 ms` | `~11.3 ms` | Re-reads `20.97 MB` FP32 `hcNorm` instead of the already-written `10.49 MB` `xBF16` | **`<= 6.5 ms`** |
| `qsa_select` (11 QSA layers) | `0.98 ms` | **`52.95 ms`** | `indexer_scores` is a scalar triple loop re-reading each F16 key 4x across 4 heads with no LDS sharing | **`<= 6 ms`** at `pos=7680` |
| `moe_down_mmq` (47 layers) | **`156.06 ms`** | **`166.13 ms`** | `kFusedDirect` in `moe_mmq.hip:545` excludes `kFused == false`; all 39 `IQ4_NL` + 9 `Q2_0` down layers still use `rocWMMA` | **`<= 135 ms`** |
| `IQ2_S J=16` fused `gate_up` (20/48 layers) | regressed | regressed | `p4-moe-notes.log` proves `192 VGPR` + **`23` VGPR spills** (`39 scratch_*` ops); sweep `7.65 ms` fused vs `7.40 ms` split | Guard back to split until `P5a` |

**Combined P4b impact:** `~65–80 ms` saved at 512 rows (`633 -> ~695–715 tok/s`,
`hc < 28 ms` beating the `< 35 ms` gate) and `~115–130 ms/chunk` saved at 8192
tokens (`562 -> ~640–660 tok/s`).

---

## 2. Exact Design & Code Change Points

### 2.1 C ABI `16 -> 17` & Go Bridge (`yuuka_hip.h`, `bridge.cpp`, `hip.go`, `opinfo.go`)

1. **`backend/hip/bridge/yuuka_hip.h`:**
   - Bump `#define YUUKA_HIP_ABI_VERSION 17` (line 11).
   - Append to `yuuka_op_code` after `YUUKA_OP_CAST_BF16 = 64` (line 174):
     ```c
     YUUKA_OP_HC_WRITE_NORM = 65,
     YUUKA_OP_HC_UP_READ_MIX = 66
     ```
   - Document the exact operand contracts:
     - **`YUUKA_OP_HC_NORM` (54):** unchanged for `buf[3] == nullptr`. When
       `buf[3] != nullptr`, `buf[3]` receives BF16 (`uint16_t[rows * streams * hidden]`)
       rounded from the same normalized FP32 values written to `buf[2]` (`hc_norm`),
       at byte offset `off[3]` (2-byte aligned, non-overlapping with inputs and `buf[2]`).
     - **`YUUKA_OP_HC_WRITE_NORM` (65):** fuses `HC_WRITE_COMBINE` on `residual`
       with the immediately following `HC_NORM` (and optional BF16 output):
       - `buf[0]` = `residual` (F32 `[rows, streams, hidden]`, read-modify-write, `off[0]`)
       - `buf[1]` = `sub_out` (F32 `[rows, hidden]`, read-only, `off[1]`)
       - `buf[2]` = `inject` (F32 `[rows, streams]`, read-only, `off[2]`)
       - `buf[3]` = `norm_weight` (F32 `[streams, hidden]`, read-only, `off[3]`)
       - `buf[4]` = `hc_norm` (F32 `[rows, streams, hidden]`, write-only, `off[4]`)
       - `buf[5]` = optional `bf16_out` (BF16 `[rows, streams, hidden]`, write-only, `off[5]`; `nullptr` disables BF16 store)
       - `n = {hidden, streams, rows}`, `f[0] = eps`.
     - **`YUUKA_OP_HC_UP_READ_MIX` (66):** fuses BF16 `hc_up` (`low_rank -> streams*hidden`)
       with `HC_READ_MIX` (`0.25 * sum_s(sigmoid(gate_s) * hc_norm_s)`):
       - `buf[0]` = `w` (BF16 `[streams * hidden, low_rank]`, read-only, `off[0]`)
       - `buf[1]` = `x_bf16` (BF16 `[rows, low_rank]`, read-only, `off[1]`)
       - `buf[2]` = `hc_norm` (F32 `[rows, streams, hidden]`, read-only, `off[2]`)
       - `buf[3]` = `out` (F32 `[rows, hidden]`, write-only, `off[3]`)
       - `buf[4]` = `scratch_gate` (F32 `[rows, streams, hidden]`, required fallback scratch when native BF16 WMMA guards do not match, e.g., non-`gfx1151` or `rows < 32`; untouched on the native `gfx1151` fast path, verifiable with a sentinel pattern in `hc_test.cpp`)
       - `n = {low_rank, hidden, streams, rows}`.
2. **`backend/hip/bridge/bridge.cpp`:**
   - Extend `validate_hc_plan_op` (`bridge.cpp:1636-1701`) to validate optional
     `buf[3]` on `YUUKA_OP_HC_NORM` and full bounds/alignment/non-overlap on
     `YUUKA_OP_HC_WRITE_NORM` (`buf[0..5]`, all within `yuuka_op::buf[16]`) and
     `YUUKA_OP_HC_UP_READ_MIX` (`buf[0..4]`, requiring non-null `buf[4]`).
   - Dispatch `YUUKA_OP_HC_NORM` (passing optional `uint16_t * bf16_out`),
     `YUUKA_OP_HC_WRITE_NORM`, and `YUUKA_OP_HC_UP_READ_MIX` at `bridge.cpp:3167-3185`
     and register both opcodes in the plan-add switch (`bridge.cpp:4886-4891`).
   - In `launch_gemm_dispatch` (`bridge.cpp:2786-2800`), for `dtype == YUUKA_DTYPE_BF16`
     and `path == YUUKA_GEMM_PATH_BLAS`: before calling `launch_gemm_bf16_wmma_direct`,
     if `n_out == 4 && batch >= 128 && batch % 8 == 0 && n_in % 4 == 0` and
     `(x16 | w)` are 8-byte aligned, dispatch directly to
     `launch_gemm_bf16_four_channels_bf16act` (`hc_inject` sharing `pf.xF16`
     with `hc_down`, passing existing `validate_gemm_plan_op` at `bridge.cpp:763-779`
     and falling back to `rocBLAS` on non-matching shapes).
3. **`backend/hip/hip.go` & `backend/hip/opinfo.go`:**
   - Bump `const RequiredABI = 17` (`hip.go:49`).
   - Add `AddHCNormBF16At`, `AddHCWriteNormAt`, and `AddHCUpReadMixAt` on `*Plan`.
   - Register `OpHCWriteNorm` and `OpHCUpReadMix` in `opinfo.go` with names
     `"hc_write_norm"` and `"hc_up_read_mix"` (note: `"hc_up_read_mix"` starts
     with `"hc_"` or can be explicitly tracked in `qwen4_bench_test.go` so the
     attribution report clearly separates `hc` vs `hc_up_read_mix`!).
     **Important attribution rule:** Report `hc_up_read_mix` as its own
     attribution bucket (or split out from `dense_gemm` vs `hc`) so comparisons
     against P4's `hc = 55.31 ms` and `hc_up = 17.33 ms` remain completely
     transparent and honest!

---

### 2.2 Fused `hc_write_combine + hc_norm (+ bf16)` (`kernels/hip/ops/hc.hip`)

1. **`hc_norm` dual-output extension:**
   - Templatize `norm_vec4<bool WriteBF16>` (and scalar `norm<bool WriteBF16>`):
     keep the **exact** 4-component accumulation and `(sq.x + sq.z) + (sq.y + sq.w)`
     reduction tree (`hc.hip:93-120`).
   - In the final store loop (`hc.hip:122-126`), when `WriteBF16 == true`,
     convert the already-computed `float4 out_v` using the exact same RNE
     `float -> uint16_t` BF16 packing helper used by `cast_f32_to_bf16_kernel`
     (`__float2bfloat16` / `pack_bf16x4` into `uint2`) and store `bf16_dst[c]`.
   - Verification requirement: `hc_norm` FP32 output must be **bitwise
     identical** to existing `norm_vec4`, and BF16 output must be **bitwise
     identical** to `hc_norm` + `cast_f32_to_bf16`.
2. **`write_combine_norm_vec4<bool WriteBF16>`:**
   - Grid: `rows * streams` blocks (`kNormThreads = 64` threads/block, matching
     `norm_vec4`).
   - Each block owns one `(row, stream)` group:
     - Computes `gate = 2.0f * gate_activation(inject[group] * inv_streams, YUUKA_GATE_SIGMOID)` once in lane 0 / broadcast.
     - **Pass 1 (fused update + sum-of-squares):** loops `c = threadIdx.x; c < width; c += kNormThreads`:
       ```cpp
       const float4 r = make_float4(
           residual[c].x + gate * sub_out[c].x,
           residual[c].y + gate * sub_out[c].y,
           residual[c].z + gate * sub_out[c].z,
           residual[c].w + gate * sub_out[c].w);
       residual[c] = r;
       sq.x += r.x * r.x; sq.y += r.y * r.y;
       sq.z += r.z * r.z; sq.w += r.w * r.w;
       ```
     - **Reduction:** identical 4-component reduction tree (`hc.hip:101-121`) -> `scale`.
     - **Pass 2 (normalize + optional BF16):** re-reads `residual[c]` (100% L1
       cache hit — only `10 KiB` per block!) and `weight[c]`, writes `dst[c]`
       (`hcNorm`) and optionally `bf16_dst[c]` (`xBF16`).
   - For misaligned pointers or `hidden % 4 != 0`, fall back cleanly to
     `launch_hc_write_combine` + `launch_hc_norm` (zero duplicated scalar code).
   - **Traffic eliminated:** `93 × 20.97 MB` (`1.95 GB`) `residual` reads +
     `95 × 20.97 MB` (`1.99 GB`) `hcNorm` reads + `188` kernel launches.

---

### 2.3 Fused `hc_up + hc_read_mix` (`kernels/hip/gemm/gemm_bf16_wmma.hip`)

Look at `hc_up` (`K = 320, N = 10240 = 4 × 2560, M = rows`) followed by
`hc_read_mix` (`streams = 4, hidden = 2560`):

1. **Kernel design (`gemm_bf16_hc_up_read_mix_kernel`):**
   - Guards (when `YUUKA_DIRECT_BF16_WMMA` is enabled on `gfx1151`):
     `streams == 4`, `low_rank > 0 && low_rank % 64 == 0`,
     `hidden > 0 && hidden % 64 == 0`, `rows >= 32`,
     `x_bf16`, `w`, `hc_norm`, and `out` all 16-byte aligned.
     (Fallback when guards fail: call existing `launch_gemm_bf16_wmma_direct`
     into `scratch_gate` + `launch_hc_read_mix`, preserving full generality.)
   - **Geometry:** `kTileM = 64`, `kTileC = 64` (output columns within `hidden = 2560`),
     `kStep = 64`, `kThreads = 256` (8 warps: `2 × 4` warp layout over `64 × 64`,
     identical to `gemm_bf16_direct<64>` in `gemm_bf16_wmma.hip:48-105`!).
   - **Grid:** `dim3(hidden / 64, (rows + 63) / 64)` -> at `512` rows, `40 × 8 = 320`
     blocks (8 blocks/CU, full occupancy!).
   - **Single-LDS footprint (`16 KiB`, 4 blocks/CU!):**
     `__shared__ uint4 input_tile[64 * 8]` (`8 KiB`) +
     `__shared__ uint4 weight_tile[64 * 8]` (`8 KiB`).
   - **Execution loop:**
     - Maintain `float mix_acc[2][8] = {}` (16 VGPRs per lane!) for the blended
       output `sum_{s=0..3} sigmoid(gate_s) * hcNorm_s`.
     - Loop `for (int s = 0; s < 4; ++s)`:
       - Zero `Accum gate_sum[2]{};` (16 VGPRs).
       - For `k = 0; k < low_rank; k += 64` (only `5` iterations for `low_rank = 320`!):
         - Stage `input_tile` (`x_bf16[m0..m0+63, k..k+63]`) and `weight_tile`
           (`w[(s*hidden + c0)..(s*hidden + c0+63), k..k+63]`) with XOR layout.
         - Compute 4 × `k16` steps of `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`.
       - **In-register epilogue for stream `s` (zero `hcGate` DRAM store!):**
         ```cpp
         for (int i = 0; i < 2; ++i) {
             for (int e = 0; e < 8; ++e) {
                 const int64_t row = m0 + m_wave + i * 16 + 2 * e + half_wave;
                 if (row < rows) {
                     const int64_t col = c0 + n_wave + (lane & 15);
                     const float g = gate_sum[i][e];
                     const float sig = 1.0f / (1.0f + expf(-g));
                     const float xn = hc_norm[(row * 4 + s) * hidden + col];
                     mix_acc[i][e] += xn * sig;
                 }
             }
         }
         ```
       - *(Optional micro-optimization for `low_rank == 320`)*: `x_bf16` for a
         64-row block is only `64 × 320 × 2 B = 40 KiB` (fits in L1/L2 across all
         4 `s` iterations, so re-staging `input_tile` is an L1/L2 hit, while
         keeping LDS at `16 KiB` for high occupancy!).
     - Final store: write `out[row * hidden + col] = 0.25f * mix_acc[i][e]`.
   - **Exact accumulation order:** Streams are summed strictly `s = 0, 1, 2, 3`,
     matching `read_mix` (`hc.hip:54-58`) and `read_mix_vec4_wave` (`hc.hip:178-186`)!
   - **Traffic eliminated:** `95 × 41.94 MB = 3.98 GB` (`hcGate` write + read)
     and all `95` `hc_read_mix` launches!

---

### 2.4 `hc_inject` on Shared `xBF16` (`kernels/hip/gemm/gemm.hip`)

- Add `gemm_bf16_four_channels_bf16act_kernel` alongside
  `gemm_bf16_four_channels_kernel` (`gemm.hip:103-136`): identical 4-channel
  dot structure, except `x` is `const uint2 *` (4 packed BF16 values expanded
  with `expand_bf16`, matching `w`) instead of `const float4 *`.
- Reads `10.49 MB` (`xBF16`) instead of `20.97 MB` (`hcNorm`), saving `~4–5 ms`
  across 95 ops.
- **Parity check:** Verify on real 73/512/8192 prompts that BF16 activations
  for `hc_inject` preserve `64/64` greedy parity (since `hc_down` already uses
  the exact same `xBF16`!). If any prompt flips, keep `hc_inject` on FP32
  `hcNorm` (`11.05 ms` -> only `4–5 ms` delta, non-blocking).

---

### 2.5 LDS-Tiled `qsa_select` (`indexer_scores` in `kernels/hip/attention/qsa.hip`)

Look at `indexer_scores` (`qsa.hip:94-121`): at `8192` tokens (`full = 2048`,
`rows = 512`, `heads = 4`, `dim = 128`), it takes **`52.95 ms`** because every
thread loads every F16 key 4× one scalar at a time with zero LDS reuse.

- **New kernel `indexer_scores_tiled_f16_kernel`:**
  - Guards (checked inside `launch_qsa_select` at `qsa.hip:582-592`):
    `window.dtype == YUUKA_DTYPE_F16`, `window.dynamic == nullptr`,
    `dim == 128`, `heads == 4`, `strip >= 4`,
    `reinterpret_cast<uintptr_t>(pool) % alignof(uint4) == 0`,
    `reinterpret_cast<uintptr_t>(queries) % alignof(float4) == 0`.
    (Single-row dynamic graph decode and all other shapes keep scalar `indexer_scores`.)
  - **Tiling:**
    - `kBlockKeys = 32` candidate compressed blocks, `kBlockRows = 16` query rows
      (matches `strip = min({strip_rows, window.rows - row, 65535})` with
      `StripRows = min(rows, 16)` in `plan_qwen4exp_prefill.go:319`!).
    - Block size: `256` threads = `8` warps.
    - Grid: `dim3((full + 31) / 32, (strip + 15) / 16)`, where `full` is the
      existing strip-end block count (`qsa.hip:584-585`).
    - Per-row validity guard: for each `r in [0, strip)` compute
      `row_full = int((start_position(window) + first_row + r + 1) / window.ratio)`;
      skip writing `scores[r * (window.capacity / window.ratio) + b]` whenever
      `row_full <= budget` or `b >= row_full` (matching `qsa.hip:99-100`).
    - **Single LDS (`8 KiB` for keys + `32 KiB`? No — keep LDS `<= 16 KiB`!):**
      - Stage `32` keys × `128` F16 into `__shared__ __half k_tile[32][128]`
        (**`8 KiB`**) using coalesced `uint4` loads (`32 * 16 = 512` `uint4` loads,
        2 per thread!), resolving `paged_row(table, b, blocks_per_page)` once per
        key in the first 32 threads (`__shared__ int64_t phys[32]`).
      - Map the `256` threads over `(row_in_tile = 0..15, key_pair = 0..15)` ->
        each thread computes **2** `(row, key)` scores (total `16 × 32 = 512`
        scores per block!) by streaming `q[row, h, 0..127]` via `float4` (100% L1
        cache hit across all 16 threads sharing the same `row`!) against
        `k_tile[key][0..127]` (LDS broadcast!).
      - **Strict FP32 dot-order preservation:** inside `d = 0..127` (step 4 via
        `float4` + `uint2` half4), accumulate sequentially:
        ```cpp
        dot = __fadd_rn(dot, __fmul_rn(q4.x, __half2float(k0.x)));
        dot = __fadd_rn(dot, __fmul_rn(q4.y, __half2float(k0.y)));
        dot = __fadd_rn(dot, __fmul_rn(q4.z, __half2float(k1.x)));
        dot = __fadd_rn(dot, __fmul_rn(q4.w, __half2float(k1.y)));
        ```
        This produces **bitwise-identical** FP32 `scores[b]` to the scalar
        reference (`qsa.hip:115`) while cutting global key loads by **64×** (4×
        across heads × 16× across query rows) and using `uint4` coalesced reads!
  - **Expected time at `8192` tokens:** `52.95 ms -> <= 4–6 ms` (**`~48 ms/chunk`**
    saved!).

---

### 2.6 `moe_down_mmq` Native Direct int8 WMMA + `IQ2_S J=16` Guard

1. **`kernels/hip/moe/moe_mmq.hip`:**
   - Extend `stage_iq_direct_activations` (`moe_mmq.hip:211-238`) with a
     `template <int kTileJ, int kStepK, bool kActivationBySlot>` parameter so when
     `kActivationBySlot == true`, the activation row index is
     `slot = int64_t(assign_rows[j]) * used + assign_slots[j]` (matching
     `stage_activations_gather` at `moe_mmq.hip:335-336`).
   - Generalize `kFusedDirect` (`moe_mmq.hip:545`) to `kDirectIQ` so it applies
     to BOTH `kFused == true` AND `kActivationBySlot == true` (all 6 IQ/Q2_0
     dtypes: `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_XS`, `IQ4_NL`, `Q2_0` on
     `__gfx1151__`). Also wrap the unused `av`/`bv` LDS loads in
     `accumulate_pair` (`moe_mmq.hip:371-378`) under `if constexpr (!kDirect)`
     so the direct path emits zero redundant `ds_load_b128` instructions.
   - This immediately upgrades all 39 `IQ4_NL` + 9 `Q2_0` `moe_down_mmq` layers
     from `rocWMMA` to native `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` +
     contiguous direct staging (`156.06 ms -> ~125–135 ms`).
2. **`engine/gpu/plan_qwen4exp_prefill.go`:**
   - At line `375`, change `fuseGateUp := gateTile == 16 || (gateTile == 32 && gate.dtype != tensor.IQ2S)`
     to:
     ```go
     fuseGateUp := (gateTile == 16 || gateTile == 32) && gate.dtype != tensor.IQ2S
     ```
     removing the 23-spill `IQ2_S J=16` fused regression across 20 layers until
     Phase `P5a` reduces `fused=1` VGPRs to `<= 128`.
   - Wire `AddHCWriteNormAt`, `AddHCNormBF16At`, and `AddHCUpReadMixAt`
     (passing `pf.hcGate` as the required fallback scratch `buf[4]`) in
     `plan_qwen4exp_prefill.go` for `rows >= 32` when `m.prefillBLAS` is active.
   - Track BF16 activation readiness explicitly (e.g., passing `bf16Ready = true`
     into the HC projection helper after `AddHCWriteNormAt` / `AddHCNormBF16At`
     populates `pf.xF16`) so `hc_down` skips redundant `AddCastBF16At`, and
     route `hc_inject` (`nOut == 4`, `rows >= 128 && rows%8 == 0`) through
     `AddGemmBF16At(..., pf.xF16, pf.yF16, ...)` to share `pf.xF16`.

---

## 3. Estimated Scale & Unit Test Coverage

- **Estimated change scale:** ~`450–580` net lines across `9` files:
  `yuuka_hip.h`, `bridge.cpp`, `hip.go`, `opinfo.go`, `hc.hip`,
  `gemm_bf16_wmma.hip`, `gemm.hip`, `qsa.hip`, `moe_mmq.hip`,
  `plan_qwen4exp_prefill.go` (+ tests).
- **New CTest cases:**
  - `tests/hip/hc_test.cpp`: `HC_NORM` with optional BF16 output (bitwise FP32
    & BF16 match vs separate `HC_NORM` + `CAST_BF16`), `HC_WRITE_NORM` (aligned
    `2560` and unaligned `2564`, `rows = 73 / 347 / 512`), and
    `HC_UP_READ_MIX` (`320 -> 4×2560`, `rows = 32 / 73 / 347 / 512`, plus
    non-aligned fallback, `max abs <= 1e-3 * (1 + |ref|)`).
  - `tests/hip/qsa_test.cpp`: `indexer_scores_tiled_f16_kernel` bitwise parity
    against scalar `indexer_scores` at `visible = 4096 / 8192`, `rows = 16 / 73 / 512`.
  - `tests/hip/iq_moe_mmq_test.cpp`: verify `moe_down_mmq` Direct WMMA parity
    for `IQ4_NL`, `Q2_0`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ4_XS`.

---

## 4. Acceptance Criteria (`AI` Container)

Run the full verification suite on `AI` (`gfx1151`, ROCm 10.1):
1. Clean Release CMake build (`0` warnings) + `ctest --test-dir build --output-on-failure` `16/16` pass.
2. `go build` / `go vet` / `go test -count=1 -race` (with and without `-tags hip`) pass; `qwen35` and `qwen35moe` regressions pass with zero skips.
3. `TestRealQwen4ExpGPU(Decode|Prefill)` passes (`16/16` decode, bitwise graph
   logits, `2060`-token eviction, `blk.47` crop delta `0`).
4. **Dual-corpus parity (aligned + irregular lengths):**
   - Fixed corpus (`prompt.i32`): all 10 lengths (`73, 128, 347, 512, 513,
     1337, 2048, 2113, 4127, 8192`) match `strix-llama.cpp` on **`64/64` greedy
     tokens** and final argmax with zero decode regression.
   - Diverse repo-docs corpus (`diverse.i32`, `docs/{architecture,kernels,gguf,serving,testing}.md` + `AGENTS.md`):
     spot-check irregular + aligned lengths (`347, 512, 1337`) for greedy
     parity and measurable speedup over the P4 diverse baseline (`540 / 584 / 558 tok/s`).
5. Attribution & throughput gates (warm `chunk = 512`, F16 KV):
   - `hc` (excluding GEMM `hc_up_read_mix`) **`< 28 ms`** (passes original `< 35 ms` gate with margin);
     combined `hc + hc_up_read_mix + cast_bf16` **`<= 48 ms`** (down from `80.0 ms`);
   - 8192-token final-chunk `qsa_select` **`<= 6 ms`** (down from `52.95 ms`);
   - 512-row `moe_down_mmq` **`<= 135 ms`** (down from `156.06 ms`);
   - End-to-end prefill **`>= 695 tok/s`** at 512 tokens and **`>= 640 tok/s`**
     at 8192 tokens.
6. Local hygiene: `gofmt` clean, `git diff --check` clean, zero references to
   `qwen3.8flash` outside `docs/qwen3.8flash/`.

## 5. AI implementation results

The December 1, 2026 run used the gfx1151 AI container, ROCm 10.1,
F16 main KV, a 512-row chunk limit, and the model shards recorded in the
[model benchmark report](../../benchmarks/qwen3.8_flash_next_iq3_s.md#environment-and-protocol).
The device-event profiles use the standard attribution prompt at positions
zero and 7680. The raw-ID throughput benchmark uses one warmup and three
measured repetitions, with 64 greedy output tokens.

| Measurement | P4 control | P4b BF16-inject trial | P4b with FP32 inject | P4b gate |
| --- | ---: | ---: | ---: | ---: |
| HC at 512 rows | 55.31 ms | 34.51 ms | 34.83 ms | < 28 ms |
| HC, fused up/mix and BF16 cast at 512 rows | 80.0 ms | 67.88 ms | 58.24 ms | <= 48 ms |
| QSA selection at position 7680 | 52.95 ms | 7.46 ms | 7.64 ms | <= 6 ms |
| MoE down at 512 rows | 156.06 ms | 133.15 ms | 146.63 ms | <= 135 ms |
| 512-row plan operations | 1968 | 1705 | 1705 | — |
| Fixed 512 | 633.08 tok/s | 626.03 tok/s | 635.32 tok/s | >= 695 tok/s |
| Fixed 8192 | 562.44 tok/s | 585.94 tok/s | 579.84 tok/s | >= 640 tok/s |

The HC time clears the original 35 ms limit from P4. The P4b performance
gates remain open. The FP32-inject run attributed 61.47 ms to the HC down
projection versus 39.08 ms in the P4 control. The exact
four-component norm tree and BF16 output match the split reference bit
for bit. The native up/mix kernel stages one BF16 input tile per K step
and reuses it across the four projections. A register-cached residual,
non-temporal residual accesses, and an LDS sublayer tile shared by four
streams had no clear HC wall-time benefit and were removed.

The first tiled F16 scorer took 18.57 ms including candidate selection.
The retained scorer converts the compressed keys once per tile and
reuses 16 KiB of LDS across the four query heads. A parallel radix
histogram and a shortcut for a fully selected cutoff bin preserve the
scalar ranking and tie order. CTest compares the full FP32 score buffers
and selected IDs at 4096 and 8192 visible tokens, including a tied row.

The first read-only review caught a mixed-dtype scratch hazard in the HC
planner. The BF16 down projection now consumes the norm before a
possible F16 inject cast reuses that buffer. A 32-row HIP test executes
both projection plans with F16 inject and BF16 down/up. The HC and QSA
tests reset output sentinels before each candidate run. The second
read-only code review found no blocking correctness issues.

The BF16-inject trial matched all ten fixed-prompt continuations and final
argmaxes. On the diverse corpus it diverged from P4 at 512 and 1337 tokens.
Reusing the same HIP library and changing only the inject input back to the
FP32 norm restored all 64 generated tokens and final argmax versus P4 at
347, 512, and 1337 tokens. The planner retains FP32 inject and the unused
packed-input specialization was removed. P4 itself differs from strix on the
same diverse inputs, so preserving P4 behavior leaves reference parity open.

| Diverse input | First differing output token, BF16 trial vs P4 | FP32 inject vs P4 | FP32 inject vs strix |
| ---: | ---: | ---: | ---: |
| 347 | — | 64/64 | 62/64 |
| 512 | 31 | 64/64 | 30/64 |
| 1337 | 6 | 64/64 | 17/64 |

The BF16-inject trial passed all 16 native CTests, Go build and vet with and
without HIP, and the CPU and HIP Go race suites. The real-model decode test
matched 16/16 greedy tokens and graph logits bit for bit. The prefill test
covered the 2060-token eviction boundary and reported a final-layer crop
delta of zero. The fixture-enabled Qwen3.5 and Qwen3.6 CPU and HIP cases ran
without skips.

The final FP32-inject snapshot built from a clean Release directory with no
warnings. The GEMM, HC, QSA, and IQ MoE CTests and the mixed-dtype HC
planner test passed again. All ten fixed prompts retained 64/64 greedy
matches and the same final argmax as the BF16-inject trial and strix.
The third read-only review found no blocking issues in the FP32-inject
change. P5a proceeds with the recorded performance gaps.
