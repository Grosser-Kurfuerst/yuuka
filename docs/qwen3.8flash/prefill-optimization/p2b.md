# Phase P2b Implementation Handoff: Dense `IQ4_XS` `MMQ`, `qwen4exp` Direct `MMQ` & Native `gfx1151` `BF16` Direct-WMMA

This document is the self-contained two-stage engineering specification for
**Phase P2b** of the `qwen4exp` HIP prefill optimization track
([roadmap.md](roadmap.md)).

Implement directly on branch `model/qwen3.8flash-next` on top of the accepted
Phase P2 commits (`89ffe60`, `f81b775`, `e573523`). Follow `AGENTS.md` strictly:

- **English only** in all code, comments, identifiers, error messages, docs,
  and commit messages (zero CJK characters).
- **Local doc isolation:** Never mention or link `docs/qwen3.8flash/` outside
  `docs/qwen3.8flash/`.
- **Compiler hygiene:** `CMakeLists.txt:67` builds `yuuka_hip` with
  `-Wall -Wextra -Werror`; zero new warnings.
- **Zero ABI bump:** Keep `YUUKA_HIP_ABI_VERSION 16` unchanged across both
  stages of P2b.
- **Zero external third-party dependencies:** Implement Stage P2.2 natively
  using ROCm's `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` (matching the
  existing `YUUKA_DIRECT_FP16_WMMA` pattern in `kernels/hip/gemm/wmma_gemm.hip:586-728`).
- **Zero regressions:** Keep `qwen35`, `qwen35moe`, `ffn_gate_inp.weight`
  (Phase P1 FP32-tile `BF16` router), and all existing tests/tolerances intact.
- **Realistic prompt coverage:** Every stage's `AI` verification MUST test both
  aligned chunk lengths (`128, 512, 2048`) AND irregular real-world prompt
  lengths (`73, 347, 513, 1337, 2113`).

---

## 1. Problem & Target Delta

On the accepted Phase P2 baseline (`e573523`, warm boost clock on `AI`
`gfx1151`, `chunk = 512`, F16 KV), 512-row `dense_gemm` dropped from
`553.9 ms` to **`406.25 ms`** (`514 tok/s`, `996 ms` TTFT), leaving a `91.25 ms`
gap to the `< 315 ms` P2 target. Full per-projection attribution
(`p2-sweep-wmma.log`) accounts for 100% of that `406.25 ms`:

1. **`IQ4_XS` (`dtype = 23`) still on scalar-unpacked `wmma_gemm.hip` (`57.58 ms`, 39 ops):**
   `attn_gate` (`22.07 ms`), `attn_q` (`15.12 ms`), `attn_qkv` (`8.60 ms`),
   `ffn_gate_shexp` (`5.16 ms`), `ffn_up_shexp` (`4.17 ms`), `gemm_swiglu`
   (`2.18 ms`), and `attn_k` (`0.28 ms`). Same shapes on `Q4_K` `MMQ` run
   **`~3.1x` faster** (`attn_gate`: `0.89` vs `2.76 ms/op`).
2. **K-quant dense `MMQ` missing `qwen4exp` shapes in `measured_direct_shape` (`155.56 ms`, 178 ops):**
   `kernels/hip/gemm/mmq_gemm.hip:603-631` whitelists only `qwen35`/`qwen35moe`
   shapes, so all `qwen4exp` `Q4_K`/`Q5_K`/`Q6_K` projections (`attn_qkv`
   `2560->10240` `53.86 ms`, `ssm_out` + `attn_output` `6144->2560` `45.35 ms`,
   `attn_gate` `2560->6144` `28.32 ms`, `attn_q` `2560->12288` `15.08 ms`) fall
   back to the slower generic `rocwmma` path instead of the already-built
   `direct_mmq` (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` + swizzle) path.
3. **`BF16` rectangular HC/PLE matrices (`146.57 ms`, 191 ops — Post-P2 decision gate triggered):**
   - `hc_down 10240->320` (95 ops): `rocBLAS` runs at **`93.57 ms`** (`3.4 TFLOPS`
     — only 40 output tiles on 40 CUs and no Split-K across `K = 10240`).
   - `hc_up 320->10240` (95 ops): `rocBLAS` has only 2 slow solutions
     (`76.67 ms`); `wmma_gemm.hip` takes **`46.79 ms`** (`6.8 TFLOPS`) because
     it scalar-unpacks `BF16 -> FP32 -> FP16` into `FP16` WMMA.
   - `ple_key 2560->10240` (1 op): `rocBLAS` takes **`6.21 ms`**.

**Two-stage expected result (512 rows, warm boost clock on `AI`):**
- **After Stage P2.1** (`IQ4_XS` dense `MMQ` + `qwen4exp` K-quant `direct_mmq`):
  `dense_gemm` drops from `406.3 ms` to **`~320-335 ms`** (`-70 to -85 ms`);
  512-row prefill reaches **`~550-565 tok/s`**.
- **After Stage P2.2** (Native `gfx1151` `BF16` Direct-WMMA + Split-K):
  `dense_gemm` drops to **`<= 265 ms`** (comfortably beating the original
  `< 315 ms` target by `>= 50 ms`!); 512-row prefill reaches
  **`~605-635 tok/s`**.

---

## 2. Stage P2.1: Dense `IQ4_XS` `MMQ` & `qwen4exp` K-Quant `direct_mmq`

Deliver Stage P2.1 as **2 clean atomic commits** (Commit 1: `IQ4_XS` dense `MMQ`;
Commit 2: `qwen4exp` K-quant `direct_mmq` shape enablement after `yuuka_prefill_sweep`
measurement).

### 2.1.1 Dense `IQ4_XS` `MMQ` (`dtype = 23`, `K % 256 == 0`)

#### 1. `kernels/hip/gemm/mmq_gemm.hip`
Generalize `stage_iq4nl_weights` (`mmq_gemm.hip:70-93`) into a template
`stage_iq4_weights<DType>` supporting both `YUUKA_DTYPE_IQ4_NL` and
`YUUKA_DTYPE_IQ4_XS`:

```cpp
template <uint32_t DType>
__device__ __forceinline__ void stage_iq4_weights(
    int8_t * tile, float * scales, const uint8_t * w, uint64_t row_bytes,
    int64_t n0, int64_t n_out, int64_t k0) {
    static_assert(DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_IQ4_XS);
    static_assert(kTileI * kPairsPerStep == kThreads);
    constexpr int kBlockValues = DType == YUUKA_DTYPE_IQ4_NL ? 32 : 256;
    constexpr uint64_t kBlockBytes = DType == YUUKA_DTYPE_IQ4_NL ? 18 : 136;
    const int row = threadIdx.x % kTileI;
    const int pair = threadIdx.x / kTileI;
    const int group = row / kFragRows, lane = row % kFragRows;
    int32_t words[8] = {};
    float lo = 0.0f, hi = 0.0f;
    if (n0 + row < n_out) {
        const int64_t k = k0 + int64_t(pair) * 32;
        const uint8_t * block = w + (n0 + row) * row_bytes + (k / kBlockValues) * kBlockBytes;
        flash_dot32<DType>(block, int(k % kBlockValues), words, lo, hi);
    }
    auto * first = reinterpret_cast<int4 *>(tile + fragment_offset<false, kPairsPerStep>(
        group, pair, lane, 0));
    auto * second = reinterpret_cast<int4 *>(tile + fragment_offset<false, kPairsPerStep>(
        group, pair, lane, kSpan));
    *first = make_int4(words[0], words[1], words[4], words[5]);
    *second = make_int4(words[2], words[3], words[6], words[7]);
    scales[2 * pair * kTileI + row] = lo;
    scales[(2 * pair + 1) * kTileI + row] = hi;
}
```

- Verify: `flash_dot32<YUUKA_DTYPE_IQ4_XS>` (`kernels/hip/iq_decode.cuh:911-942`)
  indexes `qs = blk + 8 + 16 * (j / 32)` and `iq4xs_scale(blk, j / 32)`, and
  `iq4_digit(qs, j + i)` (`kernels/hip/quant.cuh:108-111`) masks `j & 15` and
  `(j & 16) >> 2`. `kHasMinimum` stays `false` for `IQ4_XS`.
- In `gemm_mmq_kernel` (`mmq_gemm.hip:430`):
  `if constexpr (DType == YUUKA_DTYPE_IQ4_NL || DType == YUUKA_DTYPE_IQ4_XS)`
  calls `stage_iq4_weights<DType>(...)`.
- In `launch_gemm_mmq_f32out` (`mmq_gemm.hip:678-737`):
  - Add `: dtype == YUUKA_DTYPE_IQ4_XS ? 136u` to `block_bytes` (`block_values`
    is `256` for `IQ4_XS`, enforcing `n_in % 256 == 0`).
  - Add `case YUUKA_DTYPE_IQ4_XS: launch_mmq_tile<YUUKA_DTYPE_IQ4_XS>(...); break;`.

#### 2. `backend/hip/bridge/bridge.cpp`, `backend/hip/bridge/yuuka_hip.h`, `backend/hip/hip.go`
- `bridge.cpp:704-709` (`validate_gemm_plan_op`) & `bridge.cpp:4350-4366`
  (`yuuka_gemm_mmq`): accept `YUUKA_DTYPE_IQ4_XS` alongside `Q4_K`/`Q5_K`/
  `Q6_K`/`IQ4_NL` (including the `validate_plan_spans` alignment/overlap check
  with `weight_bytes` alignment `2`, `input_bytes` `8`, `output_bytes` `4`,
  `scale_bytes` `8`, and the `out == w || out == qs || out == ds` check in
  `yuuka_gemm_mmq`).
- `backend/hip/hip.go:1158-1166` (`AddGemmMmqAt`): accept `tensor.IQ4XS` with
  256-value input alignment (`align = 256`).
- `backend/hip/bridge/yuuka_hip.h`: update `YUUKA_GEMM_PATH_MMQ` and
  `yuuka_gemm_mmq` comments to include `IQ4_XS` (keep `YUUKA_HIP_ABI_VERSION 16`).

#### 3. `engine/gpu/plan_qwen4exp_prefill.go` & `engine/gpu/qwen4_test.go`
- In `selectQwen4PrefillPath` (`plan_qwen4exp_prefill.go:28-44`):
  ```go
  case tensor.IQ4XS:
      if nIn%256 == 0 && nOut >= 64 && rows >= 128 {
          return hip.PrefillMMQ
      }
  ```
  - Automatically moves all 39 `IQ4_XS` dense matrices (including the 3
    `gemm_swiglu` `ffn_gate_shexp` / `ffn_up_shexp` pairs in
    `addQwen4PrefillMoE`, which now share the MoE `pf.xQ8`/`pf.xDS` via
    `ready = q8`!) off scalar `wmma_gemm.hip` onto `PrefillMMQ`.
- Add `IQ4XS` cases (`rows = 16, 64, 128, 347, 512`, `2560->6144`, `2560->640`)
  to `engine/gpu/qwen4_test.go`.

#### 4. `tests/hip/prefill_test.cpp`
- Extend `test_gemm_mmq_iq4nl` (or add `test_gemm_mmq_iq4xs`) to verify
  `YUUKA_DTYPE_IQ4_XS` via both direct `yuuka_gemm_mmq` and plan `YUUKA_OP_GEMM`
  (`YUUKA_GEMM_PATH_MMQ`) on `(2560, 6144, 512)` (aligned `attn_gate`) and
  `(2560, 640, 347)` (irregular row tail!), comparing against exact CPU FP32
  dot over Q8_1-decoded activations and IQ4_XS-decoded weights (`<= 2e-3f`).

### 2.1.2 `qwen4exp` K-Quant `direct_mmq` Shape Enablement

#### 1. `bench/hip/prefill_sweep.cpp` & `AI` Screening
- Add the four dominant `qwen4exp` K-quant shapes (`142.6 ms` total) to
  `bench/hip/prefill_sweep.cpp` (or pass via a dedicated `--qwen4-direct-mmq`
  flag) and measure generic vs `direct` (and `Swizzle` for `Q6_K` on
  `n_out in {10240, 12288}`) at `rows in {128, 347, 512, 1024}`:
  - `Q4_K`, `Q5_K`, `Q6_K`: `2560 -> 6144` (`attn_gate`), `2560 -> 10240`
    (`attn_qkv`), `2560 -> 12288` (`attn_q`), `6144 -> 2560` (`ssm_out` /
    `attn_output`), plus `2560 -> 640` (`ffn_{gate,up}_shexp`) and `2560 -> 512`
    (`attn_{k,v}`).

#### 2. `kernels/hip/gemm/mmq_gemm.hip`
- Update `measured_direct_shape` (`mmq_gemm.hip:603-631`) to admit **only the
  shapes measured faster on `AI`** across `Q4_K`, `Q5_K`, and `Q6_K` (all
  require `n_in % 256 == 0 && n_out % 128 == 0 && rows >= 128`; irregular row
  counts such as `347` or `313` automatically take `MaskRows = true` via
  `launch_direct_mmq` at `mmq_gemm.hip:637-643`).
- In `launch_mmq_tile` (`mmq_gemm.hip:580`): enable `Swizzle = true` for
  `YUUKA_DTYPE_Q6_K` as well **only if** `AI` sweep proves a win on
  `2560 -> 10240` / `2560 -> 12288` (`Q6_K` accounts for `99.9 ms` of the
  `142.6 ms`!).

#### 3. `tests/hip/prefill_test.cpp`
- Add correctness checks for the newly enabled `qwen4exp` direct `MMQ` shapes
  at both aligned (`rows = 512`) and masked irregular (`rows = 347`) row counts
  for `Q4_K`, `Q5_K`, and `Q6_K` (including `2560->10240` swizzled `Q6_K` if
  enabled), matching the existing MMQ reference tolerance.

### Stage P2.1 Gate (verify before starting Stage P2.2)
- Release build `0` warnings, `16/16` CTest pass, `go test -race -tags hip ./...`
  pass, `TestRealQwen4ExpGPU(Decode|Prefill)` pass.
- `BenchmarkRealQwen4GPUAttribution` confirms:
  - All `IQ4_XS` dense projections run `route = 3` (`MMQ`) and drop from
    `57.6 ms` to **`<= 24 ms`**.
  - K-quant `MMQ` (`155.6 ms` baseline) drops measurably on the newly enabled
    `qwen4exp` direct shapes.
  - 512-row `dense_gemm` drops from `406.3 ms` to **`<= 340 ms`**.

---

## 3. Stage P2.2: Native `gfx1151` `BF16` Direct-WMMA & Split-K Kernel (Path A)

Deliver Stage P2.2 as **1 or 2 clean atomic commits** (Commit 1: native `gfx1151`
`BF16` Direct-WMMA + Split-K kernel + bridge integration + CTests; Commit 2:
`hc_up` route switch + `AI` attribution & full irregular-length verification).

### 3.1 Exact Kernel Design (`kernels/hip/gemm/gemm_bf16_wmma.hip`)

Create a focused new HIP source file `kernels/hip/gemm/gemm_bf16_wmma.hip` and
add it to `yuuka_hip` in `CMakeLists.txt:34-61` (compiles cleanly with
`-Wall -Wextra -Werror`; zero external dependencies!).

**Verified ROCm 10.1 / `gfx1151` intrinsic (confirmed in
`/opt/rocm/core-10.1/include/rocwmma/internal/wmma_impl.hpp:449-459`):**
```cpp
#if defined(__gfx1151__)
using BF16Operand = short __attribute__((ext_vector_type(16)));
using BF16Accum   = float __attribute__((ext_vector_type(8)));
using BF16Words   = uint32_t __attribute__((ext_vector_type(8)));
// Intrinsic: __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c)
#endif
```

**Conflict-free XOR LDS layout (identical to `wmma_gemm.hip:594-609`):**
```cpp
template <int TileRows>
__device__ __forceinline__ int bf16_half8_offset(int row, int k8) {
    return k8 * TileRows + (row ^ k8);
}

template <int TileRows>
__device__ __forceinline__ BF16Operand load_bf16_operand(
    const uint4 * tile, int row, int k16, int half_wave) {
    const uint4 first  = tile[bf16_half8_offset<TileRows>(row, 2 * k16 + half_wave)];
    const uint4 second = tile[bf16_half8_offset<TileRows>(row, 2 * k16 + (half_wave ^ 1))];
    const BF16Words words{first.x, first.y, first.z, first.w,
                          second.x, second.y, second.z, second.w};
    return __builtin_bit_cast(BF16Operand, words);
}
```
Notice `k8 in 0..7` (`StepK = 64 -> 8` vectors of 8 BF16s) and `TileRows in {64, 128}`:
`row ^ k8` is a bijection on `0..TileRows-1` with **0% LDS bank conflicts**!

**Both `x16` (`BF16`) and `w` (`BF16`) stage with pure 128-bit `uint4` loads:**
- `stage_bf16_tile<TileRows, StepK>`:
  - `kSpans = StepK / 8 = 8`, `idx = threadIdx.x; idx < TileRows * 8; idx += 256`:
  - `r = idx / 8`, `k8 = idx % 8`:
  - If `base_row + r < limit_row`: `packed = *reinterpret_cast<const uint4 *>(src + (base_row + r) * n_in + k0 + 8 * k8)` (where `src` is `const uint16_t *`); else `packed = make_uint4(0, 0, 0, 0)`.
  - `tile[bf16_half8_offset<TileRows>(r, k8)] = packed;`
- Zero scalar unpacking, zero `BF16 -> FP16` conversion, single LDS buffer
  (maximizes occupancy on `gfx1151`).

**Two specialized tile configurations (256 threads = 8 waves/block, `StepK = 64`):**

1. **Config A — Wide-Output Tile (`TileM = 64, TileN = 128, StepK = 64, SplitK = 1`):**
   - **Targets:** `hc_up` (`320 -> 10240`, 95 ops), `ple_key` (`2560 -> 10240`),
     `ple_value` (`2560 -> 2560`), `indexer.q_proj` (`2560 -> 512`), and any
     wide `BF16` matrix with `n_in % 64 == 0 && n_out % 128 == 0` when
     `n_out >= 512`.
   - **Warp decomposition:** `2` M-waves x `4` N-waves (`wave_m = wave / 4`,
     `wave_n = wave % 4`). Each wave computes a `2 x 2` tile of `16 x 16`
     fragments (`32 x 32` output, `4` `BF16Accum` = `32` VGPRs):
     - `m_base = wave_m * 32`, `n_base = wave_n * 32`.
     - For `k16 = 0..3`: load `a[0..1]`, load `b[0..1]`, execute `4`
       `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` calls.
   - **LDS:** `inputs (64 * 8 * 16 B = 8 KiB) + weights (128 * 8 * 16 B = 16 KiB) = 24 KiB`
     -> **2 resident blocks = 16 waves/CU** on `gfx1151`!
   - **Grid:** `dim3(n_out / 128, (batch + 63) / 64)` (`80 x 8 = 640` blocks for
     `hc_up` at 512 rows; handles **any arbitrary `batch`** including `73, 347,
     313, 65` via `if (gm < batch)`!).
   - **Epilogue:** Direct FP32 global stores (`gm = m0 + m_base + ti * 16 + 2 * e + half_wave`,
     `gn = n0 + n_base + tj * 16 + (lane & 15)`, guarded by `if (gm < batch)`).

2. **Config B — Deep-K / Narrow-N Split-K Tile (`TileM = 64, TileN = 64, StepK = 64`):**
   - **Targets:** `hc_down` (`10240 -> 320`, 95 ops — currently `93.57 ms` on
     `rocBLAS`!), `indexer.k_proj` (`2560 -> 128`), and any `n_in % 64 == 0 &&
     n_out % 64 == 0` matrix with `n_out < 512`.
   - **Warp decomposition:** `2` M-waves x `4` N-waves (`2 x 1` fragments per
     wave = `32 x 16` output, only **`16` VGPRs**!).
   - **LDS:** `inputs (8 KiB) + weights (8 KiB) = 16 KiB` -> **4 resident blocks
     = 32 waves/CU** on `gfx1151`!
   - **Deterministic Split-K:** The AI sweep for `10240 -> 320` selects
     8 slices at 128 rows, 4 from 129 through 384 rows, and 2 above
     384 rows. Below 128 rows, use native WMMA with one K slice to
     preserve greedy token parity on the short prompt.
     - Enabled when `n_in >= 2048 && n_in % (split_k * 64) == 0 &&
       scratch_bytes >= uint64_t(split_k) * batch * n_out * sizeof(float) &&
       (uintptr_t(scratch) & 15u) == 0`.
       (Check `qwen4exp`: `pf.yF16` is `10 MiB` at `512` rows and `20 MiB` at
       `1024` rows. The selected `split_k = 2` on `hc_down` at 512 rows
       needs `2 * 512 * 320 * 4 B = 1.25 MiB` within that allocation.)
     - Grid: `dim3(n_out / 64, (batch + 63) / 64, split_k)` (`5 x 8 x 2 = 80`
       blocks for `hc_down` at 512 rows).
     - Each slice `s = blockIdx.z` runs `k_begin = s * (n_in / split_k)` to
       `k_end = (s + 1) * (n_in / split_k)` and writes FP32 partials to
       `partial + s * (batch * n_out) + gm * n_out + gn`.
     - Followed immediately on the same stream by a deterministic
       `splitk_reduce_f32_kernel` (vectorized `float4` loads/stores when
       `(batch * n_out) % 4 == 0 && (uintptr_t(out) & 15u) == 0` with scalar
       fallback, summing slice `0..split_k-1` in fixed ascending order into
       `out` — zero atomics, bit-deterministic across runs!).
     - If K is too short or does not divide evenly, or the scratch reservation
       is small or unaligned, launch `SplitK = 1` writing directly to `out`.

### 3.2 Integration & Dispatch (`yuuka_kernels.h`, `bridge.cpp`, `plan_qwen4exp_prefill.go`)

1. **`kernels/hip/yuuka_kernels.h`:**
   Declare:
   ```cpp
   bool launch_gemm_bf16_wmma_direct(float * out, void * scratch,
                                     uint64_t scratch_bytes, const void * x16,
                                     const void * w, uint64_t n_in,
                                     uint64_t n_out, uint64_t batch,
                                     hipStream_t stream);
   ```
   Returns `true` when compiled for `gfx1151` and the shape/alignment match
   (`n_in % 64 == 0`, `n_out % 64 == 0`, `x16` and `w` 16-byte aligned,
   `batch >= 32`); returns `false` otherwise so `bridge.cpp` falls back cleanly
   to `launch_gemm_blas_bf16` (preserving full coverage of arbitrary shapes and
   non-16B-aligned offsets!).

2. **`backend/hip/bridge/bridge.cpp` (`launch_gemm_dispatch`, around line 2781):**
   Inside `if (path == YUUKA_GEMM_PATH_BLAS)` for `dtype == YUUKA_DTYPE_BF16`,
   attempt the native direct path **before** acquiring `owner->bf16_blas_mutex`
   or creating a `rocBLAS` handle:
   ```cpp
   const uint64_t scratch_avail =
       (op.flags & YUUKA_OP_FLAG_BF16_SCRATCH) != 0
           ? op.n[3] : (n_out * batch * 2);
   if (yuuka::launch_gemm_bf16_wmma_direct(out, out16, scratch_avail, x16, w,
                                           n_in, n_out, batch, stream)) {
       return YUUKA_OK;
   }
   ```
   Otherwise execute the existing `launch_gemm_blas_bf16(...)` path untouched!
   Check the HIP launch status on the native route before reporting success.
   With the explicit `BF16_SCRATCH` flag, BF16 GEMM uses `n[3]` to declare the
   writable reservation starting at `off[3]`. The bridge validates its size
   and checks it against the input and output spans before dispatch. Calls
   without the flag keep the existing 16-bit scratch span. The Qwen4 planner reserves its
   dedicated `pf.yF16` explicitly, since the allocation alone does not
   describe a caller's writable range.

3. **`engine/gpu/plan_qwen4exp_prefill.go:33-36` (`selectQwen4PrefillPath`):**
   - Measure `hc_up` (`320 -> 10240`) with `PrefillBLAS` (`CastBF16` + native
     `64x128` BF16 Direct-WMMA) vs `PrefillWMMA` (`46.79 ms`) across
     `rows in {73, 128, 347, 512, 1024}` on `AI`.
   - Remove the temporary `if nIn == 320 && nOut == 10240 ... return hip.PrefillWMMA`
     override once `AI` confirms `PrefillBLAS` beats `PrefillWMMA`!
   - Also keep `ffn_gate_inp.weight` (MoE router) strictly on P1's FP32-tile
     `GemmAuto` path.

4. **`tests/hip/prefill_test.cpp`:**
   - Extend `test_gemm_blas_bf16` to test ALL native `BF16` Direct-WMMA modes:
     - `hc_down` `(10240, 320, 512)` and irregular `(10240, 320, 347)` with BOTH
       large Split-K scratch (`>= 4 * batch * n_out * 4`, exercising Split-K +
       deterministic reduce!) AND tight 2B scratch (`2 * batch * n_out`,
       exercising `SplitK = 1`!), verifying bitwise run-to-run determinism and
       `<= 1e-3f * (1 + |expected|)` vs CPU BF16 reference.
     - `hc_up` `(320, 10240, 512)` and irregular `(320, 10240, 73)` (exercising
       `64x128` wide tile and non-64-multiple `batch`!).
     - `ple_key` `(2560, 10240, 128)`, `indexer.k_proj` `(2560, 128, 347)`,
       and unaligned `(320, 130, 79)` (`n_out % 64 != 0`, explicitly verifying
       the `rocBLAS` fallback!).

---

## 4. Acceptance Criteria & Verification Commands (`AI` Container)

Run on `AI` (`kurfuerst@192.168.254.101`, port `11022`, `gfx1151`):

```bash
# 1. Clean Release build (0 warnings) & full CTest suite
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# 2. Go build, vet, and race-enabled CPU + HIP suites
GO=/home/kurfuerst/yuuka-bench-bfd36c0/go-debs/usr/lib/go-1.24/bin/go
$GO build ./...
$GO build -tags hip ./...
$GO vet ./...
$GO vet -tags hip ./...
$GO test -count=1 -race ./...
$GO test -count=1 -race -tags hip ./...

# 3. Real 79 GiB GPU decode + chunked prefill correctness gates
export YUUKA_TEST_QWEN4_MODEL=/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
$GO test -count=1 -v -timeout 20m -tags hip ./engine/gpu \
  -run '^TestRealQwen4ExpGPU(Decode|Prefill)$'

# 4. P2b Attribution & per-projection verification
$GO test -count=1 -v -tags hip ./engine/gpu -run '^$' \
  -bench '^BenchmarkRealQwen4GPUAttribution$' -benchtime 1x

# 5. Token-matched aligned + irregular real-world prompt lengths (64/64 greedy parity & timing)
$GO build -tags hip -o build/yuuka-compare ./bench/prefill-compare
./build/yuuka-compare -model "$YUUKA_TEST_QWEN4_MODEL" -tokens /tmp/p2b-prompt.i32 -prompt 2113 -write-tokens
for n in 73 128 347 512 513 1337 2048 2113; do
  echo "=== PROMPT=$n ==="
  ./build/yuuka-compare -model "$YUUKA_TEST_QWEN4_MODEL" -tokens /tmp/p2b-prompt.i32 \
    -prompt "$n" -chunk 512 -warmup 1 -reps 3 -decode 64 -decode-greedy
done
rm -f /tmp/p2b-prompt.i32

# 6. Local hygiene & isolation checks
gofmt -l $(find . -name '*.go' -not -path './vendor/*')
git diff --check
! grep -rn "qwen3.8flash" . --exclude-dir=.git --exclude-dir=qwen3.8flash
```

**Pass gates:**
1. Zero compiler warnings in Release build (`-Wall -Wextra -Werror`); `16/16`
   CTests pass (including new `IQ4_XS` MMQ, `qwen4exp` direct `MMQ` at aligned
   + irregular `rows = 347`, and native `BF16` Direct-WMMA `64x128` + Split-K +
   tight-scratch `SplitK = 1` + `rocBLAS` fallback tests).
2. `go test -count=1 -race ./...` and `go test -count=1 -race -tags hip ./...`
   pass with zero regressions on `qwen35`, `qwen35moe`, and `qwen4exp`.
3. `TestRealQwen4ExpGPUDecode` and `TestRealQwen4ExpGPUPrefill` pass (`16/16`
   decode, all chunk sizes `1/17/128/256/512/1024`, `2060` eviction, `blk.47`
   crop delta `0`), and ALL 8 aligned + irregular prompt lengths
   (`73, 128, 347, 512, 513, 1337, 2048, 2113`) match baseline / `strix-llama.cpp`
   **`64/64` greedy tokens** with zero decode throughput regression.
4. `BenchmarkRealQwen4GPUAttribution` (warm boost clock, 512 rows) confirms:
   - `IQ4_XS` dense projections drop from `57.6 ms` to **`<= 24 ms`**,
   - K-quant dense `MMQ` drops measurably from `155.6 ms`,
   - `hc_down` + `hc_up` + `ple_key` drops from `146.6 ms` to **`<= 75 ms`**,
   - Total 512-row `dense_gemm` drops from `406.3 ms` to **`< 280 ms`**
     (well below the original `< 315 ms` P2 target!) and 512-row prefill
     reaches **`>= 585 tok/s`**.

## 5. AI measurements

### P2.1 — IQ4_XS and K-quant Direct MMQ

The sweep ran on Radeon 8060S (gfx1151) with ROCm 10.1 and automatic GPU
power management. `yuuka_prefill_sweep --qwen4-direct-mmq` timed MMQ after
Q8_1 staging. Each trial used two warmups and nine measured launches. The
timing includes host submission and event wait. The three trials rotated
the generic build (`d84acc7`), a build enabling Direct MMQ on all six
screened geometries for each dtype, and the same build with Q6_K swizzling
for the two wide outputs. The same sweep executable linked each library
using `LD_LIBRARY_PATH`. Entries below are the median time in milliseconds
at 512 rows.

| Projection | Q4_K generic → direct | Q5_K generic → direct | Q6_K generic → selected |
| --- | ---: | ---: | ---: |
| `2560 → 6144` | 0.831 → 0.626 | 0.857 → 0.698 | 1.100 → 0.848 |
| `2560 → 10240` | 1.375 → 1.063 | 1.447 → 1.135 | 1.816 → 1.431 (swizzled) |
| `2560 → 12288` | 1.705 → 1.302 | 1.773 → 1.385 | 2.241 → 1.701 (swizzled) |
| `6144 → 2560` | 0.757 → 0.587 | 0.804 → 0.645 | 1.089 → 0.793 |

All selected cells were faster at 128, 347, 512, and 1024 rows. The
`2560 → 512/640` cells showed inconsistent changes across row counts or
trials and retain generic MMQ. The new dispatch is bounded to the measured
128–1024-row range.

The standard real-model attribution at 512 rows reported 42 IQ4_XS GEMMs
on route 3, totaling 19.09 ms. K-quant MMQ totaled 120.41 ms versus
155.35 ms in the P2 warm sweep using the same route-3 grouping. The
standard and two warm-sweep `dense_gemm` totals were 335.50, 331.46,
and 336.47 ms. All meet the P2.1 performance gate of at most 340 ms.

The Release build and all 16 CTests passed, as did Go build, vet, and race
tests with and without HIP. Real-model GPU decode matched all 16 greedy
tokens and graph logits bitwise. Chunked prefill passed the 2060-token
eviction case and final-layer crop comparison with zero logit delta.

### P2.2 — Native BF16

A standalone HIP plan timed the BF16 cast and GEMM together with host
submission and wait. Each variant used four warmups and 20 timed
executions per trial, with medians across three trials. For
`hc_down` (`10240 → 320`), the fastest measured split counts and times
were:

| Rows | P2.1 rocBLAS (ms) | Fastest Split-K count | Native (ms) |
| ---: | ---: | ---: | ---: |
| 73 | 0.441 | 8 | 0.066 |
| 128 | 0.455 | 8 | 0.071 |
| 347 | 0.615 | 4 | 0.153 |
| 512 | 0.878 | 2 | 0.336 |
| 1024 | 1.790 | 2 | 1.198 |

At 73 tokens, the 2-, 4-, and 8-slice paths each diverged from the
baseline at greedy token 28. The first 27 generated IDs matched. Running
the same native kernels on one K slice below 128 rows restored parity.
This preserves native BF16 for irregular short chunks with a single FP32
accumulation.

For `hc_up` (`320 → 10240`), the real-model A/B changed only the
projection route. The values below sum GPU events for the 95 affected
projections in a prefill plan with final-layer crop enabled. The standalone
plan sweep also favored native BF16 at each row count when including
the additional activation cast.

| Rows | Previous FP16 WMMA (ms) | Native BF16 WMMA (ms) |
| ---: | ---: | ---: |
| 73 | 14.54 | 5.80 |
| 128 | 16.25 | 7.00 |
| 347 | 38.90 | 14.61 |
| 512 | 49.12 | 17.98 |
| 1024 | 83.41 | 28.90 |

After the short-prompt correction, two repetitions of the warm attribution
sweep produced the following 512-row results. Throughput uses three
unprofiled prefill samples with crop enabled after each attribution sweep.

| Metric | P2b gate | Warm run 1 | Warm run 2 |
| --- | ---: | ---: | ---: |
| `dense_gemm` GPU time (ms) | < 280 | 242.75 | 244.31 |
| `hc_down` + `hc_up` + `ple_key` (ms) | ≤ 75 | 58.17 | 57.95 |
| Prefill (tok/s) | ≥ 585 | 594.35 | 595.50 |

### Matched-input prefill and decode

These runs used the same token prefixes and F16 KV on one request, a
512-row chunk limit, one warmup, three timed repetitions, and 64 greedy
decode steps. Throughput uses the median duration. Both P2b stages matched
the P2 baseline and strix-llama.cpp on all 64 generated IDs and the final
argmax for each length.

| Prompt tokens | P2 prefill (tok/s) | P2.1 prefill (tok/s) | Final prefill (tok/s) | strix prefill (tok/s) | P2 → final decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 73 | 242.33 | 234.74 | 276.45 | 287.97 | 23.89 → 24.10 |
| 128 | 331.42 | 356.86 | 446.43 | 419.09 | 23.88 → 24.00 |
| 347 | 458.41 | 464.23 | 544.99 | 689.85 | 23.63 → 23.72 |
| 512 | 507.78 | 506.19 | 600.37 | 803.46 | 23.38 → 23.47 |
| 513 | 478.38 | 502.28 | 571.46 | 768.99 | 23.43 → 23.47 |
| 1337 | 477.12 | 525.02 | 582.66 | 774.15 | 22.39 → 22.50 |
| 2048 | 506.07 | 530.29 | 588.55 | 801.98 | 21.35 → 21.40 |
| 2113 | 458.33 | 498.59 | 555.73 | 724.09 | 21.25 → 21.32 |

One earlier matched-input run measured 569.26 tok/s at 512 tokens with
the same 512-row dispatch. Use the warm runs above for the warm-boost
performance gate. The input token file has SHA-256
`e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30`.
Raw AI logs are in `/var/tmp/yuuka-prefill-p2b.sdi1fA` with
`base-`, `p21-`, `p22f-`, and `ref-` filename prefixes.

The final Release build reported zero compiler warnings. All 16 CTests,
Go build and vet with and without HIP, and both uncached Go race suites
passed. The Qwen3.8 real-model GPU tests passed 16/16 decode steps and
bitwise graph logits, 2060-token eviction, and a final-layer crop logit
delta of zero. The Qwen3.5 and Qwen3.6 regression set passed all seven GPU
and two CPU cases without skips.
