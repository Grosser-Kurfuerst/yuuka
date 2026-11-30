# Phase P5b Implementation Handoff: Dense `hc_down` Occupancy, `ssm_alpha/beta` Pairing, Native-WMMA Sparse QSA, and Official Benchmark Refresh

This document is the standalone implementation specification for **Phase P5b**
of the `qwen4exp` prefill optimization track (branch `model/qwen3.8flash-next`,
following Phase P5a). Its goal is to capture the remaining `30–55 ms` at 512
rows and `45–70 ms/chunk` at 8192 tokens so `yuuka` **cleanly surpasses
`strix-llama.cpp` across all canonical prompt lengths (`128 / 512 / 2048 /
8192`) at matched `chunk = 512`**, then refresh the official benchmark record
and upstream documentation.

**Key invariants:**

- **Zero ABI bump:** Keep `YUUKA_HIP_ABI_VERSION 17` unchanged.
- **Explicitly rejected path (measured on `AI`, 2026-12-01):** Do **not** route
  `qwen4exp` GDN (`48 heads, 16 groups, state=128, rows=512`) to the existing
  WY chunkwise kernel (`launch_gdn_chunked_f32`, `kernels/hip/prefill/gdn_chunk.hip:515`).
  Direct measurement on `AI` (`Radeon 8060S`, ROCm 10.1, 20-run median) proved:
  - `splitreg (no prep)`: `2.5206 ms/layer` (`90.74 ms` / 36 layers)
  - `prepared (current)`: **`1.1431 ms/layer` (`41.15 ms` / 36 layers)**
  - `chunked WY (scratch)`: **`4.2901 ms/layer` (`154.44 ms` / 36 layers — 3.75x slower!)**
- **Single-LDS `gfx1151` discipline:** Keep LDS compact (`<= 24 KiB`) and zero
  VGPR spills.
- **English-only repository text:** All comments, commit messages, and docs
  must be in English. Never mention `docs/qwen3.8flash/` outside
  `docs/qwen3.8flash/`.

---

## 1. Remaining Target Budget After P4b + P5a

| Stage | Current (`c95d916`) | Bottleneck | P5b target | Expected saving |
| --- | ---: | --- | ---: | ---: |
| `hc_down` (`10240 -> 320`, 95 ops) | `39.08 ms` (`8.2 TFLOPS`) | Narrow `N=320` yields only `5 × 8 × 2 = 80` blocks at 512 rows (vs `hc_up` `18.4 TFLOPS`, `17.3 ms` for the same FLOPs!) | **`<= 26 ms`** | **`~13–15 ms`** |
| `ssm_alpha + ssm_beta` (`2560 -> 48`, 36×2 ops) | `11.28 ms` (`4.70 + 6.59`) | Two separate narrow kernels reading identical `subIn` (`5.24 MB × 36`) twice | **`<= 6.5 ms`** | **`~4.5–5 ms`** |
| Sparse `qsa_attention` (8192 final 512 rows) | `56.24 ms` | `attention_sparse_wmma` (`qsa.hip:284-410`) still uses `rocwmma::load_matrix_sync` / `mma_sync` | **`<= 42 ms`** | **`~14 ms/chunk`** at 8192 |
| GDN `recurrent_chunk` (`prepared` path, 36 layers) | `44.97 ms` (profiled) / `41.15 ms` (standalone) | Separate `conv1d_chunk`, `gdn_prepare_splitreg`, `gdn_chunk_prepared`, `gdn_norm_gate_rows` write/read `conv` (`21 MB`) and `out` (`12.6 MB`) | **`<= 34 ms`** (optional if needed) | **`~7–11 ms`** |

---

## 2. Exact Design & Code Change Points

### 2.1 `hc_down` Occupancy & Unroll Tuning (`kernels/hip/gemm/gemm_bf16_wmma.hip`)

Look at `gemm_bf16_wmma.hip:168-177`:
- At `rows = 512`, `n_in = 10240`, `n_out = 320`, `gemm_bf16_direct<64>` launches
  `dim3(320/64 = 5, 512/64 = 8, splits = 2) = 80` blocks (`2` blocks/CU), with
  each block holding `8` warps (`2 × 4` over `64 × 64`) and looping over `80`
  K-steps (`5120 / 64`).
- **Two clean, measured candidates to screen on `AI` (`hc_down` standalone plan):**
  1. **`TileM = 32, TileN = 64` (`4` warps = `128` threads/block, `12 KiB` LDS):**
     - Doubles `gridDim.y` from `8` to `16` -> `5 × 16 × 2 = 160` blocks (4
       blocks/CU!) or `5 × 16 × 4 = 320` blocks (8 blocks/CU!) while halving
       per-block threads and shrinking `input_tile` LDS from `8 KiB` to `4 KiB`
       (`12 KiB` total LDS -> 5 blocks/CU residency!).
     - Each warp computes `2 × 1` `16×16` tiles (`32 × 16`), keeping the exact
       same register accumulator footprint as `64 × 64` at half the block size.
  2. **Single-file compiler unroll A/B test (`CMakeLists.txt`):**
     - Screen `set_source_files_properties(kernels/hip/gemm/gemm_bf16_wmma.hip PROPERTIES COMPILE_OPTIONS "-mllvm;-amdgpu-unroll-threshold-local=700")`
       on `hc_down` (`10240 -> 320`) and `hc_up_read_mix` (`320 -> 10240`) across
       `rows = 73, 128, 347, 512, 1024`.
- Keep only the configuration that wins across `128–1024` rows while preserving
  bitwise determinism and `<= 1e-3 * (1 + |ref|)` accuracy (and keeping
  `splits = 1` for `batch < 128` to protect 73-token greedy parity!).

---

### 2.2 `ssm_alpha` + `ssm_beta` Shared-Input Narrow BF16 Kernel (`kernels/hip/gemm/gemm.hip`)

Look at `gemm.hip:141-170` (`gemm_bf16_narrow_kernel`) and
`plan_qwen4exp_prefill.go:231-236`:
- `ssm_beta` (`2560 -> 48`, `6.59 ms`) and `ssm_alpha` (`2560 -> 48`, `4.70 ms`)
  both read the exact same FP32 `pf.subIn` (`5.24 MB`) across 36 GDN layers.
- **Two zero-ABI options (pick the simpler one if equal in speed):**
  - **Option A (zero ABI, no planner change):** Optimize `gemm_bf16_narrow_kernel`
    (`gemm.hip:141-170`, launched at `gemm.hip:310-322`) — currently each wave
    owns 1 output channel and loads `8` rows of `x`, so `48` channels re-read
    `x` `48` times! When `n_out < kRouterCols && n_out % 4 == 0 && n_in % 4 == 0 && vector_aligned`,
    dispatch to `gemm_bf16_narrow_4ch_kernel` where each wave owns **4 output
    channels × 4 rows** (sharing `float4 x` across 4 output channels, just like
    `gemm_bf16_four_channels_kernel` at `gemm.hip:103-136`!), keeping the
    existing `gemm_bf16_narrow_kernel` for non-4-multiple `n_out`. This cuts
    `x` loads by **4x** for BOTH `ssm_alpha` and `ssm_beta` (`11.28 ms -> ~6 ms`)
    with **zero ABI or planner changes**!
  - Verify on `rows = 73 / 128 / 347 / 512` that `gemm_bf16_narrow_4ch_kernel`
    preserves `max abs <= 1e-5` vs FP32 reference and `64/64` greedy parity.

---

### 2.3 Native `gfx1151` FP16 WMMA for Sparse `qsa_attention` (`kernels/hip/attention/qsa.hip`)

Look at `attention_sparse_wmma` (`qsa.hip:284-410`):
- Currently takes **`56.24 ms`** on the final 512 rows at 8192 tokens, using
  `rocwmma::load_matrix_sync` and `rocwmma::mma_sync` for both QK and PV.
- Under `#if defined(__gfx1151__)`, replace `rocwmma::load_matrix_sync` /
  `rocwmma::mma_sync` with native `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`
  (identical `half __attribute__((ext_vector_type(16)))` operand layout already
  verified in `kernels/hip/gemm/wmma_gemm.hip:586-728` and
  `kernels/hip/prefill/attention_wmma.hip`), using XOR bank-conflict-free single
  LDS for `qh` and `tile` (`kSparseKeys = 16`, `kHeadTile = 256`).
- Keep the existing `rocwmma` path under `#else` for non-`gfx1151` builds.
- Target: sparse `qsa_attention` at 8192 tokens **`56.24 ms -> <= 42 ms`**
  (`>= 14 ms/chunk` saved).

---

### 2.4 Optional GDN `prepared` DRAM-Traffic Trim (`kernels/hip/prefill/prefill.hip`)

Only if needed after 2.1–2.3 (or if clean and `< 80` lines):
- Keep `gdn_chunk_prepared_f32_kernel` (proven `3.75x` faster than `chunked WY`
  on 48-head `qwen4exp`).
- Vectorize `conv1d_chunk_f32_kernel` and `gdn_norm_gate_rows_f32_kernel`
  (`prefill.hip:950,986`) with `float4` loads/stores where `conv_dim % 4 == 0`
  and `state_size % 4 == 0` (cutting launch/memory overhead inside the `41.15 ms`
  GDN budget by `~5–8 ms` with zero algorithmic risk and exact FP32 parity).

---

### 2.5 Official Benchmark & Documentation Refresh

1. **`docs/benchmarks/qwen3.8_flash_next_iq3_s.md`:**
   - Re-run the full matched-input benchmark against `strix-llama.cpp` at
     `chunk = 512`, F16 KV, across all 10 aligned + irregular lengths
     (`73, 128, 347, 512, 513, 1337, 2048, 2113, 4127, 8192`), plus graph
     replay at `512` and `8192`, `BenchmarkRealQwen4GPUAttribution` (at
     `pos = 0` and `pos = 7680`), `BenchmarkRealQwen4GPUPrefixTTFT`, and CLI
     `--backend hip --graph --chat` smoke.
   - Add a **separate, clearly labeled** service-mode long-prompt table
     comparing `chunk = 1024` vs `chunk = 512` at `2048 / 4127 / 8192` tokens
     (never mixing `chunk = 1024` into the matched `chunk = 512` `strix` table).
   - Record all rejected paths with measured evidence (including `chunked WY`
     GDN `154.44 ms` vs `41.15 ms` `prepared`, double-buffered LDS on `gfx1151`,
     and uniform-routing `J=16` skew trap).
2. **`docs/kernels.md` & `docs/architecture.md`:**
   - Document ABI `17` (`YUUKA_OP_HC_WRITE_NORM`, `YUUKA_OP_HC_UP_READ_MIX`,
     optional BF16 output on `YUUKA_OP_HC_NORM`), flattened MoE tile
     scheduling, `kStepK = 64` zero-spill fused `gate_up`, vectorized `IQ4` LUT,
     tiled `qsa_select`, and native-WMMA sparse `qsa_attention`.
   - Ensure **zero** references to `docs/qwen3.8flash/` appear anywhere outside
     `docs/qwen3.8flash/`.

---

## 3. Estimated Scale & Acceptance Criteria (`AI` Container)

- **Estimated change scale:** ~`250–340` net lines across `6` files
  (`gemm_bf16_wmma.hip`, `gemm.hip`, `qsa.hip`, `prefill.hip`, tests, and
  benchmark/kernel docs; zero ABI bump).
- **Pass gates:**
  1. Clean Release CMake build (`0` warnings) + `16/16` CTests pass.
  2. `go build` / `go vet` / `go test -count=1 -race` (CPU + HIP),
     `TestRealQwen4ExpGPU(Decode|Prefill)`, CLI `--graph --chat` smoke, and
     `qwen35`/`qwen35moe` full regressions pass with zero skips.
  3. **Dual-corpus parity & speed (`chunk = 512`, F16 KV, aligned + irregular lengths):**
     - Fixed historical corpus (`prompt.i32`): all 10 lengths
       (`73, 128, 347, 512, 513, 1337, 2048, 2113, 4127, 8192`) match
       `strix-llama.cpp` on **`64/64` greedy tokens** and final argmax with
       zero decode regression, and **beat `strix-llama.cpp` across all canonical
       lengths**:
       - `128 tok`: **`> 460 tok/s`** (beats `strix` `414 tok/s`),
       - `512 tok`: **`>= 820 tok/s`** (beats `strix` `807 tok/s`),
       - `2048 tok`: **`>= 780 tok/s`** (beats `strix` `774 tok/s`),
       - `8192 tok`: **`>= 720 tok/s`** (beats `strix` `694 tok/s`),
       - 8192-vs-512 prefill drop `< 15%`.
     - **Diverse repo-docs corpus (`diverse.i32`):** aligned + irregular lengths
       (`73, 347, 512, 1337, 2048, 2113, 4127, 8192`) match `strix-llama.cpp`
       on greedy continuation with zero decode regression and **beat
       `strix-llama.cpp` on real-world text** (`> 615 tok/s` at `347`,
       `> 735 tok/s` at `512`, `> 685 tok/s` at `1337`).
  4. Local hygiene: `gofmt`, `git diff --check`, zero `qwen3.8flash` references
     outside `docs/qwen3.8flash/`.
