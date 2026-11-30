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

## 4. AI implementation results

The HC and narrow-projection sweep uses one native op at a time on gfx1151
with a fixed buffer layout, five warmups and 21 timed device-event samples.
It compares the median and verifies repeated-output determinism. The
`hc_down` shape uses BF16 input and the native Split-K scratch contract.

| Rows | M64 control, ms | M32, ms | M32/unroll 700, ms | M32/four slices, ms |
| ---: | ---: | ---: | ---: | ---: |
| 73 | 0.165 | 0.190 | 0.188 | 0.184 |
| 128 | 0.057 | 0.048 | 0.049 | 0.048 |
| 347 | 0.141 | 0.160 | 0.156 | 0.159 |
| 512 | 0.193 | 0.208 | 0.209 | 0.200 |
| 1024 | 0.410 | 0.490 | 0.493 | 0.485 |

The four-slice candidates apply the override at 512 and 1024 rows. The
`hc_up_read_mix` 512-row median was 0.195 ms in the control and 0.189 ms
with the higher unroll threshold, while the 1024-row median increased
from 0.498 to 0.509 ms. The real 512-row attribution measured 64.96 ms
for all 95 down projections at M64, 101.28 ms at M32, 101.55 ms at M32
with four slices, and 72.79 ms at M64 with four slices. M64 retains its
prior split table, including one slice below 128 rows. The 26 ms down
gate remains open.

At 512 rows, the narrow 2560-to-48 op fell from 0.116 ms to 0.041 ms in
the standalone sweep. The four-channel kernel reuses each FP32 activation
across four BF16 weight rows and preserves the per-channel reduction
order. Against the ordered FP32 reference, the largest CTest absolute
error across the 73-, 128-, 347-, and 512-row cases was `8.11e-6`.
The 512-row model attribution measured 4.61 ms for alpha and beta
combined in the M64 candidate, below the 6.5 ms gate.

The initial native sparse path passed the F16, F32, and Q8_0 KV fixtures,
including the scalar alignment fallback, and the non-gfx1151 path
compiled for gfx1100. The native F16 kernel uses 20,144 bytes of LDS
and no spilled vector registers.

A second native PV layout packed eight consecutive keys into a vector
for each output column. It reduced the F16 register allocation from
181 to 132 VGPRs and passed the same QSA tests. In the final-512-row
model profile at position 7680 it took 60.90 ms, compared with 57.41 ms
for paired-key staging. The paired-key layout was retained. The two
read-only code reviews returned no blocking issues.

| Device attribution | P5a, ms | P5b, ms | P5b gate, ms |
| --- | ---: | ---: | ---: |
| HC down, 512 rows | 63.36 | 63.98 | <= 26 |
| SSM alpha plus beta, 512 rows | 11.27 | 4.73 | <= 6.5 |
| Sparse QSA, 512 rows at position 7680 | 56.56 | 60.32 | <= 42 |

The narrow projections met their attribution gate. The retained sparse
kernel remained above its latency target in the full-plan profile.
GDN uses the measured prepared recurrence on the 48-head model.

The final matched fixed-corpus run retained 64/64 greedy tokens and the
same final argmax versus P5a and strix at all ten lengths. It measured
458.72, 629.57, 641.95, and 637.11 tok/s at 128, 512, 2048, and 8192
tokens, respectively. All four remain below their throughput gates.
The 8192-token throughput was 1.2% higher than at 512 tokens.
The [model benchmark report](../../benchmarks/qwen3.8_flash_next_iq3_s.md#hc-moe-and-sparse-qsa-follow-up)
lists the full comparison, decode rates, and TTFT.

The eight diverse-corpus runs match P5a at 64/64 greedy output positions
and the same final argmax. The strix mismatches also occur on the P4b
control. P5b measured 551.91, 624.66, and 607.77 tok/s at 347, 512, and
1337 tokens. The diverse speed and strix parity criteria remain open.

Graph replay activated at 512 and 8192 tokens and produced the same
64-token continuations and final argmaxes as direct execution. The
1024-row service trials matched the 512-row outputs at 2048, 4127, and
8192 tokens. The serving benchmark measured median TTFT of 1148.05 ms
cold and 326.03 ms with a 512-token prefix hit. The CLI graph chat smoke
reached its stop condition after eight output tokens.

The third read-only review found that the legacy `--tile-j` reproduction
loops selected the same flattened policy in the current runtime. The
report now configures separate builds with `YUUKA_MOE_FLAT_POLICY` and
uses the skewed synthetic and matched-corpus cases. The AI CMake
configuration confirmed that the HIP compilation flags carry the
requested policy. This documentation-only fix followed the last review.

The final Release build had no warnings and passed 16/16 native CTests.
Go build and vet passed with and without HIP, and the CPU Go race suite
passed. The real Qwen4 GPU decode matched 16/16 tokens and graph logits
bit for bit. The prefill run covered the 2060-token eviction boundary
and its final-layer crop logit delta was zero.

The fixture-enabled HIP race command hit its 30-minute package timeout
during a later short-prefill case. Its Qwen3.6 256-token CPU-oracle
comparison had already passed in 1,467.70 seconds, and both old-model
CPU goldens passed in the same command. A standard HIP race run then
passed, and all 111 remaining GPU test cases and subcases passed with
the old-model fixtures in a separate run. Optional Qwen4 CPU and
SentencePiece fixtures are outside these acceptance checks.
