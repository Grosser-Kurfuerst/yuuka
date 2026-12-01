# Qwen3.8-Flash-Next (`qwen4exp`) HIP Prefill Optimization Roadmap

## 1. Baseline, target, and execution rules

This roadmap plans the HIP chunked prefill optimization track for **`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`** (`77.88 GiB`, 2 GGUF shards, 48 layers) on AMD **`gfx1151`**, starting from the accepted Phase 5–6 baseline (`f4c0d04`) on branch `model/qwen3.8flash-next`.

### Measured baseline (`f4c0d04`, F16 KV, `chunk = 512`, token-matched vs `strix-llama.cpp`)

| Prompt tokens | `yuuka` prefill (tok/s) | `strix` prefill (tok/s) | Ratio | `yuuka` TTFT (ms) | `strix` TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 243.77 | 415.32 | 0.587 | 525.28 | 308.26 |
| 512 | 376.81 | 811.49 | 0.464 | 1358.98 | 631.00 |
| 2048 | 331.15 | 810.01 | 0.409 | 6184.65 | 2528.43 |
| 8192 | 285.23 | 732.15 | 0.390 | 28721.19 | 11189.03 |

Baseline 512-row prefill attribution (`1399.22 ms` profiled across `3,216` ops):

- **Dense GEMM**: `533.29 ms` (`38.11%`) — dominated by 386 `BF16` dense matrices running scalar-unpacked `wmma_gemm.hip`, narrow-output `BF16` projections (`hc_inject` `N=4`, `ssm_alpha/beta` `N=48`), and 48 `IQ4_NL` `ffn_down_shexp` (`640 -> 2560`) matrices falling outside K-quant `MMQ`.
- **MoE routed experts (`moe_gate_up_mmq` + `moe_down_mmq`)**: `457.26 ms` (`32.68%` = `297.38 + 159.87 ms`) — `512` experts at `top-10` average only `10` tokens/expert per 512-row chunk, plus `~1.15 GiB` of FP32 `moeGate`/`moeUp` round-trip traffic between `gate_up` and `SiluMulQuantQ8_1`.
- **Batched GEMV**: `196.43 ms` (`14.04%`) — 47 `BF16` routers (`2560 -> 512`) split into `32` launches of `<= 16` rows (`1,504` ops total), re-reading `3.76 GiB` of router weights and running 16 serialized block tree reductions per launch.
- **Hyper-connections (`hc.hip`)**: `65.84 ms` (`4.71%`) — scalar float loads/stores over `20 MiB` 4-stream residuals (`> 15 GiB` total traffic per 512-row chunk).
- **QSA attention (`qsa.hip`)**: `60.70 ms` (`4.34%`) at 512 rows, growing to **`~400 ms/chunk`** at `2048–8192` — scalar per-row K/V streaming with no query-tile reuse and no WMMA.
- **GDN (`recurrent_chunk`)**: `45.99 ms` (`3.29%`).

### Goals and execution discipline

- **Throughput target:** Reach **`~580–660 tok/s`** across `512–8192` tokens after Phases `P1`–`P3`, **`~630–655 tok/s`** through `P4`–`P5b`, and achieve **`>= 1.1× strix-llama.cpp` across all canonical lengths and both fixed/diverse corpora at matched `chunk = 512`** (`>= 459 / 871 / 856 / 802 tok/s` fixed `128 / 512 / 2048 / 8192`, `>= 307 tok/s` fixed `73`, `>= 828 / 729 tok/s` diverse `512 / 8192`) after Phases `P6a`–`P6c`.
- **Verification host:** Every build, CTest, Go `-race -tags hip` test, real-model gate, attribution profile, and `strix-llama.cpp` comparison runs inside the `gfx1151` `AI` container (`/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`).
- **One phase, one attribution:** Each phase is specified in its own handoff document (`p1.md`..`p4.md`), implemented as atomic Conventional Commits, and accepted on `AI` with measured before/after attribution before starting the next phase.
- **Zero regressions & strict correctness:** Keep `qwen35` and `qwen35moe` tests and tolerances untouched; preserve `64/64` token-matched greedy parity across both aligned chunk lengths (`128, 512, 2048, 8192`) and realistic irregular prompt lengths (`73, 347, 513, 1337, 2113, 4127`), plus `TestRealQwen4ExpGPU(Decode|Prefill)` across every phase.
- **Local-only working docs:** Never link or mention `docs/qwen3.8flash/` outside `docs/qwen3.8flash/`.
- **Estimated overall change scale (`P1`–`P4`):** ~`1,100–1,550` net new lines across ~`14–18` touched files (excluding optional deferred third-party headers).

---

## 2. Phased optimization schedule

### Phase P1: Single-launch FP32-tile `BF16` router GEMM + dense-regime QSA WMMA fast path

**Goal & requirements:**
- Eliminate the 32-way `AddGemvBatchAt` router split (`196.43 ms`, `1,504` ops) while preserving exact FP32 activation arithmetic and ascending-K accumulation order so top-10 expert routing never flips.
- Route eligible `YUUKA_OP_QSA_ATTENTION` chunks to the existing WMMA Flash Attention kernel ([attention_wmma.hip](../../../kernels/hip/prefill/attention_wmma.hip)) when the last query sees at most the selection budget of complete blocks (`<= 2051` visible tokens for the real model). Enable three four-head groups per KV head for the real `12:1` GQA geometry with the interleaved sigmoid output gate and no plan rebuilds.

**Concrete change points & steps:**
1. **`kernels/hip/gemm/gemm.hip`:**
   - Generalize the `gemm_f32_router_tile_kernel` pattern (`64x64` FP32 LDS tile, strict ascending-K FP32 accumulation, single pass over weights, clean boundary handling for non-64-multiple `batch`) into `launch_gemm_bf16_f32act` for `BF16` weights with `FP32` activations.
2. **`backend/hip/bridge/bridge.cpp`:**
   - Dispatch `YUUKA_GEMM_PATH_AUTO` + `YUUKA_DTYPE_BF16` to `launch_gemm_bf16_f32act`.
   - In the QSA launcher, check the dense window, KV alignment, preferred tile sizes, and supported GQA geometry before dispatching to `launch_attention_prefill_paged_wmma_f32` with gating enabled. See [P1](p1.md) for the exact guards and the 256-wide `12:1` specialization.
3. **`engine/gpu/plan_qwen4exp_prefill.go`:**
   - Replace the `for i := 0; i < rows; i += hip.MaxLMHeadRows` `BF16` router loop with a single `AddGemmPathAt(..., hip.GemmAuto)` call.
4. **`tests/hip/gemm_test.cpp` & `tests/hip/qsa_test.cpp`:**
   - Add `BF16` FP32-tile GEMM correctness tests (aligned `512` and unaligned `17/79/129` batch sizes, max abs `<= 1e-5` vs scalar FP32 reference).
   - Add QSA dense-window, first-eviction, and scalar fallback parity tests across `F16`, `F32`, and `Q8_0` KV.

**Acceptance criteria (`AI` container):**
- Release CMake build (`0` warnings) + `ctest --test-dir build --output-on-failure` `16/16` pass.
- `go test -race -tags hip ./...` passes with zero regressions on `qwen35`/`qwen35moe`.
- `TestRealQwen4ExpGPUDecode` and `TestRealQwen4ExpGPUPrefill` pass (`64/64` token-matched greedy parity at `128/512/2048`).
- `BenchmarkRealQwen4GPUAttribution` confirms `Batched GEMV` drops from `196 ms` to `< 25 ms`, 512-row `qsa_attention` drops from `60.7 ms` to `< 10 ms`, and total 512-row plan op count drops from `3,216` to `< 1,800`.

**Estimated scale:** ~`220–300` lines across `5` files (no C ABI version bump).

---

### Phase P2: `rocBLAS BF16` dense GEMM + narrow-output `BF16` path + `IQ4_NL` dense `MMQ`

**Goal & requirements:**
- Cut the `533.29 ms` Dense GEMM stage without introducing external third-party code yet:
  1. Route eligible `BF16` dense matrices (`hc_down`, `hc_up`, `indexer.{q,k}_proj`, `ple_{key,value}`) through the already-linked `rocBLAS 5.7` (`rocblas_gemm_ex` with `rocblas_datatype_bf16_r` inputs and `rocblas_datatype_f32_r` compute & direct output), sharing one `FP32 -> BF16` activation cast per projection group.
  2. Keep ultra-narrow `BF16` projections (`hc_inject` `N=4`, `ssm_alpha/beta` `N=48`) off 64-wide WMMA tiles by routing them to a compact FP32/vectorized small-`N` kernel.
  3. Add `IQ4_NL` (`K % 128 == 0`) support to dense `mmq_gemm.hip` so all 48 `ffn_down_shexp` (`640 -> 2560`) matrices use int8 WMMA instead of scalar-unpacked `wmma_gemm.hip`.
- Establish clean `AI` measurements for `rocBLAS BF16` on every `qwen4exp` `BF16` shape class so we have hard numbers to decide whether the deferred MIT `adelj88/rocm_wmma_gemm` follow-up is justified.

**Concrete change points & steps:**
1. **`kernels/hip/ops/elementwise.hip` & `kernels/hip/gemm/gemm_blas.hip`:**
   - Add `launch_cast_f32_to_bf16` and `launch_gemm_blas_bf16` (`rocblas_gemm_ex` with `bf16_r` inputs and direct `f32_r` output/compute; fall back to `bf16` output + cast only if `AI` testing shows `rocBLAS` lacks direct `f32_r` output for `bf16_r` on ROCm 10.1).
2. **`kernels/hip/gemm/mmq_gemm.hip`:**
   - Extend dense int8 MMQ to decode `YUUKA_DTYPE_IQ4_NL` (`K % 128 == 0`), reusing the verified `IQ4_NL` int8 span decode logic from `moe_mmq.hip`.
3. **`backend/hip/bridge/yuuka_hip.h`, `bridge.cpp`, `backend/hip/hip.go`, `backend/hip/dispatch.go`:**
   - Bump `YUUKA_HIP_ABI_VERSION` (`15 -> 16`) if adding `YUUKA_OP_CAST_BF16` (or extend `YUUKA_OP_CAST_F16` / `YUUKA_GEMM_PATH_BLAS` cleanly).
   - Extend the `qwen4exp` prefill selector for `BF16` (`rocBLAS` above measured row/output thresholds; narrow-`N` / small-`M` fast path below) and `IQ4_NL` (`PrefillMMQ` when `nIn % 128 == 0 && nOut >= 64 && rows >= 128`).
4. **`engine/gpu/qwen4_prefill.go` & `engine/gpu/plan_qwen4exp_prefill.go`:**
   - Allocate reusable `pf.xBF16` (`rows * maxBF16In * 2`, `~10 MiB` at 512 rows, included in UMA admission) only when the model has `BF16` projections.
   - Share a single `AddCastBF16At` across projection groups reading the same input buffer (`hc_down` + `hc_inject`, `ple_key` + `ple_value`, `indexer.q_proj` + `indexer.k_proj`).
   - Keep `ffn_gate_inp.weight` (router) strictly on the Phase P1 FP32-activation `GemmAuto` path!
5. **`tests/hip/gemm_test.cpp` & `tests/hip/ops_test.cpp`:**
   - Add `CastBF16`, `rocBLAS BF16` (`10240<->320`, `2560->512`, and unaligned rows), narrow-`N` `BF16`, and `IQ4_NL` dense `MMQ` (`640 -> 2560`) CTests.

**Acceptance criteria (`AI` container):**
- Release CMake build (`0` warnings) + `ctest` all pass.
- `go test -race -tags hip ./...` + `TestRealQwen4ExpGPU(Decode|Prefill)` pass with `64/64` token-matched greedy parity across `128/512/2048/8192`.
- `BenchmarkRealQwen4GPUAttribution` confirms Dense GEMM drops from `533 ms` to `< 300 ms` at 512 rows (and records per-shape `BF16` timings for `hc_down`, `hc_up`, `indexer.q_proj` to inform the deferred `rocm_wmma_gemm` decision).

**Estimated scale:** ~`350–450` lines across `8–9` files.

---

### Phase P3: Long-context sparse `qsa_attention` optimization (`pos + rows > 2048`)

**Goal & requirements:**
- Eliminate the throughput cliff from `2048` to `8192+` tokens where sparse top-512 block selection activates (`qsa.hip` currently takes `~400 ms/chunk` at `8192`).
- Apply verified `gfx1151` microarchitecture principles to sparse `qsa_attention`:
  1. Vectorized `half2` / `uint4` K/V global loads instead of scalar per-element `kv_load`.
  2. Bank-conflict-free LDS layout (`stride = dim + 32` halves for `F16` staging, single LDS buffer to maximize occupancy).
  3. 12-head GQA WMMA scoring & output accumulation over groups of 4 selected blocks (`4 blocks × 4 tokens/block = 16 K tokens` per `16×16×16` WMMA step, filling `12/16 = 75%` of the tile while reading each K/V tile once across all 12 query heads), without wasting registers on CDNA-style VALU/WMMA overlap (`v_wmma_f32_16x16x16_f16` does not co-execute with VALU on `gfx1151`).
  4. Keep the vectorized `kv_load` and bank-conflict-free LDS shared with `rows == 1` split decode so long-context decode benefits automatically.

**Concrete change points & steps:**
1. **`kernels/hip/attention/qsa.hip`:**
   - Add a vectorized + bank-free LDS WMMA path for sparse multi-row prefill (`rows >= 64`, `F16`/`F32`/`Q8_0` KV, `12:1` GQA `24/2`, `HeadDim = 256`, `ratio = 4`) and vectorize `kv_load` / LDS padding in the single-row split-decode path.
   - Keep the generic scalar path for short chunks (`rows < 64`) and non-matching synthetic shapes (`HeadDim < 64`, arbitrary ratios).
2. **`tests/hip/qsa_test.cpp`:**
   - Extend `hip_qsa_correctness` to exercise `visible > 2048` sparse eviction (`24/2/256`) with `rows = 1, 17, 64, 128, 512` across `F16`, `F32`, and `Q8_0` KV against the CPU reference.

**Acceptance criteria (`AI` container):**
- Release CMake build (`0` warnings) + `ctest` all pass (including `hip_qsa_correctness` at `> 2048` visible tokens).
- `TestRealQwen4ExpGPUPrefill` (`2060`-token eviction check) and `8192`-token `64/64` greedy comparison vs `strix-llama.cpp` pass.
- Sparse `qsa_attention` drops by `>= 3×` at `8192` tokens, keeping `8192`-vs-`512` prefill throughput drop `< 15%`.

**Estimated scale:** ~`250–350` lines across `2` files.

---

### Phase P4: `hc.hip` `float4` vectorization, `moe_mmq` epilogue fusion & low-density tuning, and benchmark refresh

**Goal & requirements:**
- Re-profile `BenchmarkRealQwen4GPUAttribution` after `P1`–`P3` (where `moe_mmq` becomes `> 50%` of chunk time and `hc.hip` ~`8%`), then target the two remaining device-memory-bound stages:
  1. Vectorize `hc.hip` (`norm`, `read_mix`, `write_combine`, `replicate`) with `float4` loads/stores (when `hidden % 4 == 0`, with scalar tail fallback) to cut the `65.84 ms` HC overhead roughly in half.
  2. Optimize `moe_mmq.hip` for `512`-expert low-density chunks (`avg = 10` assignments/expert at 512 rows):
     - Fuse `SiLU(gate) * up -> Q8_1` directly in the `moe_gate_up_mmq` epilogue (eliminating `~1.15 GiB` of FP32 `moeGate`/`moeUp` round-trip traffic and freeing `pf.moeGate`/`pf.moeUp` on the MMQ path);
     - Audit generated ISA / VGPR / LDS occupancy for `IQ3_XXS`, `IQ4_XS`, `IQ4_NL`, and `Q2_0` spans and apply measured wins only.
- Refresh the official benchmark record and upstream kernel docs.

**Concrete change points & steps:**
1. **`kernels/hip/ops/hc.hip` & `tests/hip/hc_test.cpp`:**
   - `float4`-vectorized paths for `hc_norm`, `hc_read_mix`, `hc_write_combine`, `hc_replicate`; verify parity on both aligned and unaligned `hidden`.
2. **`kernels/hip/moe/moe_mmq.hip`, `backend/hip/bridge/bridge.cpp`, `engine/gpu/plan_qwen4exp_prefill.go`, `tests/hip/iq_moe_mmq_test.cpp`:**
   - Implement fused `moe_gate_up_mmq` SwiGLU+Q8_1 epilogue (opt-in flag/mode so `qwen35moe` and existing CTests remain clean and testable) and apply measured `IQ3_XXS`/`IQ4_XS`/`IQ4_NL`/`Q2_0` occupancy improvements.
3. **`docs/benchmarks/qwen3.8_flash_next_iq3_s.md` & `docs/kernels.md`:**
   - Re-run the full token-matched `128/512/2048/8192` comparison against `strix-llama.cpp`, `BenchmarkRealQwen4GPUAttribution`, `BenchmarkRealQwen4GPUPrefixTTFT`, and full regression suite; update the report with full commit/environment metadata and rejected routes.

**Acceptance criteria (`AI` container):**
- Release CMake build (`0` warnings), `ctest` all pass, `go test -race -tags hip ./...` all pass, `TestRealQwen4ExpGPU(Decode|Prefill)` pass.
- Token-matched `128/512/2048/8192` `64/64` greedy parity vs `strix-llama.cpp` holds across every row.
- `hc.hip` drops from `65.8 ms` to `< 35 ms` at 512 rows; `moe_mmq` delivers a measured wall-time reduction on both `yuuka_moe_sweep` and end-to-end 512-row prefill.
- Full `qwen35` and `qwen35moe` regression gates pass with zero weakened tolerances.

**Estimated scale:** ~`300–450` lines across `6–7` files.

---

### Phase P4b: Cross-op HC fusion, LDS-tiled `qsa_select`, and `moe_down` Direct WMMA

**Goal & requirements:**
- Close the remaining Phase P4 `hc < 35 ms` gate (single-op `float4` hit the `4.48 GB` DRAM round-trip floor on `hc_read_mix`), eliminate the `52.95 ms` `qsa_select` cliff at `8192` tokens, upgrade `moe_down_mmq` (`156.06 ms`, 39/48 `IQ4_NL` + 9/48 `Q2_0`) to native `gfx1151` Direct int8 WMMA, and guard the 23-spill `IQ2_S J=16` fused path until `P5a`.
- Perform one clean C ABI bump (`16 -> 17`) adding `YUUKA_OP_HC_WRITE_NORM = 65` and `YUUKA_OP_HC_UP_READ_MIX = 66`, plus optional BF16 secondary output on `YUUKA_OP_HC_NORM = 54`. Phases `P5a` and `P5b` stay on ABI `17`.

**Acceptance criteria (`AI` container):** See [p4b.md](p4b.md) (`hc < 28 ms`, 8192 `qsa_select <= 6 ms`, `moe_down_mmq <= 135 ms`, 512 tok `>= 695 tok/s`, 8192 tok `>= 640 tok/s`, 10-length `64/64` greedy parity).
**Estimated scale:** ~`450–580` lines across `9` files.

---

### Phase P5a: Dual-tile flattened MoE scheduling, zero-spill `kStepK=64` fused `gate_up`, vectorized `IQ4` LUT, and FFN tail vectorization

**Goal & requirements:**
- Eliminate the real-model MoE super-expert straggler bottleneck verified on `AI` on **both** repeated (`58.5%` empty, `median max = 194`, `max = 506`) **and** diverse repo-docs text (`44.7%` empty at `512` / `49.2%` at `347`, `median max = 216` / `144`, `max = 413` / `263`, while `67%–77%` of active experts still fall in `1..16` tokens): replace 1-block-per-expert mapping with zero-scratch **dual-tile flattened work-tile scheduling** (`0 < count <= 16 -> J=16` flattened; `count > 16 -> J=32/64` flattened across all 40 CUs, 100% HIP-Graph capturable).
- Cut `fused=1` VGPRs from `190–192` (`23` spills on `IQ2_S J=16`) to `<= 128` (`0` spills, 2× CU occupancy) using single-LDS `kStepK = 64` and a shared 2-phase gate/up loop; replace `IQ4_NL`/`IQ4_XS` byte-wise `k_values_iq4nl` global loads (`64`/`132` `gload_b8`/step) with a register/LDS 16-byte LUT and single-header `flash_dot32`; vectorize `moe_reduce_add` and `moe_shared_add` with `float4`.

**Acceptance criteria (`AI` container):** See [p5a.md](p5a.md) (`moe_gate_up + moe_down + moe_reduce <= 305 ms`, `0` VGPR spills and `<= 128` VGPRs on fused `IQ2_S`/`IQ3_S`/`IQ3_XXS`/`IQ4_XS`, `gload_b8 == 0` on `IQ4_NL down`, dual-corpus aligned + irregular parity and speed beating P4 on both fixed `prompt.i32` and diverse `diverse.i32`).
**Estimated scale:** ~`320–450` lines across `6` files (zero ABI bump).

---

### Phase P5b: `hc_down` occupancy, `ssm_alpha/beta` 4-channel sharing, native-WMMA sparse QSA, and final benchmark refresh

**Goal & requirements:**
- Capture the remaining `30–55 ms` at 512 rows and `45–70 ms/chunk` at 8192 tokens so `yuuka` cleanly beats `strix-llama.cpp` across all canonical lengths (`128 / 512 / 2048 / 8192`) at matched `chunk = 512`: boost `hc_down` (`39.1 -> <= 26 ms`) with `TileM = 32` / unroll tuning, share `float4` activation loads across 4 channels in `gemm_bf16_narrow_kernel` (`ssm_alpha/beta` `11.3 -> <= 6.5 ms`), move sparse `qsa_attention` (`56.2 -> <= 42 ms`) from `rocWMMA` to native `gfx1151` FP16 WMMA + XOR LDS, and refresh official benchmark/kernel docs (explicitly rejecting `chunked WY` GDN after measuring `154.44 ms` vs `41.15 ms` `prepared` on 48-head `qwen4exp`).

**Acceptance criteria (`AI` container):** See [p5b.md](p5b.md) (beat `strix-llama.cpp` at `128 / 512 / 2048 / 8192` at matched `chunk = 512`: `> 460 / >= 820 / >= 780 / >= 720 tok/s`, 10-length `64/64` greedy parity, zero regressions, zero `qwen3.8flash` doc leaks).
**Estimated scale:** ~`250–340` lines across `6` files (zero ABI bump).

---

### Phase P6a: Dual-corpus diagnostics, MoE work-tile descriptors, direct `IQ2_S` split, IQ4 LUT fix, compact/coalesced down, and BF16 prototype gate

**Goal & requirements:**
- Close the dominant MoE deficit confirmed by clean serial profiling against `strix-llama.cpp` (`yuuka` P5b `412.7–456.4 ms` vs `strix` `249.0 ms` across `gate_up + down + reduce`):
  1. Add external-token (`prompt.i32` / `diverse.i32`) per-layer MoE attribution, two-tap frozen-routing single-layer snapshots (including pre-quantization FP32 SwiGLU activations for `down`), and the 3-way `hc_down` isolation harness (same weight / 95 rotated weights / full `HCWriteNorm` chain) to inform Phase P6b.
  2. Pre-build producer-consumer-matched `(expert, first, take)` work-tile descriptors inside `moe_route_compact` **after `scatter`** (ABI `17 -> 18`, single `pf.moeTiles` buffer: Step 1 `tilesSmall16 + tilesLarge32` to isolate descriptor gain cleanly; Step 2 independent `tilesLarge64` gated by frozen-routing sweep), removing per-block `pick_flat_tile` scans/barriers.
  3. Enable native `gfx1151` `kDirectIQ` IU8 WMMA staging for the 20 production `IQ2_S` split gate/up layers (preserving per-16 dual scales), and verify the `mmq_gemm.hip:89` `lut` fix on the 16B LDS LUT (`<= 96` VGPRs, `0` spills) vs predicated Wave32 `iq4_lut_shfl`.
  4. Keep intermediate Q8 activations in compact expert order between `gate_up` and `down`, transpose `moe_down_mmq` outputs in reused `smem` for 32-lane coalesced stores (eliminating 16-way random-row 4B RFO write amplification into `52.4 MiB pf.moeOut`), gate-test BF16 `pf.moeOut` + post-`shared_down` fused `reduce+shared`, and run a bounded single-layer `IQ4_NL down` BF16-WMMA vs Int8-MMQ prototype gate verified by down output tensor error.

**Acceptance criteria (`AI` container):** See [p6a.md](p6a.md) (MoE combined `<= 255 ms`, `IQ4_NL down <= 96` VGPRs / `0` spills, Fixed 512 `<= 635 ms` / `>= 805 tok/s`, Diverse 512 `>= 775 tok/s`, Fixed 10-length `64/64` parity, Diverse 8-length non-regression vs P5b).
**Estimated scale:** ~`650–850` lines across `9–10` files (ABI `17 -> 18`).

---

### Phase P6b: HC pipeline reconstruction, dense `Q6_K`/IQ4/router acceleration, and short-tail (`64..127`) dispatch

**Goal & requirements:**
- Turn HC into a `> 100 ms` lead over `strix-llama.cpp` (`143.3 -> <= 65 ms` vs `strix` `172.6 ms`) guided by P6a's 3-way `hc_down` isolation evidence, retire remaining dense GEMM hotspots, and close the `73`-token short-tail gap:
  1. Refactor `hc_write_norm` (and `hc_norm`) to 1-block-per-row (`256` threads = 8 Wave32 waves, 2 waves = `64` threads/stream preserving the exact 64-thread FP32 RMS tree and `hc_test.cpp` `memcmp`) with non-temporal `pf.residual` stores, BF16-guarded **FP32 register-fused `hc_inject`** via double-buffered `pf.hcInject`/`pf.hcInjectAlt` (preserving mixed-dtype `F16 inject`), and a separately gated BF16-only `pf.xF16` norm output (ABI `18 -> 19`).
  2. Restore `hc_down` per P6a.1 isolation findings and lower `hc_up_read_mix` from `187` to `<= 104` VGPRs by looping streams outside the K-loop (with dual-corpus-gated BF16 `pf.xF16` norm read).
  3. Evaluate BF16 / split-BF16 Direct WMMA candidates for `ffn_gate_inp` (`13.3 -> <= 5.5 ms`, gated on frozen top-10 routing parity), upgrade dense `IQ4_NL`/`IQ4_XS` to Direct int8 WMMA (`26.8 -> <= 18 ms`), replace `Q6_K` 2-byte `load_u32_pair` with aligned 32-bit loads (`84.7 -> <= 72 ms`), and lower `PrefillMMQ` row threshold to `64` for `64..127` short tails (verified with dedicated `73 / 96 / 127` tails).

**Acceptance criteria (`AI` container):** See [p6b.md](p6b.md) (HC full pipeline `<= 65 ms`, Fixed 512 `>= 880 tok/s`, Fixed 73 `>= 307 tok/s`, Fixed 2048 `>= 860 tok/s`, Diverse 512 `>= 828 tok/s` — crossing `1.1× strix` on 73/512/2048 and Diverse 512, Fixed 10-length `64/64` parity, Diverse 8-length non-regression vs P5b).
**Estimated scale:** ~`380–520` lines across `8–9` files (ABI `18 -> 19`).

---

### Phase P6c: Evidence-gated `HCNormBF16` & long-context baseline, HC/side-stream A/Bs, data-gated sparse QSA, conditional GDN/large-stage follow-up, and unified `1.1× strix` acceptance

**Goal & requirements:**
- Close the remaining post-P6b gap (`656.1 ms` / `780.3 tok/s` default FP32 norm; `599.9 ms` / `853.5 tok/s` opt-in `HCNormBF16` at Fixed 512) strictly by measured evidence with zero pre-credited candidate budgets (`12-head dense QSA` is deferred out of the main track because 4-head `attention_wmma.hip` already uses `~50 KiB` LDS and dense QSA totals only `~9.6–10 ms`):
  1. **P6c.0 (zero new code)**: Run full Fixed 10 + Diverse 8 parity for `Options.HCNormBF16 = true` and measure uninstrumented `512 / 2048 / 8192` wall times for both FP32 and BF16 norm to establish the true short- and long-context gaps.
  2. **P6c.1 (controlled low-cost A/Bs)**: Run a two-step single-variable A/B on `norm_vec4_row` (register-cached residual alone, then + NT load, noting P4b's prior negative result and crediting `0 ms` up front), and a 3-way controlled MoE side-stream benchmark (current serial vs serial shared-quant + `400 KiB` `pf.shexpQ8/DS` vs same-layout `side_stream` joining before `AddMoEReduceSharedAddMode`), extending to GDN projections only if MoE shows a clear full-model gain.
  3. **P6c.2 (data-gated sparse QSA)**: Measure 4-row union sizes and current sparse QSA time on both corpora at `pos = 2048 / 4096 / 7680` (recognizing at most 12 of 16 chunks at 8192 use sparse QSA); implement depth-independent `attention_sparse_wmma_union4` (with `min(full, budget)` cursors and all-masked-tile NaN guard) only if justified by P6c.0's measured 8192 gap.
  4. **P6c.3 (gap-triggered follow-up)**: Only if P6c.0–P6c.2 still leave an open gap to `1.10× strix`, launch `C = 32` GDN BF16-split WMMA (using the exact verified output equation `operand = beta * (exp(-g) V - K S_0)`, `O = exp(g) (Q S_0 + Z * operand)` without double-applying `M^-1`) and/or the router candidate — or, if `HCNormBF16` failed leaving a `> 30 ms` gap, re-open larger stages (`MoE gate_up`, dense GEMM, or localized BF16 HC).

**Acceptance criteria (`AI` container):** See unified acceptance table in [p6c.md](p6c.md) (5–7 interleaved rounds same-round median `yuuka / strix >= 1.10` hard gate on Fixed `73 / 128 / 512 / 2048 / 8192` and Diverse `347 / 512 / 1337 / 8192`; Fixed 10-length `64/64` parity; Diverse 8-length non-regression vs P5b & FP32 reference; decode Graph and full regressions green).
**Estimated scale:** Step-gated (`0` lines P6c.0; `~30` lines HC A/B; `~180` lines side-stream; `~220` lines if sparse QSA triggered; `~300` lines if GDN WMMA triggered; flag-only ABI extension on ABI `19`).

---

### Phase P7: common full-chunk costs and measured residuals

P6c closed with two of nine hard throughput gates passing. Fixed 2048 still needed 70.0 ms per full chunk on average. Diverse 8192 needed 683.1 ms per request. Use the historical P6c FP32 runtime control and the post-P6c comparison harness. Start with independent Direct dense MMQ store and fused MoE sign-mask trials. Select a larger MoE staging, dense Q6_K packing or exact HC experiment from the remaining cost. Reserve tail-specific and sparse QSA work for a measured residual.

[Phase P7 handoff](p7.md) gives the build and interleave commands, frozen-routing replay contract, per-step change estimates, stopping rules, numerical comparisons and final nine-gate matrix. P7 has no measured result yet.

---

### Deferred optional follow-up (Post-P2 Decision Gate — Retired by P2b): MIT `adelj88/rocm_wmma_gemm` for narrow-`K` `BF16` shapes

Superseded by native `gfx1151` `BF16` Direct-WMMA in [P2b](p2b.md) (`hc_down + hc_up + ple_key` dropped from `146.6 ms` to `58.0 ms` with zero external dependencies).

---

## 3. Summary table

| Phase | Core deliverable | Main bottleneck retired | Est. net lines | Measured / Target 512-row speed | Measured / Target 8192-row speed |
| --- | --- | --- | ---: | ---: | ---: |
| Baseline | `f4c0d04` | — | — | `377 tok/s` (`1359 ms`) | `285 tok/s` |
| **P1** (done) | Single-launch FP32-tile `BF16` router + dense-regime QSA → `attention_wmma` | `196 ms` / `1,504`-op router split + `61 ms` dense QSA | 220–300 | `455 tok/s` (`1126 ms`) | `329 tok/s` |
| **P2** (done) | `rocBLAS BF16` dense GEMM + narrow-`N` `BF16` + `IQ4_NL` dense `MMQ` | `hc_inject` / `hc_down` / `ffn_down_shexp` (`dense_gemm` `554 -> 406 ms`) | 350–450 | `510 tok/s` (`1004 ms`) | `358 tok/s` |
| **P2b** (done) | Stage P2.1: dense `IQ4_XS` `MMQ` + `qwen4exp` K-quant `direct_mmq`; Stage P2.2: native `gfx1151` `BF16` Direct-WMMA + Split-K | `IQ4_XS` (`58 -> 19 ms`) + K-quant `direct_mmq` + rectangular `BF16` (`147 -> 58 ms`; `dense_gemm -> 243 ms`) | 260–340 | `600 tok/s` (`853 ms`) | `398 tok/s` |
| **P3** (done) | Sparse `qsa_attention` vectorized `kv_load` + bank-free LDS + 12-head WMMA | Long-context sparse QSA (`513.4 -> 56.5 ms`, 9.09×) | 250–350 | `581 tok/s` | `517 tok/s` (`-11.1%`) |
| **P4** (done) | `hc.hip` `float4` + `moe_mmq` fused SwiGLU/Q8_1 epilogue & ISA audit + report | Scalar HC (`69.5 -> 55.3 ms`) + MoE gate/up + quant (`299.4 -> 268.8 ms`) | 300–450 | `633 tok/s` (`809 ms`) | `562 tok/s` |
| **P4b** (done) | Cross-op HC fusion (`ABI 17`) + LDS-tiled `qsa_select` + `moe_down` Direct WMMA + `IQ2_S J=16` guard | `qsa_select` (`53.0 -> 7.6 ms`) + `hc` (`55.3 -> 34.8 ms`); introduced MALL thrash on `hc_down`/`hc_inject` | 450–580 | `635 tok/s` (`806 ms`) | `580 tok/s` |
| **P5a** (done) | Dual-bucket flattened MoE + zero-spill `kStepK=64` fused `gate_up` + packed `IQ4` LUT + `float4` FFN tail | MoE `gate_up` (`272 -> 218 ms`), zero spills on fused IQ; `IQ4_NL down` hit `159` VGPR (`147 -> 157 ms`) | 320–450 | `644 tok/s` (paired `653`) | `617 tok/s` |
| **P5b** (done) | 4-channel shared `ssm_alpha/beta` + native-WMMA sparse QSA + official dual-corpus report | `ssm_alpha/beta` (`11.3 -> 4.7 ms`); `hc_down` (`64 ms`) & sparse QSA (`60.3 ms`, `181` VGPR) missed gates | 250–340 | `630 tok/s` (paired `655`) | `637 tok/s` |
| **P6a** (done) | Dual-corpus MoE diagnostics + work-tile descriptors (`ABI 18`) + fused `K=128` `gate_up` + LDS `IQ4` LUT + compact/coalesced `moe_down` + BF16 gate (`LOCK_INT8_MMQ`) | `MoE` `435 -> 269.8 ms`, `IQ4_NL down` `81–96` VGPRs; `Fixed 73/128/1337/2113/4127/8192` & `Diverse 8192` beat `strix` | 650–850 | `763–775 tok/s` (`661–672 ms`) | `730 tok/s` (`11223 ms`) |
| **P6b** (done) | `ABI 19` fused FP32 `hc_inject` + opt-in `HCNormBF16` + Direct dense `IQ4` (`24.7 -> 20.0 ms`) + `64..127` short-tail MMQ gate (`73 tok -> 340.5 tok/s`); reverted slower HC stream loop & Q6_K loads | Standalone `21 ms` `hc_inject` removed (`HC 143 -> 130.5` FP32 / `98.4 ms` BF16); `73 tok = 1.22× strix`; `512` & VGPR gates missed | 380–520 | `780 tok/s` FP32 / `854 tok/s` BF16 | Pending P6c.0 |
| **P6c** (closed) | FP32 control, short-tail parity and five-round dual-corpus acceptance | Two of nine throughput gates passed. BF16 HC and norm caching were rejected | Step-gated | `768.6 tok/s` fixed (`0.992x`) | `738.1 tok/s` fixed (`1.065x`) |
| **P7** (proposed) | Dense MMQ writeback and MoE decoding trials, followed by the measured residual | Common 512-row cost on fixed and diverse prompts | See [P7](p7.md) per step | Target `>= 1.10x` same-round strix | Target `>= 1.10x` same-round strix |
| **Reference** | `strix-llama.cpp` (matched `chunk = 512`, F16 KV, `P5b` paired measurement) | — | — | `792 tok/s` (`647 ms`) | `729 tok/s` |
| **Historical P5b planning line** | `1.1× strix-llama.cpp` (matched `chunk = 512`, F16 KV) | — | — | **`>= 871 tok/s`** (`<= 588 ms`) | **`>= 802 tok/s`** |

---

## 4. Handoff workflow

Each phase follows the established cycle on `model/qwen3.8flash-next`:

1. Author a self-contained handoff spec in this directory verified against exact repository signatures and registered in [README.md](README.md).
2. Implement in atomic Conventional Commits with zero CJK characters and zero regressions.
3. Accept on the `AI` container (`gfx1151`) with full CTest, Go race/HIP tests, real `79 GiB` correctness gates, 10-length aligned + irregular `64/64` greedy parity, and measured attribution deltas before starting the next phase.
