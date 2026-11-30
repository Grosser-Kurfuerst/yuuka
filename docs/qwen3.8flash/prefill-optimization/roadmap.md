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

- **Throughput target:** Reach **`~580–660 tok/s`** across `512–8192` tokens after Phases `P1`–`P3` (eliminating long-context degradation), and **`~680–800 tok/s`** after Phase `P4`.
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

### Deferred optional follow-up (Post-P2 Decision Gate): MIT `adelj88/rocm_wmma_gemm` for narrow-`K` `BF16` shapes

Not scheduled in `P2`. Re-evaluate **only after P2 `AI` attribution is measured**:

- **Trigger condition:** If `rocBLAS BF16` still leaves `> 40 ms` on narrow-`K` / rectangular `BF16` projections (notably `hc_up` `320 -> 10240`, run in both HC branches of 48 layers). The initial `128 -> 10240` estimate used `rocm_wmma_gemm` measurements of `1.63–1.83×` over `rocBLAS` on `gfx1151`.
- **Scope if triggered:** Vendor only the 4 MIT-licensed core headers (`kernel/{common,fragment,load,kernel}.hpp` + MIT `LICENSE` attribution), instantiate only `(row, col, row)` `f32_bf16` for 2–3 tuned `qwen4exp` tile configs, and gate dispatch strictly to the shapes proven faster than `rocBLAS BF16` on `AI`.

---

## 3. Summary table

| Phase | Core deliverable | Main bottleneck retired | Est. net lines | Expected 512-row speed | Expected 8192-row speed |
| --- | --- | --- | ---: | ---: | ---: |
| Baseline | `f4c0d04` | — | — | `377 tok/s` (`1359 ms`) | `285 tok/s` |
| **P1** | Single-launch FP32-tile `BF16` router + dense-regime QSA → `attention_wmma` | `196 ms` / `1,504`-op router split + `61 ms` dense QSA | 220–300 | `~455 tok/s` (`~1130 ms`) | `~325 tok/s` |
| **P2** | `rocBLAS BF16` dense GEMM + narrow-`N` `BF16` + `IQ4_NL` dense `MMQ` | `hc_inject` / `hc_down` / `ffn_down_shexp` (`dense_gemm` `554 -> 406 ms`) | 350–450 | `514 tok/s` (`996 ms`) | `358 tok/s` |
| **P2b** | Stage P2.1: dense `IQ4_XS` `MMQ` + `qwen4exp` K-quant `direct_mmq`; Stage P2.2: native `gfx1151` `BF16` Direct-WMMA + Split-K (`hc_down`/`hc_up`/`ple_key`) | Remaining `58 ms` `IQ4_XS` + `156 ms` generic K-quant `MMQ` + `147 ms` rectangular `BF16` (`dense_gemm -> < 280 ms`) | 260–340 | **`~605–635 tok/s`** | `~410 tok/s` |
| **P3** | Sparse `qsa_attention` vectorized `kv_load` + bank-free LDS + 12-head WMMA | `~400 ms/chunk` long-context sparse QSA cliff | 250–350 | `~580–630 tok/s` | **`~550–605 tok/s`** |
| **P4** | `hc.hip` `float4` + `moe_mmq` fused SwiGLU/Q8_1 epilogue & ISA tuning + report | `66 ms` scalar HC + `457 ms` MoE MMQ bandwidth/traffic | 300–450 | **`~680–800 tok/s`** | **`~640–740 tok/s`** |
| **Total** | End-to-end `qwen4exp` prefill optimization on `gfx1151` | — | **~1,120–1,550** | — | — |

---

## 4. Handoff workflow

Each phase follows the established cycle on `model/qwen3.8flash-next`:

1. Author a self-contained handoff spec in this directory (`p1.md`, `p2.md`, `p3.md`, `p4.md`) verified against exact repository signatures and registered in [README.md](README.md).
2. Implement in atomic Conventional Commits with zero CJK characters and zero regressions.
3. Accept on the `AI` container (`gfx1151`) with full CTest, Go race/HIP tests, real `79 GiB` correctness gates, and measured attribution deltas before writing the next phase spec.
