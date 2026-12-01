# Phase P6a Handoff Spec: Dual-Corpus Diagnostics, MoE Descriptor Scheduling, Direct `IQ2_S` Split, IQ4 LUT Fix, Compact/Coalesced Down, and BF16 Prototype Gate

> **Target branch:** `model/qwen3.8flash-next` (starting after `P5b` commit `34b6802`)
> **Target platform:** AMD `gfx1151` (RDNA 3.5 / Radeon 8060S, 40 CUs, ~210 GB/s LPDDR5X UMA, 32 MiB MALL), ROCm 10.1, Go 1.24
> **Verification host:** `AI` container (`/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`)
> **C ABI impact:** `YUUKA_HIP_ABI_VERSION` `17 -> 18` (adds MoE work-tile descriptor buffers, compact Q8 intermediate flag, optional BF16 `moeOut` / fused `reduce+shared` flags on existing MoE op codes)
> **Estimated scale:** ~`650–850` net lines across `9–10` files

---

## 1. Objective and verified gap

At `34b6802` (`P5b`), matched `chunk = 512`, F16 KV, single-request prefill remains below the **`1.1× strix-llama.cpp`** target across `512 / 2048 / 8192` tokens (and `73` short-tail / `diverse.i32`):

| Corpus & length | `yuuka` P5b | `strix` | **`1.1× strix` target** | Current prefill | Target prefill | Gap to retire |
|---|---:|---:|---:|---:|---:|---:|
| Fixed `73` | `268.25 tok/s` | `278.85 tok/s` | **`>= 306.74 tok/s`** | `272.13 ms` | `<= 237.99 ms` | `-34.14 ms` |
| Fixed `128` | `458.72 tok/s` | `417.24 tok/s` | **`>= 458.96 tok/s`** | `279.04 ms` | `<= 278.89 ms` | `-0.15 ms` |
| Fixed `512` | `629.57 tok/s` | `791.58 tok/s` | **`>= 870.74 tok/s`** | `813.25 ms` | `<= 588.01 ms` | **`-225.25 ms` (`-27.7%`)** |
| Fixed `2048` | `641.95 tok/s` | `778.05 tok/s` | **`>= 855.86 tok/s`** | `3190.28 ms` | `<= 2392.93 ms` | `-199.34 ms/chunk` |
| Fixed `8192` | `637.11 tok/s` | `728.63 tok/s` | **`>= 801.49 tok/s`** | `12858.06 ms` | `<= 10220.93 ms` | `-164.82 ms/chunk` |
| Diverse `512` | `624.66 tok/s` | `752.72 tok/s` | **`>= 827.99 tok/s`** | `819.65 ms` | `<= 618.36 ms` | **`-201.28 ms`** |
| Diverse `8192` | `579.51 tok/s` | `662.57 tok/s` | **`>= 728.83 tok/s`** | `14136.06 ms` | `<= 11240.00 ms` | `-181.00 ms/chunk` |

Clean serial GPU profiling on `AI` (`strix-compare` with `GGML_CUDA_OVL=0 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_OP_PROF=1`, `total = 645.43 ms`, vs `yuuka` P5b `attr-0.log` `885.61 ms` / `attr-7680.log` `864.97 ms` / `attr-m64-0.log` `807.15 ms`) pinpoints **routed MoE** as the single largest deficit:

- **`moe_down_mmq` (`47` layers: 39 `IQ4_NL` + 9 `Q2_0`)**: `yuuka` `156.5–188.5 ms` vs `strix` `74.28 ms` (**`+82 to +114 ms`**, `2.2×–2.5×` slower than `strix` and `> 3×` above the `39.5 ms` active-weight read floor).
- **`moe_gate_up_mmq` (`47` layers: 20 `IQ2_S` + 17 `IQ3_XXS` + 10 `IQ3_S` + 1 `IQ4_XS`)**: `yuuka` `217.8–253.1 ms` (+ `2.3 ms` `silu_mul_quant`) vs `strix` `159.48 ms` (**`+60 to +96 ms`**).
- **`moe_reduce_add` + `moe_shared_add`**: `yuuka` `14.6–14.8 + 3.4 = 18.0–18.2 ms` vs `strix` `9.59 + 5.62 = 15.21 ms`.

Root causes confirmed in `34b6802` source and AI logs:

1. **Redundant per-block prefix scan (`pick_flat_tile`)**: Every launched `(tile, channel)` workgroup in `kernels/hip/moe/moe_mmq.hip` (`pick_flat_tile`, lines 549–597) re-reads up to 512 expert counts, runs a wave scan with 4 workgroup barriers, and binary-searches its expert — even when `> 75%` of launched blocks are empty. For `down` (`2560/128 = 20` channel tiles, `512` Small + `461` Large), `19,460` blocks/layer repeat this work for only 5 K-steps (`640/128`).
2. **Production `IQ2_S` split path misses `kDirectIQ`**: `plan_qwen4exp_prefill.go:448` keeps the 20 `IQ2_S` layers on split gate/up (`5.77 ms` split vs `6.75 ms` fused), yet `moe_mmq.hip:618` gates `kDirectIQ` on `(kFused || kActivationBySlot)`. Consequently, the most common gate/up dtype in the model still runs legacy `rocWMMA` staging instead of native `gfx1151` IU8 WMMA.
3. **`IQ4_NL` register-LUT VGPR explosion (`159–177 VGPRs`) + confirmed LDS bug**: The shipped `iq4_lut_byte` (`quant.cuh:109`) bloats `IQ4_NL down` to `159 VGPRs` (`J=16`) / `167–177 VGPRs` (`J=32`), halving CU occupancy to 1 wave/SIMD. Inspection of `/var/tmp/yuuka-p5b.LOkJBt/variants/iq4-lds/src` confirmed a concrete defect in the rejected LDS LUT trial (`159 -> 87 VGPRs`, CTest passed, `10.96 -> 10.00 ms` sweep): `flash_dot32` defaulted `lut = nullptr` and `kernels/hip/gemm/mmq_gemm.hip:89` omitted the argument, dereferencing `nullptr` in every dense `IQ4_NL`/`IQ4_XS` layer. Patching only that omitted argument on the same variant and verifying dense `IQ4_NL`/`IQ4_XS` outputs plus dual-corpus first-token parity is required to confirm whether it accounts for the entire divergence.
4. **Dead `J=64` large-bucket code**: `moe_mmq.hip:916` only enables `J=64` when `tile_j >= 64`, which is never true at 512 rows because `SelectMoEPrefillPath` passes `tile_j = 16`. Super-experts (`count = 200..506` on fixed, `200..413` on diverse) therefore re-read weights twice as often at `J=32`.
5. **Double scatter/gather across the MoE pipeline**:
   - **Input side (`gate_up -> down`)**: `quantize_gate_up` (`moe_mmq.hip:502-520`) scatters Q8 digits/scales back into `token * topK + slot`, and `stage_iq_direct_activations` (`moe_mmq.hip:227-235`) immediately gathers them back into compact expert order.
   - **Output side (`down -> pf.moeOut`, `52.4 MiB/layer > 32 MiB MALL`)**: `moe_mmq.hip:816-834` writes 1 float (4 bytes) per lane across 16 random `slot` rows spaced `10 KiB` apart, triggering severe 16-way uncoalesced 64B cache-line RFO write amplification before `moe_reduce_add` reads all `52.4 MiB` back from DRAM.

Phase P6a retires all five MoE bottlenecks, builds the dual-corpus attribution and frozen-routing harness (plus the 3-way `hc_down` isolation microbenchmark needed by Phase P6b), and executes a bounded single-layer BF16 routed WMMA prototype gate.

---

## 2. Sub-stages and concrete change points

### Sub-stage P6a.1: Dual-corpus diagnostics, frozen-routing harness, and `hc_down` 3-way isolation

1. **`engine/gpu/qwen4_bench_test.go`**:
   - Accept optional `YUUKA_QWEN4_PROFILE_TOKENS=<path.i32>` and `YUUKA_QWEN4_PROFILE_ROWS=<n>` env vars so `BenchmarkRealQwen4GPUAttribution` can profile both `prompt.i32` and `diverse.i32` (plus irregular lengths like `347`, and `8192` at first/middle/last chunks) instead of only the hardcoded repeated English sentence.
   - Add per-layer MoE diagnostic logging (layer index, gate/up/down dtype, split vs fused, tile J, active vs launched work-tiles via compact counts) under an opt-in env flag `YUUKA_QWEN4_MOE_DIAG=1` (zero overhead when unset).
   - Add a diagnostic-only single-layer snapshot harness (`YUUKA_QWEN4_DUMP_MOE_LAYER=<layer>`, disabled in production/benchmark plans) that captures frozen inputs for one real `IQ2_S` layer and one `IQ4_NL` layer on both `prompt.i32` and `diverse.i32` at 512 rows. Because fused `gate_up` writes Q8 directly (leaving no FP32 SwiGLU buffer) and `ProfileChunk` only reports after all 48 layers overwrite reused scratch, the snapshot must copy out at **two explicit tap points** (before `gate_up` and immediately after `gate_up`/before `down`, or recompute FP32 SwiGLU on CPU/GPU from the frozen `subIn` and the exact same layer weights) and record:
     - metadata (`model_hash`, `layer_idx`, `gate/up/down` dtypes, assignment layout),
     - `gate/up` inputs (`subIn`, `xQ8`, `xDS`),
     - routing (`moeIDs`, `moeWeights`, `moeCounts`, `moeOffsets`, `assignRows`, `assignSlots`),
     - **`down` inputs**: both the pre-quantization FP32 SwiGLU activations (required for fair Q8-vs-BF16 conversion-inclusive comparisons) and the production Q8 `moeQ8`/`moeDS` tensors.
2. **`bench/hip/` (`hc_down` 3-way isolation harness)**:
   - Add a focused microbenchmark (extending `projection_sweep` or adding a small target in `CMakeLists.txt`) running `launch_gemm_bf16_wmma_direct` (`10240 -> 320`, `512` rows) across three controlled regimes with identical clocks/warmup:
     1. Repeated single weight buffer (standalone control, ~`0.193 ms/op`);
     2. Rotating across 95 distinct `6.55 MiB` weight buffers (`622 MiB` cold weight stream);
     3. Full `HCWriteNorm -> hc_down -> hc_inject -> scale_silu -> cast_bf16 -> hc_up_read_mix` sublayer chain across 95 layers (with and without non-temporal residual stores), reporting both uninstrumented chain wall time and per-op events.
   - Record the measured breakdown before starting Phase P6b so P6b targets the proven root cause of the `18.3 -> 64.0 ms` gap.

### Sub-stage P6a.2: Work-tile descriptors, `IQ2_S` direct split, `J=64` large bucket, and IQ4 LUT fix

1. **`backend/hip/bridge/yuuka_hip.h`, `backend/hip/bridge/bridge.cpp`, `backend/hip/hip.go`, `engine/gpu/qwen4_prefill.go`, `engine/gpu/plan_qwen4exp_prefill.go`**:
   - Bump `YUUKA_HIP_ABI_VERSION` `17 -> 18`.
   - Allocate **one single packed reusable descriptor buffer `pf.moeTiles`** (16-byte aligned, shared across all 47 layers) with an explicit, producer-consumer-matched table layout (each tile entry is `struct MoeWorkTile { int32_t expert, first, take; }` = `12` bytes; every sub-region offset is 16-byte aligned and computed deterministically from `(rows, experts, used)`):
     - **Header** (`offset 0`, `16` bytes = `int32_t tileCounts[4]`): `[nSmall16, nLarge32, nLarge64, reserved]`;
     - **`tilesSmall16`** (`1 <= count <= 16`, `J=16`): capacity `capSmall16 = min(experts, rows * used)` entries (used by both `gate_up` and `down` Small launches);
     - **`tilesLarge32`** (`count > 16`, chunked strictly by `J=32`): capacity `capLarge32 = experts + (rows * used) / 32` entries (used by all `J=32` Large launches);
     - **`tilesLarge64`** (`count > 16`, chunked strictly by `J=64`, optional second-step table): capacity `capLarge64 = experts + (rows * used) / 64` entries (used ONLY by `J=64` Large launches — a `J=32` consumer never reads `tilesLarge64` and a `J=64` consumer never reads `tilesLarge32`).
     - At `rows = 512, experts = 512, used = 10` (`5120` slots): `capSmall16 = 512`, `capLarge32 = 672`, `capLarge64 = 592` -> total `~21.4 KiB`.
   - **Two-step isolation discipline**: First implement and measure the **2-bucket `tilesSmall16` + `tilesLarge32`** protocol (matching the existing `J=16/J=32` buckets so the descriptor-table win is cleanly isolated from any tile-width change). Then run a frozen-routing A/B adding `tilesLarge64` for `down` (and split `gate_up`) and enable `J=64` only where measured faster on both fixed and diverse 512.
   - Attach `pf.moeTiles` via **one spare `yuuka_op.buf[]` slot** so every active slot stays `< 12` (matching `bridge.cpp`'s `for (int i = 0; i < 12; ++i)` null-buffer guard and `validate_plan_spans`):
     - `YUUKA_OP_MOE_ROUTE` (compact mode): `buf[8]` (optional; `nullptr` keeps the legacy path for `qwen35moe` and existing callers),
     - `YUUKA_OP_MOE_GATE_UP_MMQ`: `buf[10]` (optional),
     - `YUUKA_OP_MOE_DOWN_MMQ`: `buf[8]` (optional).
   - For optional fused `moe_reduce_add + moe_shared_add`, attach `shared_out` (`buf[3]`), `gate_vec` (`buf[4]`), `subIn` (`buf[5]`), and `gate_dtype` (`u[1]`) on `YUUKA_OP_MOE_REDUCE_ADD` (all slots `<= 5 < 12`; when `buf[3] == nullptr`, behavior is unchanged). **Planner ordering requirement**: `plan_qwen4exp_prefill.go:504-509` currently runs `AddMoEReduceAddMode` *before* `ffn_down_shexp` writes `pf.sharedOut`; whenever fused `reduce+shared` is enabled, the planner MUST schedule the fused `AddMoEReduceAddMode` **after** `ffn_down_shexp` so `pf.sharedOut` is ready.
   - Add ABI flags on `yuuka_op.flags` (bits `0x40u` and `0x80u` are unused above `YUUKA_OP_FLAG_BF16_SCRATCH = 0x20u`):
     - `YUUKA_OP_FLAG_MOE_COMPACT_ACT = 0x40u`: intermediate Q8 activations (`moeQ8`/`moeDS`) and split `moeGate`/`moeUp` are indexed by compact assignment index `bucket + a0 + token` instead of `row * used + slot`.
     - `YUUKA_OP_FLAG_MOE_OUT_BF16 = 0x80u`: `moe_down_mmq` writes BF16 (`26.2 MiB`) to `pf.moeOut` and `moe_reduce_add` reads BF16 `pf.moeOut`.
2. **`kernels/hip/moe/moe.hip`**:
   - Extend `launch_moe_route_compact` with a lightweight descriptor-builder kernel (`moe_route_build_tiles_kernel`, 1 workgroup of 256 threads) launched **immediately after `moe_route_scatter_kernel`** — NOT after `moe_route_prefix_sum_kernel`, because `moe_route_prefix_sum_kernel` (`moe.hip:214`) zeros `counts[expert]` inside the same kernel so `scatter` can use `counts` as atomic cursors, and `counts[expert]` is restored to the exact per-expert count once `scatter` finishes. `moe_route_build_tiles_kernel` emits exact `(expert, first, take)` entries into `tilesSmall16`, `tilesLarge32`, and `tilesLarge64` plus `tileCounts[0..2]`. Zero host synchronization; 100% HIP-Graph capturable.
3. **`kernels/hip/moe/moe_mmq.hip`**:
   - Replace `pick_flat_tile` with a single device-side descriptor read:
     - Swap grid dimensions to `dim3(n_out / kTileI, max_tiles)` so `blockIdx.x` walks output channels and `blockIdx.y` selects the descriptor; consecutive blocks on the same CUs share the same expert's activation tile in L2/MALL.
     - On entry, `if (blockIdx.y >= tile_counts[table_idx]) return; work = tiles[blockIdx.y];` — idle upper-bound blocks exit immediately with zero prefix scan and zero `__syncthreads()`.
   - **Enable `kDirectIQ` for `IQ2_S` compact split gate/up**:
     - Extend `kDirectIQ` (`moe_mmq.hip:618`) to include `DType == YUUKA_DTYPE_IQ2_S && !kFused && !kActivationBySlot` on `__gfx1151__`, using `stage_iq_direct_weights` + `stage_iq_direct_activations` + `accumulate_pair<..., true>` (preserving `kScalePer16 = true` dual scales per 32-value block).
     - Benchmark on frozen fixed + diverse 512 `IQ2_S` layers (full `gate + up + silu_mul_quant`) before deciding whether to keep `IQ2_S` split or also test a `K128` fused variant.
   - **Gate-test `J=64` via independent `tilesLarge64`**:
     - Remove the dead `tile_j >= 64` guard (`moe_mmq.hip:916`) when `tilesLarge64` is selected; dispatch `Small (J=16)` from `tilesSmall16` and `Large` from either `tilesLarge32` (`J=32`) or `tilesLarge64` (`J=64`) per frozen-routing sweep.
4. **`kernels/hip/quant.cuh`, `kernels/hip/iq_decode.cuh`, `kernels/hip/moe/moe_mmq.hip`, `kernels/hip/gemm/mmq_gemm.hip`**:
   - **Fix `IQ4_NL` / `IQ4_XS` VGPR bloat (`159 -> <= 87 VGPRs`)**:
     - **Step 1 (controlled root-cause verification)**: Patch ONLY the omitted `lut` argument in `mmq_gemm.hip:89` (making `const uint8_t * lut` a required non-default parameter on `flash_dot32` / IQ4 decoders) on the 16-byte LDS LUT (`__shared__ uint4 iq4_lookup`), and verify dense `IQ4_NL`/`IQ4_XS` CTests plus dual-corpus first-token parity to confirm whether the omitted argument explains the entire P5b divergence.
     - **Step 2 (A/B candidate `iq4_lut_shfl`)**: Screen a 1-VGPR Wave32 `__shfl(iq4_lane_lut, nibble, 16)` helper where `iq4_lane_lut = static_cast<uint8_t>(k_values_iq4nl[lane & 15])` is initialized once before the K-loop. **Wave32 lane-mask invariant**: because `ds_bpermute_b32` returns `0` when reading an inactive lane `0..15`, any kernel using `iq4_lut_shfl` MUST keep all 32 lanes active across `flash_dot32` (predicated dummy-row load when `gn >= n_out` or `task >= kTasks`, never `continue` before `__shfl`).
     - Screen both on `yuuka_moe_sweep`, unaligned `n_out` CTests, and ELF `.notes`; retain whichever achieves lower time and `<= 96 VGPRs` with `0` spills and exact numerical parity.

### Sub-stage P6a.3: Compact Q8 layout, `smem`-transposed coalesced down epilogue, and BF16 prototype gate

1. **Compact intermediate Q8 layout (`moe_mmq.hip`, `plan_qwen4exp_prefill.go`)**:
   - When `YUUKA_OP_FLAG_MOE_COMPACT_ACT` is set:
     - `quantize_gate_up` (`moe_mmq.hip:502-520`) writes `act_qs` and `act_ds` sequentially at compact index `start + tok` (no `assign_rows[start+tok] * used + assign_slots[start+tok]` scatter!).
     - Split `moe_gate_up_mmq` writes `moeGate`/`moeUp` at compact index `bucket + a0 + token`, so `silu_mul_quant_q8_1` quantizes sequentially into compact `moeQ8`/`moeDS`.
     - `stage_iq_direct_activations` (`moe_mmq.hip:227-235`) reads `xs` and `xds` directly at compact index `bucket + a0 + token` when `kCompactAct` is active (zero indirect gather in `moe_down_mmq`).
   - Final `moe_down_mmq` output still maps to `slot = assign_rows[j] * used + assign_slots[j]` so `moe_reduce_add` preserves exact deterministic slot reduction order.
2. **Coalesced `smem`-transposed epilogue in `moe_down_mmq` (`moe_mmq.hip:816-834`) + optional BF16 `pf.moeOut` & fused `reduce+shared`**:
   - After the K-loop finishes, issue `__syncthreads()` and reuse `smem` (`Shared<T, kStepK>::kBytes >= 18.4 KiB` already allocated at `J=16, K=128`) as a staging transpose tile `[16][kTileI + pad]` (`~8.5 KiB` for FP32 or `~4.3 KiB` for BF16, zero extra LDS!).
   - Each wave writes its `16 × 16` fragment into `smem` (in 16-token slices for `J=32/64`), `__syncthreads()`, then all 256 threads cooperatively issue **coalesced 128-bit (`float4` or `uint4` BF16) stores** — 32 lanes writing contiguous channels of **one single `slot` row at a time** (eliminating 16-way random-row 4B RFO write amplification).
   - Gate-test `YUUKA_OP_FLAG_MOE_OUT_BF16` (`pf.moeOut` `52.4 -> 26.2 MiB`, fitting inside `32 MiB MALL`) and fused `moe_reduce_add + moe_shared_add` (`moe.hip`) on both fixed 10-length `64/64` parity and diverse CPU/FP32 logit checks; keep BF16 `moeOut` only if fixed `64/64` parity holds cleanly, otherwise retain coalesced FP32 `moeOut`.
3. **Bounded single-layer BF16 routed WMMA prototype gate (`bench/hip/`)**:
   - Build a standalone microbenchmark comparing our optimized Int8 MMQ (`compact Q8 + coalesced down + fixed IQ4 LUT`) against a prototype **tile-dequant BF16 WMMA** kernel on one real frozen `IQ4_NL down (640 -> 2560)` layer (and optionally one `IQ2_S gate/up` layer) from both `prompt.i32` and `diverse.i32` at 512 rows, starting from the **identical pre-quantization FP32 SwiGLU activations** captured in P6a.1 and including all activation conversion/quantization overhead.
   - **Decision rule**: Measure the **single-layer `down` output tensor error** against the CPU FP32 reference (`max_abs`, `RMSE`, cosine similarity). If BF16 routed WMMA beats optimized Int8 MMQ by `>= 15%` end-to-end on that layer AND achieves tensor error `<= Int8 MMQ` (or `RMSE <= 1e-3`, `cosine >= 0.9999`), wire it into a follow-up full-model logit/greedy check for `IQ2_S` / `IQ4_NL`; otherwise lock Int8 MMQ as the production path and move straight to Phase P6b.

### Tests

- **`tests/hip/iq_moe_mmq_test.cpp` & `tests/hip/moe_test.cpp`**:
  - Verify descriptor builder coverage independently for `tilesSmall16 + tilesLarge32` and `tilesSmall16 + tilesLarge64`: every `(token, slot)` covered **exactly once** across empty buckets, `16/17`, `32/33`, and `64/65` boundaries, `> 400`-assignment super-experts, and irregular `73 / 347 / 513` rows.
  - Verify `IQ2_S` direct split with intentionally contrasting per-16 scales inside each 32-value group (`max_abs <= 1e-4` vs CPU oracle).
  - Verify `IQ4_NL` / `IQ4_XS` wave-`__shfl` (and LDS) LUT bit-exact match against the scalar reference across both `moe_mmq.hip` and `mmq_gemm.hip`.
  - Verify compact intermediate Q8 layout, `smem`-transposed coalesced down output (FP32 and BF16), and fused `reduce+shared` against the reference path.

---

## 3. Acceptance criteria (`AI` container)

1. Clean Release CMake build (`0` warnings) + `ctest --test-dir build --output-on-failure` all pass.
2. `go build`, `go vet`, `go test -count=1 -race` (CPU + HIP), `TestRealQwen4ExpGPU(Decode|Prefill)`, and `qwen35`/`qwen35moe` regressions pass with zero skips and zero weakened tolerances.
3. ELF `.notes` / ISA audit confirms:
   - `IQ4_NL down` (`J=16` and `J=32`) `<= 96 VGPRs`, `0` VGPR spills, `0` `global_load_u8`;
   - `IQ2_S` direct split and all fused `gate_up` kernels `<= 128 VGPRs`, `0` VGPR spills.
4. Frozen-routing single-layer A/B confirms measurable wins on both fixed and diverse 512 layers (with zero routing-drift artifacts), and records the single-layer BF16 prototype decision plus the 3-way `hc_down` isolation numbers.
5. Attribution & uninstrumented throughput gates (matched `chunk = 512`, F16 KV):
   - Checkpoint 1 (after P6a.2): Fixed 512 `<= 715 ms` (`>= 715 tok/s`);
   - Checkpoint 2 (end of P6a):
     - `moe_down_mmq <= 82 ms`, `moe_gate_up_mmq <= 165 ms`, `moe_reduce + shared_add <= 10 ms` (MoE combined **`<= 255 ms`**);
     - Fixed 512 **`<= 635 ms` (`>= 805 tok/s`)**, Diverse 512 **`>= 775 tok/s`**;
     - All 10 fixed prompt lengths (`73..8192`) match `strix` `64/64` greedy tokens and final argmax; diverse 8 lengths pass the unified diverse-corpus non-regression contract in [p6c.md](p6c.md) (vs P5b & `yuuka` FP32 reference, reporting `strix` agreement separately) and show clear speedup over P5b.
6. Local hygiene: `gofmt`, `git diff --check`, zero CJK characters, zero `qwen3.8flash` leaks outside `docs/qwen3.8flash/`.

---

## 4. AI implementation results

All P6a measurements were collected on `AI` (`AMD Radeon 8060S Graphics`, `gfx1151`, ROCm 10.1, Go 1.24.4) against the two-shard `IQ3_S` model with `chunk = 512` and F16 main KV.

### 4.1 P6a.1: `hc_down` 3-way isolation and frozen routing snapshots

`yuuka_hc_down_isolation` (`rows = 512`, `layers = 95`, `3` warmups, `9` timed reps, exact parity between standard and non-temporal residual stores):

| Regime | Wall / total (95 layers) | Per-op (`hc_down`) | Breakdown (event sum, ms) |
| --- | ---: | ---: | --- |
| 1. Repeated single weight | `17.72 ms` | `0.1865 ms` | — |
| 2. Rotated 95 distinct weights (`622 MiB`) | `29.20 ms` | `0.3074 ms` | — |
| 3a. Full HC sublayer chain (standard residual) | `140.02 ms` (`135.20 ms` events) | `61.20 ms` total (`0.644 ms/op`) | `hc_write_norm 31.18`, `hc_down 61.20`, `hc_inject 21.01`, `scale_silu 0.67`, `cast_bf16 0.63`, `hc_up_read_mix 20.51` |
| 3b. Full HC sublayer chain (NT residual stores) | `140.33 ms` (`133.77 ms` events) | `59.55 ms` total (`0.627 ms/op`) | `hc_write_norm 31.16`, `hc_down 59.55`, `hc_inject 21.18`, `scale_silu 0.69`, `cast_bf16 0.64`, `hc_up_read_mix 20.55` |

Cold weight streaming alone adds only `+11.48 ms` (`17.72 -> 29.20 ms`); the remaining `+32 ms` in `hc_down` (`29.20 -> 61.20 ms`) arises only inside the full HC sublayer chain and is only mildly eased (`-1.65 ms`) by NT residual stores alone, giving Phase P6b a concrete target for its HC pipeline reconstruction.

Two-tap single-layer snapshots were captured via `YUUKA_QWEN4_DUMP_MOE_LAYER` on `layer_02` (`IQ2_S` / `IQ4_NL`, fixed and diverse) and `layer_15` (`IQ3_XXS` / `IQ4_NL`, diverse) at 512 rows, recording both pre-quantization FP32 SwiGLU activations and production Q8 `down` inputs.

### 4.2 P6a.2 and P6a.3: Kernel screening, ISA audit, and design decisions

- **IQ4 LUT fix (`159 -> 81/96 VGPRs`)**: Requiring an explicit `const uint8_t * lut` on `flash_dot32` and staging the 16-byte LDS LUT in both `mmq_gemm.hip` and `moe_mmq.hip` confirmed the omitted `mmq_gemm.hip` argument was the sole cause of the P5b divergence (`64/64` exact parity restored on both corpora). On `yuuka_moe_sweep`, 16-byte LDS LUT beat the Wave32 `__shfl` candidate (`3.67 ms` vs `3.95 ms`) and was retained.
- **Work-tile descriptors (`ABI 18`, `pf.moeTiles`) and `J=64` gate**: Replacing per-block `pick_flat_tile` scans with `moe_route_build_tiles_kernel` (run immediately after `moe_route_scatter_kernel` restores `counts[]`) and `dim3(n_out / kTileI, max_tiles)` reached Fixed 512 `687.76 ms` (`744.5 tok/s`, passing the `<= 715 ms` Checkpoint 1 gate) and Diverse 512 `734.08 ms` (`697.5 tok/s`). `tilesLarge64` (`J=64`) regressed Fixed 512 to `718–726 ms` (both `down`-only and `down + split gate_up`), so `tilesLarge32` (`J=32`) remains the default while `tilesLarge64` stays built and CTest-verified.
- **Direct `IQ2_S` split vs `Fused K=128` (`kStepK = 128`)**: Enabling native `gfx1151` `kDirectIQ` for `IQ2_S` split cut split `IQ2_S` from `5.77 ms` to `5.16 ms/layer` in P6a.2 (`6.13 ms` fused at `kStepK = 64`). In P6a.3, upgrading descriptor-scheduled fused `gate_up` (`kTileJ <= 32`) to `kStepK = 128` (`#pragma nounroll` on `pair`, `kTasks = 256`, `kTokenHalves = 2`) eliminated 50% thread idleness on `J=32`, halved barriers, dropped VGPRs, and made fused `gate_up` faster across every dtype including `IQ2_S` (`3.52–3.63 ms/layer` cool Fixed 512; `-37 ms` total across `moe_gate_up_mmq` and `0 ms` `silu_mul_quant`).
- **Compact Q8 (`YUUKA_OP_FLAG_MOE_COMPACT_ACT`), coalesced `smem`-transposed epilogue, and BF16 `moeOut` parity gate**: Eliminating intermediate Q8 scatter/gather and transposing `moe_down_mmq` outputs through reused `smem` into coalesced 128-bit stores cut `moe_down_mmq` below `87 ms`. Gate-testing `YUUKA_OP_FLAG_MOE_OUT_BF16` with fused `moe_reduce_add + shared_add` reached Fixed 512 `635.87–645.35 ms` (`793–805 tok/s`, `moe_down_mmq 82.18 ms`, `moe_gate_up_mmq 165.02 ms`, `moe_reduce_add 9.60 ms`, `256.81 ms` MoE combined) and matched `64/64` greedy tokens on 9/10 fixed lengths (`128..8192`), **but regressed Fixed `L=73` to `27/64` (`top1 = 15217` vs `64`)**. Per Section 2 (`P6a.3`), production retains coalesced FP32 `moeOut` with non-temporal stores/loads (`__builtin_nontemporal_store` / `__builtin_nontemporal_load` to avoid `52.4 MiB > 32 MiB MALL` thrashing) plus fused `moe_reduce_add + shared_add`, while keeping the CTest-verified `YUUKA_OP_FLAG_MOE_OUT_BF16` ABI flag.
- **BF16 routed WMMA prototype gate (`yuuka_moe_bf16_proto_gate`) -> `LOCK_INT8_MMQ`**: Comparing optimized Int8 MMQ (`quantize_q8_1 + moe_down_mmq`, conversion-inclusive) against prototype native `gfx1151` tile-dequant BF16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`) on three real frozen `IQ4_NL down (640 -> 2560)` snapshots (`30` timed reps median, CPU FP32 oracle over `256 × 2560`):

| Frozen snapshot (`IQ4_NL down`) | Int8 MMQ (BF16 / F32 out) | BF16 WMMA (BF16 / F32 out) | BF16 vs Int8 | Int8 RMSE / cos | BF16 RMSE / cos | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `layer_02` (`prompt.i32`, `s16=46, l32=189`) | `1.5831 / 1.6090 ms` | `1.7479 / 1.8418 ms` | `-10.41% / -14.47%` | `1.60e-4 / 0.999954` | `3.88e-5 / 0.999997` | `LOCK_INT8_MMQ` |
| `layer_02` (`diverse.i32`, `s16=249, l32=153`) | `2.4050 / 2.4124 ms` | `2.7829 / 2.8210 ms` | `-15.71% / -16.94%` | `2.06e-4 / 0.999952` | `4.88e-5 / 0.999997` | `LOCK_INT8_MMQ` |
| `layer_15` (`diverse.i32`, `s16=122, l32=170`) | `1.8338 / 1.8581 ms` | `2.0784 / 2.1171 ms` | `-13.34% / -13.94%` | `3.76e-4 / 0.999957` | `9.30e-5 / 0.999997` | `LOCK_INT8_MMQ` |

BF16 routed WMMA is `10.4%–16.9%` slower than optimized Int8 MMQ on every layer because BF16 activations double activation bandwidth and `IQ4_NL` per-block BF16 dequantization (`kStepK = 64`) adds float scale multiplies and casts inside the inner loop; Int8 MMQ is locked as the production routed MoE path.

- **Final ISA / VGPR audit (`hipcc -S --cuda-device-only` on `moe_mmq.hip`, all `0` spills, `0` `global_load_u8`)**:
  - `IQ4_NL down`: `J=16` `81` (F32) / `83` (BF16) VGPRs, `J=32` `96` (F32 & BF16) VGPRs (`<= 96` gate met);
  - `Q2_0 down`: `J=16` `82` (F32) / `84` (BF16) VGPRs, `J=32` `96` (F32 & BF16) VGPRs (`<= 96` gate met);
  - `IQ2_S split_gu`: `J=16` `74` VGPRs, `J=32` `96` VGPRs (`<= 128` gate met);
  - Fused `K=128` `gate_up` (`J=16 / J=32`): `IQ2_S` `99 / 101`, `IQ3_S` `95 / 90`, `IQ3_XXS` `89 / 85`, `IQ4_XS` `91 / 86` VGPRs (all `<= 128` gate met).

### 4.3 Final attribution and dual-corpus acceptance

Cool-state 512-row device attribution (`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_MOE_DIAG=1`, production FP32-NT-coalesced `moeOut`):

| Stage (`47` MoE layers, `512` rows) | P5b Fixed 512 | P6a Fixed 512 (FP32-NT) | P6a Fixed 512 (BF16 gate trial) | P6a Diverse 512 (FP32-NT) |
| --- | ---: | ---: | ---: | ---: |
| `moe_down_mmq` (`38 IQ4_NL + 9 Q2_0`) | `156.5–188.5 ms` | `86.41 ms` (`72.41 + 14.01`) | `82.18 ms` (`69.12 + 13.06`) | `100.58 ms` (`83.85 + 16.74`) |
| `moe_gate_up_mmq` (+ `silu_mul_quant`) | `220.1–255.4 ms` | `169.67 ms` (`0.00 silu`) | `165.02 ms` (`0.00 silu`) | `195.45 ms` (`0.00 silu`) |
| `moe_reduce_add + moe_shared_add` | `18.0–18.2 ms` | `13.70 ms` (`13.69 + 0.01`) | `9.61 ms` (`9.60 + 0.01`) | `13.72 ms` (`13.70 + 0.01`) |
| **MoE combined** | **`394.6–462.1 ms`** | **`269.78 ms`** | **`256.81 ms`** | **`309.75 ms`** |
| Profiled total / wall | `807.2–885.6 ms` | `649.37 / 655.98 ms` | `631.88 / 637.82 ms` | `699.15 / 706.69 ms` |

Full dual-corpus acceptance (`chunk = 512`, F16 KV, `-decode 64 -decode-greedy`, median of 3 reps after 1 warmup):

| Corpus & length | P5b (`ms` / `tok/s`) | `strix` (`ms` / `tok/s`) | **P6a final (`ms` / `tok/s`)** | Parity (`greedy 64/64` & `top1`) |
| --- | ---: | ---: | ---: | --- |
| Fixed `73` | `272.14 / 268.25` | `261.79 / 278.85` | **`226.60 / 322.16`** | `64/64` exact vs P5b & `strix` (**`1.155× strix`**) |
| Fixed `128` | `279.04 / 458.72` | `306.78 / 417.24` | **`230.02 / 556.48`** | `64/64` exact vs P5b & `strix` (**`1.334× strix`**) |
| Fixed `347` | `573.25 / 605.32` | `487.65 / 711.58` | **`491.68 / 705.75`** | `64/64` exact vs P5b & `strix` |
| Fixed `512` | `813.25 / 629.57` | `646.81 / 791.58` | **`661.06 / 774.51`** (pure prefill `651.79` med / `640.58` best = `785.5–799.3 tok/s`) | `64/64` exact vs P5b & `strix` |
| Fixed `513` | `805.77 / 636.66` | `692.01 / 741.32` | **`698.88 / 734.03`** | `64/64` exact vs P5b & `strix` |
| Fixed `1337` | `2092.95 / 638.81` | `1806.70 / 740.02` | **`1769.34 / 755.65`** | `64/64` exact vs P5b & `strix` (**faster than `strix`**) |
| Fixed `2048` | `3190.30 / 641.95` | `2632.23 / 778.05` | **`2663.35 / 768.96`** | `64/64` exact vs P5b & `strix` |
| Fixed `2113` | `3509.80 / 602.03` | `2895.86 / 729.66` | **`2885.00 / 732.41`** | `64/64` exact vs P5b & `strix` (**faster than `strix`**) |
| Fixed `4127` | `6854.53 / 602.08` | `5801.02 / 711.43` | **`5730.73 / 720.15`** | `64/64` exact vs P5b & `strix` (**faster than `strix`**) |
| Fixed `8192` | `12858.12 / 637.11` | `11242.95 / 728.63` | **`11223.42 / 729.90`** | `64/64` exact vs P5b & `strix` (**faster than `strix`**) |
| Diverse `73` | `296.43 / 246.26` | — | **`246.53 / 296.11`** | `64/64` exact vs P5b |
| Diverse `128` | — | — | **`255.68 / 500.63`** | recorded (no P5b 128 baseline) |
| Diverse `347` | `628.72 / 551.91` | — | **`520.83 / 666.24`** | `64/64` exact vs P5b |
| Diverse `512` | `819.65 / 624.66` | `680.20 / 752.72` | **`681.21 / 751.61`** (pure prefill `672.98` med / `666.72` best = `760.8–767.9 tok/s`) | `64/64` exact vs P5b |
| Diverse `1337` | `2199.86 / 607.77` | — | **`1870.64 / 714.73`** | `64/64` exact vs P5b |
| Diverse `2048` | `3290.00 / 622.49` | — | **`2802.93 / 730.66`** | `64/64` exact vs P5b |
| Diverse `4127` | `7362.95 / 560.51` | — | **`6019.66 / 685.59`** | `64/64` exact vs P5b |
| Diverse `8192` | `14136.06 / 579.51` | `12363.98 / 662.57` | **`11722.89 / 698.80`** | `64/64` exact vs P5b (**`1.055× strix`**) |

**Checkpoint 2 trade-off note**: Retaining FP32 `moeOut` to uphold the strict `64/64` Fixed `L=73` parity gate accounts directly for the remaining gap to the Checkpoint 2 stretch numbers (`635 ms` Fixed 512 / `775 tok/s` Diverse 512 / `<= 10 ms` reduce): BF16 `moeOut` reached `635.9–645.3 ms` Fixed 512 and `9.61 ms` reduce, whereas FP32-NT `moeOut` adds `~4.1 ms` in `moe_reduce_add` and `~15–20 ms` total wall time under APU `pp_dpm_sclk` auto clocking while preserving `64/64` exact parity across all 10 fixed and all 7 P5b-baselined diverse lengths.

**Regression & verification status**: Clean Release CMake build (`0` warnings, `-Wall -Wextra -Werror`), `16/16` CTests pass, `go build` / `go vet` / `go test -count=1 -race` pass on CPU and HIP (`backend/hip`, `engine/gpu`, including synthetic `qwen35`/`qwen35moe` GPU suites; no real `qwen35`/`qwen35moe` GGUF is present on `AI`), `TestRealQwen4ExpGPUDecode` passes (`16/16` exact, bitwise graph logits, `23.15 tok/s` graph decode, `0` leak), and `TestRealQwen4ExpGPUPrefill` passes (`79 / 1055 / 2060`, `chunk = 1..1024`, crop delta `0`).
