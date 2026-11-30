# Phase P5a Implementation Handoff: Flattened MoE Tile Scheduling, Zero-Spill `kStepK=64` Fused `gate_up`, Vectorized `IQ4` LUT, and FFN Tail Fusion

This document is the standalone implementation specification for **Phase P5a**
of the `qwen4exp` prefill optimization track (branch `model/qwen3.8flash-next`,
following Phase P4b). It attacks the single largest gap separating `yuuka` from
`strix-llama.cpp` at `512–8192` tokens: the `425 ms` routed MoE stage.

**Key invariants:**

- **Zero ABI bump:** Keep `YUUKA_HIP_ABI_VERSION 17` unchanged. All changes live
  inside `kernels/hip/moe/`, `kernels/hip/iq_decode.cuh`, `kernels/hip/quant.cuh`,
  `engine/gpu/plan_qwen4exp_prefill.go`, `CMakeLists.txt`, and CTests.
- **100% HIP-Graph capturable & zero host sync:** Flattened tile scheduling
  runs strictly on device from existing `counts[0..E-1]` with zero extra device
  memory buffers and zero host readbacks.
- **Single-LDS `gfx1151` discipline:** Lower LDS per block (`kStepK = 64`) and
  bring `fused=1` VGPRs from `190–192` down to `<= 128` (`0` spills) to double
  CU occupancy instead of adding double-buffered LDS.
- **English-only repository text:** All comments, commit messages, and docs
  must be in English. Never mention `docs/qwen3.8flash/` outside
  `docs/qwen3.8flash/`.

---

## 1. Hard Diagnostic Evidence from `AI` (`c95d916`, 2026-12-01)

Three read-only diagnostics on the real 79 GiB `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`
model (same 512-token benchmark prompt `prompt.i32`) uncovered why `moe_mmq`
was taking **`424.9 ms`** against an active-weight bandwidth floor of **`~95 ms`**:

### 1.1 Real 512-Row MoE Routing Histogram (47 layers × 512 experts = 24,064 buckets)

| Bucket range | Count | Share | Implication |
| --- | ---: | ---: | --- |
| `count == 0` (unused) | 14,081 | **58.5%** | Active weights are only `~41.5%` (`~20 GB` -> `~95 ms` DRAM floor!) |
| `1 .. 16` | 6,211 | 25.8% | Fits in 1 pass of `J=16` or `J=32` |
| `17 .. 32` | 1,394 | 5.8% | Causes 2 serial weight passes under `J=16` |
| `33 .. 64` | 1,401 | 5.8% | Causes 3–4 serial weight passes under `J=16` |
| `65+` | 977 | **4.1%** | **Super-experts!** `p95=55`, `p99=132`, global **`max=506` / 512** |

- **Per-layer `max(count)` across 47 layers:** `min = 124`, **`median = 194`**,
  **`p90 = 419`**, **`max = 506`**!
- **Weight-read multiplier vs 1-pass:**
  - `J = 16`: **`2.135x`** (`21,310` tile passes across `9,983` active experts)
    — AND the super-expert (`194–506` tokens) executes **`13–32` sequential
    weight passes inside just 5 workgroups (out of 40 CUs!)** while **35 CUs
    sit completely idle** waiting for that straggler!
  - `J = 32`: **`1.449x`** (cuts weight re-reads by **32%** before even
    splitting super-experts across CUs!).
- **Why `yuuka_moe_sweep` misled tile selection:** `yuuka_moe_sweep` used
  uniform synthetic routing (`~10` tokens/expert, `0%` empty, `max ~ 20`),
  missing the real super-expert straggler crisis completely.

### 1.2 Real Routed Expert DType Distribution (48 layers)

| Gate/Up DType | Down DType | Layers | Share of `gate/up` / `down` |
| --- | --- | ---: | --- |
| `IQ2_S` | `IQ4_NL` / `Q2_0` | 15 / 5 = **20** | **41.7% of `gate/up`** |
| `IQ3_XXS` | `IQ4_NL` / `Q2_0` | 14 / 3 = **17** | 35.4% of `gate/up` |
| `IQ3_S` | `IQ4_NL` / `Q2_0` | 9 / 1 = **10** | 20.8% of `gate/up` |
| `IQ4_XS` | `IQ4_NL` | **1** | 2.1% of `gate/up` |
| **Down total** | **`IQ4_NL` / `Q2_0`** | **39 / 9** | **81.3% `IQ4_NL`, 18.8% `Q2_0`** |

### 1.3 Real `p4-moe.hsaco` ISA & Register Profile (`gfx1151`, ROCm 10.1)

| Kernel (`J=16, K=128`) | VGPR | Spill | Total insns | `gload_b8` | `gload_b32` | `rfl` | `bar` | `scratch_*` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IQ2_S` fused | **192** | **23** | 2,038 | 8 | 15 | 0 | 7 | **39** |
| `IQ3_S` fused | **192** | **1** | 1,770 | 8 | 75 | 0 | 7 | 2 |
| `IQ3_XXS` fused | **190** | 0 | 1,589 | 0 | 43 | 0 | 7 | 0 |
| `IQ4_XS` fused | **192** | **1** | 2,078 | **132** | 11 | 0 | 7 | 2 |
| `IQ4_NL` down (`split`) | 106 | 0 | 1,021 | **64** | 4 | 0 | 2 | 0 |
| `Q2_0` down (`split`) | 97 | 0 | 922 | 0 | 4 | 0 | 2 | 0 |
| `IQ2_S` split (control) | **93** | 0 | 1,030 | 4 | 7 | 0 | 2 | 0 |

**Four concrete engineering conclusions from this ISA table:**
1. **`rfl == 0` everywhere:** `__constant__` IQ codebooks (`k_iq3xxs_grid`,
   `k_iq3s_grid`, `k_iq2s_grid`, `k_sign_masks`) already compile to vector L1
   loads with **zero** `v_readfirstlane` waterfalls. **Do NOT waste LDS moving
   large IQ codebooks into shared memory.**
2. **`fused=1` VGPR explosion (`93–99 -> 190–192` + `23` spills on `IQ2_S`):**
   Crossing `128` VGPRs halves CU occupancy across **all 47 layers** and causes
   39 scratch spill ops on the 20 `IQ2_S` layers.
3. **`IQ4_NL` (39/48 down layers!) emits `64` single-byte `global_load_u8` per
   K-step** (and `IQ4_XS` emits **`132`**) because `iq4_digit` indexes
   `k_values_iq4nl[16]` byte-by-byte through global loads.
4. **Super-expert CU stragglers** dominate wall time at `512` rows (`max = 506`,
   median max = `194`, `2.135x` weight re-reads under `J=16`).

---

## 2. Exact Design & Code Change Points

### 2.1 Zero-Scratch Flattened Work-Tile Scheduling (`kernels/hip/moe/moe_mmq.hip`)

Replace the `(expert, channel_tile)` 1-block-per-expert mapping (where a
506-token super-expert runs 32 serial `a0` iterations on 5 CUs) with a
**1-workgroup-per-work-tile** flattened schedule requiring **zero extra device
memory** and **zero ABI changes**:

1. **Grid launch bound (`experts <= 512` guard):**
   When `experts <= 512` (covers both `qwen35moe` `256` and `qwen4exp` `512`;
   keep the existing 1-block-per-expert loop for `experts > 512` so `moe.hip`'s
   up-to-1024-expert coverage stays intact), the worst-case total number of
   `kTileJ`-sized work tiles across all experts is:
   ```cpp
   const int max_tiles = min(experts, rows * used) + (rows * used) / kTileJ;
   const dim3 grid(static_cast<unsigned>(max_tiles),
                   static_cast<unsigned>((n_out + kTileI - 1) / kTileI));
   ```
   (At `rows=512, used=10, experts=512`: `max_tiles = 672` for `J=32`, `592`
   for `J=64`, `832` for `J=16`.)
2. **In-kernel O(log E) tile lookup (once at block entry, `< 0.5 us`, `0` extra LDS):**
   - Alias `int32_t * tile_prefix = reinterpret_cast<int32_t *>(smem)`
     (`513 * 4 = 2,052 B`, well inside `Shared<16, 64>::kBytes = 11,520 B` and
     `Shared<32, 64>::kBytes = 12,800 B`; synchronize with `__syncthreads()`
     before the K-loop overwrites `smem` with `tile_a`/`tile_b`).
   - Note: `quantize_gate_up` (`moe_mmq.hip:464-465`) requires `3,136 B`, which
     also fits comfortably inside `Shared<16, 64>::kBytes = 11,520 B` and
     `Shared<32, 64>::kBytes = 12,800 B` (`static_assert` passes with >3.6x headroom).
   - Threads `0..255` load `counts[0..experts-1]` (2 elements/thread for `E=512`,
     100% L2 cache hit), compute `t_e = (counts[e] + kTileJ - 1) / kTileJ`, and
     run a 2-step warp+block exclusive scan into `tile_prefix[0..experts]`.
   - If `int(blockIdx.x) >= tile_prefix[experts]`, return immediately!
   - Otherwise, lane 0 (or all threads in lockstep) binary-searches
     `tile_prefix[0..experts]` in 9 iterations to find unique `expert` such that
     `tile_prefix[expert] <= blockIdx.x < tile_prefix[expert + 1]`.
   - Set:
     ```cpp
     const int a0 = (int(blockIdx.x) - tile_prefix[expert]) * kTileJ;
     const int take = min(kTileJ, counts[expert] - a0);
     ```
   - **Remove the outer `for (int a0 = 0; a0 < count; a0 += kTileJ)` loop
     completely!** Every workgroup executes **exactly one** tile `(expert, a0, take)`!
3. **Why this is transformative on real `Qwen3.8` routing:**
   - All `58.5%` empty experts generate `0` tiles (instant exit for excess blocks).
   - A `419`-token super-expert spawns `14` (`J=32`) or `7` (`J=64`) **parallel
     workgroups across all 40 CUs**, completely eliminating the 35-CU idle tail!
   - Combined with `J = 32` (and `J = 64` for `down` where `vgpr <= 128`), weight
     re-reads drop from **`2.135x` -> `1.45x` (or `~1.18x`)**!
4. **Update `yuuka_moe_sweep` (`bench/hip/moe_sweep.cpp`):**
   - Add a `--skewed` mode matching the real `Qwen3.8` bucket distribution
     (`58%` zeros, heavy tail up to `200–450` tokens at `512` rows) so tile-size
     sweeps (`J = 16 / 32 / 64`) reflect real model routing instead of uniform
     routing!
   - Re-sweep `J = 16 / 32 / 64` under `--skewed` on `AI` and update
     `SelectMoEPrefillPath` (`backend/hip/dispatch.go`) strictly according to
     the measured winners for `512`-expert skewed routing.

---

### 2.2 Zero-Spill `kStepK = 64` Fused `gate_up` (`<= 128` VGPRs, 2x Occupancy)

Fix the `190–192` VGPR / `23`-spill explosion in `moe_mmq.hip:536-684`:

1. **Use `kStepK = 64` for `kFused == true` (`J = 16` and `J = 32`):**
   - At `kStepK = 64`, `kPairsPerStep = 2`, so `kTasks = kTileI * 2 = 256 == kThreads`
     -> **`kTasksPerThread = 1` instead of `2`!**
   - Each thread decodes only **ONE** 32-value group (`w8[8]`) per staging call
     instead of holding two unrolled `w8[8]` arrays live simultaneously.
   - Dynamic LDS drops from `~23 KiB` to **`~12 KiB`**, permitting up to **4
     blocks/CU** once VGPRs drop below `128`.
2. **Eliminate duplicated live ranges inside the K-loop:**
   - Factor `stage_iq_direct_weights` + `accumulate_pair` into a single `for (int phase = 0; phase < 2; ++phase)`
     loop (or `__attribute__((noinline))` boundary / explicit `#pragma nounroll`
     on the 2-phase gate/up body) selecting `phase == 0 ? weights : up_weights`
     and accumulating into `phase == 0 ? sum : up_sum`, avoiding two giant
     co-scheduled instruction bodies in LLVM's register allocator.
   - Verify with `llvm-objdump` / `amdgpu-metadata` on `AI` that:
     - `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_XS` `J=16` fused all compile with
       **`vgpr_spill_count == 0`** and **`vgpr_count <= 128`** (target `<= 112`
       for 2× CU occupancy!).
     - Re-enable `IQ2_S` fusion across all 20 layers once verified faster than
       split on `--skewed` sweep and real attribution!
3. **Single-file compiler unroll A/B test (`CMakeLists.txt`):**
   - Measure `set_source_files_properties(kernels/hip/moe/moe_mmq.hip PROPERTIES COMPILE_OPTIONS "-mllvm;-amdgpu-unroll-threshold-local=700")`
     on `AI` (from `glovepost/wmma_ops` lessons). Retain **only** if it yields
     lower VGPRs/spills and a clean end-to-end speedup; otherwise revert.

---

### 2.3 Vectorized `IQ4` Register/LDS LUT & Single-Header `flash_dot32` (`quant.cuh`, `iq_decode.cuh`)

1. **Eliminate the `64` (`IQ4_NL down`) and `132` (`IQ4_XS fused`) `global_load_u8` instructions:**
   - Replace per-element `k_values_iq4nl[nibble]` global byte loads in
     `flash_dot32<YUUKA_DTYPE_IQ4_NL>` and `flash_dot32<YUUKA_DTYPE_IQ4_XS>`
     with a **pure register 16-entry LUT** packed into four `uint32_t` constants
     (`lut0..lut3`, selected via 2-level ternary / `v_cndmask` + `v_bfe_i32`,
     or a 16-byte `__shared__ int8_t iq4_lut[16]` loaded once per block —
     verify both in ISA and pick the one with `gload_b8 == 0` and fewer VGPRs!).
   - Read the 16 packed nibble bytes of a 32-value `IQ4_NL` / `IQ4_XS` group
     with **four `load_u32_pair` (or two `uint64_t`) loads** instead of 32
     byte loads, and read `d` (`load_f16_device(blk)`) / `iq4xs_scale` **once**
     per 32-value group instead of 4×!
2. **Direct single-header `flash_dot32<YUUKA_DTYPE_IQ3_XXS>` and `flash_dot32<YUUKA_DTYPE_Q2_0>`:**
   - **`IQ3_XXS` (`iq_decode.cuh:900-942`):** Read `load_f16_device(blk)` and
     `iq3xxs_aux(blk, j / 32)` **once** (not 4×!), load all 8 grid-index bytes
     via two `load_u32_pair` calls, and unpack all 4 runs directly.
   - **`Q2_0` (`9` down layers):** Read `load_f16_device(blk)` once, read all
     8 packed 2-bit bytes via two `load_u32_pair` calls, and unpack 4 bytes at
     a time with pure bitwise shifts/masks + byte subtraction (`0x01010101u`)
     into 8 `int32_t` words (zero LUT, zero byte loops).
3. **Also check `iq3s_dot32` and `iq2s_dot32` (`iq_decode.cuh:721-767`):**
   - Load `qs` (`8` bytes for `IQ3_S`, `4` bytes for `IQ2_S`) and `signs` (`4`
     bytes) via `load_u32_pair` once outside the `l = 0..3` loop instead of
     `8`/`4` separate byte loads (`gload_b8: 8 -> 0`).

---

### 2.4 Vectorized Fused `moe_reduce_shared_add` (`kernels/hip/moe/moe.hip`)

Look at `plan_qwen4exp_prefill.go:431-436`:
`moe_reduce_add` (`15.76 ms`) writes `subOut` (`5.24 MB`), then
`moe_shared_add` (`3.37 ms`) reads and updates `subOut` (`5.24 MB`).
- First, vectorize `moe_reduce_add_kernel` (`moe.hip:718-728`) with `float4`
  loads/stores when `hidden % 4 == 0` and pointers are 16-byte aligned (reduces
  `10 × 2560` scalar loads per row to `10 × 640` `float4` loads, cutting
  `15.76 ms -> ~10–11 ms`).
- Second, optionally fuse `moe_shared_add` directly into `moe_reduce_add`
  (or keep `moe_shared_add` vectorized with `float4` if separate fusion would
  require an ABI change — remember **zero ABI bump** in P5a! Vectorizing both
  `moe_reduce_add_kernel` and `moe_shared_add_kernel` with `float4` requires
  zero ABI change and captures `~6–8 ms` cleanly).

---

## 3. Estimated Scale & Unit Test Coverage

- **Estimated change scale:** ~`320–450` net lines across `6` files:
  `kernels/hip/moe/moe_mmq.hip`, `kernels/hip/moe/moe.hip`,
  `kernels/hip/iq_decode.cuh`, `kernels/hip/quant.cuh`,
  `backend/hip/dispatch.go`, `engine/gpu/plan_qwen4exp_prefill.go`,
  `bench/hip/moe_sweep.cpp`, `tests/hip/iq_moe_mmq_test.cpp`.
- **Mandatory CTests (`tests/hip/iq_moe_mmq_test.cpp` & `moe_test.cpp`):**
  - Skewed-bucket flattened-tile correctness test: `experts = 512`, `rows = 512`,
    with `> 50%` empty experts AND a synthetic super-expert of `count = 300`
    (crossing 10+ tiles!) verifying exact match vs FP32 reference for both
    `gate_up` fused and `down` across `IQ2_S`, `IQ3_S`, `IQ3_XXS`, `IQ4_XS`,
    `IQ4_NL`, `Q2_0`.
  - Irregular `rows = 73 / 347` and `count = 1 / 16 / 17 / 32 / 33 / 64 / 65`
    boundary checks on flattened tile prefix search.
  - `moe_reduce_add` & `moe_shared_add` aligned (`2560`) and unaligned (`2564`)
    `float4` vs scalar parity tests.

---

## 4. Acceptance Criteria (`AI` Container)

1. Clean Release CMake build (`0` warnings) + `16/16` CTests pass; `go test -race`
   (CPU + HIP) + `TestRealQwen4ExpGPU(Decode|Prefill)` + `qwen35`/`qwen35moe`
   regressions pass with zero skips.
2. ISA / metadata audit (`llvm-objdump` / code object notes on `moe_mmq.hip`):
   - `IQ2_S / IQ3_S / IQ3_XXS / IQ4_XS` `J=16` (and `J=32` where selected)
     fused kernels have **`vgpr_spill_count == 0`** and **`vgpr_count <= 128`**;
   - `IQ4_NL down` and `IQ4_XS fused` have **`gload_b8 == 0`**.
3. All 10 aligned + irregular prompt lengths
   (`73, 128, 347, 512, 513, 1337, 2048, 2113, 4127, 8192`) match
   `strix-llama.cpp` on **`64/64` greedy tokens** and final argmax with zero
   decode regression.
4. Attribution & throughput gates (warm `chunk = 512`, F16 KV):
   - `moe_gate_up_mmq + moe_down_mmq + moe_reduce_add` drops from `440.6 ms`
     (P4) to **`<= 305 ms`** (target `250–290 ms`, saving `>= 135 ms`);
   - End-to-end prefill reaches **`>= 790–840 tok/s`** at 512 tokens and
     **`>= 700–740 tok/s`** at 8192 tokens (**matching or surpassing
     `strix-llama.cpp` at `807 / 694 tok/s`**!).
5. Local hygiene: `gofmt`, `git diff --check`, zero references to
   `qwen3.8flash` outside `docs/qwen3.8flash/`.
