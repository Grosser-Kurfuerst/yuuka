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

Four read-only diagnostics on the real 79 GiB `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`
model — covering **both** the fixed benchmark prompt (`prompt.i32`, repeated
sentence) **and** a **diverse natural technical corpus** built from this
repository's own documentation (`docs/{architecture,kernels,gguf,serving,testing}.md`
+ `AGENTS.md`, `28,755` encoded tokens, `196/347` and `274/512` unique token
IDs) at irregular (`347`, `1337`) and aligned (`512`) lengths — uncovered why
`moe_mmq` takes **`424.9 ms`** and how real-world routing behaves:

### 1.1 Real Routing Histogram: Repeated vs Diverse Natural Corpus (47 layers × 512 experts)

| Corpus & rows | Unique toks | `count==0` | `1..16` | `17..32` | `33..64` | `65+` | Per-layer `max` (min/med/p90/max) | Weight-read mult (`J=16` / `J=32` / `J=64`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Repeated `prompt.i32`, `512` | ~11 | 58.5% | 25.8% | 5.8% | 5.8% | 4.1% | 124 / 194 / 419 / 506 | `2.135x` / `1.449x` / — |
| **Diverse docs, `347` (irregular)** | **196 / 347** | **49.2%** | **38.9%** | 7.3% | 3.2% | 1.4% | 42 / **144** / 211 / 263 | **`1.454x`** / `1.141x` / `1.035x` |
| **Diverse docs, `512` (aligned)** | **274 / 512** | **44.7%** | **36.9%** | 10.4% | 5.4% | **2.7%** | 53 / **216** / 324 / **413** | **`1.739x`** / **`1.251x`** / `1.070x` |

**Matched baseline speed on the diverse repo corpus (`c95d916` vs `strix-llama.cpp`, `chunk = 512`, F16 KV):**
- `347` tokens (irregular): `yuuka` **`540.36 tok/s` (`642.2 ms`)** vs `strix` **`612.64 tok/s` (`566.4 ms`)** (`-75.8 ms`, `16/16` greedy match)
- `512` tokens (aligned): `yuuka` **`583.88 tok/s` (`876.9 ms`)** vs `strix` **`729.74 tok/s` (`701.6 ms`)** (`-175.3 ms`, `16/16` greedy match)
- `1337` tokens (irregular): `yuuka` **`558.06 tok/s` (`2395.8 ms`)** vs `strix` **`679.75 tok/s` (`1966.9 ms`)** (`-428.9 ms`, `16/16` greedy match)

**Critical architectural insight from comparing both corpora:**
1. **Super-experts are real, not just a repeated-prompt artifact:** Even on
   diverse natural prose + code (`274/512` unique tokens), every layer has a
   super-expert with **`median max = 216`** (higher than repeated fox's `194`!),
   `p90 = 324`, `max = 413`, and at irregular `347` rows `median max = 144`,
   `max = 263`. Under the current 1-block-per-expert `J=16` grid, 35/40 CUs
   still sit idle waiting on `10–26` serial `J=16` weight passes on 5 CUs, and
   `yuuka` trails `strix` by the exact same **`175 ms`** at 512 rows (`175.3 ms`
   diverse vs `174.2 ms` repeated)!
2. **Small active experts dominate the active count on diverse text:** `36.9%`
   of all buckets (`66.7%` of active experts at `512` rows; `76.6%` of active
   experts at `347` rows) have **`1..16` tokens**. Therefore, forcing every
   expert onto a uniform wide `J=32` or `J=64` tile would waste half to
   three-quarters of WMMA compute on small active experts.
3. **Why `yuuka_moe_sweep` misled tile selection:** `yuuka_moe_sweep` used
   uniform synthetic routing (`~10` tokens/expert, `0%` empty, `max ~ 20`),
   matching neither the `45%–49%` empty buckets nor the `144–413` super-experts.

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

### 2.1 Zero-Scratch Dual-Tile Flattened Work-Tile Scheduling (`kernels/hip/moe/moe_mmq.hip`)

Replace the `(expert, channel_tile)` 1-block-per-expert mapping (where a
216–506 token super-expert runs 14–32 serial `a0` iterations on 5 CUs) with a
**1-workgroup-per-work-tile** flattened schedule — and support **dual-tile
bucket filtering** (`0 < count <= 16` on `J=16`; `count > 16` on `J=32` or
`J=64`) — requiring **zero extra device memory** and **zero ABI changes**:

1. **Bucket filter template parameter (`enum class TileBucket { All, Small, Large }`):**
   - `All`: every active expert `counts[e] > 0` produces `(counts[e] + kTileJ - 1) / kTileJ` tiles (used for single-tile baseline A/B and small batches `rows < 128`).
   - `Small` (launched with `kTileJ = 16`): only experts with `0 < counts[e] <= 16` produce `1` tile (`0` tiles otherwise). All `67%–77%` small active experts on diverse text run at `1.000x` weight reads with zero wasted `J=32` empty-token padding!
   - `Large` (launched with `kTileJ = 32` for `gate_up` fused and `kTileJ = 32` or `64` for `down`): only experts with `counts[e] > 16` produce `(counts[e] + kTileJ - 1) / kTileJ` tiles (`0` tiles otherwise). Every hot/super-expert (`17..506` tokens) runs wide flattened tiles in parallel across all 40 CUs!
   - Because `Small` and `Large` partition `counts[0..E-1]` disjointly, launching
     `Small` then `Large` on the same stream writes disjoint assignment slots
     with zero race conditions and adds only `~3 us` launch overhead.
2. **Grid launch bound (`experts <= 512` guard):**
   When `experts <= 512` (covers both `qwen35moe` `256` and `qwen4exp` `512`;
   keep the existing 1-block-per-expert loop for `experts > 512` so `moe.hip`'s
   up-to-1024-expert coverage stays intact), the worst-case total number of
   work tiles is:
   - `Small` (`kTileJ = 16`, max 1 tile/expert): `max_tiles = min(experts, rows * used)` (`<= 512`).
   - `Large` (`count > 16` -> at most `(rows * used) / 17` experts, each contributing `ceil(c / kTileJ)` tiles):
     `max_tiles = min(experts, (rows * used) / 17) + (rows * used) / kTileJ`
     (at `rows=512, used=10`: `<= 461` for `J=32`, `<= 381` for `J=64`!).
     Guard `if (max_tiles > 0)` before launching `Large` (so small synthetic calls
     where `rows * used < 17` never submit a zero-grid launch), and check
     `hipPeekAtLastError() == hipSuccess` between the `Small` and `Large` launches.
   - Template instantiation hygiene: instantiate `TileBucket::Small` only at
     `kTileJ = 16` and `TileBucket::Large` only at `kTileJ = 32` (plus `64` for
     `kFused == false`) so binary size and build time stay tight.
   - `All`: `max_tiles = min(experts, rows * used) + (rows * used) / kTileJ`.
   ```cpp
   const dim3 grid(static_cast<unsigned>(max_tiles),
                   static_cast<unsigned>((n_out + kTileI - 1) / kTileI));
   ```
3. **In-kernel O(log E) tile lookup (once at block entry, `< 0.5 us`, `0` extra LDS):**
   - Alias `int32_t * tile_prefix = reinterpret_cast<int32_t *>(smem)`
     (`513 * 4 = 2,052 B`, well inside `Shared<16, 64>::kBytes = 11,520 B` and
     `Shared<32, 64>::kBytes = 12,800 B`; synchronize with `__syncthreads()`
     before the K-loop overwrites `smem` with `tile_a`/`tile_b`).
   - Note: `quantize_gate_up` (`moe_mmq.hip:464-465`) requires `3,136 B`, which
     also fits comfortably inside `Shared<16, 64>::kBytes = 11,520 B` and
     `Shared<32, 64>::kBytes = 12,800 B` (`static_assert` passes with >3.6x headroom).
   - Threads `0..255` load `counts[0..experts-1]` (2 elements/thread for `E=512`,
     100% L2 cache hit), compute filtered `t_e` (`0` if excluded by `TileBucket`,
     else `(counts[e] + kTileJ - 1) / kTileJ`), and run a 2-step warp+block
     exclusive scan into `tile_prefix[0..experts]`.
   - If `int(blockIdx.x) >= tile_prefix[experts]`, return immediately!
   - Otherwise, binary-search `tile_prefix[0..experts]` in 9 iterations to find
     unique `expert` such that `tile_prefix[expert] <= blockIdx.x < tile_prefix[expert + 1]`.
   - Set:
     ```cpp
     const int a0 = (int(blockIdx.x) - tile_prefix[expert]) * kTileJ;
     const int take = min(kTileJ, counts[expert] - a0);
     ```
   - **Remove the outer `for (int a0 = 0; a0 < count; a0 += kTileJ)` loop
     completely!** Every workgroup executes **exactly one** tile `(expert, a0, take)`!
4. **Update `yuuka_moe_sweep` (`bench/hip/moe_sweep.cpp`) & A/B screen:**
   - Add a `--diverse-skew` mode reproducing the measured diverse-docs
     distribution (`45%` empty, `37%` in `1..16`, `18%` in `17..413`) alongside
     uniform mode.
   - Screen **three candidates** on `AI` using BOTH diverse (`347`, `512`, `1337`)
     and repeated (`512`) real-model runs:
     (a) Single-tile flattened `J=16`,
     (b) Single-tile flattened `J=32`,
     (c) **Dual-tile flattened (`Small J=16` + `Large J=32` or `J=64`)**.
   - Select the winner strictly on measured dual-corpus end-to-end speed
     (avoiding overfitting to either uniform or repeated prompts!).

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
3. **Dual-corpus parity (aligned + irregular lengths):**
   - **Fixed historical corpus (`prompt.i32`):** All 10 aligned + irregular
     lengths (`73, 128, 347, 512, 513, 1337, 2048, 2113, 4127, 8192`) match
     `strix-llama.cpp` on **`64/64` greedy tokens** and final argmax with zero
     decode regression.
   - **Diverse repo-docs corpus (`diverse.i32`, built from `docs/{architecture,kernels,gguf,serving,testing}.md` + `AGENTS.md`):**
     Verify aligned + irregular lengths (`73, 347, 512, 1337, 2048, 2113, 4127,
     8192`) match `strix-llama.cpp` on greedy continuation with zero decode
     regression and confirm P5a beats the P4 diverse baseline (`540 / 584 / 558
     tok/s` at `347 / 512 / 1337`) decisively!
4. Attribution & throughput gates (warm `chunk = 512`, F16 KV):
   - `moe_gate_up_mmq + moe_down_mmq + moe_reduce_add` drops from `440.6 ms`
     (P4) to **`<= 305 ms`** (target `250–290 ms`, saving `>= 135 ms`);
   - Fixed corpus (`prompt.i32`): **`>= 790–840 tok/s`** at 512 tokens and
     **`>= 700–740 tok/s`** at 8192 tokens (matching or surpassing `strix`
     `807 / 694 tok/s`);
   - Diverse corpus (`diverse.i32`): **`>= 700–740 tok/s`** at 512 tokens
     (vs `strix` `730 tok/s`) and **`>= 610–645 tok/s`** at irregular `347`
     tokens (vs `strix` `613 tok/s`).
5. Local hygiene: `gofmt`, `git diff --check`, zero references to
   `qwen3.8flash` outside `docs/qwen3.8flash/`.

## 5. AI implementation results

The December 1, 2026 runs used the model shards, gfx1151 device and ROCm
10.1 environment in the
[model benchmark report](../../benchmarks/qwen3.8_flash_next_iq3_s.md#environment-and-protocol).
The real-model screens use raw token IDs, F16 KV, a 512-row chunk cap,
one warmup, three measured repetitions and 64 greedy decode submissions.

| Layout screen | Fixed 512 | Diverse 347 | Diverse 512 | Diverse 1337 |
| --- | ---: | ---: | ---: | ---: |
| Uniform J=16 | 575.19 | 540.87 | 576.43 | 547.73 |
| Uniform J=32 | 608.23 | 518.98 | 547.53 | 554.98 |
| Dual bucket, initial wave layout | 652.30 | 546.97 | 574.59 | 582.44 |
| Dual bucket, rotating accumulators | 648.73 | 523.20 | 570.94 | 559.16 |
| Dual bucket, separate J=32 token groups | 647.37 | 553.37 | 614.79 | 586.62 |

The table reports prefill tok/s. Dual bucketing improves the fixed
512-token result and the multi-chunk diverse result over both uniform
policies. The retained wave layout is close to the original dual bucket
on the fixed input and faster across the three diverse inputs. It maps
its two 16-token groups to separate sets of waves, with 64 output channels
per workgroup. Each wave carries one accumulator fragment for each
projection through its 64-value K step. The uniform alternatives are
available through the file-local `YUUKA_MOE_FLAT_POLICY` compile definition
for screening. The compiler unroll threshold of 700 left the reported
fused VGPR allocations unchanged in the initial wave layout and was dropped.

| Fused codebook | J=16 VGPR | J=32 VGPR | VGPR spills |
| --- | ---: | ---: | ---: |
| IQ2_S | 101 | 100 | 0 |
| IQ3_S | 112 | 115 | 0 |
| IQ3_XXS | 111 | 106 | 0 |
| IQ4_XS | 118 | 118 | 0 |

The IQ4 packed register lookup removed `global_load_u8` from the IQ4_NL
down and IQ4_XS fused kernels. The skew sweep with IQ2_S gate/up and
IQ4_NL down measured 6.75 ms fused versus 5.77 ms split for gate/up
including quantization at 512 rows in the first dual-bucket layout.
IQ2_S stays on split gate/up.

The native tests cover all six compact formats with 512 experts, empty
buckets, a 300-assignment expert, and irregular 73- and 347-row inputs.
They reconstruct the Q8_1 inputs and dot dequantized weights on the host
at fragment boundaries, then check fused digits, scales, and down
outputs. A 256-expert compact case and an aligned-versus-shifted
`float4` epilogue comparison cover the dispatch guards. Three read-only
reviews checked the independent oracles, prefix bounds, and fused
J=32 stores. The final verdict found no blocking code issues.

| Attribution at 512 rows | P4b, ms | P5a, ms |
| --- | ---: | ---: |
| MoE gate/up MMQ | 271.98 | 217.82 |
| MoE down MMQ | 146.63 | 156.53 |
| MoE reduce/add | 15.87 | 14.52 |
| Combined | 434.47 | 388.88 |

The combined result remains above the 305 ms limit. Gate/up savings
outweighed a slower down stage in this profile. Fixed-prompt prefill
measured 643.85 tok/s at 512 and 617.29 tok/s at 8192. The diverse
implementation scores of 553.37 and 614.79 tok/s at 347 and 512 rows
remain below their throughput targets as well.

All ten fixed lengths matched P4b and the recorded strix output at 64/64
greedy tokens and the same final argmax. All eight diverse lengths matched
the FP32-inject P4b runtime with the same criteria. They retained a
reference gap against strix on this corpus.

| Diverse tokens | P5a prefill, tok/s | Greedy matches with strix out of 64 |
| ---: | ---: | ---: |
| 73 | 240.61 | 19 |
| 347 | 553.37 | 62 |
| 512 | 614.79 | 30 |
| 1337 | 586.62 | 17 |
| 2048 | 623.06 | 4 |
| 2113 | 571.15 | 1 |
| 4127 | 584.44 | 15 |
| 8192 | 563.39 | 41 |

The clean Release build reported no warnings and all 16 CTests passed.
Go build, vet, and race passed with and without the HIP tag. The real
Qwen4 GPU tests passed once the decode oracle was run from its package
directory, with 16/16 greedy tokens, bitwise graph logits, 2060-token
eviction coverage, and zero final-layer crop delta. The fixture-enabled
Qwen3.5 and Qwen3.6 control, continuity, and golden tests passed without
skips.
