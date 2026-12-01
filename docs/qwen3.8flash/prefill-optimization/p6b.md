# Phase P6b Handoff Spec: HC Pipeline Reconstruction, Dense `Q6_K`/IQ4/Router Acceleration, and Short-Tail (`64..127`) Dispatch

> **Target branch:** `model/qwen3.8flash-next` (starting after `P6a`)
> **Target platform:** AMD `gfx1151` (RDNA 3.5 / Radeon 8060S, 40 CUs, ~210 GB/s LPDDR5X UMA, 32 MiB MALL), ROCm 10.1, Go 1.24
> **Verification host:** `AI` container (`/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`)
> **C ABI impact:** `YUUKA_HIP_ABI_VERSION` `18 -> 19` (optional fused `inject` buffers on `YUUKA_OP_HC_WRITE_NORM` / `YUUKA_OP_HC_NORM` and `YUUKA_OP_FLAG_HC_NORM_BF16` on `YUUKA_OP_HC_UP_READ_MIX`; zero new op codes)
> **Estimated scale:** ~`380–520` net lines across `8–9` files

---

## 1. Objective and verified gap

With routed MoE brought to `<= 255 ms` in Phase P6a, **Hyper-Connections (HC)** and **non-HC dense projections** become the primary remaining gap to cross `1.1× strix-llama.cpp` (`<= 588 ms` / `>= 871 tok/s` at Fixed 512, `<= 618 ms` / `>= 828 tok/s` at Diverse 512, and `>= 307 tok/s` at Fixed 73):

1. **HC full pipeline (`143.3 ms` in P5b vs `strix` `172.6 ms` — our largest structural advantage over `strix`!)**:
   - In P4 (`5f05453~1`), `hc_down` took `39.08 ms` and `hc_inject` took `11.05 ms` (`50.13 ms` combined). After P4b introduced `hc_write_norm` writing `pf.residual (21.0 MiB) + pf.hcNorm (21.0 MiB) + pf.xF16 (10.5 MiB) = 52.4 MiB` (`1.64×` the 32 MiB MALL) in one kernel without non-temporal residual stores, **both** untouched downstream kernels nearly doubled (`hc_down` `39.08 -> 63.98 ms` vs `18.34 ms` standalone; `hc_inject` `11.05 -> 20.26 ms`).
   - Meanwhile, `gemm_bf16_direct<64, Mix=true>` (`hc_up_read_mix`) holds `Accum output[4][2][1]` (64 FP32 accumulators simultaneously across all 4 streams), inflating VGPR usage to **`187 VGPRs`** (1 wave/SIMD occupancy) and reading `21.0 MiB` FP32 `pf.hcNorm` instead of the `10.5 MiB` BF16 `pf.xF16` already produced by `hc_write_norm`.
   - Crucially, `hc_inject` (`10240 -> 4`, weight size only `80 KiB/sublayer`, `7.6 MiB` total across 95 sublayers) currently reads `2.0 GB` of cold FP32 `pf.hcNorm` from DRAM (`20.3 ms`) just to dot against `80 KiB` of weights — even though `hc_write_norm` already holds every exact FP32 normalized value in registers!
2. **Non-HC dense GEMM remaining hotspots**:
   - **`ffn_gate_inp` (47 BF16 routers, `2560 -> 512`)**: `yuuka` `13.30 ms` (scalar FP32-tile `gemm_bf16_router_tile_kernel`) vs `strix` `4.49 ms` (`+8.8 ms`).
   - **Dense `IQ4_XS` (`19.4 ms`) + `IQ4_NL` (`7.4 ms`, `ffn_down_shexp`) = `26.8 ms`**: `mmq_gemm.hip:752-759` still dispatches both to legacy `rocWMMA` (`Direct = false`) instead of native `gfx1151` Direct int8 WMMA with the Phase P6a IQ4 LUT.
   - **Dense `Q6_K` (`84.7 ms` across 112 projections: `attn_qkv` `27.8–39.0 ms`, `ssm_out` `23.9–28.3 ms`, `attn_gate` `11.8 ms`, `attn_output` `7.8 ms`, `attn_q` `5.9 ms`)**: `stage_direct_q6_weights` (`mmq_gemm.hip:225-255`) issues 32 unaligned 2-byte `global_load_ushort` instructions per thread per 32-value segment.
3. **Short-tail (`73..127` rows) dispatch gap (`-34.1 ms` needed at `73` tokens)**:
   - `selectQwen4PrefillPath` (`plan_qwen4exp_prefill.go:36-44`) and `SelectPrefillPath` (`dispatch.go:82`) gate dense `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K` `PrefillMMQ` at `rows >= 128`, dropping `73..127`-row chunks (and trailing chunks that land in `64..127`, such as the `65`-row tail of `2113` at `chunk = 512`) onto slow `PrefillWMMA`.

Phase P6b uses the **3-way `hc_down` isolation evidence from Phase P6a.1** to reconstruct the HC pipeline (only adopting HC changes justified by that measured breakdown), accelerates the three remaining dense GEMM hotspots without duplicating 78 GiB weights in UMA memory, and closes the `73`-token short-tail gap.

---

## 2. Concrete change points and steps

### 2.1 HC pipeline reconstruction (`143.3 -> <= 65 ms` target, gated by P6a.1 isolation)

1. **Gate on P6a.1 3-way `hc_down` isolation findings**:
   - Review the measured delta across (a) repeated single weight, (b) 95 rotated weights, and (c) full `HCWriteNorm -> hc_down -> ...` chain before coding. Do not treat `hc_down <= 25 ms` as guaranteed by any single change in advance; apply only the HC modifications justified by the measured isolation breakdown.
2. **`kernels/hip/ops/hc.hip` — 1-block-per-row `hc_write_norm_inject` (`256` threads = 8 Wave32 waves, 2 waves/stream) + NT residual store + separate BF16-only experiment**:
   - Refactor `norm_vec4<WriteBF16, Update, FuseInject>` (`hc.hip:89-149`) for `streams == 4, hidden % 4 == 0` into **1 workgroup per token row (`256` threads = 8 Wave32 waves, 2 waves = `64` threads per stream: `s = threadIdx.x / 64`, `local_tid = threadIdx.x % 64`)**:
     - Because each stream still runs with `kNormThreads = 64` (`2` waves), it **preserves the exact existing 64-thread FP32 RMS reduction tree** — keeping `tests/hip/hc_test.cpp:188`'s bitwise `memcmp` parity on FP32 `hcNorm` and exact BF16 `xF16` parity with zero tolerance relaxation!
     - Write updated `pf.residual` (`21.0 MiB`) via `__builtin_nontemporal_store` so cold residual lines do not evict active BF16 projections from the 32 MiB MALL.
     - While exact FP32 `result = v * scale * w` is still in registers, accumulate the 4 output channels of `hc_inject` (`inject_w[out_s, s * hidden + c]`, BF16 weights, `80 KiB` total, hot in L2) in FP32, reduce the `8` wave partials across the 4 streams in LDS, and write `pf.hcInject[row, 0..3]`. **Precision contract**: fused `inject` reads exact FP32 registers (never BF16 activations), but its accumulation tree differs from `gemm_bf16_four_channels`, so it is verified against the standalone FP32-input `inject` kernel with explicit tolerance (`max_abs <= 1e-5`) and checked on both fixed and diverse corpora.
     - **Separate experiment for BF16-only norm output**: gate skipping the `21.0 MiB` FP32 `pf.hcNorm` write (`dst == nullptr`, reducing MALL-resident writes from `52.4 MiB` to `10.5 MiB`) as an independent A/B toggle **after** verifying fused `inject` with FP32 `pf.hcNorm` still enabled, so any numerical drift is cleanly attributed.
   - Support the same optional fused `inject` on `YUUKA_OP_HC_NORM` (used on layer 0 and layers after PLE where `normReady == false`).
3. **`kernels/hip/gemm/gemm_bf16_wmma.hip` — `hc_down` MALL-friendly tile swizzle & low-VGPR `hc_up_read_mix`**:
   - **`hc_down` (`10240 -> 320`, `Mix = false`)**:
     - Guided by P6a.1's 3-way isolation, test M-band / Split-K block-order swizzling on `dim3(5, 8, 2)` and optionally fuse `hc_scale_silu + cast_bf16` (`0.9 ms`) into `splitk_reduce` when writing `hcLowRankBF16` (`0.33 MiB`).
   - **`hc_up_read_mix` (`320 -> 10240`, `Mix = true`)**:
     - Move `for (int s = 0; s < 4; ++s)` **outside** the K-loop (each iteration computes 1 stream's `Accum gate_acc[2][1]` = 16 VGPRs, applies `sigmoid(gate) * normed_s`, and accumulates into `float mix_acc[2][8]` = 16 VGPRs -> **32 accum VGPRs total instead of 64!**). Target **`<= 104 VGPRs`** (down from `187 VGPRs`, doubling CU occupancy to 2 waves/SIMD).
     - Add template flag `bool NormBF16`: when `YUUKA_OP_FLAG_HC_NORM_BF16` is set, read `normed` directly from `10.5 MiB` BF16 `pf.xF16` (converted on the fly to FP32 before `sigmoid` multiply-add) instead of `21.0 MiB` FP32 `pf.hcNorm`.
     - **Dual-corpus fallback rule**: gate BF16 `normed` in `hc_up_read_mix` (and BF16-only `hc_write_norm`) on **both** fixed 10-length `64/64` parity **and** diverse 8-length non-regression vs P5b / `yuuka` FP32 reference (recall P4b passed fixed 10/10 while diverging on diverse!). If either corpus regresses, keep the `<= 104 VGPR` stream-loop refactor and fall back cleanly to FP32 `pf.hcNorm` without touching `hc_write_norm_inject`.
4. **`backend/hip/bridge/yuuka_hip.h`, `bridge.cpp`, `backend/hip/hip.go`, `engine/gpu/qwen4_prefill.go`, `engine/gpu/plan_qwen4exp_prefill.go`**:
   - Bump `YUUKA_HIP_ABI_VERSION` `18 -> 19`:
     - Optional `buf[6]` (`inject_w`, BF16) and `buf[7]` (`inject_out`, FP32) on `YUUKA_OP_HC_WRITE_NORM` (and `buf[4]`/`buf[5]` on `YUUKA_OP_HC_NORM`), plus allowing `buf[4] == nullptr` on `HC_WRITE_NORM` (or `buf[2] == nullptr` on `HC_NORM`) to skip writing FP32 `hcNorm` when the BF16 norm output is non-null.
     - **Mixed-dtype `inject` guard (`plan_qwen4exp_prefill.go:217`, `qwen4_test.go:585`)**: Do **not** assume `usePrefillHCFusion` implies BF16 `inject.weight` — `qwen4_test.go:585` explicitly tests `BF16 down/up + F16 inject`! Add an explicit `m.weights[prefix+"inject.weight"].dtype == tensor.BF16` check for fused `inject`; when `inject.weight` has any other dtype (`F16`, `F32`, etc.), leave `buf[6]/buf[7]` null and keep the standalone `addQwen4Projections` `inject` path.
     - **Double-buffered `pf.hcInject` / `pf.hcInjectAlt` (`8 KiB` each at 512 rows) state machine**: Because `YUUKA_OP_HC_WRITE_NORM` reads the current sublayer's `inject` from `buf[2]` (`write_combine`) while writing the *next* sublayer's fused `inject` to `buf[7]` (`inject_out`), track an explicit `activeInject` buffer pointer (`pf.hcInject` or `pf.hcInjectAlt`) in the prefill planner:
       - When `normReady == false` (layer 0 or after PLE), `addPrefillHCMix` produces into `activeInject = pf.hcInject`;
       - Each `HC_WRITE_NORM` that fuses the next sublayer's `inject` reads `buf[2] = activeInject`, writes `buf[7] = altInject` (guaranteeing zero read/write alias and passing `validate_plan_spans`), and swaps `activeInject = altInject`;
       - On the final layer (`blk.47`) single-row crop (`rows == 1`), `AddHCWriteCombineAt` consumes `activeInject` (at offset `row * streams * 4`), while the single-row `addQwen4HCMix` for `ffn` uses `m.act.hcInject` and `output_hc_` does not read `pf.hcInject`.
     - Add `YUUKA_OP_FLAG_HC_NORM_BF16 = 0x100u` on `YUUKA_OP_HC_UP_READ_MIX` (accepting 2-byte-aligned BF16 `elements * 2` bytes at `buf[2]` in `validate_hc_plan_op`).
   - Allocate a dedicated `0.33 MiB` `pf.hcLowRankBF16` buffer in `qwen4_prefill.go` so casting `hcLowRank` to BF16 no longer overwrites `pf.xF16`, keeping `pf.xF16` alive and MALL-hot for `hc_up_read_mix`.

### 2.2 Non-HC dense GEMM acceleration (`ffn_gate_inp`, dense `IQ4`, dense `Q6_K`)

1. **`ffn_gate_inp` (`2560 -> 512`, 47 BF16 routers: `13.3 -> <= 5.5 ms`, precision-gated candidate)**:
   - In `engine/gpu/plan_qwen4exp_prefill.go:414-415` and `kernels/hip/gemm/gemm_bf16_wmma.hip`:
     - Evaluate two candidates on frozen per-layer inputs (`rows >= 64`): (a) plain BF16 `gemm_bf16_direct<128>` (`~4.3 ms`), and (b) **two-pass split-BF16 (`x_hi = bf16(x)`, `x_lo = bf16(x - x_hi)`) WMMA** directly from FP32 `pf.subIn` (`~5.5 ms`). Note that `x_hi + x_lo` improves precision over plain BF16 but does not represent every FP32 bit and changes accumulation order, so neither candidate is assumed exact a priori.
     - **Acceptance gate**: Compare router logits, sorted top-10 expert IDs, and normalized weights against the shipped FP32-tile router on frozen fixed + diverse 512 inputs (specifically auditing borderline tokens with small rank-10 vs rank-11 margins) plus end-to-end fixed 10-length `64/64` and diverse 8-length parity. Enable a candidate only if it passes both gates cleanly; otherwise retain the current `gemm_bf16_router_tile_kernel`.
2. **Dense `IQ4_NL` (`ffn_down_shexp`) and `IQ4_XS` (`26.8 -> <= 18 ms`)**:
   - In `kernels/hip/gemm/mmq_gemm.hip:752-759`:
     - Add `stage_direct_iq4_weights<DType>` using the Phase P6a verified LUT and dispatch `YUUKA_DTYPE_IQ4_NL` (`640 -> 2560`) and `YUUKA_DTYPE_IQ4_XS` (`2560 -> {640, 6144, 10240, 12288}`) through `launch_direct_mmq` (`Direct = true`, native `v_wmma_i32_16x16x16_iu8`, zero `rocWMMA` overhead).
3. **Dense `Q6_K` (`84.7 -> <= 72 ms`, zero weight duplication, zero decode impact)**:
   - In `kernels/hip/gemm/mmq_gemm.hip:225-255` (`stage_direct_q6_weights`):
     - Replace the 16 per-word `load_u32_pair` calls (32 `global_load_ushort` instructions/thread) with aligned 32-bit/64-bit loads + byte extraction (`__funnelshift_r` / `uint32_t` shift-merge) over the contiguous `ql` (128B) and `qh` (64B) regions of each 210-byte Q6_K block.
     - Do **not** repack weights in place at load time unless profiling after this change still shows a `> 10 ms` `Q6_K` staging bottleneck, so UMA memory headroom (`> 30 GiB`) and decode GEMV remain untouched.

### 2.3 Short-tail (`64..127` rows) dispatch tuning (`73 tok`: `268.25 -> >= 307 tok/s`)

1. **`engine/gpu/plan_qwen4exp_prefill.go:20-46` & `backend/hip/dispatch.go:78-85`**:
   - Screen `rows = 64, 73, 96, 127` on `AI` for dense `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS` (`PrefillMMQ` vs `PrefillWMMA`) and `Direct = true` (`measured_direct_shape` currently requires `rows >= 128`, `mmq_gemm.hip:616`).
   - Lower the `PrefillMMQ` and `measured_direct_shape` minimum row threshold from `128` to `64` (with `MaskRows = true` already supported in `mmq_gemm.hip:388,566`) for shapes where `AI` measurements beat `PrefillWMMA`.
   - Also check `rows = 73` MoE bucket policy (descriptor dispatch vs uniform `J=16` below 128 rows).
   - **Short-tail sample discipline**: At `chunk = 512`, the existing irregular suite `513 / 1337 / 2113 / 4127` produces tails of `1 / 313 / 65 / 31` rows (so only `2113`'s `65`-row tail hits `64..127`, while `513`'s `1`-row tail takes the single-token path in `qwen4_session_prefill.go:81`). Keep those lengths as regressions, and add dedicated `73 / 96 / 127` (or `585 / 608 / 639`) measurements to prove the `64..127` dispatch win directly.

### Tests

- **`tests/hip/hc_test.cpp` & `engine/gpu/qwen4_test.go`**:
  - Keep existing bitwise `memcmp` FP32 norm and exact BF16 parity assertions in `tests/hip/hc_test.cpp:188` untouched (guaranteed by the 256-thread = 8-wave, 2-waves/stream = 64-thread reduction tree).
  - Add tolerance tests (`max_abs <= 1e-5`) for fused FP32 `inject` vs standalone `gemm_bf16_four_channels`, BF16-only `hc_norm`/`hc_write_norm`, ping-pong `hcInject`/`hcInjectAlt` overlap validation, mixed-dtype `BF16 down/up + F16 inject` (`qwen4_test.go:585`), `normReady=false`, `blk.47` single-row crop, and low-VGPR `hc_up_read_mix` (both FP32 and BF16 `normed`) across aligned (`512`) and irregular (`73 / 347`) rows.
- **`tests/hip/gemm_test.cpp` & `tests/hip/prefill_test.cpp`**: Direct `IQ4_NL`/`IQ4_XS` MMQ, aligned-load `Q6_K` Direct MMQ, `rows = 64 / 73 / 96` masked Direct MMQ, and split-BF16 / BF16 router parity tests.

---

## 3. Acceptance criteria (`AI` container)

1. Clean Release CMake build (`0` warnings) + `ctest --test-dir build --output-on-failure` all pass.
2. `go build`, `go vet`, `go test -count=1 -race` (CPU + HIP), `TestRealQwen4ExpGPU(Decode|Prefill)`, and `qwen35`/`qwen35moe` regressions pass with zero skips and zero weakened tolerances.
3. ELF `.notes` confirms `gemm_bf16_direct<64, Mix=true>` drops from `187 VGPRs` to **`<= 104 VGPRs`** (`0` spills), and dense Direct `IQ4_NL`/`IQ4_XS` have `0` spills and `0` `global_load_u8`.
4. Attribution gates (512 rows, position 0):
   - Full HC pipeline **`<= 65 ms`** (down from `143.3 ms`: `hc_inject = 0 ms` fused into `hc_write_norm`, `hc_up_read_mix <= 15 ms`, and `hc_down` reduced in line with the P6a.1 3-way isolation ceiling, target `<= 25 ms`);
   - `ffn_gate_inp <= 5.5 ms` if a BF16 / split-BF16 router candidate passes the frozen top-10 routing parity gate (otherwise `13.3 ms` retained cleanly with zero routing flips);
   - Dense `Q6_K + IQ4_XS + IQ4_NL` combined drops by **`>= 18 ms`**.
5. Uninstrumented throughput gates (matched `chunk = 512`, F16 KV, 5-run interleaved check vs `strix`, using the unified median ratio & dual diverse-corpus contract in [p6c.md](p6c.md)):
   - **Fixed `73 / 512 / 2048` and Diverse `512`**: **Same-round median ratio `yuuka / strix >= 1.10`** (`~307 / 871 / 856 / 828 tok/s`, plus dedicated `73 / 96 / 127` short-tail verification);
   - All 10 fixed prompt lengths retain `64/64` greedy match and identical final argmax vs `strix`; diverse 8 lengths pass the unified diverse-corpus non-regression check vs P5b & `yuuka` FP32 reference (reporting `strix` agreement separately).
6. Local hygiene: `gofmt`, `git diff --check`, zero CJK characters, zero `qwen3.8flash` leaks outside `docs/qwen3.8flash/`.

---

## 4. Implementation status on this branch

Implemented in the working tree:

- ABI 19 with the optional fused four-channel injection on `HC_NORM` and
  `HC_WRITE_NORM`, the optional FP32-norm skip, and the BF16
  `HC_UP_READ_MIX` source flag. The Go planner ping-pongs `hcInject` /
  `hcInjectAlt` so the read and write spans of one op never alias, keeps the
  standalone FP32-activation injection for non-BF16 weights, and allocates
  `hcLowRankBF16` separately from `xF16`.
- `norm_vec4_row`: one workgroup per token row, 64-thread-per-stream vector RMS
  reduction (bit-identical FP32/BF16 norm), non-temporal residual store, and
  register-sourced injection accumulation. The legacy `norm_vec4` path remains
  the fallback when neither fusion applies.
- `hc_up_read_mix` keeps the four-stream accumulation and reads the
  normalized row as FP32 or BF16. A one-stream-at-a-time variant was
  implemented, measured, and reverted: it lowered the kernel from 187 to 165
  VGPRs but stayed at one wave per SIMD and ran 20.6 -> 27.6 ms in the
  isolation chain and 22.7 -> 39.1 ms in the model attribution.
- Dense `IQ4_NL` / `IQ4_XS` direct int8 WMMA staging and the `PrefillMMQ` /
  `measured_direct_shape` row gate lowered from 128 to 64. An aligned
  four-byte Q6_K span loader was implemented, measured 1-5% slower at 512
  rows, and reverted to the two-ushort span loads.
- Tests: fused injection parity, BF16-only norm, in-place norm and shifted
  alias rejection, BF16 up/mix source, Direct IQ4, Q6_K direct MMQ, and
  `64 / 73 / 96 / 512`-row masked Direct MMQ.
- Deviation from the `1e-5` fused-inject tolerance in section 2.1: the tests
  compare against the standalone BF16 projection at `1e-3`. The fused and
  standalone accumulation trees differ over 10240 terms, so `1e-5` is not
  attainable for the same inputs; FP32 norm, BF16 norm, residual, and the
  BF16-only-vs-FP32 fused runs are still asserted bitwise.

### Measured on the `AI` container

Host: gfx1151, ROCm 10.1 (Clang 24), 32 cores, model
`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` shard 1, chunk 512, F16 KV, position 0.
The Release build reported 0 warnings and `ctest` passed 16/16. `go build`,
`go vet`, `go test`, `go test -race -p 1 -tags hip ./...`,
`TestRealQwen4ExpGPU(Decode|Prefill)` passed. Decode produced 16/16 exact
greedy tokens with bitwise graph logits; chunked prefill kept the same greedy
tokens at every chunk size and a zero final-layer crop delta.

Attribution of the 95 HC sublayers at 512 rows:

| Norm source | Norm and combine, ms | `hc_up_read_mix`, ms | `hc_down`, ms | HC total, ms |
| --- | ---: | ---: | ---: | ---: |
| FP32 (default) | 34.74 | 31.94 | 63.79 | 130.5 |
| BF16 (opt-in) | 25.25 | 22.68 | 50.43 | 98.4 |

The P5b HC baseline was 143.3 ms and the target is 65 ms, so both variants
miss it. The 3-way isolation harness reports `hc_write_norm` 31.1 ms,
`hc_inject` 21.0 ms, `hc_up_read_mix` 20.9 ms, and `hc_down` 61.0 ms for the
same 95 operations; the non-temporal residual store alone changes the chain
by less than 1 ms. Fusing the injection removes the standalone 21 ms
projection from the end-to-end plan.

Uninstrumented 512-row prefill (2 warmups, 5 timed repetitions, same prompt):

| Build | Median, ms | Tokens/s |
| --- | ---: | ---: |
| P6a baseline | 671.5 | 762.5 |
| P6b, FP32 norm | 656.1 | 780.3 |
| P6b, BF16 norm | 599.9 | 853.5 |

At 73 rows the P6b run measured 340.5 tokens/s (median 214.4 ms), above the
307 tokens/s gate; P5b recorded 268.25 tokens/s. The 512-row gate of 871
tokens/s is not met, including the BF16-norm diagnostic, and the BF16 norm
path is not enabled by default.

Direct-MMQ row-gate screening at 64 / 73 / 96 / 127 rows (old gate 128 versus
new gate 64, same random weights):

| Cell | 64 | 73 | 96 | 127 |
| --- | ---: | ---: | ---: | ---: |
| Q6_K 2560 -> 10240, ms | 0.393 -> 0.172 | 0.405 -> 0.337 | 0.416 -> 0.315 | 0.431 -> 0.328 |
| IQ4_XS 2560 -> 12288, ms | 0.400 -> 0.219 | 0.406 -> 0.369 | 0.428 -> 0.353 | 0.445 -> 0.364 |
| IQ4_NL 640 -> 2560, ms | 0.0388 -> 0.0197 | 0.0417 -> 0.0250 | 0.0457 -> 0.0268 | 0.0514 -> 0.0338 |

The gate change is retained. Dense IQ4 at 512 rows moved from 24.7 to 20.0 ms
across the 47+8 projections, Q6_K stayed at parity after the revert, and the
FP32-tile router stayed at 13.3 ms.

ELF notes: the retained four-stream `gemm_bf16_direct<64, Mix=true>` uses 187
VGPRs and 0 spills, so the 104-VGPR target is not met. The reverted variant
used 165 VGPRs and 0 spills. Direct IQ4 kernels use 96-114 VGPRs with 0
spills, and the `mmq_gemm` object contains no `global_load_u8`.

The router BF16 / split-BF16 candidates were not implemented; the shipped
FP32-tile router is retained with zero routing changes. `Options.HCNormBF16`
stays false by default: the three-prompt prefill test and the 512-row top-1
match, but the fixed 10-length and diverse 8-length parity gates have not run.

Acceptance status: build and CTest pass; Go, race, and real-model tests pass;
the VGPR target fails (187 versus 104); the HC and dense attribution targets
fail; the 73-row throughput gate passes and the 512-row gate fails; hygiene
passes.
