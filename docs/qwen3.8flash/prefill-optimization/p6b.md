# Phase P6b Handoff Spec: HC Pipeline Reconstruction, Dense `Q6_K`/IQ4/Router Acceleration, and Short-Tail (`73..127`) Dispatch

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
   - `selectQwen4PrefillPath` (`plan_qwen4exp_prefill.go:36-44`) and `SelectPrefillPath` (`dispatch.go:82`) gate dense `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K` `PrefillMMQ` at `rows >= 128`, dropping `73..127`-row chunks (and trailing non-aligned chunks of `513 / 1337 / 2113 / 4127`) onto slow `PrefillWMMA`.

Phase P6b uses the **3-way `hc_down` isolation evidence from Phase P6a.1** to reconstruct the HC pipeline cleanly (`143.3 -> <= 62 ms`, beating `strix` by `> 110 ms` on HC alone!), accelerates the three remaining dense GEMM hotspots without duplicating 78 GiB weights in UMA memory, and closes the `73`-token short-tail gap.

---

## 2. Concrete change points and steps

### 2.1 HC pipeline reconstruction (`143.3 -> <= 62 ms`, `-80 ms`)

1. **Gate on P6a.1 3-way `hc_down` isolation findings**:
   - Review the measured delta across (a) repeated single weight, (b) 95 rotated weights, and (c) full `HCWriteNorm -> hc_down -> ...` chain before coding. Apply only the changes justified by the measured delta.
2. **`kernels/hip/ops/hc.hip` — 1-block-per-row `hc_write_norm_inject` + NT residual store + BF16-only norm output**:
   - Refactor `norm_vec4<WriteBF16, Update, FuseInject>` (`hc.hip:89-149`) for `streams == 4, hidden % 4 == 0` into **1 workgroup per token row (`256` threads = 4 waves, 1 wave per stream `s = 0..3`)**:
     - Load `sub_out[row]` once per stream-shared block (or via LDS/L1 reuse across the 4 waves instead of 4 separate blocks);
     - Write updated `pf.residual` (`21.0 MiB`) via `__builtin_nontemporal_store` so cold residual lines do not evict active BF16 projections from the 32 MiB MALL;
     - While exact FP32 `result = v * scale * w` is still in registers, accumulate the 4 output channels of `hc_inject` (`inject_w[out_s, s * hidden + c]`, only `80 KiB` total, hot in L2) in FP32 with the exact same accumulation domain, then reduce the `4 × 4` wave partials in 64 bytes of LDS and write `pf.hcInject[row, 0..3]`. **Because `hc_inject` consumes exact FP32 registers (never BF16), it preserves 100% of P4b's FP32 inject parity while eliminating the entire `20.3 ms` `hc_inject` kernel!**
     - When `dst == nullptr` (BF16-only mode), skip writing the `21.0 MiB` FP32 `pf.hcNorm` entirely and write only the `10.5 MiB` BF16 `pf.xF16`. Total MALL-resident write footprint drops from `52.4 MiB` (`1.64×` MALL) to **`10.5 MiB` (`0.33×` MALL)**!
   - Support the same optional fused `inject` on `YUUKA_OP_HC_NORM` (used on layer 0 and layers after PLE where `normReady == false`).
3. **`kernels/hip/gemm/gemm_bf16_wmma.hip` — `hc_down` MALL-friendly tile swizzle & low-VGPR BF16-norm `hc_up_read_mix`**:
   - **`hc_down` (`10240 -> 320`, `Mix = false`)**:
     - Keep `10.5 MiB pf.xF16` + `6.55 MiB W` = `17.05 MiB` resident in 32 MiB MALL; add an M-band / Split-K block-order swizzle if the 3-way isolation shows cross-tile eviction on `dim3(5, 8, 2)`.
     - Optionally fuse `hc_scale_silu + cast_bf16` (`0.9 ms`) into `splitk_reduce` when writing `hcLowRankBF16` (`0.33 MiB`).
   - **`hc_up_read_mix` (`320 -> 10240`, `Mix = true`)**:
     - Move `for (int s = 0; s < 4; ++s)` **outside** the K-loop (each iteration computes 1 stream's `Accum gate_acc[2][1]` = 16 VGPRs, applies `sigmoid(gate) * normed_s`, and accumulates into `float mix_acc[2][8]` = 16 VGPRs -> **32 accum VGPRs total instead of 64!**). Target **`<= 104 VGPRs`** (down from `187 VGPRs`, doubling CU occupancy to 2 waves/SIMD).
     - Add template flag `bool NormBF16`: when `YUUKA_OP_FLAG_HC_NORM_BF16` is set, read `normed` directly from the hot `10.5 MiB` BF16 `pf.xF16` buffer (converted on the fly to FP32 before `sigmoid` multiply-add) instead of reading `21.0 MiB` FP32 `pf.hcNorm`.
     - If BF16 `normed` in `hc_up_read_mix` ever causes a fixed-corpus greedy mismatch, keep the `<= 104 VGPR` stream-loop refactor and fall back cleanly to FP32 `pf.hcNorm` without touching `hc_write_norm_inject`.
4. **`backend/hip/bridge/yuuka_hip.h`, `bridge.cpp`, `backend/hip/hip.go`, `engine/gpu/qwen4_prefill.go`, `engine/gpu/plan_qwen4exp_prefill.go`**:
   - Bump `YUUKA_HIP_ABI_VERSION` `18 -> 19`:
     - Optional `buf[6]` (`inject_w`, BF16) and `buf[7]` (`inject_out`, FP32) on `YUUKA_OP_HC_WRITE_NORM` (and `buf[4]`/`buf[5]` on `YUUKA_OP_HC_NORM`), plus allowing `buf[4] == nullptr` on `HC_WRITE_NORM` (or `buf[2] == nullptr` on `HC_NORM`) to skip writing FP32 `hcNorm` when the BF16 norm output is non-null.
     - **Double-buffered `pf.hcInject` / `pf.hcInjectAlt` (`8 KiB` each at 512 rows)**: Because `YUUKA_OP_HC_WRITE_NORM` reads the current sublayer's `inject` from `buf[2]` (`write_combine`) while writing the *next* sublayer's fused `inject` to `buf[7]` (`inject_out`), ping-ponging between `pf.hcInject` and `pf.hcInjectAlt` guarantees zero intra-kernel read/write hazard and passes `validate_plan_spans` overlap checks cleanly.
     - Add `YUUKA_OP_FLAG_HC_NORM_BF16 = 0x100u` on `YUUKA_OP_HC_UP_READ_MIX` (accepting 2-byte-aligned BF16 `elements * 2` bytes at `buf[2]` in `validate_hc_plan_op`).
   - Allocate a dedicated `0.33 MiB` `pf.hcLowRankBF16` buffer in `qwen4_prefill.go` so casting `hcLowRank` to BF16 no longer overwrites `pf.xF16`, keeping `pf.xF16` alive and MALL-hot for `hc_up_read_mix`.

### 2.2 Non-HC dense GEMM acceleration (`ffn_gate_inp`, dense `IQ4`, dense `Q6_K`)

1. **`ffn_gate_inp` (`2560 -> 512`, 47 BF16 routers: `13.3 -> <= 5.5 ms`)**:
   - In `engine/gpu/plan_qwen4exp_prefill.go:414-415` and `kernels/hip/gemm/gemm_bf16_wmma.hip`:
     - Test routing `ffn_gate_inp` (`rows >= 64`) through `gemm_bf16_direct<128>` (`~4.3 ms` across 47 layers, sharing one `pf.xF16` BF16 cast of `pf.subIn`).
     - **Precision guard**: Check fixed 10-length `64/64` parity AND top-10 expert ID agreement against FP32 router. If plain BF16 activation causes any routing flip, use **two-pass split-BF16 (`x_hi = bf16(x)`, `x_lo = bf16(x - x_hi)`) WMMA** directly from FP32 `pf.subIn` inside `gemm_bf16_direct` (exact FP32 activation precision, `~5.5 ms`, zero extra buffer, zero routing flips!).
2. **Dense `IQ4_NL` (`ffn_down_shexp`) and `IQ4_XS` (`26.8 -> <= 18 ms`)**:
   - In `kernels/hip/gemm/mmq_gemm.hip:752-759`:
     - Add `stage_direct_iq4_weights<DType>` using the Phase P6a verified `__shfl`/LDS IQ4 LUT and dispatch `YUUKA_DTYPE_IQ4_NL` (`640 -> 2560`) and `YUUKA_DTYPE_IQ4_XS` (`2560 -> {640, 6144, 10240, 12288}`) through `launch_direct_mmq` (`Direct = true`, native `v_wmma_i32_16x16x16_iu8`, zero `rocWMMA` overhead).
3. **Dense `Q6_K` (`84.7 -> <= 72 ms`, zero weight duplication, zero decode impact)**:
   - In `kernels/hip/gemm/mmq_gemm.hip:225-255` (`stage_direct_q6_weights`):
     - Replace the 16 per-word `load_u32_pair` calls (32 `global_load_ushort` instructions/thread) with aligned 32-bit/64-bit loads + byte extraction (`__funnelshift_r` / `uint32_t` shift-merge) over the contiguous `ql` (128B) and `qh` (64B) regions of each 210-byte Q6_K block.
     - Do **not** repack weights in place at load time unless profiling after this change still shows a `> 10 ms` `Q6_K` staging bottleneck, so UMA memory headroom (`> 30 GiB`) and decode GEMV remain untouched.

### 2.3 Short-tail (`73..127` rows) dispatch tuning (`73 tok`: `268.25 -> >= 307 tok/s`)

1. **`engine/gpu/plan_qwen4exp_prefill.go:20-46` & `backend/hip/dispatch.go:78-85`**:
   - Screen `rows = 64, 73, 96, 127` on `AI` for dense `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS` (`PrefillMMQ` vs `PrefillWMMA`) and `Direct = true` (`measured_direct_shape` currently requires `rows >= 128`, `mmq_gemm.hip:616`).
   - Lower the `PrefillMMQ` and `measured_direct_shape` minimum row threshold from `128` to `64` (with `MaskRows = true` already supported in `mmq_gemm.hip:388,566`) for shapes where `AI` measurements beat `PrefillWMMA`.
   - Also check `rows = 73` MoE bucket policy (single `Small` + `Large` descriptor dispatch vs uniform `J=16` below 128 rows) so `73`-token prompts and irregular trailing chunks (`513, 1337, 2113, 4127`) benefit automatically.

### Tests

- **`tests/hip/hc_test.cpp`**: Tolerance tests (`max_abs <= 1e-5` — note that changing `norm_vec4` from 64 threads/stream to 1 block/row = 32 lanes/stream changes the FP32 reduction tree from 64-way to 32-way, so tests check FP32 tolerance rather than bitwise equality vs the old 64-thread reduction) for 1-block-per-row `hc_write_norm_inject` (FP32 `inject` vs standalone `gemm_bf16_four_channels`), BF16-only `hc_norm`/`hc_write_norm`, ping-pong `hcInject`/`hcInjectAlt` overlap validation, and low-VGPR `hc_up_read_mix` (both FP32 and BF16 `normed`) across aligned (`512`) and irregular (`73 / 347`) rows.
- **`tests/hip/gemm_test.cpp` & `tests/hip/prefill_test.cpp`**: Direct `IQ4_NL`/`IQ4_XS` MMQ, aligned-load `Q6_K` Direct MMQ, `rows = 64 / 73 / 96` masked Direct MMQ, and split-BF16 / BF16 router parity tests.

---

## 3. Acceptance criteria (`AI` container)

1. Clean Release CMake build (`0` warnings) + `ctest --test-dir build --output-on-failure` all pass.
2. `go build`, `go vet`, `go test -count=1 -race` (CPU + HIP), `TestRealQwen4ExpGPU(Decode|Prefill)`, and `qwen35`/`qwen35moe` regressions pass with zero skips and zero weakened tolerances.
3. ELF `.notes` confirms `gemm_bf16_direct<64, Mix=true>` drops from `187 VGPRs` to **`<= 104 VGPRs`** (`0` spills), and dense Direct `IQ4_NL`/`IQ4_XS` have `0` spills and `0` `global_load_u8`.
4. Attribution gates (512 rows, position 0):
   - `hc_down <= 25 ms` (down from `63.98 ms`), `hc_inject = 0 ms` (fused into `hc_write_norm`), `hc_up_read_mix <= 15 ms`, full HC pipeline **`<= 65 ms`** (down from `143.3 ms`);
   - `ffn_gate_inp <= 5.5 ms` (down from `13.3 ms`);
   - Dense `Q6_K + IQ4_XS + IQ4_NL` combined drops by **`>= 18 ms`**.
5. Uninstrumented throughput gates (matched `chunk = 512`, F16 KV, 5-run interleaved check vs `strix`):
   - **Fixed `512`**: **`>= 880 tok/s` (`<= 582 ms`) — crosses `1.1× strix` (`870.7 tok/s`)!**
   - **Fixed `73`**: **`>= 307 tok/s` — crosses `1.1× strix` (`306.7 tok/s`)!**
   - **Fixed `2048`**: **`>= 860 tok/s` — crosses `1.1× strix` (`855.9 tok/s`)!**
   - **Diverse `512`**: **`>= 828 tok/s` — crosses `1.1× strix`!**
   - All 10 fixed prompt lengths retain `64/64` greedy match and identical final argmax vs `strix`; diverse 8 lengths pass `yuuka` FP32 logit/top-k parity check.
6. Local hygiene: `gofmt`, `git diff --check`, zero CJK characters, zero `qwen3.8flash` leaks outside `docs/qwen3.8flash/`.
