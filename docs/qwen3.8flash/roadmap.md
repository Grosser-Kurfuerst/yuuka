# Qwen3.8-Flash-Next (`qwen4exp`) phased development plan

## 1. Execution rules and environment

This roadmap implements the architecture specified in [design.md](design.md) for **`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`** (`79 GiB`, 2 GGUF shards, 48 layers, 1,224 tensors) on AMD **`gfx1151`**.

- **Verification host:** All builds, Go tests (`go test -race`, `go test -tags hip`), CMake/CTest native kernel suites, real-model comparisons, and benchmarks run inside the `gfx1151` `AI` container (`117 GiB` unified memory, `~111 GiB` available, `0` swap), with model shards at `/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` and reference engine binaries on the same machine.
- **Correctness-first discipline:** Each phase is independently verifiable, lands as atomic Conventional Commits, and must pass its acceptance gates—including zero regression on `qwen35` and `qwen35moe`—before starting the next phase.
- **Local-only working docs:** `docs/qwen3.8flash/` is maintained only in the personal fork and excluded from upstream PRs. Never link or mention `docs/qwen3.8flash/` in `docs/README.md` or any other file under `docs/`.
- **Estimated overall change scale:** ~`4,600–6,400` net new lines across ~`30–38` touched or added files (`~2,600–3,600` lines Go + tests; `~2,000–2,800` lines HIP/C++ + CTest).

---

## 2. Phased implementation schedule

### Phase 1: Quantization formats, role-scoped capability checks, and `qwen4exp` loader

**Goal & requirements:**
- Recognize and accurately CPU-decode every dtype present in `GSQ-RCO-IQ3_S` (`BF16`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `Q2_0` alongside existing dtypes).
- Load and validate all `qwen4exp.*` metadata and all 1,224 tensors (keeping the `27 GiB` PLE shard mmap-backed without copying).
- Report model topology and UMA memory breakdown through `yuuka inspect`.

**Concrete change points & steps:**
1. **`tensor/` (`dtype.go`, `half.go`, `iq_tables.go`, `quant.go`, `quant_test.go`):**
   - Add `BF16 = 30` (`{1, 2}`) and `Q2_0 = 42` (`{64, 18}`) constants, string names, and block layouts.
   - Implement CPU row dequantization and `MatVec` for `BF16`, `IQ4_NL` (16-entry `kvalues_iq4nl`), `IQ4_XS` (256-element super-block sharing `kvalues_iq4nl`), `IQ3_XXS`, and `Q2_0` (`((int)q - 1) * d`).
   - Add explicit role-scoped capability predicates covering lookup/embedding, general dense HIP, and MoE expert HIP.
2. **`model/qwen4exp/` (`config.go`, `load.go`, `load_test.go`):**
   - Parse and validate `qwen4exp.*` hyperparameters (`hyper_connection.*`, `attention.indexer.*`, `attention.compress_ratios`, `ple.*`, MoE expert counts/widths, RoPE sections).
   - Validate and bind all backbone tensors (`hc_attn_*`, `hc_ffn_*`, `output_hc_*`, `ple_*`, `indexer.*`, untied `output.weight`, `ffn_*_exps`, `ffn_*_shexp`) and verify `per_layer_token_embd.weight` bounds against `ple.head_offsets` + `ple.head_vocab_sizes` while keeping it mmap-only.
   - Compute startup backbone (`~52 GiB`), PLE (`~27 GiB`), and per-token KV/indexer memory estimates.
3. **`cmd/yuuka/main.go`:**
   - Dispatch `general.architecture == "qwen4exp"` in `load()` and extend `runInspect` to print HC, QSA, PLE, MoE, and residency budget summaries.

**Acceptance criteria (`AI` container):**
- `go vet ./...` and `go test -race ./tensor/... ./gguf/... ./model/qwen4exp/...` pass.
- `yuuka inspect --model /data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` succeeds and reports 48 layers (36 GDN + 12 QSA), 1,224 tensors, `ple.layers = [1]`, `hc = 4 / 320`, `experts = 512 / 10`, and backbone/PLE byte totals.
- Real-shard sample-row dequantization tests for `BF16`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, and `Q2_0` match independent ggml reference decoding within `<= 1e-6` (`0` error for `BF16`).

**Estimated scale:** ~`750–1,050` lines across `8–10` files.

---

### Phase 2: Stateless CPU primitives, `qwen4exp` CPU reference oracle, and 4-layer fixture

**Goal & requirements:**
- Build a verified, trace-capable CPU reference implementation of `qwen4exp` (single-token and multi-token forward, paged KV + paged indexer cache, `Snapshot`/`Restore`/`CopyBlock`).
- Decouple reusable GDN and MoE CPU math from `qwen35`'s single-stream norms/residuals without altering `qwen35`/`qwen35moe` outputs.
- Build a deterministic 4-layer synthetic GGUF fixture covering `3 GDN + 1 QSA + blk.1 PLE + 4-stream HC + MoE` and every `GSQ-RCO` dtype so all subtle math boundaries can be tested in milliseconds.

**Concrete change points & steps:**
1. **Shared stateless CPU sub-layer primitives (`backend/cpu/` or shared internal package + `model/qwen35/`):**
   - Extract RMSNorm, head RMSNorm, RoPE, parameterized GDN scan + gated RMSNorm (`GateSiLU` vs `GateSigmoid`), and stateless MoE router + routed experts + sigmoid-gated shared expert; wire `model/qwen35` to call them with single-stream norms/residuals.
2. **`model/qwen4exp/` (`hc.go`, `ple.go`, `qsa.go`, `state.go`, `forward.go`):**
   - Implement 4-stream HC (`hc_mix`, `hc_combine`, `output_hc`, with standard `rms_norm(x) * w`).
   - Implement PLE: 64-bit host n-gram hash with `248044` cut rule (`ctx[0]` uncut), `IQ4_NL` row gather, signed-sqrt sigmoid gate (`sign(s) * sqrt(max(|s|, 1e-6))`), `ple_norm_conv`, `F16 -> F32` dilated conv1d (`kernel = 4, dilation = 3`) + `SiLU`, and `hidden + gated + conv_out` skip connection.
   - Implement QSA: raw indexer K accumulation, 4-token block compression (`mean -> k_norm -> block-start RoPE(rope_dim=64)`), 4-head ReLU block scoring, top-`512` full blocks + open `<4` tail, and `24:2` gated attention (`head_dim = 256`).
   - Implement paged main KV + paged Indexer block cache (validating `block_size % 4 == 0`), full `Snapshot`/`Restore` (GDN + PLE 2 prior IDs & 9-step conv + QSA open tail), and `CopyBlock`.
3. **Tokenizer & runtime binding (`tokenizer/chat.go`, `engine/engine.go`):**
   - Add `qwen4exp` chat rendering (retaining historical reasoning blocks) and dual stop IDs (`248046`, `248044`); expose `engine.Runtime` / `SpeculativeRuntime` over `qwen4exp`.
4. **Synthetic fixture & tests (`tests/fixture/`, `model/qwen4exp/*_test.go`):**
   - Generate a deterministic 4-layer `qwen4exp` GGUF fixture with `BF16`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ2_S`, `IQ3_S`, and `Q2_0` tensors.

**Acceptance criteria (`AI` container):**
- `go test -race ./...` passes; all existing `qwen35` and `qwen35moe` golden tests remain bitwise unchanged.
- 4-layer synthetic tests pass:
  - per-module numerical checks for 4-stream HC, PLE (including chunk splits across n-grams and `248044` resets, both as predecessor and as `ctx[0]`), and `Sigmoid` GDN (`16:48` head mapping);
  - QSA boundary assertions at visible lengths **`2047, 2048, 2049, 2051, 2052, 2053`** directly asserting selected block IDs, open tail positions, and logits (verifying first eviction at `2052`);
  - bitwise agreement between token-by-token, chunked, and snapshot-restored execution across KV page and 4-token block boundaries.
- Opt-in real-model CPU test on `/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` aligns first-step logits and top-1 token against `strix-llama.cpp` on a fixed short prompt, with layer-by-layer trace confirming no structural drift.

**Estimated scale:** ~`1,200–1,600` lines across `10–12` files.

---

### Phase 3: HIP device quantization decoders and core `qwen4exp` kernels (CTest verified)

**Goal & requirements:**
- Implement every required HIP kernel and C ABI opcode on `gfx1151` and prove numerical correctness in isolation via CTest before wiring full-model plans.

**Concrete change points & steps:**
1. **Quantization & dense kernels (`kernels/hip/quant.cuh`, `kernels/hip/iq_decode.cuh`, `kernels/hip/gemv/*`, `kernels/hip/gemm/wmma_gemm.hip`, `kernels/hip/ops/embedding.hip`):**
   - Add native `BF16` decoding (`decode_span4`, `packed_value`, streaming GEMV, FP16/BF16 WMMA prefill with FP32 accumulation).
   - Add `IQ4_NL` and `IQ4_XS` decoding, row gather/embedding, streaming GEMV, and FP16-operand WMMA prefill.
   - Add `IQ3_XXS` and `Q2_0` (`64`-element `18`-byte) `span8` and `dot8` decoders to `iq_decode.cuh`.
2. **Hyper-Connections & GDN kernels (`kernels/hip/ops/hc.hip`, `kernels/hip/ssm/deltanet.hip`, `kernels/hip/ops/norm.hip`, `kernels/hip/prefill/prefill.hip`):**
   - Add fused 4-stream grouped RMSNorm, HC read-mix (`sigmoid` + stream mean), and HC write-combine (`2 * sigmoid(inject / 4)`).
   - Add gate-mode parameter (`SiLU` vs `Sigmoid`) to fused decode `recurrent_token`, unfused `gated_rmsnorm_heads`, and prefill `gdn_norm_gate_rows` / `gdn_chunk`.
3. **PLE kernels (`kernels/hip/ops/ple.hip`):**
   - Add staged `IQ4_NL` unpack, per-stream signed-sqrt sigmoid gate + broadcast value multiply, `ple_norm_conv` grouped RMSNorm, and `F16` dilated `kernel = 4, dilation = 3` causal conv1d + `SiLU` + `gated` skip-add (single-token and multi-row).
4. **QSA kernels (`kernels/hip/attention/qsa.hip`):**
   - Add 4-token raw-K block compression (`mean -> k_norm -> block-start RoPE(rope_dim=64)`), strip-bounded 4-head ReLU block scoring & top-`512` selection (emitting compact selected-block + open-tail indices), and sparse paged `24:2` (`head_dim = 256`) gated attention (decode and prefill).
5. **MoE kernels (`kernels/hip/moe/moe.hip`, `kernels/hip/moe/moe_mmq.hip`):**
   - Support `BF16` shared-expert gate vectors in `moe_shared_add`.
   - Extend vectorized `span8` selected-expert decode to `(used = 10, hidden = 2560, ffn = 640)` and `IQ3_XXS`/`IQ4_NL`/`IQ4_XS`/`Q2_0`.
   - Add 512-expert prefix-sum compact prefill binning (`counts[512] -> offsets[512] -> compact[rows * 10]`).
   - Relax `moe_mmq` K-alignment to `128` for `32`/`64`-block expert down types (`IQ4_NL`, `Q2_0`) and add `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, and `Q2_0` weight staging to Int8 WMMA.
6. **C ABI, Go bridge, and native tests (`kernels/hip/yuuka_hip.h`, `backend/hip/*`, `tests/hip/*`, `CMakeLists.txt`):**
   - Bump C ABI version, expose typed Go plan builders, and add isolated CTest suites for every new operator and dtype.

**Acceptance criteria (`AI` container):**
- Release CMake build (`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`) succeeds with zero new warnings.
- `ctest --test-dir build --output-on-failure` passes 100% of existing and new tests (covering `BF16`, `IQ4_NL`/`IQ4_XS`, `IQ3_XXS`, `Q2_0`, HC, `Sigmoid` GDN, PLE gate/dilated conv, QSA compression/top-`512`/sparse attention across `2,052` tokens, and `512`-expert `K = 640` MoE with `BF16` shared gate and prefix-sum compaction).

**Estimated scale:** ~`1,800–2,500` lines across `12–16` files.

---

### Phase 4: HIP single-token decode closed loop (`gfx1151`)

**Goal & requirements:**
- Execute full `qwen4exp` single-token decode end-to-end on `gfx1151` with tiered UMA memory placement (`~52 GiB` device backbone + `~27 GiB` host-mmap PLE staging), upfront memory admission check, HIP Graph replay compatibility, and full session snapshot/restore.

**Concrete change points & steps:**
1. **`engine/gpu/validate.go`, `engine/gpu/model.go`:**
   - Extend GPU validation with role-scoped dtype checks for `qwen4exp` and enforce `block_size % 4 == 0`.
   - Skip `hipMalloc` + upload for `per_layer_token_embd.weight` (retaining host mmap pointer), allocate fixed-address PLE staging buffer (`rows × 16 × 90 B`), allocate paged QSA Indexer key pools synchronized with main KV pools, and check total UMA budget against host availability before allocation.
2. **`engine/gpu/plan_qwen4exp.go` (new):**
   - Construct the single-token `qwen4exp` decode `hip.Plan` (embedding -> 4-stream replicate -> `blk.1` PLE -> 48 layers of HC + Sigmoid GDN / QSA + 10-slot MoE -> `output_hc_*` -> `Q6_K` LM head) without single-stream residual epilogue fusion.
3. **`engine/gpu/session.go`:**
   - Before each decode execution and HIP Graph replay, compute the 16 PLE hash row IDs on the host and async-stage the `1,440` compressed bytes into the fixed device staging buffer alongside `SetDynamic(token, position)`.
   - Extend `Snapshot`, `Restore`, and `Reset` for PLE (2 prior IDs + 9-step conv) and QSA open-tail indexer state.

**Acceptance criteria (`AI` container):**
- `go test -tags hip ./engine/gpu/...` passes: 4-layer tiny `qwen4exp` GPU decode matches CPU reference layer-by-layer (all 4 HC streams, PLE output, top-10 experts/weights, QSA block selections, and final logits), and HIP Graph replay matches non-graph execution bitwise.
- End-to-end real-model decode test on `/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` produces identical greedy token continuation (`>= 16` tokens) against `strix-llama.cpp`, with recorded startup peak RSS and device memory confirming `> 30 GiB` remaining UMA headroom.

**Estimated scale:** ~`600–850` lines across `4–5` files.

---

### Phase 5: HIP chunked prefill, long-context QSA, and CLI integration

**Goal & requirements:**
- Run arbitrary-length chunked prefill on `gfx1151` with Int8 WMMA across all 48 MoE layers, strip-bounded QSA scoring, `blk.47` final-row cropping, and `prefillAllLogits` multi-row support; complete `yuuka run` and `yuuka bench` support.

**Concrete change points & steps:**
1. **`engine/gpu/plan_qwen4exp.go`:**
   - Build multi-row `qwen4exp` prefill `hip.Plan`: multi-row HC, chunk PLE staging & rolling conv history update, dedicated GDN prepared scratch, strip-bounded QSA scoring & sparse paged attention, compact prefix-sum Int8 WMMA MoE, `blk.47` single-row cropping for `prefillLastLogit` (after writing full-chunk main KV and Indexer K), and multi-row `output_hc_*` for `prefillAllLogits`.
2. **`backend/hip/dispatch.go` & `bench/`:**
   - Sweep `512`-expert top-`10` (`hidden = 2560, ffn = 640`) assignment tile widths (`J = 16 / 32 / 64`) on `AI` via `yuuka_moe_sweep` and record the measured `qwen4exp` tile crossover table.
3. **`cmd/yuuka/main.go`:**
   - Wire `qwen4exp` into `yuuka run` and `yuuka bench` with default dual stop tokens (`248046`, `248044`).

**Acceptance criteria (`AI` container):**
- Consistency matrix on both 4-layer tiny model and real `GSQ-RCO-IQ3_S` model: identical prompt run via token-by-token decode vs. chunk sizes `1, 17, 128, 512, 1024` (covering chunk boundaries inside PLE n-grams, across `248044` reset tokens, across KV page boundaries, and crossing `2,052` visible tokens up to `8K`–`32K` context) matches QSA selected blocks, top-1 token, and greedy continuation.
- `blk.47` cropped prefill matches uncropped reference logits within `<= 1e-4` and reduces chunk TTFT measurably.
- `yuuka run` and `yuuka bench` complete cleanly on `GSQ-RCO-IQ3_S` on `AI`.

**Estimated scale:** ~`500–750` lines across `4–5` files.

---

### Phase 6: Serving integration, prefix caching, benchmarks, and full regression gate

**Goal & requirements:**
- Wire `qwen4exp` into `yuuka-server` with prefix caching, dual-track `CopyBlock`, and OpenAI SSE streaming; establish the official `gfx1151` benchmark report against `strix-llama.cpp` on the same GGUF; confirm zero regression across the repository.

**Concrete change points & steps:**
1. **`serving/` (`backend_qwen4exp.go`, `backend_hip.go`, tests) & `cmd/yuuka-server/main.go`:**
   - Expose CPU and HIP `serving.Backend` implementations for `qwen4exp`, copying both main KV blocks and completed QSA Indexer blocks in `CopyBlock` and persisting full session snapshots.
   - Support `qwen4exp` loading, chat rendering, and stop handling in `yuuka-server`.
2. **Documentation & benchmark record (`docs/benchmarks/qwen3.8_flash_next_iq3_s.md`, `docs/benchmarks.md`, `docs/README.md`, `docs/gguf.md`, `docs/kernels.md`):**
   - Record matched-input correctness gates, prefill/decode throughput (`128 / 512 / 2048 / 8192+`), serving prefix-increment TTFT, and peak memory on `AI` next to `strix-llama.cpp`.

**Acceptance criteria (`AI` container):**
- Prefix-cache hit, COW `CopyBlock`, and snapshot-restore tests (spanning KV page boundaries and mid-4-token QSA tail blocks) produce identical next-token logits to cold prefill.
- `yuuka-server` SSE streaming, request cancellation, and leak checks pass (`go test -race -tags hip ./...`).
- Matched benchmark report published with full SHA-256, ROCm/kernel metadata, and reproduction commands.
- Full `qwen35` and `qwen35moe` regression suites (`ctest` + `go test -tags hip ./...`) pass with no weakened tolerances.

**Estimated scale:** ~`350–500` lines across `5–6` files.

---

## 3. Summary table

| Phase | Core deliverable | Main risk retired | Est. net lines |
| --- | --- | --- | ---: |
| **1** | New dtypes (`BF16`, `IQ4_NL/XS`, `IQ3_XXS`, `Q2_0`), `qwen4exp` loader, `inspect` | Format/layout or block-decode mismatches on real shards | 750–1,050 |
| **2** | Stateless CPU primitives, `qwen4exp` CPU oracle, 4-layer synthetic fixture | HC / PLE / `Sigmoid` GDN / QSA `2052`-boundary math errors before writing GPU kernels | 1,200–1,600 |
| **3** | HIP quantization decoders + HC / PLE / QSA / `K=640` MoE kernels + CTest | Device numerical drift, LDS/alignment bugs, and ABI contract issues | 1,800–2,500 |
| **4** | HIP single-token decode closed loop + tiered UMA residency + HIP Graph | Real `79 GiB` memory fit, PLE staging latency, and layer-by-layer GPU/CPU parity | 600–850 |
| **5** | HIP chunked prefill + strip QSA + `512`-expert `kTileJ` calibration + CLI | Cross-chunk state bugs, long-context OOM, and prefill throughput cliffs | 500–750 |
| **6** | `yuuka-server` + dual-track prefix cache + matched `gfx1151` benchmark report | COW prefix corruption, concurrency leaks, and `qwen35`/`qwen35moe` regressions | 350–500 |
| **Total** | End-to-end text `qwen4exp` on `gfx1151` (`GSQ-RCO-IQ3_S`) | — | **~4,600–6,400** |
