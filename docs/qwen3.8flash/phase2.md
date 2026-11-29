# Phase 2: Stateless CPU primitives, `qwen4exp` CPU reference oracle, and 4-layer fixture

Implementation handoff specification for **Phase 2** of [roadmap.md](roadmap.md) under the architecture in [design.md](design.md). This document is self-contained for an implementation agent starting on branch `model/qwen3.8flash-next` after Phase 1 (`68e8f02`).

---

## 1. Objective, scope, and strict guardrails

**Objective:** Build the complete, numerically verified CPU reference execution path for `Qwen3.8-Flash-Next` (`qwen4exp`), refactor shared Gated DeltaNet and MoE CPU math into stateless sub-layer primitives without altering `qwen35`/`qwen35moe` outputs, validate all architectural boundaries (including 4-stream HC, PLE `248044` reset, `Sigmoid` GDN, and QSA `2052`-token eviction) on a 4-layer synthetic fixture, and align CPU first-step logits on the real `79 GiB` `GSQ-RCO-IQ3_S` shards against `~/strix-llama.cpp` on the `AI` container.

**In scope:**
1. **`backend/cpu/` (new package, reserved in `AGENTS.md` §7):** extract stateless CPU building blocks shared by `model/qwen35` and `model/qwen4exp`: RMSNorm, head RMSNorm, L2 norm, RoPE, parameterized GDN recurrence + gated RMSNorm (`GateSiLU` vs `GateSigmoid`), and stateless MoE forward (router, deterministic top-k, routed experts, sigmoid-gated shared expert).
2. **`model/qwen35/`:** delegate GDN and MoE sub-layer math to `backend/cpu/` while preserving single-stream `RMSNorm` + residual wiring and bitwise identical behavior on all existing tests.
3. **`model/qwen4exp/`:** implement paged dual-track `KVPool` (main KV + QSA compressed indexer keys), `State` with fixed-size binary `Snapshot`/`Restore` and `CopyBlock`, 4-stream HC (`hc.go`), PLE (`ple.go`), QSA (`qsa.go`), and full decoder forward (`forward.go`).
4. **`tokenizer/chat.go`, `engine/engine.go`, `cmd/yuuka/main.go`:** support `qwen4exp` chat rendering (`preserve_thinking` and `reasoning_effort`), `engine.Runtime` / `SpeculativeRuntime` over `qwen4exp`, and CPU-only `yuuka run` / `yuuka bench` with dual stop IDs (`248046`, `248044`).
5. **`tests/fixture/qwen4exp.go` and unit/real-model tests:** add a deterministic 4-layer `qwen4exp` GGUF fixture (`3 GDN + 1 QSA + blk.1 PLE`, covering all `GSQ-RCO` dtypes) plus unit tests and an opt-in `YUUKA_TEST_QWEN4_MODEL` real-model CPU alignment test.

**Explicit non-goals (DO NOT do in Phase 2):**
- **DO NOT** touch `kernels/hip/`, `backend/hip/`, `engine/gpu/`, `serving/`, or `cmd/yuuka-server/`.
- **DO NOT** add `BF16`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, or `IQ3_XXS` to `DType.HIPSupported()` or `DType.HIPMoESupported()`.
- **DO NOT** enable `--backend hip` for `qwen4exp` in `cmd/yuuka/main.go`; `--backend hip` must still fail explicitly with an unsupported-backend error until Phase 4.
- **DO NOT** copy `per_layer_token_embd.weight` out of mmap; PLE lookups must read only the 16 matched `90`-byte rows per token via `tensor.DequantizeRow`.
- **DO NOT** link or mention `docs/qwen3.8flash/` in `docs/README.md` or any other document under `docs/` (`docs/qwen3.8flash/` is local-only and excluded from upstream PRs).
- **DO NOT** commit non-English comments, test messages, or commit messages (`AGENTS.md` §13).

---

## 2. Part A — Shared stateless CPU primitives (`backend/cpu/`)

Create package `backend/cpu` (`github.com/yuuka-ai/yuuka/backend/cpu`, importing only standard library + `tensor`, never `gguf` or `backend/hip`) so `model/qwen35` and `model/qwen4exp` share core math without import cycles:

1. **Elementwise, norm, and RoPE primitives:**
   - `RMSNorm(dst, src, weight []float32, eps float32)` and `RMSNormInPlace(x, weight []float32, eps float32)` (FP64 square-sum reduction, standard `x * rsqrt(mean + eps) * w` — GGUF already folds `1 + w`).
   - `L2NormHead(x []float32, eps, extra float32)` (FP64 square-sum, `extra / sqrt(sum + eps)`).
   - `ApplyRoPE(vec []float32, heads, stride, headDim, rotDim, pos int, base float64)` (split-half `(i, i + rotDim/2)` text-only RoPE matching `model/qwen35/forward.go`).
   - `SoftmaxInPlace(x []float32)`, `Dot(a, b []float32) float32`, `AddInPlace(dst, src []float32)`, `Sigmoid(x float32) float32`, `SiLU(x float32) float32`, `Softplus(x float32) float32`.
2. **Parameterized Gated DeltaNet (`gdn.go`):**
   - `type GateActivation uint8` with `GateSiLU` and `GateSigmoid`.
   - `GDNPerTokenScan(state, sk, d, conv, alpha, beta, out []float32, rows, groups, rank, stateSize, convDim int)`: exact per-token recurrence (`kh = h % groups`, matching `model/qwen35/recurrent.go`).
   - `GDNChunkedScan(...)` and `GDNScratch`: move chunkwise WY scan alongside `GDNPerTokenScan` so `model/qwen35/recurrent_test.go` keeps passing.
   - `GDNNormGate(out, z, norm []float32, rows, rank, stateSize int, eps float32, gate GateActivation)`: per-head `RMSNormInPlace` followed by `SiLU(z)` when `gate == GateSiLU` or `Sigmoid(z)` when `gate == GateSigmoid`.
   - `GDNStep(dst, normIn []float32, w GDNWeights, st *GDNState, sc *GDNScratchStep, cfg GDNConfig) error`: stateless single-token GDN sub-layer that reads prepared `normIn`, computes `qkv`/`z`/`beta`/`alpha` (`beta = Sigmoid(beta)`, `alpha = Softplus(alpha + dt) * A`), runs causal `conv1d` + `SiLU`, applies head `L2NormHead` (`q` with `1 / sqrt(stateSize)`, `k` with `1`), updates `st.Conv` and `st.S` via `GDNPerTokenScan` (`kh = h % groups`), applies `GDNNormGate` with `cfg.Gate`, projects `ssm_out` into `dst`, and does **not** touch any residual stream.
3. **Stateless MoE (`moe.go`):**
   - `SelectExperts(logits []float32, ids []int32, weights []float32)`: deterministic top-k (tie-break: lower expert index wins) + max-shifted softmax renormalization over the selected slots.
   - `ExpertSlice(matrix tensor.Matrix, expert, rows int) (tensor.Matrix, error)`: zero-copy contiguous slice for one expert from rank-3 packed storage.
   - `MoEStep(dst, normIn []float32, w MoEWeights, sc *MoEScratch, cfg MoEConfig) error`: stateless single-token MoE sub-layer that reads prepared `normIn`, routes top-k experts (`silu(gate) * up -> down`, weighted sum into `dst`), runs the shared expert (`silu(shGate) * shUp -> shDown`), scales by `sigmoid(dot(SharedGate, normIn))`, adds into `dst`, and does **not** run `PostNorm` or add into a residual stream.

Refactor `model/qwen35/forward.go` and `model/qwen35/recurrent.go` to call `backend/cpu` (`GateSiLU` for GDN; `rmsNorm` before and `addInPlace` after `GDNStep`/`MoEStep`). Keep thin package-local wrappers in `model/qwen35` (or update `model/qwen35/*_test.go` to call `backend/cpu`) so existing `recurrent_test.go` and `moe_test.go` compile cleanly, and verify all existing `model/qwen35` tests remain bitwise identical.

---

## 3. Part B — `model/qwen4exp/` CPU reference forward pass

### 3.1 Exact mathematical contracts (verified against `qwen4exp` reference)

1. **Embedding initialization (`forward.go`):**
   - Decode row `token` of `m.Embedding` (`[HiddenSize]` floats) via `tensor.DequantizeRow`.
   - Replicate identically into all `HC` streams (`resHC[s*H : (s+1)*H] = emb` for `s = 0..HC-1`, total width `hcWidth = HC * H`). Do **not** divide by `HC`.
2. **Per-layer order (`il = 0..BlockCount-1`):**
   1. If `layer.PLE != nil` (`blk.1`): `resHC = applyPLE(resHC, token, ...)` **before** `AttnHC`.
   2. `subIn, inject = hcMix(resHC, layer.AttnHC)` -> `subOut = GDN(subIn)` (if `Recurrent != nil`, with `cpu.GateSigmoid`) or `QSA(subIn)` (if `QSA != nil`) -> `hcCombine(resHC, subOut, inject)`.
   3. `subIn, inject = hcMix(resHC, layer.FFNHC)` -> `subOut = MoE(subIn)` -> `hcCombine(resHC, subOut, inject)`.
   4. After all layers: `finalHidden = hcMixReadOnly(resHC, m.OutputHC)` (no `Inject`, no writeback) -> if `wantLogits`, `m.Output.MatVec(logits, finalHidden)`.
3. **Hyper-Connections (`hc.go`):**
   - **Grouped RMSNorm:** for each stream `s = 0..HC-1`, `xn[s*H:(s+1)*H] = RMSNorm(resHC[s*H:(s+1)*H], hc.Norm[s*H:(s+1)*H], eps)`.
   - **Write gate logits (when `inject` is present):** `inject = hc.Inject.MatVec(xn)` (`[HC]`).
   - **Read gate:** `lo = hc.Down.MatVec(xn)` (`[LR]`); `lo[i] = SiLU(lo[i] / float32(HC))`; `gate = hc.Up.MatVec(lo)` (`[hcWidth]`).
   - **Read mix:** for each `d = 0..H-1`, `subIn[d] = (1 / float32(HC)) * sum_{s=0..HC-1} (xn[s*H+d] * Sigmoid(gate[s*H+d]))`.
   - **Write combine:** for each `s = 0..HC-1`, `w_s = 2.0 * Sigmoid(inject[s] / float32(HC))`; for each `d = 0..H-1`, `resHC[s*H+d] += w_s * subOut[d]`.
4. **Per-Layer Embedding (`ple.go`):**
   - **N-gram context window (before updating `prevTokens`):**
     - `eos := int32(cfg.PLE.EOSTokenID)` (`248044`), `nGram := int(cfg.PLE.NGramSize)` (`3`), `nPrev := nGram - 1` (`2`).
     - `ctx[0] = token` (**never cut by itself**, even if `token == eos`).
     - `cut := false`; for `s := 1; s < nGram; s++`: read predecessor `t` at `s` steps back (`prevTokens[nPrev-s]`, where `prevTokens` is oldest-first and initialized to `-1`); if `cut || t < 0 || t == eos`, set `cut = true` and `ctx[s] = eos`, else `ctx[s] = t`.
     - After computing hashes, shift `prevTokens` left by 1 and set `prevTokens[nPrev-1] = token`.
   - **64-bit unsigned hash & row gather:**
     - For `n := 2; n <= nGram; n++`:
       - `mixed := uint64(ctx[0]) * mult[0]`
       - For `j := 1; j < n; j++`: `mixed ^= uint64(ctx[j]) * mult[j]`
       - For `g := 0; g < headsPerNGram; g++`: `h := (n-2)*headsPerNGram + g`; `row := (mixed % headVocab[h]) + headOffset[h]`; decode `m.PLETable` row `row` (`headDim` floats) into `pleEmb[h*headDim : (h+1)*headDim]`.
   - **Signed-sqrt sigmoid gating:**
     - `key = ple.Key.MatVec(pleEmb)` (`[hcWidth]`), `val = ple.Value.MatVec(pleEmb)` (`[H]`).
     - Apply per-stream `RMSNorm` (`ple.NormKey` to `key`, `ple.NormQuery` to `resHC`).
     - For each stream `s = 0..HC-1`:
       - `dotVal := Dot(key[s*H:(s+1)*H], query[s*H:(s+1)*H]) / float32(math.Sqrt(float64(H)))`
       - `mag := float32(math.Sqrt(math.Max(math.Abs(float64(dotVal)), 1e-6)))`
       - `sign := float32(0)` (`+1` if `dotVal > 0`, `-1` if `dotVal < 0`)
       - `gateS := Sigmoid(sign * mag)`
       - For `d = 0..H-1`: `gated[s*H+d] = gateS * val[d]` (shared `val` broadcast across streams).
   - **Conv norm, dilated causal conv1d, SiLU, and skip connection:**
     - `normGated` = per-stream `RMSNorm(gated, ple.NormConv, eps)`.
     - Dilated causal depthwise conv (`kern = cfg.PLE.ConvKernel`, `dil = cfg.PLE.NGramSize`, `histLen = (kern - 1) * dil`, i.e., `9` positions stored oldest-first `[0..histLen-1]` in `pleState.convHist` of shape `[histLen][hcWidth]`):
       - For each channel `c = 0..hcWidth-1`:
         - Tap `k = 0..kern-2` reads `histPos = histLen - (kern - 1 - k) * dil` (`0, 3, 6` for `kern=4, dil=3`): `sum += ple.Conv[c*kern + k] * convHist[histPos*hcWidth + c]`.
         - Tap `k = kern-1` reads current input: `sum += ple.Conv[c*kern + (kern-1)] * normGated[c]`.
         - `convOut[c] = SiLU(sum)`.
       - Shift `convHist` left by 1 position (`[0..histLen-2] <- [1..histLen-1]`) and store `normGated` into slot `histLen - 1`.
     - **Final residual update (with skip connection):** for every `i = 0..hcWidth-1`, `resHC[i] += gated[i] + convOut[i]`.
     - *Check conv weight layout:* `ple_conv1d.weight` has GGUF shape `[kern, hcWidth]` (contiguous `kern` floats per channel `c`, identical to `ssm_conv1d.weight` `[4, convDim]` in `model/qwen35/forward.go:255`).
5. **Qwen Sparse Attention (`qsa.go`):**
   - Let `r = int(cfg.CompressRatios[layerIdx])` (`4`), `pos = st.Pos`, `visible = pos + 1`, `maxBlocks = int(cfg.IndexerTopK) / r` (`512`).
   - **Indexer K update & block compression:**
     - `kRaw = qsa.IndexerK.MatVec(subIn)` (`[idxDim]`).
     - If `pos % r == 0`, start a fresh open tail (`tailLen = 0`). Append `kRaw` to `qsaState.tailRawK[tailLen]` and increment `tailLen`.
     - When `tailLen == r` (i.e. `visible % r == 0`, completing block `blkID = pos / r` covering `[pos - r + 1 .. pos]`):
       - Compute elementwise mean across the `r` raw keys in `tailRawK[0..r-1]`.
       - Apply `RMSNormInPlace(pooled, qsa.IndexerKNorm, eps)`.
       - Apply `ApplyRoPE(pooled, 1, idxDim, idxDim, ropeDim, blkID*r, ropeBase)` (**block-start position `blkID * r`**, `ropeDim = 64`).
       - Write `pooled` into the paged `KVPool` indexer cache at `(layerIdx, table, blkID)`.
       - Reset `tailLen = 0`.
   - **Indexer Q & block selection:**
     - `qIdx = qsa.IndexerQ.MatVec(subIn)` (`[idxHeads * idxDim]`).
     - Apply per-head `RMSNormInPlace` (`qsa.IndexerQNorm`) and `ApplyRoPE(qIdx, idxHeads, idxDim, idxDim, ropeDim, pos, ropeBase)`.
     - `fullBlocks := visible / r`, `openTail := visible % r`.
     - If `fullBlocks <= maxBlocks`: all `0..fullBlocks-1` complete blocks are selected (`selectedBlocks = [0, 1, ..., fullBlocks-1]`).
     - If `fullBlocks > maxBlocks` (first occurs at `visible = 2052`, i.e., `pos = 2051` where `fullBlocks = 513`):
       - For each `b = 0..fullBlocks-1`: read compressed key `kBlk` from `KVPool`, compute `score[b] = sum_{h=0..idxHeads-1} max(0, Dot(qIdx[h*idxDim:(h+1)*idxDim], kBlk))`.
       - Select top `maxBlocks` blocks by highest `score[b]`, breaking ties deterministically in favor of **lower block index `b`**.
       - Sort the selected block indices ascending so logical positions `[b*r .. b*r+r-1]` followed by open tail `[fullBlocks*r .. pos]` are strictly ascending and deterministic.
     - Optional trace hook reports `(layerIdx, pos, selectedBlocks, tailPositions)` for exact boundary assertions in tests.
   - **Main `24:2` GQA (`headDim = 256`, `scale = 1 / sqrt(headDim)`):**
     - `Q` (`[heads * 2 * headDim]`), `K` (`[kvHeads * headDim]`), `V` (`[kvHeads * headDim]`).
     - Per-head `RMSNorm` (`QNorm` on Q half `q[h*2*D : h*2*D+D]`, `KNorm` on K) + `ApplyRoPE` (`ropeDim = 64`, `pos`).
     - Write `(K, V)` into paged `KVPool` at `(layerIdx, table, pos)`.
     - For each Q head `h`, attend **only** over the selected logical positions (the `len(selectedBlocks)*r + openTail` positions), softmax over those scores, accumulate `V`, multiply by `Sigmoid(gate)` (`q[h*2*D+D : h*2*D+2*D]`), and project through `qsa.O.MatVec(subOut, attn)`.

### 3.2 Dual-track paged `KVPool` and fixed-size `Snapshot` (`kv_pool.go`, `state.go`)

- **`KVPool`:**
  - Validate `blockSize > 0` and `blockSize % ratio == 0` for every non-zero QSA `ratio` (default `blockSize = 16` gives `4` compressed indexer blocks per KV page; note when `capacity < 16` in `NewState`, choose `blockSize` as a multiple of `lcm(ratios)`—e.g. round up to multiple of `4`, never set `blockSize` to a non-multiple of `4`!).
  - Supports `KVFormat` (`KVF32`, `KVF16` default, `KVQ8_0` — can reuse `qwen35.KVFormat` or a shared/parallel `KVFormat` type; prefer keeping `model/qwen4exp` independent of `model/qwen35` by either placing `KVFormat` in `memory/` or defining `qwen4exp.KVFormat` with the exact same `F32`/`F16`/`Q8_0` encoding).
  - Stores main `k[layer]`, `v[layer]` (`blocks * blockSize * kvRowBytes`) AND compressed indexer keys `idxK[layer]` (`blocks * (blockSize / ratio) * idxRowBytes`, encoded in the pool's `KVFormat` or FP32/FP16 matching `KVFormat` — store `idxK` in `F32` when `format == KVF32`, `F16` when `format == KVF16` or `KVQ8_0` so indexer scores stay clean).
  - `CopyBlock(dst, src)` and `ClearBlock(id)` copy/clear **both** main `k`/`v` and `idxK` for every QSA layer.
- **Versioned fixed-size `Snapshot()` / `Restore(data []byte)` (contract shared with Phase 4 GPU):**
  - Header: 4-byte magic `"YQ4S"` + `uint32(1)` version (little-endian).
  - Then for each layer `i = 0..BlockCount-1` in ascending order:
    - If `layer.PLE != nil`: `prevTokens` (`(ngram - 1)` × `int32` LE), then `convHist` (`(convKernel - 1) * ngram * hcWidth` × `float32` LE).
    - If `layer.Recurrent != nil`: `rec.conv` (`float32` LE), then `rec.s` (`float32` LE).
    - If `layer.QSA != nil`: `tailLen` (`uint32` LE, validated `<= ratio - 1`), then `tailRawK` (`(ratio - 1) * idxDim` × `float32` LE, unused slots zeroed).
  - `Restore` validates magic, version, exact byte length, and `tailLen` bounds **before** mutating any state.

---

## 4. Part C — Tokenizer chat template, `engine`, and `cmd/yuuka` CPU wiring

1. **`tokenizer/chat.go`:**
   - Detect `qwen4exp`-style templates via `strings.Contains(t.template, "preserve_thinking")` (and `strings.Contains(t.template, "reasoning_effort")`). Existing `qwen35` templates do not contain these markers and stay 100% unchanged.
   - When `preserve_thinking` is present:
     - Every assistant message (including turns before `lastUser`) emits `<|im_start|>assistant\n<think>\n<reasoning>\n</think>\n\n<content><|im_end|>\n`.
   - When `reasoning_effort` is present and `opts.EnableThinking` is true:
     - Prepend the default `xhigh` reasoning instruction (`"Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."`) to the `<|im_start|>system\n...<|im_end|>\n` block (separated by `\n\n` before user system text when a system message is present, or emitted as a standalone system block when no system message is provided). When `opts.EnableThinking` is false, do not emit reasoning instructions.
2. **`engine/engine.go`:**
   - Add `NewQwen4Exp(model *qwen4exp.Model, tok *tokenizer.Tokenizer, capacity int, sampler *Sampler) (*Engine, error)` and `NewQwen4ExpWithKVFormat(...)`, backed by a `qwen4CPURuntime` implementing both `Runtime` and `SpeculativeRuntime`.
3. **`cmd/yuuka/main.go`:**
   - Enable `yuuka run --backend cpu` and `yuuka bench --backend cpu` for `qwen4exp`, automatically adding `int32(l.qwen4.Config.PLE.EOSTokenID)` (`248044`) to `GenerateOptions.StopTokens` (in addition to tokenizer EOS `248046`) when `!ignoreEOS`.
   - Keep `--backend hip` returning an explicit unsupported-backend error for `qwen4exp` (Phase 4 adds HIP execution).

---

## 5. Part D — 4-layer synthetic fixture & verification tests (`AI` container)

### 5.1 4-layer synthetic fixture (`tests/fixture/qwen4exp.go`)

Keep `WriteTinyQwen4Exp` working for existing Phase 1 tests, and add `WriteTinyQwen4Exp4Layer(path string, opts ...)` (4 layers: `blk.0, blk.1, blk.2` GDN + `blk.3` QSA with `full_attention_interval = 4`, `compress_ratios = [0, 0, 0, 4]`, `ple.layers = [1]`, `hc = 4`, `context_length >= 4096` so `2052`-token QSA tests run directly on it!) with deterministic non-zero weights covering `BF16`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ2_S`, `IQ3_S`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, and `F32`.

### 5.2 Acceptance criteria (all executed on the `AI` container)

1. **Formatting, static analysis, and race detector:**
   - `gofmt -l ./backend/cpu ./model/qwen35 ./model/qwen4exp ./tokenizer ./engine ./cmd/yuuka ./tests/fixture` is empty.
   - `go vet ./...` passes.
   - `go test -race ./...` passes with **zero regression** on `model/qwen35`, `tokenizer`, `engine`, `serving`, and `cmd/yuuka`.
2. **4-layer synthetic correctness matrix (`model/qwen4exp/*_test.go`):**
   - **HC test:** verifies 4-stream independent norms, low-rank read gate + stream average, 4-scalar writeback `2 * sigmoid(inject / 4)`, and read-only `output_hc`.
   - **PLE test:** verifies (a) `248044` reset cutting predecessors `s >= 1` while leaving `ctx[0] == 248044` intact, (b) signed-sqrt sigmoid gate + `ple_norm_conv` + `SiLU(dilated_conv)` + `gated` skip connection, and (c) bitwise identity when splitting chunks across n-gram and `dilation = 3` boundaries.
   - **GDN test:** verifies `Sigmoid` output gate differs from `SiLU` and checks `16:48` (or multi-head `groups < rank`) head mapping (`head % groups`).
   - **QSA boundary test (mandatory):** runs up to `2053` visible tokens on a small-width `qwen4exp` test config (`indexer.top_k = 2048`, `ratio = 4`, or a dedicated QSA test with `indexer.top_k = 2048, ratio = 4`) and explicitly inspects selected block IDs, open tail positions, and logits at visible lengths **`2047, 2048, 2049, 2051, 2052, 2053`**—asserting `0` evictions for `<= 2051` and exact top-`512` eviction of `1` block starting at `2052` (and verifying that reordering `mean` vs `k_norm` vs `RoPE` changes the ranking).
   - **State & paging test:** proves bitwise identical next-token logits across uninterrupted `Step`, chunked `Prefill`, `Snapshot`/`Restore` (at both KV page boundaries and mid-4-token QSA tail positions), and `CopyBlock`.
   - **Chat template test (`tokenizer/chat_test.go`):** verifies `qwen4exp` multi-turn rendering with `EnableThinking = true/false`, historical thinking retention, and `qwen35` backward compatibility.
3. **Real-model CPU alignment check on `AI` (`YUUKA_TEST_QWEN4_MODEL`):**
   - Add an opt-in test gated by `YUUKA_TEST_QWEN4_MODEL` (skipped cleanly when unset) that runs CPU `Forward` on `/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` on a short fixed token prompt (e.g., 2–4 tokens including token boundaries that trigger PLE bigram/trigram hashes) and compares top-1 token and first-step logits against `~/strix-llama.cpp` on the same GGUF and exact same raw token IDs (`--no-bos`, matched KV format). On `AI`, `~/strix-llama.cpp/build/bin/` provides `libllama.so`, `llama-eval-callback`, and `llama-completion` for extracting reference logits.
   - Record the observed max absolute logit delta and matched top-1 token in the test log / commit summary.
4. **Commit hygiene:**
   - Split cleanly into English Conventional Commits (e.g., `refactor(cpu): extract stateless GDN and MoE primitives`, `feat(qwen4exp): implement CPU reference forward pass and dual-track state`, `feat(tokenizer): support qwen4exp chat rendering and reasoning instructions`, `feat(cli): enable CPU execution for qwen4exp`).
