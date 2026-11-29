# Phase 4 Handoff: HIP Single-Token Decode Closed Loop (`gfx1151`)

## 1. Purpose and Starting State

Phases 1–3 are complete and accepted on the `gfx1151` `AI` container:

- **Phase 1 (`87ba54e`..`68e8f02`):** `BF16`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS` CPU decoders, `model/qwen4exp` loader, `yuuka inspect`.
- **Phase 2 (`a77e325`..`462948c`):** `model/qwen4exp` CPU reference forward pass (`4`-stream HC, `blk.1` PLE, `Sigmoid` GDN, QSA with dual-track paged cache and `YQ4S` v1 snapshots), aligned on the real `79 GiB` `GSQ-RCO-IQ3_S` shards against `/home/kurfuerst/strix-llama.cpp` (`top-1 220/220`, FP32 max logit delta `2.83e-4`, max layer relative RMS `4.25e-5` across all 48 layers).
- **Phase 3 (`d82d9f5`..`844757d`):** `YUUKA_HIP_ABI_VERSION 15`, HIP quantization decoders, `Sigmoid` GDN across all 4 kernel sites, `hc.hip` (ops `53–57`), `ple.hip` (ops `58–60`), `qsa.hip` (ops `61–63`), `512`-expert `K=640` MoE extensions, Go `backend/hip` bindings, and `16/16` native CTests passing on `AI`.

**Phase 4 goal:** Execute full `qwen4exp` single-token decode end-to-end on `gfx1151` in `engine/gpu/` with tiered UMA memory placement (`~52 GiB` device backbone + `~27 GiB` host-mmap PLE staging), upfront UMA memory admission checking, dual-track paged KV + Indexer pools (`CopyBlock`), HIP Graph replay compatibility, `YQ4S` v1 snapshot/restore, layer-by-layer 4-stream CPU/GPU parity on the 4-layer fixture, and real `79 GiB` model greedy continuation parity (`>= 16` tokens) against `/home/kurfuerst/strix-llama.cpp`.

Read [design.md](design.md) and [AGENTS.md](../../AGENTS.md) before editing code.

---

## 2. Hard Guardrails and Scope Boundaries

1. **Keep `qwen35`'s GPU paths untouched.** Do NOT add `qwen4exp` conditional branches into `engine/gpu/model.go`, `engine/gpu/plan.go`, `engine/gpu/session.go`, or `engine/gpu/runtime.go`. Isolate `qwen4exp` into dedicated `engine/gpu/qwen4_*.go` and `engine/gpu/plan_qwen4exp.go` files inside package `gpu` (sharing only small pure helpers such as `validateMatrix`/`validateMoEMatrix` if clean).
2. **Do NOT implement multi-row chunked prefill, CLI `run`/`bench` HIP wiring, or `yuuka-server` integration yet.** Those belong to Phases 5–6. In Phase 4, `Qwen4Runtime.Forward(tokens)` steps token-by-token through the single-token decode plan (passing `runTail = (i == len(tokens)-1)` so the output HC + `Q6_K` LM head runs only on the last token).
3. **Never upload `per_layer_token_embd.weight` (`27 GiB`) to device memory.** Keep it exclusively on the host GGUF `mmap` and stage only the matched `16` packed rows (`1,440` bytes per token in `IQ4_NL`) into a fixed-address device staging buffer before each decode step and HIP Graph replay.
4. **Keep quantized weights quantized.** Upload all 2D/3D backbone weight matrices plus `ple_conv1d.weight` (`F16`/`F32`) and `ffn_gate_inp_shexp.weight` (`BF16`/`F32`) in their raw packed GGUF bytes. Only 1D FP32 norm/conv/dt/a parameter vectors (`< 5 MiB` total) are uploaded as FP32 (from the already-decoded `[]float32` fields of `*qwen4exp.Model`, so `F16`/`BF16` 1D norm vectors in any GGUF still work seamlessly).
5. **Keep `docs/qwen3.8flash/` strictly local-only.** Never mention or link `docs/qwen3.8flash/` in `docs/README.md` or any other file outside `docs/qwen3.8flash/`.
6. **English-only repository policy (`AGENTS.md` §12–§13).** All code comments, identifiers, error messages, docs, and Conventional Commit messages must be in English (`0` CJK characters).
7. **All GPU tests run on the `AI` container (`gfx1151`).** Never declare Phase 4 complete without passing all synthetic GPU tests AND the real `79 GiB` `GSQ-RCO-IQ3_S` decode test on `AI`.

---

## 3. Concrete Change Points and Technical Design

### 3.1 Export PLE Hash Helper (`model/qwen4exp/ple.go`)

Export the existing host n-gram hash helper on `*PLEConfig` so CPU and GPU share one single source of truth for bigram/trigram hashing and the `248044` cut rule (`ctx[0]` uncut):

```go
// HashRows writes the PLE table row indices for token given the preceding
// NGramSize-1 token IDs (oldest to newest, -1 before sequence start).
// dst must have length HeadCount.
func (p *PLEConfig) HashRows(dst []uint64, token int32, prev []int32)
```

Update `applyPLE` in `model/qwen4exp/ple.go` to call `c.PLE.HashRows(p.rows, token, history.prev)`. Keep CPU behavior bitwise unchanged.

---

### 3.2 Role-Scoped Validation (`engine/gpu/qwen4_validate.go`)

Implement `validateQwen4ModelSupport(reader *gguf.Reader, model *qwen4exp.Model, blockSize int) error` called before any device allocation:

1. Reject `nil` reader/model/config or `blockSize <= 0`.
2. **Block-size paging invariant:** For every non-zero `ratio` in `model.Config.CompressRatios`, require `blockSize % int(ratio) == 0` (fail explicitly otherwise).
3. **Dense / lookup matrices (`validateMatrix` -> `DType.HIPSupported()`):**
   - `token_embd.weight`, `output.weight` (when untied), `output_hc_{down,up}.weight`
   - Per layer: `hc_attn_{down,up,inject}.weight`, `hc_ffn_{down,up,inject}.weight`, `ple_{key,value}.weight` (on PLE layers), `attn_{qkv,gate}.weight` / `ssm_{out,alpha,beta}.weight` (on GDN layers), `attn_{q,k,v,output}.weight` / `indexer.{q,k}_proj.weight` (on QSA layers), `ffn_gate_inp.weight`, `ffn_{gate,up,down}_shexp.weight`.
4. **Routed expert matrices (`validateMoEMatrix` -> `DType.HIPMoESupported()`):**
   - Per layer: `ffn_{gate,up,down}_exps.weight` (admits `IQ3_XXS`, `Q2_0`, `IQ2_XXS`, `IQ2_S`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, etc., while dense matrices above continue rejecting expert-only types).
5. **Specialized dtypes:**
   - `per_layer_token_embd.weight`: `DType` must be one of `IQ4NL`, `BF16`, `F16`, `F32` (matching `YUUKA_OP_PLE_DEQUANT`), and `RowBytes(PLE.HeadDim)` must succeed.
   - `blk.<i>.ple_conv1d.weight` (on-disk GGUF tensor): `DType` must be `F16` or `F32` (matching `YUUKA_OP_PLE_CONV_ADD`).
   - `blk.<i>.ffn_gate_inp_shexp.weight` (on-disk GGUF tensor): `DType` must be `BF16` or `F32` (matching `YUUKA_OP_MOE_SHARED_ADD`).
6. **MoE router decode limit:** Require `ExpertCount <= 1024 && ExpertUsedCount <= 32` (matching `AddMoERouteSelected`; `qwen4exp` uses `512` / `10`).

---

### 3.3 Tiered UMA Model Residency and Admission Check (`engine/gpu/qwen4_model.go`)

Define `Qwen4Model`, `Qwen4MemoryUsage`, and `OpenQwen4(reader *gguf.Reader, model *qwen4exp.Model, opts Options) (*Qwen4Model, error)`:

1. **KV and Indexer storage formats:**
   - Main KV pool format `kvType`: `DefaultKVType` (`F16`) when `!opts.KVTypeSet`, else `opts.KVType` (`F32`, `F16`, or `Q8_0`).
   - Indexer pool format `idxType`: `tensor.F16` by default, or `tensor.F32` when `kvType == tensor.F32` (mirroring `model/qwen4exp/kv_pool.go:31-34`, so `F32` reference tests avoid F16 indexer rounding).
2. **Upfront UMA memory admission check (before any `hipMalloc`):**
   - Compute exact planned device bytes:
     - `BackboneDeviceBytes`: sum of all backbone device uploads (excluding `per_layer_token_embd.weight`; accounting for FP32 size of any 1D norm/conv/dt/a vectors uploaded as FP32).
     - `KVPoolBytes`: across all QSA layers, `2 * blocks * blockSize * kvRowBytes`.
     - `IndexerPoolBytes`: across all QSA layers, `blocks * (blockSize / ratio) * idxRowBytes`.
     - `ActivationBytes`: sum of decode activation & scratch buffers.
     - `TotalDeviceBytes = BackboneDeviceBytes + KVPoolBytes + IndexerPoolBytes + ActivationBytes`.
   - Record `PLEHostMmapBytes = uint64(len(model.PLETable.Data))` (stays host-mmap only).
   - Read `/proc/meminfo` `MemAvailable:` (in bytes) and `device.Info().TotalMemory`.
   - Reserve `reserve = min(uint64(2<<30), memAvailable/10)` bytes for OS/runtime overhead.
   - If `TotalDeviceBytes > device.Info().TotalMemory` or `TotalDeviceBytes+reserve > memAvailable`, return a clear error reporting the breakdown (`backbone`, `kv`, `indexer`, `act`, `total` vs `available` / `device_total`) **without** calling `hipMalloc`.
   - Export `func (m *Qwen4Model) MemoryUsage() Qwen4MemoryUsage` for diagnostics and acceptance assertions.
3. **Weight upload rules:**
   - Skip `per_layer_token_embd.weight` completely during device upload; store `m.pleTable = model.PLETable` and `m.pleRowBytes` on `Qwen4Model`.
   - Upload all packed 2D/3D matrices, `ple_conv1d.weight` (`F16`/`F32`), and `ffn_gate_inp_shexp.weight` (`BF16`/`F32`) from `reader.Tensor(name).Data()` with their native `info.DType`. Bound each transfer with a reusable 16 MiB host span. Matrices larger than that span use one temporary device span included in UMA admission and released after upload.
   - Upload 1D parameter vectors (`hc_*_norm.weight`, `output_hc_norm.weight`, `ple_norm_{key,query,conv}.weight`, `attn_{q,k}_norm.weight`, `indexer.{q,k}_norm.weight`, `ssm_{conv1d,norm}.weight`, `ssm_dt.bias`, `ssm_a`) from the decoded `[]float32` fields in `*qwen4exp.Model` (as `tensor.F32`).
   - Do not upload unreferenced tensors (e.g., ignore `per_layer_token_embd.weight` and any non-text tensors if present; validate required backbone tensors exist).
4. **Decode activation buffers (`qwen4Activations`):**
   - HC / residual (`hcWidth = HCCount * HiddenSize`): `residual`, `hcNorm`, `hcGate`, `hcLowRank` (`HCLowRank`), `hcInject` (`HCCount`), `subIn` (`HiddenSize`), `subOut` (`HiddenSize`).
   - PLE (allocated when `len(cfg.PLE.Layers) > 0`):
     - `pleStaged`: fixed-address device buffer of `uint64(cfg.PLE.HeadCount) * m.pleRowBytes` bytes (`16 * 90 = 1440` B on `GSQ-RCO-IQ3_S`).
     - `pleEmb` (`HiddenSize`), `pleKey` (`hcWidth`), `pleValue` (`HiddenSize`), `pleQuery` (`hcWidth`), `pleGated` (`hcWidth`), `pleNormConv` (`hcWidth`).
   - GDN (allocated when any layer has `CompressRatios[i] == 0`):
     - `qkv` (`convWidth`), `z` (`SSMInnerSize`), `beta` (`SSMTimeStepRank`), `alpha` (`SSMTimeStepRank`), `conv` (`convWidth`), `gdn` (`SSMInnerSize`), `gdnNorm` (`SSMInnerSize`).
   - QSA (allocated when any layer has `CompressRatios[i] > 0`):
     - `q` (`2 * queryWidth`), `k` (`kvWidth`), `v` (`kvWidth`), `attn` (`queryWidth`), `idxQ` (`indexerWidth`), `idxK` (`IndexerHeadDim`).
     - `idxSel`: `int32[maxBudget]` (`maxBudget = max(IndexerTopK / ratio)` across QSA layers).
     - `idxScores`: `float32[maxBlocks]` (`maxBlocks = max(capacity / ratio)` across QSA layers; at `64K` context `= 64 KiB`, at `256K` `= 256 KiB`).
     - `qsaSplit`: `float32[hip.QSADecodeSplits * HeadCount * (HeadDim + 2)]` (`198 KiB` for `24` heads, `head_dim = 256`; used for single-row split-key QSA decode).
   - MoE:
     - `moeLogits` (`ExpertCount`), `moeIDs` (`int32[ExpertUsedCount]`), `moeWeights` (`ExpertUsedCount`), `moeAct` (`ExpertUsedCount * ExpertFFNSize`), `moeOut` (`ExpertUsedCount * HiddenSize`), `sharedGate` (`SharedFFNSize`), `sharedUp` (`SharedFFNSize`), `sharedOut` (`HiddenSize`).
   - Output: `logits` (`VocabSize`).
5. **Dual-track paged pools & `CopyBlock`:**
   - Allocate `poolK[i]` (`blocks * blockSize * kvRow`), `poolV[i]` (`blocks * blockSize * kvRow`), and `poolIdx[i]` (`blocks * (blockSize / ratio) * idxRow`) for every QSA layer `i` (`CompressRatios[i] > 0`), zero-initialized via `Memset`.
   - `CopyBlock(dst, src int) error`: copies `poolK[i]`, `poolV[i]`, **and** `poolIdx[i]` (byte length `(blockSize / ratio) * idxRow`) for every QSA layer and synchronizes the stream.

---

### 3.4 Single-Token Decode Plan (`engine/gpu/plan_qwen4exp.go`)

Implement `func (m *Qwen4Model) buildDecodePlan(s *Qwen4Session, trace bool) (*hip.Plan, error)`.

**Important paging detail:** Compute `tableCapacity := uint32(s.tableBlocks * m.blockSize)` (guaranteed divisible by `m.blockSize` and every QSA `ratio`) and pass `tableCapacity` as `QSAPaging.Capacity` to `AddQSAIndexerWrite`, `AddQSASelect`, and `AddQSAAttention` (while `Qwen4Session` still enforces `s.position < s.capacity`).

**Decode matvec helper `addDecodeMatvec(plan, name, x, out, nIn, nOut)`:**
- Uses `hip.SelectDecodeGemvPath(w.dtype, nIn, nOut, false)` (unless `m.forceDecodeGemv` is set):
  - `hip.DecodeGemvStreaming` -> `plan.AddLMHeadAt(w.buf, 0, x, 0, out, 0, nIn, nOut, 1, w.dtype)` (which dispatches `gemv_row_kernel` when `nIn % 512 == 0` and `lm_head_kernel` when `nIn % 32 == 0` for `BF16`/`IQ4_NL`, e.g., `320` and `640`!).
  - Otherwise -> `plan.AddGemv(w.buf, x, out, nIn, nOut, w.dtype)`.
- **No residual epilogue fusion** on `qwen4exp`: every sub-layer writes into `act.subOut` and combines back into the 4 residual streams via `AddHCWriteCombineAt`.

**Exact op sequence per decode step:**

1. **Embedding + 4-stream replicate:**
   - `AddEmbedding(tokEmbd.buf, act.subIn, hidden, int64(tokRowBytes), tokEmbd.dtype)`
   - `AddHCReplicateAt(act.subIn, act.residual, 0, 0, hidden, streams, 1)`
2. **For each layer `i = 0 .. BlockCount-1` (`prefix = fmt.Sprintf("blk.%d.", i)`):**
   - **If `layer.PLE != nil`:**
     - `AddPLEDequantAt(act.pleStaged, act.pleEmb, 0, 0, hidden, 1, m.pleTable.DType)`
     - `addDecodeMatvec(prefix+"ple_key.weight", act.pleEmb, act.pleKey, hidden, hcWidth)`
     - `addDecodeMatvec(prefix+"ple_value.weight", act.pleEmb, act.pleValue, hidden, hidden)`
     - `AddHCNormAt(act.pleKey, w(prefix+"ple_norm_key.weight"), act.pleKey, 0, 0, 0, hidden, streams, 1, eps)`
     - `AddHCNormAt(act.residual, w(prefix+"ple_norm_query.weight"), act.pleQuery, 0, 0, 0, hidden, streams, 1, eps)`
     - `AddPLEGateMulAt(act.pleKey, act.pleQuery, act.pleValue, act.pleGated, 0, 0, 0, 0, hidden, streams, 1)`
     - `AddHCNormAt(act.pleGated, w(prefix+"ple_norm_conv.weight"), act.pleNormConv, 0, 0, 0, hidden, streams, 1, eps)`
     - `AddPLEConvAddAt(hip.PLEConvArgs{Residual: act.residual, Gated: act.pleGated, Input: act.pleNormConv, History: s.pleConv[i], Weights: wConv.buf, Width: hcWidth, Rows: 1, Kernel: cfg.PLE.ConvKernel, Dilation: cfg.PLE.NGramSize, WeightDType: wConv.dtype})`
   - **Pre-Attention HC read mix (`addHCMix(prefix+"hc_attn_", write=true)`):**
     - `AddHCNormAt(act.residual, w(p+"norm.weight"), act.hcNorm, 0, 0, 0, hidden, streams, 1, eps)`
     - `addDecodeMatvec(p+"inject.weight", act.hcNorm, act.hcInject, hcWidth, streams)` (when `write == true`)
     - `addDecodeMatvec(p+"down.weight", act.hcNorm, act.hcLowRank, hcWidth, lowRank)`
     - `AddHCScaleSiLUAt(act.hcLowRank, 0, lowRank, 1.0/float32(streams))`
     - `addDecodeMatvec(p+"up.weight", act.hcLowRank, act.hcGate, lowRank, hcWidth)`
     - `AddHCReadMixAt(act.hcNorm, act.hcGate, act.subIn, 0, 0, 0, hidden, streams, 1)`
   - **Sequence Mixer:**
     - **Recurrent GDN (`CompressRatios[i] == 0`):**
       - `addDecodeMatvec`: `attn_qkv.weight` -> `act.qkv`, `attn_gate.weight` -> `act.z`, `ssm_beta.weight` -> `act.beta`, `ssm_alpha.weight` -> `act.alpha`.
       - Fused path (`cfg.SSMStateSize == 128 && convWidth%256 == 0 && (2*keyDim)%256 == 0 && !m.legacyDeltaNet`):
         - `AddConvL2Norm(s.conv[i], w("ssm_conv1d.weight"), act.qkv, act.conv, convWidth, convKernel, 2*keyDim, keyDim, 128, eps, qScale)`
         - `AddRecurrentTokenWithGate(s.recState[i], act.conv, 0, act.conv, keyBytes, act.conv, 2*keyBytes, act.alpha, act.beta, w("ssm_dt.bias"), w("ssm_a"), act.gdnNorm, w("ssm_norm.weight"), act.z, groups, rank, 128, eps, hip.GateSigmoid)`
       - Unfused path (for `SSMStateSize != 128` such as the 4-layer synthetic fixture with `state = 8`, or `m.legacyDeltaNet == true`):
         - `AddConv1D(s.conv[i], w("ssm_conv1d.weight"), act.qkv, act.conv, convWidth, convKernel)`
         - `AddL2NormAt(act.conv, 0, act.conv, 0, groups, state, eps, qScale)`
         - `AddL2NormAt(act.conv, keyBytes, act.conv, keyBytes, groups, state, eps, 1.0)`
         - `AddGDNAt(s.recState[i], act.conv, 0, act.conv, keyBytes, act.conv, 2*keyBytes, act.alpha, act.beta, w("ssm_dt.bias"), w("ssm_a"), act.gdn, groups, rank, state)`
         - `AddGatedRMSNormWithGate(act.gdn, w("ssm_norm.weight"), act.z, act.gdnNorm, rank, state, eps, hip.GateSigmoid)`
       - `addDecodeMatvec(prefix+"ssm_out.weight", act.gdnNorm, act.subOut, innerSize, hidden)`
     - **QSA (`CompressRatios[i] > 0`):**
       - `addDecodeMatvec`: `attn_q.weight` -> `act.q`, `attn_k.weight` -> `act.k`, `attn_v.weight` -> `act.v`.
       - `AddRMSNormHeadsAt(act.q, 0, w("attn_q_norm.weight"), act.q, 0, heads, headDim, 2*headDim, eps)`
       - `AddRMSNormHeadsAt(act.k, 0, w("attn_k_norm.weight"), act.k, 0, kvHeads, headDim, headDim, eps)`
       - `AddRoPE(act.q, heads, 2*headDim, headDim, ropeDim, ropeBase)`
       - `AddRoPE(act.k, kvHeads, headDim, headDim, ropeDim, ropeBase)`
       - `AddKVWritePagedFormatAt(act.k, act.v, m.poolK[i], m.poolV[i], s.tableBuf, kvWidth, int64(tableCapacity), m.blockSize, m.kvType)`
       - `addDecodeMatvec`: `indexer.q_proj.weight` -> `act.idxQ`, `indexer.k_proj.weight` -> `act.idxK`.
       - `AddRMSNormHeadsAt(act.idxQ, 0, w("indexer.q_norm.weight"), act.idxQ, 0, idxHeads, idxDim, idxDim, eps)`
       - `AddRoPE(act.idxQ, idxHeads, idxDim, idxDim, ropeDim, ropeBase)`
       - `AddQSAIndexerWrite(hip.QSAIndexerWriteArgs{RawK: act.idxK, Norm: w("indexer.k_norm.weight"), Tail: s.idxTail[i], Pool: m.poolIdx[i], Table: s.tableBuf, Dim: idxDim, RotDim: ropeDim, Rows: 1, Epsilon: eps, RoPEBase: ropeBase, Paging: idxPaging})`
       - `AddQSASelect(hip.QSASelectArgs{Query: act.idxQ, Pool: m.poolIdx[i], Table: s.tableBuf, Selected: act.idxSel, Scratch: act.idxScores, Heads: idxHeads, Dim: idxDim, Budget: budget, Rows: 1, StripRows: 1, Paging: idxPaging})`
       - `AddQSAAttention(hip.QSAAttentionArgs{Query: act.q, KeyPool: m.poolK[i], ValuePool: m.poolV[i], Output: act.attn, Table: s.tableBuf, Selected: act.idxSel, Scratch: act.qsaSplit, KVHeads: kvHeads, Heads: heads, Dim: headDim, Budget: budget, Rows: 1, Scale: 1.0/float32(math.Sqrt(float64(headDim))), Paging: mainPaging})`
       - `addDecodeMatvec(prefix+"attn_output.weight", act.attn, act.subOut, queryWidth, hidden)`
   - **Post-Attention HC writeback:**
     - `AddHCWriteCombineAt(act.residual, act.subOut, act.hcInject, 0, 0, 0, hidden, streams, 1)`
   - **Pre-MoE HC read mix (`addHCMix(prefix+"hc_ffn_", write=true)`):**
     - Same 6 ops -> `act.subIn`.
   - **MoE Block:**
     - `addDecodeMatvec(prefix+"ffn_gate_inp.weight", act.subIn, act.moeLogits, hidden, experts)`
     - `AddMoERouteSelected(act.moeLogits, act.moeIDs, act.moeWeights, experts, used)`
     - `AddMoEGateUpSelected(act.subIn, act.moeIDs, gateExps.buf, upExps.buf, act.moeAct, hidden, expertFFN, 1, used, experts, gateExps.dtype)`
     - `AddMoEDownSelected(act.moeAct, act.moeIDs, downExps.buf, act.moeOut, expertFFN, hidden, 1, used, experts, downExps.dtype)`
     - `AddMoEReduceAddMode(act.subOut, act.moeOut, act.moeWeights, hidden, 1, used, true)` (`overwrite = true` — no memset!)
     - Shared expert: `ffn_gate_shexp` -> `act.sharedGate`, `ffn_up_shexp` -> `act.sharedUp` (or `AddGemvPairAt(..., PairSwiglu)` when both share dtype and pass `SelectDecodeGemvPath == DecodeGemvStreaming` and `!m.noPairFusion`), `AddSiluMul`, `ffn_down_shexp` -> `act.sharedOut`, `AddMoESharedAddTyped(act.subOut, act.sharedOut, sharedGateW.buf, act.subIn, hidden, 1, sharedGateW.dtype)`.
   - **Post-MoE HC writeback:**
     - `AddHCWriteCombineAt(act.residual, act.subOut, act.hcInject, 0, 0, 0, hidden, streams, 1)`
   - **Optional per-layer trace (`if trace`):**
     - `AddCopy(s.traceBufs[i], act.residual, hcWidth)` (captures all 4 streams matching CPU `qwen4exp.Trace.Layer`!).
3. **Output Tail (`plan.MarkTail()`):**
   - `addHCMix("output_hc_", write=false)` -> `act.subIn`.
   - `addDecodeMatvec(outputName, act.subIn, act.logits, hidden, vocabSize)` (`outputName = "output.weight"`, falling back to `"token_embd.weight"` if tied).

Every single op in this decode plan is HIP-Graph-capturable (`op_is_graph_capturable == true` for all ops `53..63` at `rows == 1`!).

---

### 3.5 Session State, Host PLE Staging, HIP Graph Replay, and `YQ4S` Snapshots (`engine/gpu/qwen4_session.go`)

Implement `Qwen4Session` (`m.NewSession(table, position, state, opts)`) and single-request `Qwen4Runtime` (`NewQwen4Runtime` / `NewQwen4RuntimeWithKVType`, implementing `engine.Runtime`):

1. **Per-session state:**
   - Recurrent GDN layers: `conv[i]` (`(SSMConvKernel-1) * convWidth * 4` B), `recState[i]` (`SSMInnerSize * SSMStateSize * 4` B).
   - PLE layers:
     - Host `plePrev[i]` (`[]int32`, length `NGramSize - 1`, initialized to `-1` matching `model/qwen4exp/state.go:184`).
     - Device `pleConv[i]` (`(ConvKernel-1) * NGramSize * hcWidth * 4` B, zero-initialized, `[hist_len, hcWidth]` time-major layout matching `model/qwen4exp/ple.go:107`).
     - Reusable host staging buffers on `Qwen4Session`: `pleRowIDs []uint64` (`HeadCount`) and `pleStageHost []byte` (`HeadCount * pleRowBytes`) — zero per-token heap allocations!
   - QSA layers:
     - Device `idxTail[i]` (`(ratio - 1) * IndexerHeadDim * 4` B, zero-initialized).
2. **Host PLE staging (`stagePLE(token int32) error`):**
   - Must run **before every decode submission**: `Decode` (both normal `plan.Execute` and `replayGraph`), `Forward` token loop, `ForwardTrace`, and `ProfileStep`!
   - For the PLE layer(s) (`cfg.PLE.Layers`; note `qwen4exp` has 1 PLE layer at `blk.1`, and if multiple PLE layers ever existed each would need its own staging slot; validate `len(cfg.PLE.Layers) <= 1` or allocate per-PLE-layer staging slots):
     1. `cfg.PLE.HashRows(s.pleRowIDs, token, s.plePrev[layer])`
     2. Copy each `m.pleTable.Data[row*stride : (row+1)*stride]` into `s.pleStageHost[h*stride : (h+1)*stride]` (bounds-checking `row < uint64(m.pleTable.Rows)`).
     3. `m.device.Upload(m.act.pleStaged, s.pleStageHost)` (synchronous before GPU launch; fixed device address so captured HIP Graph stays valid across tokens!).
   - Advance `s.plePrev[layer]` (`copy(prev, prev[1:]); prev[len-1] = token`) **only after `event.Wait()` succeeds**, right alongside `s.position++`.
3. **HIP Graph capture & replay (`EnableGraph`):**
   - Follow `engine/gpu/session.go:362-441` (`graphEnabled`, `graphMin`, `CaptureGraph(stream, s.dyn, true)`).
   - Note: `Decode` calls `s.stagePLE(token)` once before graph capture/replay or normal `plan.Execute`, so if graph capture/replay falls back to `plan.Execute`, `act.pleStaged` already holds the right rows and `plePrev` is still un-advanced until the step completes!
   - `replayGraph` uploads `SetDynamic(stream, s.dyn, token, uint32(s.position))` after staging. Submit replay without a completion event and wait on the stream after a successful launch. This distinguishes a rejected launch, which can retry through the direct plan, from a failure after submission, which requires state recovery. Advance position and PLE token history only after completion.
4. **`YQ4S` v1 Binary-Compatible `Snapshot()`, `Restore(data)`, `RestoreAt(data, pos)`, and `Reset()`:**
   - Emit and parse the **exact same `YQ4S` v1 binary format** as `model/qwen4exp/state.go:215-309`:
     - Header: `"YQ4S"` (4 B) + `uint32(1)` (4 B little-endian).
     - For each layer `i = 0 .. BlockCount-1` in order:
       - If `PLE`: `plePrev[i]` (`NGramSize - 1` little-endian `uint32(int32)`s) + `pleConv[i]` (`Download` raw little-endian float32 bytes directly from device!).
       - If `Recurrent`: `conv[i]` + `recState[i]` (`Download` raw bytes directly).
       - If `QSA`: `uint32(s.position % ratio)` + `idxTail[i]` (first `(s.position % ratio) * IndexerHeadDim` floats live from device `Download`, remaining `(ratio - 1 - tailLen) * IndexerHeadDim` floats zeroed, matching `state.go:235-241`!).
   - `Restore` / `RestoreAt`: validate header, exact byte length, and `tailLen < ratio` (plus `tailLen == pos % ratio` when `pos >= 0`) **before** mutating host `plePrev` or uploading any device buffer.
   - `Reset()`: zero all device `pleConv`, `conv`, `recState`, `idxTail` via `Memset` + `Synchronize`, reset all `plePrev` entries to `-1`, reset `s.position = 0` and `s.decodeSteps = 0`.
5. **Single-request `Qwen4Runtime` (`NewQwen4Runtime` / `NewQwen4RuntimeWithKVType`):**
   - Compute `blockSize` as a multiple of `lcm(non-zero CompressRatios)` (`((min(16, capacity) - 1)/alignment + 1) * alignment`), mirroring `model/qwen4exp/state.go:78-94`.
   - `Forward(tokens)`: iterates `for i, tok := range tokens` calling single-token decode with `runTail = (i == len(tokens)-1)` (no wasted LM head projections on prefix tokens!).
   - `Step(token)`: calls `s.Decode(token)`.
   - `ForwardTrace(tokens)`: runs `tracePlan` token-by-token, returning final logits and `[][]float32` of length `BlockCount` where each entry has `4 * HiddenSize` floats (all 4 residual streams).
   - `PrefillLogits(tokens)`: runs single-token decode with `runTail = true` for each token and copies logits; add `SnapshotState() ([]byte, int, error)` and `RestoreState(data []byte, position int) error` delegating to `s.Snapshot()` / `s.RestoreAt(data, position)` so `Qwen4Runtime` satisfies both `var _ engine.Runtime = (*Qwen4Runtime)(nil)` and `var _ engine.SpeculativeRuntime = (*Qwen4Runtime)(nil)`.

---

## 4. Required Test Coverage

### 4.1 Synthetic 4-Layer GPU Tests (`engine/gpu/qwen4_test.go`)

All tests build with `//go:build hip && linux`, skip cleanly only if HIP device open fails, and run on `AI` with **zero skips**:

1. **Validation & UMA admission tests (`TestQwen4ValidateAndMemoryGate`):**
   - Verify `validateQwen4ModelSupport` accepts `WriteTinyQwen4Exp4Layer`, rejects `blockSize = 15` (`15 % 4 != 0`), and rejects expert-only dtypes (`IQ3_XXS`, `Q2_0`) if placed in a dense weight matrix.
   - Verify the UMA admission helper rejects a request whose `TotalDeviceBytes + reserve > memAvailable` with a descriptive error before allocating.
2. **Layer-by-layer 4-stream CPU/GPU parity (`TestQwen4GPUMatchesCPU`):**
   - Load `WriteTinyQwen4Exp4Layer` on both CPU (`model/qwen4exp`) and GPU (`NewQwen4RuntimeWithKVType` with `F32` KV and `F16` KV).
   - Feed a multi-token sequence that exercises PLE n-grams, a `256` (`ple.eos_token_id` in the 4-layer fixture) cut token both as predecessor and as current token, multiple 4-token QSA block completions, and `blockSize = 16` page boundaries (e.g., `21` tokens).
   - Compare **every layer's 4-stream residual (`ForwardTrace`)** and final logits against CPU `model/qwen4exp.ForwardTrace`:
     - `F32` KV: max abs diff `<= 1e-3` across all 4 layers (all 4 streams) and logits; identical top-1 token and `>= 8`-token greedy continuation.
     - `F16` KV: identical top-1 token and tight logit agreement (`<= 5e-3`).
3. **HIP Graph replay parity (`TestQwen4GPUGraphReplay`):**
   - Run the same prompt + `12` decode steps on two `Qwen4Runtime` instances (`EnableGraph: false` vs `EnableGraph: true, GraphMinSteps: 1`).
   - Assert `session.GraphActive() == true` after step 1 and **bitwise identical logits (`max diff == 0.0`)** and identical greedy tokens on every step (proving fixed-address host PLE staging + `SetDynamic` + QSA dynamic kernels replay cleanly).
4. **Cross-backend `YQ4S` snapshot/restore & `Reset` (`TestQwen4GPUSnapshotAndReset`):**
   - Run `7` tokens (mid-4-token QSA open tail `7 % 4 = 3`, mid-9-step PLE conv history), take GPU `Snapshot()`, continue `6` more tokens to get reference logits.
   - Restore GPU session to position `7` from the snapshot (and also test restoring a **CPU `qwen4exp.State.Snapshot()`** into GPU!), re-run the same `6` tokens, and assert identical logits (`<= 1e-5` / bitwise on GPU->GPU).
   - Also verify `Reset()` returns the session to clean initial state matching a fresh session bitwise.
5. **Dual-track `CopyBlock` isolation (`TestQwen4GPUCopyBlock`):**
   - Populate a shared `17`-token prefix across 2 pages (`blockSize = 16`), call `model.CopyBlock(dstBlock, srcBlock)` to fork a second session on the shared prefix, diverge both sessions with different tokens crossing a 4-token QSA block boundary, and verify both sessions match independent cold CPU references (proving both main KV and indexer pool blocks copied cleanly without aliasing).
6. **QSA `2052`-token eviction boundary on GPU (`TestQwen4GPUQSAEvictionBoundary`):**
   - On the 4-layer fixture (`capacity = 2064`, `top_k = 2048`, `ratio = 4`), run GPU decode through visible lengths `2051, 2052, 2053` and verify GPU logits match CPU reference across the exact first-eviction boundary (`2052`).

### 4.2 Opt-In Real `79 GiB` Model GPU Test (`engine/gpu/qwen4_real_test.go`)

Gated by `YUUKA_TEST_QWEN4_MODEL` (skipping cleanly when unset, mirroring `model/qwen4exp/reference_test.go` and `engine/gpu/moe_real_test.go`):

1. **`TestRealQwen4ExpGPUDecode`:**
   - Open the real `79 GiB` `GSQ-RCO-IQ3_S` shards with `NewQwen4RuntimeWithKVType(reader, model, 256, tensor.F16)` (and verify `EnableGraph: true` replay parity as well!).
   - Log and assert `MemoryUsage()` and Linux `/proc/self/status` (`VmHWM`) + `/proc/meminfo` (`MemAvailable`):
     - `PLEHostMmapBytes > 25<<30` (`~26.82 GiB` stayed on host mmap, NOT device-allocated)
     - `BackboneDeviceBytes < 55<<30` (`~51.04 GiB`)
     - `TotalDeviceBytes < 60<<30`
     - Remaining `MemAvailable > 30<<30` (`> 30 GiB` UMA headroom).
   - **First-step CPU/GPU parity:** Compare GPU `ForwardTrace` on `[248044, 9707, 1917]` against CPU `model/qwen4exp` (top-1 token `220 == 220`, tight per-layer 4-stream relative RMS and logit delta).
   - **Greedy `>= 16`-token continuation parity against `/home/kurfuerst/strix-llama.cpp`:**
     - Run `16` greedy decode steps on GPU starting from the same fixed prompt (e.g., `[248044, 9707, 1917]` or `"The capital of France is"` with `--no-jinja` / exact raw token IDs via `libllama.so` / `llama-completion` on `AI`) and assert **exact 16/16 greedy token match** against `strix-llama.cpp` (and bitwise parity between non-graph and HIP Graph replay on GPU!).
     - Record decode throughput (`tok/s`) and peak memory in `t.Logf`.

---

## 5. Acceptance Criteria (`AI` Container)

Run all commands on the `gfx1151` `AI` container (Go 1.24 + built `libyuuka_hip.so`) and report exact measured outputs:

```bash
# 1. Ensure native HIP library and CTests are green
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# 2. Formatting, vet, race tests, and all synthetic GPU tests (0 skipped on AI)
gofmt -l $(find . -name '*.go' -not -path './vendor/*')
go vet ./...
go vet -tags hip ./...
go test -race ./...
go test -v -tags hip ./engine/gpu -run '^TestQwen4'
go test -tags hip ./engine/gpu/...

# 3. Real 79 GiB GSQ-RCO-IQ3_S GPU decode test (first-step parity + >=16 greedy tokens + >30 GiB headroom)
YUUKA_TEST_QWEN4_MODEL=/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  go test -v -timeout 15m -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPUDecode$'

# 4. Verify local-doc isolation and hygiene
! grep -rn "qwen3.8flash" docs/ --exclude-dir=qwen3.8flash
git diff --check
```

Phase 4 is accepted when every command above exits `0` on `AI`, all synthetic and real `79 GiB` GPU decode tests pass (with recorded peak memory confirming `> 30 GiB` remaining UMA headroom and `>= 16` identical greedy tokens against `strix-llama.cpp`), `qwen35`/`qwen35moe` GPU tests remain 100% green, and commits follow English Conventional Commits.
