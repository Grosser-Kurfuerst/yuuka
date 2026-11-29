# Phase 5 & 6 Implementation Handoff: HIP Chunked Prefill, CLI, Serving, and Benchmarks

This document is the self-contained engineering specification for **Phase 5**
and **Phase 6** of adapting `Qwen3.8-Flash-Next` (`general.architecture =
qwen4exp`, 2-shard `79 GiB` `GSQ-RCO-IQ3_S`) to `yuuka` on `gfx1151`.

Implement directly on branch `model/qwen3.8flash-next` on top of the accepted
Phase 4 baseline (`39f92b3`). Follow `AGENTS.md` strictly:

- **English only** in all code, comments, identifiers, error messages, docs,
  and commit messages (zero CJK characters).
- **Local doc isolation:** NEVER mention or link `docs/qwen3.8flash/` from
  `docs/README.md`, `docs/benchmarks.md`, or any other file outside
  `docs/qwen3.8flash/`.
- **Zero regressions:** Keep `qwen35` and `qwen35moe` behavior and tolerances
  intact. Do not weaken any existing test.
- **No silent fallbacks or stubs:** Unsupported dtypes, shapes, or insufficient
  UMA headroom must fail explicitly with actionable errors.
- **Hardware verification:** Every HIP build, CTest, Go `-tags hip` test, and
  benchmark runs on the `AI` container (`gfx1151`, ROCm 10.1 / HIP 7.16).

---

## 1. Verified Phase 4 Baseline

Phase 4 (`39f92b3`) passed full acceptance on `AI` (`gfx1151`):

- `cmake` Release build (`0` warnings), `16/16` CTests pass, `go test -race ./...`
  and `go test -tags hip ./engine/gpu/...` pass.
- `TestRealQwen4ExpGPUDecode` on the real `79 GiB` shards:
  - Tiered residency: `BackboneDeviceBytes = 51.04 GiB`, `PLEHostMmapBytes =
    26.82 GiB`, `TotalDeviceBytes = 51.05 GiB`, peak `VmHWM = 50.31 GiB`,
    `MemAvailable = 111.20 GiB`.
  - GPU vs CPU 4-stream `ForwardTrace`: top-1 `220/220`, max logit abs
    `4.58e-4`, logit rel RMS `2.72e-5`, max layer rel RMS `6.25e-5`.
  - `16/16` exact greedy tokens vs `strix-llama.cpp` native CPU and bitwise
    HIP Graph parity (`14.389 tok/s` direct, `23.097 tok/s` with HIP Graph).

All Phase 3 device kernels required for chunked prefill already exist and are
validated in `backend/hip/bridge/bridge.cpp` and `backend/hip/hip.go`:

- Batch embedding (`AddEmbeddingBatchAt` with `IQ4_NL`/`BF16`),
- Multi-row 4-stream HC (`AddHCReplicateAt`, `AddHCNormAt`, `AddHCScaleSiLUAt`,
  `AddHCReadMixAt`, `AddHCWriteCombineAt`),
- Multi-row PLE (`AddPLEDequantAt`, `AddPLEGateMulAt`, `AddPLEConvAddAt`),
- Multi-row `Sigmoid` GDN (`AddRecurrentChunkWithGate(..., hip.GateSigmoid)`),
- Multi-row QSA (`AddKVWriteBatchPagedFormatAt`, `AddQSAIndexerWrite`,
  strip-bounded `AddQSASelect`, `AddQSAAttention` with `PositionOffset`),
- Compact `512`-expert MoE (`AddMoERouteCompact`, `AddMoEGateUpMMQCompact`,
  `AddMoEDownMMQCompact`, `AddMoEGateUpGroupedCompact`,
  `AddMoEDownGroupedCompact`, `AddMoEReduceAddMode(..., overwrite=true)`,
  `AddMoESharedAddTyped`),
- Multi-row dense GEMM (`AddGemmPathAt`, `AddGemmMmqAt`, `AddGemmSwigluAt`,
  `AddGemvBatchAt`, `AddLMHeadAt`, supporting `BF16` and `IQ4_NL` via WMMA,
  batched GEMV, and streaming LM head).

No new HIP kernels or C ABI bumps are required unless a measured hot spot in
Slice 5B justifies an isolated kernel optimization.

---

## 2. Atomic Commit Plan

Split implementation into **4 atomic commits** (2 for Phase 5, 2 for Phase 6),
verifying each slice before starting the next:

| Slice | Scope | Primary files | Est. net lines |
| --- | --- | --- | ---: |
| **5A** | HIP chunked prefill, `blk.47` final-row cropping, consistency matrix tests | `engine/gpu/qwen4_{model,session,runtime,test,real_test}.go`, `engine/gpu/plan_qwen4exp.go` | 450–650 |
| **5B** | `512`-expert `kTileJ` sweep + dispatch calibration, CLI `--backend hip` & `--graph` | `bench/hip/moe_sweep.cpp`, `backend/hip/dispatch.go`, `cmd/yuuka/{main,backend_hip,backend_nohi,main_test}.go`, `cmd/yuuka/backend_hip_test.go` | 200–300 |
| **6A** | `serving/` CPU + HIP `qwen4exp` backends, `yuuka-server` integration, concurrency/prefix/COW/SSE tests | `serving/backend_qwen4exp.go`, `serving/backend_qwen4exp_hip.go`, `serving/qwen4*_test.go`, `cmd/yuuka-server/{main,backend,backend_hip,backend_nohi,main_test}.go` | 400–550 |
| **6B** | Official `gfx1151` benchmark report, upstream docs, full regression gate | `docs/benchmarks/qwen3.8_flash_next_iq3_s.md`, `docs/{benchmarks,README,gguf,kernels,serving,testing}.md` | 250–350 |

---

## 3. Slice 5A: HIP Chunked Prefill & `blk.47` Cropping

### 3.1 `engine/gpu/qwen4_model.go` — Prefill Buffers, `SetPrefillChunk`, and UMA Admission

1. **Enable `PrefillChunk > 1` in `OpenQwen4`:**
   - Remove the `if opts.PrefillChunk > 1` rejection (`qwen4_model.go:87-89`).
   - Resolve `chunk`:
     - `if chunk <= 0 { chunk = defaultPrefillChunk }` (`512`).
     - Clamp `chunk = min(chunk, maxPrefillChunk, m.blocks*m.blockSize)`.
     - If `chunk == 1`, keep `m.prefillRows = 1` and allocate **zero** multi-row
       prefill buffers (preserves single-token minimal footprint when callers
       explicitly request `PrefillChunk: 1`).
2. **Add `qwen4PrefillBuffers` and `specLogits` on `Qwen4Model`:**
   - Track `prefill qwen4PrefillBuffers`, `prefillBufs []*hip.Buffer`,
     `prefillRows int`, `prefillGen uint64`, `specLogits *hip.Buffer`.
   - Buffer specs for `rows > 1` (compact MoE + strip-bounded QSA):
     - `tokens`: `rows * 4` B (`int32`)
     - HC / residual / sublayer:
       - `residual`, `hcNorm`, `hcGate`: `rows * width.hc * 4` B each
       - `hcLowRank`: `rows * HCLowRank * 4` B
       - `hcInject`: `rows * HCCount * 4` B
       - `subIn`, `subOut`: `rows * HiddenSize * 4` B each
     - PLE (allocate only when `len(c.PLE.Layers) > 0`):
       - `pleStaged`: `rows * PLE.HeadCount * pleRowBytes` B
       - `pleEmb`, `pleValue`: `rows * HiddenSize * 4` B each
       - `pleKey`, `pleQuery`, `pleGated`, `pleNormConv`: `rows * width.hc * 4` B each
     - GDN:
       - `qkv`, `conv`: `rows * width.conv * 4` B each
       - `z`, `gdnNorm`: `rows * SSMInnerSize * 4` B each
       - `beta`, `alpha`: `rows * SSMTimeStepRank * 4` B each
       - `gdnPrepared`: allocate `rows * (width.conv - SSMInnerSize + 2*SSMTimeStepRank) * 4` B
         only when `SSMStateSize == 128` and `2*width.query < width.conv - SSMInnerSize + 2*SSMTimeStepRank`
         (otherwise reuse `pf.q`, which is strictly dead during GDN layers and
         holds `rows * 8192 * 4` B >= `rows * 4160 * 4` B on the real model).
     - QSA:
       - `q`: `rows * 2 * width.query * 4` B
       - `k`, `v`: `rows * width.kv * 4` B each
       - `attn`: `rows * width.query * 4` B
       - `idxQ`: `rows * width.indexer * 4` B
       - `idxK`: `rows * IndexerHeadDim * 4` B
       - `idxSel`: `rows * (IndexerTopK / minRatio) * 4` B
       - `idxScores`: `min(rows, 16) * ((blocks * blockSize) / minRatio) * 4` B
         (strip-bounded: at `ctx=32768`, `ratio=4`, this is `512 KiB`, independent of `rows`).
     - MoE (compact 3-pass binning, **never** dense `experts * rows * used`):
       - `moeLogits`: `rows * ExpertCount * 4` B
       - `moeCounts`, `moeOffsets`: `ExpertCount * 4` B each (`2 KiB` for 512 experts)
       - `moeIDs`, `moeWeights`, `moeAssignRows`, `moeAssignSlots`, `moeAssignWeights`:
         `rows * ExpertUsedCount * 4` B each (`20 KiB` each at `rows=512, used=10`)
       - `moeGate`, `moeUp`: `rows * ExpertUsedCount * ExpertFFNSize * 4` B each
       - `moeOut`: `rows * ExpertUsedCount * HiddenSize * 4` B
       - `moeQ8` (`rows * ExpertUsedCount * ExpertFFNSize` B) and
         `moeDS` (`rows * ExpertUsedCount * (ExpertFFNSize/32) * 8` B) when `ExpertFFNSize % 32 == 0`.
     - Shared expert:
       - `sharedGate`, `sharedUp`: `rows * SharedFFNSize * 4` B each
       - `sharedOut`: `rows * HiddenSize * 4` B
     - Dense Q8_1 activation scratch (for `PrefillMMQ` dense weights and MoE input):
       - `maxIn := max(width.hc, HiddenSize, width.query, SSMInnerSize, SharedFFNSize)`
       - `xQ8`: `rows * maxIn` B; `xDS`: `rows * ((maxIn + 31) / 32) * 8` B.
     - FP16 rocBLAS scratch (`xF16`, `yF16`): allocate **only** if at least one
       2D weight matrix in `m.weights` has `dtype == tensor.F16` (zero bytes on
       `GSQ-RCO-IQ3_S`, where no 2D matrix is `F16`).
     - `specLogits`: `uint64(maxSpecDraft) * uint64(VocabSize) * 4` B (`~15.2 MiB`),
       allocated once on `Qwen4Model` when `chunk > 1` (or on first `configurePrefill`
       with `rows > 1`).
   - Total prefill scratch at `rows = 512` on real `GSQ-RCO-IQ3_S` is **~`320 MiB`**
     (`~640 MiB` at `rows = 1024`).
3. **UMA Admission & `Qwen4MemoryUsage`:**
   - Add `PrefillBytes uint64` to `Qwen4MemoryUsage` and include `PrefillBytes`
     in `TotalDeviceBytes`.
   - In `OpenQwen4`, compute `prefillBytes` for the initial `chunk` **before**
     calling `admitQwen4Memory`, so OOM is rejected before any weight upload.
   - Export `func (m *Qwen4Model) SetPrefillChunk(rows int) error`,
     `func (m *Qwen4Model) PrefillChunk() int`,
     `func (m *Qwen4Model) DeviceArchitecture() string`,
     `func (m *Qwen4Model) VocabSize() int`, and
     `func (m *Qwen4Model) Allocations() int` (returning `len(m.all)`, matching
     `gpu.Model.Allocations()` so serving leak tests verify zero model-lifetime
     allocation growth):
     - Under `m.stepMu`, clamp `rows` to `[1, min(maxPrefillChunk, m.blocks*m.blockSize)]`
       (error if `rows <= 0` or `m.closed`).
     - If `rows == m.prefillRows`, return `nil`.
     - Re-run `admitQwen4Memory` for the new `TotalDeviceBytes` (accounting for
       replacing `m.usage.PrefillBytes` with the new size) **before** allocating.
     - Synchronize `m.stream`, release old `m.prefillBufs`, allocate new buffers
       (on error, leave `m.prefillRows = 1` cleanly with zero leaked buffers),
       update `m.usage.PrefillBytes`, `m.usage.TotalDeviceBytes`, `m.prefillRows`,
       and increment `m.prefillGen++`.
   - Release `m.prefillBufs` and `m.specLogits` in `m.Close()`.

### 3.2 `engine/gpu/plan_qwen4exp.go` — Chunked Prefill Plan & `blk.47` Cropping

Implement `func (m *Qwen4Model) buildPrefillPlan(s *Qwen4Session, rows int, mode prefillOutputMode) (*hip.Plan, error)`
reusing `prefillLastLogit` / `prefillAllLogits` from `engine/gpu/plan.go`:

1. **Dense prefill matmul helper (`addQwen4PrefillMatmul` & shared-Q8 group helper):**
   - Look up `w := m.weights[name]`.
   - Keep FP32 activations for chunks of at most 16 rows, including all-row
     verification, using the streaming or batched GEMV path. For larger
     batches select via `hip.SelectPrefillPath(w.dtype, dispatchRows, nIn, nOut)`:
     - `hip.PrefillStreaming` (when `rows <= hip.MaxLMHeadRows` and `SelectLMHeadPath`):
       `AddLMHeadAt(w.buf, 0, x, xOff, out, outOff, nIn, nOut, rows, w.dtype)`.
     - `hip.PrefillMMQ`: `AddQuantizeQ8_1At` (once per shared input group!) +
       `AddGemmMmqAt`.
     - `hip.PrefillBLAS`: if `pf.xF16 != nil && pf.yF16 != nil`, `AddCastF16At`
       + `AddGemmBlasAt`; otherwise use `AddGemmPathAt(..., hip.GemmWMMA)`.
     - `hip.PrefillWMMA`: `AddGemmPathAt(..., hip.GemmWMMA)`.
     - `hip.PrefillBatchedGemv`: if `rows == 1`, `AddGemvAt`; else `AddGemvBatchAt`.
   - **Router precision rule:** F32 weights use `AddGemmPathAt` with
     `hip.GemmAuto`. BF16 weights use batched GEMV in groups of up to 16 rows.
     Both retain FP32 activations for top-k routing.
   - **Note on `BF16`/`IQ4_NL`/`IQ4_XS`:** `bridge.cpp` already supports all
     three in `launch_gemv_batch_dispatch`, `launch_gemm_dispatch` (WMMA),
     `launch_gemm_swiglu_dispatch`, and `launch_lm_head_dispatch`.
2. **Embedding & 4-stream replication:**
   - `AddEmbeddingBatchAt(emb.buf, pf.subIn, pf.tokens, 0, rows64, hidden, int64(rowBytes), c.VocabSize, emb.dtype)`
   - `AddHCReplicateAt(pf.subIn, pf.residual, 0, 0, hidden, c.HCCount, rows64)`
3. **Layer loop (`i := 0; i < len(c.CompressRatios); i++`):**
   - **PLE (`s.pleConv[i] != nil`, i.e., `blk.1`):**
     - `AddPLEDequantAt(pf.pleStaged, pf.pleEmb, 0, 0, hidden, rows64, m.pleTable.DType)`
     - `ple_key.weight` (`pf.pleEmb` -> `pf.pleKey`, `hidden -> width.hc`)
     - `ple_value.weight` (`pf.pleEmb` -> `pf.pleValue`, `hidden -> hidden`)
     - `AddHCNormAt(pf.pleKey, ple_norm_key, pf.pleKey, ..., rows64)`
     - `AddHCNormAt(pf.residual, ple_norm_query, pf.pleQuery, ..., rows64)`
     - `AddPLEGateMulAt(pf.pleKey, pf.pleQuery, pf.pleValue, pf.pleGated, ..., rows64)`
     - `AddHCNormAt(pf.pleGated, ple_norm_conv, pf.pleNormConv, ..., rows64)`
     - `AddPLEConvAddAt(hip.PLEConvArgs{..., Rows: rows64, Kernel: c.PLE.ConvKernel, Dilation: c.PLE.NGramSize, WeightDType: conv.dtype})`
   - **`hc_attn` (`addQwen4PrefillHCMix`, `rows64`):**
     - `AddHCNormAt(pf.residual, norm, pf.hcNorm, 0, 0, 0, hidden, c.HCCount, rows64, eps)`
     - `inject` (`width.hc -> HCCount` -> `pf.hcInject`), `down` (`width.hc -> HCLowRank` -> `pf.hcLowRank`)
     - `AddHCScaleSiLUAt(pf.hcLowRank, 0, rows64*c.HCLowRank, 1/float32(c.HCCount))`
     - `up` (`HCLowRank -> width.hc` -> `pf.hcGate`)
     - `AddHCReadMixAt(pf.hcNorm, pf.hcGate, pf.subIn, 0, 0, 0, hidden, c.HCCount, rows64)`
   - **GDN (`ratio == 0`):**
     - Projections (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`) reading `pf.subIn`.
     - Select `prepared`: use `pf.gdnPrepared` if allocated, else `pf.q` when
       `arch == "gfx1151" && state == 128 && rows64 >= gdnPreparedMinRows &&
       uint64(width.conv-c.SSMInnerSize+2*c.SSMTimeStepRank) <= pf.q.Bytes()/4/uint64(rows64)`.
     - Call `AddRecurrentChunkWithGate(hip.RecurrentChunkArgs{ConvState: s.conv[i], State: s.recState[i], QKV: pf.qkv, Z: pf.z, Alpha: pf.alpha, Beta: pf.beta, ConvWeights: ssm_conv1d, DT: ssm_dt, A: ssm_a, Norm: ssm_norm, Conv: pf.conv, Out: pf.gdnNorm, Prepared: prepared, Rows: rows64, Groups: c.SSMGroupCount, Heads: c.SSMTimeStepRank, StateSize: c.SSMStateSize, ConvDim: width.conv, Inner: c.SSMInnerSize, Kernel: c.SSMConvKernel, Eps: eps, QScale: qScale}, hip.GateSigmoid)`.
     - `ssm_out.weight` (`pf.gdnNorm` -> `pf.subOut`), then `AddHCWriteCombineAt(pf.residual, pf.subOut, pf.hcInject, 0, 0, 0, hidden, c.HCCount, rows64)`.
   - **QSA (`ratio > 0`) & `blk.47` Final-Row Cropping:**
     - Define `cropLayer := mode == prefillLastLogit && i == len(c.CompressRatios)-1 && rows > 1 && s.pleConv[i] == nil && !m.disableLastLayerCrop`
       (keep `disableLastLayerCrop bool` as an unexported field on `Qwen4Model`
       or a `crop bool` helper parameter on `buildPrefillPlan` so package-`gpu`
       tests compare cropped vs uncropped `blk.47` logits without changing
       `Options` in `engine/gpu/model.go`).
     - Always compute full-chunk KV and Indexer K for all `rows64`:
       - `attn_k`, `attn_v` -> `AddRMSNormHeadsBatchAt` on K -> `AddRoPEBatchAt` on K
         -> `AddKVWriteBatchPagedFormatAt(pf.k, 0, pf.v, 0, m.poolK[i], m.poolV[i], s.tableBuf, width.kv, rows64, int64(capacity), m.blockSize, m.kvType)`.
       - `indexer.k_proj` -> `AddQSAIndexerWrite(hip.QSAIndexerWriteArgs{RawK: pf.idxK, Norm: indexer.k_norm, Tail: s.idxTail[i], Pool: m.poolIdx[i], Table: s.tableBuf, Dim: idxDim, RotDim: rot, Rows: rows64, Epsilon: eps, RoPEBase: ropeBase, Paging: indexPaging})`.
     - **If `cropLayer`:**
       1. Call **`p.MarkTail()`** right here! Non-final chunks (`final == false`)
          terminate immediately after writing `blk.47` main KV and indexer keys,
          skipping `blk.47` queries, QSA select/attention, `blk.47` MoE, and LM head.
       2. `lastSubOff := uint64(rows-1) * uint64(hidden) * 4`,
          `lastResOff := uint64(rows-1) * uint64(width.hc) * 4`,
          `lastInjOff := uint64(rows-1) * uint64(c.HCCount) * 4`,
          `disp := uint32(rows - 1)`.
       3. Compute `attn_q` and `indexer.q_proj` for **`1` row** reading from
          `(pf.subIn, lastSubOff)` into `(pf.q, 0)` and `(pf.idxQ, 0)` using an
          offset-aware `addDecodeMatvecAt(p, name, pf.subIn, lastSubOff, out, 0, ...)`
          (`AddLMHeadAt` / `AddGemvAt`, because `addDecodeMatvec` hardcodes
          offset `0`).
       4. `AddRMSNormHeadsBatchAt` + `AddRoPEBatchOffsetAt(..., disp)` for `1` row
          on `pf.q` and `pf.idxQ`.
       5. `AddQSASelect(..., Rows: 1, StripRows: 1, Paging.PositionOffset: disp)`
       6. `AddQSAAttention(..., Rows: 1, Scratch: m.act.qsaSplit, Paging.PositionOffset: disp)`
       7. `attn_output` for `1` row (`pf.attn` -> `pf.subOut`).
       8. Write attention and FFN output directly into the last residual row
          using `lastResOff` and run the output HC at that offset.
       9. For the uncropped control, evaluate each query and FFN row with the
          same single-row operators after the batched key writes. This measures
          row cropping independently of FP16 WMMA and int8 MoE arithmetic.
     - **Else (`!cropLayer`):**
       - Compute `attn_q`, `indexer.q_proj` for `rows64` (sharing Q8_1 with K/V
         when applicable), `AddRMSNormHeadsBatchAt`, `AddRoPEBatchAt`,
         `AddQSASelect` (`Rows: rows64`, `StripRows: uint32(min(rows64, 16))`),
         `AddQSAAttention` (`Rows: rows64`, `Scratch: nil`), `attn_output`,
         `AddHCWriteCombineAt(..., rows64)`.
   - **`hc_ffn` + MoE + `HCWriteCombine` (`ffnRows`, which is `1` when `cropLayer` else `rows64`):**
     - `addQwen4PrefillHCMix(p, prefix+"hc_ffn_", true, ffnRows)`
     - `addQwen4PrefillMoE(p, prefix, ffnRows)`:
       - **When `ffnRows == 1`** (includes cropped `blk.47`!): route through the
         10-slot selected-expert decode path (`AddGemv` / `AddMoERouteSelected` ->
         `AddMoEGateUpSelected` -> `AddMoEDownSelected` -> `AddMoEReduceAddMode(..., overwrite=true)` ->
         1-row shared expert SwiGLU -> `AddMoESharedAddTyped`), avoiding all 502
         unselected experts on `blk.47`!
       - **When `ffnRows > 1`:**
         - Router: `AddGemmPathAt` (`F32`, `GemmAuto`) into `pf.moeLogits`.
         - Compact binning: `AddMoERouteCompact(pf.moeLogits, pf.moeIDs, pf.moeWeights, pf.moeCounts, pf.moeAssignRows, pf.moeAssignSlots, pf.moeAssignWeights, pf.moeOffsets, ffnRows, experts, used)`.
         - Path selection: `gatePath, gateTile := hip.SelectMoEPrefillPath(gate.dtype, ffnRows, used, experts, hidden, ffn, m.opts.ForceMoEQ8)` and
           `downPath, downTile := hip.SelectMoEPrefillPath(down.dtype, ffnRows, used, experts, ffn, hidden, m.opts.ForceMoEQ8)`.
         - If `gatePath == downPath && (gatePath == hip.MoEPrefillMMQ || gatePath == hip.MoEPrefillQ8)`:
           - `AddQuantizeQ8_1At(pf.subIn, 0, pf.xQ8, pf.xDS, hidden, ffnRows)`
           - `AddMoEGateUpMMQCompact` (or `AddMoEGateUpQ8Compact`)
           - `AddSiluMulQuantQ8_1At(pf.moeGate, 0, pf.moeUp, 0, pf.moeQ8, 0, pf.moeDS, 0, ffn, ffnRows*used)`
           - `AddMoEDownMMQCompact` (or `AddMoEDownQ8Compact`)
         - Else (up to 16 rows for full-precision projections, or shapes
           outside the quantized dispatch):
           - `AddMoEGateUpGroupedCompact` -> `AddSiluMul` -> `AddMoEDownGroupedCompact`.
         - **Overwrite reduce into `pf.subOut`:**
           `AddMoEReduceAddMode(pf.subOut, pf.moeOut, pf.moeWeights, hidden, ffnRows, used, true)`
         - **Shared expert SwiGLU** (`pf.subIn` -> `pf.sharedOut`, reusing `pf.xQ8/xDS`
           if already quantized and shared gate/up pick `PrefillMMQ`), then
           `AddMoESharedAddTyped(pf.subOut, pf.sharedOut, sharedGateVec.buf, pf.subIn, hidden, ffnRows, sharedGateVec.dtype)`.
     - `AddHCWriteCombineAt(pf.residual, pf.subOut, pf.hcInject, 0, 0, 0, hidden, c.HCCount, ffnRows)`
4. **Output Head:**
   - If `!cropped`, call `p.MarkTail()`.
   - **`prefillAllLogits`:** require `rows <= maxSpecDraft`; run `output_hc` for
     `rows64` (offset `0`); run `AddLMHeadAt` (if `SelectLMHeadPath`) else loop
     `AddGemvAt` per row into `m.specLogits`.
   - **`prefillLastLogit`:** run `output_hc` for `1` row reading `(pf.residual,
     lastResOff)` into `(pf.subIn, 0)`; run `addDecodeMatvec(p, m.outputName,
     pf.subIn, m.act.logits, hidden, c.VocabSize)` (streaming LM head for 1 row).

### 3.3 `engine/gpu/qwen4_session.go` & `engine/gpu/qwen4_runtime.go`

1. **Cached prefill plans on `Qwen4Session`:**
   - Add `prefillPlans map[int]*hip.Plan`, `prefillGen uint64`, `logitsPlan *hip.Plan`,
     `logitsRows int`.
   - Add `syncPrefillPlans()` (closes stale plans whenever `s.prefillGen != m.prefillGen`),
     called under `m.stepMu` before prefill execution and in `release()`.
2. **Multi-row PLE host staging (`stagePLEBatch(tokens []int32) ([]int32, error)`):**
   - When `len(s.pleRowIDs) == 0`, return `nil, nil`.
   - Grow `s.pleStageHost` if `len(s.pleStageHost) < len(tokens)*int(c.PLE.HeadCount)*int(m.pleRowBytes)`.
   - Clone `prev := slices.Clone(s.plePrev)` (**do NOT mutate `s.plePrev` yet!**).
   - For each `r, tok := range tokens`:
     - Call `c.PLE.HashRows(s.pleRowIDs, tok, prev)`
     - Copy each head's `m.pleRowBytes` from `m.pleTable.Data` into
       `s.pleStageHost[(uint64(r)*uint64(c.PLE.HeadCount)+uint64(head))*stride : ...]`
     - Shift `prev`: `copy(prev, prev[1:]); prev[len(prev)-1] = tok`.
   - Upload `s.pleStageHost[:uint64(len(tokens))*uint64(c.PLE.HeadCount)*stride]`
     to `m.prefill.pleStaged`.
   - Return `prev, nil`; copy `prev` into `s.plePrev` **only after `m.event.Wait()` succeeds**.
3. **`Qwen4Session.Prefill(tokens []int32, final bool) ([]float32, error)`:**
   - Lock `m.stepMu`, validate `s.checkTokens(tokens)`, call `s.syncPrefillPlans()`.
   - Loop `for start := 0; start < len(tokens);`:
     - `n := min(m.prefillRows, len(tokens)-start)`
     - `last := final && start+n == len(tokens)`
     - If `n == 1`: execute `s.runStep(tokens[start], s.plan, last, false)` (zero
       extra prefill plan, bitwise identical to single-token decode!).
     - Else (`n > 1`):
       - Obtain `plan` from `s.prefillPlan(n)` (builds and caches `buildPrefillPlan(s, n, prefillLastLogit)`).
       - `nextPrev, err := s.stagePLEBatch(tokens[start : start+n])`
       - Upload `tokens[start : start+n]` to `m.prefill.tokens`.
       - `plan.Execute(m.stream, 0, uint32(s.position), last, m.event)` -> `m.event.Wait()`.
       - On error: `s.failed = errors.Join(err, m.stream.Synchronize())`, return `nil, s.failed`.
       - Commit `s.position += n` and `copy(s.plePrev, nextPrev)`.
     - `start += n`
   - If `!final`, return `nil, nil`.
   - If the last chunk had `n > 1`, download `m.act.logits` into `s.logits`
     (if `n == 1`, `runStep` already downloaded `s.logits`). Return `s.logits, nil`.
4. **Update `Qwen4Session.forward`, `PrefillLogits`, and add `ProfileChunk`:**
   - `forward(tokens)` delegates to `s.Prefill(tokens, true)`.
   - `ForwardTrace(tokens)` remains token-by-token via `s.plan`/`s.tracePlan` so
     per-layer 4-stream trace semantics stay exact.
   - `PrefillLogits(tokens)`: when `len(tokens) > 1 && m.prefillRows > 1`, run
     in batches of `min(len(tokens), maxSpecDraft, m.prefillRows)` using cached
     `s.logitsPlan` (`prefillAllLogits`) and download from `m.specLogits` via
     `DownloadFloatsAt`; for `n == 1` reuse `s.runStep(..., true, false)`.
   - Add `ProfileChunk(tokens []int32, final bool) ([]hip.OpTime, error)` on
     `Qwen4Session` and `Qwen4Runtime` (runs one `<= prefillRows` chunk with
     `plan.ExecuteProfiled` for Slice 6B prefill attribution).
5. **Update `engine/gpu/qwen4_runtime.go`:**
   - Export `NewQwen4RuntimeWithOptions(reader *gguf.Reader, model *qwen4exp.Model, capacity int, opts Options) (*Qwen4Runtime, error)`
     so CLI and tests can configure `PrefillChunk`, `EnableGraph`, and `KVType`
     in one open without reallocating.
   - Add `SetPrefillChunk(rows int) error`, `PrefillChunk() int`, and
     `DeviceArchitecture() string` on `*Qwen4Runtime`.
   - Keep `NewQwen4Runtime` and `NewQwen4RuntimeWithKVType` backward-compatible
     (default `PrefillChunk` = `min(defaultPrefillChunk, capacity)`).

### 3.4 Slice 5A Tests & Acceptance

Add to `engine/gpu/qwen4_test.go` and `engine/gpu/qwen4_real_test.go`:

1. **`TestQwen4GPUChunkedPrefillMatrix`** (4-layer synthetic fixture):
   - Compare single-token decode vs chunk sizes `1, 7, 17, 64` on a sequence
     containing PLE EOS reset tokens (`256`), spanning KV page boundaries (`16`),
     and spanning non-multiple-of-4 indexer tails:
     - Logits match CPU reference within `<= 1e-3` (`F32` KV) / `<= 5e-3` (`F16` KV)
       and agree on top-1 + 8-step greedy continuation.
   - Verify `PrefillLogits` (multi-row `prefillAllLogits`, e.g., `5` and `17`
     tokens) matches single-token `PrefillLogits` within `<= 1e-4`.
   - Verify cropped vs uncropped final layer (`blk.3`) matches within `<= 1e-4`.
   - Verify `SetPrefillChunk` invalidates cached plans cleanly and rejects
     excessive chunk sizes when UMA admission fails.
2. **`TestQwen4GPUChunkedPrefillEvictionBoundary`** (4-layer synthetic fixture):
   - Prefill `2053` tokens with chunk size `256` (crossing `2048` QSA eviction
     and `2052` compressed block boundary) and verify logits + top-1 match CPU
     reference within `<= 1e-3`.
3. **`TestRealQwen4ExpGPUPrefill`** (real `79 GiB` shards on `AI`, gated by
   `YUUKA_TEST_QWEN4_MODEL`):
   - Consistency matrix on a prompt containing `<|endoftext|>` (`248044`) and
     spanning multiple KV pages (`len >= 70`): compare token-by-token decode vs
     chunk sizes `17, 128, 512` (and `1024` on a `>= 1050`-token prompt) — verify
     top-1 match and greedy continuation parity, plus cropped vs uncropped
     `blk.47` logits `<= 1e-4`.
   - Long-context sparse eviction check: chunked prefill (`chunk=512`) of `2060`
     tokens (`> 2052`) followed by `4` decode steps, verifying finite logits,
     top-1 stability vs `chunk=256`, and `MemAvailable > 30 GiB`.

---

## 4. Slice 5B: `512`-Expert `kTileJ` Calibration & CLI Integration

### 4.1 `bench/hip/moe_sweep.cpp` & `backend/hip/dispatch.go`

1. **Extend `bench/hip/moe_sweep.cpp`:**
   - Add `iq3xxs` (`block_bytes=98, block_elems=256, YUUKA_DTYPE_IQ3_XXS`),
     `iq4xs` (`block_bytes=136, block_elems=256, YUUKA_DTYPE_IQ4_XS`),
     `iq4nl` (`block_bytes=18, block_elems=32, YUUKA_DTYPE_IQ4_NL`), and
     `q2_0` (`block_bytes=18, block_elems=64, YUUKA_DTYPE_Q2_0`).
   - Compute `row_bytes(width, dtype) = (width / block_elems(dtype)) * block_bytes(dtype)`
     and validate `width % block_elems(dtype) == 0`.
   - Ensure `fill_packed` writes valid finite FP16 scales for all new dtypes:
     - `iq3xxs`: FP16 scale at offset `0`;
     - `iq4xs`: FP16 scale at offset `0`;
     - `iq4nl`: FP16 scale at offset `0`;
     - `q2_0`: FP16 scale at offset `0`.
   - Add `--down-dtype <dtype>` (defaulting to `--dtype`) so mixed expert pairs
     (`iq3xxs` gate/up + `iq4nl` down, and `iq4xs` gate/up + `q2_0` down) can be
     benchmarked directly at `hidden=2560, ffn=640`.
   - Add `--compact` flag: allocates `offsets` (`experts * 4` B) and compact
     `assign_rows`/`assign_slots`/`assign_weights` (`rows * used * 4` B each,
     instead of `experts * rows * used * 4` B), and passes `offsets` in the
     compact buffer slot of the existing `yuuka_op` structs submitted to
     `yuuka_plan_add(plan, &op)` (matching `backend/hip/bridge/bridge.cpp` and
     `backend/hip/hip.go`):
     - `YUUKA_OP_MOE_ROUTE`: `op.buf[7] = offsets`
     - `YUUKA_OP_MOE_GATE_UP`: `op.buf[8] = offsets`
     - `YUUKA_OP_MOE_DOWN`: `op.buf[6] = offsets`
     - `YUUKA_OP_MOE_GATE_UP_Q8` / `YUUKA_OP_MOE_GATE_UP_MMQ`: `op.buf[9] = offsets`
     - `YUUKA_OP_MOE_DOWN_Q8` / `YUUKA_OP_MOE_DOWN_MMQ`: `op.buf[7] = offsets`
     (Remember to free `offsets` alongside the other per-row-count buffers.)
2. **Run sweep on `AI` (`gfx1151`) and calibrate `backend/hip/dispatch.go`:**
   - Run:
     ```bash
     for J in 16 32 64; do
       build/yuuka_moe_sweep --compact --route mmq \
         --dtype iq3xxs --down-dtype iq4nl \
         --experts 512 --used 10 --hidden 2560 --ffn 640 \
         --rows 16,64,128,256,512,1024,2048 --tile-j "$J"
       build/yuuka_moe_sweep --compact --route mmq \
         --dtype iq4xs --down-dtype q2_0 \
         --experts 512 --used 10 --hidden 2560 --ffn 640 \
         --rows 16,64,128,256,512,1024,2048 --tile-j "$J"
     done
     ```
   - Inspect measured total ms per `(rows, J)`. Note that at `512` experts and
     `top-10`, mean assignments per expert is `rows * 10 / 512` (`~10` at
     `512` rows, `~20` at `1024` rows, `~40` at `2048` rows) — half the bucket
     density of `qwen35moe` (`256` experts, `top-8`)!
   - Update `moeAssignmentTile(rows, experts, used int64) int64` (called by
     `SelectMoEPrefillPath`) with a dedicated measured `512`-expert table
     (`experts == 512 && used == 10`) **if and only if** the `AI` sweep measures a different
     winner than `moeTileTable`. Preserve the exact `256`-expert `qwen35moe`
     decisions unchanged. Record the measured table in Slice 6B's benchmark
     report and reference it in the `dispatch.go` doc comment (`AGENTS.md` §11.2).

### 4.2 CLI Integration (`cmd/yuuka/`)

1. **`cmd/yuuka/main.go`:**
   - Remove the `l.qwen4 != nil && backend == "hip"` rejection in
     `loadForExecution` (`main.go:139-141`).
   - Add `--graph` (`bool`, default `false`, `"enable HIP Graph decode replay with fallback"`)
     to both `runGenerate` and `runBench` and pass it into `buildEngine` ->
     `newHIPRuntime`.
   - Keep `l.generationOptions(...)` appending `l.qwen4.Config.PLE.EOSTokenID`
     (`248044`) when `!opts.IgnoreEOS`, so both `248046` and `248044` terminate
     `qwen4exp` generation on both CPU and HIP.
2. **`cmd/yuuka/backend_hip.go` & `cmd/yuuka/backend_nohi.go`:**
   - Update `newHIPRuntime(l *loadedModel, capacity int, format qwen35.KVFormat, chunk chunkSizeOption, graph bool) (engine.Runtime, error)`:
     - If `l.qwen4 != nil`:
       - Validate `chunk.rows > 0`.
       - Open `gpu.NewQwen4RuntimeWithOptions(l.reader, l.qwen4, capacity, gpu.Options{KVType: format.DType(), KVTypeSet: true, PrefillChunk: chunk.rows, EnableGraph: graph, GraphMinSteps: 1})` and return it.
     - If `l.qwen != nil`:
       - Export `gpu.NewWithOptions(reader, model, capacity, opts)` in
         `engine/gpu/runtime.go` (wrapping the existing `newRuntime`) so `qwen35`
         and `qwen35moe` also honor `--graph` (`EnableGraph: graph,
         GraphMinSteps: 1`) alongside `--kv-type` and `SetPrefillChunk`.
   - Update `backend_nohi.go` signature to match.
3. **Tests (`cmd/yuuka/main_test.go`, `cmd/yuuka/backend_hip_test.go`):**
   - Replace obsolete `TestQwen4HIPIsRejectedBeforeReadingPrompt` (`main_test.go:140`):
     - In `cmd/yuuka/backend_hip_test.go` (`//go:build hip && linux`): test
       `yuuka run --backend hip` (both `--graph=false` and `--graph=true`) and
       `yuuka bench --backend hip` on `fixture.WriteTinyQwen4Exp4Layer`,
       asserting output parity with `--backend cpu`.
     - In `cmd/yuuka/backend_nohi_test.go` (`//go:build !hip || !linux`): assert
       `--backend hip` returns `"HIP backend is not built"`.
4. **Slice 5B `AI` Smoke Check:**
   - Run `yuuka run --backend hip --graph --model /data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --chat --prompt "What is 2 + 2?" --max-tokens 64`
     and `yuuka bench --backend hip --graph --model ... --prompt-tokens 512 --decode-tokens 32 --warmup 1 --reps 1`
     on `AI` and verify clean output and stop behavior.

---

## 5. Slice 6A: Serving Integration & `yuuka-server`

### 5.1 `serving/backend_qwen4exp.go` (CPU Reference Serving Backend)

Mirror `serving/backend_qwen35.go`:

- Define `Qwen4ExpBackend` (`model *qwen4exp.Model`, `pool *qwen4exp.KVPool`,
  `alloc *memory.Allocator`, `key string`).
- Constructors:
  - `NewQwen4ExpBackend(model *qwen4exp.Model, key string, blocks, blockSize int) (*Qwen4ExpBackend, error)`
  - `NewQwen4ExpBackendWithFormat(model *qwen4exp.Model, key string, blocks, blockSize int, format memory.KVFormat) (*Qwen4ExpBackend, error)`
    - Validate `model != nil`, create `memory.NewAllocator(blocks, blockSize)`
      and `qwen4exp.NewKVPool(model.Config, blocks, blockSize, format)` (which
      validates `blockSize % ratio == 0` for all QSA layers and supports `F16`,
      `F32`, and `Q8_0` main KV with `F16`/`F32` compressed indexer keys).
- Implement `serving.Backend`:
  - `KVFormat() memory.KVFormat`, `ModelKey() string`, `VocabSize() int`,
    `BlockSize() int`, `Allocator() *memory.Allocator`
  - `NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error)`:
    - If `position != 0 && len(state) == 0`, return explicit error.
    - `st, err := qwen4exp.NewPagedState(b.model.Config, b.pool, table, capacity)`
    - `st.SetPos(position)`
    - If `len(state) > 0`: `st.Restore(state)` (validates `YQ4S` v1 magic,
      version, exact size, and `tail.length == position % ratio`).
    - Return `&qwen4ExpSequence{model: b.model, state: st}`.
  - `CopyBlock(dst, src int) error`: `return b.pool.CopyBlock(dst, src)` (copies
    both main KV pages and compressed QSA indexer pages).
  - `Close() error`: `return nil`.
- `qwen4ExpSequence` implements `serving.Sequence`:
  - `Prefill(tokens, final)` -> `s.model.Prefill(tokens, s.state, final)`
  - `Decode(token)` -> `s.model.Step(token, s.state)`
  - `Snapshot()` -> `return s.state.Snapshot(), nil`
  - `Close()` -> `return nil`.

### 5.2 `serving/backend_qwen4exp_hip.go` (`//go:build hip && linux`)

Mirror `serving/backend_hip.go`:

- Define `Qwen4ExpGPUBackend` (`model *gpu.Qwen4Model`, `key string`, `graph bool`).
- Constructors:
  - `NewQwen4ExpGPUBackend(reader *gguf.Reader, model *qwen4exp.Model, key string, blocks, blockSize, prefillChunk int, graph bool) (*Qwen4ExpGPUBackend, error)`
  - `NewQwen4ExpGPUBackendWithKV(reader *gguf.Reader, model *qwen4exp.Model, key string, blocks, blockSize, prefillChunk int, graph bool, kvType tensor.DType) (*Qwen4ExpGPUBackend, error)`
    - Calls `gpu.OpenQwen4(reader, model, gpu.Options{Blocks: blocks, BlockSize: blockSize, PrefillChunk: prefillChunk, EnableGraph: graph, GraphMinSteps: 1, KVType: kvType, KVTypeSet: true})`.
- Implement `serving.Backend`:
  - `ModelKey()`, `VocabSize() int`, `BlockSize() int`, `Allocator() *memory.Allocator`,
    `GPUModel() *gpu.Qwen4Model`, `CopyBlock(dst, src)` (`b.model.CopyBlock(dst, src)`
    — copies `poolK`, `poolV`, AND `poolIdx`), `Close()`.
  - `NewSession(table, capacity, position, state)` -> `b.model.NewSession(table, position, state, gpu.SessionOptions{Capacity: capacity, EnableGraph: b.graph, GraphMinSteps: 1})` wrapped in `qwen4GPUSequence`.
- `qwen4GPUSequence` implements `serving.Sequence`:
  - `Prefill(tokens, final)` -> `s.session.Prefill(tokens, final)`
  - `Decode(token)` -> `s.session.Decode(token)`
  - `Snapshot()` -> `s.session.Snapshot()`
  - `Close()` -> `s.session.Close()`.

### 5.3 `cmd/yuuka-server/` Integration

1. **Architecture-neutral model wrapper (`loadedServerModel` in `cmd/yuuka-server/backend.go`):**
   - Replace direct `*qwen35.Model` dependency in `cmd/yuuka-server/main.go`
     with:
     ```go
     type loadedServerModel struct {
         arch              string
         contextLength     int
         vocabSize         int
         defaultStopTokens []int32
         qwen35            *qwen35.Model
         qwen4             *qwen4exp.Model
     }
     ```
   - Dispatch on `reader.String("general.architecture")`:
     - `qwen35.Architecture`, `qwen35.MoEArchitecture` -> `qwen35.Load(reader)`
     - `qwen4exp.Architecture` -> `qwen4exp.Load(reader)` with
       `defaultStopTokens: []int32{int32(m.Config.PLE.EOSTokenID)}` (`248044`).
   - Update `newBackend(reader, loaded, cfg)` and `newHIPBackend(reader, loaded, cfg)`
     (and `backend_nohi.go`) to instantiate `Qwen4ExpBackend` / `Qwen4ExpGPUBackend`
     when `loaded.qwen4 != nil`.
   - Note on `--block-size`: default `16` is already divisible by `4`. If a user
     passes a non-divisible block size (e.g., `15`), `NewKVPool`/`OpenQwen4`
     fails explicitly at startup.
2. **Stop tokens & chat rendering in `cmd/yuuka-server/main.go`:**
   - In `handleChat`, pass `StopTokens: append(slices.Clone(s.model.defaultStopTokens), req.StopTokenIDs...)`
     into `serving.Request` so both `<|im_end|>` (`248046`, added by
     `serving.generationTask` from `tok.EOSToken()`) and `<|endoftext|>`
     (`248044`) stop `qwen4exp` responses cleanly, while preserving any
     client-supplied `stop_token_ids`.
   - `s.tokenizer.RenderChat` already renders `qwen4exp` chat templates and
     thinking blocks (`EnableThinking` / `chat_template_kwargs.enable_thinking`).
   - Update `--kv-type` flag help string to include `qwen4exp` (`f16`, `f32`, or
     `q8_0`; compressed QSA indexer keys automatically use `f16` for `f16`/`q8_0`
     and `f32` for `f32`).
   - Expose `s.model.arch`, `s.model.vocabSize`, and `s.contextSize` in
     `/healthz` and `/v1/models` unchanged.

### 5.4 Slice 6A Tests & Acceptance

1. **`serving/qwen4_test.go` (CPU) & `serving/qwen4_gpu_test.go` (`//go:build hip && linux`):**
   - Using `fixture.WriteTinyQwen4Exp4Layer` (`blockSize = 16`, `blocks = 48`):
     1. **Concurrent interleaved requests match isolated runs** (`MaxActive: 3`,
        `PrefillChunk: 5`, `graph: true` on HIP), asserting identical generated
        tokens/text and `KV.Used == 0`.
     2. **Prefix cache hit + COW `CopyBlock` + `YQ4S` restore across page & QSA
        boundaries:**
        - Test exact-hit and extended-prefix reuse where the cached prefix length
          is **not** a multiple of `4` and crosses a `16`-token page boundary
          (e.g., `17` or `19` tokens -> partial main-KV page + non-empty `idxTail`
          + completed `poolIdx` blocks on page 0).
        - Assert cached continuation matches cold run token-for-token and
          `Prefix.Hits >= 2`.
        - Verify `CopyBlock` copied both main KV and compressed indexer tracks
          (forking two continuations off the same cached prefix matches cold runs).
     3. **Cancellation releases all blocks & leaks zero goroutines**
        (`Allocated == Released`, `KV.Used == 0`, `Active == 0`).
     4. **Repeated request cycles do not grow memory** (`KV.Used == 0`,
        `Allocated == Released`, and on HIP `GPUModel().Allocations()` constant
        across 12 cycles).
2. **`cmd/yuuka-server/main_test.go`:**
   - Add `TestQwen4ServerChatCompletionsAndStream` using the 4-layer `qwen4exp`
     fixture: verify `/healthz` (`architecture: "qwen4exp"`), `/v1/models`,
     non-streaming `/v1/chat/completions`, SSE `stream: true` (`data: [DONE]`),
     and dual stop token handling (`defaultStopTokens` includes `PLE.EOSTokenID`).

---

## 6. Slice 6B: Official `gfx1151` Benchmark Report, Upstream Docs, and Full Regression Gate

### 6.1 Official Benchmark Report: `docs/benchmarks/qwen3.8_flash_next_iq3_s.md`

Follow `docs/benchmarks.md` exact section order and metadata requirements
(compare `docs/benchmarks/qwen3.6_35b_a3b.md` as a style template):

1. Title: `# Qwen3.8-Flash-Next (qwen4exp) benchmark`
2. Objective and status paragraph (date, full 40-hex commit, gates, single
   measurement session on `gfx1151`).
3. `## Environment and protocol`:
   - Full model file names for **both** shards + lowercase 64-hex SHA-256
     digests (compute once on `AI` via `sha256sum /data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000*.gguf`).
   - Total model bytes (`79` GiB: shard 1 + shard 2) and parameter count reported
     by `strix-llama.cpp`.
   - `qwen4exp` architecture summary (48 layers: 36 GDN + 12 QSA, 4-stream HC,
     `blk.1` PLE, 512 experts, top-10, `ffn=640`, `shared_ffn=1280`), per-tensor
     quantization summary, device (`Radeon 8060S`, `gfx1151`), ROCm/HIP/clang,
     host/kernel/power/Go, full `yuuka` commit, and exact `strix-llama.cpp`
     commit + build flags (`-ngl 99 -b 512 -ub 512`, F16 KV, greedy).
4. `## Correctness gates`:
   - Record exact commands and measured outputs on the same commit:
     - `ctest --test-dir build --output-on-failure` (`16/16`)
     - `TestRealQwen4ExpCPUAlignment` (native + fp32 top-1, max logit delta, max layer rel RMS)
     - `TestRealQwen4ExpGPUDecode` (GPU/CPU trace RMS, `16/16` greedy match, bitwise graph parity)
     - `TestRealQwen4ExpGPUPrefill` (chunk consistency matrix + `blk.47` crop bound + `> 2052` eviction)
     - `go build ./...`, `go vet -tags hip ./...`, `go test -race -tags hip ./...`
5. `## Matched release comparison`:
   - Single request, F16 KV, `chunk = 512`, greedy, `1` warmup + `3` reps (medians)
     at prompt lengths **`128`, `512`, `2048`, `8192`** (decode `64` or `128`
     tokens, matching both engines):
     - Report `yuuka` prefill tok/s, TTFT, direct decode tok/s, **HIP Graph
       decode tok/s**, `strix-llama.cpp` prefill & decode tok/s, ratios, and
       peak RSS / `VmHWM` / `MemAvailable`.
     - Note clearly how `strix-llama.cpp` offloads or maps `per_layer_token_embd.weight`
       so the comparison is transparent and apples-to-apples.
6. `## Prefill attribution` & `## Decode attribution`:
   - Profile one `128`-row chunk, one `512`-row chunk (`ProfileChunk`), and one
     decode step (`ProfileStep`) on the real model, reporting per-stage ms and
     share (dense GEMM, `moe_gate_up_mmq`, `moe_down_mmq`, `recurrent_chunk`,
     `qsa_select`/`qsa_attention`, `hc_*`, `ple_*`, `lm_head`).
7. `## Assignment tile`:
   - Record the Slice 5B `yuuka_moe_sweep --compact --route mmq` `(rows, J=16/32/64)`
     ms table for `(iq3xxs, iq4nl)` and `(iq4xs, q2_0)` at `(512, 10, 2560, 640)`.
8. `## Serving prefix-cache TTFT`:
   - Measure cold prefill vs cached prefix-increment TTFT (e.g., `512`-token
     shared system prefix + `64`-token user turn on `yuuka-server` or a dedicated
     benchmark test against `serving.Manager` with `Qwen4ExpGPUBackend`) and
     report peak memory and KV block counts.
9. `## Decisions and rejected routes`:
   - Tiered `51.04 GiB` device / `26.82 GiB` host-mmap PLE residency,
   - `16 MiB` bounded weight upload staging,
   - Compact 3-pass `512`-expert binning vs `60 MiB` dense buckets,
   - `blk.47` final-row cropping (with measured chunk TTFT delta),
   - `512`-expert `kTileJ` choice,
   - Opt-in HIP Graph replay (`14.4` -> `23.1 tok/s`).
10. `## Reproduction` & `## Known limits`.

### 6.2 Upstream Documentation Updates

Update in the same commit as the benchmark report (**NEVER** mention or link
`docs/qwen3.8flash/`):

- `docs/benchmarks.md`: add `Qwen3.8-Flash-Next` entry to the Model reports table.
- `docs/README.md`: update `qwen4exp` status (CPU reference + HIP chunked
  prefill, decode, HIP Graph, CLI, and `yuuka-server` with prefix caching) and
  link `benchmarks/qwen3.8_flash_next_iq3_s.md`.
- `docs/gguf.md`: update `qwen4exp` row in the supported architectures table to
  `CPU reference, HIP`.
- `docs/kernels.md`: document `qwen4exp` chunked prefill path, `blk.47` cropping,
  compact `512`-expert binning, and the `512`-expert `kTileJ` dispatch rule
  (linking to `benchmarks/qwen3.8_flash_next_iq3_s.md`).
- `docs/serving.md`: document `qwen4exp` serving backends, dual-track `CopyBlock`
  (main KV + compressed QSA indexer), `YQ4S` v1 prefix snapshots, `block_size % 4 == 0`,
  and dual stop tokens (`<|im_end|>`, `<|endoftext|>`).
- `docs/testing.md`: add the `qwen4exp` chunked prefill and serving tests to §3.

---

## 7. Final Full Acceptance Checklist (`AI` Container)

Run on `AI` (`kurfuerst@192.168.254.101`, port `11022`, `gfx1151`):

```bash
# 1. Native Release build (0 warnings) & full CTest suite
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# 2. Full Go build, vet, and race-enabled tests (CPU + HIP, including qwen35/qwen35moe)
GO=/home/kurfuerst/yuuka-bench-bfd36c0/go-debs/usr/lib/go-1.24/bin/go
$GO build ./...
$GO build -tags hip ./...
$GO vet ./...
$GO vet -tags hip ./...
$GO test -race ./...
$GO test -race -tags hip ./...

# 3. Real 79 GiB GPU decode & chunked prefill acceptance gates
YUUKA_TEST_QWEN4_MODEL=/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  $GO test -v -timeout 20m -tags hip ./engine/gpu -run '^TestRealQwen4ExpGPU(Decode|Prefill)$'

# 4. Hygiene & isolation checks (local)
gofmt -l $(find . -name '*.go' -not -path './vendor/*')
git diff --check
! grep -rn "qwen3.8flash" docs/ --exclude-dir=qwen3.8flash
```

All commands above must exit `0` with zero skipped GPU tests on `AI`, zero CJK
characters in repository diffs, and zero mentions of `docs/qwen3.8flash/` outside
`docs/qwen3.8flash/`.
