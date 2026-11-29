# Qwen3.8-Flash-Next (`qwen4exp`) adaptation design

## 1. Scope and target baseline

This document describes the module-level architecture and design rationale for adapting **Qwen3.8-Flash-Next** (`general.architecture = qwen4exp`) to `yuuka` on AMD `gfx1151` APUs.

- **Target model and quantization:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`79 GiB` across two GGUF shards: a `~52 GiB` backbone shard and a `~27 GiB` per-layer n-gram embedding shard, totaling 1,224 tensors across 48 decoder blocks).
- **Functional scope:** Text-only single-request inference (`yuuka` CLI) and paged continuous-batching serving (`yuuka-server`) across both the CPU reference oracle and the `gfx1151` HIP backend, covering prefill, decode, prefix caching, and session state snapshots.
- **Deferred out of initial scope:** Multimodal vision projection (`mmproj`) and the standalone Multi-Token Prediction (`mtp`) draft head. Both are loosely coupled to the text decoder backbone and remain separate extensions once text generation is validated.
- **Verification environment:** All builds, unit tests, native kernel tests, numerical comparisons, and end-to-end runs execute inside the `gfx1151` `AI` container (`117 GiB` visible unified memory, `~111 GiB` available, `0` swap), where the target shards and a reference runtime over the same GGUF reside.

---

## 2. Architectural rationale: dedicated adapter plus stateless sub-layer primitives

`Qwen3.8-Flash-Next` shares individual building blocks with `qwen35` and `qwen35moe` (byte-level BPE pre-tokenization, Gated DeltaNet linear attention, top-k routed experts with a sigmoid-gated shared expert, and paged KV blocks), but its block-level dataflow and state invariants differ fundamentally:

1. **Inter-layer state width and residual wiring:** Rather than carrying a single `2,560`-element hidden vector normalized with `attn_norm`, `post_attention_norm`, and `output_norm`, `qwen4exp` carries **four parallel `2,560`-element streams (`10,240` values per token)** connected through learned low-rank dynamic read and write gates (Hyper-Connections), ending in a read-only stream merge before an untied LM head.
2. **Per-Layer Embedding (PLE) n-gram injection:** Block `1` (the second layer) hashes bigram and trigram token contexts into a `27 GiB` lookup table (`[160, 320001536]`) and injects gated, dilated-convolved features into all four residual streams.
3. **Qwen Sparse Attention (QSA):** Every fourth layer (12 layers total) pairs `24:2` grouped-query attention (`head_dim = 256`) with a separate 4-head Indexer (`head_dim = 128`) that compresses 4-token history blocks and dynamically selects up to `512` blocks (`2,048` positions) plus the open tail per query.
4. **Recurrent output gating:** The 36 Gated DeltaNet layers (`16` Q/K groups, `48` V heads, `state_size = 128`) gate their per-head RMSNorm output with `sigmoid(z)` rather than `silu(z)`.

```mermaid
flowchart TD
    Tok["Token IDs"] --> Emb["Token Embedding (2560, IQ4_XS)"]
    Emb --> Replicate["Replicate into 4 Residual Streams (4 x 2560)"]
    Replicate --> PLE["Layer 1 Only: PLE 16-Head N-Gram Lookup + Gating + Dilated Conv1D"]
    PLE --> HC1["HC Read Gate: 4-Stream RMSNorm + Low-Rank Read Mix (10240 -> 320 -> 10240 -> 2560)"]
    HC1 --> Sub1["Sequence Mixer: Gated DeltaNet (36 layers, Sigmoid Gate) or QSA Sparse Attention (12 layers)"]
    Sub1 --> HC1W["HC Write Gate: 4-Way Scaled Residual Add back to 4 Streams"]
    HC1W --> HC2["HC Read Gate: 4-Stream RMSNorm + Low-Rank Read Mix (-> 2560)"]
    HC2 --> MoE["MoE Block: 512 Routed Top-10 + Sigmoid-Gated Shared Expert (width 640)"]
    MoE --> HC2W["HC Write Gate: 4-Way Scaled Residual Add back to 4 Streams"]
    HC2W --> FinalHC["Final Output HC Read-Only Mix (10240 -> 2560)"]
    FinalHC --> LMHead["Untied LM Head (Q6_K -> 248320 Logits)"]
```

### Why isolate `qwen4exp` while extracting pure sub-layer primitives

- **Why a separate model adapter is required:** `qwen35moe` fits cleanly inside the `qwen35` adapter because only the FFN block changes while single-stream norms, residuals, attention, and session state remain identical. Folding 4-stream Hyper-Connections, PLE tables, QSA indexer caches, and missing `attn_norm`/`post_attention_norm`/`output_norm` tensors into `qwen35` would entangle every loader, scratch allocator, and planner invariant with conditional branches and risk regressions on validated `qwen35` and `qwen35moe` paths.
- **Why sub-layer operators must decouple from residual updates:** Current `qwen35` CPU and GPU sub-layers bundle input `RMSNorm` and output residual addition (including decode epilogue residual fusion) inside the attention, recurrent, and MoE routines. Refactoring reusable sub-layer primitives so they **consume a prepared `2,560`-wide input buffer and write a `2,560`-wide sub-layer output buffer** lets each architecture wire its own residual topology externally: `qwen35` and `qwen35moe` keep single-stream `RMSNorm` + residual addition, while `qwen4exp` wraps the same recurrent and MoE math with 4-stream Hyper-Connection read and write gates.
- **Why upper runtime and serving layers stay unchanged:** `engine` and `serving` already depend on model-agnostic runtime and paged-sequence interfaces. Isolating architecture differences below those interfaces leaves request scheduling, block allocation, sampling, and SSE streaming untouched.

---

## 3. Module changes and design logic

### 3.1 Tensor formats and role-scoped capability validation

In the current codebase, `F32`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, and MoE `IQ2_S`/`IQ3_S` are already supported on both CPU and HIP. Inspecting all 1,224 tensors of `GSQ-RCO-IQ3_S` shows that the remaining unsupported dtypes appear in strictly partitioned tensor roles rather than uniformly across the model.

| Tier | DTypes | Roles in `GSQ-RCO-IQ3_S` | Required execution surface |
| --- | --- | --- | --- |
| **Tier 1: Native `BF16`** | `BF16` | 484 tensors: all HC read/write projections, MoE routers, shared-expert gates, QSA indexer projections, PLE key/value projections, and `ssm_alpha`/`ssm_beta` | GGUF block layout, CPU reference, HIP decode GEMV, and HIP prefill GEMM |
| **Tier 2: 4-bit non-linear `IQ4` family** | `IQ4_NL`, `IQ4_XS` | Token embedding (`IQ4_XS`), `27 GiB` PLE table (`IQ4_NL`), selected dense Q/K/QKV/gate and shared-expert matrices, and 39 routed-expert down layers (`IQ4_NL`) | GGUF/CPU decoding, row gather, HIP streaming decode GEMV, FP16-operand WMMA dense prefill GEMM, and HIP MoE selected/Int8-WMMA expert kernels |
| **Tier 3: Expert-only low-bit types** | `IQ3_XXS`, `Q2_0` (plus existing `IQ2_S`, `IQ3_S`) | 17 routed-expert `gate/up` layers (`IQ3_XXS`) and 9 routed-expert `down` layers (`Q2_0`, a 64-element, 18-byte linear 2-bit block: `((int)q - 1) * d` mapping `00..11` to `-1, 0, +1, +2`) | GGUF/CPU row decoding and HIP MoE selected/Int8-WMMA expert kernels only |

**Design logic:**
- **Native `BF16` instead of load-time expansion to `F32`:** `BF16` conversion to `F32` is an exact 16-bit shift. Supporting `BF16` natively across `484` tensors preserves the repository rule against expanding weights, halves memory footprint and read traffic for every control and router projection, and requires minimal decoder logic.
- **Shared codebook across `IQ4_NL` and `IQ4_XS`:** Both formats decode through the same 16-entry non-linear lookup table (`IQ4_XS` adds 6-bit sub-block scales over a 256-element super-block). Implementing them together covers embeddings, PLE gathers, dense projections, and expert down-projections in one coherent mechanism: dense projections use FP16-operand WMMA in prefill without introducing a dense int8 MMQ path, while routed-expert matrices plug into the grouped Int8 WMMA MoE pipeline alongside the existing IQ codebooks.
- **No redundant dense GEMM kernels for `IQ3_XXS` and `Q2_0`:** Neither `IQ3_XXS` nor `Q2_0` appears in any dense projection or LM head. Restricting their device support to MoE expert decoders (following the existing `HIPMoESupported` boundary used for `IQ2_XXS`/`IQ2_S`/`IQ3_S`) eliminates dead kernel surface while keeping capability checks fail-fast: any model that places an expert-only dtype in a dense matrix fails explicitly during plan validation.

---

### 3.2 Model loader and tiered UMA memory residency

**Module responsibilities:**
- Add a dedicated `qwen4exp` configuration and model loader that validates `qwen4exp.*` metadata (`hyper_connection.*`, `attention.indexer.*`, `attention.compress_ratios`, `ple.*`, and MoE dimensions) and binds the exact `hc_attn_*`, `hc_ffn_*`, `output_hc_*`, `ple_*`, `indexer.*`, and untied `output.weight` tensors.
- Separate weight placement in the GPU memory planner into **device-resident backbone weights** and **host-mapped on-demand staged PLE weights**, paired with an upfront memory budget check before allocation.

**Design logic:**
- Although the `79 GiB` model technically fits inside `111 GiB` of available UMA memory, uploading the `27 GiB` PLE shard (`per_layer_token_embd.weight`, `[160, 320001536]` `IQ4_NL`, `90` bytes per row) into persistent `hipMalloc` memory would waste a quarter of system memory and stall startup for a table from which each token reads only **16 rows (`1,440` bytes)**—at most `8,192` rows (`~720 KiB`) across a 512-token prefill chunk.
- Keeping the `~52 GiB` backbone shard resident in device allocations preserves full memory bandwidth for per-token matrix multiplications, while keeping the `27 GiB` PLE shard in a read-only host `mmap` and copying only the matched compressed rows per step/chunk into a small fixed device staging buffer leaves over `30 GiB` of headroom for `64K–256K` paged KV pools, indexer caches, recurrent states, and prefill workspaces on a zero-swap host.

---

### 3.3 Four-stream Hyper-Connections (HC) module

**Module responsibilities:**
- Expand inter-layer activation buffers in both the CPU state and GPU decode/prefill scratch from `hidden` (`2,560`) to `4 × hidden` (`10,240`).
- Provide dedicated grouped normalization, read-mix, and write-inject operators for pre-attention, pre-MoE, and final output mixing.

**Design logic:**
- Before each sub-layer, the four streams are independently RMS-normalized along `2,560` channels using `[2560, 4]` norm weights (GGUF conversion already folds `(1 + w)` into every `hc_*_norm`, `ple_norm_*`, `indexer.*_norm`, and `attn_*_norm` tensor, so all norms apply standard `rms_norm(x) * w` without adding `1`). A low-rank projection (`10,240 -> 320` scaled by `1/4` with `SiLU`, then `320 -> 10,240` with `sigmoid`) produces elementwise read gates whose stream-averaged product `mean_s(xn_s * sigmoid(gate_s))` yields the `2,560`-wide sub-layer input. Simultaneously, a `10,240 -> 4` projection (`2 * sigmoid(inject / 4)`) produces four scalar write gates per token that scale the sub-layer output back into each of the four residual streams (`residual_s + w_s * block_out`). The final `output_hc_*` stage applies the same read-mix without writeback (over `1` row for decode / cropped prefill, or `rows` rows for `prefillAllLogits` speculative verification) before the untied LM head.
- Because the sub-layer output fans out into four differently scaled residual streams rather than adding `1:1` into a single vector, the GPU planner bypasses `qwen35`'s fused projection+residual epilogue on `qwen4exp` and writes sub-layer outputs to temporary buffers consumed by a lightweight fused 4-stream writeback kernel. Keeping low-rank HC projections on existing GEMV/GEMM paths and fusing only the elementwise stream gating keeps kernel count low without custom matrix kernels.

---

### 3.4 Gated DeltaNet recurrent module adaptation

**Module responsibilities:**
- Parameterize the gated RMSNorm activation across the CPU reference, the fused per-token decode kernel, the unfused fallback operator, and the chunked prefill norm-gate kernel so the planner selects `SiLU` for `qwen35`/`qwen35moe` and `Sigmoid` for `qwen4exp`.
- Allocate dedicated prefill preparation scratch when building MoE recurrent plans rather than aliasing dense FFN activation buffers.

**Design logic:**
- `qwen4exp`'s 36 recurrent layers use `16` Q/K groups, `48` V heads (`inner_size = 6,144`), `conv_kernel = 4`, and `state_size = 128` (`conv_dim = 10,240`, `qk_dim = 4,096`). Because `state_size == 128` and the channel dimensions remain multiples of `256`, Yuuka's register-resident decode recurrence and split-register prefill recurrence apply directly without changing state layout or GGUF V-head ordering (`head % groups`).
- Only two assumptions from `qwen35` break and must be generalized: (1) hardcoded `silu(z)` output gating, which would corrupt every recurrent layer if left unchanged, and (2) prefill `gdn_prepare_splitreg` borrowing `qwen35`'s wide dense `ffnGate` buffer, which does not exist at sufficient width in an MoE model (`expert_ffn = 640`). Also, `ssm_beta` and `ssm_alpha` have width `48` stored as `BF16` rather than `32`-wide `Q8_0`, so they route through standard `BF16` projections instead of the `qwen35`-specific `32`-output `Q8_0` pair kernel.

---

### 3.5 Per-Layer Embedding (PLE) n-gram module

**Module responsibilities:**
- Compute deterministic 64-bit bigram and trigram hash IDs (8 heads each, 16 lookups total) using the GGUF `ple.layer_multipliers`, `ple.head_vocab_sizes`, and `ple.head_offsets` tables: `mixed_n = (ctx[0] * m[0]) ^ ... ^ (ctx[n-1] * m[n-1])` and `row = (mixed_n % vocab[h]) + offset[h]`. Missing predecessors before sequence start map to `eos = 248044` (`ple.eos_token_id`), and any predecessor at offset `s >= 1` equal to `248044` resets itself and all earlier offsets to `248044`, while `ctx[0]` (the current token) is never cut by itself.
- Stage and decode the 16 `IQ4_NL` rows (`16 × 160 = 2,560` floats per token), project per-stream keys (`2,560 -> 10,240`) and shared values (`2,560 -> 2,560`), apply per-stream `ple_norm_key` and `ple_norm_query` RMSNorms, compute the per-stream scaled dot product and **signed-square-root sigmoid gate** `gate_s = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` where `s = dot(key_s, query_s) / sqrt(2560)`, broadcast the value across all 4 streams (`gated_s = gate_s * value`), apply per-stream `ple_norm_conv` RMSNorm, run causal dilated depthwise 1D convolution (`ple_conv1d.weight`, stored as `F16` `[4, 10240]` and cast to `F32`, `kernel = 4, dilation = 3`) followed by `SiLU`, and add **both `gated` and `conv_out`** into the four residual streams (`hidden + gated + conv_out`) at `blk.1`.

**Design logic:**
- Hashing token IDs on the host (where prompt and decode token IDs already live in Go) avoids uploading `27 GiB` of table data or large offset tables just to locate 16 rows per token: the host computes the exact row indices, stages the compact `90`-byte `IQ4_NL` rows into a fixed-address device staging buffer, and lets the GPU perform dequantization, `BF16` projections, gating, normalization, and dilated convolution on the device stream. During single-token decode with HIP Graph replay, updating this fixed-address `1,440`-byte staging buffer right alongside the dynamic `(token, position)` parameter buffer before graph launch keeps the captured graph completely intact.
- Because `kernel = 4` with `dilation = 3` spans offsets `{0, -3, -6, -9}`, each active sequence must carry a **9-position rolling convolution history** (`9 × 10,240` floats) plus the **2 preceding token IDs** across chunked prefill boundaries, decode steps, and prefix-cache snapshots.

---

### 3.6 Qwen Sparse Attention (QSA) and dual-track paged cache

**Module responsibilities:**
- Execute main `24 Q / 2 KV` gated attention (`head_dim = 256`, `rope_dim = 64`) alongside a separate Indexer (`4 Q / 1 K`, `head_dim = 128`).
- Maintain a **paged Indexer cache** synchronized with the main paged KV allocator and block table, plus per-session tail state for incomplete 4-token blocks.
- Score completed 4-token history blocks per query, select up to `512` blocks (`indexer.top_k = 2,048` positions at compression ratio `4`) plus the uncompressed tail (`< 4` tokens), and run sparse paged attention over the selected logical positions.

```mermaid
flowchart LR
    In["Sub-layer Input (2560)"] --> MainQKV["Main Q (24x256x2), K (2x256), V (2x256)"]
    In --> IdxQK["Indexer Q (4x128), Raw Indexer K (1x128)"]
    MainQKV --> PagedKV["Paged Main KV Pool (F16 / F32 / Q8_0)"]
    IdxQK --> Compress["Every 4 Tokens: Mean(Raw K) -> KNorm -> Block-Start RoPE"]
    Compress --> IdxPool["Paged Indexer Block-Key Cache + Open Tail (<4 Raw K)"]
    IdxQK --> Select["4-Head Positive Score Sum -> Top-512 Full Blocks + Open Tail"]
    IdxPool --> Select
    Select --> PosList["Selected Logical Positions per Query"]
    PagedKV --> SparseAttn["Sparse Paged GQA + Output Gate"]
    PosList --> SparseAttn
```

**Design logic:**
- **Exact indexer RoPE, compression order, and block scoring:** `indexer.q_proj` (`4 × 128`) receives `indexer.q_norm` and standard RoPE using the same `rope_dim = 64` and `freq_base = 1e7` as main attention. On the key path, four consecutive raw indexer keys are averaged *before* `indexer.k_norm` and RoPE (`rope_dim = 64`) at the block's starting token position. Reordering norm or RoPE ahead of the mean alters block rankings once visible context reaches `2,052` tokens (`floor((p + 1) / 4) = 513` full blocks, the first point where top-`512` eviction occurs; positions `0..2,050` keep all `<= 512` full blocks plus the `(p + 1) % 4` open tail). Each visible full block is scored by summing rectified per-head dot products `sum_{h=0..3} ReLU(dot(q_h, k_block))`. Even below `2,052` tokens, the indexer cache must still be populated on every step so subsequent tokens cross the `2,052` boundary seamlessly.
- **Strip-bounded scoring scratch at `256K` context:** Scoring `65,536` blocks against a `512`–`1,024` row prefill chunk would materialize `512 MiB`–`1 GiB` if all `[4 heads × n_blocks × rows]` intermediates were expanded at once. Evaluating prefill query rows in bounded strips (fusing the 4-head ReLU reduction and capping each strip at its highest causally visible block) bounds indexer scratch to a few MiB even at `256K` context.
- **Why history KV cannot be evicted and why Indexer keys share block paging:** A block skipped by token `t` can be selected again by token `t + 1`, so full paged main KV and compressed indexer keys must remain resident for the sequence lifetime. Requiring `block_size` to be a positive multiple of `4` (satisfied by the default `block_size = 16`, storing 4 compressed indexer blocks per KV page) lets `Allocator` and `CopyBlock` manage both caches under one block table without a second allocator.
- **Why QSA uses a dedicated sparse paged kernel instead of dense `attention_wmma`:** Yuuka's dense FP16 WMMA prefill kernel assumes `4:1` (or `8:1` F16) head ratios and contiguous causal key tiles, whereas QSA uses a `12:1` ratio (`24` Q heads per `2` KV heads) over non-contiguous 4-token blocks selected independently per query row. Consuming a compact selected-block index list directly in a sparse paged attention operator avoids materializing a `[rows × context_length]` dense mask at `256K` context while mapping each selected 4-token block cleanly through `block_table`.

---

### 3.7 Sparse MoE (`512` experts, top-`10` + shared expert): dynamic routing on static GPU plans

**Module responsibilities:**
- Execute token-dependent `512`-expert top-`10` routing plus one sigmoid-gated shared expert (`hidden = 2,560`, `expert_ffn = shared_ffn = 640`) entirely through static host launch grids and device-side indirect addressing, keeping plans asynchronous and HIP-Graph capturable.
- Split decode (`M = 1`) and prefill (`M > 1`) onto opposite scheduling axes: **slot-centric selected-expert decode** for single tokens and **expert-centric inverted binning with Int8 WMMA weight reuse** for prompt chunks, writing the combined MoE result into a sub-layer scratch buffer for 4-stream HC writeback.
- Relax the MoE Int8 WMMA input-width alignment rule to admit `expert_ffn = 640`, add `IQ3_XXS`, `IQ4_NL`/`IQ4_XS`, and `Q2_0` decoders to both selected-expert decode and Int8 WMMA prefill staging, pack prefill assignments via prefix sums, re-calibrate assignment tile sizes (`kTileJ`) for `512`-expert density, and crop `blk.47` to `1` row when prefill only needs the final logit.

```mermaid
flowchart TD
    Norm["Sub-layer Input (M x 2560)"] --> Router["BF16 Router Projection (FP32 Accumulate -> M x 512)"]
    Norm --> Shared["Shared Expert (width 640) + Sigmoid Gate"]
    Router --> Mode{"Batch Shape"}
    Mode -- "Decode (M = 1)" --> R1["Single-Wave Butterfly Top-10 -> ids[10], weights[10]"]
    R1 --> Sel["Slot-Centric Selected Kernels (grid over 10 active slots, indirect weight slice)"]
    Mode -- "Prefill (M > 1)" --> RM["Wave-per-Row Top-10 -> Expert Hit Counts + Prefix-Sum Offsets + Compact (row, slot) List"]
    RM --> Q8["Single Q8_1 Activation Pass (shared with Shared Expert) + Gather into LDS"]
    Q8 --> Grp["Expert-Centric Int8 WMMA Kernels (grid over 512 experts, 0-hit early exit, kTileJ weight reuse)"]
    Sel --> Combine["Weighted Slot Reduce + Shared Expert -> Sub-layer Scratch (for 4-Stream HC Writeback)"]
    Grp --> Combine
    Shared --> Combine
```

**Design logic:**
- **Static launch grids with device-side indirection (zero host synchronization):** Copying selected expert IDs back to Go to launch per-expert kernels dynamically would introduce 48 device-to-host synchronization stalls per step and prevent `ExecutionPlan` caching and HIP Graph capture. Keeping launch dimensions static functions of `(rows, experts, used, hidden, ffn)` while resolving chosen expert slices or token buckets through device buffers eliminates host round-trips completely.
- **Why Decode (`M = 1`) is slot-centric:** A single token activates only `10` of `512` experts (`98%` of experts are idle) and offers zero cross-token weight reuse, making decode purely bound by weight-read bandwidth and launch overhead. A single Wave32 holds `16` logits per lane (`512 / 32`) to select `ids[0..9]` and normalized softmax weights in registers without global atomics; subsequent `gate/up` and `down` launches size their grid to the **`10` active slots** rather than `512` experts, indexing each chosen expert's rank-3 slice on the device. Extending the vectorized 8-value selected-expert decode specialization from `qwen35moe`'s fixed `(used = 8, hidden = 2,048, ffn = 512)` shape to `(10, 2,560, 640)` across the `GSQ-RCO` codebooks avoids falling back to generic scalar decoding.
- **Why Prefill (`M > 1`) is expert-centric without physical token permutation:** Across a `512`-token chunk, `5,120` assignments hit each expert ~`10` times on average; slot-centric execution would re-read hot expert weights ~`10×`. Instead, the router builds an inverted `expert -> (row, slot)` list, the chunk input is quantized to `Q8_1` once (reused by the shared expert), and the expert grid launches across `(512, channel_tiles)`. Experts with `counts[e] == 0` exit after one integer read, while active experts decode each compressed weight tile once and reuse it across `kTileJ` tokens via `gfx1151` **Int8 WMMA**, gathering `Q8_1` rows directly into LDS through the routing indices without a separate token-compaction copy.
- **Unblocking `expert_ffn = 640` on the Int8 WMMA down-projection and `BF16` shared-expert gating:** Current MoE prefill dispatch requires `n_in % 256 == 0` on both `gate/up` and `down` to enable Int8 WMMA, dropping *both* projections to slow FP32 grouped kernels if either side fails. In `qwen4exp`, `expert_ffn = 640` (`5 × 128`) is not a multiple of `256`, which would reject `down` (`640 -> 2,560`). Because `GSQ-RCO-IQ3_S` stores `ffn_down_exps` in `IQ4_NL` (`32`-element blocks, signed int8 codebook in `[-127, 113]`) and `Q2_0` (`64`-element blocks, signed int8 digits in `{-1, 0, +1, +2}` with one FP16 scale per 64 elements)—both dividing `640` evenly, requiring no minimum term, and matching the existing `128`/`64` WMMA `kStepK` loop—relaxing the K-alignment check to `128` for 32/64-block expert types and adding `IQ3_XXS`, `IQ4_NL`/`IQ4_XS`, and `Q2_0` staging keeps all 48 MoE layers on Int8 WMMA. Additionally, `ffn_gate_inp_shexp.weight` (`[2560]`) is stored as `BF16` in `GSQ-RCO-IQ3_S` rather than `F32`, so the shared-expert sigmoid-gate add operator must accept `BF16` gate weights explicitly.
- **Compact prefix-sum binning and `512`-expert tile calibration:** Reserving worst-case `rows × used` slots for all `512` experts wastes `~60 MiB` of sparse assignment buffers at `1,024` rows for only `10,240` live entries (`~120 KiB`). Computing per-expert counts followed by a lightweight 512-entry prefix sum packs assignments contiguously in `rows × used` space. In addition, because `512` experts at top-`10` halve per-expert token density relative to `256` experts at top-`8` (`~10` vs `16` hits per expert at `512` rows), the `kTileJ` (`16 / 32 / 64`) crossover table is re-swept on `gfx1151` to avoid zero-padding half of a wide WMMA tile, while `BF16` router projections retain full FP32 accumulation to prevent near-tie expert flips.
- **Final-layer prefill cropping (`blk.47`):** Because the final layer (`blk.47`) is a QSA layer without PLE, prefill chunks that only need the last token's logits write all chunk rows into `blk.47`'s main KV and Indexer caches, then crop QSA query evaluation, 4-stream HC writeback, and `blk.47`'s MoE block to `1` row—routing the final layer's MoE through the lightweight 10-slot decode path instead of a full multi-row 512-expert pass.

---

### 3.8 Session snapshots, prefix caching, tokenizer, and serving integration

**Module responsibilities:**
- Extend session `Snapshot`, `Restore`, and `Reset` across CPU and HIP to serialize all non-paged sequence state:
  1. 36 layers of GDN conv and `128 × 128` recurrent matrices;
  2. Layer-1 PLE state (the 2 preceding token IDs and the `9 × 10,240` dilated conv history);
  3. 12 layers of QSA open-tail indexer state (up to 3 trailing raw `128`-dim indexer keys not yet folded into a 4-token compressed block).
- Extend backend `CopyBlock` so copy-on-write prefix sharing duplicates both main KV blocks and completed QSA Indexer block-key slices.
- Extend Qwen chat rendering and stop handling, and wire `qwen4exp` model loading into `cmd/yuuka` (`inspect`, `run`, `bench`) and `cmd/yuuka-server`.

**Design logic:**
- Prefix caching and speculative/session rollback are exact only if restoring a prefix block table plus a session snapshot reproduces the exact internal state of uninterrupted token-by-token execution. Keeping completed 4-token indexer keys inside block-aligned pools while storing only the `< 4`-token open tail in the snapshot keeps snapshot payloads small and bounds `CopyBlock` to block-granular device copies.
- `GSQ-RCO-IQ3_S` declares `tokenizer.ggml.pre = qwen35`, so the existing BPE tokenizer vocabulary and pre-tokenizer apply unchanged. Only two protocol rules differ and must be explicit: (1) `qwen4exp`'s chat template retains assistant reasoning blocks across turns by default, and (2) generation stops on both `248046` (`eos_token_id`) and `248044` (`bos`/`pad`/`ple.eos_token_id`), while only `248044` resets the PLE n-gram token history when encountered in an input stream.
