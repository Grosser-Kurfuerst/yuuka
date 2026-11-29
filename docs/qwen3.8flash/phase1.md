# Phase 1: Quantization formats, `qwen4exp` loader, and `yuuka inspect`

Implementation handoff specification for **Phase 1** of [roadmap.md](roadmap.md) under the architecture in [design.md](design.md). This document is self-contained for an implementation agent starting from a clean session on branch `model/qwen3.8flash-next`.

---

## 1. Objective, scope, and strict guardrails

**Objective:** Enable `yuuka` to parse, validate, CPU-dequantize, and inspect the real two-shard **`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`** (`79 GiB`, 48 layers, 1,224 tensors) GGUF on the `gfx1151` `AI` container, with verified bit-accurate CPU decoding for all five missing quantization formats (`BF16`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`).

**In scope:**
1. `tensor/`: add `BF16` (`30`) and `Q2_0` (`42`) dtypes/block layouts; implement CPU `DequantizeRow` and `Matrix.MatVec`/`MatMul` for `BF16`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, and `IQ3_XXS`; add lookup capability predicate while keeping HIP capability predicates strictly accurate.
2. `model/qwen4exp/`: create the new package with GGUF config parsing/validation (`config.go`), zero-copy mmap tensor loading (`load.go`), startup memory budget estimation, and unit + real-shard tests.
3. `cmd/yuuka/`: wire `general.architecture == "qwen4exp"` into `load()` and `runInspect()` so `yuuka inspect` prints full `qwen4exp` topology and residency budgets.

**Explicit non-goals (DO NOT do in Phase 1):**
- **DO NOT** add `BF16`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, or `IQ3_XXS` to `DType.HIPSupported()` or `DType.HIPMoESupported()` yet. Device kernels land in Phase 3; flipping HIP capability predicates early violates the fail-fast contract in `AGENTS.md` §5.
- **DO NOT** touch `kernels/hip/`, `backend/hip/`, `engine/gpu/`, `serving/`, or `cmd/yuuka-server/`.
- **DO NOT** implement `qwen4exp` forward pass (`Forward`/`Step`), HC/PLE/QSA math, or refactor `model/qwen35/` forward loops (all belong to Phase 2).
- **DO NOT** copy `per_layer_token_embd.weight` (`~27 GiB`) out of the `gguf.Reader` read-only mmap during `Load`.
- **DO NOT** let `yuuka run` or `yuuka bench` dereference a `nil` `*qwen35.Model` when given a `qwen4exp` GGUF; return a clear unsupported-execution error instead.
- **DO NOT** reference `docs/qwen3.8flash/` or any document inside it from `docs/README.md` or any other document under `docs/` (`docs/qwen3.8flash/` is local-only and excluded from upstream PRs).
- **DO NOT** commit model files, build artifacts, or non-English comments/commit messages (`AGENTS.md` §13).

---

## 2. Target shards and `AI` container environment

All tests, `yuuka inspect` runs, and real-shard sample-block validations **must run inside the `AI` container** (`gfx1151`, `117 GiB` UMA memory, `~111 GiB` available, `0` swap).

- **Model shards on `AI`:**
  - Shard 1 (backbone, `52 GiB`, 1,223 tensors): `/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
  - Shard 2 (PLE table, `27 GiB`, 1 tensor): `/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf`
- **Reference oracle on `AI` (format & numerical verification only — never copy implementation code without attribution):**
  - `~/strix-llama.cpp` (contains `ggml/src/ggml-common.h` and `ggml/src/ggml-quants.c` for verifying sample-block dequantization outputs).
- **Observed dtype summary across all 1,224 tensors of `GSQ-RCO-IQ3_S`:**
  - `BF16=484`, `F32=292`, `Q6_K=129`, `IQ4_NL=87` (86 in shard 1 + 1 PLE table in shard 2), `Q4_K=47`, `IQ4_XS=45`, `IQ2_S=40`, `Q5_K=35`, `IQ3_XXS=34`, `IQ3_S=20`, `Q2_0=9`, `F16=1`, `Q8_0=1`.

---

## 3. Part A — `tensor/` package changes

### 3.1 `tensor/dtype.go`

1. Add the two missing GGML enum constants matching `ggml_type`:
   - `BF16 DType = 30` -> `String()` returns `"BF16"`, `BlockLayout()` returns `Block{Elements: 1, Bytes: 2}`.
   - `Q2_0 DType = 42` -> `String()` returns `"Q2_0"`, `BlockLayout()` returns `Block{Elements: 64, Bytes: 18}`.
2. Update `DType.Supported()` (CPU reference decoding support) to include:
   - `BF16`, `Q2_0`, `IQ4NL`, `IQ4XS`, `IQ3XXS` (in addition to existing `F32`, `F16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2XXS`, `IQ2S`, `IQ3S`).
3. Leave `HIPSupported()` and `HIPMoESupported()` **unchanged** in Phase 1.

### 3.2 `tensor/half.go` and `tensor/iq_tables.go`

- Add `BFloat16ToFloat32(bits uint16) float32` (`return math.Float32frombits(uint32(bits) << 16)`) alongside `Float16ToFloat32`.
- Extend `tensor/iq_tables.go` (preserving the existing MIT attribution header to `ggml-common.h`) with:
  - `kvalues_iq4nl = [16]int8{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}`
  - `iq3xxs_grid = [256]uint32{...}` (4 packed `uint8` magnitudes per entry; `ksigns_iq2xs` is already present in `tensor/iq_tables.go`).

### 3.3 `tensor/quant.go` — exact bit-level decoding specifications

Every `dequantize*` helper invoked by `DequantizeRow` **must loop over all blocks in `src`** (not just one block). Also update `Matrix.matmulRows` carefully: its current `default:` branch assumes `256`-element blocks (`off += 256`), so **`BF16` (1-element), `IQ4_NL` (32-element), and `Q2_0` (64-element) must each use their own block-width loop**, while `IQ4_XS` and `IQ3_XXS` join the `256`-element branch.

1. **`BF16` (`Block{1, 2}`):**
   - For `i := range dst`: `dst[i] = BFloat16ToFloat32(binary.LittleEndian.Uint16(src[i*2:]))`.
2. **`Q2_0` (`Block{64, 18}`):**
   - Layout per 18-byte block: `d` = FP16 at `blk[0:2]`; `qs` = 16 bytes at `blk[2:18]` (4 values per byte, 2 bits each, LSB-first).
   - For `j := 0; j < 64; j++`:
     - `q := (qs[j/4] >> uint((j%4)*2)) & 0x03`
     - `dst[off+j] = float32(int(q)-1) * d` (`00 -> -1`, `01 -> 0`, `10 -> +1`, `11 -> +2`).
3. **`IQ4_NL` (`Block{32, 18}`):**
   - Layout per 18-byte block: `d` = FP16 at `blk[0:2]`; `qs` = 16 bytes at `blk[2:18]`.
   - Split-half nibble order (same as `Q4_0`):
     - For `j := 0; j < 16; j++`:
       - `dst[off+j] = d * float32(kvalues_iq4nl[qs[j]&0x0f])`
       - `dst[off+j+16] = d * float32(kvalues_iq4nl[qs[j]>>4])`.
4. **`IQ4_XS` (`Block{256, 136}`):**
   - Layout per 136-byte block: `d` = FP16 at `blk[0:2]`; `scalesH` = `uint16` LE at `blk[2:4]`; `scalesL` = 4 bytes at `blk[4:8]`; `qs` = 128 bytes at `blk[8:136]`.
   - For `ib := 0; ib < 8; ib++` (eight 32-value sub-blocks, `qsub := qs[ib*16 : (ib+1)*16]`):
     - `ls := int((scalesL[ib/2]>>uint(4*(ib%2)))&0x0f) | (int((scalesH>>uint(2*ib))&0x03) << 4)`
     - `dl := d * float32(ls-32)`
     - For `j := 0; j < 16; j++`:
       - `dst[off+ib*32+j] = dl * float32(kvalues_iq4nl[qsub[j]&0x0f])`
       - `dst[off+ib*32+j+16] = dl * float32(kvalues_iq4nl[qsub[j]>>4])`.
5. **`IQ3_XXS` (`Block{256, 98}`):**
   - Layout per 98-byte block: `d` = FP16 at `blk[0:2]`; `qs` = 64 bytes at `blk[2:66]`; `scalesAndSigns` = 32 bytes at `blk[66:98]` (eight `uint32` LE words).
   - For `ib32 := 0; ib32 < 8; ib32++`:
     - `aux32 := binary.LittleEndian.Uint32(scalesAndSigns[4*ib32:])`
     - `db := d * (0.5 + float32(aux32>>28)) * 0.5`
     - For `l := 0; l < 4; l++`:
       - `signs := ksigns_iq2xs[(aux32>>uint(7*l))&127]`
       - `grid1 := iq3xxs_grid[qs[8*ib32+2*l]]`
       - `grid2 := iq3xxs_grid[qs[8*ib32+2*l+1]]`
       - `out := off + ib32*32 + l*8`
       - For `j := 0; j < 4; j++`:
         - `s1 := +1` (or `-1` if `signs&(1<<uint(j)) != 0`); `dst[out+j] = db * float32(uint8(grid1>>uint(8*j))) * s1`
         - `s2 := +1` (or `-1` if `signs&(1<<uint(j+4)) != 0`); `dst[out+j+4] = db * float32(uint8(grid2>>uint(8*j))) * s2`.

Also verify existing `dequantizeIQ2XXS` / `dequantizeIQ2S` / `dequantizeIQ3S` in `tensor/quant.go` if called on multi-block rows via `DequantizeRow` (ensure all IQ decoders loop over `for off, si := 0, 0; si+blockBytes <= len(src); off, si = off+256, si+blockBytes` so `DequantizeRow` works identically on single-block and multi-block rows).

---

## 4. Part B — `model/qwen4exp` configuration and loader contract

Create package `model/qwen4exp` with `const Architecture = "qwen4exp"`. Do not import `backend/hip` or `model/qwen35`.

### 4.1 Verified GGUF metadata keys (`config.go`)

All `qwen4exp.*` keys below are verified from `/data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`:

| GGUF metadata key | Type / Go reader | Observed value on `GSQ-RCO-IQ3_S` | Validation rule |
| --- | --- | --- | --- |
| `general.architecture` | `String` | `"qwen4exp"` | Must equal `"qwen4exp"` |
| `qwen4exp.block_count` | `Int` | `48` | `> 0` |
| `qwen4exp.context_length` | `Int` | `262144` | `> 0` |
| `qwen4exp.embedding_length` | `Int` | `2560` | `> 0` |
| `qwen4exp.attention.head_count` | `Int` | `24` | `> 0`, divisible by `head_count_kv` |
| `qwen4exp.attention.head_count_kv` | `Int` | `2` | `> 0` |
| `qwen4exp.attention.key_length` | `Int` | `256` | `> 0`, must equal `value_length` |
| `qwen4exp.attention.value_length` | `Int` | `256` | `> 0` |
| `qwen4exp.attention.layer_norm_rms_epsilon` | `Float` | `1e-6` | `> 0` |
| `qwen4exp.full_attention_interval` | `Int` | `4` | `> 0` |
| `qwen4exp.rope.dimension_count` | `Int` | `64` | Even, `<= key_length` |
| `qwen4exp.rope.freq_base` | `Float` | `10000000.0` | `> 0` |
| `qwen4exp.rope.dimension_sections` | `AsInts()` | `[11, 11, 10, 0]` | Optional; if present len 4, `sum*2 == rope.dimension_count` |
| `qwen4exp.rope.scaling.type` | `String` | absent | Optional; reject anything other than `""`, `"none"`, `"default"` |
| `qwen4exp.ssm.conv_kernel` | `Int` | `4` | `>= 2` |
| `qwen4exp.ssm.state_size` | `Int` | `128` | `> 0` |
| `qwen4exp.ssm.group_count` | `Int` | `16` | `> 0` |
| `qwen4exp.ssm.time_step_rank` | `Int` | `48` | `> 0`, divisible by `group_count` |
| `qwen4exp.ssm.inner_size` | `Int` | `6144` | Must equal `time_step_rank * state_size` |
| `qwen4exp.expert_count` | `Int` | `512` | `> 0` |
| `qwen4exp.expert_used_count` | `Int` | `10` | `1 <= used <= expert_count` |
| `qwen4exp.expert_feed_forward_length` | `Int` or uniform array | `640` | `> 0` |
| `qwen4exp.expert_shared_feed_forward_length` | `Int` (fallback to expert width) | `640` | `> 0` |
| `qwen4exp.hyper_connection.count` | `Int` | `4` | `> 1` |
| `qwen4exp.hyper_connection.low_rank` | `Int` | `320` | `> 0` |
| `qwen4exp.attention.indexer.head_count` | `Int` | `4` | `> 0` |
| `qwen4exp.attention.indexer.key_length` | `Int` | `128` | `> 0`, `>= rope.dimension_count` |
| `qwen4exp.attention.indexer.top_k` | `Int` | `2048` | `> 0`, divisible by non-zero compress ratios |
| `qwen4exp.attention.compress_ratios` | `AsInts()` | len 48: `[0,0,0,4,...]` | Len `block_count`; `0` for GDN layers, `> 0` (`4`) for QSA layers, consistent with `full_attention_interval` |
| `qwen4exp.ple.layers` | `AsInts()` | `[1]` | Each layer index in `0..block_count-1`, unique |
| `qwen4exp.ple.ngram_size` | `Int` | `3` | `>= 2` |
| `qwen4exp.ple.heads_per_ngram` | `Int` | `8` | `> 0`; total heads `ple_n_heads = (ngram_size - 1) * heads_per_ngram` (`16`) |
| `qwen4exp.ple.conv_kernel` | `Int` | `4` | `>= 2` |
| `qwen4exp.ple.eos_token_id` | `Int` | `248044` | `>= 0` |
| `qwen4exp.ple.image_token_id` | `Int` (optional) | `248056` | Optional metadata, store if present |
| `qwen4exp.embedding_length_per_layer_input` | `Int` | `160` | `> 0`; `ple_n_heads * ple_head_dim` must equal `embedding_length` (`16 * 160 = 2560`) |
| `qwen4exp.ple.layer_multipliers` | **`AsUints()`** | `[23703573157769, 20109073645365, 8052911324071]` | Len `ngram_size`; **must use `Value.AsUints()`** (values exceed `int32`) |
| `qwen4exp.ple.head_offsets` | **`AsUints()`** | len `16` | Len `ple_n_heads` |
| `qwen4exp.ple.head_vocab_sizes` | **`AsUints()`** | len `16` | Len `ple_n_heads`, each `> 0` |
| `tokenizer.ggml.tokens` | `AsStrings()` | len `248320` | Sets `VocabSize` (fallback `qwen4exp.vocab_size`) |

### 4.2 Verified tensor directory contract (`load.go`)

Remember GGUF dimensions are `[cols, rows]` for rank-2 matrices and `[cols, rows_per_expert, experts]` for rank-3 expert tensors. Let `H = embedding_length` (`2560`), `HC = hyper_connection.count` (`4`), `HCD = HC * H` (`10240`), `LR = hyper_connection.low_rank` (`320`), `V = vocab_size` (`248320`), `convDim = 2*groups*state + inner` (`10240`).

| Scope | Tensor name | GGUF shape | Observed dtypes in `GSQ-RCO-IQ3_S` | Load representation |
| --- | --- | --- | --- | --- |
| Global | `token_embd.weight` | `[H, V]` (`[2560, 248320]`) | `IQ4_XS` | `tensor.Matrix` (zero-copy mmap) |
| Global | `output.weight` | `[H, V]` (`[2560, 248320]`) | `Q6_K` | `tensor.Matrix` (required untied, or fallback to `token_embd.weight` only if absent) |
| Global | `output_hc_norm.weight` | `[HCD]` (`[10240]`) | `F32` | `[]float32` |
| Global | `output_hc_down.weight` | `[HCD, LR]` (`[10240, 320]`) | `BF16` | `tensor.Matrix` |
| Global | `output_hc_up.weight` | `[LR, HCD]` (`[320, 10240]`) | `BF16` | `tensor.Matrix` |
| Global (PLE, shard 2) | `per_layer_token_embd.weight` | `[ple_head_dim, ple_rows]` (`[160, 320001536]`) | `IQ4_NL` | `tensor.Matrix` (**zero-copy mmap only**; assert `ple_rows >= max(offset[h] + vocab[h])`) |
| Every layer `blk.N.` | `hc_attn_norm.weight`, `hc_ffn_norm.weight` | `[HCD]` (`[10240]`) | `F32` | `[]float32` |
| Every layer `blk.N.` | `hc_attn_down.weight`, `hc_ffn_down.weight` | `[HCD, LR]` (`[10240, 320]`) | `BF16` | `tensor.Matrix` |
| Every layer `blk.N.` | `hc_attn_up.weight`, `hc_ffn_up.weight` | `[LR, HCD]` (`[320, 10240]`) | `BF16` | `tensor.Matrix` |
| Every layer `blk.N.` | `hc_attn_inject.weight`, `hc_ffn_inject.weight` | `[HCD, HC]` (`[10240, 4]`) | `BF16` | `tensor.Matrix` |
| PLE layer (`blk.1.`) | `ple_key.weight` | `[H, HCD]` (`[2560, 10240]`) | `BF16` | `tensor.Matrix` |
| PLE layer (`blk.1.`) | `ple_value.weight` | `[H, H]` (`[2560, 2560]`) | `BF16` | `tensor.Matrix` |
| PLE layer (`blk.1.`) | `ple_norm_key.weight`, `ple_norm_query.weight`, `ple_norm_conv.weight` | `[HCD]` (`[10240]`) | `F32` | `[]float32` |
| PLE layer (`blk.1.`) | `ple_conv1d.weight` | `[ple_conv_kernel, HCD]` (`[4, 10240]`) | **`F16`** | `[]float32` (decode `F32`, `F16`, or `BF16` into `[]float32`, validating rank-2 `[kernel, HCD]`) |
| GDN layers (`36` layers) | `attn_qkv.weight` | `[H, convDim]` (`[2560, 10240]`) | `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` | `tensor.Matrix` |
| GDN layers | `attn_gate.weight` | `[H, inner]` (`[2560, 6144]`) | `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` | `tensor.Matrix` |
| GDN layers | `ssm_out.weight` | `[inner, H]` (`[6144, 2560]`) | `Q4_K`, `Q5_K`, `Q6_K` | `tensor.Matrix` |
| GDN layers | `ssm_alpha.weight`, `ssm_beta.weight` | `[H, rank]` (`[2560, 48]`) | `BF16` | `tensor.Matrix` |
| GDN layers | `ssm_conv1d.weight` | `[ssm_conv_kernel, convDim]` (`[4, 10240]`) | `F32` | `[]float32` |
| GDN layers | `ssm_dt.bias`, `ssm_a` | `[rank]` (`[48]`) | `F32` | `[]float32` |
| GDN layers | `ssm_norm.weight` | `[state_size]` (`[128]`) | `F32` | `[]float32` |
| QSA layers (`12` layers) | `attn_q.weight` | `[H, heads*head_dim*2]` (`[2560, 12288]`) | `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` | `tensor.Matrix` |
| QSA layers | `attn_k.weight`, `attn_v.weight` | `[H, kv_heads*head_dim]` (`[2560, 512]`) | `Q5_K`, `Q6_K`, `IQ4_XS` | `tensor.Matrix` |
| QSA layers | `attn_output.weight` | `[heads*head_dim, H]` (`[6144, 2560]`) | `Q4_K`, `Q6_K` | `tensor.Matrix` |
| QSA layers | `attn_q_norm.weight`, `attn_k_norm.weight` | `[head_dim]` (`[256]`) | `F32` | `[]float32` |
| QSA layers | `indexer.q_proj.weight` | `[H, idx_heads*idx_dim]` (`[2560, 512]`) | `BF16` | `tensor.Matrix` |
| QSA layers | `indexer.k_proj.weight` | `[H, idx_dim]` (`[2560, 128]`) | `BF16` | `tensor.Matrix` |
| QSA layers | `indexer.q_norm.weight`, `indexer.k_norm.weight` | `[idx_dim]` (`[128]`) | `F32` | `[]float32` |
| Every layer `blk.N.` (MoE) | `ffn_gate_inp.weight` | `[H, experts]` (`[2560, 512]`) | `BF16` | `tensor.Matrix` |
| Every layer `blk.N.` (MoE) | `ffn_gate_inp_shexp.weight` | `[H]` (`[2560]`) | **`BF16`** | `[]float32` (loader **must** accept `F32`, `F16`, and `BF16` for 1D vectors!) |
| Every layer `blk.N.` (MoE) | `ffn_gate_shexp.weight`, `ffn_up_shexp.weight` | `[H, shared_ffn]` (`[2560, 640]`) | `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` | `tensor.Matrix` |
| Every layer `blk.N.` (MoE) | `ffn_down_shexp.weight` | `[shared_ffn, H]` (`[640, 2560]`) | `IQ4_NL`, `Q8_0` | `tensor.Matrix` |
| Every layer `blk.N.` (MoE) | `ffn_gate_exps.weight`, `ffn_up_exps.weight` | `[H, expert_ffn, experts]` (`[2560, 640, 512]`) | `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | `tensor.Matrix` (rank-3 packed slice; verify `gate.DType == up.DType`) |
| Every layer `blk.N.` (MoE) | `ffn_down_exps.weight` | `[expert_ffn, H, experts]` (`[640, 2560, 512]`) | `IQ4_NL`, `Q2_0` | `tensor.Matrix` (rank-3 packed slice) |

**Memory summary helper (`MemorySummary()` on `Model`):** report total tensor bytes split into `BackboneBytes` (all tensors except `per_layer_token_embd.weight`) and `PLETableBytes` (`per_layer_token_embd.weight`), plus per-token `F16` main KV bytes (`12 * 2 * 2 * 256 * 2 = 24,576 B/token`) and per-4-token QSA indexer key bytes (`12 * 128 * 2 = 3,072 B` per 4 tokens = `768 B/token` in `F16`).

---

## 5. Part C — `cmd/yuuka/main.go` integration

1. Extend `loadedModel` with `qwen4 *qwen4exp.Model` (keeping `qwen *qwen35.Model`).
2. In `load(path)`: add `case qwen4exp.Architecture: loaded.qwen4, err = qwen4exp.Load(r)`.
3. In `runInspect(args)`: when `l.qwen4 != nil`, print:
   - `layers: 48 (qsa=12, recurrent=36)`
   - `hidden`, `vocab`, `hc: streams=4 low_rank=320`
   - `attention: heads=24 kv_heads=2 head_dim=256 rope_dim=64 indexer_heads=4 indexer_dim=128 top_k=2048`
   - `ssm: conv=4 state=128 groups=16 time_step_rank=48 inner=6144`
   - `ple: layers=[1] ngram=3 heads=16 head_dim=160 conv=4 eos=248044 rows=320001536`
   - `moe: experts=512 used=10 expert_ffn=640 shared_ffn=640`
   - `memory: backbone=... GiB  ple_table=... GiB  kv_f16=... B/tok`
   - existing `tokenizer`, `dtypes`, `--tensors`, and `--hash` blocks.
4. In `runGenerate` (`yuuka run`) and `runBench` (`yuuka bench`): check `if l.qwen4 != nil` right after `load()` and return an explicit error (e.g., `fmt.Errorf("architecture %q execution is not implemented yet", l.arch)`) so no nil-pointer panic can occur on `l.qwen`.

---

## 6. Verification & acceptance checklist (run on `AI` container)

Before declaring Phase 1 complete and creating atomic Conventional Commits:

1. **Formatting and static checks:**
   - `gofmt -l ./tensor ./model/qwen4exp ./cmd/yuuka` produces empty output.
   - `go vet ./...` passes.
2. **Unit and race tests (on `AI`):**
   - `go test -race ./tensor/... ./gguf/... ./model/qwen4exp/... ./cmd/yuuka/...` passes.
   - `go test -race ./...` passes with zero regressions in `qwen35`, `tokenizer`, `engine`, `memory`, `scheduler`, and `serving`.
   - `tensor/quant_test.go` covers `DequantizeRow` and `Matrix.MatVec`/`MatMul` for `BF16`, `Q2_0`, `IQ4_NL`, `IQ4_XS`, and `IQ3_XXS` (single-block and multi-block rows, plus error checks on unaligned widths).
   - `model/qwen4exp/load_test.go` verifies valid loading, missing-tensor errors, invalid metadata errors, and `uint64` PLE multiplier parsing.
3. **Real-shard `inspect` validation (on `AI`):**
   - Run `go run ./cmd/yuuka inspect --model /data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`.
   - Confirm: exit code `0`, `architecture: qwen4exp`, `tensors: 1224`, `layers: 48 (qsa=12, recurrent=36)`, all 13 dtypes matching section 2 counts, and `backbone` ~`52 GiB` / `ple_table` ~`27 GiB` without copying the PLE shard into RAM.
   - Run `go run ./cmd/yuuka run --model /data/models/qwen3.8/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --prompt hi` and confirm it returns a clean unsupported-execution error (no panic).
4. **Real-shard sample-row dequantization verification against ggml (on `AI`):**
   - Add an opt-in test gated by `YUUKA_TEST_QWEN4_MODEL` (skipped cleanly when unset) or a verification test run on `AI` that reads real packed rows from `GSQ-RCO-IQ3_S` for each of the five new types:
     - `BF16` (e.g., `blk.0.hc_attn_down.weight`),
     - `Q2_0` (first `Q2_0` `ffn_down_exps.weight` layer),
     - `IQ4_NL` (`per_layer_token_embd.weight` row 0 and `blk.0.ffn_down_shexp.weight`),
     - `IQ4_XS` (`token_embd.weight` row 0),
     - `IQ3_XXS` (first `IQ3_XXS` `ffn_gate_exps.weight` layer),
     and compares `tensor.DequantizeRow` against `~/strix-llama.cpp`'s `dequantize_row_*` (max abs diff `<= 1e-6`, `0` for `BF16`).
5. **Commit hygiene:**
   - Split into clean English Conventional Commits (e.g., `feat(tensor): add BF16, Q2_0, IQ4_NL, IQ4_XS, and IQ3_XXS CPU decoders`, `feat(qwen4exp): add GGUF config parser and zero-copy model loader`, `feat(cli): support qwen4exp in yuuka inspect`).
