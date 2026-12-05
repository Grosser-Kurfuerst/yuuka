# Qwen3.8-Flash-Next (`qwen4exp`) Prefill Optimization

Sub-module documentation index for optimizing `qwen4exp` HIP chunked prefill throughput on AMD `gfx1151`.

- [Prefill optimization roadmap](roadmap.md) — Baseline attribution, `1.1× strix-llama.cpp` throughput targets at matched `chunk = 512`, phased optimization schedule (`P1`–`P7`), change-scale estimates, and `AI`-container acceptance criteria.
- [Phase P1 handoff spec](p1.md) — Self-contained implementation contract for single-launch FP32-tile `BF16` router GEMM (`GemmAuto`) and dense-regime QSA routing to `attention_wmma.hip`, plus `AI`-container correctness and attribution gates.
- [Phase P2 handoff spec](p2.md) — Implementation contract for `YUUKA_OP_CAST_BF16`, `rocBLAS BF16` dense GEMM with shared activation casts, narrow-output `BF16` kernel (`n_out < 64`), and dense `IQ4_NL` int8 `MMQ` (`ffn_down_shexp`), plus post-P2 attribution measurements.
- [Phase P2b handoff spec](p2b.md) — Two-stage implementation contract closing the remaining `dense_gemm` gap: Stage P2.1 (dense `IQ4_XS` `MMQ` + `qwen4exp` K-quant `direct_mmq` enablement) and Stage P2.2 (native `gfx1151` `BF16` Direct-WMMA wide tile + Split-K for `hc_down`/`hc_up`/`ple_key`), with aligned and irregular prompt acceptance gates.
- [Phase P3 handoff spec](p3.md) — Implementation contract for long-context sparse `qsa_attention` (`pos + rows > 2051`) 12-head (`24/2/256`) `16`-key FP16-WMMA kernel with vectorized loads and single-buffered bank-free LDS, plus vectorized decode `kv_load`.
- [Phase P4 handoff spec](p4.md) — Implementation contract for `hc.hip` `float4` vectorization, fused `moe_gate_up_mmq` SwiGLU-to-`Q8_1` epilogue (`op.u[1] == 1`), IQ occupancy audit, and upstream benchmark/kernel doc refresh.
- [Phase P4b handoff spec](p4b.md) — Implementation contract for ABI 17 cross-op HC fusion (`hc_write_norm`, `hc_up_read_mix`, dual-output `hc_norm`, `hc_inject` on `xBF16`), LDS-tiled `qsa_select` (`indexer_scores`), `moe_down_mmq` Direct int8 WMMA, and `IQ2_S J=16` spill guard.
- [Phase P5a handoff spec](p5a.md) — Implementation contract grounded in dual-corpus routing and ISA diagnostics: zero-scratch dual-tile flattened MoE scheduling (`Small J=16` + `Large J=32/64`), zero-spill `kStepK = 64` fused `gate_up` (`<= 128` VGPRs), register/LDS `IQ4` LUT (`gload_b8 == 0`), and `float4` FFN tail vectorization.
- [Phase P5b handoff spec](p5b.md) — Implementation contract for `hc_down` `TileM = 32` occupancy, 4-channel shared-input `ssm_alpha/beta`, native `gfx1151` FP16-WMMA sparse `qsa_attention`, rejected `chunked WY` GDN record, and final matched `chunk = 512` + `chunk = 1024` benchmark refresh.
- [Phase P6a handoff spec](p6a.md) — Implementation contract for dual-corpus MoE diagnostics and `hc_down` 3-way isolation, `ABI 18` pre-built MoE work-tile descriptors (`J=16/32/64`), native `kDirectIQ` `IQ2_S` split gate/up, wave-`__shfl`/fixed-LDS `IQ4` LUT (`<= 96` VGPRs), compact Q8 intermediate layout, `smem`-transposed coalesced `moe_down_mmq` epilogue, and the single-layer BF16 routed WMMA prototype gate.
- [Phase P6b handoff spec](p6b.md) — Implementation contract for `ABI 19` HC pipeline reconstruction (1-block-per-row `hc_write_norm` with NT residual stores and FP32 register-fused `hc_inject`, `hc_down` MALL fix, `<= 104`-VGPR BF16-norm `hc_up_read_mix`), WMMA router / Direct dense `IQ4` / aligned-load `Q6_K` acceleration, and `73..127` short-tail MMQ dispatch.
- [Phase P6c handoff spec](p6c.md) — Step-gated post-P6b plan covering `HCNormBF16` 10+8 parity and `2048/8192` baselines, single-variable HC and 3-way MoE/GDN side-stream A/Bs, data-gated 4-row sparse QSA, conditional GDN WMMA (verified WY equations) / large-stage follow-up (`12-head dense QSA` deferred), and unified 5–7-round interleaved `1.1× strix` acceptance.
- [Phase P7 handoff spec](p7.md) — Implementation and acceptance plan for dense Direct MMQ stores, fused MoE IQ sign decoding, conditional high-share kernel changes, and dual-corpus interleaved timing.

## Verification and Benchmark Protocol

This section defines the tiered verification and benchmark workflow for `qwen4exp` prefill optimization on the `gfx1151` (128 GiB UMA) host. General testing rules and tolerances live in [docs/testing.md](../../testing.md).

### 1. Fast development loop (~1–2 min, after each edit)

- **Go runtime / planner edits**:
  ```bash
  go test -tags hip ./engine/gpu -run TestQwen4
  go test -race -short -tags hip ./...
  ```
  Under `-short`, only the three opt-in full-weight real-model forward tests (`TestRealQwen4ExpCPUAlignment`, `TestRealQwen4ExpGPUDecode`, `TestRealQwen4ExpGPUPrefill`) are skipped; all unit, metadata, synthetic GPU, and concurrency tests still run under `-race`.
- **HIP kernel edits**:
  ```bash
  cmake --build build -j"$(nproc)"
  ctest --test-dir build -j4 -R 'hip_prefill|hip_moe|hip_hc|hip_qsa' --output-on-failure
  ```
  `yuuka_hip_prefill_test` is split into four parallel CTest suites (`hip_prefill_wmma`, `hip_prefill_mmq`, `hip_prefill_blas_bf16`, `hip_prefill_attention_recurrent`).
- **Quick single-round performance screen (~3–4 min, 3 representative lengths)**:
  ```bash
  python3 bench/prefill-compare/interleave.py \
    --yuuka-bin ./bin/yuuka-compare \
    --strix-bin ./bin/strix-compare \
    --model "$YUUKA_TEST_QWEN4_MODEL" \
    --fixed-tokens /path/to/fixed.tokens \
    --diverse-tokens /path/to/diverse.tokens \
    --output-dir /tmp/quick-check \
    --mode serve --suite quick --rounds 1 --warmup 1 --reps 3 --decode 64 --decode-once
  ```

### 2. Multi-prefix GPU attribution (single model load)

Pass a comma-separated prefix list to `YUUKA_QWEN4_PROFILE_PREFIX` so all prefixes run in one weight load:

```bash
YUUKA_TEST_QWEN4_MODEL="$YUUKA_TEST_QWEN4_MODEL" \
YUUKA_QWEN4_PROFILE_TOKENS=/path/to/fixed.tokens \
YUUKA_QWEN4_PROFILE_PREFIX=0,2048,4096,7680 \
go test -tags hip -v -run '^$' -bench BenchmarkRealQwen4GPUAttribution -benchtime=1x ./engine/gpu
```

### 3. Phase-end gate (~5–7 min, before closing a sub-phase)

```bash
# 1) Full parallel CTest
ctest --test-dir build -j4 --output-on-failure

# 2) Full-repo race check (synthetic + unit + concurrency)
go test -race -short -tags hip ./...

# 3) Real-model GPU decode + prefill (shares one lazy-loaded 52 GiB upload via TestMain)
YUUKA_TEST_QWEN4_MODEL="$YUUKA_TEST_QWEN4_MODEL" \
go test -tags hip -v ./engine/gpu -run 'TestRealQwen4ExpGPU'
```

### 4. Five-round interleaved acceptance (~20–25 min)

On a 128 GiB UMA host, never keep `yuuka-compare` and `strix-compare` resident concurrently. `bench/prefill-compare/interleave.py` enforces single-engine residency by running one persistent engine across all cases in a round, exiting it to release UMA memory, then running the other engine, alternating `yuuka`-first / `strix`-first (AB/BA) across rounds (10 loads across 5 rounds instead of 90).

- **Mandatory one-time serve-vs-cold calibration**: before using `--mode serve` for official phase tables, run one matched round in both modes and verify any `tok/s` delta stays within normal round-to-round spread:
  ```bash
  python3 bench/prefill-compare/interleave.py \
    --yuuka-bin ./bin/yuuka-compare --strix-bin ./bin/strix-compare \
    --model "$YUUKA_TEST_QWEN4_MODEL" \
    --fixed-tokens /path/to/fixed.tokens --diverse-tokens /path/to/diverse.tokens \
    --output-dir /tmp/calib-serve --mode serve --suite acceptance --rounds 1

  python3 bench/prefill-compare/interleave.py \
    --yuuka-bin ./bin/yuuka-compare --strix-bin ./bin/strix-compare \
    --model "$YUUKA_TEST_QWEN4_MODEL" \
    --fixed-tokens /path/to/fixed.tokens --diverse-tokens /path/to/diverse.tokens \
    --output-dir /tmp/calib-cold --mode cold --suite acceptance --rounds 1
  ```
- **Standard 5-round acceptance run** (prefill `warmup=1, reps=3`, final-rep 64-token greedy parity via default `--decode-once`; pass `--no-decode-once` when decode-median timing is also gated):
  ```bash
  python3 bench/prefill-compare/interleave.py \
    --yuuka-bin ./bin/yuuka-compare --strix-bin ./bin/strix-compare \
    --model "$YUUKA_TEST_QWEN4_MODEL" \
    --fixed-tokens /path/to/fixed.tokens --diverse-tokens /path/to/diverse.tokens \
    --output-dir /tmp/accept-5r --mode serve --suite acceptance --rounds 5 --warmup 1 --reps 3 --decode 64
  ```

### 5. Long-context acceptance against strix

Use `--suite long-acceptance` for the 13-case throughput gate. Each engine
reads the same raw little-endian int32 prefix in every paired round.

| Corpus | Prompt lengths | Minimum paired ratio per case |
| --- | --- | ---: |
| Fixed | 73, 128, 512, 2048, 8192 | 1.15× |
| Diverse | 347, 512, 1337, 4127, 8192, 8223, 12497, 16879 | 1.20× |

From a Git checkout containing `c95d916`, generate the inputs with the same
two-shard IQ3_S GGUF used for the [model benchmark](../../benchmarks/qwen3.8_flash_next_iq3_s.md).
Set `MODEL` to its first shard. The generator uses Go and the GGUF tokenizer
with no GPU allocation.

```bash
RUN=$(mktemp -d /var/tmp/yuuka-long-acceptance.XXXXXX)
go run ./bench/prefill-compare/corpus --model "$MODEL" --output-dir "$RUN/corpora"
```

The generator verifies these files before writing them.

| File | IDs | SHA-256 |
| --- | ---: | --- |
| `prompt.i32` | 8192 | `e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30` |
| `diverse.i32` | 8192 | `2670a440755edcf5b0a2c2cb187ac2995ff177428d416646f1d2e9397f8bb417` |
| `diverse-long.i32` | 16879 | `175f1ebe5dfb195ef7d68c26825bc0e2c157d4035b8617bbe9f7d39bc75c5e05` |
| `diverse-64k.i32` | 65536 | `7cef83227786f1f25354a6ba5c7caf8a48e0ea9061a41ae7bccc316c54049828` |

The first 8192 IDs of `diverse-long.i32` are exactly `diverse.i32`, including
the existing 4127-token prefix. The generator reads the original six Git
blobs and checks their LF-joined text hash. It separately encodes the added
questions, source code and phase documents listed in the [generator](../../../bench/prefill-compare/corpus/main.go),
using the same pinned commit for all source files. The independent encoding
preserves the original ID boundary. Pass `diverse.i32` to reproduce the
historical `--suite acceptance` run.

Build the [comparison drivers](p7.md#2-p70--freeze-the-comparison-and-measure-the-noise)
for the candidate Yuuka and the HIP Release of strix revision `ee30b949e8bf`.
Set `YUUKA_COMPARE` and `STRIX_COMPARE` to those binaries and verify that the
Yuuka binary resolves its matching HIP library. Match the GPU, toolchain,
clocks and power policy on both arms, and archive the binary, library and
two GGUF shard hashes. Run one engine at a time, with F16 KV, chunk cap 512,
no prefix hits, graph off and 64 greedy decode steps. The longest request
needs 16879 prompt IDs plus 64 decode positions. Serve requests capacity
for all 16943 positions at startup. Cold sizes the context per request.

```bash
compare=(
  python3 bench/prefill-compare/interleave.py
  --model "$MODEL" --yuuka-bin "$YUUKA_COMPARE" --strix-bin "$STRIX_COMPARE"
  --fixed-tokens "$RUN/corpora/prompt.i32" --diverse-tokens "$RUN/corpora/diverse-long.i32"
  --suite long-acceptance --chunk 512 --kv-type f16 --warmup 1 --reps 3 --decode 64
  --no-decode-once
)
calibration=fixed:73,fixed:512,diverse:4127,diverse:8192,diverse:8223,diverse:12497,diverse:16879
"${compare[@]}" --mode serve --rounds 1 --cases "$calibration" --output-dir "$RUN/calib-serve"
"${compare[@]}" --mode cold --rounds 1 --cases "$calibration" --output-dir "$RUN/calib-cold"
"${compare[@]}" --mode cold --rounds 5 --output-dir "$RUN/accept-5r"
```

Use the cold run for direct comparison to the P7 protocol. Use serve for a
gate run only after its matched calibration differences are within normal
round-to-round spread. Keep the same decode policy for the calibration arms.
Record the run mode and decode policy with every table.

For each case and round, use the median of each engine's three positive
`samples_ns`. The paired throughput ratio is the strix median time divided
by the Yuuka median time. `paired_ratio` is the median of those ratios over
rounds, compared at full precision to the corpus minimum for each case. The
gate passes when all eight diverse cases and all five fixed cases meet their
respective minimums. `ratio` reports the historical ratio of engine throughput
medians. Keep raw pairs and order from `records.jsonl` together with
`summary.json`. The summary
includes `throughput_gate` for a full five- or seven-round run with both
recorded token hashes, the specified repetition settings, `--no-decode-once`
and no `--yuuka-flag` overrides. It records `paired_ratio_min_by_corpus`, the
overall `passed` status, and `missed_cases`. Other runs, including one- and
three-round screening runs, report paired measurements. Check the applicable
numerical parity separately using the [P7 release criteria](p7.md#7-release-decision-and-evidence-to-leave-behind).

### 6. Long-context throughput targets through 65536 tokens

Use `--suite long-context` and pass `diverse-64k.i32` with the original
`prompt.i32`. The first 16879 IDs of `diverse-64k.i32` are exactly
`diverse-long.i32`. The generator independently encodes the second
extension from additional questions and distinct technical source and
documentation blobs at the same pinned revision. The runner checks both
input hashes before measuring.

| Group | Prompt lengths | Median paired ratio |
| --- | --- | ---: |
| Short diverse | 347, 512, 1337, 4127 | 1.10× threshold |
| Long diverse | 8192, 8223, 12497, 16384, 16879, 32768, 65536, 32901, 65473 | 1.15× target |
| Fixed reference | 73, 128, 512, 2048, 8192 | Reference only |

Keep the same 512-token chunk cap, F16 KV, single request, graph disabled and
paired calculation as above. The 65536-token request with 64 greedy decode
steps needs 65600 positions. Serve mode allocates for the longest selected
case at startup, so keep only one engine resident and record the actual
context allocation. Use a shorter `--cases` selection for screening as needed.
At 32901 and 65473 tokens the final chunks contain 133 and 449 tokens,
respectively. Both use prefixes of the same frozen 65536-token stream.

```bash
python3 bench/prefill-compare/interleave.py \
  --model "$MODEL" --yuuka-bin "$YUUKA_COMPARE" --strix-bin "$STRIX_COMPARE" \
  --fixed-tokens "$RUN/corpora/prompt.i32" --diverse-tokens "$RUN/corpora/diverse-64k.i32" \
  --suite long-context --mode serve --chunk 512 --kv-type f16 --rounds 5 \
  --warmup 1 --reps 3 --decode 64 --no-decode-once --output-dir "$RUN/context-64k"
```

The long-context report records the short threshold and long target in
`throughput_targets` with the measured case counts and lengths below each
ratio. Fixed cases have a separate reference table. Report the observed
settings and rounds alongside the measurements. The existing
`long-acceptance` suite retains its original inputs and acceptance rules.

For an independent long-chat comparison, generate two complete chats from
the project Git checkout with the same model tokenizer. Each contains two
Chinese user messages with full source documents and one assistant reply.
The generator renders the chat template with a generation prompt, encodes
all messages together, and verifies the exact token count and SHA-256.

```bash
go run ./bench/prefill-compare/corpus -chats -model "$MODEL" -output-dir "$RUN/corpora"
```

| Input | Tokens | Final chunk at 512 | SHA-256 of little-endian token IDs |
| --- | ---: | ---: | --- |
| `chat-serving.i32` (request cancellation) | 39150 | 238 | `7961b3541a2681e1391cd4db1cecafd88e85d85885e18a39b33d1dcf71b75f46` |
| `chat-handoff.i32` (prefill performance handoff) | 85281 | 289 | `731c2a6b678a994c5109d93ce5644d2a904e9b9e80bf0fcf6777975e59cace93` |

Run the two inputs in that order in each serve process, with a common
maximum prompt length of 85281 and room for 64 greedy tokens. Alternate
engine order across rounds and report each chat's paired ratios separately.
The `long-chats` suite verifies both input hashes. For a two-round screen
with one warmup and one timed prefill per chat, run

```bash
python3 bench/prefill-compare/interleave.py \
  --model "$MODEL" --yuuka-bin "$YUUKA_COMPARE" --strix-bin "$STRIX_COMPARE" \
  --suite long-chats --chat-dir "$RUN/corpora" --mode serve --kv-type f16 \
  --rounds 2 --chunk 512 --warmup 1 --reps 1 --decode 64 --save-logits \
  --output-dir "$RUN/chats"
```

### 7. Milestone / pre-merge full gate

Run before phase sign-off or merging to `main`:

```bash
ctest --test-dir build -j4 --output-on-failure
YUUKA_TEST_QWEN4_MODEL="$YUUKA_TEST_QWEN4_MODEL" go test -race -tags hip ./...
```

If serve-vs-cold calibration shows bias beyond round-to-round noise, record the final archived acceptance table with `--mode cold --rounds 5`.
