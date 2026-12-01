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

### 5. Milestone / pre-merge full gate

Run before phase sign-off or merging to `main`:

```bash
ctest --test-dir build -j4 --output-on-failure
YUUKA_TEST_QWEN4_MODEL="$YUUKA_TEST_QWEN4_MODEL" go test -race -tags hip ./...
```

If serve-vs-cold calibration shows bias beyond round-to-round noise, record the final archived acceptance table with `--mode cold --rounds 5`.
