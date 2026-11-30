# Qwen3.8-Flash-Next (`qwen4exp`) Prefill Optimization

Sub-module documentation index for optimizing `qwen4exp` HIP chunked prefill throughput on AMD `gfx1151`.

- [Prefill optimization roadmap](roadmap.md) — Baseline attribution, target throughput, four-phase optimization schedule (`P1`–`P4`), deferred `rocm_wmma_gemm` decision gate, change-scale estimates, and `AI`-container acceptance criteria.
- [Phase P1 handoff spec](p1.md) — Self-contained implementation contract for single-launch FP32-tile `BF16` router GEMM (`GemmAuto`) and dense-regime QSA routing to `attention_wmma.hip`, plus `AI`-container correctness and attribution gates.
- [Phase P2 handoff spec](p2.md) — Implementation contract for `YUUKA_OP_CAST_BF16`, `rocBLAS BF16` dense GEMM with shared activation casts, narrow-output `BF16` kernel (`n_out < 64`), and dense `IQ4_NL` int8 `MMQ` (`ffn_down_shexp`), plus post-P2 attribution measurements.
- [Phase P2b handoff spec](p2b.md) — Two-stage implementation contract closing the remaining `dense_gemm` gap: Stage P2.1 (dense `IQ4_XS` `MMQ` + `qwen4exp` K-quant `direct_mmq` enablement) and Stage P2.2 (native `gfx1151` `BF16` Direct-WMMA wide tile + Split-K for `hc_down`/`hc_up`/`ple_key`), with aligned and irregular prompt acceptance gates.
- [Phase P3 handoff spec](p3.md) — Implementation contract for long-context sparse `qsa_attention` (`pos + rows > 2051`) 12-head (`24/2/256`) `16`-key FP16-WMMA kernel with vectorized loads and single-buffered bank-free LDS, plus vectorized decode `kv_load`.
- [Phase P4 handoff spec](p4.md) — Implementation contract for `hc.hip` `float4` vectorization, fused `moe_gate_up_mmq` SwiGLU-to-`Q8_1` epilogue (`op.u[1] == 1`), IQ occupancy audit, and final upstream benchmark/kernel doc refresh.
