# Qwen3.8-Flash-Next (`qwen4exp`) Prefill Optimization

Sub-module documentation index for optimizing `qwen4exp` HIP chunked prefill throughput on AMD `gfx1151`.

- [Prefill optimization roadmap](roadmap.md) — Baseline attribution, target throughput, four-phase optimization schedule (`P1`–`P4`), deferred `rocm_wmma_gemm` decision gate, change-scale estimates, and `AI`-container acceptance criteria.
- [Phase P1 handoff spec](p1.md) — Self-contained implementation contract for single-launch FP32-tile `BF16` router GEMM (`GemmAuto`) and dense-regime QSA routing to `attention_wmma.hip`, plus `AI`-container correctness and attribution gates.
