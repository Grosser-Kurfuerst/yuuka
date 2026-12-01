# Qwen3.8-Flash-Next (`qwen4exp`) adaptation

Module documentation index for adapting the `Qwen3.8-Flash-Next` (`qwen4exp`) hybrid MoE architecture to `yuuka` on `gfx1151`.

- [Architecture and module adaptation](design.md) — Target scope, module boundaries, exact operator contracts, and design rationale for supporting `Qwen3.8-Flash-Next` (`GSQ-RCO-IQ3_S`) across CPU reference, HIP execution, memory management, and serving.
- [Phased development plan](roadmap.md) — Six-phase implementation schedule, concrete change points, estimated scale, and `AI`-container acceptance gates.
- [Phase 1 handoff spec](phase1.md) — Self-contained implementation contract for `BF16`/`Q2_0`/`IQ4_NL`/`IQ4_XS`/`IQ3_XXS` CPU decoders, `model/qwen4exp` loader, `yuuka inspect`, and `AI`-container acceptance checks.
- [Phase 2 handoff spec](phase2.md) — Self-contained implementation contract for stateless `backend/cpu` primitives, `model/qwen4exp` CPU reference forward pass (HC, PLE, `Sigmoid` GDN, QSA, dual-track paged cache/snapshot), chat rendering, 4-layer fixture, and real-model CPU alignment checks.
- [Phase 3 handoff spec](phase3.md) — Self-contained implementation contract for `BF16`/`IQ4_NL`/`IQ4_XS`/`IQ3_XXS`/`Q2_0` HIP decoders, `Sigmoid` GDN, 4-stream HC, PLE, QSA, `512`-expert `K=640` MoE kernels, C ABI 15 / Go bridge updates, and `AI`-container CTest acceptance gates.
- [Phase 4 handoff spec](phase4.md) — Self-contained implementation contract for `engine/gpu` single-token `qwen4exp` decode (`Qwen4Model`, `Qwen4Session`, `Qwen4Runtime`, `plan_qwen4exp.go`), tiered `52 GiB` device / `27 GiB` mmap PLE residency, UMA admission check, HIP Graph replay, `YQ4S` snapshots, and real-model GPU decode parity.
- [Phase 5 & 6 handoff spec](phase5_6.md) — Self-contained implementation contract for `qwen4exp` HIP chunked prefill with `blk.47` final-row cropping, `512`-expert `kTileJ` calibration, CLI (`yuuka run`/`bench`) and `yuuka-server` serving integration with dual-track prefix caching, official `gfx1151` benchmark reporting, and final regression gates.
- [Prefill optimization](prefill-optimization/README.md) — Sub-module index and phased roadmap (`P1`–`P6c`) for optimizing `qwen4exp` HIP prefill throughput on `gfx1151` to `>= 1.1× strix-llama.cpp`.
