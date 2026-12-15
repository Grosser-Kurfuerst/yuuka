# Qwen4-35B-A3B GSQ-RCO IQ3_XXS + Q8_0 PLE (qwen4exp) benchmark

Single-request prefill and decode of the mixed-quantization `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
checkpoint with its separate Q8_0 PLE table shard. All cells below were
measured on 2026-12-15 on the `model/qwen4exp` tree at commit
`54864e4e1a226c917f573aeb487b531c81d14da1`. The report records the
mixed-quantization wide F16 route, the independent gate/down expert routes, and
the fused SSM convolution support added for Q4_K/Q5_K/Q6_K/IQ4_XS; historical
results from earlier checkpoints are in the Qwen4 UD-Q4_K_M report.

## Environment and protocol

| Field | Value |
| --- | --- |
| Date | 2026-12-15 |
| Model | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`; auxiliary PLE shard `Qwen4-35B-A3B-ngram-Q8_0.gguf` |
| Model SHA-256 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` (main); `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` (PLE shard) |
| Model size | 15,537,914,144 bytes (main) + 21,760,487,616 bytes (PLE shard) = 37,298,401,760 bytes |
| Architecture | `qwen4exp`; 40 trunk layers (10 QSA sparse-attention, 30 gated-delta-net recurrent) plus one unexecuted MTP draft block; hidden 2048, 256 experts top-8, expert FFN 512, PLE layer 1 head width 128 |
| Quantization | GSQ-RCO IQ3_XXS preset; dense attention/recurrent Q4_K/Q5_K/Q6_K/IQ4_XS/BF16, shared experts and hyper-connections Q8_0, routed experts IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_M/Q4_K, PLE table Q8_0 in the auxiliary shard |
| Tokenizer / chat template | GGUF-embedded (`gpt2` tokenizer, `qwen4` pre-tokenizer, vocab 248,320) |
| Device | AMD Radeon 8060S (gfx1151), 20 CUs, 120 GiB UMA |
| ROCm / HIP | ROCm core 10.1.0; HIP 7.16.26385-0000000 |
| Host | AMD Ryzen AI MAX+ 395, 32 threads, 120 GiB |
| Kernel / driver / firmware | Linux kernel 7.3.7-1-pve; amdgpu driver version not recorded |
| Power / thermal | not pinned; sclk levels 600/601/2900 MHz observed; thermals not recorded |
| Go | go1.24.4 linux/amd64, `-tags hip` |
| Commit | `54864e4e1a226c917f573aeb487b531c81d14da1` |
| Reference implementation | n/a; no llama.cpp comparison table in this report |
| Sampling | greedy (temperature 0) |
| KV format | F16 |
| Prefill chunk | 512 for the 128- and 512-token cells; 2048 for the 2048- and 8192-token cells |
| Warmup / repetitions / statistic | 1 warmup, 3 timed repetitions, p50 |
| Concurrency | 1 |
| Prompt set / token stream | Tokenized repetition of `The quick brown fox jumps over the lazy dog. ` truncated to the row length; decode cells continue greedily from the 128-token prompt |

## Correctness gates

Run before the performance tables on the same tree:

- `go test ./...` — pass.
- `go test -race ./...` — pass.
- `go vet ./...` — pass.
- `go test -tags hip -short ./engine/gpu ./backend/hip` — pass.
- `ctest --test-dir build --output-on-failure` — 30/30 pass, including the new
  `hip_iq_moe_correctness`, `hip_iq_moe_mmq_correctness`, `hip_ple_correctness`,
  `hip_gemm_f16_correctness`, `hip_gemm_f16_tile_invariance`, and
  `hip_ssm_conv_f16_exact` cases for IQ2_XS/IQ1_M, PLE Q8_0/BF16, and
  Q4_K/Q5_K/Q6_K/IQ4_XS wide F16 and fused SSM convolution.
- Real-model smoke: with the main file and `--shard` PLE file, `inspect` reports
  912 tensors and the full mixed dtype summary; a 141-token prompt with
  `--max-tokens 8` produced the same greedy text in the default fast route and
  with `--prefill-exact` (` The quick brown fox jumps over the lazy`).

## Prefill

| Prompt tokens | Chunk | Context | Prefill p50 (s) | Prefill tok/s (p50) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 512 | 0.112 | 1138.57 |
| 512 | 512 | 640 | 0.281 | 1825.00 |
| 2048 | 2048 | 2176 | 1.065 | 1923.47 |
| 8192 | 2048 | 8320 | 4.611 | 1776.63 |

## Decode

| Prompt tokens | Decode tokens | Chunk | Context | Prefill p50 (s) | TTFT p50 (s) | Decode p50 (s) | Decode tok/s (p50) | KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 128 | 128 | 512 | 512 | 0.114 | 0.114 | 2.547 | 49.87 | F16 |

## Route attribution (diagnostic)

Device attribution of one 512-row fast prefill on the same host with
`BenchmarkRealQwen4GPUAttribution` (`YUUKA_QWEN4_FAST_NUMERICS=1`,
`YUUKA_QWEN4_PROFILE_ROWS=512`, `-benchtime=1x`). These are diagnostic device
timings, not release results.

| Operation | Before wide F16 mixed route (ms) | Current (ms) |
| --- | ---: | ---: |
| Total attributed prefill | 296.74 | 282.24 |
| Dense GEMM total | 107.62 | 98.55 |
| MoE gate/up int8 WMMA | — | 66.95 |
| MoE down int8 WMMA | — | 29.65 |
| Recurrent chunk | — | 20.17 |
| HC up/read-mix Q8 | — | 17.41 |
| MoE reduce + HC combine Q8 | — | 12.63 |

The dense projections selected by the wide F16 route at 512 rows include
`attn_qkv` 2048->8192, `attn_gate` 2048->4096, `attn_q` 2048->8192,
`attn_output` 4096->2048, and `ssm_out` 4096->2048 across Q4_K/Q5_K/Q6_K/IQ4_XS;
the `attn_qkv` cells also use the fused four-tap SSM convolution epilogue.

## Decisions and rejected routes

- **Selected:** the wide F16 WMMA dense route decodes Q4_K, Q5_K, Q6_K, and
  IQ4_XS directly on the 256-channel tile and fuses the SSM convolution for the
  mixed-quantization checkpoint's attention/recurrent shapes. All new dtype/tile
  cells are pinned by the native F16 correctness, tile-invariance, and fused SSM
  convolution tests.
- **Selected:** `qwen4exp` expert gate/up and down routes are selected
  independently; compact intermediate activations are used only when both sides
  are int8 WMMA. The mixed-route selection and the IQ2_XS descriptor schedule
  are validated by the native IQ MoE tests and the real-model fast-vs-exact
  smoke.
- **Rejected:** extending the dense int8 MMQ measured direct-shape table to the
  GSQ shapes did not change the attribution or the bench totals (107.6 vs 109.0 ms
  dense at 512 rows) and was reverted.
- **Rejected:** replacing the shared-memory IQ4 LUT path with the gfx1151 nibble
  permutation lookup for dense and expert MMQ measured 12% slower on the GSQ
  dense projections and was reverted.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
go build -tags hip -o /tmp/yuuka-hip ./cmd/yuuka
go test ./...
go test -race ./...
go vet ./...
go test -tags hip -short ./engine/gpu ./backend/hip
ctest --test-dir build --output-on-failure

MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
PLE=/path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf
sha256sum "$MODEL" "$PLE"  # must match the hashes above

/tmp/yuuka-hip inspect --model "$MODEL" --shard "$PLE"
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 128 --decode-tokens 8 --warmup 1 --reps 3 --chunk-size 512 --ctx 512
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 512 --decode-tokens 8 --warmup 1 --reps 3 --chunk-size 512 --ctx 640
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 2048 --decode-tokens 8 --warmup 1 --reps 3 --chunk-size 2048 --ctx 2176
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 8192 --decode-tokens 8 --warmup 1 --reps 3 --chunk-size 2048 --ctx 8320
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 128 --decode-tokens 128 --warmup 1 --reps 3 --chunk-size 512 --ctx 512
```

Attribution reproduction:

```bash
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=512 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
```

## Known limits

- No llama.cpp comparison was run for this mixed-quantization checkpoint.
- Serving throughput, concurrency, graph replay, speculative decoding, MTP, and
  KV-format variants were not measured in this report.
- Only the 128-token decode cell and prompt lengths up to 8192 were measured;
  256-token decode, 32768-token prompts, and power/thermal pinning are not
  recorded.
- Full CPU-reference logit parity for the GSQ checkpoint was not measured; the
  correctness evidence is the native kernel suite plus the fast-vs-exact greedy
  smoke.
- The checkpoint requires the auxiliary Q8_0 PLE shard; the main file alone is
  not a complete model.
