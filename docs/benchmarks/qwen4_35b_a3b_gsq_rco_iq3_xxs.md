# Qwen4-35B-A3B GSQ-RCO IQ3_XXS + Q8_0 PLE (qwen4exp) benchmark

Single-request prefill and decode of the mixed-quantization `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
checkpoint with its separate Q8_0 PLE table shard. The initial tables were
measured on 2026-12-15 on the `model/qwen4exp` tree at commit
`54864e4e1a226c917f573aeb487b531c81d14da1`, and the follow-up route cells on
the working tree after `3a71b05`; both groups are kept below as historical
sections. The current full re-measurement after the mixed-quantization routes
and prefill fusions landed is recorded in
[Re-measurement on 2026-12-15 (commit 5262df9)](#re-measurement-on-2026-12-15-commit-5262df9).
The report records the mixed-quantization wide F16 route, the independent
gate/down expert routes, and the fused SSM convolution support added for
Q4_K/Q5_K/Q6_K/IQ4_XS; historical results from earlier checkpoints are in the
Qwen4 UD-Q4_K_M report.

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

## Follow-up route measurements (2026-12-15, working tree after `3a71b05`)

The follow-up mixed-quantization work added the shared quantization descriptor
and route tables, the generalized narrow pair, the K-quant hyper-connection
outlier path, and the IQ codebook F16 WMMA expert route. The tables above are
the baseline at `54864e4`; the cells below were measured on the working tree
after `3a71b05` under the same device/runtime and protocol unless noted.

Correctness evidence on the follow-up tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass, including the
  generalized IQ F16 expert correctness/tile-invariance cases over all nine
  instantiated codebooks (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS, IQ4_XS,
  IQ4_NL, IQ1_M, Q2_0), the Q4_K/Q5_K/Q6_K hyper-connection outlier cases, and
  the generalized narrow-pair BF16/F16/K-quant/IQ4_XS cases.
- `go test -tags hip -short ./engine/gpu ./backend/hip`: pass, including the
  Go/HIP descriptor comparison and the route-candidate coverage tests.
- The follow-up tree adds the generalized K-quant `MOE_REDUCE_HC_COMBINE_Q8`
  injection and the opt-in `Q8_0` load-time prefill re-encode tests; the
  `hip_hc_correctness` suite passes the Q4_K/Q5_K/Q6_K reduction-injection
  cases against the split sequence, and `TestQwen4PrefillReencodeQ8` covers the
  copy's admission, buffer separation, and prefill correctness. The GSQ
  checkpoint itself keeps the re-encode option off.
- `TestRealQwen4ExpGSQCPUPrefill`: with `YUUKA_TEST_QWEN4_MODEL` and
  `YUUKA_TEST_QWEN4_SHARD`, three short prompts (5, 7, and 10 tokens) matched
  the pure-Go CPU reference at max logit abs 1.33e-4, logit relative RMS
  1.07e-5, layer relative RMS 2.32e-5, and identical 6-token greedy
  continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics` with
  `YUUKA_TEST_QWEN4_FAST_NUMERICS=1`: top-10 overlap 10/10 and identical
  64-token greedy continuations on every cell, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift); the 0.999 logit-cosine criterion remains unmet at
  0.9895-0.9972 (recorded, not relaxed), matching the baseline precedent.

Isolated expert-route sweep on the GSQ geometry (`yuuka_moe_sweep --compact
--diverse-skew --experts 256 --used 8 --hidden 2048 --ffn 512`; diagnostic
total pipeline ms, 512 rows, `--tile-j 64` non-fused for int8):

| Gate/down pair | F16 WMMA ms | int8 WMMA / FP32 ms | Decision |
| --- | ---: | ---: | --- |
| IQ1_M / IQ2_XXS | 2.74 | 16.24 (FP32 grouped) | F16 from 128 rows |
| IQ2_XXS / IQ3_S | 3.03 | 4.50 | F16 from 512 rows |
| IQ2_XS / IQ2_S | 3.07 | 3.60 | F16 from 512 rows |
| IQ2_S / IQ3_S | 3.18 | 3.68 | F16 from 512 rows |
| IQ3_S / IQ3_S | 3.34 | 3.97 | F16 from 512 rows |
| IQ3_XXS / IQ3_S | 3.12 | 3.69 | F16 from 512 rows |
| IQ4_XS / IQ3_S | 2.94 | 3.73 | F16 from 512 rows |
| IQ4_NL / IQ4_NL | 2.74 | 3.74 | F16 from 512 rows |
| Q2_0 / Q2_0 | 2.27 | 3.17 | F16 from 512 rows |

At 128 rows the int8 WMMA route with the 16-assignment tile won the remaining
IQ pairs (for example IQ2_XXS/IQ3_S 1.98 vs 2.41 ms), so Auto keeps int8 below
512 rows. IQ1_M has no int8/Q8 route and its FP32 grouped fallback is 4.60 ms
at 128 rows against 1.99 ms for F16, so it promotes from 128 rows. The
assignment-tile ordering stays 16 / 32 / 64 at the existing row buckets; the
IQ sweep measured the same ordering at 128, 256, 512, and 2048 rows.

Follow-up 512-row fast-route attribution (`BenchmarkRealQwen4GPUAttribution`,
same environment as the baseline table):

| Operation | Baseline (ms) | Follow-up (ms) |
| --- | ---: | ---: |
| Total attributed prefill | 282.24 | 272.30 |
| Dense GEMM total | 98.55 | 95.47 |
| MoE gate/up (F16 WMMA) | 66.95 | 62.38 |
| MoE down (F16 WMMA) | 29.65 | 32.34 |
| Recurrent chunk | 20.17 | 20.10 |
| HC up/read-mix Q8 | 17.41 | 17.67 |
| MoE reduce + HC combine Q8 | 12.63 | 13.42 |
| Paired beta/alpha (`prefill_q8_0_pair`) | — | 5.55 |

The mixed K-quant hyper-connection path is selected for the Q4_K outlier layer
and covered by the native and Go tests; the GSQ trunk's outlier is the
unexecuted MTP block, so it has no trunk attribution cell. The fused
`MOE_REDUCE_HC_COMBINE_Q8` pass now also accepts Q4_K/Q5_K/Q6_K injection
weights (`u[2]`, 0 = Q8_0), sharing `decode_span4` with `HC_NORM_QUANT_Q8`, so
the outlier layer keeps the fused reduce/combine in addition to the fused
norm/quant and up/read-mix. The shared-expert Q8_0 fused SwiGLU WMMA route was
screened at 2048->512, 512 rows and rejected: 0.286 ms fused against 0.134 ms
for the two MMQ projections sharing one Q8_1 tile.

The assignment-tile re-sweep on the same GSQ geometry (256 experts, top-8,
hidden 2048, FFN 512, compact diverse-skew, `--route mmq`) measured the best
tile per row for each gate/down pair (total pipeline ms in parentheses):

| Gate/down pair | 128 rows | 256 rows | 512 rows | 2048 rows |
| --- | --- | --- | --- | --- |
| IQ2_XXS/IQ3_S | 16 (1.994) | 32 (2.668) | 32 (3.952) | 64 (13.463) |
| IQ2_XS/IQ2_S | 64 (1.997) | 16 (2.363) | 64 (3.613) | 32 (11.770) |
| IQ2_S/IQ3_S | 32 (2.080) | 32 (2.466) | 64 (3.761) | 64 (11.803) |
| IQ3_S/IQ3_S | 64 (2.438) | 32 (2.797) | 64 (4.035) | 64 (12.199) |
| IQ3_XXS/IQ3_S | 32 (2.134) | 32 (2.502) | 64 (3.768) | 32 (11.738) |
| IQ4_XS/IQ3_S | 64 (2.024) | 32 (2.490) | 64 (3.768) | 64 (11.776) |
| IQ4_NL/IQ4_NL | 64 (2.001) | 32 (2.521) | 64 (3.745) | 64 (11.765) |
| Q2_0/Q2_0 | 32 (1.612) | 32 (2.027) | 64 (3.199) | 32 (10.748) |
| Q4_K/Q4_K | 32 (3.127) | 32 (3.661) | 64 (5.179) | 64 (14.539) |
| Q6_K/Q6_K | 32 (6.044) | 32 (6.557) | 64 (7.708) | 64 (19.442) |

The differences among neighboring tiles on the IQ rows are within a few
percent except the 128-row tile everywhere; the K-quant rows prefer tile 32 at
128 and 256 rows. The current `qwen4MoEPrefillTile` 16/32/64 table stays (the
F16 WMMA route takes over at 512 rows for IQ pairs and at 128 rows for
K-quants/Q8_0, so the int8 tile is below those floors or behind the F16
opt-out); `moeAssignmentTile` keeps the qwen3.6/Qwen4 measured table because
this sweep used the GSQ geometry.

The opt-in load-time Q8_0 prefill copy (`Qwen4ExpOptions.ReencodePrefillQ8`,
`--prefill-reencode-q8`) is covered by the four-layer fixture test:
re-encoded prefill logits against the fast baseline measured max abs `6.44e-4`,
relative RMS `3.90e-3`, and matching top-1 `37/37`; the test also checks the
admission delta equals the reported `PrefillReencodeBytes`, the original and
copy buffers are distinct, the prefill plan reads the copy, and the decode plan
reads no re-encoded buffer. The GSQ checkpoint keeps the option off because its
dense and expert dtypes already have direct routes.

Additional single-request and serving cells on the working tree under the same
protocol (prompt 128 tokens for the 128 cells; 1 warmup, 3 repetitions, medians;
intermittent unrelated host GPU activity inflated the 32768 p95 to 51.988 s
prefill / 7.521 s decode while its p50 stayed consistent across two runs):

| Prompt | Decode | Chunk | Context | KV | Graph | Prefill p50 | Decode p50 | Decode tok/s (p50) |
| ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 128 | 128 | 512 | 512 | F16 | off | 0.114 s (1126.08 tok/s) | 2.527 s | 50.25 |
| 128 | 128 | 512 | 512 | F16 | on | 0.114 s (1124.86 tok/s) | 2.539 s | 50.03 |
| 128 | 128 | 512 | 512 | F32 | off | 0.117 s (1094.34 tok/s) | 2.545 s | 49.91 |
| 128 | 128 | 512 | 512 | Q8_0 | off | 0.116 s (1101.55 tok/s) | 2.541 s | 49.98 |
| 128 | 256 | 512 | 512 | F16 | off | 0.114 s (1124.62 tok/s) | 5.130 s | 49.71 |
| 32768 | 128 | 2048 | 32960 | F16 | off | 17.682 s (1853.14 tok/s) | 2.810 s | 45.20 |

In-process continuous-serving cells on the same checkpoint with the production
fast prefill route (`BenchmarkRealQwen4GPUServingConcurrency`, F16 KV, graph
off, prompt 128, 64 generated tokens per request, one warmup request, then the
measured batch):

| Concurrency | Requests | Wall | Aggregate tok/s | p50 TTFT | p50 request latency |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 4.061 s | 47.28 | 118.29 ms | 1353.41 ms |
| 4 | 8 | 10.973 s | 46.66 | 314.01 ms | 5529.20 ms |

The concurrency-4 cell interleaves per-request plans and adds no aggregate
throughput over the single-request path; its residency is 15,672,525,856 bytes
against 15,636,815,392 bytes for the concurrency-1 pool. MTP speculative decode
(`BenchmarkRealQwen4GPUMTP`, prompt 128, 128 generated, max draft 3, graph off)
measured 54.44/54.53/55.47 tok/s (median 54.53) with 128/128 draft tokens
accepted; its separate MTP prefill (which runs the full last-layer FFN and
builds draft KV) took 713.59-727.10 ms and decode took 2.307-2.351 s. Against
the direct 50.25 tok/s decode cell, the greedy acceptance here is 1.085x.

## Re-measurement on 2026-12-15 (commit 5262df9)

The full single-request, feature, attribution, serving, and MTP matrix was rerun
on 2026-12-15 on the `model/qwen4exp` tree at commit
`5262df9097d41c42b2ca0a400c6ae1f7a97a8db7`. The model shard SHA-256 values were
re-verified and match the table above; the protocol is unchanged (F16 KV,
greedy, 1 warmup, 3 timed repetitions, p50, one GPU process at a time) except
the host kernel is now `7.3.8-1-pve` and power/thermal remain unpinned
(`rocm-smi` reported 58 °C and 18.6 W idle after the run). These cells are the
current record; the sections above remain the historical baseline.

Correctness gates on this tree:

- `go test ./...`, `go test -race ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go build ./...`, and `go build -tags hip ./...`
  pass; `gofmt -l` reports no files.
- `go test -tags hip -short ./engine/gpu ./backend/hip` passes.
- `ctest --test-dir build --output-on-failure -j4`: 30/30 pass in 69.57 s.
- `TestRealQwen4ExpGSQCPUPrefill`: pass, with maxima max logit abs
  `1.32561e-4`, logit relative RMS `1.06967e-5`, layer relative RMS
  `2.323e-5`, and identical 6-token greedy continuations on all three prompts.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10 and identical
  64-token greedy continuations on every cell; teacher-forced PPL 1.852894 vs
  1.852894 (`0.0000%` drift); logit cosine 0.988841-0.997221, so the 0.999
  criterion remains unmet and the test exits nonzero on that criterion alone
  (recorded, not relaxed).

Prefill:

| Prompt tokens | Chunk | Context | Prefill p50 (s) | Prefill tok/s (p50) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 512 | 0.112 | 1138.68 |
| 512 | 512 | 640 | 0.262 | 1953.31 |
| 2048 | 2048 | 2176 | 0.948 | 2161.42 |
| 8192 | 2048 | 8320 | 4.110 | 1993.15 |

Decode:

| Prompt tokens | Decode tokens | Chunk | Context | Prefill p50 (s) | TTFT p50 (s) | Decode p50 (s) | Decode tok/s (p50) | KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 128 | 128 | 512 | 512 | 0.114 | 0.114 | 2.529 | 50.23 | F16 |

Feature matrix (single request, prompt 128 tokens for the 128 cells):

| Prompt | Decode | Chunk | Context | KV | Graph | Re-encode | Prefill p50 (tok/s p50) | Decode p50 (s) | Decode tok/s (p50) |
| ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| 128 | 128 | 512 | 512 | F16 | off | off | 0.114 s (1126.77) | 2.529 | 50.23 |
| 128 | 128 | 512 | 512 | F16 | on | off | 0.114 s (1122.71) | 2.537 | 50.06 |
| 128 | 128 | 512 | 512 | F32 | off | off | 0.117 s (1098.56) | 2.541 | 49.98 |
| 128 | 128 | 512 | 512 | Q8_0 | off | off | 0.117 s (1092.62) | 2.539 | 50.03 |
| 128 | 256 | 512 | 512 | F16 | off | off | 0.114 s (1127.14) | 5.082 | 50.18 |
| 128 | 128 | 512 | 512 | F16 | off | on | 0.127 s (1005.67) | 2.524 | 50.32 |
| 32768 | 128 | 2048 | 32960 | F16 | off | off | 17.741 s (1847.05) | 2.807 | 45.25 |

The opt-in `--prefill-reencode-q8` copy stays slower than the direct mixed-route
prefill and off by default; the 32768-token cell had a clean p95 of 17.758 s on
this run.

Attribution at 512 rows (`BenchmarkRealQwen4GPUAttribution`,
`YUUKA_QWEN4_FAST_NUMERICS=1`, `YUUKA_QWEN4_PROFILE_ROWS=512`, diagnostic device
timings, not release results):

| Operation | Baseline `54864e4` (ms) | Follow-up `3a71b05` (ms) | Current `5262df9` (ms) |
| --- | ---: | ---: | ---: |
| Total attributed prefill | 282.24 | 272.30 | 275.22 |
| Dense GEMM total | 98.55 | 95.47 | 96.04 |
| MoE gate/up (F16 WMMA) | 66.95 | 62.38 | 63.53 |
| MoE down (F16 WMMA) | 29.65 | 32.34 | 32.77 |
| Recurrent chunk | 20.17 | 20.10 | 20.00 |
| HC up/read-mix Q8 | 17.41 | 17.67 | 17.73 |
| MoE reduce + HC combine Q8 | 12.63 | 13.42 | 13.43 |
| Paired beta/alpha (`prefill_q8_0_pair`) | — | 5.55 | 5.96 |

The current run's attributed wall was 280.29 ms against 275.22 ms summed event
time; the route mix and per-class shares match the follow-up diagnostic within
run-to-run spread.

In-process continuous serving (`BenchmarkRealQwen4GPUServingConcurrency`, F16
KV, graph off, prompt 128, 64 generated tokens per request, one warmup request,
then the measured batch):

| Concurrency | Requests | Wall | Aggregate tok/s | p50 TTFT | p50 request latency |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 4.059 s | 47.30 | 117.13 ms | 1353.42 ms |
| 4 | 8 | 10.917 s | 46.90 | 311.71 ms | 5478.05 ms |

The concurrency-4 residency is 15,672,525,856 bytes against 15,636,815,392 bytes
for the concurrency-1 pool and adds no aggregate throughput over the
single-request path. MTP speculative decode (`BenchmarkRealQwen4GPUMTP`, prompt
128, 128 generated, max draft 3, graph off) on 2026-12-16 measured
55.66/55.14/54.63 tok/s (median 55.14) with 128/128 draft tokens accepted in
every run; its separate MTP prefill (full last-layer FFN and draft KV) took
705.62-771.89 ms (median 718.71 ms) and decode took 2.299-2.343 s (median
2.322 s). After the 2026-12-17 batched MTP draft-KV prefill fix and the
production fast-prefill default in the benchmark, the same cell measured
55.95/55.94/54.95 tok/s (median 55.94) with 128/128 accepted, MTP prefill
118.42-162.92 ms (median 120.21 ms) and decode 2.288-2.329 s (median 2.288 s).
Against the direct 50.23 tok/s decode cell, greedy acceptance is 1.114x.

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
- **Selected:** the F16 WMMA expert route covers every IQ codebook; IQ1_M is
  promoted from 128 rows and the remaining IQ codebooks from 512 rows, with the
  measured sweep cells above. The generalized narrow pair covers BF16 and the
  K-quants on prefill and is fast-gated on decode; the Q4_K/Q5_K/Q6_K
  hyper-connection outlier keeps the fused norm/quant, up/read-mix, and
  reduce/combine path.
- **Selected:** the opt-in `ReencodePrefillQ8` load-time Q8_0 prefill copy is
  available for future codebook dtypes without a bespoke prefill kernel; it is
  off by default and charges `PrefillReencodeBytes` to UMA admission.
- **Rejected:** fused WMMA SwiGLU for the shared-expert Q8_0 gate/up pair (2x
  slower than the split MMQ pair sharing one Q8_1 tile).
- **Rejected:** lowering the int8 MMQ assignment tile for the remaining IQ
  codebooks below 512 rows when the F16 route is eligible; measured F16 wins
  only at 512 rows and above.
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
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 128 --decode-tokens 256 --warmup 1 --reps 3 --chunk-size 512 --ctx 512
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip \
  --prompt-tokens 32768 --decode-tokens 128 --warmup 1 --reps 3 --chunk-size 2048 --ctx 32960
# Opt-in load-time Q8_0 prefill copy (off by default):
/tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" --backend hip --prefill-reencode-q8 \
  --prompt-tokens 128 --decode-tokens 128 --warmup 1 --reps 3 --chunk-size 512 --ctx 512
```

Attribution reproduction:

```bash
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=512 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
  YUUKA_QWEN4_SERVING_CONCURRENCY=4 YUUKA_QWEN4_SERVING_REQUESTS=8 \
  go test -tags hip -run '^$' -bench BenchmarkRealQwen4GPUServingConcurrency \
  -benchtime=1x -v ./serving

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4GPUMTP \
  -benchtime=1x -v ./engine/gpu
```

## Known limits

- No llama.cpp comparison was run for this mixed-quantization checkpoint.
- Serving throughput, concurrency, speculative decoding, MTP, graph replay, and
  KV-format variants are limited to the single-node cells above; concurrency-4
  interleaving measured no aggregate speedup, and power/thermal/clock pinning
  is not recorded. An earlier follow-up had intermittent unrelated host GPU
  activity inflating the 32768-token p95, while the current re-measurement was
  clean (p50 17.741 s, p95 17.758 s).
- Only single-node single-request prefill/decode and the small serving batch
  above were measured; no llama.cpp comparison or shard-aware reference exists
  for this checkpoint.
- The short-prompt CPU parity gate passes (max logit abs 1.33e-4, layer RMS
  2.32e-5); the fast-route cosine criterion stays recorded as unmet at
  0.9888-0.9972 on the current re-measurement, while top-10, greedy
  continuation, and teacher-forced PPL pass on every cell.
- The checkpoint requires the auxiliary Q8_0 PLE shard; the main file alone is
  not a complete model.
