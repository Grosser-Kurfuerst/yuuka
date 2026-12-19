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

## Small-batch MTP decode (2026-12-17)

Work on the `qwen4exp` MTP decode gap, measured on the same GSQ-RCO
checkpoint, PLE shard, and host as the sections above, on the working tree
after `1d6a055`. Protocol is unchanged (F16 KV, greedy,
single GPU process, three benchmark repetitions per cell; the first repetition
carries first-touch weight loading, so the prefill medians include it). The MTP
prompt stream is the same repeated sentence; context `128` cells generate 128
tokens and `512`/`2048`/`8192` cells 64 tokens.

Route changes on this tree:

- The two-to-sixteen-row all-logits verify plan takes a dedicated small-batch
  route independent of the 128-row fast-prefill floor: every dense projection
  with a streaming-aligned input uses the packed-span multi-row matvec
  (`gemv_row_multi` now accepts any multiple-of-sixteen K width and clamps a
  partial last step, so the 256-value hyper-connection up projection also takes
  it), the router and all-logits output head use the streaming head, and the
  hyper-connection norm fuses its Q8_0/BF16 injection. The tier-1 and
  non-verify routes are unchanged. `Options.DisableVerifyStreaming` is the A/B
  opt-out.
- The routed experts take the selected-expert multi-row route by default on the
  production fast route, with a multi-row selected router (`MOE_ROUTE` route
  `SELECTED`, one warp per row and no assignment bins) and a four-output-row
  warp tile in the selected down kernel. `Options.DisableMoEVerifySelected`
  restores the grouped work-tile route; `Options.MoEVerifySelected` forces the
  selected route on the tier-1 path. The grouped work-tile path remains the
  prefill route. A four-row gate/up warp tile measured slightly slower and was
  left at one row per warp; an eight-row down tile and the WMMA narrow pair for
  beta/alpha also measured slower and were rejected (beta/alpha pair 1.60 ms
  against 0.49 ms for the split streaming projections at four rows).
- After verification, draft KV for the emitted rows is rebuilt with one batched
  K/V-only draft plan submission instead of one full draft-block run per emitted
  token, and the draft indexer-tail checkpoint is copied on device instead of
  downloaded/uploaded. The draft `eh_proj` uses the packed-span multi-row
  matvec, and the large-vocabulary device argmax uses 1024 threads (the 1024
  thread path was already exercised by the native argmax test at vocab 151936).
- `Options.MTPAdaptiveDepth` now starts at depth 4 at every recorded context
  (128, 512, 2048, and 8192) because depth 4 measured ahead on the production
  route at all four; the acceptance gate still backs off to depth 3 and probes
  again after the hold.
- The four-query packed QSA tile also serves the small verify row block once the
  visible window exceeds the selection budget (`Fast` is set for the verify
  fast tier and `DisableQSAPacked` stays the opt-out). At prompt 2056 the
  four-row `qsa_attention` bucket fell from 15.5 ms scalar to 5.6 ms packed and
  the verify total from 51.0 to 41.4 ms; the MTP greedy gate still matched
  16/16 tokens at prompt 2056 with chunk 2048.
- `YUUKA_QWEN4_MTP_PROFILE=1` now prints the verify, draft-step, and rebuild
  attributions split by opcode, route, shape, row count, and weight leaf, and
  prints across the top-level buckets instead of truncating at eight.

Diagnostic cycle attribution at prompt 128, depth 4, from the profile hook
(per cycle; these are attribution timings, not release results):

| Phase | Before (ms) | After (ms) |
| --- | ---: | ---: |
| Target verify (40 layers, 4 rows) | 50.9 | 36.9 |
| Draft (4 serial steps) | ~11.6 | ~10.4 |
| Draft KV rebuild | ~2.9 | ~0.45 |
| Target checkpoint snapshot | 0.3 | 0.06 |

Verify attribution after the change at rows 4, prompt 128 (top buckets):
`moe_down_selected` 3.13 ms (IQ3_S 8.5%), `moe_gate_up_selected` 2.88 ms
(IQ3_S 7.8%), `lm_head` output head 2.32 ms (Q6_K, 2048->248320), the remaining
streaming dense projections occupy the `lm_head` bucket by shape, and
`recurrent_chunk` 1.21 ms and `qsa_attention` 1.14 ms are the largest non-matmul
buckets. At prompt 2048 the first four-row verify cycle still sits at the
selection-budget boundary and takes the scalar sparse kernel: the verify total
is 51.0 ms and `qsa_attention` alone is 15.5 ms (30.4%). Once the visible
window exceeds the budget (prompt 2056) the packed four-query tile serves the
verify block and `qsa_attention` falls to 5.6 ms with a 41.4 ms verify total;
at 512 the verify total is 37.1 ms and `qsa_attention` 1.65 ms. The draft step
profile at prompt 128 totals 2.67 ms and is dominated by the single-row Q6_K
output head (1.79 ms, 58.7%), with the device argmax second (measured 0.35 ms
with 256 threads before the 1024-thread change; the combined draft phase fell
from ~11.6 to ~10.4 ms per cycle).

MTP decode sweep (production fast route; `vs plain` uses the direct 50.23 tok/s
prompt-128 decode cell from the re-measurement above):

| Context | Config | Decode tokens | Prefill ms | Decode ms | Decode tok/s | vs plain | accepted / drafted |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | MTP depth 2 | 128 | 118.72 | 1892.04 | 67.65 | 1.35x | 128 / 128 |
| 128 | MTP depth 3 | 128 | 119.01 | 1539.58 | 83.14 | 1.65x | 128 / 128 |
| 128 | MTP depth 4 | 128 | 119.22 | 1428.16 | 89.63 | 1.78x | 128 / 128 |
| 128 | MTP adaptive (max 4) | 128 | 119.07 | 1427.67 | 89.66 | 1.78x | 128 / 128 |
| 512 | MTP depth 4 | 64 | 276.28 | 715.32 | 89.47 | — | 64 / 64 |
| 512 | MTP adaptive (max 4) | 64 | 284.43 | 723.72 | 88.43 | — | 64 / 64 |
| 2048 | MTP depth 3 | 64 | 1063.70 | 890.79 | 71.85 | — | 64 / 64 |
| 2048 | MTP depth 4 | 64 | 1065.29 | 804.37 | 79.57 | — | 64 / 64 |
| 2048 | MTP adaptive (max 4) | 64 | 1064.00 | 803.83 | 79.62 | — | 64 / 64 |
| 8192 | MTP depth 3 | 64 | 4551.80 | 974.99 | 65.64 | — | 64 / 64 |
| 8192 | MTP depth 4 | 64 | 4559.20 | 873.09 | 73.30 | — | 64 / 64 |

The previous record on this checkpoint for prompt 128 depth 4 was 54.17 tok/s
(2362.96 ms decode, 124/132 accepted) and 55.94 tok/s after the batched
prefill fix; the current depth-4 cell is 89.63 tok/s at 128, with 128/128
accepted on the repetitive stream, and depth 4 also leads at 512, 2048, and
8192 prompt tokens. The MTP prefill stays within 6-55 ms of plain prefill
(118-119 ms at 128, 274-276 ms at 512, 1056-1083 ms at 2048, and 4.51-4.56 s at
8192).

Route A/B at prompt 128, depth 4, 128 generated tokens (same model/protocol,
one option arm per run):

| Arm | Prefill ms | Decode ms | Decode tok/s | accepted / drafted |
| --- | ---: | ---: | ---: | ---: |
| Default (verify streaming + selected MoE) | 119.22 | 1428.16 | 89.63 | 128 / 128 |
| `YUUKA_QWEN4_MOE_VERIFY_SELECTED=0` (grouped MoE) | 119.31 | 1655.45 | 77.32 | 128 / 128 |
| `YUUKA_QWEN4_DISABLE_VERIFY_STREAMING=1` (tier-1 dense) | 118.83 | 1643.92 | 77.86 | 128 / 128 |
| Both A/B arms off (old verify routes) | 119.08 | 1863.19 | 68.70 | 128 / 128 |

Correctness on this tree:

- `TestRealQwen4MTPMatchesGreedy` passes at prompt 128 with the production fast
  route: selected off (grouped) depths 2 and 3 and selected on depths 2 and 3
  each returned 32/32 greedy tokens with 32/32 accepted; adaptive maxDraft 4
  returned 32/32 greedy tokens with 32/32 accepted. The tiny MTP tests
  (`TestQwen4FusedMTPHeadMatchesCPU`, `TestQwen4MTPDraftMatchesCPU`,
  `TestQwen4MTPPrefillChunksMatchCPU`, `TestQwen4MTPDecodeMatchesGreedy`) pass,
  including partial-acceptance rollback on the tiny fixture.
- `TestSelectVerifyStreamingPath`, `TestSelectQwen4VerifyRoutePath`, and
  `TestQwen4MTPVerifyRouteTable` pin the small-row route predicate and the
  current four-row verify route table.
- Native `hip_prefill_blas_bf16` adds small-row LM head cells for BF16, IQ4_NL,
  and IQ4_XS at K=256 (four rows) and K=768 (three rows); `hip_hc_correctness`
  covers four-row fused hyper-connection norm/inject; `hip_iq_moe_correctness`
  covers one- and four-row grouped/selected IQ pipelines; `hip_moe_correctness`
  covers the multi-row selected router; `hip_plan_validation` covers the
  multi-row selected router dimensions; `hip_argmax_correctness` covers the
  1024-thread large-vocabulary path (vocab 151936, four rows).

Reproduction:

```bash
MODEL="$HOME/llm/models/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE="$HOME/llm/models/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-ngram-Q8_0.gguf"
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_MTP_PROMPT=128 YUUKA_QWEN4_MTP_DECODE=128 YUUKA_QWEN4_MTP_DRAFT=4 \
  go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4GPUMTP \
    -benchtime=1x -v ./engine/gpu
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_MTP_PROMPT=128 YUUKA_QWEN4_MTP_DECODE=16 YUUKA_QWEN4_MTP_DRAFT=4 \
YUUKA_QWEN4_MTP_PROFILE=1 \
  go test -tags 'hip profile' -run '^$' -bench BenchmarkRealQwen4GPUMTP \
    -benchtime=1x -v ./engine/gpu
```

## MTP follow-up: deterministic routing, token chaining, engine loop (2026-12-17)

Follow-up on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy,
single GPU process). The changes on this tree:

- The compact MoE router now emits one expert's assignments in ascending
  routing-slot order (one thread per expert instead of the atomic scatter).
  The F16 WMMA expert route is not bit-invariant to row placement inside a
  tile: repeated fast-prefill runs of the same prompt previously differed by up
  to 2.6 in logits and flipped greedy tokens on a diverse prompt. After the
  ordered scatter, repeated plain prefill logits are identical (max diff 0), and
  `TestRealQwen4MTPMatchesGreedy` matches plain greedy on the diverse prompt at
  depths 2, 3, and 4. Plain fast prefill at prompt 128 measures 115.7-116.0 ms,
  and MTP prefill 121.7-121.9 ms (5.2-5.4% overhead, within the recorded 5-6%
  band); the previous MTP prefill was 118.3 ms.
- The MTP prompt target plan keeps full-row last-layer FFN hidden states for the
  draft KV, then restores the final row's pre-FFN residual/attention output/gates
  and replays the plain-prefill cropped single-row path. Plain-prefill and
  MTP-prefill logits are bit-identical (max diff 0) for both fast and tier-1
  routes (`TestQwen4MTPPrefillLogitsMatchPlain` also covers chunked prompts).
- Draft tokens chain on the device: each draft step's argmax is copied on the
  stream into the next step's token slot and a per-step token array, consecutive
  steps queue without host waits, and one event wait plus one int32 download
  finish the chain. Prompt 128, depth 4, 128 generated tokens measures decode
  1423.7-1425.0 ms, 89.82-89.91 tok/s, 128/128 accepted (89.63 tok/s before this
  follow-up; the draft head remains mostly weight bandwidth).
- `engine.MTPRuntime` (`HasMTP`, `GenerateMTP`) is implemented by
  `Qwen4Runtime`; `engine.Generate` with `Speculative` now runs the MTP loop and
  falls back to prompt-lookup drafting for runtimes without a block or with
  `SpeculativeOptions.DisableMTP`. Accepted tokens are delivered after each
  verification cycle with stop/cancellation checks; the continuous server
  scheduler remains one-token decode.

Diverse prompt partial-acceptance sweep (`TestRealQwen4MTPMatchesGreedy`, 128
prompt tokens, 32 generated tokens, depth 4 on the production fast route; all
cells match plain greedy 32/32):

| Depth | Drafted | Accepted | Ratio | Prefill ms | Decode ms | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 39 | 21 | 0.538 | 133.9 | 872.1 | 36.69 |
| 3 | 43 | 22 | 0.512 | 134.4 | 793.8 | 40.31 |
| 4 | 53 | 20 | 0.377 | 134.6 | 955.5 | 33.49 |

Verification on this tree: `gofmt -l`, `go build ./...`, `go build -tags hip
./...`, `go vet ./...`, `go vet -tags hip ./...`, `go test ./...`, `go test
-race ./...`, `go test -tags hip -short ./engine/gpu ./backend/hip`, the native
`ctest` suite including the compact-route ascending-order/replay check, and
`TestRealQwen4MTPMatchesGreedy` (repetitive prompt depths 2/3/adaptive plus the
diverse prompt depths 2/3/4) pass.

## MTP follow-up 2: verify pair fusion and timing-aware adaptive depth (2026-12-17)

Second follow-up on the same checkpoint, PLE shard, host, and protocol (F16 KV,
greedy, single GPU process; the benchmark loop runs three repetitions per
cell). Changes on this tree:

- The packed-span multi-row streaming matvec gains a two-matrix form
  (`GEMV_PAIR` with the row block in `n[3]`, rows 2..5). One warp owns an output
  row, decodes both weight matrices, and reuses each activation span across
  both matrices and all verify rows. The per-matrix accumulation and warp
  reduction order is unchanged, so the output is bitwise equal to the separate
  streaming matvecs; `TestDenseFormats` pins both the two-output and SwiGLU
  epilogues against separate `LM_HEAD` + `SILU_MUL` submissions. The verify
  shared-expert gate/up takes the SwiGLU form (the separate `silu_mul` launch is
  gone) and the `ssm_beta`/`ssm_alpha` pair takes the two-output form.
  `Options.NoPairFusion` restores the separate calls for A/B measurement.
- `Options.MTPAdaptiveDepth` now observes each cycle's wall time and emitted
  tokens for the chosen depth, in addition to the accepted/drafted ratio. The
  production route still starts at depth 4 and backs off to depth 3 at the
  acceptance gate; at contexts of at least 1024 tokens with persistently low
  depth-3 acceptance it probes depth 2 for four cycles and keeps depth 2 only
  when its measured emitted-token rate beats depth 3 by the recorded margin.
  This uses the measured verify-row cost at the current context and the
  sequence's acceptance history instead of a fixed context prior.
- The verify profile key now reports the activation row block of `GEMV_PAIR`
  from `n[3]` instead of mislabeling the second output width as rows.

Verify attribution at prompt 128, depth 4, 16 generated tokens
(`YUUKA_QWEN4_MTP_PROFILE=1`; diagnostic event timings, not release results):

| Arm | Verify total | `ffn_gate_shexp` + `ffn_up_shexp` + `silu_mul` | `ssm_beta` + `ssm_alpha` | ops |
| --- | ---: | ---: | ---: | ---: |
| Pair fusion off | 36.84-38.16 ms | 0.563-0.585 + 0.551-0.572 + 0.213-0.228 ms | 0.247-0.256 + 0.237-0.246 ms | 1198 |
| Pair fusion on | 36.03-36.19 ms | 0.785-0.806 ms (fused pair) | 0.395-0.398 ms (fused pair) | 1088 |

MTP decode at prompt 128, depth 4, 128 generated tokens (the production fast
route; all repetitions accepted 128/128 drafts):

| Arm | Prefill ms | Decode ms | Decode tok/s |
| --- | ---: | ---: | ---: |
| Pair fusion off | 120.96-121.27, first-touch 154.46 | 1425.11-1430.95 | 89.45-89.82 |
| Pair fusion on | 122.10-122.31, first-touch 154.51 | 1416.11-1426.67 | 89.72-90.39 |

The pair fusion lowers the verify attribution by about 0.7-1.0 ms per cycle and
the end-to-end cell by about 0.3 tok/s at the median (within run-to-run spread;
the attribution is the clearer signal). `TestRealQwen4MTPMatchesGreedy` on the
same tree reports the following cells (all 32/32 greedy matches):

| Prompt | Config | Prefill ms | Decode ms | Decode tok/s | Drafted / accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 repetitive | depth 2, selected off | 124.7 | 582.9 | 54.89 | 32 / 32 |
| 128 repetitive | depth 3, selected off | 121.4 | 462.2 | 69.24 | 32 / 32 |
| 128 repetitive | depth 2, selected | 123.1 | 462.8 | 69.14 | 32 / 32 |
| 128 repetitive | depth 3, selected | 121.9 | 381.9 | 83.79 | 32 / 32 |
| 128 repetitive | adaptive maxDraft 4 | 121.8 | 351.0 | 91.17 | 32 / 32 |
| 128 diverse | depth 2 | 133.8 | 820.9 | 38.98 | 39 / 21 (0.538) |
| 128 diverse | depth 3 | 134.1 | 762.0 | 41.99 | 43 / 22 (0.512) |
| 128 diverse | depth 4 | 133.7 | 907.8 | 35.25 | 53 / 20 (0.377) |
| 128 diverse | adaptive maxDraft 4 | 133.6 | 827.4 | 38.68 | 47 / 21 |

The diverse adaptive cell backs off from depth 4 to depth 3 after the gate and
therefore stays above the fixed depth-4 cell but below the fixed depth-3 cell
because the first four cycles still run at depth 4; at a short context the
controller keeps depth 3 rather than probing depth 2.

Rejected or deferred in this follow-up:

- **Rejected:** deduplicating repeated experts inside the multi-row selected
  MoE kernels (`MOE_GATE_UP_SELECTED` / `MOE_DOWN_SELECTED` union mode with
  four-slot buckets). The union kernel keeps the per-slot accumulation order
  bitwise, but its extra accumulators and activation tiles cut occupancy and
  active-block count: verify attribution rose to 39.6-40.4 ms from 36.75 ms
  (selected gate/up 6.26-6.65 ms from 6.17 ms; selected down 6.04-6.63 ms from
  4.12 ms). The per-slot selected route stays.
- **Rejected:** an output-row tile (2-4 output rows per warp) in
  `gemv_row_multi`. It preserves the gap's small verify improvement on some
  dense shapes but leaves the Q6_K output head at 2.30-2.36 ms against 2.35 ms
  and the verify total within noise (36.1-36.3 ms against 36.75 ms); the added
  register pressure and reduced grid count are not worth the route complexity.
- **Rejected:** enabling the fused int8/Q8 hyper-connection route on the verify
  row block changed the verify arithmetic and collapsed draft acceptance (about
  21 tok/s in the earlier experiment); the streaming FP32 hyper-connection
  route stays.
- **Deferred at the time:** fixed-depth draft HIP Graph capture and server
  continuous scheduling of MTP bands; both are implemented in follow-up 3
  below.

Verification on this tree: `gofmt -l`, `go build ./...`, `go build -tags hip
./...`, `go vet ./...`, `go vet -tags hip ./...`, `go test ./...`, `go test
-race ./...`, `go test -tags hip -short ./engine/gpu ./backend/hip`, full
`ctest --test-dir build --output-on-failure` (30/30), and
`TestRealQwen4MTPMatchesGreedy` pass; the native plan validation also covers the
multi-row pair row-block bounds and the dense format suite covers its bitwise
equality.

## MTP follow-up 3: draft graph, serving MTP, state correction, QSA selection (2026-12-17)

Follow-up on the same checkpoint, PLE shard, host, and protocol (F16 KV,
greedy, single GPU process; three benchmark repetitions per cell unless noted).
Changes on this tree:

- ABI 36 adds `DYNAMIC_ADVANCE` (`n[0]` position increment, no buffers), a
  graph-only kernel that increments the device dynamic position slot while
  leaving the token slot unchanged. With `Options.EnableGraph` the `qwen4exp`
  draft step is captured once per session with the device token slot, the
  position-dependent RoPE/QSA/KV-write kernels reading the device position, and
  a trailing advance op. A draft chain of any depth replays the captured step
  per token and updates the token/position slots on device; capture or
  parameter-upload failure retires the draft graph and falls back to the plain
  draft plans. The graph path is pinned by `TestQwen4MTPDraftGraphMatchesDirect`
  and `TestQwen4MTPDraftGraphFallback`, with native ABI coverage in
  `hip_plan_validation` (`TestGraphDynamicAdvance` covers the Go binding).
- The post-verification draft state now matches a fresh prompt replay after
  each emitted band: the pending draft hidden row is the target row before the
  last emitted token (the old `targetPending` row for a one-token band) and the
  next draft position is `base.pos + len(emit) - 1`. The previous rebuild left
  the position and pending row one token ahead, which drifted draft positions
  upward each cycle and reduced acceptance on diverse prompts;
  `TestQwen4MTPCycleStateMatchesCPU` compares the next draft tokens against a
  CPU prompt+emitted replay and `TestQwen4MTPIncrementalCycleMatchesDecode`
  pins the incremental serving prefill/cycle contract.
- The serving layer gains an opt-in per-request MTP contract:
  `MTPSequence` (`MTPAvailable`, `PrefillMTPStep`, `MTPDecodeCycle`),
  `MTPBackend` (`MTPSessionBytes`), `Request.MTP`, and
  `Options.MTPCheckpointBudgetBytes`. Greedy MTP requests reserve their
  per-session checkpoint and draft-state bytes before scheduler admission
  (excess returns `serving.ErrMTPCapacity`/HTTP 503), interleave one
  verification band per decode opportunity, prefill fresh and bypass
  prefix-cache lookup, and release KV blocks and budget on completion or
  cancellation. Non-greedy MTP requests, backends without a draft block, and
  zero budgets fail explicitly. `yuuka-server --mtp-draft N` attaches MTP to
  greedy requests when the HIP `qwen4exp` model has a draft block;
  `--mtp-checkpoint-mb` (default 512) bounds aggregate checkpoint bytes.
- Aligned F16 QSA selection now uses the tiled key-sharing path from strips of
  two rows instead of four, so the depth-2/3 verify selection shares staged
  compressed keys. `hip_qsa_correctness` compares two-, three-, four-, 16-, 73-,
  and 512-row strips byte for byte against the scalar scorer. The attention
  packed tile remains four queries: it uses 198 VGPRs and 30,152 B of LDS with
  one block per CU, so a wider packed query tile is rejected by the register
  budget.

Draft-step Graph A/B at prompt 128, depth 4, 128 generated tokens (all
repetitions accepted 128/128):

| Arm | Prefill ms | Decode ms | Decode tok/s |
| --- | ---: | ---: | ---: |
| Graph off | 121.61-121.96 | 1416.61-1425.90 | 89.77-90.36 |
| Graph on | 121.84-121.91 | 1416.40-1428.38 | 89.61-90.37 |

The draft graph is within run-to-run noise end to end (the serial draft phase is
not launch-bound), while removing per-token host token/position arguments and
covering exact device chaining. It is opt-in through `--graph`/`EnableGraph`,
matching the existing decode graph contract.

Real-model MTP gate after the state correction (`TestRealQwen4MTPMatchesGreedy`,
all 32/32 greedy token matches):

| Prompt | Config | Prefill ms | Decode ms | Decode tok/s | Drafted / accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 repetitive | depth 2, selected off | 123.1 | 583.0 | 54.89 | 32 / 32 |
| 128 repetitive | depth 3, selected off | 121.8 | 462.1 | 69.25 | 32 / 32 |
| 128 repetitive | depth 2, selected | 122.8 | 461.7 | 69.30 | 32 / 32 |
| 128 repetitive | depth 3, selected | 121.5 | 381.9 | 83.79 | 32 / 32 |
| 128 repetitive | adaptive maxDraft 4 | 121.8 | 351.2 | 91.13 | 32 / 32 |
| 128 diverse | depth 2 | 132.9 | 832.8 | 38.42 | 37 / 22 (0.595) |
| 128 diverse | depth 3 | 133.8 | 778.8 | 41.09 | 43 / 22 (0.512) |
| 128 diverse | depth 4 | 135.4 | 884.7 | 36.17 | 49 / 21 (0.429) |
| 128 diverse | adaptive maxDraft 4 | 134.9 | 775.5 | 41.26 | 44 / 22 |

The diverse depth-4 acceptance rises from 0.377 to 0.429 and the adaptive cell
from 38.68 to 41.26 tok/s against follow-up 2; repetitive cells remain at
32/32 with the same throughput band.

Real-model serving MTP benchmark
(`BenchmarkRealQwen4GPUServingConcurrency`, prefix cache off, fast prefill,
prompt 128, 64 generated tokens per request, one warmup request outside the
measured batch):

| Concurrency / requests | Arm | Measured wall ms | Aggregate tok/s | p50 TTFT ms | p50 latency ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 / 2 | Plain | 2705.55 | 47.31 | 122.75 | 1354.61 |
| 1 / 2 | MTP depth 4 | 1667.99 | 76.74 | 174.39 | 835.33 |
| 2 / 4 | Plain | 5488.87 | 46.64 | 256.89 | 2778.09 |
| 2 / 4 | MTP depth 4 | 3335.03 | 76.76 | 341.42 | 1665.01 |

MTP prefill adds the batched draft-KV build to TTFT (about 52-84 ms at this
prompt) while cutting request latency by roughly 38-40% and lifting aggregate
serving throughput about 1.62x at both concurrency cells. The opt-in real
serving gate `TestRealQwen4MTPGPUServingMatchesPlain` matched all 8/8 greedy
tokens on the same prompt (single run: plain decode 137.5 ms, MTP decode
92.0 ms). Serving MTP tests also cover the non-MTP/greedy rejections, aggregate
checkpoint budget rejection and release, interleaved requests, prefix bypass
with snapshot reuse, and cancellation cleanup on the CPU fake backend and the
HIP tiny fixture.

Verification on this tree: `gofmt -l`, `go build ./...`, `go build -tags hip
./...`, `go vet ./...`, `go vet -tags hip ./...`, `go test ./...`, `go test
-race ./...`, `go test -tags hip -short ./engine/gpu ./backend/hip ./serving`,
full `ctest --test-dir build --output-on-failure` (30/30),
`TestRealQwen4MTPMatchesGreedy`, and
`TestRealQwen4MTPGPUServingMatchesPlain` pass.

## MTP follow-up 4: full verify-row pair range and MTP prefix reuse (2026-12-17)

Follow-up on the same checkpoint, PLE shard, host, and protocol. Changes on
this tree:

- The multi-row pair now covers verify rows 2..16 instead of 2..5. Rows 2..5
  keep the packed-span pair kernel; rows 6..16 use `lm_head_pair_rows_kernel`,
  a two-matrix form of the multi-row streaming tile with the same shared
  activation staging, 256-value K steps, 128-value halves, per-channel
  accumulation order, and warp reduction as the separate `LM_HEAD`
  submissions. It uses two channels per warp so both matrices' accumulators
  stay within the single-matrix register budget. The qwen4exp verify planner
  drops the five-row gate on the shared-expert SwiGLU and beta/alpha pairs,
  `GEMV_PAIR` validation accepts rows 1..16 and rejects 17, and
  `TestDenseFormatsVerifyRows` checks rows 5, 6, 10, 11, and 16 against the
  CPU dot product and bitwise against separate `LM_HEAD` submissions.
  `TestQwen4MTPVerifyRouteTable` also pins the eight-row verify plan's pair
  routes. The single-matrix `LM_HEAD` route keeps its existing two-to-five-row
  packed-span window and sixteen-row streaming tile, preserving the
  weight-staged prefill bitwise contract (`hip_lm_head_ws_correctness`). Default
  MTP depths 2..4 still take the unchanged two-to-five-row path.
- Serving MTP now reuses prefix-cache entries that carry the prompt-boundary
  draft state. `MTPSequence.SnapshotMTP` wraps the YQ4S snapshot with the draft
  position, last prompt token, and the two pending target hidden rows, and
  `MTPBackend.MTPPrefixReady` identifies that envelope. On an MTP lookup the
  manager accepts only MTP-ready matches (an entry last written by a plain
  request has no draft state and makes the MTP lookup miss to a fresh prefill),
  copies the last cached block even when it is full so the draft KV row written
  at position-1 stays private, and resumes the session: an exact prompt hit
  starts decode from the cached anchor, and a shorter prefix resumes the draft
  boundary and prefills only the suffix. Plain requests can restore the embedded
  YQ4S state from an MTP entry and ignore the draft sidecar. Tests add
  `TestServingMTPPrefixSuffix`, `TestQwen4MTPGPUServingPrefixReuse`,
  `TestQwen4MTPPrefixSnapshotReadiness`, and real-checkpoint prefix/suffix
  parity in `TestRealQwen4MTPGPUServingMatchesPlain`; the prefix-block copy is
  exercised by both partial and block-aligned prompts.
- One verification band per scheduler decode opportunity remains the interleaving
  contract for greedy MTP serving, so stop/cancellation handling runs per band
  and other sequences interleave; the scheduler loop immediately offers the next
  decode opportunity.

Real-checkpoint serving prefix gate (single diagnostic run, prompt 128 and
suffix prompt 160 sharing that prefix, 8 generated tokens, F16 KV, greedy,
fast prefill; all comparisons also matched plain greedy tokens):

| Request | Prefix hit | Prefill | Decode | Tokens |
| --- | --- | ---: | ---: | ---: |
| Plain, prompt 128 | no | 149.37 ms | 136.39 ms | 8 |
| MTP depth 4, prompt 128 | no | 123.41 ms | 89.75 ms | 8 |
| MTP depth 4, prompt 128 again | yes, 128 tokens | 0 s | not logged | 8 |
| MTP depth 4, prompt 160 | yes, 128-token prefix | 171.07 ms | — | 8 match fresh plain |

The exact prompt hit removes the MTP prompt prefill from the request prefill
time and matches both plain and fresh-MTP tokens. The cold 160-token suffix
request includes first-time plan construction for the suffix row count and the
boundary draft row, so its single prefill number is a correctness diagnostic
rather than a TTFT benchmark claim.

Verification on this tree: `gofmt -l`, `go build ./...`, `go build -tags hip
./...`, `go vet ./...`, `go vet -tags hip ./...`, `go test ./...`, `go test
-race ./...`, `go test -tags hip -short ./engine/gpu ./backend/hip ./serving`,
full `ctest --test-dir build --output-on-failure` (30/30),
`TestRealQwen4MTPMatchesGreedy`, and
`TestRealQwen4MTPGPUServingMatchesPlain` pass.

## Re-measurement after follow-up 4 (2026-12-17)

Fresh benchmark run on the tree after `000e476` with the same checkpoint,
PLE shard, host, environment, and protocol as the section above (F16 KV,
greedy, production fast prefill, single GPU process; three timed repetitions
per cell, median reported). The benchmark harness changes in this change make
`BenchmarkRealQwen4GPUPrefixTTFT` shard-aware and add
`YUUKA_QWEN4_SERVING_PREFIX=1` to the serving concurrency benchmark so the
warmup request populates the prefix cache before the measured batch.

Single-request MTP decode (`BenchmarkRealQwen4GPUMTP`, prompt 128, 128
generated tokens; the first timed repetition carries first-touch prefill, so
the warm prefill range is shown with the first-touch value in parentheses):

| Depth | Prefill ms (warm; first-touch) | Decode ms | Decode tok/s | Drafted / accepted |
| ---: | --- | ---: | ---: | ---: |
| 2 | 121.89-122.30 (156.54) | 1871.15 | 68.41 | 128 / 128 |
| 3 | 121.29-122.04 (155.84) | 1527.69 | 83.79 | 128 / 128 |
| 4 | 121.34-121.41 (155.68) | 1414.16 | 90.51 | 128 / 128 |

The depth-4 cell reproduces the recorded ~90 tok/s band (**90.25-90.58**
across the three repetitions) with 128/128 acceptance; the new verify-row pair
range does not affect the default depth-2..4 path.

Serving concurrency with prefix cache off
(`BenchmarkRealQwen4GPUServingConcurrency`, prompt 128, 64 generated tokens
per request, one warmup request outside the measured batch):

| Concurrency / requests | Arm | Wall ms | Aggregate tok/s | p50 TTFT ms | p50 latency ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 / 2 | Plain | 2752.22 | 46.51 | 123.06 | 1377.01 |
| 1 / 2 | MTP depth 4 | 1692.69 | 75.62 | 175.73 | 846.35 |
| 2 / 4 | Plain | 5499.12 | 46.55 | 257.73 | 2752.13 |
| 2 / 4 | MTP depth 4 | 3386.56 | 75.59 | 347.43 | 1690.42 |

Serving concurrency with `YUUKA_QWEN4_SERVING_PREFIX=1` (the warmup request
populates the cache; every measured request reports a prefix hit):

| Concurrency / requests | Arm | Wall ms | Aggregate tok/s | p50 TTFT ms | p50 latency ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 / 2 | Plain | 2517.13 | 50.85 | 6.46 | 1258.66 |
| 1 / 2 | MTP depth 4 | 1552.90 | 82.43 | 76.14 | 778.72 |
| 2 / 4 | Plain | 5030.88 | 50.89 | 44.60 | 2515.98 |
| 2 / 4 | MTP depth 4 | 3111.20 | 82.28 | 151.20 | 1555.01 |

MTP prefix reuse removes the fresh MTP prompt prefill from the request: at
concurrency 1 aggregate serving output rises from 75.62 to 82.43 tok/s
(+9.0%), p50 TTFT drops from 175.73 to 76.14 ms, and p50 latency drops from
846.35 to 778.72 ms; at concurrency 2 aggregate output rises from 75.59 to
82.28 tok/s (+8.8%), p50 TTFT drops from 347.43 to 151.20 ms, and p50 latency
drops from 1690.42 to 1555.01 ms. The MTP exact-prompt prefix hit still runs
the first verification band before emitting its first token, so its TTFT
exceeds the plain cached-prompt TTFT by the verification cycle time.

`BenchmarkRealQwen4GPUPrefixTTFT` (512 shared prompt tokens plus a 64-token
suffix, 16 generated tokens, shard-aware run): cold p50 TTFT 2.7116 s
(prefill 2.7073 s), cached p50 TTFT 312.99 ms (prefill 307.47 ms), with four
prefix hits reported.

## Server-mode HTTP performance (2026-12-17)

Real `yuuka-server` HTTP benchmark on the same checkpoint, PLE shard, host, and
environment (F16 KV, HIP backend, greedy, production fast prefill). The binary
was built with `go build -tags hip -o /tmp/opencode/yuuka-server
./cmd/yuuka-server`. Each cell started one server with `--ctx 512
--block-size 16 --prefill-chunk 128 --kv-type f16 --model-key
qwen4-server-bench --mtp-checkpoint-mb 512`, plus `--mtp-draft 4` for MTP and
`--prefix-cache=false` or `--prefix-cache=true`; `--max-concurrency` matched
the cell. The request was non-streaming `POST /v1/chat/completions` with
`temperature=0`, `top_k=40`, `top_p=1`, `seed=0`, `enable_thinking=false`,
`max_tokens=64`, and a user message asking to output a repeated sentence
verbatim. The rendered prompt had 137 tokens and every response produced all
64 tokens with `finish_reason=length`; plain and MTP response text was
identical across every cell and repetition (SHA-256 prefix
`c98fd4ccc468db9e`). One warmup request ran outside the measured batch; three
timed repetitions per cell (two requests at concurrency 1 and four requests at
concurrency 2); medians are reported. `p50 TTFT` and `p50 latency` are the
server-reported first-token time and external request time.

| Concurrency / requests | Arm | Prefix | Wall ms | Aggregate tok/s | p50 TTFT ms | p50 latency ms | p50 decode ms |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 2 | Plain | off | 2907.75 | 44.02 | 201.49 | 1456.49 | 1246.79 |
| 1 / 2 | MTP depth 4 | off | 1839.21 | 69.60 | 251.01 | 919.44 | 712.51 |
| 2 / 4 | Plain | off | 5837.61 | 43.85 | 438.06 | 2917.81 | 1248.96 |
| 2 / 4 | MTP depth 4 | off | 3713.18 | 68.94 | 466.71 | 1901.00 | 720.55 |
| 1 / 2 | Plain | on (hit) | 2506.53 | 51.07 | 5.67 | 1259.94 | 1246.50 |
| 1 / 2 | MTP depth 4 | on (hit) | 1437.49 | 89.04 | 51.07 | 719.54 | 712.33 |
| 2 / 4 | Plain | on (hit) | 5046.12 | 50.73 | 43.23 | 2520.74 | 1249.11 |
| 2 / 4 | MTP depth 4 | on (hit) | 2892.41 | 88.51 | 99.18 | 1450.04 | 720.03 |

All prefix-on requests reported prefix hits. MTP cuts the cold-prompt request
latency by about 37% and lifts aggregate output by about 58% at concurrency 1
(44.02 to 69.60 tok/s) and 57% at concurrency 2 (43.85 to 68.94 tok/s), while
adding about 28 ms to TTFT for the batched draft-KV prompt prefill and first
verification band. MTP prefix reuse removes that prompt prefill: concurrency-1
aggregate output rises from 69.60 to 89.04 tok/s (+27.9%) and p50 latency falls
from 919.44 to 719.54 ms; concurrency-2 rises from 68.94 to 88.51 tok/s
(+28.4%) and latency falls from 1901.00 to 1450.04 ms. The MTP cached-prompt
TTFT remains above the plain cached-prompt TTFT because it includes the first
verification band before emitting the first token.

Server-mode MTP is workload-sensitive. On a general chat prompt (the same
sentence repeated 11 times, 133 prompt tokens, `max_tokens=48`, prefix off,
concurrency 1, requests 2), the model answers with a diverse explanation and
MTP acceptance falls: plain measured 43.46 aggregate tok/s, 178.80 ms p50 TTFT,
1112.33 ms p50 latency, and 928.18 ms p50 decode, while MTP measured 34.69
aggregate tok/s, 251.06 ms p50 TTFT, 1385.58 ms p50 latency, and 1199.52 ms
p50 decode; both returned identical greedy text. The repeat-verbatim workload
above is the predictable-continuation case where the MTP draft pays off,
matching the in-process repetitive/diverse prompt distinction.

## Prefill P1.1: ordered scatter and F16 padded work tiles (2026-12-17)

First package of the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md)
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; `rocm-smi` after the runs reported 46.0 °C and idle sclk
level 0 (600 MHz), matching the earlier unpinned protocol.

Changes on this tree:

- The compact MoE scatter (`MOE_ROUTE`) now assigns one warp to each expert and
  scans the routing slots in coalesced 32-slot ballots. Each lane's popcount
  below its lane gives its rank, so buckets still receive assignments in
  ascending `(row, slot)` order and repeated runs stay bit-identical.
  `YUUKA_OP_FLAG_MOE_LEGACY_SCATTER` restores the previous one-thread-per-expert
  scan for A/B measurement.
- The F16 WMMA expert route (`MOE_GATE_UP`/`MOE_DOWN` route `F16`) now consumes
  16-row-padded compact buckets (padding rows `-1` with zero weights) and an
  occupied `(expert, token-tile)` descriptor list emitted by `MOE_ROUTE`
  (ABI 37, `YUUKA_OP_FLAG_MOE_F16_TILES`). Each workgroup runs one
  `(expert, token tile, output-channel tile)` item instead of looping over an
  expert's tiles serially, and channel blocks of one token tile are adjacent in
  dispatch order. `Options.DisableMoETiles` / `YUUKA_QWEN4_NO_MOE_TILES=1`
  restores the legacy scatter and the unpadded F16 loop for A/B measurement.
- Prefill scratch reserves the padded assignment/compact-activation bound
  `rows*used + 15*min(experts, rows*used)` and the F16 descriptor buffer; the
  LDS weight-block reference route stays the unpadded bit-exactness oracle.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: all tests pass, including
  `hip_moe_correctness` (padded bucket, -1 padding, occupied descriptor list,
  ascending order, replay determinism, and legacy scatter A/B),
  `hip_moe_f16_tile_invariance` (tiled padded production route vs the unpadded
  LDS reference over every bucket shape, dtype pair, and IQ codebook),
  `hip_moe_f16_correctness`, `hip_gemm_f16_tile_invariance`,
  `hip_hc_correctness`, `hip_plan_validation`, `hip_qsa_correctness`,
  `hip_iq_moe_correctness`, `hip_iq_moe_mmq_correctness`, and
  `hip_ssm_conv_f16_exact`.
- `TestRealQwen4ExpGSQCPUPrefill`: max logit abs 1.32561e-4, logit relative
  RMS 1.06967e-5, layer relative RMS 2.323e-5, and identical 6-token greedy
  continuations on all three prompts (unchanged).
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10 and identical
  64-token greedy continuations on every cell; teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift); logit cosine 0.988940-0.997433, so the recorded
  0.999 criterion remains unmet and the test still exits nonzero on that
  criterion alone.
- Repeated 2048-token fast prefill logits are bit-identical (max diff 0), and
  the legacy A/B arm (`YUUKA_QWEN4_NO_MOE_TILES=1`) matches the new route bit for
  bit on the same prompt.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3, adaptive depth 4, and
  diverse depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP prefill is
  118.6-130.8 ms.

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, same command as
section 1; diagnostic event timings, not wall medians):

| Opcode / bucket | P1.1 A/B legacy (ms) | P1.1 default (ms) | Change |
| --- | ---: | ---: | ---: |
| Summed event time | 997.0 | 912.2 | -84.8 (-8.5%) |
| Attribution wall | 1006.2 | 919.8 | -86.4 (-8.6%) |
| `moe_route` | 43.24 | 5.51 | -37.73 (-87.3%) |
| `moe_gate_up_f16` | 161.20 | 123.24 | -37.96 (-23.5%) |
| `moe_down_f16` | 84.24 | 77.35 | -6.89 (-8.2%) |

The other buckets are unchanged within run spread; the legacy A/B arm
reproduces the fresh 997 ms/988 ms baseline.

Real wall cell, prompt 2048, chunk 2048, context 2176:

| Arm | Prefill p50 (s) | Prefill tok/s (p50) |
| --- | ---: | ---: |
| Fresh baseline (plan section 1) | 0.986 | 2078 |
| Previous recorded best (`5262df9`) | 0.948 | 2161 |
| P1.1 default | 0.910 | 2250.51 |

Short cells on the P1.1 tree: prompt 128 measures 0.113 s (1133.09 tok/s p50),
and prompt 512 measures 0.258 s (1986.65 tok/s p50), against the recorded
0.112-0.114 s and 0.258-0.281 s cells, so neither regresses outside run spread.

## Prefill P1.2: wide FP32 router tile (2026-12-17)

Second package of the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md)
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; `rocm-smi` after the runs reported 46 °C and idle sclk level 0
(600 MHz), matching the earlier unpinned protocol.

Changes on this tree:

- ABI 38 adds `YUUKA_OP_FLAG_F32_ROUTER_LEGACY` on the F32 2048->256 GEMM
  (AUTO/WMMA, 1..4096 rows). The planner reaches it through
  `AddGemmPathFlagsAt`; `Options.DisableRouterTile` and
  `YUUKA_QWEN4_NO_ROUTER_TILE=1` select the A/B legacy arm.
- The wide router tile is a 104-row by 256-channel block with a 32x13-thread
  grid (416 threads), an 8x8 output tile per thread, one 32-K LDS stage with a
  padded stride, and register prefetch of the next K stage while the current
  stage computes. Its branchless loader clamps partial rows and pads the five
  52-row weight groups; every output keeps one ascending-K FP32 accumulator.
  At 2048 rows its 20 blocks fill the 20 multiprocessors and read the
  activation once. Submissions of at least 256 rows select it; shorter
  submissions keep the legacy 64x64 tile, and the legacy tile remains the A/B
  arm at every row count. Both tiles are byte-identical to the scalar router.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass, including
  `hip_gemm_correctness` (wide and legacy router tiles against the scalar
  kernel at 512, 1024, 2048 and partial 65, 255, 256, 1000, 1055, 2047 rows,
  byte-equal with identical top-8 sets), `hip_plan_validation` (legacy flag
  admitted only on the F32 2048->256 AUTO/WMMA cell), and the P1.1 expert,
  F16, HC, QSA, SSM, and plan tests.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass, including
  `TestRouterTileFlag` and `TestModelOptionPartition`.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs
  1.32561e-4, logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and
  identical 6-token greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10, identical
  64-token greedy continuations on every cell, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and logit cosine 0.988940-0.997433, identical to
  the recorded cells; the recorded 0.999 criterion remains unmet and the test
  still exits nonzero on that criterion alone.
- Repeated 2048-token fast prefill logits are bit-identical (max diff 0), and
  the legacy router A/B arm matches the wide route bit for bit on the same
  prompt.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3, adaptive depth 4,
  and diverse depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP
  prefill is 119.4-131.3 ms.

2048-row router attribution (`BenchmarkRealQwen4GPUAttribution`, same command
as section 1, alternating legacy and wide arms; router projection event ms):

| Pair | Legacy `YUUKA_QWEN4_NO_ROUTER_TILE=1` (ms) | Wide default (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| 1 | 24.9042 | 18.1393 | -6.7649 |
| 2 | 27.4161 | 18.3268 | -9.0893 |
| 3 | 28.0199 | 18.0058 | -10.0141 |
| Median | 27.4161 | 18.1393 | -9.2768 (-33.8%) |

The legacy arm reproduces the pre-P1.2 router cell (26-27 ms); the wide arm
lands at 18.1-18.3 ms. This misses the plan's 10-15 ms acceptance target, so
the remaining gap is recorded rather than hidden: the kernel is 0.26 ms per
layer on warm isolated model buffers, while the full profile pass pays the cold
cache and interleaved-op context. The BF16 split-precision WMMA router with an
exact near-tie fallback remains a deferred evaluation behind an explicit route
flag and is not enabled here.

Real wall cell, prompt 2048, chunk 2048, context 2176:

| Arm | Prefill p50 (s) | Prefill tok/s (p50) |
| --- | ---: | ---: |
| Previous P1.1 cell (2026-12-17) | 0.910 | 2250.51 |
| P1.2 default | 0.908 | 2255.32 |

Short cells on the P1.2 tree: prompt 128 measures 0.114 s (1125.52 tok/s p50)
and prompt 512 measures 0.259 s (1974.42 tok/s p50), against the P1.1
0.113 s and 0.258 s cells, within run spread.

## Prefill P1.3 and P2.1 evaluations (2026-12-18)

Evaluations performed while continuing the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md) on
the same checkpoint, PLE shard, host, and protocol. Neither change was landed.

- **P1.3 top-k shape:** a standalone gfx1151 microbenchmark at 2048 rows, 256
  experts, and top-8 compared the production warp-per-row router against a
  256-thread block-per-token router that stages the row in shared memory and
  keeps the same arithmetic and tie-break. Warp-per-row measured 20.95 µs per
  launch (0.82 ms across 39 layers); block-per-token measured 52.89 µs
  (2.5× slower). The planner keeps the warp-per-row top-k.
- **P2.1 multi-format HC mix epilogue:** an experimental
  `HC_UP_READ_MIX_Q8` epilogue wrote the FP32 mixed row plus its F16 and Q8_1
  copies (bit-identical to `CAST_F16` and `QUANT_Q8_1` in native tests, and
  2048-token logits bit-identical to the legacy route), and the planner fed
  those copies to the following projections. It removed about 12.5 ms of
  `cast_f16` and 1.9 ms of `quant_q8_1`, but the 512-row block loops and
  interleaved residual/norm/down ops evicted the copies from the 32 MiB MALL.
  The first dense projection and MoE consumer after each mix then read cold
  activation: in alternating 2048-row attribution runs the legacy route
  measured 912–924 ms wall (909–916 ms event sum) with `dense_gemm` 331–335 ms,
  while the multi-format route measured 947–954 ms (939–947 ms) with
  `dense_gemm` 360–368 ms, despite `cast_f16` falling 22.4 to 10.1 ms and
  `quant_q8_1` 2.4 to 0.52 ms. The experimental epilogue was reverted and the
  standalone cast/quantize passes remain.

## Prefill P2.2: fused HC write + norm/quant (2026-12-18)

Continuation of the [plan](../plans/qwen4exp-prefill-performance.md) on the same
checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single GPU process,
one warmup and three timed repetitions, p50); power and clocks were not pinned.
Changes on this tree:

- ABI 39 adds `HC_WRITE_NORM_QUANT_Q8` (opcode 78), a prefill-only fusion of
  `HC_WRITE_COMBINE` and `HC_NORM_QUANT_Q8`. One workgroup owns one row: it
  updates the four residual streams with the split write-combine expression,
  stages the row in LDS (32 KiB at hidden 2048), and runs the split norm
  reduction tree, 128-value quantization chunks, and injection dot
  accumulation. `u[1]=0` stages the row and `u[1]=1` re-reads it for A/B;
  `Options.DisablePrefillHCCombineNorm` and
  `YUUKA_QWEN4_NO_HC_COMBINE_NORM=1` keep the split pair for A/B.
- The planner uses the op for the attention residual update and the next FFN
  mixer (single-block and 512-row-block loops); the injection input and output
  may alias one buffer range because the gates are read before the new
  injection is written. `YUUKA_QWEN4_HC_COMBINE_NORM_RESTAGE=1` selects the
  re-read stage arm.
- The fused route replaces 156 `HC_WRITE_COMBINE` and 156 `HC_NORM_QUANT_Q8`
  ops with 156 fused ops in the 2048-row plan (2270 to 2114 total plan ops);
  three write-combine and two norm/quant calls outside the update path remain.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass, including the new
  `hip_hc_correctness` cases for `HC_WRITE_NORM_QUANT_Q8` vs the two split ops
  at 1/64/129/512 rows, row offsets 7/512, stage and restage modes, aliased and
  distinct injection ranges, and Q8_0/Q4_K/Q5_K/Q6_K injection weights; every
  residual slice, injection, scale, Q8_1 digit and block-scale byte is
  bit-identical. `hip_plan_validation` sweeps the new opcode through descriptor
  coverage, null/undersized/unknown-dtype rejections, and invalid overlap
  checks; `TestHCWriteNormQuantPlan` pins Go plan marshalling.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs
  1.32561e-4, logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and
  identical 6-token greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10, identical
  64-token greedy continuations on every cell, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the recorded logit cosine 0.988940-0.997433;
  the recorded 0.999 criterion remains unmet and the test still exits nonzero
  on that criterion alone.
- Repeated 2048-token fast prefill logits are bit-identical (max diff 0), and
  the split A/B arm matches the fused route bit for bit on the same prompt.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3, adaptive depth 4, and
  diverse depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP prefill is
  119.2-133.5 ms.

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_HC_DETAIL=1`,
alternating split and fused arms; event ms):

| Pair | Split `hc_write_combine` + `hc_norm_quant_q8` (ms) | Fused arm: `hc_write_norm_quant_q8` + remaining split ops (ms) | Fused op alone (ms) |
| --- | ---: | ---: | ---: |
| 1 | 39.5417 | 39.7357 | 37.8799 |
| 2 | 39.8974 | 39.7553 | 37.8487 |
| 3 | 39.5966 | 39.8875 | 37.9889 |
| Median | 39.5966 | 39.7553 | 37.8799 |

The fused op itself is 37.85-37.99 ms against the 39.54-39.90 ms split pair,
but the two paths keep the same small unfused call sites, so the combined pair
is 39.74-39.89 ms and does not improve. Whole-prefill attribution totals were
916.18 / 914.18 / 918.31 ms (split) vs 919.97 / 915.90 / 915.94 ms (fused),
medians 916.18 vs 915.94 ms. The plan's 10-12 ms target is not met: the
512-row block loop already keeps the 16 MiB updated residual block inside the
32 MiB MALL, so the split norm/quant pass's residual re-read is an L2 hit
rather than the assumed 67 MiB DRAM read per layer; the fused kernel adds no
new global round trip to remove, and its update and quant phases measure about
the sum of the split kernels. The stage/restage A/B measured 37.9 ms staged
vs 38.2 ms re-read on the same host.

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | P1.2 tree (2026-12-17) | P2.2 tree |
| --- | ---: | ---: |
| Prompt 2048 prefill p50 | 0.908 s (2255.32 tok/s) | 0.905 s (2262.45 tok/s) |
| Prompt 512 prefill p50 | 0.259 s (1974.42 tok/s) | 0.263 s (1948.51 tok/s) |
| Prompt 128 prefill p50 | 0.114 s (1125.52 tok/s) | 0.114 s (1126.11 tok/s) |

The 2048 and 128 cells are unchanged within run spread, and the 512 cell is
within the same spread; the fusion's measured pair change is neutral.

## Prefill P2.3: attention projection epilogues (2026-12-18)

Continuation of the [plan](../plans/qwen4exp-prefill-performance.md) on the same
checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single GPU process,
one warmup and three timed repetitions, p50 unless noted); power and clocks
were not pinned. Changes on this tree:

- ABI 40 adds `YUUKA_OP_FLAG_ATTN_NORM_ROPE` and
  `YUUKA_OP_FLAG_ATTN_KV_STORE` to the wide F16 dense GEMM (path `F16_128` with
  `F16_ACT`). The query and indexer query projections apply per-head RMSNorm
  and RoPE to the active head segments in the 32-token epilogue window before
  the FP32 store. The key projection applies norm, RoPE, and the paged KV pool
  store; the value projection stores directly into its paged pool, writing
  F32/F16 rows as 16-byte vectors and Q8_0 rows with the split per-32-block
  quantization.
- One warp owns one `(row, head segment)`; its eight-value-per-lane reduction
  emulates `block_reduce_sum<256>` in the split norm kernel's order, with
  explicit `__fmul_rn`/`__fadd_rn` rounding to prevent FMA contraction from
  changing an ULP. The RoPE uses the split kernel's `powf`/`cosf`/`sinf`
  expressions with the frequency hoisted per lane. The epilogue reads the
  execution position (plus the `f[2]` displacement) and is excluded from graph
  capture.
- The planner fuses all four attention projections on the fast gfx1151 route
  from 128 rows when the wide F16 shape and head geometry apply;
  `Options.DisablePrefillAttentionFusion` and
  `YUUKA_QWEN4_NO_ATTENTION_FUSION=1` keep the split RMSNorm, RoPE, and paged
  KV write passes for A/B. At 2048 rows the plan drops from 2114 to 2044 ops:
  70 split norm/RoPE/KV-write ops are removed and 40 projection GEMMs across
  the 10 sparse layers carry the attention epilogue flags.
- `indexer.k_proj` (BF16 2048 -> 128, rocBLAS) and `QSA_INDEXER_WRITE` remain
  split: the block mean combines ratio-4 rows across arbitrary chunk starts and
  projection-tile boundaries, so it was left outside this package. The
  2048-row `qsa_indexer_write` cell stays about 0.30 ms and the indexer key
  projection about 1.3 ms.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass. `hip_qsa_correctness`
  now compares the fused query/indexer-query epilogue bit for bit against the
  split GEMM + `RMSNORM_HEADS` + `ROPE` over rows 128/129 and positions
  0/37/191, and the fused key/value paged-store epilogues against the split
  GEMM + norm + RoPE + `KV_WRITE` over rows 128/129, positions 37/200, and
  F32/F16/Q8_0 paged pools (whole-pool byte equality).
- `hip_plan_validation` sweeps the flags' field, span, alignment, overlap,
  capacity, pool-dtype, rotation-width, and mode rejections;
  `TestAttentionProjectionEpiloguePlan` pins Go plan marshalling and
  `TestQwen4PrefillAttentionEpilogueEligible/Plan` pin the planner admission
  and recorded operation.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs
  1.32561e-4, logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and
  identical greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10, identical
  64-token greedy continuations on every cell, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the recorded logit cosine range
  0.988940-0.997433; the documented unmet 0.999 cosine criterion is unchanged
  and still exits nonzero only on that criterion. A direct default-vs-split A/B
  comparison of the fast route at 128, 512, and 2048 prompt rows gives maximum
  logit difference 0, and repeated fused runs at those lengths also give
  maximum difference 0.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3, adaptive depth 4, and
  diverse depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP prefill is
  119.5-132.6 ms.

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_HC_DETAIL=1`,
three alternating split/fused pairs; event ms, medians):

| Bucket | Split A/B arm (ms) | Fused arm (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `rmsnorm_heads_batch` | 6.5353 | 0 | -6.5353 |
| `rope_batch` | 6.3518 | 0 | -6.3518 |
| `kv_write_batch_paged` | 0.7271 | 0 | -0.7271 |
| `attn_q` (3 weight dtypes, total) | 32.7077 | 24.7446 | -7.9631 |
| `attn_k` (10 layers) | 3.2432 | 4.8186 | +1.5754 |
| `attn_v` (10 layers) | 2.9540 | 4.2574 | +1.3034 |
| `indexer.q_proj` (10 layers) | 3.2267 | 3.4883 | +0.2616 |
| Whole prefill event sum | 917.7309 | 901.4683 | -16.2626 |
| Whole prefill wall | 926.2745 | 908.9661 | -17.3084 |

The split arm runs measured 917.73 / 920.57 / 909.61 ms event time and
926.27 / 929.12 / 917.08 ms wall; the fused arm measured 899.28 / 901.47 /
906.13 ms event time and 907.63 / 908.97 / 914.85 ms wall. The query epilogue
is the main gain because it also removes the 64 MB/layer FP32 Q intermediate
write and its norm/RoPE re-read/write; the key/value epilogues add about
2.9 ms of projection time at 2048 rows but remove the split K/v preparation and
shared paged KV write. A direct register-to-pool value store was also measured
and rejected (4.59 ms at 10 layers versus 4.26-4.34 ms for the staged/vector
epilogue).

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | P2.2 tree (2026-12-18) | P2.3 tree |
| --- | ---: | ---: |
| Prompt 2048 prefill p50 | 0.905 s (2262.45 tok/s) | 0.888 s (2306.86 tok/s) |
| Prompt 512 prefill p50 | 0.263 s (1948.51 tok/s) | 0.260 s (1969.65 tok/s) |
| Prompt 128 prefill p50 | 0.114 s (1126.11 tok/s) | 0.114 s (1124.40 tok/s) |

The 2048 cell improves by about 17 ms, matching the alternating attribution
delta; the 512 and 128 cells are unchanged within the run spread.

## Prefill P2.4: shared-expert SwiGLU format output (2026-12-18)

Continuation of the [plan](../plans/qwen4exp-prefill-performance.md) on the same
checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single GPU process,
one warmup and three timed repetitions, p50 unless noted); power and clocks
were not pinned. Changes on this tree:

- ABI 41 adds `GEMM_SWIGLU_Q8_TILED` (opcode 79), the fused Q8_0 shared-expert
  gate/up MMQ pair. A 256-thread CTA owns 64 gate and 64 up channels for a
  64-token tile with 30,720 bytes of LDS (the same budget as the split direct
  Q8_0 projections); four waves compute gate and four compute up against one
  shared activation stage. The epilogue publishes gate values in LDS,
  computes `silu(gate)*up`, and quantizes each 32-channel block with the same
  absmax/scale/`rintf` arithmetic as `SILU_MUL_QUANT_Q8_1`.
- The pair writes the P3-compatible tiled Q8 layout directly: 576 bytes per
  `(16-token tile, 32-value K block)` with two 256-byte WMMA-fragment halves
  and 16 FP32 token scales, token-tile-major then K-block-major.
  `YUUKA_OP_FLAG_MMQ_TILED_ACT` makes the Q8_0 MMQ GEMM read that layout in
  `buf[1]` with a null scale buffer (`buf[3]`); the direct tile stages the two
  16-byte halves and scale with the same per-output K order and scales.
- The shared-expert fast path selects the pair when all three shared
  projections are Q8_0 MMQ on gfx1151, and the shared down projection consumes
  the tiled buffer. At 2048 rows the shared block's operations drop from five
  per layer to three (input Q8_1 quantize, fused pair, tiled down); the plan
  total falls from 2044 to 1927 ops. The split arm is kept behind
  `Options.DisablePrefillSharedExpertFusion` and
  `YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION=1`; `Options.NoPairFusion` also keeps
  the split pair.
- For shared-expert routes whose down projection takes the wide F16 route,
  `YUUKA_OP_FLAG_SWIGLU_OUT_F16` on `GEMM_SWIGLU` and
  `YUUKA_OP_FLAG_SILU_OUT_F16` on `SILU_MUL` write the round-to-nearest F16
  SwiGLU result directly into the down projection's F16 activation buffer,
  skipping the FP32 SwiGLU intermediate and separate `CAST_F16`. The FP32 and
  F16 SwiGLU epilogues share an out-of-line device helper so inlined `expf`
  contraction cannot round the two forms one ULP apart. The GSQ shared
  experts are Q8_0, so this F16 branch is covered by native and synthetic
  planner tests rather than a real-model timing cell.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass. New cases in
  `hip_prefill_mmq_test` compare every valid tiled Q8 digit, every token
  scale, and the tiled-consumer FP32 output byte for byte against the split
  MMQ pair + `SILU_MUL` + `QUANT_Q8_1` + row-major down route at 64/129/512
  rows and 256->128 and 2048->512->2048 shapes. `hip_prefill_wmma_test`
  compares the F16 output forms of `GEMM_SWIGLU` and `SILU_MUL` byte for byte
  against FP32 + `CAST_F16` over all SwiGLU dtypes, both tile forms, and
  65,537 values of `SILU_MUL`. `hip_plan_validation` sweeps the opcode 79,
  tiled-MMQ, and F16-flag shape, span, alignment, overlap, dtype, and flag
  rejections.
- New Go tests: `hip.TestSharedExpertFormatPlan` pins Go plan marshalling of
  all four new forms and their client-side rejections;
  `gpu.TestQwen4PrefillSharedExpertEligible` and
  `gpu.TestQwen4PrefillSharedExpertPlan` pin admission, the recorded op
  sequences for the Q8 pair, split arm, K-quant wide F16 fallback, and WMMA
  pair F16 output, and both opt-out switches.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs
  1.32561e-4, logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and
  identical greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10, identical
  64-token greedy continuations on every cell, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the same recorded unmet 0.999 logit-cosine
  range 0.988940-0.997433. A direct default-vs-split comparison of the fast
  route at 128, 512, and 2048 prompt rows gives maximum logit difference 0.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP prefill measured
  117.7-130.8 ms (P2.3: 119.5-132.6 ms).

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_HC_DETAIL=1`,
three alternating split/fused pairs; event ms, medians):

| Bucket | Split A/B arm (ms) | Fused arm (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `ffn_gate_shexp` | 6.9168 | 0 | -6.9168 (replaced below) |
| `ffn_up_shexp` | 6.9709 | 0 | -6.9709 (replaced below) |
| `gemm_swiglu_q8_tiled` | 0 | 13.0587 | +13.0587 (replaces the pair) |
| `silu_mul` | 0.9431 | 0 | -0.9431 |
| `quant_q8_1` | 2.4002 | 1.7947 | -0.6055 |
| `ffn_down_shexp` | 6.5322 | 7.0837 | +0.5515 |
| Shared block total | 23.7433 | 21.9106 | -1.8327 |
| Whole prefill event sum | 901.7482 | 896.7838 | -4.9644 |
| Whole prefill wall | 909.0794 | 904.0164 | -5.0630 |

The split arm runs measured 901.75 / 901.97 / 898.46 ms event time and
909.08 / 909.79 / 905.93 ms wall; the fused arm measured 900.59 / 896.78 /
895.28 ms event time and 908.26 / 904.02 / 902.32 ms wall (pairwise whole-plan
event deltas -1.16 / -5.19 / -3.18 ms, median -3.18 ms). The shared block is
the clear attribution signal: the fused pair (13.06 ms) saves 0.83 ms over the
two split projections (13.89 ms), `silu_mul` and the shared-down quantize share
remove 1.55 ms, while the current tiled down consumer adds 0.55 ms over the
row-major direct tile. The row-major direct tile remains the faster P2.4
consumer; P3's blocked W8A8 kernel is the planned route that consumes the same
tiled layout and is expected to recover that regression.

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | P2.3 tree (2026-12-18) | P2.4 tree |
| --- | ---: | ---: |
| Prompt 2048 prefill p50 | 0.888 s (2306.86 tok/s) | 0.890-0.896 s (2284.90-2300.63 tok/s, three runs) |
| Prompt 512 prefill p50 | 0.260 s (1969.65 tok/s) | 0.258 s (1982.66 tok/s) |
| Prompt 128 prefill p50 | 0.114 s (1124.40 tok/s) | 0.113 s (1133.61 tok/s) |

The 2048 wall cell did not show a clear gain over P2.3 in this run set: the
attribution reductions are a few milliseconds and sit inside the observed
clock/thermal spread (three independent 2048-row runs measured 0.890 / 0.892 /
0.896 s p50). The 512 and 128 cells improve by about 2 ms and 1 ms
respectively. The measured shared-block gain is below the plan's rough P2
range, and the P2.4/whole-P2 target is recorded as only partially met; the
remaining shared-expert cost is deferred to P3.

## Prefill P3: W8A8 tiled Q8 WMMA (2026-12-19)

Continuation of the [plan](../plans/qwen4exp-prefill-performance.md) on the same
checkpoint, PLE shard, host, and protocol as P2.4 (Ryzen AI Max+ 395, 20-CU
gfx1151, 120 GiB UMA, ROCm 10.1.0 / HIP 7.16.26385, F16 KV, greedy, single GPU
process, one warmup and three timed repetitions, p50 unless noted); power and
clocks were not pinned. Changes on this tree:

- ABI 42 adds the W8A8 blocked Q8_0 WMMA kernel and short-tail kernel
  (`kernels/hip/gemm/mmq_gemm.hip`) and four flags:
  `YUUKA_OP_FLAG_MMQ_TILED_LEGACY` (0x8000000),
  `YUUKA_OP_FLAG_MMQ_SILU_F16` (0x10000000),
  `YUUKA_OP_FLAG_Q8_TILED_OUT` (0x20000000), and
  `YUUKA_OP_FLAG_HC_INPUT_F16` (0x40000000). `GEMM` path MMQ with Q8_0
  weights and `MMQ_TILED_ACT` now dispatches the blocked kernel by default;
  `MMQ_TILED_LEGACY` keeps the ABI 41 direct Q8_0 tile for A/B and
  `MMQ_SILU_F16` runs the fused scaled-SiLU F16 epilogue.
- The blocked kernel is a 256-thread, eight-wave int8 WMMA CTA over the
  576-byte tiled Q8 activation layout. It prefetches the next K stage's packed
  weights and activation tiles into registers while the current stage runs,
  stages weight scales in swizzled LDS slots (a lane's eight scales load as
  two `float4`s), uses a grouped 2D block raster (`kW8RasterTokens = 4096`) or a
  rows-fastest grid for the HC F16 route, and transposes output tiles through
  the reused staging LDS so global stores are contiguous 128-byte FP32 lines
  (64-byte F16 lines for the HC output). `w8a8_tail_kernel` handles a 1..16-row
  tail after a 128-row tile for K up to 10240 by replaying the same
  ascending-block FP32 scale FMA order, so the blocked, tail, legacy, and
  direct outputs are bit-identical. The launcher selects:
  - FP32 output at 96 or more rows: `BM=64 BN=128 BK=4` with `WM=2 WN=4` when
    `n_out <= 512`, and `BM=128 BN=128 BK=2` with `WM=4 WN=2` otherwise; below
    96 rows it uses `BM=128 BN=64 BK=4` with `WM=4 WN=2`.
  - F16 scaled-SiLU output (`MMQ_SILU_F16`, scale `f[0]`): `BM=32 BN=128 BK=8`
    with `WM=1 WN=8` and a rows-fastest grid for 96..1024 rows when
    `n_in % 256 == 0`, and `BM=64 BN=128 BK=4` with `WM=2 WN=4` otherwise. The
    epilogue applies the shared `hc_scaled_silu` expression and rounds once to
    F16, matching `HC_SCALE_SILU` + `CAST_F16` bit for bit.
- `QUANT_Q8_1`, `SILU_MUL_QUANT_Q8_1`, `HC_NORM_QUANT_Q8`,
  `HC_WRITE_NORM_QUANT_Q8`, and `MOE_REDUCE_HC_COMBINE_Q8` accept
  `YUUKA_OP_FLAG_Q8_TILED_OUT` and write the 576-byte tiles directly through
  `store_q8_tiled_lane`; the row-major scale buffer stays required and
  validated but is not written. Their quantization arithmetic is unchanged, so
  the tiled digits and scales match the row-major producer bit for bit.
- On the fast gfx1151 Q8_0 hyper-connection route, the producer writes tiled Q8,
  the down projection runs `MMQ_SILU_F16` with scale `1/HCCount`, and
  `HC_UP_READ_MIX_Q8` reads the low-rank rows as F16 with `HC_INPUT_F16`; the
  independent `HC_SCALE_SILU` launch is removed. `qwen4PrefillHCW8A8Eligible`
  admits the block at the fast row floor with Q8_0 down/up/inject, 128-aligned
  width and rank, and enough tiled/low-rank scratch at the block's row offset.
  The 512-row hyper-connection block loop is unchanged.
- Generic Q8_0 dense projections whose activation path is MMQ use a tiled Q8
  producer and the blocked kernel when eligible. The shared-expert Q8_0 pair
  keeps the P2.4 fused gate/up pair and uses `AddGemmMmqTiledLegacyAt` for the
  down projection: the W8A8 blocked kernel measured slower on the shared down
  shape (9.06 ms vs 6.9-7.0 ms for the direct/legacy tiled tile), and a split
  shared route with W8A8 measured 23.1 ms against 20.1 ms for the P2.4 route.
  `Options.DisablePrefillW8A8` / `YUUKA_QWEN4_NO_W8A8=1` restores the P2.4
  row-major producers and legacy direct route.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass. New cases in
  `hip_prefill_mmq_test` compare the tiled quantizer layout and untouched scale
  buffer, and blocked, legacy, and direct FP32 outputs byte for byte at
  64/95/129/143/512 rows for 256->128 and 129/512 rows for 256->640; compare
  the fused HC `MMQ_SILU_F16` output byte for byte against
  `HC_SCALE_SILU` + `CAST_F16` at 128/512/1152 rows; and compare the F16-input
  `HC_UP_READ_MIX_Q8` output byte for byte against the FP32-input route.
  `hip_hc_correctness` compares the tiled `HC_NORM_QUANT_Q8`,
  `HC_WRITE_NORM_QUANT_Q8`, and `MOE_REDUCE_HC_COMBINE_Q8` outputs against the
  split row-major routes bit for bit at 64/129/512, 129, and 64/129 rows,
  including a nonzero row offset of 7. `hip_plan_validation` sweeps the ABI 42
  tiled quantizers, W8A8 legacy/SILU_F16 flags, and rejection combinations.
- New Go tests: `hip.TestP3TiledFormatPlan` pins plan marshalling and client-side
  rejections for `AddQuantizeQ8TiledAt`, `AddSiluMulQuantQ8TiledAt`,
  `AddGemmMmqTiledLegacyAt`, `AddGemmMmqHcSiluF16At`, the tiled HC/MoE
  producers, and `AddHCUpReadMixQ8F16At`;
  `gpu.TestQwen4PrefillHCW8A8` pins the HC admission, recorded three-op plan,
  row offsets, and `DisablePrefillW8A8` A/B arm;
  `gpu.TestQwen4PrefillGenericW8A8Plan` pins the generic Q8 projection tiled
  producer/W8A8 GEMM selection and opt-out; `gpu.TestQwen4PrefillSharedExpertPlan`
  pins the legacy tiled shared down flag.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs
  1.32561e-4, logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and
  identical greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10, identical
  64-token greedy continuations on every cell, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the same recorded unmet 0.999 logit-cosine
  range 0.988940-0.997433. `TestRealQwen4ExpPrefillW8A8Bitwise` compares the
  default fast route with `DisablePrefillW8A8` at 128, 512, and 2048 prompt
  rows and records zero differing logits.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens.

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_HC_DETAIL=1`,
three alternating default/`YUUKA_QWEN4_NO_W8A8=1` pairs; event ms, medians):

| Bucket | P2.4 A/B arm (ms) | P3 arm (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `hc_down` | 42.5389 | 33.8514 | -8.6875 |
| `hc_scale_silu` | 2.0246 | 0.0103 | -2.0143 |
| `hc_write_norm_quant_q8` | 38.0179 | 36.2351 | -1.7828 |
| `hc_up_read_mix_q8` | 68.7947 | 68.2467 | -0.5480 |
| `hc_norm_quant_q8` | 1.2346 | 1.2970 | +0.0624 |
| `gemm_swiglu_q8_tiled` | 12.9122 | 12.8307 | -0.0815 |
| `ffn_down_shexp` | 6.9989 | 6.9489 | -0.0500 |
| `quant_q8_1` | 1.7955 | 1.7178 | -0.0777 |
| Whole prefill event sum | 886.6594 | 873.5360 | -13.1234 |
| Whole prefill wall | 893.5477 | 879.4734 | -14.0743 |

The A/B arm runs measured 885.8857 / 889.9469 / 886.6594 ms event time and
892.6547 / 897.9996 / 893.5477 ms wall; the P3 arm measured 873.5360 / 872.7526
/ 874.9922 ms event time and 879.4734 / 878.6837 / 881.1825 ms wall. Pairwise
whole-plan event deltas are -12.3497 / -17.1943 / -11.6672 ms (median
-12.3497 ms) and wall deltas -13.1813 / -19.3159 / -12.3652 ms (median
-13.1813 ms). Plan ops fall 1927 -> 1617, removing the independent
`HC_SCALE_SILU` launches. The clear signals are the fused HC down projection
(-8.69 ms) and the removed scale/SiLU pass (-2.01 ms); the tiled write producer
saves about 1.78 ms on `hc_write_norm_quant_q8`, and the F16 up/read-mix input
saves about 0.55 ms. The shared Q8 pair keeps its legacy tiled down consumer and
shows no route change.

Targets and rejected routes:

- The planned P3 total was 15-25 ms; this tree measures a -12.35 ms median
  pairwise event delta (-13.12 ms median-to-median) and -13.18 ms median
  pairwise wall delta, so the total target is only partially met.
- The `hc_down` target was 40 -> <=25 ms; measured 42.54 -> 33.85 ms (-8.69 ms),
  so the >=26 TOPS target is not met. The 512-row block split bounds the grid at
  few token tiles on the 20-CU part, and isolated W8A8 kernel sweeps measured
  about 20-24 TFLOPS on the HC shapes.
- The shared-expert target was 20 -> <=15 ms. It is not met: the P2.4 shared
  block remains the default, and W8A8 shared routes were rejected as recorded
  above. The shared Q8 pair continues to use the legacy tiled direct down
  consumer.

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | P2.4 tree (2026-12-18) | P3 tree |
| --- | ---: | ---: |
| Prompt 2048 prefill p50 | 0.890-0.896 s (2284.90-2300.63 tok/s) | 0.874-0.876 s (2337.14-2343.43 tok/s, three runs; median p50 0.874 s / 2342.06 tok/s) |
| Prompt 512 prefill p50 | 0.258 s (1982.66 tok/s) | 0.257 s (1993.18 tok/s) |
| Prompt 128 prefill p50 | 0.113 s (1133.61 tok/s) | 0.109 s (1173.12 tok/s) |

The 2048-row wall cell moves from the P2.4 range to 0.874-0.876 s with p95
0.878-0.879 s across three independent runs; the 512- and 128-token cells are
0.257 s and 0.109 s with no short-prompt regression. The decode cells measured
0.146 s (48.04 tok/s) at prompt 2048, 0.138 s (50.83 tok/s) at 512, and 0.137 s
(51.17 tok/s) at 128.

## Prefill P4: wide F16 MoE tile, IQ LDS codebooks, and prefetch (2026-12-19)

Fourth package of the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md)
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; `rocm-smi` after the runs reported 57.0 °C and idle sclk level
0 (602 MHz), matching the earlier unpinned protocol.

Changes on this tree:

- ABI 43 adds `YUUKA_OP_FLAG_MOE_F16_WIDE` on the tiled F16 routed-expert
  route. A 512-thread workgroup (16 waves) covers 128 gate plus 128 up channels
  or 256 down channels for one expert token tile, halving the workgroup count
  and activation gathers of the 256-thread tile while keeping the per-wave 8x8
  accumulator fragments and ascending-K WMMA order. The width check and plan
  validation require the tiled non-reference route and, for down, a
  256-aligned hidden width; `Options.DisableMoEF16Wide` /
  `YUUKA_QWEN4_NO_MOE_F16_WIDE=1` restore the 256-thread tiled arm for A/B.
- The wide kernel precomputes activation row offsets and swizzled LDS slots
  once per token tile, prefetches the next K64 activation stage into registers,
  and commits it at the stage boundary. On the fast IQ codebooks it prefetches
  the packed weight metadata one K64 stage ahead, hoists the per-256-value
  block scale, and stages the IQ2/IQ3 codebook grid and sign-mask tables in LDS
  (up to 10 KiB; static LDS remains below 48 KiB on every instantiation). The
  sixteen-value IQ decode shares the block header and scale across both
  half-waves, applies the sign pattern word-wise with the int8 route's byte
  negation, widens the signed bytes to F32, multiplies by the block scale, and
  packs F16 once. The arithmetic is bit-identical to the reference per-value
  decode; IQ1_M, IQ4, Q2_0, and the K-quants keep the existing span decoders.
- The narrow tiled route remains the A/B and reference arm (`DisableMoEF16Wide`),
  and the unpadded LDS weight-block route remains the exactness oracle
  (`MoEF16ReferenceRoute` / `YUUKA_OP_FLAG_MOE_F16_REFERENCE`). Resource usage
  is 182-192 VGPR, 8 waves/SIMD, 20,736-30,976 B static LDS for wide gate/up and
  24,832-43,264 B for wide down (24,832-35,072 B with F16 output), with 0-16
  VGPR spills concentrated on Q5_K and IQ3_S.

The focused IQ decode probe used the extended `yuuka_moe_sweep --route f16
--f16-tiles --f16-wide` cell and `rocprofv3` counters. On the final wide sweep
`MemUnitBusy` measured 58-62%, `L2CacheHit` 64-69%, `ALUStalledByLDS` 2-4%,
and `LDSBankConflict` about 15%; `SQ_WAIT_CNT_VMVS` and `SQ_WAIT_CNT_LGKM`
dominated the wait counts over `SQ_INSTS_VALU`. Block-header/scale hoisting and
the 16-value signed decode with LDS tables cut the instruction and wait
counters; a direct fragment-store down epilogue, the 1024-thread CTA, forced
`__launch_bounds__(512)`, and half-wave metadata shuffle sharing all measured
slower and were reverted (see below).

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass.
  `hip_moe_f16_tile_invariance` now runs the narrow tiled route, the wide ABI 43
  route, and the unpadded LDS reference route over every bucket shape, dtype
  pair, and IQ codebook; all assigned F16 SwiGLU rows and FP32 down rows are
  byte-identical. `hip_plan_validation` accepts the valid wide gate/up and down
  plan and rejects wide without tiles, wide with the reference route, and a
  128-aligned wide down hidden width.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
  `hip.TestMoEF16TileLayout` pins the wide plan flags and client-side
  rejections.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs
  1.32561e-4, logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and
  identical greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10, identical
  64-token greedy continuations on every cell, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the same recorded unmet 0.999 logit-cosine
  range 0.988940-0.997433.
- New `TestRealQwen4ExpPrefillMoEWideBitwise`: zero differing logits between
  the default wide route and `DisableMoEF16Wide` at 128, 512, and 2048 prompt
  rows, and zero differing logits on a repeated default 128/512/2048 prefill.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens.

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, three alternating
default/`YUUKA_QWEN4_NO_MOE_F16_WIDE=1` pairs; event ms, medians):

| Bucket | Narrow A/B arm (ms) | Wide default (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `moe_gate_up_f16` | 125.8152 | 100.6506 | -25.1646 (-20.0%) |
| `moe_down_f16` | 78.9740 | 70.3443 | -8.6297 (-10.9%) |
| Whole prefill event sum | 886.4323 | 853.9243 | -32.5080 |
| Whole prefill wall | 893.0467 | 859.8437 | -33.2030 |

The narrow runs measured 887.8083 / 885.8711 / 886.4323 ms event time and
894.4162 / 891.6603 / 893.0467 ms wall; the wide runs measured 856.9468 /
853.9243 / 853.2639 ms event time and 863.4965 / 859.8437 / 859.1919 ms wall.
Pairwise gate deltas are -24.5030 / -25.2087 / -24.0984 ms (median -24.5030 ms),
down deltas -8.0364 / -8.5418 / -9.0340 ms (median -8.5418 ms), whole-plan
event deltas -30.8615 / -31.9468 / -33.1684 ms (median -31.9468 ms), and wall
deltas -30.9197 / -31.8166 / -33.8548 ms (median -31.8166 ms). Plan op counts
stay at 1617.

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | P3 tree (2026-12-19) | P4 tree |
| --- | ---: | ---: |
| Prompt 2048 prefill p50 | 0.874-0.876 s (2337.14-2343.43 tok/s) | 0.848-0.849 s (2413.06-2415.99 tok/s; three runs, p95 0.849-0.854 s) |
| Prompt 512 prefill p50 | 0.257 s (1993.18 tok/s) | 0.239 s (2138.32 tok/s) |
| Prompt 128 prefill p50 | 0.109 s (1173.12 tok/s) | 0.110 s (1163.78 tok/s) |
| Prompt 2048 decode p50 | 0.146 s (48.04 tok/s) | 0.146 s (47.92-47.99 tok/s) |

Targets and rejected routes:

- The planned P4 target was gate/up 156.9 -> <=110 ms and down 82.7 -> <=60 ms
  (45-90 ms saved; first milestone 15-25%). Against the P3 A/B arm the gate/up
  target is met (125.82 -> 100.65 ms, -20.0%), while down remains above its
  target at 70.34 ms (-10.9%). The total saved is about 32 ms, or 3.6% of the
  attribution wall, not the 45-90 ms planning range. Down is bound by its FP32
  output writes and activation reads; the isolated counter probe measured
  `MemUnitBusy` 58-62% and L2 hit 64-69%, and decode changes only move the
  down dtype-to-dtype spread by about 5-10%.
- **Rejected:** the 1024-thread wide CTA (output doubled again) measured
  114.3 ms gate/up and 79.1 ms down against 108.1/71.0 ms for the 512-thread
  wide tile. One CTA per CU loses the barrier overlap from two resident CTAs;
  the 512-thread tile keeps two CTAs and 8 waves/SIMD.
- **Rejected:** the direct fragment-store down epilogue (no LDS transpose)
  measured 74.3 ms against 71.0 ms; its 16-lane 64-byte store segments are
  slower than the coalesced 128-byte LDS-transposed stores.
- **Rejected:** forcing `__launch_bounds__(512)` let the compiler use 199 VGPRs
  with zero spills but dropped occupancy to 7 waves/SIMD and measured
  130.5/87.5 ms against 103/70 ms; the 192-VGPR 8-wave form stays.
- **Rejected:** sharing the half-wave metadata with `__shfl_xor_sync`
  broadcasts was slower on the isolated IQ3_S sweep (3.50 ms gate/up against
  3.29 ms) and kept the extra branching; each lane keeps independent loads.
- **Rejected:** the earlier multi-format HC epilogue, block-per-token top-k,
  and W8A8 shared-expert arms stay rejected as recorded in their sections.

## Prefill P5.1: wide F16 dense prefetch and grouped raster (2026-12-19)

First package of the P5 dense/HC/attention/GDN workstream in the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md),
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; `rocm-smi` after the runs reported 49.0 °C and 1000 MHz sclk.

Changes on this tree:

- ABI 44 adds `YUUKA_ROUTE_GEMM_F16_LEGACY` (route 1) to the `GEMM` path
  `F16_128`. Route 0 runs the register-prefetched kernel with the adaptive
  grouped raster order; the legacy route keeps the pre-P5.1 one-stage blocking
  loop and weight-fastest launch order. Unknown GEMM routes are rejected at
  plan-add time. `Options.DisablePrefillDensePrefetch` and
  `YUUKA_QWEN4_NO_DENSE_PREFETCH=1` select the legacy route for A/B.
- The default kernel loads and decodes the next K64 activation tile and weight
  spans into registers while the current stage's WMMA chain executes, puts a
  `sched_barrier` before the matrix work, and commits the staged registers to
  LDS at the stage boundary. The per-wave accumulator tile, ascending-K WMMA
  order, F16 activation cache, fused SSM convolution epilogue, and attention
  epilogues are unchanged, so the prefetched and legacy routes are bit
  identical.
- On outputs with at least 16 256-channel blocks (4096 output channels), the
  launch remaps blocks so four channel blocks for one token tile run adjacent
  and the group's weight stage stays resident across the row sweep; narrower
  outputs keep the weight-fastest block order. The mapping only changes
  block-to-tile assignment, never operand or accumulation order.
- The production 256-channel/512-thread prefetched kernel uses 184-191 VGPR
  (F16 weights 239), 49,152 B static LDS, and 8 waves/SIMD for the measured
  Q8_0/BF16/Q4_K/Q5_K/Q6_K/IQ4_XS cells (F16 weights 6 waves/SIMD); the legacy
  form uses 158-179 VGPR at 8 waves/SIMD. The fused SSM convolution epilogue
  spans 186-190 prefetched VGPR (F16 241) versus 158-179 legacy, and the
  attention query/key epilogues span 243-248 prefetched VGPR at 5 waves/SIMD
  while the value epilogue spans 187-192 at 8 waves/SIMD. All forms have zero
  VGPR spills and the same 49,152 B LDS.

The new `yuuka_prefill_sweep --wide-f16` cells compare the production default,
the legacy route, and the 256-thread LDS transpose epilogue on synthetic GSQ
shapes at 2048 rows (median of five samples after two warmups; diagnostic
cell timings, not release results):

| Dtype / shape | Default (ms) | Legacy (ms) | Transpose (ms) |
| --- | ---: | ---: | ---: |
| Q5_K 2048->8192 | 2.477 | 3.237 | 4.344 |
| Q4_K 2048->8192 | 2.288 | 2.921 | 3.765 |
| IQ4_XS 2048->8192 | 2.360 | 3.405 | 3.909 |
| Q5_K 2048->4096 | 1.313 | 1.678 | 2.292 |
| Q5_K 4096->2048 | 1.421 | 1.597 | 2.326 |
| Q6_K 4096->2048 | 1.360 | 1.563 | 2.190 |
| BF16 2048->8192 | 3.433 | 4.030 | 4.751 |
| BF16 2048->512 | 0.167 | 0.177 | 0.261 |

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass.
  `hip_gemm_f16_tile_invariance` now compares both the production prefetched
  adaptive-raster route and the ABI 44 legacy route against the 128-channel
  FP32-activation oracle bit for bit across every supported dtype, 128/256/
  2048/4096 output widths, and full and partial row tiles (the 4096-wide
  257-row case exercises the grouped raster). `hip_ssm_conv_f16_exact` runs
  its Q4_K case through the legacy route and the other dtypes through the
  default route, and `hip_qsa_correctness` runs the legacy indexer-query and
  F16-pool key/value epilogue cases; all match their split references bit for
  bit. `hip_plan_validation` pins legacy-route acceptance, unknown-route
  rejection on the wide path, and rejection of a legacy route on a non-wide
  GEMM path.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
  `hip.TestGemmF16ActRoute` checks default vs legacy byte equality, recorded
  plan routes, and variant rejection; `gpu.TestQwen4PrefillSSMConvPlan` checks
  that `DisablePrefillDensePrefetch` records route 1.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs
  1.32561e-4, logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and
  identical greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics`: top-10 overlap 10/10, identical
  64-token greedy continuations on every cell, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the same recorded unmet 0.999 logit-cosine
  range 0.988940-0.997433.
- New `TestRealQwen4ExpPrefillDensePrefetchBitwise`: zero differing logits
  between the default prefetched/raster route and `DisablePrefillDensePrefetch`
  at 128, 512, and 2048 prompt rows, and zero differing logits on a repeated
  default prefill.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens.

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, three alternating
legacy/default pairs; event ms, medians):

| Bucket | Legacy A/B arm (ms) | Default (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `dense_gemm` | 308.8348 | 258.3299 | -50.5049 (-16.4%) |
| Wide F16 projection sum (route 5) | 248.3248 | 198.6642 | -49.6606 (-20.0%) |
| Whole prefill event sum | 844.7066 | 796.7612 | -47.9454 |
| Whole prefill wall | 850.9684 | 802.7330 | -48.2354 |

Legacy runs measured 842.8312 / 845.0983 / 844.7066 ms event time and
849.4252 / 851.4499 / 850.9684 ms wall; default runs measured 796.2621 /
796.7612 / 800.7099 ms event time and 802.0985 / 802.7330 / 806.5231 ms wall.
Pairwise `dense_gemm` deltas are -51.0319 / -50.9941 / -49.3213 ms (median
-50.9941 ms), whole-plan event deltas -46.5691 / -48.3371 / -43.9967 ms
(median -46.5691 ms), and wall deltas -47.3267 / -48.7169 / -44.4453 ms
(median -47.3267 ms). Plan op counts stay at 1617. Median per-projection
movement is largest on the fused-convolution `attn_qkv` cells (Q5_K 43.79 ->
32.95 ms, IQ4_XS 32.26 -> 22.76 ms, Q4_K 17.42 -> 13.01 ms), then
`attn_gate` (Q5_K 22.59 -> 17.50 ms, IQ4_XS 18.05 -> 12.08 ms), `attn_q`
(IQ4_XS 14.49 -> 12.09 ms), `ssm_out` (Q5_K 25.25 -> 23.39 ms), and `ple_key`
(BF16 4.35 -> 3.61 ms).

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | P4 tree (2026-12-19) | P5.1 tree |
| --- | ---: | ---: |
| Prompt 2048 prefill p50 | 0.848-0.849 s (2413.06-2415.99 tok/s) | 0.797-0.799 s (2562.92-2569.45 tok/s; three runs, p95 0.798-0.804 s) |
| Prompt 512 prefill p50 | 0.239 s (2138.32 tok/s) | 0.234 s (2187.25 tok/s) |
| Prompt 128 prefill p50 | 0.110 s (1163.78 tok/s) | 0.107 s (1196.04 tok/s) |
| Prompt 2048 decode p50 | 0.146 s (47.92-47.99 tok/s) | 0.146 s (47.94-48.00 tok/s) |

Isolation and rejected routes:

- A single-run prefetch-only probe moved `dense_gemm` 307.24 -> 276.65 ms and
  the whole-plan event sum 841.44 -> 813.95 ms before the raster order was
  added. With the prefetched kernel, single-run raster probes measured
  `dense_gemm` 276.6 ms for weight-fastest order, 265.8 ms for group 2,
  259.9 ms for group 4 on all outputs, 270.5 ms for group 8, 301.5 ms for all
  channel blocks, and 257.7 ms for the adaptive group-4 wide-output order.
- **Rejected:** the 256-channel x 256-token, StepK32, 512-thread tile. Its
  instantiation used 240 VGPR, 32,768 B LDS, 6 waves/SIMD, and no spills,
  against 185 VGPR / 49,152 B / 8 waves/SIMD for the production tile; an
  isolated probe measured it slower on every shape (for example Q5_K
  2048->8192 2.432 vs 2.250 ms, Q5_K 2048->4096 1.243 vs 1.175 ms, Q6_K
  4096->2048 1.500 vs 1.265 ms, and IQ4_XS 2048->8192 6.209 vs 2.127 ms).
- **Rejected:** the LDS-transpose dense epilogue with 256 threads and 128-byte
  contiguous stores. It used 256 VGPRs with spills and drops to 4 waves/SIMD
  and measured 1.4-2.3x slower than the direct fragment store on the sweep
  cells above (the 512-thread direct-store form remains the production and A/B
  default).
- **Rejected:** the register-resident half-weight SSM prototype (each lane
  holds one W8 chunk of its output row, decodes only that half span, and gets
  the partner chunk with `__shfl_xor(..., 16)` so only activations stage in
  LDS). The StepK32 form used 138-168 VGPR, 8,192 B LDS, and 9-10 waves/SIMD;
  the StepK64 form used 204-246 VGPR, 16,384 B LDS, and 5-7 waves/SIMD. Both
  measured slower than the prefetched LDS-weight kernel on the probe shapes
  (Q5_K 2048->8192 2.81 / 3.33 ms vs 2.24 ms, Q4_K 2.67 / 3.13 vs 2.04 ms,
  Q6_K 4096->2048 1.41 / 1.54 vs 1.26 ms, IQ4_XS 2.82 / 3.64 vs 2.13 ms,
  BF16 4.24 / 4.44 vs 3.34 ms): repeated eight-value block-header decode,
  shuffles, and doubled stage barriers cost more than removing the weight LDS
  stage saves. The LDS form stays the A/B arm and bit-exactness oracle.
- **Rejected:** raster groups of 2, 8, or all channel blocks; each measured
  slower than the adaptive group-4 rule (see the single-run probes above).

## Prefill P5.2: HC up/read-mix retile (2026-12-19)

Next package of the P5 dense/HC/attention/GDN workstream in the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md),
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; `rocm-smi` after the final wall runs reported 54.0 °C and
2418 MHz sclk.

Changes on this tree:

- ABI 45 adds `YUUKA_ROUTE_HC_MIX_LEGACY` (route 1) on
  `HC_UP_READ_MIX_Q8` and `YUUKA_HC_MIX_INPUT_SCALED_SILU` as the `u[1]` input
  selector. Route 0 is the P5.2 staged vectorized epilogue; route 1 keeps the
  pre-P5.2 lane-shuffle epilogue. `u[1]=1` applies
  `hc_scaled_silu(value, f[0])` to raw FP32 low-rank rows in the input stage
  before F16 conversion and rejects `YUUKA_OP_FLAG_HC_INPUT_F16`. Unknown
  routes, unknown input modes, and non-finite scales are rejected at plan-add
  time. `Options.DisablePrefillHCMixRetile` /
  `YUUKA_QWEN4_NO_HC_MIX_RETILE=1` restore route 1 and the standalone
  `HC_SCALE_SILU` pass for A/B.
- The production route keeps the 32-hidden-channel, 256-thread, 128-token tile
  and K/WMMA accumulation chain, then stages 16-token chunks through the reused
  32 KiB stage LDS. The WMMA lanes publish the four sigmoid gates into a
  `[row][channel][stream]` slab with conflict-free stores; all threads load
  the residual rows with coalesced float4 reads (two stream pairs per thread)
  into the same padded slab layout; each warp then computes one full
  32-channel row with float4 gate and residual loads and writes coalesced
  128-byte output rows. The reduction keeps the legacy order
  `((v0 + v1) + (v2 + v3)) * 0.25` and an explicit rounding barrier prevents
  the compiler from contracting a stream product into the first reduction add,
  so every output matches the legacy shuffle kernel bit for bit. The staged
  route needs 16-byte-aligned scales rows and falls back to the legacy epilogue
  for a misaligned pointer.
- The production FP32 input stage folds `hc_scaled_silu` into the K64 stage
  for the non-tiled path (the K-quant/outlier and `DisablePrefillW8A8` arms)
  and removes the standalone `HC_SCALE_SILU` launch; the W8A8 route stays fused
  in the MMQ F16 down epilogue. The planner keeps the channel-fastest grid and
  token-tile-major launch order, so all channel blocks of a token tile run
  together.
- The production staged kernel uses 179-191 VGPR (Q8_0 181-184 across the
  input modes), 32,768 B static LDS, no spills, and 8 waves/SIMD across the
  Q8_0/Q4_K/Q5_K/Q6_K staged instantiations; the legacy route uses 178-192
  VGPR at 8 waves/SIMD with 1-8 VGPR spills on some Q8_0/Q6_K/Q4_K modes.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass.
  `hip_hc_correctness` now compares staged and legacy routes for FP32, F16,
  and scaled-SiLU inputs, full and partial row tiles (128/130/512 rows,
  hidden 2048/rank 256 and hidden 2560/rank 320), all four weight dtypes, and
  a misaligned scales fallback bit for bit; the staged route matches the
  legacy route byte for byte, and the fused scaled-SiLU mode matches the split
  `HC_SCALE_SILU` + up/read-mix reference byte for byte.
  `hip_plan_validation` pins the ABI 45 route, input-mode, F16+scaled-SiLU,
  and non-finite-scale rejections.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
  `hip.TestHCMixRetilePlan` pins Go plan route/mode fields and client-side
  rejections; `gpu.TestQwen4PrefillHCW8A8` pins the production route, legacy
  route, fused scaled-SiLU non-tiled plan, and legacy split plan.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs
  1.32561e-4, logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and
  identical greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics` with
  `YUUKA_TEST_QWEN4_FAST_NUMERICS=1`: top-10 overlap 10/10, identical 64-token
  greedy continuations on every cell, teacher-forced PPL 1.852894 vs 1.852894
  (0.0000% drift), and the same recorded unmet 0.999 logit-cosine range
  0.988940-0.997433.
- New `TestRealQwen4ExpPrefillHCMixRetileBitwise`: zero differing logits
  between the default staged route and `DisablePrefillHCMixRetile` at 128,
  512, and 2048 prompt rows, and zero differing logits on a repeated default
  prefill. `TestRealQwen4ExpPrefillW8A8Bitwise` still records zero differing
  logits at 128/512/2048 rows, now also covering the folded scaled-SiLU input
  stage against the split P2.4 arm.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP prefill measured
  110.2-122.2 ms.

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, `YUUKA_QWEN4_HC_DETAIL=1`,
three alternating legacy/default pairs; event ms, medians):

| Bucket | Legacy A/B arm (ms) | Default (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `hc_up_read_mix_q8` | 69.3239 | 44.7971 | -24.5268 (-35.4%) |
| Whole prefill event sum | 799.2293 | 781.0192 | -18.2101 |
| Whole prefill wall | 805.4292 | 787.0344 | -18.3948 |

Legacy runs measured 799.2293 / 800.3907 / 796.9462 ms event time and
805.4292 / 806.8907 / 803.5297 ms wall; default runs measured 783.8279 /
780.7685 / 781.0192 ms event time and 790.4060 / 786.7038 / 787.0344 ms wall.
Pairwise `hc_up_read_mix_q8` deltas are -23.8719 / -24.6341 / -24.5268 ms
(median -24.5268 ms), whole-plan event deltas -15.4014 / -19.6222 / -15.9270 ms
(median -15.9270 ms), and wall deltas -15.0232 / -20.1869 / -16.4953 ms (median
-16.4953 ms). Plan op counts stay at 1617. The `hc_scale_silu` trunk bucket
stays at about 0.01 ms because the GSQ trunk's W8A8 layers already fused it in
the P3 down epilogue; the folded input stage is exercised by the non-W8A8 arm
and the native bit-exactness test.

Isolated `yuuka_prefill_sweep --hc-mix` cells at 512 rows (median of five samples
after four warmups; diagnostic cell timings, not release results):

| Weight / arm | Default (ms) | Legacy (ms) |
| --- | ---: | ---: |
| Q8_0 F16 input | 0.1046 | 0.1830 |
| Q8_0 FP32 input | 0.1134 | 0.1891 |
| Q8_0 FP32 scaled-SiLU | 0.1721 | 0.2764 |
| Q4_K F16 input | 0.1090 | 0.1994 |
| Q5_K F16 input | 0.1179 | 0.2074 |
| Q6_K F16 input | 0.1347 | 0.2150 |
| Q8_0 128 rows F16 | 0.0461 | 0.0603 |
| Q8_0 2048 rows F16 | 0.7200 | 0.8155 |

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | P5.1 tree | P5.2 tree |
| --- | ---: | ---: |
| Prompt 2048 prefill p50 | 0.797-0.799 s (2562.92-2569.45 tok/s) | 0.776-0.777 s (2635.12-2650.99 tok/s; three runs, p95 0.776-0.785 s) |
| Prompt 512 prefill p50 | 0.234 s (2187.25 tok/s) | 0.229 s (2239.59 tok/s) |
| Prompt 128 prefill p50 | 0.107 s (1196.04 tok/s) | 0.105 s (1215.07 tok/s) |
| Prompt 2048 decode p50 | 0.146 s (47.94-48.00 tok/s) | 0.146 s (47.99-48.10 tok/s) |

Isolation and rejected routes:

- The plan's 32-row-tile launch-order goal is served by keeping the grid
  channel-fastest (token-tile-major): all channel blocks of one token tile run
  together, while the wider 64-hidden-channel tile that would have 32 row tiles
  was measured slower (below). Swapping to weight-major order (four token tiles
  per channel block first) regressed `hc_up_read_mix_q8` from about 50.2 ms to
  57.9 ms, so the token-tile-major order stays.
- **Rejected:** the 512-thread, 64-hidden-channel x four-stream, two-token-wave
  CTA. It used 219-222 VGPR, 49,152 B static LDS, 6 waves/SIMD, and no spills
  against 182-192 VGPR / 32,768 B / 8 waves/SIMD for the 256-thread tile; an
  isolated 512-row Q8_0 F16 cell measured 0.2327 ms against 0.1866 ms for the
  legacy 256-thread tile (and 0.2327 ms against 0.1370-0.1390 ms for the
  staged 256-thread epilogue), slower on every measured dtype.
- **Rejected:** a 512-thread 256-token tile (eight channel waves x two token
  waves sharing one weight stage, eight token fragments per wave). It passed
  native bit-exactness but measured 54.0 ms `hc_up_read_mix_q8` in the
  real-model attribution against 50.2 ms for the 128-token staged tile, and
  0.139 ms vs 0.145 ms in noisy isolated runs; the 128-token tile stays.
- **Rejected:** register prefetch of the next K64 weight stage into the
  production 256-thread tile. It was neutral/slower in the isolated Q8_0 cell
  (0.1336 vs 0.1326 ms) because the extra live decoded spans raise register
  pressure; the single-buffered stage stays.
- **Rejected:** the magic-number Q8_0 weight decoder in the HC up stage. It is
  byte-exact on the synthetic native route cases, but on the real checkpoint's
  HC weights the staged route with magic decode produced nonzero logit
  differences against the legacy scalar-decoder route; the stage keeps
  `decode_span` scalar decode and the real bitwise gate passes.

## Prefill P5.3: software-pipelined packed QSA attention (2026-12-19)

Next package of the P5 dense/HC/attention/GDN workstream in the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md),
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; `rocm-smi` after the final wall runs reported 60.0 °C (clocks were not pinned; `rocm-smi --showtemp` immediately after the final wall runs).

Changes on this tree:

- ABI 46 adds `YUUKA_ROUTE_QSA_LEGACY` (route 1) on `QSA_ATTENTION`. Route 0
  runs the P5.3 software-pipelined F16 256-wide 8:1 tiles on the fast prefill
  route; route 1 keeps the pre-P5.3 dense rocWMMA route and four-query sparse
  packed tile for A/B. Unknown routes and a nonzero route on the selector or
  indexer ops are rejected at plan-add time. `Options.DisablePrefillQSAPipeline`
  / `YUUKA_QWEN4_NO_QSA_PIPELINE=1` select the legacy route.
- The dense pipeline maps each of two 16-row WMMA panels to one query head of a
  16-query block, so a 256-thread block covers 16 query rows by two heads of
  one KV head. The sparse pipeline keeps the four-query union mask over the
  selected 4-token blocks, with one 256-thread block per KV head and query
  group. Both cover an 8:1 256-wide ratio-four geometry with 16-key tiles.
- All eight waves compute one 64-value QK quarter each; the four score partial
  planes are summed in order by a sixteen-lane softmax that runs two rows per
  thread across the eight waves, writing probabilities, per-row rescale, and
  running sums to LDS. All eight waves compute two 16-wide PV strips for both
  panels. K is XOR-swizzled in LDS and V is staged transposed in paired-key
  words. The sparse union bitmap and prefix scan reuse the K/V stage LDS before
  the first tile, and the union mask is read directly from LDS by tile
  predicates instead of copied into per-thread tile descriptors.
- The next tile's K and V are loaded into registers one tile ahead, with the
  paged-row division done by lane 0 and broadcast across the wave. Phase A
  overlaps S(next) with PV(cur); phase B overlaps softmax(next) with staging
  V(next) and K(next+1), then prefetches K(next+2) and V(next+1). The barriers
  (`s_waitcnt lgkmcnt(0)` plus `s_barrier`) wait only for LDS traffic so they do
  not drain the outstanding global prefetch. The dense tile uses 182 VGPR,
  26,368 B static LDS, zero spills, and 3 blocks/CU; the sparse tile uses 187
  VGPR, 34,612 B static LDS, zero spills, and 3 blocks/CU; both carry
  `__launch_bounds__(256, 2)`.
- The dense pipeline is selected for the fast tier at 64 or more rows with
  complete windows that fit the selection budget and 16-byte-aligned Q/KV pools;
  the sparse pipeline is selected for the truncated window and the packed verify
  rows with at most 512 budget blocks and a union block count below 2^28. Tier 1
  and the pre-P5.3 A/B routes keep the old arithmetic.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass.
  `hip_qsa_sparse_f16_exact` reports the P5.3 dense tile at 182 VGPR, 26,368 B
  static LDS, 3 blocks/CU and the sparse tile at 187 VGPR, 34,612 B static
  LDS, 3 blocks/CU, with zero spills. It compares the dense pipeline against
  the legacy dense WMMA route and the host reference at 64/79/128 query rows and
  positions 0, 1920, and 1985 (maximum host error 6.86e-6, legacy difference
  1.74e-8, repeated prefill 0), and the sparse pipeline against the legacy
  four-query tile and host at 2/3/4/5/64 rows and budgets 16/32 (maximum host
  error 3.97e-6, legacy difference 1.02e-8). The existing legacy packed tile
  still matches the single-row tile at 1/64/65 rows within 1.12e-8, and the
  existing dense/sparse QSA correctness cases are unchanged.
  `hip_plan_validation` pins ABI 46 route acceptance and the unknown-route and
  non-attention-route rejections; `hip_qsa_correctness` remains green.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
  `hip.TestQSAVariantPlan` pins the Go plan route fields and unknown-variant
  rejection; `gpu.TestQwen4PrefillQSAVariant` pins the option selector.
- `TestRealQwen4ExpPrefillQSAVariantNumerics` compares the default and legacy
  fast routes with repeated default prefills bit-identical. At prompt 128 the
  logits have cosine 0.998291 and top-10 10/10; prompt 512 has 0.996448 and
  9/10; prompt 2048 has 0.996398 and 9/10; the depth-2048 512-row chunk has
  0.997842 and 9/10. On every cell both argmax and the 16-token greedy
  continuation match, and the default prefill repeated bit-identically.
- `TestRealQwen4ExpGPUPrefillFastNumerics` with
  `YUUKA_TEST_QWEN4_FAST_NUMERICS=1`: top-10 overlap 10/10 on every cell,
  identical 64-token greedy continuations, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the recorded unmet 0.999 logit-cosine range
  0.989629-0.996879 (within the prior 0.988940-0.997433 band; the minimum is
  higher). The non-zero exit is solely the existing recorded cosine criterion.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs 1.32561e-4,
  logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and identical
  greedy continuations.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP prefill measured
  111.2-124.6 ms.

Isolated `yuuka_prefill_sweep --qsa-attn` cells (median of three independent
runs, each itself the median of five samples after four warmups; diagnostic
cell timings, not release results):

| Cell | Legacy (ms) | Default (ms) | Change |
| --- | ---: | ---: | ---: |
| dense128 | 0.0934 | 0.0578 | -38.1% |
| dense512 | 0.4225 | 0.2589 | -38.7% |
| dense2048 | 4.1194 | 3.3944 | -17.6% |
| depth2048 | 2.5048 | 2.2527 | -10.1% |
| depth8192 | 3.5553 | 3.1625 | -11.0% |

Each cell is the median of three independent sweep runs, each itself the
median of five samples after four warmups; the dense cells have no prefix and
the sparse cells model a 512-row chunk at depth 2048/8192.

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, three alternating
legacy/default pairs; event ms, medians):

| Bucket | Legacy A/B arm (ms) | Default (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `qsa_attention` | 44.6832 | 34.6010 | -10.0822 (-22.6%) |
| Whole prefill event sum | 780.7316 | 772.6357 | -8.0959 (-1.04%) |
| Whole prefill wall | 786.8667 | 779.0267 | -7.8400 (-1.00%) |

Legacy runs measured 44.5428 / 44.8969 / 44.6832 ms `qsa_attention`,
778.2596 / 784.6530 / 780.7316 ms event time, and 783.9141 / 790.7333 /
786.8667 ms wall; default runs measured 34.4437 / 34.6010 / 34.6875 ms
`qsa_attention`, 771.6439 / 772.6357 / 774.9789 ms event time, and 777.9997 /
779.0267 / 781.5583 ms wall. Pairwise `qsa_attention` deltas are -10.0991 /
-10.2959 / -9.9957 ms (median -10.0991 ms), whole-plan event deltas -6.6157 /
-12.0173 / -5.7527 ms (median -6.6157 ms), and wall deltas -5.9144 / -11.7066
/ -5.3084 ms (median -5.9144 ms). Plan op counts stay at 1617.

Long-context attribution (`YUUKA_QWEN4_PROFILE_ROWS=512`,
`YUUKA_QWEN4_PROFILE_PREFIX=2048,8192`, three alternating pairs; event ms,
medians):

| Prefix / chunk | Bucket | Legacy (ms) | Default (ms) | Change |
| --- | --- | ---: | ---: | ---: |
| depth 2048, 512 rows | `qsa_attention` | 26.7861 | 23.9929 | -2.7932 (-10.4%) |
| depth 2048, 512 rows | whole event / wall | 232.5628 / 235.6619 | 230.8034 / 233.8542 | -1.7594 / -1.8077 |
| depth 8192, 512 rows | `qsa_attention` | 43.5699 | 39.8129 | -3.7570 (-8.6%) |
| depth 8192, 512 rows | whole event / wall | 253.2538 / 256.5008 | 251.5886 / 254.8231 | -1.6652 / -1.6777 |

Legacy depth-2048 runs measured 26.6182 / 26.7861 / 27.0173 ms `qsa_attention`
and depth-8192 runs 43.3835 / 43.5699 / 43.6465 ms; default depth-2048 runs
measured 24.1895 / 23.8416 / 23.9929 ms and depth-8192 runs 39.2877 / 39.8583
/ 39.8129 ms. Pairwise `qsa_attention` deltas are -2.4287 / -2.9445 / -3.0244
ms at depth 2048 (median -2.9445 ms) and -4.0958 / -3.7116 / -3.8336 ms at
depth 8192 (median -3.8336 ms). Each chunk is measured after prefilling its
2048/8192-token prefix with `Prefill(prefix, false)`.

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | Default wall p50 | Default wall p95 | Throughput |
| --- | ---: | ---: | ---: |
| Prompt 2048 prefill | 0.773-0.776 s | 0.775-0.781 s | 2640.57-2648.03 tok/s |
| Prompt 512 prefill | 0.229 s | 0.232 s | 2233.09 tok/s |
| Prompt 128 prefill | 0.105 s | 0.106 s | 1214.21 tok/s |
| Prompt 2048 decode | 0.146 s | 0.146 s | 47.89-47.93 tok/s |

The prompt-2048 cell is three independent runs of one warmup and three timed
repetitions (p50 0.773 / 0.776 / 0.774 s); prompt 512 and 128 are one run each
(decode p50 0.138 s and 0.137 s respectively). The previous P5.2 tree measured
0.776-0.777 s at prompt 2048, 0.229 s at 512, 0.105 s at 128, and 0.146 s
decode.

Isolation and rejected routes:

- **Rejected:** the 4-wave half-K pipeline schedule (only waves 0-3 computing
  an eight-step QK half each, 236 VGPR, 31,028 B LDS). It passed the native
  correctness checks but regressed the long-context cells: attribution
  `prefill512_at_2048`/`prefill512_at_8192` measured 27.09-27.85 / 48.86-49.40 ms
  against the legacy 26.89 / 42.95 ms, and the isolated sweep measured 2.63 /
  3.81 ms against 2.51 / 3.57 ms. The 8-quarter QK / all-wave softmax schedule
  below replaced it.
- **Resolved during P5.3:** the first 8-quarter implementation copied each
  sparse tile descriptor into a per-thread `Tile` struct; LLVM placed the copies
  in 52 B/lane scratch and the isolated depth-2048/8192 cells measured 2.59 /
  3.63 ms against the legacy 2.52 / 3.54 ms. Reading the union list directly
  with cursor indices removed all scratch (zero spills, 187 VGPR, 34,612 B LDS)
  and produced the final cells in the table above.
- The single-row sparse tile remains the fallback and `QSA_SINGLE_ROW` A/B
  arm; the two-row packed attention tile and wider than four-query packed tile
  remain rejected from earlier work.

## Prefill P5.4: fused per-value-head row-split gated delta-net (2026-12-19)

Next package of the P5 dense/HC/attention/GDN workstream in the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md),
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks were
not pinned; `rocm-smi --showtemp` immediately after the final wall runs
reported 59.0 °C.

Changes on this tree:

- ABI 47 adds `YUUKA_ROUTE_GDN_ROWSPLIT` (route 1) on `RECURRENT_CHUNK`. Route 0
  keeps the existing chunkwise (buf12), prepared, and split-register selection;
  route 1 runs the P5.4 fused per-value-head row-split recurrence on the
  qwen4exp fast prefill route. Unknown routes, a non-128 state, the chunk or
  prepared scratch slots, and a state offset not aligned to 8 bytes are
  rejected at plan-add time. `Options.DisablePrefillGDNRowSplit` /
  `YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` keep route 0 for A/B.
- One 256-thread block owns one value head. Its eight waves split the 128 value
  columns into sixteen columns per wave; each lane holds two adjacent value
  columns and one of four contiguous 32-row key slices, so a lane keeps 64
  state floats in registers and the shared `[key][value]` layout is read with
  `float2` pairs. A token's state walk reduces across four consecutive lanes
  with two shuffles.
- Four tokens per window are staged in LDS: waves 0..3 load and normalize q/k
  into a stride-36 padded key-slice layout, and waves 4..7 load the value and
  output-gate rows and compute decay/beta in lane 0. Three windows of global
  loads stay in flight in registers ahead of the recurrence, so the q/k norm,
  gate, and epilogue launches of the prepared route disappear. The q/k squares
  reproduce the prepared route's FMA-contracted warp tree and broadcast lane 0's
  partial per slice; the state walk keeps the prepared column, slice, and
  reduction order, and the gated RMSNorm epilogue runs per token in the
  alternating wave group after each window. The result is bit-identical to the
  prepared route.
- The row-split kernel uses 172 VGPR, 54 SGPR, 24,128 B static LDS, zero spills
  (compiler metadata). It is selected at the fast row floor on the gfx1151
  qwen4exp route; the legacy `LegacyDeltaNet` reference switch and short plans
  keep route 0, and the chunkwise WY route remains the buf12 fallback.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass.
  `hip_prefill_attention_recurrent` reports the row-split route exact against
  prepared on output, convolution scratch, convolution state, and recurrence
  state at rows 1/2/3/4/5/7/13/37/128 with 32 heads, rows 37 with 48 heads, and
  both sigmoid and SiLU gates, with repeated execution bitwise equal; the
  existing per-token, chunked, and prepared cases remain unchanged.
  `hip_plan_validation` pins ABI 47 route acceptance and the unknown-route,
  chunk/prepared-slot, 64-state, and misaligned-state rejections.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
  `hip.TestGDNRowSplitPlan` pins the Go plan route fields and rejections;
  `gpu.TestQwen4PrefillGDNRowSplit` pins the planner variant and fast-route
  admission.
- `TestRealQwen4ExpPrefillGDNRowSplitBitwise`: default and legacy arms produce
  zero differing logits and zero repeated-prefill differences at prompt 128,
  512, and 2048 and the depth-2048 512-row chunk; recorded plan routes are
  default `{1: 90}` and legacy `{0: 90}`.
- `TestRealQwen4ExpGPUPrefillFastNumerics` with
  `YUUKA_TEST_QWEN4_FAST_NUMERICS=1`: top-10 overlap 10/10 on every cell,
  identical 64-token greedy continuations, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the recorded unmet 0.999 logit-cosine range
  0.989629-0.996879 (unchanged from P5.3). The non-zero exit is solely the
  existing recorded cosine criterion.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs 1.32561e-4,
  logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and identical
  greedy continuations.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP prefill measured
  110.1-122.6 ms.

Isolated `yuuka_prefill_sweep --gdn` cells (median of three independent runs,
each itself the median of 15 samples after two warmups; diagnostic cell
timings, not release results). The chunk WY arm is the route-0 buf12 fallback
with the same convolution and carry-state passes:

| Rows | Prepared legacy (ms) | Row-split default (ms) | Chunk WY fallback (ms) | Default vs legacy |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.1357 | 0.1385 | 0.7427 | +2.06% (neutral) |
| 512 | 0.7397 | 0.5810 | 3.1079 | -21.46% |
| 2048 | 3.3301 | 2.4894 | 14.9003 | -25.25% |

2048-row attribution (`BenchmarkRealQwen4GPUAttribution`, three alternating
default/legacy pairs; event ms, medians):

| Bucket | Legacy A/B arm (ms) | Default (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `recurrent_chunk` | 87.9408 | 65.8949 | -22.0459 (-25.1%) |
| Whole prefill event sum | 778.7388 | 757.6119 | -21.1269 (-2.71%) |
| Whole prefill wall | 785.0281 | 764.0002 | -21.0279 (-2.68%) |

Legacy runs measured 88.4208 / 87.9408 / 87.2553 ms `recurrent_chunk`,
780.8941 / 778.7388 / 777.0164 ms event time, and 787.0996 / 785.0281 /
783.4105 ms wall; default runs measured 66.3360 / 65.8949 / 65.4843 ms
`recurrent_chunk`, 761.5992 / 757.6119 / 753.0012 ms event time, and 767.8769 /
764.0002 / 759.6249 ms wall. Pairwise `recurrent_chunk` deltas are -22.0848 /
-22.0459 / -21.7710 ms (median -22.0459 ms), whole-plan event deltas -19.2949 /
-21.1269 / -24.0152 ms (median -21.1269 ms), and wall deltas -19.2227 /
-21.0279 / -23.7856 ms (median -21.0279 ms). Plan op counts stay at 1617.

Long-context attribution (`YUUKA_QWEN4_PROFILE_ROWS=512`,
`YUUKA_QWEN4_PROFILE_PREFIX=2048,8192`, three alternating default/legacy pairs;
event ms, medians):

| Prefix / chunk | Bucket | Legacy (ms) | Default (ms) | Change |
| --- | --- | ---: | ---: | ---: |
| depth 2048, 512 rows | `recurrent_chunk` | 19.5515 | 16.7981 | -2.7534 (-14.1%) |
| depth 2048, 512 rows | whole event / wall | 229.6780 / 232.8803 | 227.5345 / 230.7643 | -0.93% / -0.91% |
| depth 8192, 512 rows | `recurrent_chunk` | 20.6866 | 16.7797 | -3.9069 (-18.9%) |
| depth 8192, 512 rows | whole event / wall | 251.2793 / 254.4220 | 246.5762 / 250.6063 | -1.87% / -1.50% |

Legacy depth-2048 runs measured 19.5515 / 19.7 / 19.5396 ms `recurrent_chunk`
and depth-8192 runs 20.6866 / 20.7554 / 20.5251 ms; default depth-2048 runs
measured 16.6772 / 17.0155 / 16.7981 ms and depth-8192 runs 16.7797 / 16.918 /
16.7262 ms. Pairwise `recurrent_chunk` deltas are -2.8743 / -2.6845 / -2.7415 ms
at depth 2048 (median -2.7415 ms) and -3.9069 / -3.8374 / -3.7989 ms at depth
8192 (median -3.8374 ms). Whole-plan event median pairwise deltas are -1.5102
ms and -4.4524 ms; wall median pairwise deltas are -1.5484 ms and -3.3272 ms.
Each chunk is measured after prefilling its 2048/8192-token prefix with
`Prefill(prefix, false)`.

Real wall cells (prompt 2048, chunk 2048, context 2176 unless noted):

| Cell | Default wall p50 | Default wall p95 | Throughput |
| --- | ---: | ---: | ---: |
| Prompt 2048 prefill | 0.748-0.752 s | 0.750-0.756 s | 2723.95-2738.54 tok/s |
| Prompt 512 prefill | 0.227 s | 0.229 s | 2257.76 tok/s |
| Prompt 128 prefill | 0.105 s | 0.106 s | 1224.15 tok/s |
| Prompt 2048 decode | 0.146 s | 0.146 s | 47.86-48.02 tok/s |

The prompt-2048 cell is three independent runs of one warmup and three timed
repetitions (p50 0.748 / 0.752 / 0.749 s); prompt 512 and 128 are one run each
(decode p50 0.139 s and 0.137 s respectively). The previous P5.3 tree measured
0.773-0.776 s at prompt 2048, 0.229 s at 512, 0.105 s at 128, and 0.146 s
decode.

Isolation notes:

- The production baseline before this package is the prepared split-register
  route (route 0 with the prepared span); the chunkwise WY route was already
  implemented and validated but not selected. The sweep keeps all three arms:
  at 2048 rows the WY fallback measures 14.9003 ms against 3.3301 ms prepared
  and 2.4894 ms row-split, so it stays a fallback only.
- The 128-row sweep cell is statistically neutral (+2.06% on 0.138 ms, within
  the spread); the real prompt-128 wall cell stays 0.105 s. The fast default is
  kept from the fast row floor so the route table has one recurrence selection
  rule.
- `gdnPrepared` scratch is still allocated for route-0 A/B and fallback plans;
  the route-1 kernel does not consume buf12 or buf13.

## Prefill P5.5: long-context chunk cap, QSA dense split, and large-activation dense raster (2026-12-19)

Next package of the P5 dense/HC/attention/GDN workstream in the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md),
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; `rocm-smi --showtemp` reported 60.0-61.0 °C during the final
wall, attribution, and gate runs.

Changes on this tree:

- The P5.5 row-cap evaluation kept `qwen4FastPrefillRowCap` at 2048. A single
  submission of 4096, 8192, or 14208 rows measured slower per token at both
  8192 and 32768 prompt depth (table below), so the default was not raised.
  `qwen4MaxPrefillChunk` (16384) is the wider measurement ceiling admitted
  through `Options.PrefillRowLimit`; the `yuuka` and `yuuka-server` HIP backends
  read the same override from `YUUKA_QWEN4_PREFILL_ROW_LIMIT` and reject
  non-positive or non-numeric values. `SetPrefillChunk` clamps to the ceiling
  and blocks growth that exceeds available UMA after a reserve capped at
  2 GiB or the device total; resizes advance the prefill generation so cached
  slot and tail plans are rebuilt and reused, and a denied resize leaves the
  workspace, logits buffer, and plans untouched.
- ABI 48 adds `YUUKA_ROUTE_QSA_PIPE_UNSPLIT` (route 2) on `QSA_ATTENTION`.
  Route 0 now splits a window that crosses the selection budget at the token
  budget boundary (`budget * ratio`): pre-budget rows run through the dense
  P5.3 pipeline tile and the remaining rows through the sparse packed tile when
  both sides have at least 64 rows. Both sub-launches reuse the P5.3 tiles and
  only offset the query/output/selection pointers and displacement, so the
  split output matches separate dense and sparse launches bit for bit.
  `Options.DisablePrefillQSADenseSplit` /
  `YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1` select route 2 for A/B.
- The wide F16 dense kernel chooses its block raster order in the host launch:
  submissions whose cached F16 activation is at most 24 MiB keep the P5.1
  four-channel-block group for wide outputs (and weight-fastest for narrow
  outputs), while larger activations group every channel block so each row
  tile is shared across the full output width. The change is launch order only;
  `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1` restores the pre-P5.5 rule for A/B and
  the bitwise comparison.
- Row ceilings in the row-dependent wide dense table, the FP32 router tile,
  the GDN row-pair convolution, and the packed BF16 HC GEMM were raised from
  4096/2048 to 16384 rows so the measurement ceiling reaches those routes; the
  legacy router A/B flag keeps its 1..4096 validation bound.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 30/30 pass.
  `hip_qsa_sparse_f16_exact` reports the dense split at 64/64 and 128/64 rows
  with budgets 16/32 matching separate dense and sparse launches and repeated
  launches bit for bit, in addition to the existing P5.3 dense/sparse and
  legacy cases. `hip_gemm_f16_tile_invariance` adds a 6200-row Q5_K 2048->512
  case whose 24 MiB+ activation takes the all-channel raster and matches the
  `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1` arm bit for bit. `hip_plan_validation`
  pins ABI 48 route 2 acceptance and unknown-route rejection.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
  `gpu.TestQwen4PrefillResizeAdmission` pins the incremental UMA resize budget,
  capped reserve, shrink behavior, and device-total bound;
  `gpu.TestQwen4PrefillLargeChunkAdmissionAndPlanCache` admits the 16384-row
  ceiling with its full workspace charge, verifies the oversized clamp, slot
  and tail plan reuse/invalidation, denied-resize retention, and one-row
  release; `gpu.TestQwen4PrefillQSADenseSplitPlan` pins route 0/2 wiring;
  `hip.TestQSAVariantPlan` pins QSA route 0/1/2 marshalling; and the CLI and
  server `TestQwen4PrefillRowLimitEnv` tests pin the env override parser.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs 1.32561e-4,
  logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and identical
  greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics` with
  `YUUKA_TEST_QWEN4_FAST_NUMERICS=1`: top-10 overlap 10/10 on every cell,
  identical 64-token greedy continuations, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the recorded unmet 0.999 logit-cosine range
  0.989629-0.996879 (unchanged from P5.4). The non-zero exit is solely the
  existing recorded cosine criterion.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens; MTP prefill measured
  110.1-122.6 ms.
- `TestRealQwen4ExpPrefillQSAVariantNumerics`: unchanged legacy-vs-default
  cells (top-10 9-10/10, cosine 0.996398-0.998291, equal argmax and 16-token
  greedy continuation, zero repeated differences).
- `TestRealQwen4ExpPrefillLargeChunk`: at a 4096-token prompt the 2048-row and
  4096-row chunk arms have equal argmax (3841) and equal 16-token greedy
  continuations, with cosine 0.996806 and max absolute difference 1.9239186;
  the two 4096-row repeats, the pre-P5.5 raster arm, and the route-2 unsplit
  arm all differ in zero logits. The recorded routes are route 0 on both
  chunk-2048 plans and route 0 on the chunk-4096 plan, with route 2 on the
  unsplit comparison. The cross-chunk drift is the existing F16 expert
  row-placement sensitivity (the original diagnostic measured top-10 7/10
  between chunk 2048 and chunk 4096); same-chunk repeats are bitwise equal, so
  the gate does not require cross-chunk bitwise equality.

Long-context chunk sweep (`yuuka bench`, prompt 8192 with 8 decode tokens and
context 8256, prompt 32768 with 4 decode tokens and context 32832; each arm ran
with `YUUKA_QWEN4_PREFILL_ROW_LIMIT=<chunk>`, one warmup and three timed
repetitions for prompt 8192 and one timed repetition for prompt 32768):

| Prompt tokens | Chunk | Prefill p50 (s) | Prefill p95 (s) | Prefill tok/s | Decode p50 (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 2048 | 3.261 | 3.269 | 2512.10 | 0.152 | 46.19 |
| 8192 | 4096 | 3.318 | 3.320 | 2468.71 | 0.151 | 46.21 |
| 8192 | 8192 | 3.331 | 3.332 | 2459.29 | 0.152 | 46.19 |
| 8192 | 14208 | 3.334 | 3.338 | 2457.17 | 0.152 | 46.17 |
| 32768 | 2048 | 14.008 | 14.008 | 2339.20 | 0.067 | 45.11 |
| 32768 | 4096 | 14.207 | 14.207 | 2306.52 | 0.066 | 45.23 |
| 32768 | 8192 | 14.288 | 14.288 | 2293.37 | 0.066 | 45.21 |
| 32768 | 14208 | 14.175 | 14.175 | 2311.65 | 0.066 | 45.27 |

Chunk 2048 is the fastest arm at both prompts; 14208 at prompt 8192 is a
single clamped 8192-row submission. The 8192-token chunk-2048 cell improves on
the initial 4.611 s (1776.63 tok/s) tree record through the P1-P5 changes, but
the 3000-class long-context target is not reached: chunk 2048 measures 2512.10
tok/s at 8192 and 2339.20 tok/s at 32768.

Whole-submission attribution (`BenchmarkRealQwen4GPUAttribution`,
`YUUKA_QWEN4_FAST_NUMERICS=1`, `PROFILE_ROWS=8192` and `14208`,
`-benchtime=1x`; event ms and shares of the event sum):

| Bucket | 8192 rows (ms) | Share | 14208 rows (ms) | Share |
| --- | ---: | ---: | ---: | ---: |
| `dense_gemm` | 1192.2744 | 35.60% | 2017.6996 | 33.96% |
| `qsa_attention` | 404.6400 | 12.08% | 860.8308 | 14.49% |
| `recurrent_chunk` | 243.7072 | 7.28% | 433.0241 | 7.29% |
| `moe_gate_up_f16` | 393.6557 | 11.76% | 690.7921 | 11.63% |
| `moe_down_f16` | 251.3485 | 7.51% | 421.9571 | 7.10% |
| `moe_reduce_hc_combine_q8` | 253.9018 | 7.58% | 440.0491 | 7.41% |
| `hc_up_read_mix_q8` | 174.9177 | 5.22% | 318.8162 | 5.37% |
| `hc` bucket (all other HC ops) | 165.3054 | 4.94% | 287.0150 | 4.83% |
| Whole prefill event sum | 3348.7736 | 100% | 5942.0506 | 100% |
| Whole prefill wall | 3366.7124 | | 5972.5618 | |

The 8192-row plan has 4389 operations and the 14208-row plan 7161;
`qsa_select` measured 27.4420 ms and 64.5353 ms, `cast_f16` 79.0248 ms and
133.2051 ms, and `prefill_q8_0_pair` 48.2784 ms and 78.4418 ms respectively.

Long-context prefix attribution (`YUUKA_QWEN4_PROFILE_PREFIX=8192,32768`,
`PROFILE_ROWS=2048` and `4096`, `-benchtime=1x`; each cell prefills its prefix
and then attributes one chunk; event ms):

| Cell | Wall | Event sum | `dense_gemm` | `qsa_attention` | `qsa_select` | `recurrent_chunk` | `moe_gate_up_f16` | `moe_down_f16` | `moe_reduce_hc_combine_q8` | `hc_up_read_mix_q8` | `hc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| depth 8192, 2048 rows | 878.8912 | 872.6502 | 265.7690 | 153.8050 | 11.4233 | 65.7980 | 92.5509 | 64.5513 | 64.6376 | 47.2642 | 42.0853 |
| depth 32768, 2048 rows | 928.7475 | 922.6058 | 264.2058 | 185.2334 | 34.4099 | 65.1903 | 91.3207 | 63.9237 | 64.5229 | 47.0730 | 42.0855 |
| depth 8192, 4096 rows | 1771.2582 | 1761.2224 | 570.9884 | 309.8227 | 27.0860 | 123.2680 | 179.1783 | 125.0275 | 128.8539 | 88.9123 | 82.6714 |
| depth 32768, 4096 rows | 1871.3702 | 1861.1221 | 570.7771 | 362.5617 | 73.0063 | 123.8526 | 180.3320 | 124.9600 | 128.8515 | 89.0431 | 82.4305 |

QSA dense-split A/B (`PROFILE_ROWS=8192`, three alternating default/route-2
pairs; event ms and wall, medians):

| Bucket | Unsplit route 2 (ms) | Default split (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `qsa_attention` | 414.0321 | 404.8022 | -10.4381 (-2.4%) |
| `dense_gemm` | 1186.9750 | 1185.5264 | -1.4486 (noise) |
| Whole prefill wall | 3372.9961 | 3360.4057 | -11.5869 |

Unsplit runs measured 3371.9926 / 3372.9961 / 3382.8575 ms wall and
414.0321 / 413.8609 / 417.7539 ms `qsa_attention`; split runs measured
3360.4057 / 3363.9391 / 3358.0794 ms wall and 403.5940 / 404.8022 / 404.9818 ms
`qsa_attention`. Pairwise split-minus-unsplit deltas are -11.5869 / -9.0570 /
-24.7781 ms wall (median -11.5869 ms, so split is lower) and -10.4381 /
-9.0587 / -12.7721 ms `qsa_attention` (median -10.4381 ms).

Large-activation dense-raster A/B (`PROFILE_ROWS=8192`, three alternating
default/`YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1` pairs; event ms and wall,
medians):

| Bucket | Pre-P5.5 raster (ms) | All-channel default (ms) | Change (ms) |
| --- | ---: | ---: | ---: |
| `dense_gemm` | 1469.0167 | 1189.5660 | -279.4507 (-19.0%) |
| Whole prefill wall | 3636.9529 | 3363.7371 | -273.2158 |

Pre-P5.5 runs measured 3639.7165 / 3636.9529 / 3636.3080 ms wall and
1465.5921 / 1469.4661 / 1469.0167 ms `dense_gemm`; default runs measured
3363.7371 / 3366.8747 / 3359.2727 ms wall and 1189.5660 / 1190.7892 /
1187.2621 ms `dense_gemm`. Pairwise default-minus-pre-P5.5 deltas are
-275.9794 / -270.0782 / -277.0353 ms wall (median -275.9794 ms) and -276.0261 /
-278.6769 / -281.7546 ms `dense_gemm` (median -278.6769 ms). `qsa_attention`
moved within noise (401.7338-406.0734 ms across the pairs).

Real wall cells (prompt 2048, chunk 2048, context 2176, default row cap):

| Cell | Default wall p50 | Default wall p95 | Throughput |
| --- | ---: | ---: | ---: |
| Prompt 2048 prefill | 0.745-0.750 s | 0.747-0.752 s | 2730.40-2747.53 tok/s |
| Prompt 2048 decode | 0.146 s | 0.146 s | 47.88-48.03 tok/s |

The prompt-2048 cell is three independent runs (p50 0.745 / 0.750 / 0.750 s),
compared with P5.4's 0.748-0.752 s; no regression is measured. `rocm-smi
--showtemp` reported 60.0 °C after the prompt-2048 runs and 61.0 °C after the
long-context sweeps.

Isolation and rejected routes:

- **Rejected:** splitting the dense F16 projection by 2048 rows (a temporary
  `YUUKA_QWEN4_DENSE_ROW_BLOCK=2048` arm) measured 8192-row `dense_gemm`
  1181 -> 1345 ms and wall 3335 -> 3518 ms; it was reverted and is not in the
  tree.
- **Rejected:** raising the default prefill row cap above 2048; every larger
  chunk measured slower per token in the sweep table above, so the production
  cap and its 2048-row gates stay unchanged.
- The QSA dense split requires both sub-windows to have at least 64 rows; a
  prompt-2048 chunk (dense only), a depth-2048 512-row chunk (sparse only,
  `dense_rows == 0`), and shorter plans keep the P5.3 paths. That is why the
  P5.3/P5.4 gates and the tier-1/top-10/greedy/PPL cells are unchanged.
- `qwen4DenseVariant` still has only the default and legacy routes; the
  large-activation raster is a host-side launch-order decision in the wide
  dense kernel guarded by `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1`, not a Go plan
  route.

## Prefill P5.6: shared-expert side-stream overlap (2026-12-19)

Next package of the P5 dense/HC/attention/GDN workstream in the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md),
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; `rocm-smi --showtemp` reported 53.0 °C after the prompt-2048
wall pairs and 60.0-61.0 °C during the long-context and attribution runs.

Changes on this tree:

- ABI 49 adds optional side-stream plan ranges. `yuuka_plan_add_parallel(plan,
  begin, end, join)` registers ordered, non-overlapping `[begin, end)` ranges
  that execute on a caller-owned side stream between plan-owned per-range fork
  and join events; the main stream waits for the join event before operation
  `join`. Ranges and the join operation must not be tail operations, join must
  index an existing plan operation, and both streams must belong to the plan's
  device. `yuuka_plan_execute_parallel`,
  `yuuka_plan_execute_profiled_parallel`, and `yuuka_graph_create_parallel`
  execute or capture the parallel schedule; the existing
  `yuuka_plan_execute`, `yuuka_plan_execute_profiled`, and
  `yuuka_graph_create` entries keep executing/capturing every operation
  serially in plan order as a bit-identical fallback. No Go pointers or buffer
  lifetimes change: the plan owns only its internal events and the model owns
  the streams. Profiled parallel execution records each operation on its own
  stream and synchronizes both streams before returning.
- The Go wrapper adds `Plan.AddParallel`, `Plan.ParallelRanges`,
  `Plan.HasParallel`, `Plan.ExecuteParallel`, `Plan.ExecuteProfiledParallel`,
  and `Plan.CaptureGraphParallel`; the native `hip_plan_parallel` test and
  `hip.TestPlanParallelSchedule` pin two ranges plus a tail, serial/parallel
  bitwise equality, profiled plan order, serial and parallel graph
  capture/replay, rejection of empty/inverted/overlapping/out-of-range/tail
  ranges, and null, shared, or mismatched streams.
- The qwen4exp fast gfx1151 route overlaps each layer's Q8_0 shared-expert
  gate/up pair and down projection with the routed experts. The planner hoists
  the `QUANT_Q8_1` of subIn onto the main stream before the range so routed MMQ
  plans can still reuse that staging without a cross-stream write hazard, marks
  the gate/up and down operations as the side range, and uses the fused
  reduce/combine operation (or the split reduce-shared-add when the fused path
  is not selected) as the join point. The shared range writes only
  sharedQ8/sharedDS/sharedOut, disjoint from the routed xF16/moe buffers; the
  plan operation sequence is identical to the serial arm.
  `Options.DisablePrefillSharedExpertOverlap` and
  `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` (read by the CLI and server HIP
  backends) keep the serial schedule for A/B. Only the Q8_0 shared pair
  overlaps; F16 shared routes, split shared routes, tier-1/short plans, and
  verify rows remain serial.
- `Qwen4Model` creates a side stream on gfx1151 unless the opt-out is set,
  session prefill and profiling submissions use the parallel variants when a
  plan has ranges, failure paths and model/session release synchronize both
  streams, and decode/MTP graphs contain no side ranges so graph capture stays
  unchanged.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 31/31 pass.
  `hip_plan_parallel` runs two side ranges plus a trailing tail operation and
  requires serial and parallel execution to match bit for bit with the tail
  run and skipped, repeated parallel execution to match, profiled parallel
  timings to stay in plan order with both tail lengths, serial and parallel
  graph capture/replay to reproduce the serial values, and all range, tail,
  null/shared-stream rejections to fail; the other 30 suites are unchanged.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
  `hip.TestPlanParallelSchedule` pins the Go wrapper and rejections;
  `gpu.TestQwen4PrefillSharedOverlapEligibleAndPlan` pins Q8_0-pair eligibility
  (opt-out, missing side stream, shared-fusion opt-out, non-Q8 gate/down), the
  hoisted quantize plus `[1,3)` side range, identical serial/overlap op
  sequence, and the explicit error for a non-Q8 pair requested as overlapped;
  `cmd/yuuka.TestQwen4SharedExpertOverlapEnv` and the server counterpart pin
  the opt-out env parser.
- `TestRealQwen4ExpPrefillSharedOverlapBitwise`: at prompt 128/512/2048 the
  overlap and serial arms produce zero differing logits and repeated overlap
  prefills reproduce every logit; the plan op sequence is identical (886/924/
  1617 ops), the overlap arm registers 39 side ranges (39 full-FFN layers; the
  cropped final layer runs its FFN on one row), each range begins with
  `GEMM_SWIGLU_Q8_TILED` and ends with the shared down `GEMM`, and the serial
  arm registers zero ranges.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs 1.32561e-4,
  logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and identical
  greedy continuations.
- `TestRealQwen4ExpGPUPrefillFastNumerics` with
  `YUUKA_TEST_QWEN4_FAST_NUMERICS=1`: top-10 overlap 10/10 on every cell,
  identical 64-token greedy continuations, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the recorded unmet 0.999 logit-cosine range
  0.989629-0.996879 (unchanged from P5.5). The non-zero exit is solely the
  existing recorded cosine criterion.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens.
- `TestRealQwen4ExpPrefillQSAVariantNumerics`, the P5.1-P5.4 bitwise gates
  (`DensePrefetch`, `HCMixRetile`, `GDNRowSplit`, `W8A8`, `MoEWide`), and the
  P5.5 large-chunk gate all pass with the overlap default enabled, confirming
  the side-stream schedule leaves the existing arithmetic and gates unchanged.

Wall A/B (`yuuka bench`, chunk 2048, one warmup and three timed repetitions,
p50; default overlap vs `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1`, three
alternating pairs; contexts 512/640/2176/8256 for prompts 128/512/2048/8192):

| Prompt | Overlap p50 range (median) | Serial p50 range (median) | Median pairwise delta | Overlap tok/s | Serial tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.102-0.103 s (0.103) | 0.104-0.105 s (0.105) | -2 ms | 1244.98-1251.85 | 1222.79-1232.87 |
| 512 | 0.221-0.223 s (0.223) | 0.222-0.225 s (0.225) | -2 ms | 2293.91-2312.42 | 2274.27-2311.23 |
| 2048 | 0.734-0.740 s (0.739) | 0.739-0.741 s (0.740) | -1 ms | 2768.75-2791.37 | 2765.50-2770.97 |
| 8192 | 3.239-3.245 s (3.239) | 3.253-3.259 s (3.259) | -14 ms | 2524.72-2529.47 | 2513.67-2518.42 |

Pairwise deltas are -2/-2/-2 ms at 128, -2/-4/+1 ms at 512, -5/-1/-1 ms at
2048, and -14/-20/-14 ms at 8192. Prompt-2048 decode stays at 0.145-0.146 s
(47.99-48.20 tok/s) against the serial 0.146 s (48.00-48.11 tok/s).

Attribution A/B (`BenchmarkRealQwen4GPUAttribution`,
`YUUKA_QWEN4_FAST_NUMERICS=1`, `PROFILE_ROWS=2048` and `8192`, three
alternating default/serial pairs; event ms and wall, medians, with median
pairwise deltas):

| Bucket | 2048 serial | 2048 overlap | 2048 delta | 8192 serial | 8192 overlap | 8192 delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared gate/up (`gemm_swiglu_q8_tiled`) | 13.1837 | 18.1184 | +4.8455 | 46.4411 | 79.6133 | +33.1418 |
| Shared down (`ffn_down_shexp 512->2048 route=3`) | 7.1845 | 12.0811 | +4.8948 | 24.4966 | 45.3933 | +20.8165 |
| Routed gate/up (`moe_gate_up_f16`) | 101.7817 | 119.1460 | +17.6703 | 392.0527 | 458.4180 | +64.4374 |
| Routed down (`moe_down_f16`) | 70.6447 | 71.2011 | +0.5564 | 250.9073 | 250.5207 | -0.7226 |
| Reduce/combine (`moe_reduce_hc_combine_q8`) | 63.6640 | 63.6668 | +0.0185 | 254.1405 | 254.2168 | +0.0763 |
| Whole prefill event sum | 749.2775 | 776.4527 | +27.7866 | 3340.2231 | 3461.6601 | +121.4370 |
| Whole prefill wall | 755.3225 | 752.5765 | -1.7733 | 3358.2458 | 3355.8016 | -2.4442 |

The serial shared-expert cell is 20.3682 ms at 2048 rows (13.1837 gate/up +
7.1845 down) and 70.9377 ms at 8192 rows (46.4411 + 24.4966). Overlap expands
the shared cells to 30.1995 ms and 125.0066 ms and slows the concurrent routed
gate/up by 17.6703 ms at 2048 and 64.4374 ms at 8192 as both streams contend
for UMA bandwidth; the routed down and reduce/combine cells stay within noise.
The profiled event sum is larger than wall for the overlap arm because side
operations execute concurrently and their durations are recorded on the side
stream, so the sum double-counts overlapping wall; the whole-wall and CLI wall
cells remain authoritative. Wall pairwise deltas at 2048 are -5.4864 / -0.8088
/ -1.7733 ms and at 8192 -2.4442 / +7.0784 / -17.3713 ms, consistent with the
CLI median gains (-1 ms at 2048, -14 ms at 8192). The overlap realizes only a
small part of the serial shared-expert cell because the routed experts and
shared expert both saturate the same UMA bandwidth; the net effect is still
neutral-to-positive at every prompt cell, so the overlap is the gfx1151 fast
route default with `DisablePrefillSharedExpertOverlap` as the opt-out.

Isolation notes:

- Only the Q8_0 shared pair (fused or split shared gate/up plus down) overlaps;
  the F16 shared-output route, split shared-expert fallback, tier-1 plans, and
  small verify row blocks keep the serial schedule.
- Decode and MTP draft graphs do not contain side ranges and continue to use
  the plain graph path; `hip_plan_parallel` verifies that plans with ranges
  also capture and replay through both the serial and parallel graph entry
  points.
- No Go pointer or buffer lifetime changes are introduced: the model owns the
  side stream and prefill buffers, the plan owns per-range fork/join events,
  and session/model release synchronizes both streams before closing plans and
  streams.

## Prefill P6: wide beta/alpha pair and F16 expert reduce (2026-12-19)

Final package of the P5/P6 prefill workstream in the
[Qwen4exp prefill performance plan](../plans/qwen4exp-prefill-performance.md),
on the same checkpoint, PLE shard, host, and protocol (F16 KV, greedy, single
GPU process, one warmup and three timed repetitions, p50). Power and clocks
were not pinned; the measurements below were run in sequential single-GPU
processes with no concurrent GPU work.

Changes on this tree:

- ABI 50 adds `YUUKA_ROUTE_PREFILL_PAIR_WIDE` (route 1) on
  `PREFILL_Q8_0_PAIR`. The route-1 kernel computes 32 channels of both beta and
  alpha matrices (64 outputs) per 16-row panel with four WMMA accumulators that
  share one activation operand, keeps panel-local accumulator arrays so all
  four decoded weight operands are scheduled ahead of the WMMA group, and
  supports every dense dtype of the op when the rank is divisible by 32. Q8_0
  keeps the pinned magic decode; generic dtypes decode each weight span to F16
  once and `narrow_span_operand` bit-copies the decoded half words directly
  into the WMMA operand layout instead of route 0's FP32/half2 conversion
  round-trip. Route 0 keeps the 16-channel-per-matrix paired kernel; both routes
  preserve the K16 accumulation order and FP16 rounding and are bit-identical.
  The planner schedules the pair before the other GDN projections and selects
  route 1 for every 32-aligned rank except Q8_0 arms below 1024 rows, where
  route 0 is measured faster; `Options.DisablePrefillPairWide` /
  `YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` keep route 0 for A/B in the planner,
  attribution benchmark, real gate, and CLI/server HIP backends.
- `MOE_REDUCE_HC_COMBINE_Q8`'s F16 expert-row path now reads eight columns per
  lane per iteration with a 16-byte nontemporal vector load unpacked into two
  float4 accumulators, retaining the four-column fallback for rows without
  16-byte alignment. Each column keeps the same ascending-slot sum, gated
  shared term, residual update, and per-column arithmetic as before, so the
  native F16 expert-row cases remain byte-identical to the split sequence.
- On the gfx1151 fast route with the fused reduce active, the routed-expert
  down rows now default to F16 (`YUUKA_OP_FLAG_MOE_OUT_F16`) so the vectorized
  half-read reduce consumes them; `Options.DisablePrefillMoEOutF16` /
  `YUUKA_QWEN4_NO_MOE_OUT_F16=1` keep FP32 rows for A/B in the planner,
  attribution benchmark, real gate, and CLI/server HIP backends. The F16 rows
  are the round-to-nearest image of the FP32 rows and therefore not
  bit-identical; repeated prefill is deterministic and the fast-route numerics
  are gated separately.
- `bench/prefill-compare` replaces `-moe-out-f16` with `-no-moe-out-f16` for
  the A/B arm; the CLI and server backends read the two `YUUKA_QWEN4_NO_*`
  opt-out envs.

Correctness evidence on this tree:

- `ctest --test-dir build --output-on-failure`: 31/31 pass;
  `hip_prefill_blas_bf16` runs route-1 against route 0 and the single-matrix
  WMMA reference bit for bit for Q8_0 at 128/131/512/2048 rows and BF16/F16/
  F32/Q4_K/Q5_K/Q6_K/IQ4_XS at 128/131 rows (including partial tiles and sentinel
  rows); `hip_plan_validation` pins the ABI 50 route/rank/dtype rejections and
  acceptances; `hip_hc_correctness` passes the F16 expert-row fused cases
  against the split sequence; the other 28 suites are unchanged.
- `go build ./...`, `go build -tags hip ./...`, `go vet ./...`,
  `go vet -tags hip ./...`, `go test ./...`, `go test -race ./...`, and
  `go test -tags hip -short ./engine/gpu ./backend/hip` pass.
  `hip.TestPrefillPairVariantPlan` pins the Go variant wrapper, plan route
  marshalling, Q8_0 wide bitwise equality, and rank-16/unknown-variant
  rejections; `gpu.TestQwen4PrefillPairVariant` pins the wide selector;
  `gpu.TestQwen4PrefillMoEOutF16Option` pins the default/opt-out F16-row
  selector; `cmd/yuuka.TestQwen4PrefillPairWideEnv`,
  `TestQwen4PrefillMoEOutF16Env`, and the server counterparts pin the env
  parsers.
- `TestRealQwen4ExpPrefillPairWideBitwise`: at prompt 128/512/2048 the wide
  and route-0 arms produce zero differing logits and repeated wide prefills
  reproduce every logit; each cell records 30 wide and 30 route-0 pair ops.
- `TestRealQwen4ExpPrefillMoEOutF16Numerics`: at prompt 128/512/2048 the
  default F16-row arm differs from the FP32 opt-out in 248319/248320/248320
  logits, records 1/38/152 F16 reduce flags against 0, has zero repeated
  differences, equal argmax and 16-token greedy continuations, top-10 overlap
  10/10, 9/10, and 10/10, and cosine 0.99731315, 0.99666934, and 0.99691864
  (threshold 0.99) with max absolute differences 1.2456553, 1.6003186, and
  2.255832.
- `TestRealQwen4ExpGSQCPUPrefill`: unchanged maxima (max logit abs 1.32561e-4,
  logit relative RMS 1.06967e-5, layer relative RMS 2.323e-5) and identical
  greedy continuations.
- `TestRealQwen4MTPMatchesGreedy`: repetitive depths 2/3/adaptive and diverse
  depths 2/3/4/adaptive match plain greedy 32/32 tokens.
- `TestRealQwen4ExpGPUPrefillFastNumerics` with
  `YUUKA_TEST_QWEN4_FAST_NUMERICS=1`: top-10 overlap 10/10 on every cell,
  identical 64-token greedy continuations, teacher-forced PPL 1.852894 vs
  1.852894 (0.0000% drift), and the recorded unmet 0.999 logit-cosine range
  0.988144-0.997384. The non-zero exit is solely the existing recorded cosine
  criterion.
- The P5.1-P5.6 bitwise/numerics gates (`DensePrefetch`, `HCMixRetile`,
  `GDNRowSplit`, `QSAVariantNumerics`, `LargeChunk`, `SharedOverlap`, `W8A8`,
  `MoEWide`) all pass with both P6 defaults enabled; the QSA variant gate
  records cosine 0.994910-0.997381 with top-10 8-10/10, equal argmax and
  16-token greedy continuation, and zero repeated differences, and the
  large-chunk gate records cosine 0.998677 with equal argmax (3841) and greedy
  continuation and zero repeated/raster/split differences.

Attribution A/B (`BenchmarkRealQwen4GPUAttribution`,
`YUUKA_QWEN4_FAST_NUMERICS=1`, `PROFILE_ROWS=2048`, three alternating
default/`YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1`/`YUUKA_QWEN4_NO_MOE_OUT_F16=1`
triples; event ms and wall, medians):

| Bucket | Pair opt-out (route 0) | Default (wide pair) | Pair change | FP32-row opt-out | F16-row default | F16-row change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_q8_0_pair` | 15.7604 | 8.3411 | -7.4193 | 8.5254 | 8.3411 | -0.1843 (noise) |
| `moe_gate_up_f16` | 118.8481 | 118.5434 | -0.3047 | 119.3867 | 118.5434 | -0.8433 |
| `moe_down_f16` | 64.3592 | 64.3662 | +0.0070 | 71.3354 | 64.3662 | -6.9692 |
| `moe_reduce_hc_combine_q8` | 52.1271 | 51.8088 | -0.3183 | 63.7273 | 51.8088 | -11.9185 |
| Whole prefill wall | 736.7288 | 729.5110 | -8.9742 | 747.7002 | 729.5110 | -18.1892 |

The pair arm's three wide runs measured 8.3411 / 8.4624 / 8.2069 ms for the
30 pair ops and route-0 runs 15.7604 / 15.6818 / 15.8936 ms; pairwise
default-minus-route-0 wall deltas are -6.6549 / -8.9742 / -9.0463 ms (median
-8.9742 ms), meeting the <= 8-9 ms pair-op target. The F16-row arm's three
runs measured down 64.3662 / 64.4175 / 64.2009 ms, reduce 51.8088 / 51.7484 /
51.9486 ms, and wall 729.5110 / 730.0739 / 727.7298 ms; FP32-row runs measured
down 71.3354 / 71.4005 / 71.1855 ms, reduce 63.7273 / 63.7699 / 63.5350 ms, and
wall 747.7002 / 747.9051 / 747.0882 ms. Pairwise default-minus-FP32 wall deltas
are -17.8312 / -19.3584 / -18.1892 ms (median -18.1892 ms), above the >= 10 ms
retention threshold; the F16-row gate/up cell stays within noise.

Wall A/B (`yuuka bench`, chunk 2048, one warmup and three timed repetitions,
p50; default wide pair + F16 rows vs the two opt-outs; contexts
512/640/2176/8256 for prompts 128/512/2048/8192):

| Prompt | Default p50 (tok/s) | Pair opt-out p50 | FP32-row opt-out p50 | Default decode p50 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.103 s (1248.56) | 0.103 s | 0.103 s | 0.137 s |
| 512 | 0.216 s (2371.67) | 0.218 s | 0.220 s | 0.138 s |
| 2048 | 0.721 s (2839.09) | 0.728 s | 0.739 s | 0.146 s |
| 8192 | 3.150 s (2600.84) | 3.182 s | 3.225 s | 0.152 s |

The prompt-2048 default p50 (0.721 s, 2839.09 tok/s) is 7 ms faster than the
pair opt-out (0.728 s, 2811.75 tok/s) and 18 ms faster than the FP32-row opt-out
(0.739 s, 2770.02 tok/s); prompt 8192 improves by 32 ms and 75 ms respectively,
and prompt 128 is unchanged at the p50 resolution. Decode is unchanged at
0.137-0.152 s across all arms.

Isolation notes:

- The pair op is scheduled before the other GDN projections on the wide arm;
  the pair and the projections read the same `subIn` staging and write
  disjoint outputs, so the order is arithmetic-neutral and keeps route 0 after
  the projections.
- Route 1 requires a 32-aligned rank; Q8_0 arms below 1024 rows keep route 0
  because the 64-output grid has half the wave count there (measured faster in
  the standalone shape sweep). Other dense dtypes keep route 1 at 128-8192 rows
  in the standalone sweep.
- Only the gfx1151 fast route with the fused reduce selects F16 expert rows;
  tier-1 plans, split reduce plans, and non-fused calls stay on FP32 rows.
  F16 rows are the RNE image of the FP32 rows, so the F16-row route is not
  bit-identical to the FP32 arm; repeated prefill is exact and the numerics
  gate records the rounding.
- `hip_hc_correctness` covers the vectorized half-read path on the production
  16-byte-aligned F16 row shapes and the four-column fallback through an
  8-byte-aligned base at 64 rows; both match the split sequence bit for bit.

## Decisions and rejected routes
- **Selected (targets met):** the P6 wide beta/alpha pair (ABI 50 route 1) and
  F16 expert rows with the vectorized half-read reduce. The 64-output wide pair
  is bit-identical to route 0 at 128/512/2048 rows and repeated prefill, moves
  the 30 paired ops 15.7604 -> 8.3411 ms (range 8.21-8.46 ms, meeting the <=
  8-9 ms target) and the three-pair wall median -8.9742 ms; it is the gfx1151
  fast-route default for 32-aligned ranks except Q8_0 below 1024 rows, with
  `Options.DisablePrefillPairWide` / `YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1` as
  the A/B opt-out. The vectorized half-read reduce moves the F16-row arm down
  71.3354 -> 64.3662 ms and reduce 63.7273 -> 51.8088 ms, giving a -18.1892 ms
  three-pair wall median (above the >= 10 ms retention threshold); the
  fast-route top-10/greedy/PPL gates pass and the recorded cosine range is
  0.988-0.997, while the F16 rows are the RNE image of FP32 so the route is not
  bit-identical and is gated by `TestRealQwen4ExpPrefillMoEOutF16Numerics`.
  `Options.DisablePrefillMoEOutF16` / `YUUKA_QWEN4_NO_MOE_OUT_F16=1` restore
  FP32 rows for A/B.
- **Selected (modest, contention-limited gain):** the ABI 49 side-stream plan
  schedule and the P5.6 Q8_0 shared-expert overlap. The serial and overlap
  schedules are bit-identical at prompt 128/512/2048 and repeated prefill with
  identical plan op sequences and 39 side ranges on the overlap arm; the routed
  gate/up and shared cells slow under UMA contention (+17.67 / +9.69 ms at
  2048; +64.44 / +53.96 ms at 8192) while CLI p50 improves 2 ms at 128 and 512,
  1 ms at 2048, and 14 ms at 8192, and the prompt-2048 decode cell is
  unchanged. The overlap is the gfx1151 fast-route default with
  `Options.DisablePrefillSharedExpertOverlap` /
  `YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1` as the A/B opt-out; the plan-owned
  fork/join events and serial fallback keep graph capture and plan reuse
  compatible.
- **Selected (target evaluated):** the P5.5 long-context package (long-context
  chunk evaluation, ABI 48 QSA pre-budget dense split, and large-activation
  all-channel dense raster) kept the default prefill cap at 2048 after the
  8192/32768 attribution and chunk sweeps showed larger chunks slower per
  token, added the 16384-row measurement ceiling with incremental UMA resize
  admission and plan-cache invalidation, and moved the three-pair 8192-row
  `dense_gemm` median 1469.0167 -> 1189.5660 ms (-19.0%) and wall median
  3636.9529 -> 3363.7371 ms (-273.2158 ms) while the QSA split moved
  `qsa_attention` 414.0321 -> 404.8022 ms (-10.4381 ms) and wall
  -11.5869 ms (median pairwise deltas). Both routes are bit-identical natively
  (QSA split at 64/64 and 128/64 rows; raster at 6200 rows) and on the real
  4096-token gate (zero differing split/unsplit and raster logits; cross-chunk
  fast cosine 0.996806 with equal argmax and greedy, recording the pre-existing
  chunk-size row-placement sensitivity). Real prompt-2048 wall p50 is
  0.745-0.750 s (2730-2747 tok/s), no regression; prompt 8192 chunk 2048 is
  3.261 s (2512 tok/s) and prompt 32768 is 14.008 s (2339 tok/s), so the
  long-context 3000-class target stays open. `Options.DisablePrefillQSADenseSplit`
  / `YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1`, ABI 48 route 2, and
  `YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1` are the A/B switches.
- **Selected (target met):** the ABI 47 fused per-value-head row-split gated
  delta-net route (P5.4 of the prefill plan) moved the three-pair 2048-row
  attribution median `recurrent_chunk` 87.9408 -> 65.8949 ms (-22.0459 ms,
  -25.1%), whole-plan event 778.7388 -> 757.6119 ms (median pairwise delta
  -21.1269 ms), and wall 785.0281 -> 764.0002 ms (median pairwise delta
  -21.0279 ms), while the long-context depth-2048/8192 `recurrent_chunk`
  medians moved 19.5515 -> 16.7981 ms (-14.1%) and 20.6866 -> 16.7797 ms
  (-18.9%). Real prompt-2048 wall p50 is 0.748-0.752 s (2723.95-2738.54 tok/s),
  prompt 512 0.227 s, prompt 128 0.105 s, and decode 0.146 s. The default and
  legacy arms are bit-identical at 128/512/2048 and the depth-2048 512-row
  chunk and repeated prefill (zero differing logits, zero repeated
  differences); tier-1 top-10/greedy/PPL and the recorded cosine range are
  unchanged. `Options.DisablePrefillGDNRowSplit` /
  `YUUKA_QWEN4_NO_GDN_ROWSPLIT=1` and ABI 47 route 0 restore the prepared route
  for A/B, and the chunkwise WY route remains the buf12 fallback with its
  measured 14.9003 ms 2048-row cell in the P5.4 section above.

- **Selected (target met):** the ABI 46 software-pipelined packed QSA
  attention route (P5.3 of the prefill plan) moved the three-pair 2048-row
  attribution median `qsa_attention` 44.6832 -> 34.6010 ms (-10.0822 ms,
  -22.6%), whole-plan event 780.7316 -> 772.6357 ms (median pairwise delta
  -6.6157 ms), and wall 786.8667 -> 779.0267 ms (median pairwise delta
  -5.9144 ms), while the long-context depth-2048/8192 `qsa_attention` medians
  moved 26.7861 -> 23.9929 ms (-10.4%) and 43.5699 -> 39.8129 ms (-8.6%).
  Real prompt-2048 wall p50 is 0.773-0.776 s (2640.57-2648.03 tok/s), prompt
  512 0.229 s, prompt 128 0.105 s, and decode 0.146 s. The default and legacy
  fast-route logits keep top-10 9-10/10, equal argmax and 16-token greedy
  continuation, cosine 0.9964-0.9983, and bit-identical repeated prefill; the
  tier-1 fast gate keeps top-10 10/10, greedy equality, PPL 1.852894 with
  0.0000% drift, and the recorded cosine range 0.989629-0.996879.
  `Options.DisablePrefillQSAPipeline` / `YUUKA_QWEN4_NO_QSA_PIPELINE=1` and ABI
  46 `YUUKA_ROUTE_QSA_LEGACY` restore the legacy dense WMMA route and
  four-query sparse tile for A/B. The rejected 4-wave half-K schedule and the
  resolved per-thread descriptor scratch are recorded in the P5.3 section
  above.

- **Selected (target met):** the ABI 45 staged vectorized HC up/read-mix
  epilogue with folded scaled-SiLU input mode (P5.2 of the prefill plan) moved
  the three-pair 2048-row attribution median `hc_up_read_mix_q8`
  69.32 -> 44.80 ms (-24.53 ms, -35.4%), whole-plan event 799.23 -> 781.02 ms
  (median pairwise delta -15.93 ms), and wall 805.43 -> 787.03 ms (-16.50 ms
  median pairwise delta), with real prompt-2048 wall p50 0.776-0.777 s
  (2635.12-2650.99 tok/s), prompt 512 0.229 s, prompt 128 0.105 s, and decode
  0.146 s. The default and legacy routes are bit-identical at 128/512/2048 rows
  and repeated prefill; `Options.DisablePrefillHCMixRetile` /
  `YUUKA_QWEN4_NO_HC_MIX_RETILE=1` restore the legacy lane-shuffle epilogue and
  standalone scaled-SiLU pass for A/B. The rejected wider 512-thread tiles,
  weight-major launch order, weight prefetch, and magic Q8_0 decode are
  recorded in the P5.2 section above.
- **Selected:** the ABI 44 register-prefetched wide F16 dense kernel with
  adaptive four-channel-block raster order for outputs of at least 16 channel
  blocks (P5.1 of the prefill plan) moved the three-pair 2048-row attribution
  median `dense_gemm` 308.83 -> 258.33 ms (-50.50 ms, -16.4%), whole-plan
  event 844.71 -> 796.76 ms (median pairwise delta -46.57 ms), and wall
  850.97 -> 802.73 ms (-47.33 ms median pairwise delta), with real
  prompt-2048 wall p50 0.797-0.799 s (2562.92-2569.45 tok/s), prompt 512
  0.234 s, and prompt 128 0.107 s. The default and legacy routes are
  bit-identical at 128/512/2048 rows and repeated prefill;
  `Options.DisablePrefillDensePrefetch` / `YUUKA_QWEN4_NO_DENSE_PREFETCH=1`
  restore the legacy route for A/B. The rejected 256x256 StepK32 tile,
  transpose epilogue, register-resident half-weight prototype, and non-adaptive
  raster groups are recorded in the P5.1 section above.
- **Selected (targets partially met):** the ABI 43 wide 512-thread F16
  routed-expert tile with one-stage activation/weight prefetch, LDS IQ
  codebook/sign tables, 16-value signed IQ decode, and hoisted block scales
  (P4 of the prefill plan) moved the alternating 2048-row attribution median
  gate/up 125.82 -> 100.65 ms (-24.50 ms median pairwise delta), down
  78.97 -> 70.34 ms (-8.54 ms), whole-plan event 886.43 -> 853.92 ms
  (-31.95 ms), and wall 893.05 -> 859.84 ms (-31.82 ms), with real
  prompt-2048 wall p50 0.848-0.849 s (2413-2416 tok/s), 512 0.239 s, and
  128 0.110 s. The gate/up <=110 ms target is met and down <=60 ms is not;
  the output/activation-bound down explanation and rejected 1024-thread,
  direct-epilogue, forced launch-bounds, and shuffle-sharing variants are
  recorded in the P4 section above. `Options.DisableMoEF16Wide` /
  `YUUKA_QWEN4_NO_MOE_F16_WIDE=1` restore the narrow arm for A/B; real
  128/512/2048 fast logits and repeated prefill are bit-identical.
- **Selected (targets partially met):** the ABI 42 W8A8 blocked Q8_0 WMMA
  kernel and tiled Q8 producers (P3 of the prefill plan) use the 576-byte tiled
  activation layout with register prefetch, swizzled weight-scale LDS slots, a
  rows-fastest HC F16 tile, a fused `hc_scaled_silu` F16 down epilogue, and a
  short-tail kernel. The tiled HC/MoE producers and W8A8 outputs are
  bit-identical to the split/P2.4 routes, and real 128/512/2048-token fast
  logits match the P2.4 A/B arm with zero differing values. The 2048-row
  alternating attribution moved the whole-plan event median 886.66 -> 873.54 ms
  (-12.35 ms median pairwise delta, -13.12 ms median-to-median), wall median
  893.55 -> 879.47 ms (-13.18 ms median pairwise delta), and plan ops 1927 ->
  1617; `hc_down` fell 42.54 -> 33.85 ms and `hc_scale_silu` 2.02 -> 0.01 ms.
  Real prompt-2048 wall p50 measured 0.874-0.876 s (2337-2343 tok/s), 0.257 s
  at 512, and 0.109 s at 128. Targets are only partially met: the HC down
  <=25 ms target is missed at 33.85 ms, and the shared-expert <=15 ms target
  is not reached. W8A8 shared-expert variants were rejected (shared down
  9.06 ms vs 6.9-7.0 ms direct/legacy; split shared block 23.1 ms vs 20.1 ms),
  so the shared Q8_0 pair keeps the legacy tiled down consumer.
  `YUUKA_QWEN4_NO_W8A8=1` and `Options.DisablePrefillW8A8` restore the P2.4
  route for A/B. Details are in the P3 section above.
- **Selected (modest gain; tiled consumer pending P3):** the ABI 41 fused
  shared-expert Q8_0 gate/up MMQ pair writes the SwiGLU product directly in
  the tiled Q8 layout (`GEMM_SWIGLU_Q8_TILED`, opcode 79) consumed by the
  tiled Q8_0 MMQ down projection, and F16 output flags write the down
  projection's F16 activation directly for wide F16 routes. The Q8 path is
  bit-identical to the split route and real 128/512/2048-token fast logits, and
  the split arm stays behind
  `YUUKA_QWEN4_NO_SHARED_EXPERT_FUSION=1`. The 2048-row shared block measured
  23.74 -> 21.91 ms (-1.83 ms; whole-plan median 901.75 -> 896.78 ms, -4.96 ms,
  pairwise event deltas -1.16/-5.19/-3.18 ms), with plan ops 2044 -> 1927. The
  tiled down consumer is +0.55 ms over the row-major direct tile; P3 later
  measured the blocked W8A8 kernel slower on this shared down shape and kept
  the legacy tiled consumer (see the P3 section). Real prompt-2048 wall p50
  stayed 0.890-0.896 s (within spread of P2.3's 0.888 s) while 512 and 128
  improved to 0.258 s and 0.113 s. Details are in the P2.4 section above.
- **Selected:** the ABI 40 fused QSA attention projection epilogues (P2.3 of the
  prefill plan): query and indexer query norm/RoPE and key/value paged KV store
  run in the wide F16 projection tile, bit-identical to the split operators,
  removing `rmsnorm_heads_batch`, `rope_batch`, and `kv_write_batch_paged` at
  2048 rows and cutting the alternating attribution median 917.73 -> 901.47 ms
  (-16.26 ms) and prompt-2048 wall p50 0.905 -> 0.888 s. The split route is
  kept behind `YUUKA_QWEN4_NO_ATTENTION_FUSION=1`. The 128-wide indexer key
  projection and block pooling remain split.
- **Landed (target unmet):** the ABI 39 `HC_WRITE_NORM_QUANT_Q8` fusion of
  `HC_WRITE_COMBINE` + `HC_NORM_QUANT_Q8` (P2.2 of the prefill plan) removes
  156 plan ops and repeats the split arithmetic bit for bit, with the split
  pair kept behind `YUUKA_QWEN4_NO_HC_COMBINE_NORM=1`. The fused op is
  37.9 ms vs the 39.5-39.9 ms split pair but the total pair (including the
  unfused call sites) and wall cells stay neutral; the 10-12 ms target is not
  met because the 512-row block loop already keeps the residual in MALL. The
  measurement and the L2-residency explanation are recorded in the P2.2
  section above.
- **Rejected:** the multi-format `HC_UP_READ_MIX_Q8` epilogue (P2.1):
  bit-identical F16/Q8 copies and logits, but the copies are evicted from the
  32 MiB MALL by the block loops and interleaved projections, and consumers
  pay +25-35 ms more cold-activation time than the removed cast/quantize
  passes save. Reverted.
- **Rejected:** the block-per-token top-k router shape (P1.3): 52.89 µs vs
  20.95 µs per 2048-row launch for the warp-per-row top-k; the current
  top-k and tie-break stay.
- **Selected:** the ordered warp-per-expert MoE scatter and the ABI 37
  16-row-padded F16 expert work-tile schedule (P1.1 of the prefill performance
  plan): `moe_route` fell 43.24 to 5.51 ms and the F16 experts 245.4 to
  200.6 ms in the 2048-row attribution, with prompt-2048 prefill at 0.910 s
  (2250.51 tok/s) and bit-identical repeated/legacy logits. The unpadded F16
  route and the legacy scatter remain reachable for A/B and exactness tests.
- **Selected:** the ABI 38 wide 104x256 FP32 router tile with register
  prefetch, selected from 256 rows (P1.2 of the prefill performance plan):
  the 2048-row attribution router median fell from 27.42 ms (legacy A/B arm) to
  18.14 ms (-33.8%), with bit-identical repeated/legacy logits and unchanged
  greedy/PPL gates. The 10-15 ms target is not met; the gap and the deferred
  BF16 split-precision option are recorded in the P1.2 section above.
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
  slower than the split MMQ pair sharing one Q8_1 tile). This remains the
  rejected WMMA form; ABI 41 adds the separate fused MMQ pair above.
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
# P5.1 wide F16 dense default/legacy/transpose sweep:
./build/yuuka_prefill_sweep --wide-f16
# P5.2 HC up/read-mix staged/legacy and input-mode sweep:
./build/yuuka_prefill_sweep --hc-mix
# P5.3 software-pipelined QSA dense/sparse legacy/default sweep:
./build/yuuka_prefill_sweep --qsa-attn
# P5.4 recurrent prepared/row-split/chunk sweep:
./build/yuuka_prefill_sweep --gdn
# P5.5 long-context chunk sweep (the env override admits chunks above the
# production 2048-row cap up to the 16384-row measurement ceiling):
for chunk in 2048 4096 8192 14208; do
  YUUKA_QWEN4_PREFILL_ROW_LIMIT=$chunk /tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" \
    --backend hip --prompt-tokens 8192 --decode-tokens 8 --warmup 1 --reps 3 \
    --chunk-size $chunk --ctx 8256
  YUUKA_QWEN4_PREFILL_ROW_LIMIT=$chunk /tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" \
    --backend hip --prompt-tokens 32768 --decode-tokens 4 --warmup 1 --reps 1 \
    --chunk-size $chunk --ctx 32832
done
# P5.6 shared-expert side-stream overlap wall A/B (compare default with the
# serial opt-out arm, alternating pairs):
for prompt_ctx in "128:512" "512:640" "2048:2176" "8192:8256"; do
  prompt=${prompt_ctx%%:*}; ctx=${prompt_ctx##*:}
  for arm in default serial; do
    opts=""; [ "$arm" = serial ] && opts="YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1"
    env $opts /tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" \
      --backend hip --prompt-tokens $prompt --decode-tokens 8 --warmup 1 --reps 3 \
      --chunk-size 2048 --ctx $ctx
  done
done
# P6 wide beta/alpha pair and F16 expert-row wall A/B (default vs the two
# opt-outs):
for prompt_ctx in "128:512" "512:640" "2048:2176" "8192:8256"; do
  prompt=${prompt_ctx%%:*}; ctx=${prompt_ctx##*:}
  for arm in default pair-route0 fp32-rows; do
    opts=""
    [ "$arm" = pair-route0 ] && opts="YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1"
    [ "$arm" = fp32-rows ] && opts="YUUKA_QWEN4_NO_MOE_OUT_F16=1"
    env $opts /tmp/yuuka-hip bench --model "$MODEL" --shard "$PLE" \
      --backend hip --prompt-tokens $prompt --decode-tokens 8 --warmup 1 --reps 3 \
      --chunk-size 2048 --ctx $ctx
  done
done
```

Attribution reproduction:

```bash
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=512 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu

# P5.1 A/B arm: add YUUKA_QWEN4_NO_DENSE_PREFETCH=1 to attribute the legacy route.
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=2048 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
# P5.2 A/B arm: add YUUKA_QWEN4_NO_HC_MIX_RETILE=1 to attribute the legacy route.
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=2048 \
YUUKA_QWEN4_NO_HC_MIX_RETILE=1 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
# P5.3 A/B arm: add YUUKA_QWEN4_NO_QSA_PIPELINE=1 to attribute the legacy route.
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=2048 \
YUUKA_QWEN4_NO_QSA_PIPELINE=1 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
# P5.3 long-context cells: prefix 2048 and 8192 with 512-row chunks.
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=512 \
YUUKA_QWEN4_PROFILE_PREFIX=2048,8192 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu

# P5.4 A/B arm: add YUUKA_QWEN4_NO_GDN_ROWSPLIT=1 to attribute the prepared route.
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=2048 \
YUUKA_QWEN4_NO_GDN_ROWSPLIT=1 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
# P5.4 long-context A/B cells (add the same env switch to the prefix command):
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=512 \
YUUKA_QWEN4_PROFILE_PREFIX=2048,8192 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu

# P5.5 whole-submission attribution at 8192 and 14208 rows:
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=8192 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=14208 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
# P5.5 long-context prefix attribution at depth 8192/32768 with 2048- and
# 4096-row chunks:
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=2048 \
YUUKA_QWEN4_PROFILE_PREFIX=8192,32768 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
YUUKA_QWEN4_FAST_NUMERICS=1 YUUKA_QWEN4_PROFILE_ROWS=4096 \
YUUKA_QWEN4_PROFILE_PREFIX=8192,32768 \
go test -tags hip,profile -run '^$' -bench BenchmarkRealQwen4GPUAttribution \
  -benchtime=1x -v ./engine/gpu
# P5.5 A/B arms at 8192 rows: add YUUKA_QWEN4_NO_QSA_DENSE_SPLIT=1 for the
# unsplit QSA route or YUUKA_QWEN4_NO_DENSE_LARGE_RASTER=1 for the four-block
# raster to the 8192-row attribution command above.
# P5.6 serial A/B arm: add YUUKA_QWEN4_NO_SHARED_EXPERT_OVERLAP=1 to the
# 2048- or 8192-row attribution command; the profiled parallel plan records
# side-range op times on the side stream, so event sums can exceed wall.
# P6 A/B arms at 2048 rows: add YUUKA_QWEN4_NO_PREFILL_PAIR_WIDE=1 for route 0
# or YUUKA_QWEN4_NO_MOE_OUT_F16=1 for FP32 expert rows to the 2048-row
# attribution command (three alternating default/pair/fp32 triples were run).

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags hip -run 'TestRealQwen4ExpPrefillLargeChunk' -v -count=1 ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags hip -run 'TestRealQwen4ExpPrefillSharedOverlapBitwise' -v -count=1 ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags hip -run 'TestRealQwen4ExpPrefillQSAVariantNumerics' -v -count=1 ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags hip -run 'TestRealQwen4ExpPrefillGDNRowSplitBitwise' -v -count=1 ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags hip -run 'TestRealQwen4ExpPrefillPairWideBitwise' -v -count=1 ./engine/gpu

YUUKA_TEST_QWEN4_MODEL="$MODEL" YUUKA_TEST_QWEN4_SHARD="$PLE" \
go test -tags hip -run 'TestRealQwen4ExpPrefillMoEOutF16Numerics' -v -count=1 ./engine/gpu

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
  0.9881-0.9974 on the current re-measurement, while top-10, greedy
  continuation, and teacher-forced PPL pass on every cell.
- The checkpoint requires the auxiliary Q8_0 PLE shard; the main file alone is
  not a complete model.
- The P3 W8A8 route is bit-identical to the P2.4 fast arm at 128/512/2048 rows,
  but its HC down and shared-expert targets remain unmet as recorded in the P3
  section; the Q8 prefill re-encode option stays off.
- The P4 wide F16 MoE route is bit-identical to the narrow tiled arm at
  128/512/2048 rows and repeated prefill; its gate/up target is met. The P6 F16
  expert rows with the vectorized half-read reduce move the 2048-row median
  down to 64.37 ms and reduce to 51.81 ms (down target <= 60 ms remains unmet),
  with a -18.19 ms wall median at 2048 rows; the F16 rows are the RNE image of
  FP32 and are gated as a non-bitwise fast-route numerics cell.
- The P5.1 wide F16 dense route is bit-identical to its legacy arm at
  128/512/2048 rows and repeated prefill; dense GEMM moved -16.4% at 2048 rows
  and prompt-2048 wall p50 is 0.797-0.799 s. The P5.2 HC up/read-mix route is
  bit-identical to its legacy arm at the same rows and repeated prefill,
  moving `hc_up_read_mix_q8` 69.32 -> 44.80 ms (-35.4%) and prompt-2048 wall
  p50 to 0.776-0.777 s. The P5.3 software-pipelined packed QSA route moved
  `qsa_attention` 44.68 -> 34.60 ms (-22.6%) at 2048 rows and improved the
  long-context depth-2048/8192 cells (-10.4% / -8.6%); its fast-route rounding
  differs from the legacy arm (top-10 9-10/10, equal argmax/greedy, cosine
  0.9964-0.9983, repeated prefill exact), while top-10/greedy/PPL and the
  recorded cosine range remain unchanged against tier 1. The P5.4 fused
  per-value-head row-split recurrent route is bit-identical to its prepared A/B
  arm at 128/512/2048 rows and repeated prefill; it moved `recurrent_chunk`
  87.94 -> 65.89 ms (-25.1%) at 2048 rows (target met), long-context
  `recurrent_chunk` medians -14.1% / -18.9% at depth 2048/8192, and prompt-2048
  wall p50 to 0.748-0.752 s (2723.95-2738.54 tok/s). The P5.5 long-context
  package kept the default prefill cap at 2048 after the chunk sweeps showed
  larger chunks slower per token, added the 16384-row measurement ceiling with
  incremental UMA resize admission and plan-cache invalidation, split
  budget-crossing QSA windows into bit-identical dense and sparse pipeline
  launches (route 2 unsplit is the A/B arm), and added the bit-identical
  all-channel large-activation dense raster (-19.0% `dense_gemm` and -273.22 ms
  wall at 8192 rows). Prompt-2048 wall stays 0.745-0.750 s (no regression), and
  prompt 8192/32768 chunk 2048 measure 3.261/14.008 s (2512.10/2339.20 tok/s),
  so the long-context 3000-class target remains open. The P5.6 side-stream
  shared-expert overlap is bit-identical to the serial plan order at 128/512/
  2048 rows and repeated prefill (39 side ranges; identical 886/924/1617-op
  sequences); UMA contention slows the routed gate/up (+17.7 ms at 2048,
  +64.4 ms at 8192) and shared cells, so the net wall gain is 1-14 ms depending
  on row count (CLI p50 0.103 vs 0.105 s at 128, 0.223 vs 0.225 s at 512,
  0.739 vs 0.740 s at 2048, 3.239 vs 3.259 s at 8192). The P6 wide pair and
  F16 expert-row reduce land on top of this tree: pair ops 15.68-15.89 ->
  8.21-8.46 ms at 2048 rows (target <= 8-9 ms met) and F16 expert rows move
  down 71.34 -> 64.37 ms, reduce 63.73 -> 51.81 ms, and wall -18.19 ms
  (median), with prompt-2048 default wall p50 0.721 s (2839.09 tok/s),
  0.216 s at 512, and 3.150 s at 8192.
- The P5.6 profiled parallel attribution records side-range operations on the
  side stream, so their event times overlap in wall time and the event sum can
  exceed the whole wall; wall and CLI p50 remain the performance metrics. Only
  the Q8_0 shared-expert pair overlaps; F16 shared routes, split shared routes,
  tier-1/short plans, and verify row blocks stay serial.
- The P5.5 chunk-size comparison shows the existing fast F16 expert route is
  chunk-size sensitive (4096-token prompt: chunk 2048 vs chunk 4096 cosine
  0.996806, equal argmax and 16-token greedy continuation; same-chunk repeats
  bitwise equal), so chunk splits are not required to match bitwise across
  chunk sizes.
