#include "../common.cuh"
#include "../quant.cuh"
#include "../yuuka_kernels.h"

// Streaming LM head for the prefill graph.
//
// The prefill graph ends with one RMSNorm row against the output matrix, which
// is the widest matrix in the model (vocab x hidden) and is read exactly once
// per prompt chunk. The operator is therefore pure weight bandwidth: the
// single-row GEMV reaches 46 GB/s on gfx1151 because it launches one small
// block per output channel and pays a block reduction per row, while the
// streaming form below keeps every lane busy on 16 bytes of packed weights per
// step and reached 226 GB/s on the same matrix.
//
// Shape: out[m][n] = sum_k W[n][k] * x[m][k] with n in [0, n_out) and m in
// [0, rows). rows is small by construction: the chunk tail needs the last row
// only, and speculative verification needs at most kMaxRows candidate rows.
// Every extra row is nearly free because the weight row is already in
// registers, so the kernel is written for the whole row block instead of one
// row at a time; sixteen rows cost 5.9 ms against 2.3 ms for one on the
// 2560 -> 248320 Q6_K matrix, where sixteen separate GEMV submissions cost
// 181 ms.
//
// Mapping, chosen so that every load instruction consumes a whole 32-byte
// sector of the four-byte lanes it reads:
//   - one wave owns four output channels and walks the K axis itself;
//   - a lane owns four consecutive K values of each of its four channels, so a
//     quantization block is covered by 32 lanes without overlap and the packed
//     reads of the 32 lanes are contiguous;
//   - the activation row block for the current 256-value K step is staged in
//     shared memory once per block, so the activation is read from L2 once per
//     block instead of once per output channel;
//   - a lane accumulates the four values of every channel for every row in
//     registers, and the final wave reduction is one shfl tree per channel.
//
// The kernel keeps no intermediate tile and therefore needs no K-quant
// dequantization buffer: decode_span4 in quant.cuh decodes the four values of a
// lane straight into registers.

namespace {

constexpr int kWarpsPerBlock = 8;
// One wave owns four output channels. Eight was measured on gfx1151 and is 28%
// slower in the decode step: the wider lane block spills the
// weight registers it has to keep live per K step, so the staging and barrier
// cost that a wider wave would amortize is smaller than the cost of the spill.
constexpr int kChansPerWarp = 4;
constexpr int kChansPerWarpDecode = kChansPerWarp;
constexpr int kThreads = 32 * kWarpsPerBlock;
constexpr int kStepK = 256;  // values staged per step, one Q4_K/Q5_K/Q6_K block
constexpr int kMaxRows = 16;  // matches the speculative verification cap

// lm_head_kernel dots KStep-wide K steps of kChansPerWarp packed weight rows
// against up to MaxRows activation rows. MaxRows is a compile-time bound
// because the accumulators must stay in registers: the single-row instantiation
// uses 69 VGPRs and the sixteen-row instantiation 127, where a runtime bound
// would index the accumulator array dynamically and spill it to scratch.
// lm_head_kernel is the streaming single-row-block matvec. res, when non-null,
// is added to every output element: that is the residual add of the sub-layer the
// projection ends, folded into the epilogue instead of taking its own launch.
template <uint32_t DType, int MaxRows, int kChans>
__global__ void lm_head_kernel(float * out, const float * x, const uint8_t * w,
                               const float * res, int64_t n_in, int64_t n_out,
                               int64_t rows, int64_t row_bytes) {
    extern __shared__ __align__(16) float xs[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t ch0 =
        (static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp) * kChans;
    // A warp whose channels are all past the output width must still reach the
    // barriers that stage the activation tile, so it skips its own work
    // instead of returning.
    const bool active = ch0 < n_out;
    const int j0 = 4 * lane;
    const int64_t steps = (n_in + kStepK - 1) / kStepK;
    // The complete 16-row tile can stage four contiguous activations per
    // lane instead of issuing one scalar load per lane for each row.
    constexpr bool kKQuant = DType == YUUKA_DTYPE_Q4_K || DType == YUUKA_DTYPE_Q5_K ||
                             DType == YUUKA_DTYPE_Q6_K;
    const bool vector_stage = kKQuant && MaxRows == kMaxRows && rows == kMaxRows &&
                              reinterpret_cast<uintptr_t>(x) % alignof(float4) == 0;
    // An inactive wave keeps a valid pointer so the guarded decode below never
    // forms one past the weight buffer.
    const uint8_t * base = active ? w + ch0 * row_bytes : w;

    float acc[kChans][MaxRows];
    #pragma unroll
    for (int c = 0; c < kChans; ++c) {
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            acc[c][m] = 0.0f;
        }
    }

    for (int64_t step = 0; step < steps; ++step) {
        if (vector_stage) {
            constexpr int kVectorsPerRow = kStepK / 4;
            auto * tile = reinterpret_cast<float4 *>(xs);
            for (int idx = threadIdx.x; idx < kMaxRows * kVectorsPerRow; idx += kThreads) {
                const int m = idx / kVectorsPerRow;
                const int k = (idx % kVectorsPerRow) * 4;
                const float * src = x + m * n_in + step * kStepK + k;
                tile[idx] = *reinterpret_cast<const float4 *>(src);
            }
        } else {
            for (int64_t m = 0; m < rows; ++m) {
                const float * src = x + m * n_in + step * kStepK;
                for (int idx = static_cast<int>(threadIdx.x); idx < kStepK;
                     idx += kThreads) {
                    xs[m * kStepK + idx] = step * kStepK + idx < n_in ? src[idx] : 0.0f;
                }
            }
        }
        __syncthreads();
        // Each step is a whole number of 128-value halves: a lane covers four
        // consecutive values in each, which is the layout decode_span4 expects.
        #pragma unroll
        for (int half = 0; half < kStepK / 128; ++half) {
            const int base_j = half * 128 + j0;
            if (step * kStepK + base_j >= n_in) {
                continue;
            }
            if (active) {
                float wv[kChans][4];
                #pragma unroll
                for (int c = 0; c < kChans; ++c) {
                    if (ch0 + c >= n_out) {
                        break;
                    }
                    decode_span4<DType>(base + c * row_bytes,
                                        step * kStepK + base_j, wv[c]);
                }
                #pragma unroll
                for (int m = 0; m < MaxRows; ++m) {
                    if (m >= rows) {
                        continue;
                    }
                    const float4 xv = *reinterpret_cast<const float4 *>(
                        xs + m * kStepK + base_j);
                    #pragma unroll
                    for (int c = 0; c < kChans; ++c) {
                        if (ch0 + c >= n_out) {
                            break;
                        }
                        acc[c][m] = fmaf(wv[c][0], xv.x, acc[c][m]);
                        acc[c][m] = fmaf(wv[c][1], xv.y, acc[c][m]);
                        acc[c][m] = fmaf(wv[c][2], xv.z, acc[c][m]);
                        acc[c][m] = fmaf(wv[c][3], xv.w, acc[c][m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }
    #pragma unroll
    for (int c = 0; c < kChans; ++c) {
        if (ch0 + c >= n_out) {
            break;
        }
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            if (m >= rows) {
                continue;
            }
            const float total = warp_reduce_sum(acc[c][m]);
            if (lane == 0) {
                const int64_t idx = m * n_out + ch0 + c;
                out[idx] = res != nullptr ? total + res[idx] : total;
            }
        }
    }
}

// lm_head_pair_kernel is the two-matrix form: one block walks the same K axis of
// both matrices and each channel range of both, so two projections that read the
// same activation row share one staging pass and one launch. The two matrices may
// differ in packed dtype and in output width, which is why the decoders are
// dispatched at run time: a block still sees one dtype per span, and the branch
// costs a few instructions per four weights. kSwiglu writes silu(a)*b of the two
// dots; otherwise both rows are written.
template <uint32_t DType, bool kSwiglu>
__global__ void lm_head_pair_kernel(float * out0, float * out1, const float * x,
                                    const uint8_t * w0, const uint8_t * w1,
                                    int64_t n_in, int64_t n_out0, int64_t n_out1,
                                    int64_t row_bytes0, int64_t row_bytes1) {
    extern __shared__ __align__(16) float xs[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t ch0 =
        (static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp) * kChansPerWarp;
    const bool active0 = ch0 < n_out0;
    const bool active1 = ch0 < n_out1;
    const int j0 = 4 * lane;
    const int64_t steps = (n_in + kStepK - 1) / kStepK;
    const uint8_t * base0 = active0 ? w0 + ch0 * row_bytes0 : w0;
    const uint8_t * base1 = active1 ? w1 + ch0 * row_bytes1 : w1;

    float acc0[kChansPerWarp];
    float acc1[kChansPerWarp];
    #pragma unroll
    for (int c = 0; c < kChansPerWarp; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }

    for (int64_t step = 0; step < steps; ++step) {
        const float * src = x + step * kStepK;
        for (int idx = static_cast<int>(threadIdx.x); idx < kStepK; idx += kThreads) {
            xs[idx] = step * kStepK + idx < n_in ? src[idx] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int half = 0; half < kStepK / 128; ++half) {
            const int base_j = half * 128 + j0;
            if (step * kStepK + base_j >= n_in) {
                continue;
            }
            const float4 xv =
                *reinterpret_cast<const float4 *>(xs + base_j);
            if (active0) {
                #pragma unroll
                for (int c = 0; c < kChansPerWarp; ++c) {
                    if (ch0 + c >= n_out0) {
                        break;
                    }
                    float wv[4];
                    decode_span4<DType>(base0 + c * row_bytes0, step * kStepK + base_j,
                                        wv);
                    acc0[c] = fmaf(wv[0], xv.x, acc0[c]);
                    acc0[c] = fmaf(wv[1], xv.y, acc0[c]);
                    acc0[c] = fmaf(wv[2], xv.z, acc0[c]);
                    acc0[c] = fmaf(wv[3], xv.w, acc0[c]);
                }
            }
            if (active1) {
                #pragma unroll
                for (int c = 0; c < kChansPerWarp; ++c) {
                    if (ch0 + c >= n_out1) {
                        break;
                    }
                    float wv[4];
                    decode_span4<DType>(base1 + c * row_bytes1, step * kStepK + base_j,
                                        wv);
                    acc1[c] = fmaf(wv[0], xv.x, acc1[c]);
                    acc1[c] = fmaf(wv[1], xv.y, acc1[c]);
                    acc1[c] = fmaf(wv[2], xv.z, acc1[c]);
                    acc1[c] = fmaf(wv[3], xv.w, acc1[c]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < kChansPerWarp; ++c) {
        // Every reduction runs for the whole wave: a shuffle inside a lane guard
        // would leave the other lanes out of it.
        const float total0 = active0 && ch0 + c < n_out0 ? warp_reduce_sum(acc0[c]) : 0.0f;
        const float total1 = active1 && ch0 + c < n_out1 ? warp_reduce_sum(acc1[c]) : 0.0f;
        if (lane != 0) {
            continue;
        }
        if (active0 && ch0 + c < n_out0) {
            out0[ch0 + c] = kSwiglu ? (total0 / (1.0f + expf(-total0))) * total1 : total0;
        }
        if (!kSwiglu && active1 && ch0 + c < n_out1) {
            out1[ch0 + c] = total1;
        }
    }
}

template <uint32_t DType, int MaxRows>
void launch_lm_head_rows(float * out, const float * x, const uint8_t * w,
                         const float * res, int64_t n_in, int64_t n_out, int64_t rows,
                         int64_t row_bytes, size_t shared, hipStream_t stream) {
    constexpr int kChans = kChansPerWarp;
    const unsigned blocks = static_cast<unsigned>(
        (n_out + kWarpsPerBlock * kChans - 1) / (kWarpsPerBlock * kChans));
    lm_head_kernel<DType, MaxRows, kChans><<<blocks, kThreads, shared, stream>>>(
        out, x, w, res, n_in, n_out, rows, row_bytes);
}

// gemv_row_multi_kernel walks one warp per output row and reuses the decoded
// weight span across kM activation rows. It keeps the gemv_row mapping: no
// shared staging, no barrier inside K, and enough blocks to cover DRAM latency.
// A verify batch of two to five rows therefore reaches the single-row weight
// bandwidth instead of the latency-bound multi-row tile.
template <uint32_t DType, int kM>
__global__ void gemv_row_multi_kernel(float * out, const float * x, const uint8_t * w,
                                      int64_t n_in, int64_t n_out, int64_t row_bytes) {
    constexpr int kRowWarps = 4;
    constexpr int kSpanValues = 16;
    constexpr int kStepValues = 32 * kSpanValues;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowWarps + warp;
    if (row >= n_out) {
        return;
    }
    const int64_t steps = (n_in + kStepValues - 1) / kStepValues;
    const uint8_t * wrow = w + row * row_bytes;
    float acc[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
        acc[m] = 0.0f;
    }
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t k = step * kStepValues + lane * kSpanValues;
        if (k >= n_in) {
            continue;
        }
        float wv[kSpanValues];
        decode_span16<DType>(wrow, k, wv);
        #pragma unroll
        for (int m = 0; m < kM; ++m) {
            float xv[kSpanValues];
            #pragma unroll
            for (int i = 0; i < kSpanValues / 4; ++i) {
                const float4 v = __ldg(reinterpret_cast<const float4 *>(x + static_cast<int64_t>(m) * n_in + k + 4 * i));
                xv[4 * i + 0] = v.x;
                xv[4 * i + 1] = v.y;
                xv[4 * i + 2] = v.z;
                xv[4 * i + 3] = v.w;
            }
            #pragma unroll
            for (int i = 0; i < kSpanValues; ++i) {
                acc[m] = fmaf(wv[i], xv[i], acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
        const float total = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            out[static_cast<int64_t>(m) * n_out + row] = total;
        }
    }
}

template <uint32_t DType, int kM>
void launch_gemv_row_multi(float * out, const float * x, const uint8_t * w,
                           int64_t n_in, int64_t n_out, int64_t row_bytes,
                           hipStream_t stream) {
    constexpr int kRowWarps = 4;
    const unsigned blocks = static_cast<unsigned>((n_out + kRowWarps - 1) / kRowWarps);
    gemv_row_multi_kernel<DType, kM><<<blocks, 32 * kRowWarps, 0, stream>>>(
        out, x, w, n_in, n_out, row_bytes);
}

// gemv_row_multi_pair_kernel is the two-matrix form of the packed-span
// multi-row matvec. Each lane decodes one span of both weight rows and reuses
// the activation values across both matrices, keeping the exact per-matrix
// accumulation and reduction order of gemv_row_multi_kernel. kSwiglu writes
// silu(out0) * out1 into out0 instead of writing both rows.
template <uint32_t DType, int kM, bool kSwiglu>
__global__ void gemv_row_multi_pair_kernel(
    float * out0, float * out1, const float * x, const uint8_t * w0,
    const uint8_t * w1, int64_t n_in, int64_t n_out0, int64_t n_out1,
    int64_t row_bytes) {
    constexpr int kRowWarps = 4;
    constexpr int kSpanValues = 16;
    constexpr int kStepValues = 32 * kSpanValues;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowWarps + warp;
    const int64_t widest = n_out0 > n_out1 ? n_out0 : n_out1;
    if (row >= widest) {
        return;
    }
    const int64_t steps = (n_in + kStepValues - 1) / kStepValues;
    float acc0[kM], acc1[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t k = step * kStepValues + lane * kSpanValues;
        if (k >= n_in) {
            continue;
        }
        float wv0[kSpanValues], wv1[kSpanValues];
        if (row < n_out0) {
            decode_span16<DType>(w0 + row * row_bytes, k, wv0);
        }
        if (row < n_out1) {
            decode_span16<DType>(w1 + row * row_bytes, k, wv1);
        }
        #pragma unroll
        for (int m = 0; m < kM; ++m) {
            float xv[kSpanValues];
            #pragma unroll
            for (int i = 0; i < kSpanValues / 4; ++i) {
                const float4 v = __ldg(reinterpret_cast<const float4 *>(
                    x + static_cast<int64_t>(m) * n_in + k + 4 * i));
                xv[4 * i + 0] = v.x;
                xv[4 * i + 1] = v.y;
                xv[4 * i + 2] = v.z;
                xv[4 * i + 3] = v.w;
            }
            if (row < n_out0) {
                #pragma unroll
                for (int i = 0; i < kSpanValues; ++i) {
                    acc0[m] = fmaf(wv0[i], xv[i], acc0[m]);
                }
            }
            if (row < n_out1) {
                #pragma unroll
                for (int i = 0; i < kSpanValues; ++i) {
                    acc1[m] = fmaf(wv1[i], xv[i], acc1[m]);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
        const float total0 = warp_reduce_sum(acc0[m]);
        const float total1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
            if (row < n_out0) {
                out0[static_cast<int64_t>(m) * n_out0 + row] =
                    kSwiglu ? (total0 / (1.0f + expf(-total0))) * total1 : total0;
            }
            if (!kSwiglu && row < n_out1) {
                out1[static_cast<int64_t>(m) * n_out1 + row] = total1;
            }
        }
    }
}

template <uint32_t DType, int kM>
void launch_gemv_row_multi_pair_rows(float * out0, float * out1, const float * x,
                                     const uint8_t * w0, const uint8_t * w1,
                                     int64_t n_in, int64_t n_out0, int64_t n_out1,
                                     int64_t row_bytes, bool swiglu,
                                     hipStream_t stream) {
    constexpr int kRowWarps = 4;
    const int64_t widest = n_out0 > n_out1 ? n_out0 : n_out1;
    const unsigned blocks = static_cast<unsigned>((widest + kRowWarps - 1) / kRowWarps);
    if (swiglu) {
        gemv_row_multi_pair_kernel<DType, kM, true><<<blocks, 32 * kRowWarps, 0, stream>>>(
            out0, out1, x, w0, w1, n_in, n_out0, n_out1, row_bytes);
    } else {
        gemv_row_multi_pair_kernel<DType, kM, false><<<blocks, 32 * kRowWarps, 0, stream>>>(
            out0, out1, x, w0, w1, n_in, n_out0, n_out1, row_bytes);
    }
}

template <uint32_t DType>
void launch_gemv_row_multi_pair_dtype(float * out0, float * out1, const float * x,
                                      const uint8_t * w0, const uint8_t * w1,
                                      int64_t n_in, int64_t n_out0, int64_t n_out1,
                                      int64_t row_bytes, int rows, bool swiglu,
                                      hipStream_t stream) {
    switch (rows) {
        case 2:
            launch_gemv_row_multi_pair_rows<DType, 2>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes,
                                                      swiglu, stream);
            break;
        case 3:
            launch_gemv_row_multi_pair_rows<DType, 3>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes,
                                                      swiglu, stream);
            break;
        case 4:
            launch_gemv_row_multi_pair_rows<DType, 4>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes,
                                                      swiglu, stream);
            break;
        case 5:
            launch_gemv_row_multi_pair_rows<DType, 5>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes,
                                                      swiglu, stream);
            break;
        default:
            break;
    }
}

// lm_head_pair_rows_kernel is the two-matrix counterpart of lm_head_kernel's
// multi-row streaming tile. It keeps the same shared activation staging, K-half
// mapping, per-channel accumulation order, and warp reduction as the separate
// single-matrix submission, while two channels per warp leave the two matrices'
// accumulators within the single-matrix register budget. The result is bitwise
// equal to two AddLMHeadAt submissions over the same row block.
template <uint32_t DType, int MaxRows, bool kSwiglu>
__global__ void lm_head_pair_rows_kernel(
    float * out0, float * out1, const float * x, const uint8_t * w0,
    const uint8_t * w1, int64_t n_in, int64_t n_out0, int64_t n_out1,
    int64_t rows, int64_t row_bytes) {
    extern __shared__ __align__(16) float xs[];
    constexpr int kPairChans = 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t ch0 =
        (static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp) * kPairChans;
    const bool active0 = ch0 < n_out0;
    const bool active1 = ch0 < n_out1;
    const int j0 = 4 * lane;
    const int64_t steps = (n_in + kStepK - 1) / kStepK;
    const uint8_t * base0 = active0 ? w0 + ch0 * row_bytes : w0;
    const uint8_t * base1 = active1 ? w1 + ch0 * row_bytes : w1;

    float acc0[kPairChans][MaxRows];
    float acc1[kPairChans][MaxRows];
    #pragma unroll
    for (int c = 0; c < kPairChans; ++c) {
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            acc0[c][m] = 0.0f;
            acc1[c][m] = 0.0f;
        }
    }

    for (int64_t step = 0; step < steps; ++step) {
        for (int64_t m = 0; m < rows; ++m) {
            const float * src = x + m * n_in + step * kStepK;
            for (int idx = static_cast<int>(threadIdx.x); idx < kStepK;
                 idx += kThreads) {
                xs[m * kStepK + idx] = step * kStepK + idx < n_in ? src[idx] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int half = 0; half < kStepK / 128; ++half) {
            const int base_j = half * 128 + j0;
            if (step * kStepK + base_j >= n_in) {
                continue;
            }
            float wv0[kPairChans][4];
            float wv1[kPairChans][4];
            if (active0) {
                #pragma unroll
                for (int c = 0; c < kPairChans; ++c) {
                    if (ch0 + c >= n_out0) {
                        break;
                    }
                    decode_span4<DType>(base0 + c * row_bytes,
                                        step * kStepK + base_j, wv0[c]);
                }
            }
            if (active1) {
                #pragma unroll
                for (int c = 0; c < kPairChans; ++c) {
                    if (ch0 + c >= n_out1) {
                        break;
                    }
                    decode_span4<DType>(base1 + c * row_bytes,
                                        step * kStepK + base_j, wv1[c]);
                }
            }
            #pragma unroll
            for (int m = 0; m < MaxRows; ++m) {
                if (m >= rows) {
                    continue;
                }
                const float4 xv = *reinterpret_cast<const float4 *>(
                    xs + m * kStepK + base_j);
                if (active0) {
                    #pragma unroll
                    for (int c = 0; c < kPairChans; ++c) {
                        if (ch0 + c >= n_out0) {
                            break;
                        }
                        acc0[c][m] = fmaf(wv0[c][0], xv.x, acc0[c][m]);
                        acc0[c][m] = fmaf(wv0[c][1], xv.y, acc0[c][m]);
                        acc0[c][m] = fmaf(wv0[c][2], xv.z, acc0[c][m]);
                        acc0[c][m] = fmaf(wv0[c][3], xv.w, acc0[c][m]);
                    }
                }
                if (active1) {
                    #pragma unroll
                    for (int c = 0; c < kPairChans; ++c) {
                        if (ch0 + c >= n_out1) {
                            break;
                        }
                        acc1[c][m] = fmaf(wv1[c][0], xv.x, acc1[c][m]);
                        acc1[c][m] = fmaf(wv1[c][1], xv.y, acc1[c][m]);
                        acc1[c][m] = fmaf(wv1[c][2], xv.z, acc1[c][m]);
                        acc1[c][m] = fmaf(wv1[c][3], xv.w, acc1[c][m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < kPairChans; ++c) {
        const bool ok0 = ch0 + c < n_out0;
        const bool ok1 = ch0 + c < n_out1;
        if (!ok0 && !ok1) {
            break;
        }
        #pragma unroll
        for (int m = 0; m < MaxRows; ++m) {
            if (m >= rows) {
                continue;
            }
            const float total0 = ok0 ? warp_reduce_sum(acc0[c][m]) : 0.0f;
            const float total1 = ok1 ? warp_reduce_sum(acc1[c][m]) : 0.0f;
            if (lane != 0) {
                continue;
            }
            if (ok0) {
                const int64_t idx = m * n_out0 + ch0 + c;
                out0[idx] = kSwiglu ? (total0 / (1.0f + expf(-total0))) * total1
                                    : total0;
            }
            if (!kSwiglu && ok1) {
                const int64_t idx = m * n_out1 + ch0 + c;
                out1[idx] = total1;
            }
        }
    }
}

template <uint32_t DType, bool kSwiglu>
void launch_lm_head_pair_rows_tile(float * out0, float * out1, const float * x,
                                   const uint8_t * w0, const uint8_t * w1,
                                   int64_t n_in, int64_t n_out0, int64_t n_out1,
                                   int64_t row_bytes, int64_t rows,
                                   hipStream_t stream) {
    constexpr int kPairChans = 2;
    const int64_t widest = n_out0 > n_out1 ? n_out0 : n_out1;
    const unsigned blocks = static_cast<unsigned>(
        (widest + kWarpsPerBlock * kPairChans - 1) / (kWarpsPerBlock * kPairChans));
    const size_t shared = static_cast<size_t>(rows) * kStepK * sizeof(float);
    if (rows <= 8) {
        lm_head_pair_rows_kernel<DType, 8, kSwiglu>
            <<<blocks, kThreads, shared, stream>>>(out0, out1, x, w0, w1, n_in,
                                                   n_out0, n_out1, rows, row_bytes);
    } else {
        lm_head_pair_rows_kernel<DType, kMaxRows, kSwiglu>
            <<<blocks, kThreads, shared, stream>>>(out0, out1, x, w0, w1, n_in,
                                                   n_out0, n_out1, rows, row_bytes);
    }
}

template <uint32_t DType>
void launch_lm_head_tile(float * out, const float * x, const uint8_t * w,
                         const float * res, int64_t n_in, int64_t n_out, int64_t rows,
                         int64_t row_bytes, hipStream_t stream) {
    const size_t shared = static_cast<size_t>(rows) * kStepK * sizeof(float);
    if (rows == 1) {
        constexpr int kChans = kChansPerWarpDecode;
        const unsigned blocks = static_cast<unsigned>(
            (n_out + kWarpsPerBlock * kChans - 1) / (kWarpsPerBlock * kChans));
        lm_head_kernel<DType, 1, kChans><<<blocks, kThreads, shared, stream>>>(
            out, x, w, res, n_in, n_out, rows, row_bytes);
        return;
    }
    // A small verify batch reuses each weight span across its activation rows
    // with the gemv_row mapping, which is much faster than the multi-row tile.
    // The multi-row predicate accepts every width the launcher validates, not
    // only the single-row 512-value step, so a 256-value input projection also
    // stays on the packed-span path.
    if (res == nullptr && yuuka::gemv_row_multi_available(DType, static_cast<uint64_t>(n_in))) {
        switch (rows) {
            case 2:
                launch_gemv_row_multi<DType, 2>(out, x, w, n_in, n_out, row_bytes, stream);
                return;
            case 3:
                launch_gemv_row_multi<DType, 3>(out, x, w, n_in, n_out, row_bytes, stream);
                return;
            case 4:
                launch_gemv_row_multi<DType, 4>(out, x, w, n_in, n_out, row_bytes, stream);
                return;
            case 5:
                launch_gemv_row_multi<DType, 5>(out, x, w, n_in, n_out, row_bytes, stream);
                return;
            default:
                break;
        }
    }
    // Size the register accumulator to the actual row block: the 16-row
    // instantiation uses 127 VGPRs and is far slower than a small-row one on a
    // speculative verify of two to four rows.
    if (rows <= 2) {
        launch_lm_head_rows<DType, 2>(out, x, w, res, n_in, n_out, rows, row_bytes, shared, stream);
    } else if (rows <= 4) {
        launch_lm_head_rows<DType, 4>(out, x, w, res, n_in, n_out, rows, row_bytes, shared, stream);
    } else if (rows <= 8) {
        launch_lm_head_rows<DType, 8>(out, x, w, res, n_in, n_out, rows, row_bytes, shared, stream);
    } else {
        launch_lm_head_rows<DType, kMaxRows>(out, x, w, res, n_in, n_out, rows, row_bytes, shared, stream);
    }
}

// launch_lm_head_pair runs one of the two pair forms. Both matrices are walked
// by every block, so the grid covers the wider of the two output widths.
template <uint32_t DType>
void launch_lm_head_pair_tile(float * out0, float * out1, const float * x,
                              const uint8_t * w0, const uint8_t * w1, int64_t n_in,
                              int64_t n_out0, int64_t n_out1, int64_t row_bytes,
                              bool swiglu, hipStream_t stream) {
    const int64_t widest = n_out0 > n_out1 ? n_out0 : n_out1;
    const unsigned blocks = static_cast<unsigned>(
        (widest + kWarpsPerBlock * kChansPerWarp - 1) / (kWarpsPerBlock * kChansPerWarp));
    const size_t shared = size_t(kStepK) * sizeof(float);
    if (swiglu) {
        lm_head_pair_kernel<DType, true><<<blocks, kThreads, shared, stream>>>(
            out0, out1, x, w0, w1, n_in, n_out0, n_out1, row_bytes, row_bytes);
    } else {
        lm_head_pair_kernel<DType, false><<<blocks, kThreads, shared, stream>>>(
            out0, out1, x, w0, w1, n_in, n_out0, n_out1, row_bytes, row_bytes);
    }
}

void launch_lm_head_pair(float * out0, float * out1, const float * x,
                         const uint8_t * w0, const uint8_t * w1, int64_t n_in,
                         int64_t n_out0, int64_t n_out1, int64_t row_bytes,
                         uint32_t dtype, bool swiglu, hipStream_t stream) {
    // The pair form follows the single-row dispatch: a 512-value K step takes
    // the remapped kernel and keeps the activation row shared by both matrices.
    if (yuuka::gemv_row_available(dtype, static_cast<uint64_t>(n_in))) {
        yuuka::launch_gemv_row_pair_f32out(
            out0, out1, x, w0, w1, static_cast<uint64_t>(n_in),
            static_cast<uint64_t>(n_out0), static_cast<uint64_t>(n_out1), dtype,
            swiglu ? 1 : 0, stream);
        return;
    }
    (void)row_bytes;
    switch (dtype) {
        case YUUKA_DTYPE_F32:
            launch_lm_head_pair_tile<YUUKA_DTYPE_F32>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes, swiglu,
                                                      stream);
            break;
        case YUUKA_DTYPE_F16:
            launch_lm_head_pair_tile<YUUKA_DTYPE_F16>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes, swiglu,
                                                      stream);
            break;
        case YUUKA_DTYPE_BF16:
            launch_lm_head_pair_tile<YUUKA_DTYPE_BF16>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes, swiglu,
                                                      stream);
            break;
        case YUUKA_DTYPE_IQ4_NL:
            launch_lm_head_pair_tile<YUUKA_DTYPE_IQ4_NL>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes, swiglu,
                                                      stream);
            break;
        case YUUKA_DTYPE_IQ4_XS:
            launch_lm_head_pair_tile<YUUKA_DTYPE_IQ4_XS>(out0, out1, x, w0, w1, n_in,
                                                      n_out0, n_out1, row_bytes, swiglu,
                                                      stream);
            break;
        case YUUKA_DTYPE_Q4_0:
            launch_lm_head_pair_tile<YUUKA_DTYPE_Q4_0>(out0, out1, x, w0, w1, n_in,
                                                       n_out0, n_out1, row_bytes, swiglu,
                                                       stream);
            break;
        case YUUKA_DTYPE_Q5_0:
            launch_lm_head_pair_tile<YUUKA_DTYPE_Q5_0>(out0, out1, x, w0, w1, n_in,
                                                       n_out0, n_out1, row_bytes, swiglu,
                                                       stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            launch_lm_head_pair_tile<YUUKA_DTYPE_Q8_0>(out0, out1, x, w0, w1, n_in,
                                                       n_out0, n_out1, row_bytes, swiglu,
                                                       stream);
            break;
        case YUUKA_DTYPE_Q4_K:
            launch_lm_head_pair_tile<YUUKA_DTYPE_Q4_K>(out0, out1, x, w0, w1, n_in,
                                                       n_out0, n_out1, row_bytes, swiglu,
                                                       stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            launch_lm_head_pair_tile<YUUKA_DTYPE_Q5_K>(out0, out1, x, w0, w1, n_in,
                                                       n_out0, n_out1, row_bytes, swiglu,
                                                       stream);
            break;
        case YUUKA_DTYPE_Q6_K:
            launch_lm_head_pair_tile<YUUKA_DTYPE_Q6_K>(out0, out1, x, w0, w1, n_in,
                                                       n_out0, n_out1, row_bytes, swiglu,
                                                       stream);
            break;
        default:
            break;
    }
}

} // namespace

namespace {

// dispatch_lm_head_tile selects the dtype instantiation and launches the
// streaming form, with res selecting the residual epilogue when non-null.
void dispatch_lm_head_tile(float * out, const float * x, const uint8_t * w,
                           const float * res, int64_t n_in, int64_t n_out, int64_t rows,
                           int64_t row_bytes, uint32_t dtype, hipStream_t stream) {
    // One row block on a 512-value K step takes the remapped kernel: one wave
    // per output row, wide packed spans, no K-step barrier. Other row counts and
    // K widths keep the streaming tile below.
    if (rows == 1 && yuuka::gemv_row_available(dtype, static_cast<uint64_t>(n_in))) {
        yuuka::launch_gemv_row_f32out(out, x, w, res, static_cast<uint64_t>(n_in),
                               static_cast<uint64_t>(n_out), dtype, stream);
        return;
    }
    switch (dtype) {
        case YUUKA_DTYPE_F32:
            launch_lm_head_tile<YUUKA_DTYPE_F32>(out, x, w, res, n_in, n_out, rows,
                                                 row_bytes, stream);
            break;
        case YUUKA_DTYPE_F16:
            launch_lm_head_tile<YUUKA_DTYPE_F16>(out, x, w, res, n_in, n_out, rows,
                                                 row_bytes, stream);
            break;
        case YUUKA_DTYPE_BF16:
            launch_lm_head_tile<YUUKA_DTYPE_BF16>(out, x, w, res, n_in, n_out, rows,
                                                 row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_NL:
            launch_lm_head_tile<YUUKA_DTYPE_IQ4_NL>(out, x, w, res, n_in, n_out, rows,
                                                 row_bytes, stream);
            break;
        case YUUKA_DTYPE_IQ4_XS:
            launch_lm_head_tile<YUUKA_DTYPE_IQ4_XS>(out, x, w, res, n_in, n_out, rows,
                                                 row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q4_0:
            launch_lm_head_tile<YUUKA_DTYPE_Q4_0>(out, x, w, res, n_in, n_out, rows,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_0:
            launch_lm_head_tile<YUUKA_DTYPE_Q5_0>(out, x, w, res, n_in, n_out, rows,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            launch_lm_head_tile<YUUKA_DTYPE_Q8_0>(out, x, w, res, n_in, n_out, rows,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q4_K:
            launch_lm_head_tile<YUUKA_DTYPE_Q4_K>(out, x, w, res, n_in, n_out, rows,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            launch_lm_head_tile<YUUKA_DTYPE_Q5_K>(out, x, w, res, n_in, n_out, rows,
                                                  row_bytes, stream);
            break;
        case YUUKA_DTYPE_Q6_K:
            launch_lm_head_tile<YUUKA_DTYPE_Q6_K>(out, x, w, res, n_in, n_out, rows,
                                                  row_bytes, stream);
            break;
        default:
            break;
    }
}

} // namespace

namespace yuuka {

void launch_lm_head_f32out(float * out, const float * x, const void * w,
                           uint64_t n_in, uint64_t n_out, uint64_t rows,
                           uint32_t dtype, hipStream_t stream) {
    launch_lm_head_residual_f32out(out, x, w, nullptr, n_in, n_out, rows, dtype,
                                   stream);
}

void launch_lm_head_pair_rows_f32out(float * out0, float * out1, const float * x,
                                     const void * w0, const void * w1, uint64_t n_in,
                                     uint64_t n_out0, uint64_t n_out1, uint64_t rows,
                                     uint32_t dtype, int swiglu, hipStream_t stream) {
    const bool dense_k = dtype == YUUKA_DTYPE_BF16 || dtype == YUUKA_DTYPE_IQ4_NL;
    if (n_in == 0 || n_out0 == 0 || n_out1 == 0 || rows < 2 || rows > 16 ||
        n_in % (dense_k ? 32 : kStepK) != 0 || n_in % 16 != 0) {
        return;
    }
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, n_in);
    if (row_bytes == 0) {
        return;
    }
    const auto * w0b = static_cast<const uint8_t *>(w0);
    const auto * w1b = static_cast<const uint8_t *>(w1);
    const auto in = static_cast<int64_t>(n_in);
    const auto o0 = static_cast<int64_t>(n_out0);
    const auto o1 = static_cast<int64_t>(n_out1);
    const auto rb = static_cast<int64_t>(row_bytes);
    const int m = static_cast<int>(rows);
    const bool sigmoid = swiglu != 0;
    if (rows > 5) {
        // Larger verify blocks use the multi-row streaming tile arithmetic so
        // the pair stays bitwise equal to the separate LM head submissions; the
        // weight-staged prefill contract also pins that 16-row arithmetic.
        switch (dtype) {
            case YUUKA_DTYPE_F32:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_F32, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_F32, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_F16:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_F16, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_F16, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_BF16:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_BF16, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_BF16, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_IQ4_NL:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_IQ4_NL, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_IQ4_NL, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_IQ4_XS:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_IQ4_XS, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_IQ4_XS, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_Q4_0:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q4_0, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q4_0, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_Q5_0:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q5_0, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q5_0, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_Q8_0:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q8_0, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q8_0, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_Q4_K:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q4_K, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q4_K, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            case YUUKA_DTYPE_Q5_K:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q5_K, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q5_K, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
            default:
                sigmoid ? launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q6_K, true>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream)
                        : launch_lm_head_pair_rows_tile<YUUKA_DTYPE_Q6_K, false>(
                              out0, out1, x, w0b, w1b, in, o0, o1, rb, static_cast<int64_t>(rows), stream);
                break;
        }
        return;
    }
    switch (dtype) {
        case YUUKA_DTYPE_F32:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_F32>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_F16:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_F16>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_BF16:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_BF16>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_IQ4_NL:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_IQ4_NL>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_IQ4_XS:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_IQ4_XS>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_Q4_0:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_Q4_0>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_Q5_0:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_Q5_0>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_Q8_0:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_Q8_0>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_Q4_K:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_Q4_K>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        case YUUKA_DTYPE_Q5_K:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_Q5_K>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
        default:
            launch_gemv_row_multi_pair_dtype<YUUKA_DTYPE_Q6_K>(
                out0, out1, x, w0b, w1b, in, o0, o1, rb, m, sigmoid, stream);
            break;
    }
}

void launch_lm_head_pair_f32out(float * out0, float * out1, const float * x,
                                const void * w0, const void * w1, uint64_t n_in,
                                uint64_t n_out0, uint64_t n_out1, uint32_t dtype,
                                int swiglu, hipStream_t stream) {
    if (n_in == 0 || n_out0 == 0 || n_out1 == 0 || n_in % (dtype == YUUKA_DTYPE_BF16 || dtype == YUUKA_DTYPE_IQ4_NL ? 32 : kStepK) != 0) {
        return;
    }
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, n_in);
    if (row_bytes == 0) {
        return;
    }
    launch_lm_head_pair(out0, out1, x, static_cast<const uint8_t *>(w0),
                        static_cast<const uint8_t *>(w1), static_cast<int64_t>(n_in),
                        static_cast<int64_t>(n_out0), static_cast<int64_t>(n_out1),
                        static_cast<int64_t>(row_bytes), dtype, swiglu != 0, stream);
}

void launch_lm_head_residual_f32out(float * out, const float * x, const void * w,
                                    const float * res, uint64_t n_in, uint64_t n_out,
                                    uint64_t rows, uint32_t dtype, hipStream_t stream) {
    if (n_in == 0 || n_out == 0 || rows == 0 || rows > kMaxRows ||
        n_in % (dtype == YUUKA_DTYPE_BF16 || dtype == YUUKA_DTYPE_IQ4_NL ? 32 : kStepK) != 0) {
        return;
    }
    const uint64_t row_bytes = yuuka_packed_row_bytes(dtype, n_in);
    if (row_bytes == 0) {
        return;
    }
    const auto * weights = static_cast<const uint8_t *>(w);
    const auto in = static_cast<int64_t>(n_in);
    const auto on = static_cast<int64_t>(n_out);
    const auto m = static_cast<int64_t>(rows);
    const auto rb = static_cast<int64_t>(row_bytes);
    dispatch_lm_head_tile(out, x, weights, res, in, on, m, rb, dtype, stream);
}

} // namespace yuuka
