#include "../common.cuh"
#include "../yuuka_kernels.h"

// Row-split gated delta-net prefill for the 128-wide recurrent state.
//
// One block owns one value head. The block's eight waves split the 128 value
// columns into sixteen columns per wave: each lane owns two adjacent value
// columns and one of four contiguous 32-row key slices of those columns, so a
// lane keeps 64 state values in registers and a token's state walk reduces
// across four consecutive lanes with two shuffles. This is the transpose of the
// common per-head row-split geometry for the state layout yuuka shares with
// decode ([key][value]).
//
// The q/k L2 normalizations, gate activations, and gated RMSNorm epilogue are
// fused into the same launch. Four tokens pass through four LDS slots per
// window; waves 0..3 load and normalize q/k for one token each and waves 4..7
// load the value and output-gate rows for one token each. Three windows of
// loads stay in flight in registers, and every token's arithmetic keeps the
// operation order of the prepared split-register path so the two routes agree
// bit for bit.
namespace {

constexpr int kRowSplitState = 128;
constexpr int kRowSplitLanes = 4;
constexpr int kRowSplitPartRows = kRowSplitState / kRowSplitLanes;
constexpr int kRowSplitThreads = 256;
constexpr int kRowSplitWaves = kRowSplitThreads / 32;
constexpr int kRowSplitWindow = 4;
constexpr int kRowSplitPrefetch = 3;
constexpr int kRowSplitPartStride = 36;  // padded 32-key lane slice, 4-bank skew

__device__ __forceinline__ void rowsplit_lds_sync() {
#if defined(__gfx1151__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
#else
    __syncthreads();
#endif
}

struct RowSplitWindow {
    float x0[4];
    float x1[4];
    float g0;
    float g1;
};

// Explicit arithmetic keeps the reduction and scale order of the prepared
// split-register path; without the round-to-nearest intrinsics the compiler
// may contract or combine the eight parallel warp reductions differently and
// change the last bit of a group's norm scale.
__device__ __forceinline__ float rowsplit_square_sum(float x) {
    constexpr unsigned long long kMask = 0xffffffffffffffffull;
    const float square = __fmul_rn(x, x);
    const float partner = __shfl_xor_sync(kMask, square, 16);
    float value = __fmaf_rn(x, x, partner);
    value = __fadd_rn(value, __shfl_xor_sync(kMask, value, 8));
    value = __fadd_rn(value, __shfl_xor_sync(kMask, value, 4));
    value = __fadd_rn(value, __shfl_xor_sync(kMask, value, 2));
    value = __fadd_rn(value, __shfl_xor_sync(kMask, value, 1));
    return value;
}

__global__ void gdn_rowsplit_f32_kernel(
        float * rec, const float * conv, const float * z,
        const float * alpha, const float * beta, const float * dt,
        const float * a, const float * norm, float * out, int rows,
        int groups, int heads, int state, int conv_dim, int inner, float eps,
        float q_scale, uint32_t mode) {
    static_assert(kRowSplitWaves * 16 == kRowSplitState,
                  "eight waves must cover the 128 value columns");
    static_assert(kRowSplitPrefetch == 3,
                  "the three-slot pending window ring uses three ahead");

    __shared__ float s_q[2][kRowSplitWindow][kRowSplitLanes * kRowSplitPartStride];
    __shared__ float s_k[2][kRowSplitWindow][kRowSplitLanes * kRowSplitPartStride];
    __shared__ float s_v[2][kRowSplitWindow][kRowSplitState];
    __shared__ float s_z[3][kRowSplitWindow][kRowSplitState];
    __shared__ float s_o[2][kRowSplitWindow][kRowSplitState];
    __shared__ float s_misc[2][kRowSplitWindow][2];
    __shared__ float s_norm[kRowSplitState];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int part = lane & 3;
    const int pair_in_wave = lane >> 2;
    const int head = blockIdx.x;
    const int kh = head % groups;
    const int key_dim = groups * kRowSplitState;
    const int pair = wave * 8 + pair_in_wave;
    const int col0 = pair * 2;
    const int col1 = col0 + 1;
    const int last = rows - 1;
    const int n_windows = (rows + kRowSplitWindow - 1) / kRowSplitWindow;

    if (tid < kRowSplitState) {
        s_norm[tid] = norm[tid];
    }

    float * matrix = rec + static_cast<int64_t>(head) * kRowSplitState * kRowSplitState;
    float s0[kRowSplitPartRows];
    float s1[kRowSplitPartRows];
    #pragma unroll
    for (int j = 0; j < kRowSplitPartRows; ++j) {
        const int row = part * kRowSplitPartRows + j;
        const float2 value =
            *reinterpret_cast<const float2 *>(matrix + row * kRowSplitState + col0);
        s0[j] = value.x;
        s1[j] = value.y;
    }

    const auto load_window = [&](int window, RowSplitWindow & r) {
        if (window < 0) {
            return;
        }
        const int tl = wave & (kRowSplitWindow - 1);
        int t = window * kRowSplitWindow + tl;
        if (t > last) {
            t = last;
        }
        if (wave < kRowSplitWindow) {
            const float * qrow =
                conv + static_cast<int64_t>(t) * conv_dim + kh * kRowSplitState;
            const float * krow =
                conv + static_cast<int64_t>(t) * conv_dim + key_dim + kh * kRowSplitState;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                r.x0[i] = qrow[lane + 32 * i];
                r.x1[i] = krow[lane + 32 * i];
            }
            r.g0 = 0.0f;
            r.g1 = 0.0f;
        } else {
            const float * vrow =
                conv + static_cast<int64_t>(t) * conv_dim + 2 * key_dim + head * kRowSplitState;
            const float * zrow =
                z + static_cast<int64_t>(t) * inner + head * kRowSplitState;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                r.x0[i] = vrow[lane + 32 * i];
                r.x1[i] = zrow[lane + 32 * i];
            }
            r.g0 = 0.0f;
            r.g1 = 0.0f;
            if (lane == 0) {
                r.g0 = alpha[static_cast<int64_t>(t) * heads + head];
                r.g1 = beta[static_cast<int64_t>(t) * heads + head];
            }
        }
    };

    const auto commit_window = [&](const RowSplitWindow & r, int lds, int zslot) {
        if (wave < kRowSplitWindow) {
            const int tl = wave;
            float qv[4];
            float kv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = r.x0[i];
                kv[i] = r.x1[i];
            }
            float qsum[4];
            float ksum[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                // The prepared path stores lane 0's reduction partial per warp
                // and every thread reads that value; FMA contraction makes the
                // first reduction step lane-asymmetric, so broadcast lane 0.
                qsum[i] = __shfl_sync(0xffffffffffffffffull,
                                      rowsplit_square_sum(qv[i]), 0);
                ksum[i] = __shfl_sync(0xffffffffffffffffull,
                                      rowsplit_square_sum(kv[i]), 0);
            }
            float q_total = 0.0f;
            float k_total = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                q_total = __fadd_rn(q_total, qsum[i]);
                k_total = __fadd_rn(k_total, ksum[i]);
            }
            const float q_norm = rsqrtf(__fadd_rn(q_total, eps));
            const float k_norm = rsqrtf(__fadd_rn(k_total, eps));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_q[lds][tl][i * kRowSplitPartStride + lane] =
                    __fmul_rn(__fmul_rn(qv[i], q_scale), q_norm);
                s_k[lds][tl][i * kRowSplitPartStride + lane] =
                    __fmul_rn(kv[i], k_norm);
            }
        } else {
            const int tl = wave - kRowSplitWindow;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_v[lds][tl][lane + 32 * i] = r.x0[i];
                s_z[zslot][tl][lane + 32 * i] = r.x1[i];
            }
            if (lane == 0) {
                const float raw = r.g0 + dt[head];
                const float softplus = raw > 20.0f ? raw : log1pf(expf(raw));
                s_misc[lds][tl][0] = expf(softplus * a[head]);
                s_misc[lds][tl][1] = 1.0f / (1.0f + expf(-r.g1));
            }
        }
    };

    const auto process_window = [&](int w, int k, RowSplitWindow & cur,
                                    const RowSplitWindow & next) {
        if (w >= n_windows) {
            return;
        }
        const int lds = w & 1;
        const int zslot = k;
        load_window(w + kRowSplitPrefetch, cur);
        const int t_end = min(kRowSplitWindow, rows - w * kRowSplitWindow);
        for (int tl = 0; tl < t_end; ++tl) {
            const float decay = s_misc[lds][tl][0];
            const float beta_gate = s_misc[lds][tl][1];
            const float * kpart = &s_k[lds][tl][part * kRowSplitPartStride];
            const float * qpart = &s_q[lds][tl][part * kRowSplitPartStride];
            const float value0 = s_v[lds][tl][col0];
            const float value1 = s_v[lds][tl][col1];
            float sk0 = 0.0f;
            float sk1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < kRowSplitPartRows; ++j) {
                const float kj = kpart[j];
                s0[j] *= decay;
                sk0 = fmaf(s0[j], kj, sk0);
                s1[j] *= decay;
                sk1 = fmaf(s1[j], kj, sk1);
            }
            sk0 += __shfl_xor_sync(0xffffffffffffffffull, sk0, 1);
            sk0 += __shfl_xor_sync(0xffffffffffffffffull, sk0, 2);
            sk1 += __shfl_xor_sync(0xffffffffffffffffull, sk1, 1);
            sk1 += __shfl_xor_sync(0xffffffffffffffffull, sk1, 2);
            const float delta0 = (value0 - sk0) * beta_gate;
            const float delta1 = (value1 - sk1) * beta_gate;
            float res0 = 0.0f;
            float res1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < kRowSplitPartRows; ++j) {
                const float kj = kpart[j];
                const float qj = qpart[j];
                s0[j] = fmaf(kj, delta0, s0[j]);
                res0 = fmaf(s0[j], qj, res0);
                s1[j] = fmaf(kj, delta1, s1[j]);
                res1 = fmaf(s1[j], qj, res1);
            }
            res0 += __shfl_xor_sync(0xffffffffffffffffull, res0, 1);
            res0 += __shfl_xor_sync(0xffffffffffffffffull, res0, 2);
            res1 += __shfl_xor_sync(0xffffffffffffffffull, res1, 1);
            res1 += __shfl_xor_sync(0xffffffffffffffffull, res1, 2);
            if (part == 0) {
                s_o[lds][tl][col0] = res0;
                s_o[lds][tl][col1] = res1;
            }
        }
        if (w + 1 < n_windows) {
            commit_window(next, lds ^ 1, (k + 1) % 3);
        }
        rowsplit_lds_sync();
        if ((wave >> 2) == lds) {
            const int tl = wave & (kRowSplitWindow - 1);
            const int t = w * kRowSplitWindow + tl;
            if (t < rows) {
                const float * orow = s_o[lds][tl];
                const float * zrow = s_z[zslot][tl];
                float sum = 0.0f;
                for (int d = lane; d < state; d += 32) {
                    sum += orow[d] * orow[d];
                }
                sum = warp_reduce_sum(sum);
                const float scale = rsqrtf(sum / static_cast<float>(state) + eps);
                const int64_t base =
                    static_cast<int64_t>(t) * inner + head * kRowSplitState;
                for (int d = lane; d < state; d += 32) {
                    const float g = zrow[d];
                    out[base + d] =
                        orow[d] * (scale * s_norm[d] * gate_activation(g, mode));
                }
            }
        }
    };

    RowSplitWindow r0;
    RowSplitWindow r1;
    RowSplitWindow r2;
    load_window(0, r0);
    load_window(1, r1);
    load_window(2, r2);
    commit_window(r0, 0, 0);
    rowsplit_lds_sync();
    for (int w = 0; w < n_windows; w += kRowSplitPrefetch) {
        process_window(w, 0, r0, r1);
        process_window(w + 1, 1, r1, r2);
        process_window(w + 2, 2, r2, r0);
    }

    #pragma unroll
    for (int j = 0; j < kRowSplitPartRows; ++j) {
        const int row = part * kRowSplitPartRows + j;
        *reinterpret_cast<float2 *>(matrix + row * kRowSplitState + col0) =
            make_float2(s0[j], s1[j]);
    }
}

} // namespace

namespace yuuka {

void launch_gdn_rowsplit_f32(float * rec, const float * conv, const float * z,
                             const float * alpha, const float * beta,
                             const float * dt, const float * a,
                             const float * norm, float * out, int rows,
                             int groups, int heads, int state, int conv_dim,
                             int inner, float eps, float q_scale,
                             uint32_t mode, hipStream_t stream) {
    gdn_rowsplit_f32_kernel<<<static_cast<unsigned>(heads), kRowSplitThreads, 0, stream>>>(
        rec, conv, z, alpha, beta, dt, a, norm, out, rows, groups, heads,
        state, conv_dim, inner, eps, q_scale, mode);
}

} // namespace yuuka
