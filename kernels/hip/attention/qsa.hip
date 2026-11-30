#include "../kv.cuh"
#include "../yuuka_kernels.h"

#include <algorithm>

namespace {

constexpr int kThreads = 256;
constexpr int kWave = 32;
constexpr int kWavesPerBlock = kThreads / kWave;
constexpr int kHeadTile = 256;
constexpr int kKeyTile = 4;
constexpr int kHeadsPerBlock = 12;

using yuuka::QSAWindow;

__device__ int64_t start_position(QSAWindow window) {
    const uint32_t position = window.dynamic == nullptr
        ? window.position : static_cast<uint32_t>(window.dynamic[1]);
    return int64_t(position) + window.displacement;
}

__device__ int64_t paged_row(const int32_t * table, int logical, int page_width) {
    return int64_t(table[logical / page_width]) * page_width + logical % page_width;
}

__device__ float block_mean(const float * raw, const float * tail, int dim, int d,
                             int first, int start, int ratio) {
    float sum = 0.0f;
    for (int t = 0; t < ratio; ++t) {
        const int p = first + t;
        sum += p < start ? tail[int64_t(t) * dim + d] : raw[int64_t(p - start) * dim + d];
    }
    return sum * (1.0f / ratio);
}

__global__ void indexer_write(const float * raw, const float * weight, float * tail,
                               void * pool, const int32_t * table, int dim, int rot,
                               float eps, float rope_base, QSAWindow window) {
    const int64_t start64 = start_position(window);
    if (start64 + window.rows > window.capacity) return;
    const int start = int(start64);
    const int end = start + window.rows;
    const int block = start / window.ratio + int(blockIdx.x);
    if (block >= end / window.ratio) {
        // One-token graph replay can fill or complete a block with one launch.
        if (window.rows == 1) {
            float * dst = tail + int64_t(start % window.ratio) * dim;
            for (int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = raw[d];
        }
        return;
    }
    const int first = block * window.ratio;
    const int64_t row = paged_row(table, block, window.block_size / window.ratio);
    __shared__ float scratch[kThreads];
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float mean = block_mean(raw, tail, dim, d, first, start, window.ratio);
        sq += mean * mean;
    }
    const float inv = rsqrtf(block_reduce_sum<kThreads>(sq, scratch) / dim + eps);
    // One lane rotates both halves of its coordinate pair; each coordinate is
    // normalized once, and the rotation uses the block's first token position.
    const int half = rot / 2;
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        const float a = block_mean(raw, tail, dim, d, first, start, window.ratio) * inv * weight[d];
        const float b = block_mean(raw, tail, dim, d + half, first, start, window.ratio) *
                        inv * weight[d + half];
        const float theta = first * powf(rope_base, -2.0f * d / rot);
        float sin_theta, cos_theta;
        sincosf(theta, &sin_theta, &cos_theta);
        kv_store(pool, window.dtype, row, d, dim, a * cos_theta - b * sin_theta);
        kv_store(pool, window.dtype, row, d + half, dim, a * sin_theta + b * cos_theta);
    }
    for (int d = rot + int(threadIdx.x); d < dim; d += blockDim.x) {
        const float value = block_mean(raw, tail, dim, d, first, start, window.ratio) * inv * weight[d];
        kv_store(pool, window.dtype, row, d, dim, value);
    }
}

__global__ void indexer_tail(const float * raw, float * tail, int dim, QSAWindow window) {
    const int start = int(start_position(window));
    const int end = start + window.rows;
    const int first = max(start, end - end % window.ratio);
    const int64_t count = int64_t(end - first) * dim;
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
        const int p = first + int(i / dim);
        const int d = int(i % dim);
        tail[int64_t(p % window.ratio) * dim + d] = raw[int64_t(p - start) * dim + d];
    }
}

__global__ void indexer_scores(const float * queries, const void * pool, const int32_t * table,
                                float * scores, int heads, int dim, int budget,
                                int first_row, QSAWindow window) {
    const int64_t position = start_position(window) + first_row + blockIdx.y;
    if (position >= window.capacity) return;
    const int full = int((position + 1) / window.ratio);
    if (full <= budget) return;
    const int row = first_row + int(blockIdx.y);
    queries += int64_t(row) * heads * dim;
    scores += int64_t(blockIdx.y) * (window.capacity / window.ratio);
    const int blocks_per_page = window.block_size / window.ratio;
    // A thread owns one candidate. Preserve the reference's FP32 dot order so
    // cancellation cannot change the threshold or break an equal-score tie.
    for (int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         b < full; b += int64_t(gridDim.x) * blockDim.x) {
        const int64_t key = paged_row(table, int(b), blocks_per_page);
        float score = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const float * q = queries + int64_t(h) * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                dot = __fadd_rn(dot, __fmul_rn(q[d], kv_load(pool, window.dtype, key, d, dim)));
            }
            score += dot > 0.0f ? dot : 0.0f;
        }
        scores[b] = score;
    }
}

// Inclusive integer scan and total for one 256-thread block.
__device__ int prefix_count(int value, int * wave_counts, int & total) {
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    for (int step = 1; step < kWave; step *= 2) {
        const int prior = __shfl_up(value, step, kWave);
        if (lane >= step) value += prior;
    }
    if (lane == kWave - 1) wave_counts[wave] = value;
    __syncthreads();
    int earlier = 0;
    total = 0;
    for (int w = 0; w < kWavesPerBlock; ++w) {
        const int count = wave_counts[w];
        if (w < wave) earlier += count;
        total += count;
    }
    __syncthreads();
    return earlier + value;
}

__global__ void indexer_select(const float * scores, int32_t * selected, int budget,
                                int first_row, QSAWindow window) {
    const int64_t position = start_position(window) + first_row + blockIdx.x;
    if (position >= window.capacity) return;
    const int full = int((position + 1) / window.ratio);
    const int lane = threadIdx.x;
    selected += int64_t(first_row + blockIdx.x) * budget;
    if (full <= budget) {
        for (int64_t b = lane; b < full; b += blockDim.x) selected[b] = int(b);
        return;
    }
    scores += int64_t(blockIdx.x) * (window.capacity / window.ratio);
    __shared__ int hist[256];
    __shared__ int wave_counts[kWavesPerBlock];
    __shared__ uint32_t threshold;
    if (lane == 0) threshold = 0;
    __syncthreads();
    int rank = budget;
    uint32_t mask = 0;
    // IEEE-754 bit order agrees with numeric order for these nonnegative scores.
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[lane] = 0;
        const uint32_t prefix = threshold;
        __syncthreads();
        for (int64_t b = lane; b < full; b += kThreads) {
            const uint32_t bits = __float_as_uint(scores[b]);
            if ((bits & mask) == prefix) atomicAdd(hist + ((bits >> shift) & 255u), 1);
        }
        __syncthreads();
        if (lane == 0) {
            for (int digit = 255; digit >= 0; --digit) {
                if (rank <= hist[digit]) {
                    threshold |= uint32_t(digit) << shift;
                    break;
                }
                rank -= hist[digit];
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }

    const uint32_t cutoff = threshold;
    int greater = 0;
    for (int64_t b = lane; b < full; b += kThreads) greater += __float_as_uint(scores[b]) > cutoff;
    int total_greater;
    prefix_count(greater, wave_counts, total_greater);
    const int need_equal = budget - total_greater;
    int emitted = 0, seen_equal = 0;
    for (int64_t base = 0; base < full && emitted < budget; base += kThreads) {
        const int64_t block = base + lane;
        const uint32_t bits = block < full ? __float_as_uint(scores[block]) : 0;
        const bool equal = block < full && bits == cutoff;
        int chunk_equal;
        const int eq_rank = prefix_count(equal, wave_counts, chunk_equal);
        const bool take = block < full && (bits > cutoff || (equal && seen_equal + eq_rank <= need_equal));
        int chunk_emit;
        const int emit_rank = prefix_count(take, wave_counts, chunk_emit);
        if (take) selected[emitted + emit_rank - 1] = int(block);
        seen_equal += chunk_equal;
        emitted += chunk_emit;
    }
}

struct SparseAttention {
    int heads;
    int kv_heads;
    int dim;
    int budget;
    int head_tiles;
    int dim_tiles;
    int waves;
    float scale;
};

__global__ void attention(const float * q_gated, const void * keys, const void * values,
                           float * out, const int32_t * table, const int32_t * selected,
                           float * partial, SparseAttention shape, QSAWindow window) {
    const int dim = shape.dim;
    const int64_t group_index = int64_t(blockIdx.x) / shape.dim_tiles;
    const int group = shape.heads / shape.kv_heads;
    const int row = int(group_index / shape.head_tiles / shape.kv_heads);
    const int64_t position = start_position(window) + row;
    if (position >= window.capacity) return;
    const int kv_head = int((group_index / shape.head_tiles) % shape.kv_heads);
    const int head0 = int(group_index % shape.head_tiles) * shape.waves;
    const int warp = threadIdx.x / kWave;
    const int lane = threadIdx.x % kWave;
    const int64_t head = int64_t(kv_head) * group + head0 + warp;
    const bool active = head0 + warp < group;
    const int d_out = int(blockIdx.x % shape.dim_tiles) * kHeadTile;
    const int64_t head_row = int64_t(row) * shape.heads + head;
    const float * q = active ? q_gated + head_row * 2 * dim : nullptr;

    const int visible = int(position + 1);
    const int full = visible / window.ratio;
    const int selected_tokens = min(full, shape.budget) * window.ratio;
    const int total = selected_tokens + visible % window.ratio;
    const int split = int(blockIdx.y);
    const int splits = int(gridDim.y);
    const int begin = int(int64_t(total) * split / splits);
    const int end = int(int64_t(total) * (split + 1) / splits);
    selected += int64_t(row) * shape.budget;
    const int64_t kv_dim = int64_t(shape.kv_heads) * dim;
    const int64_t kv_column = int64_t(kv_head) * dim;
    __shared__ float tile_k[kKeyTile][kHeadTile];
    __shared__ float tile_v[kKeyTile][kHeadTile];
    constexpr int kLaneValues = kHeadTile / kWave;
    float acc[kLaneValues] = {};
    float max_score = -INFINITY, sum_exp = 0.0f;

    for (int64_t first = begin; first < end; first += kKeyTile) {
        const int count = min(kKeyTile, int(end - first));
        float dots[kKeyTile] = {};
        // All query heads for this KV head share the staged key/value tile.
        // Additional K tiles keep the same layout when the head exceeds 256.
        for (int64_t k0 = 0; k0 < dim; k0 += kHeadTile) {
            const int width = min(kHeadTile, int(dim - k0));
            for (int i = threadIdx.x; i < count * width; i += blockDim.x) {
                const int t = i / width;
                const int d = i % width;
                const int index = int(first + t);
                const int logical = index < selected_tokens
                    ? selected[index / window.ratio] * window.ratio + index % window.ratio
                    : full * window.ratio + (index - selected_tokens);
                const int64_t physical = paged_row(table, logical, window.block_size);
                tile_k[t][d] = kv_load(keys, window.dtype, physical, kv_column + k0 + d, kv_dim);
                if (k0 == d_out) {
                    tile_v[t][d] = kv_load(values, window.dtype, physical, kv_column + k0 + d, kv_dim);
                }
            }
            __syncthreads();
            if (active) {
                for (int d = lane; d < width; d += kWave) {
                    const float query = q[k0 + d];
                    for (int t = 0; t < count; ++t) dots[t] += query * tile_k[t][d];
                }
            }
            if (k0 + kHeadTile < dim) __syncthreads();
        }
        if (active) {
            for (int t = 0; t < count; ++t) {
                const float score = warp_reduce_sum(dots[t]) * shape.scale;
                const float next_max = fmaxf(max_score, score);
                const float keep = expf(max_score - next_max);
                const float add = expf(score - next_max);
                sum_exp = keep * sum_exp + add;
                max_score = next_max;
                #pragma unroll
                for (int j = 0; j < kLaneValues; ++j) {
                    const int d = lane + j * kWave;
                    if (int64_t(d_out) + d < dim) acc[j] = keep * acc[j] + add * tile_v[t][d];
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
    float * dst = partial == nullptr ? out + head_row * dim
        : partial + (int64_t(split) * shape.heads + head) * (int64_t(dim) + 2);
    for (int j = 0; j < kLaneValues; ++j) {
        const int64_t d = int64_t(d_out) + lane + j * kWave;
        if (d < dim) {
            dst[d] = partial != nullptr ? acc[j]
                : acc[j] / sum_exp * gate_activation(q[dim + d], YUUKA_GATE_SIGMOID);
        }
    }
    if (partial != nullptr && d_out == 0 && lane == 0) {
        dst[dim] = max_score;
        dst[int64_t(dim) + 1] = sum_exp;
    }
}

__global__ void attention_merge(const float * partial, const float * q, float * out,
                                 int heads, int dim, QSAWindow window) {
    if (start_position(window) >= window.capacity) return;
    const int head = blockIdx.x;
    const int64_t stride = int64_t(dim) + 2;
    partial += int64_t(head) * stride;
    q += (int64_t(2) * head + 1) * dim;
    out += int64_t(head) * dim;
    float maximum = -INFINITY;
    for (unsigned s = 0; s < YUUKA_QSA_DECODE_SPLITS; ++s) {
        maximum = fmaxf(maximum, partial[int64_t(s) * heads * stride + dim]);
    }
    float total = 0.0f;
    float weights[YUUKA_QSA_DECODE_SPLITS];
    for (unsigned s = 0; s < YUUKA_QSA_DECODE_SPLITS; ++s) {
        const float * row = partial + int64_t(s) * heads * stride;
        weights[s] = row[int64_t(dim) + 1] == 0.0f ? 0.0f : expf(row[dim] - maximum);
        total += weights[s] * row[int64_t(dim) + 1];
    }
    for (int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (unsigned s = 0; s < YUUKA_QSA_DECODE_SPLITS; ++s) {
            sum += partial[int64_t(s) * heads * stride + d] * weights[s];
        }
        out[d] = sum / total * gate_activation(q[d], YUUKA_GATE_SIGMOID);
    }
}

} // namespace

namespace yuuka {

hipError_t launch_qsa_indexer_write(const float * raw, const float * weight, float * tail,
                                     void * pool, const int32_t * table, int dim, int rot,
                                     float eps, float rope_base, QSAWindow window,
                                     hipStream_t stream) {
    const unsigned blocks = (int64_t(window.rows) + window.ratio - 1) / window.ratio;
    indexer_write<<<blocks, kThreads, 0, stream>>>(raw, weight, tail, pool, table, dim, rot,
                                                  eps, rope_base, window);
    hipError_t error = hipGetLastError();
    if (error != hipSuccess || window.rows == 1) return error;
    indexer_tail<<<1, kThreads, 0, stream>>>(raw, tail, dim, window);
    return hipGetLastError();
}

hipError_t launch_qsa_select(const float * queries, const void * pool, const int32_t * table,
                              int32_t * selected, float * scratch, int heads, int dim,
                              int budget, int strip_rows, QSAWindow window, hipStream_t stream) {
    for (int row = 0; row < window.rows;) {
        const int strip = std::min({strip_rows, window.rows - row, 65535});
        const int full = window.dynamic != nullptr ? window.capacity / window.ratio
            : (int64_t(window.position) + window.displacement + row + strip) / window.ratio;
        if (full > budget) {
            const unsigned chunks = std::min(256, (full - 1) / kThreads + 1);
            indexer_scores<<<dim3(chunks, strip), kThreads, 0, stream>>>(
                queries, pool, table, scratch, heads, dim, budget, row, window);
            const hipError_t error = hipGetLastError();
            if (error != hipSuccess) return error;
        }
        indexer_select<<<strip, kThreads, 0, stream>>>(scratch, selected, budget, row, window);
        const hipError_t error = hipGetLastError();
        if (error != hipSuccess) return error;
        row += strip;
    }
    return hipSuccess;
}

hipError_t launch_qsa_attention(const float * q, const void * keys, const void * values,
                                 float * out, const int32_t * table, const int32_t * selected,
                                 float * scratch, int heads, int kv_heads, int dim, int budget,
                                 float scale, QSAWindow window, hipStream_t stream) {
    if (scratch == nullptr && window.dynamic == nullptr && window.rows > 1) {
        const int64_t start = int64_t(window.position) + window.displacement;
        const int64_t end_visible = start + window.rows;
        // The selector returns every completed block when they fit in budget.
        // WMMA's vector loads also require more alignment than scalar QSA.
        const size_t pool_alignment = window.dtype == YUUKA_DTYPE_F32 ? alignof(float4) :
            window.dtype == YUUKA_DTYPE_F16 ? alignof(uint2) : alignof(uint16_t);
        const uintptr_t pools = reinterpret_cast<uintptr_t>(keys) | reinterpret_cast<uintptr_t>(values);
        if (end_visible <= window.capacity && end_visible / window.ratio <= budget &&
            int64_t(heads) * dim * 2 <= INT32_MAX && pools % pool_alignment == 0 &&
            attention_wmma_supported(heads, kv_heads, dim, window.block_size,
                                     window.dtype, /*allow_ratio12=*/true) &&
            attention_wmma_preferred(window.rows, int(start), window.dtype)) {
            return launch_attention_prefill_paged_wmma_f32(
                out, q, keys, values, table, window.block_size, kv_heads, heads,
                dim, kv_heads * dim, window.rows, int(start), scale, window.dtype,
                /*dense=*/0, stream, /*allow_ratio12=*/true);
        }
    }
    const int group = heads / kv_heads;
    const int head_tiles = (group - 1) / kHeadsPerBlock + 1;
    const int dim_tiles = (dim - 1) / kHeadTile + 1;
    const int waves = std::min(kHeadsPerBlock, group);
    const int64_t blocks = int64_t(window.rows) * kv_heads * head_tiles * dim_tiles;
    if (blocks > INT32_MAX) return hipErrorInvalidConfiguration;
    const SparseAttention shape{heads, kv_heads, dim, budget, head_tiles, dim_tiles, waves, scale};
    const unsigned splits = scratch == nullptr ? 1 : YUUKA_QSA_DECODE_SPLITS;
    attention<<<dim3(static_cast<unsigned>(blocks), splits), waves * kWave, 0, stream>>>(
        q, keys, values, out, table, selected, scratch, shape, window);
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess || scratch == nullptr) return error;
    attention_merge<<<heads, kThreads, 0, stream>>>(scratch, q, out, heads, dim, window);
    return hipGetLastError();
}

} // namespace yuuka
