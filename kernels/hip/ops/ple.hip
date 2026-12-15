#include "../quant.cuh"
#include "../yuuka_kernels.h"

namespace {

constexpr unsigned kThreads = 256;

unsigned blocks(uint64_t elements) {
    const uint64_t count = (elements + kThreads - 1) / kThreads;
    return static_cast<unsigned>(count < 65535 ? count : 65535);
}

__global__ void ple_dequant(float * dst, const uint8_t * src, uint64_t cols,
                            uint64_t row_bytes, uint64_t count, uint32_t dtype) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = packed_value(dtype, src + i / cols * row_bytes, i % cols);
    }
}

__global__ void ple_gate_mul(float * dst, const float * keys, const float * queries,
                             const float * values, uint64_t hidden, uint64_t streams) {
    const uint64_t group = blockIdx.x;
    keys += group * hidden;
    queries += group * hidden;
    dst += group * hidden;
    values += group / streams * hidden;
    // Preserve the CPU's FP32 dot order: rounding across zero changes the
    // signed clamp discontinuously. All lanes broadcast the resulting gate.
    __shared__ float gate;
    if (threadIdx.x == 0) {
        float dot = 0.0f;
        for (uint64_t c = 0; c < hidden; ++c) {
            dot = __fadd_rn(dot, __fmul_rn(keys[c], queries[c]));
        }
        dot /= sqrtf(float(hidden));
        gate = dot == 0.0f ? 0.5f : gate_activation(
            copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot), YUUKA_GATE_SIGMOID);
    }
    __syncthreads();
    for (uint64_t c = threadIdx.x; c < hidden; c += blockDim.x) dst[c] = gate * values[c];
}

__device__ void update_channel(float * history, const float * input, int64_t width,
                                int64_t rows, int64_t hist_len, int64_t channel) {
    // In a partial shift each history read is from a later step, so iterating
    // forward consumes the old values before they are overwritten.
    for (int64_t t = 0; t < hist_len; ++t) {
        const int64_t source = rows - hist_len + t;
        history[t * width + channel] = source < 0
            ? history[(hist_len + source) * width + channel]
            : input[source * width + channel];
    }
}

template <bool kUpdate>
__global__ void ple_conv_add(float * residual, const float * gated, const float * input,
                             float * history, const void * weights, int64_t width,
                             int64_t rows, int64_t kernel, int64_t dilation,
                             uint32_t dtype) {
    const int64_t hist_len = (kernel - 1) * dilation;
    const int64_t elements = rows * width;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t c = i % width;
        const int64_t row = i / width;
        float conv = 0.0f;
        for (int64_t t = 0; t < kernel; ++t) {
            const int64_t source = row - (kernel - 1 - t) * dilation;
            const float value = source < 0 ? history[(hist_len + source) * width + c]
                                           : input[source * width + c];
            const int64_t wi = c * kernel + t;
            const float weight = dtype == YUUKA_DTYPE_F32
                ? static_cast<const float *>(weights)[wi]
                : dtype == YUUKA_DTYPE_BF16
                    ? load_bf16_device(static_cast<const uint8_t *>(weights) + 2 * wi)
                    : load_f16_device(static_cast<const uint8_t *>(weights) + 2 * wi);
            conv = fmaf(weight, value, conv);
        }
        residual[i] += gated[i] + gate_activation(conv, YUUKA_GATE_SILU);
        if constexpr (kUpdate) update_channel(history, input, width, rows, hist_len, c);
    }
}

__global__ void ple_update(float * history, const float * input, int64_t width,
                            int64_t rows, int64_t hist_len) {
    for (int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         c < width; c += int64_t(gridDim.x) * blockDim.x) {
        update_channel(history, input, width, rows, hist_len, c);
    }
}

} // namespace

namespace yuuka {

void launch_ple_dequant(float * dst, const void * src, uint64_t cols, uint64_t rows,
                         uint64_t row_bytes, uint32_t dtype, hipStream_t stream) {
    ple_dequant<<<blocks(rows * cols), kThreads, 0, stream>>>(
        dst, static_cast<const uint8_t *>(src), cols, row_bytes, rows * cols, dtype);
}

void launch_ple_gate_mul(float * dst, const float * keys, const float * queries,
                          const float * values, uint64_t hidden, uint64_t streams,
                          uint64_t rows, hipStream_t stream) {
    ple_gate_mul<<<static_cast<unsigned>(streams * rows), kThreads, 0, stream>>>(
        dst, keys, queries, values, hidden, streams);
}

hipError_t launch_ple_conv_add(float * residual, const float * gated, const float * input,
                               float * history, const void * weights, uint64_t width,
                               uint64_t rows, uint64_t kernel, uint64_t dilation,
                               uint32_t dtype, hipStream_t stream) {
    if (rows == 1) {
        ple_conv_add<true><<<blocks(width), kThreads, 0, stream>>>(
            residual, gated, input, history, weights, width, rows, kernel, dilation, dtype);
    } else {
        ple_conv_add<false><<<blocks(rows * width), kThreads, 0, stream>>>(
            residual, gated, input, history, weights, width, rows, kernel, dilation, dtype);
        const hipError_t error = hipGetLastError();
        if (error != hipSuccess) return error;
        ple_update<<<blocks(width), kThreads, 0, stream>>>(
            history, input, width, rows, (kernel - 1) * dilation);
    }
    return hipGetLastError();
}

} // namespace yuuka
