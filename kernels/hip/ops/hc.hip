#include "../common.cuh"
#include "../yuuka_kernels.h"

namespace {

constexpr unsigned kThreads = 256;

__global__ void replicate(float * dst, const float * src, uint64_t hidden,
                          uint64_t streams, uint64_t elements) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = src[i / hidden / streams * hidden + i % hidden];
    }
}

__global__ void norm(float * dst, const float * src, const float * weight,
                     uint64_t hidden, uint64_t streams, float eps) {
    __shared__ float scratch[kThreads];
    const uint64_t group = blockIdx.x;
    src += group * hidden;
    dst += group * hidden;
    weight += group % streams * hidden;
    float sq = 0.0f;
    for (uint64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        sq += src[c] * src[c];
    }
    const float scale = rsqrtf(block_reduce_sum<kThreads>(sq, scratch) / float(hidden) + eps);
    for (uint64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        dst[c] = src[c] * scale * weight[c];
    }
}

__global__ void scale_silu(float * x, uint64_t elements, float scale) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        x[i] = gate_activation(x[i] * scale, YUUKA_GATE_SILU);
    }
}

__global__ void read_mix(float * out, const float * normed, const float * gate,
                          uint64_t hidden, uint64_t streams, uint64_t elements) {
    const float inv = 1.0f / float(streams);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t base = i / hidden * streams * hidden + i % hidden;
        float sum = 0.0f;
        for (uint64_t s = 0; s < streams; ++s) {
            const uint64_t j = base + s * hidden;
            sum += normed[j] * gate_activation(gate[j], YUUKA_GATE_SIGMOID);
        }
        out[i] = inv * sum;
    }
}

__global__ void write_combine(float * residual, const float * sub_out, const float * inject,
                               uint64_t hidden, uint64_t streams, uint64_t elements) {
    const float inv = 1.0f / float(streams);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elements; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t group = i / hidden;
        const uint64_t j = group / streams * hidden + i % hidden;
        const float gate = 2.0f * gate_activation(inject[group] * inv, YUUKA_GATE_SIGMOID);
        residual[i] += gate * sub_out[j];
    }
}

unsigned blocks(uint64_t elements) {
    const uint64_t grid = (elements + kThreads - 1) / kThreads;
    return static_cast<unsigned>(grid < 65535 ? grid : 65535);
}

} // namespace

namespace yuuka {

void launch_hc_replicate(float * dst, const float * src, uint64_t hidden,
                          uint64_t streams, uint64_t rows, hipStream_t stream) {
    const uint64_t elements = rows * streams * hidden;
    replicate<<<blocks(elements), kThreads, 0, stream>>>(dst, src, hidden, streams, elements);
}

void launch_hc_norm(float * dst, const float * src, const float * weight,
                     uint64_t hidden, uint64_t streams, uint64_t rows, float eps,
                     hipStream_t stream) {
    norm<<<static_cast<unsigned>(rows * streams), kThreads, 0, stream>>>(
        dst, src, weight, hidden, streams, eps);
}

void launch_hc_scale_silu(float * x, uint64_t elements, float scale, hipStream_t stream) {
    scale_silu<<<blocks(elements), kThreads, 0, stream>>>(x, elements, scale);
}

void launch_hc_read_mix(float * out, const float * normed, const float * gate,
                         uint64_t hidden, uint64_t streams, uint64_t rows, hipStream_t stream) {
    const uint64_t elements = rows * hidden;
    read_mix<<<blocks(elements), kThreads, 0, stream>>>(out, normed, gate, hidden, streams, elements);
}

void launch_hc_write_combine(float * residual, const float * sub_out, const float * inject,
                              uint64_t hidden, uint64_t streams, uint64_t rows, hipStream_t stream) {
    const uint64_t elements = rows * streams * hidden;
    write_combine<<<blocks(elements), kThreads, 0, stream>>>(
        residual, sub_out, inject, hidden, streams, elements);
}

} // namespace yuuka
