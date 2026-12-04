// 3-way isolation harness for qwen4exp hc_down (10240 -> 320, 512 rows, 95 ops):
//   1. Single weight buffer repeated 95 times (standalone control);
//   2. Rotating across 95 distinct 6.25 MiB weight buffers (594 MiB cold weights);
//   3. Full 95-layer HCWriteNorm -> hc_down -> hc_inject -> scale_silu ->
//      cast_bf16 -> hc_up_read_mix sublayer chain, both standard and with
//      non-temporal residual stores, reporting uninstrumented chain wall time
//      and per-op HIP event breakdowns.

#include "common.cuh"
#include "yuuka_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                            \
    do {                                                                           \
        const hipError_t err__ = (call);                                           \
        if (err__ != hipSuccess) {                                                 \
            std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err__)); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

constexpr int kLayers = 95;
constexpr uint64_t kHidden = 2560;
constexpr uint64_t kStreams = 4;
constexpr uint64_t kWidth = kHidden * kStreams; // 10240
constexpr uint64_t kRank = 320;
constexpr uint64_t kRowsDefault = 512;
constexpr float kEps = 1e-6f;
constexpr unsigned kNormThreads = 64;
constexpr unsigned kWave = 32;

__device__ __forceinline__ float expand_bf16(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

uint16_t host_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

void pack_down_weights(uint16_t * packed, const uint16_t * weights) {
    constexpr size_t kChannels = 64;
    for (size_t n0 = 0; n0 < kRank; n0 += kChannels) {
        for (size_t k0 = 0; k0 < kWidth; k0 += 16) {
            for (size_t half = 0; half < 2; ++half) {
                for (size_t n = n0; n < n0 + kChannels; ++n) {
                    std::memcpy(packed, weights + n * kWidth + k0 + 8 * half,
                                8 * sizeof(uint16_t));
                    packed += 8;
                }
            }
        }
    }
}

// Mirrors norm_vec4<true, true> in kernels/hip/ops/hc.hip with optional
// non-temporal stores on residual[c] so MALL retention can be isolated cleanly.
template <bool NonTemporalResidual>
__global__ void hc_write_norm_iso(float4 * dst, uint2 * bf16, float4 * residual,
                                  const float4 * sub_out, const float * inject,
                                  const float4 * weight, uint64_t width4,
                                  uint64_t streams, float eps) {
    __shared__ float4 scratch[kNormThreads];
    __shared__ float scale;
    const uint64_t group = blockIdx.x;
    residual += group * width4;
    dst += group * width4;
    weight += (group % streams) * width4;
    sub_out += (group / streams) * width4;
    const float gate = 2.0f * gate_activation(inject[group] * (1.0f / float(streams)), YUUKA_GATE_SIGMOID);

    float4 sq{};
    for (uint64_t c = threadIdx.x; c < width4; c += kNormThreads) {
        float4 v = residual[c];
        const float4 u = sub_out[c];
        v = make_float4(v.x + gate * u.x, v.y + gate * u.y,
                        v.z + gate * u.z, v.w + gate * u.w);
        if constexpr (NonTemporalResidual) {
            float * rp = reinterpret_cast<float *>(residual + c);
            __builtin_nontemporal_store(v.x, rp + 0);
            __builtin_nontemporal_store(v.y, rp + 1);
            __builtin_nontemporal_store(v.z, rp + 2);
            __builtin_nontemporal_store(v.w, rp + 3);
        } else {
            residual[c] = v;
        }
        sq.x = fmaf(v.x, v.x, sq.x);
        sq.y = fmaf(v.y, v.y, sq.y);
        sq.z = fmaf(v.z, v.z, sq.z);
        sq.w = fmaf(v.w, v.w, sq.w);
    }
    scratch[threadIdx.x] = sq;
    __syncthreads();
    if (threadIdx.x < kWave) {
        const float4 hi = scratch[threadIdx.x + kWave];
        sq.x += hi.x;
        sq.y += hi.y;
        sq.z += hi.z;
        sq.w += hi.w;
        #pragma unroll
        for (int stride = kWave / 2; stride > 0; stride >>= 1) {
            sq.x += __shfl_down(sq.x, stride);
            sq.y += __shfl_down(sq.y, stride);
            sq.z += __shfl_down(sq.z, stride);
            sq.w += __shfl_down(sq.w, stride);
        }
        if (threadIdx.x == 0) {
            const float sum = (sq.x + sq.z) + (sq.y + sq.w);
            scale = rsqrtf(__fadd_rn(sum / float(4 * width4), eps));
        }
    }
    __syncthreads();
    for (uint64_t c = threadIdx.x; c < width4; c += kNormThreads) {
        const float4 v = residual[c];
        const float4 w = weight[c];
        const float4 result = make_float4(v.x * scale * w.x, v.y * scale * w.y,
                                          v.z * scale * w.z, v.w * scale * w.w);
        dst[c] = result;
        bf16[group * width4 + c] = pack_bf16x4(result);
    }
}

__global__ void cast_f32_to_bf16_vec4_iso(uint2 * dst, const float4 * src, uint64_t count4) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count4; i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = pack_bf16x4(src[i]);
    }
}

float median_ms(std::vector<float> & samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}


// norm_row_scales mirrors norm_vec4_row's reduction and fused injection but
// writes one FP32 scale per (row, stream) instead of the FP32 norm matrix.
// The residual update order and the BF16 activation for the down projection
// are unchanged.
template <bool FuseInject>
__global__ void norm_row_scales(float * scale_out, uint2 * bf16, const float4 * src,
                                const float4 * weight, uint64_t width4, uint64_t streams,
                                float eps, float4 * residual, const float4 * sub_out,
                                const float * inject, const uint2 * inject_w,
                                float * inject_out) {
    constexpr unsigned kStreamsPerRow = 4;
    __shared__ float4 scratch[kStreamsPerRow][kNormThreads];
    __shared__ float scale[kStreamsPerRow];
    __shared__ float partial[kStreamsPerRow][4][kNormThreads];
    const unsigned s = threadIdx.x / kNormThreads;
    const unsigned tid = threadIdx.x % kNormThreads;
    const uint64_t group = uint64_t(blockIdx.x) * streams + s;
    src += group * width4;
    weight += s * width4;
    residual += group * width4;
    sub_out += uint64_t(blockIdx.x) * width4;
    const float gate = 2.0f * gate_activation(inject[group] * (1.0f / float(streams)),
                                              YUUKA_GATE_SIGMOID);
    float4 sq{};
    for (uint64_t c = tid; c < width4; c += kNormThreads) {
        const float4 v0 = src[c], u = sub_out[c];
        const float4 v = make_float4(v0.x + gate * u.x, v0.y + gate * u.y,
                                     v0.z + gate * u.z, v0.w + gate * u.w);
        residual[c] = v;
        sq.x = fmaf(v.x, v.x, sq.x);
        sq.y = fmaf(v.y, v.y, sq.y);
        sq.z = fmaf(v.z, v.z, sq.z);
        sq.w = fmaf(v.w, v.w, sq.w);
    }
    scratch[s][tid] = sq;
    __syncthreads();
    if (tid < kWave) {
        const float4 hi = scratch[s][tid + kWave];
        sq.x += hi.x;
        sq.y += hi.y;
        sq.z += hi.z;
        sq.w += hi.w;
        #pragma unroll
        for (int stride = kWave / 2; stride > 0; stride >>= 1) {
            sq.x += __shfl_down(sq.x, stride);
            sq.y += __shfl_down(sq.y, stride);
            sq.z += __shfl_down(sq.z, stride);
            sq.w += __shfl_down(sq.w, stride);
        }
        if (tid == 0) {
            const float sum = (sq.x + sq.z) + (sq.y + sq.w);
            scale[s] = rsqrtf(__fadd_rn(sum / float(4 * width4), eps));
        }
    }
    __syncthreads();
    const float norm_scale = scale[s];
    if (tid == 0) {
        scale_out[uint64_t(blockIdx.x) * streams + s] = norm_scale;
    }
    [[maybe_unused]] float4 injection[4];
    if constexpr (FuseInject) {
        #pragma unroll
        for (int out = 0; out < 4; ++out) injection[out] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (uint64_t c = tid; c < width4; c += kNormThreads) {
        const float4 v = residual[c], w = weight[c];
        const float4 result = make_float4(v.x * norm_scale * w.x, v.y * norm_scale * w.y,
                                          v.z * norm_scale * w.z, v.w * norm_scale * w.w);
        bf16[group * width4 + c] = pack_bf16x4(result);
        if constexpr (FuseInject) {
            const uint64_t base = uint64_t(s) * width4 + c;
            #pragma unroll
            for (int out = 0; out < 4; ++out) {
                const uint2 bits = inject_w[uint64_t(out) * streams * width4 + base];
                injection[out].x = fmaf(result.x, expand_bf16(uint16_t(bits.x)), injection[out].x);
                injection[out].y = fmaf(result.y, expand_bf16(uint16_t(bits.x >> 16)), injection[out].y);
                injection[out].z = fmaf(result.z, expand_bf16(uint16_t(bits.y)), injection[out].z);
                injection[out].w = fmaf(result.w, expand_bf16(uint16_t(bits.y >> 16)), injection[out].w);
            }
        }
    }
    if constexpr (FuseInject) {
        #pragma unroll
        for (int out = 0; out < 4; ++out) {
            partial[s][out][tid] = (injection[out].x + injection[out].z) +
                                   (injection[out].y + injection[out].w);
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            float total = 0.0f;
            #pragma unroll
            for (unsigned source = 0; source < kStreamsPerRow; ++source) {
                #pragma unroll 4
                for (unsigned i = 0; i < kNormThreads; ++i) {
                    total += partial[source][threadIdx.x][i];
                }
            }
            inject_out[uint64_t(blockIdx.x) * streams + threadIdx.x] = total;
        }
    }
}

// read_mix_recon reconstructs the FP32 normalized value at the mix consumer
// with the producer's original expression: (residual * scale) * weight.
__global__ void read_mix_recon(float * out, const float * residual, const float * scales,
                               const float * weight, const float * gate, uint64_t width,
                               uint64_t streams) {
    const uint64_t row = blockIdx.x;
    for (uint64_t c = threadIdx.x; c < width; c += blockDim.x) {
        float value = 0.0f;
        for (uint64_t s = 0; s < streams; ++s) {
            const uint64_t idx = (row * streams + s) * width + c;
            const float norm = (residual[idx] * scales[row * streams + s]) * weight[s * width + c];
            value += norm * gate_activation(gate[idx], YUUKA_GATE_SIGMOID);
        }
        out[row * width + c] = value * 0.25f;
    }
}

// read_mix_fp32 is the split control: the same epilogue over a materialized
// FP32 norm matrix.
__global__ void read_mix_fp32(float * out, const float * normed, const float * gate,
                              uint64_t width, uint64_t streams) {
    const uint64_t row = blockIdx.x;
    for (uint64_t c = threadIdx.x; c < width; c += blockDim.x) {
        float value = 0.0f;
        for (uint64_t s = 0; s < streams; ++s) {
            const uint64_t idx = (row * streams + s) * width + c;
            value += normed[idx] * gate_activation(gate[idx], YUUKA_GATE_SIGMOID);
        }
        out[row * width + c] = value * 0.25f;
    }
}
struct DevMem {
    void * ptr = nullptr;
    size_t bytes = 0;
    explicit DevMem(size_t n) : bytes(n) {
        HIP_CHECK(hipMalloc(&ptr, n));
    }
    ~DevMem() {
        if (ptr != nullptr) (void)hipFree(ptr);
    }
    DevMem(const DevMem &) = delete;
    DevMem & operator=(const DevMem &) = delete;
};

} // namespace

int main(int argc, char ** argv) {
    uint64_t rows = kRowsDefault;
    int warmups = 3;
    int reps = 9;
    bool packed_down = false;
    bool packed_first = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0 && i + 1 < argc) {
            rows = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmups = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--packed-down") == 0) {
            packed_down = true;
        } else if (std::strcmp(argv[i], "--packed-down-first") == 0) {
            packed_down = true;
            packed_first = true;
        } else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (rows < 32 || rows > uint64_t(UINT32_MAX) / kStreams || warmups < 0 || reps <= 0) {
        std::fprintf(stderr, "invalid arguments: rows=%llu (need >= 32), warmup=%d (>= 0), reps=%d (> 0)\n",
                     static_cast<unsigned long long>(rows), warmups, reps);
        return 2;
    }

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::fprintf(stderr, "no HIP device available\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    if (packed_down) {
#if defined(YUUKA_BENCH_HC_DOWN_PACKED)
        if (std::strncmp(prop.gcnArchName, "gfx1151", std::strlen("gfx1151")) != 0) {
            std::fprintf(stderr, "packed HC down requires gfx1151\n");
            return 2;
        }
#else
        std::fprintf(stderr, "packed HC down requires a gfx1151 benchmark build\n");
        return 2;
#endif
    }
    std::printf("device=%s arch=%s rows=%llu layers=%d warmup=%d reps=%d\n",
                prop.name, prop.gcnArchName, static_cast<unsigned long long>(rows),
                kLayers, warmups, reps);

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    const size_t down_elems = size_t(kRank) * kWidth;          // 3,276,800 BF16 = 6.25 MiB
    const size_t up_elems = size_t(kWidth) * kRank;            // 3,276,800 BF16 = 6.25 MiB
    const size_t inject_elems = size_t(kStreams) * kWidth;     // 40,960 BF16 = 80 KiB
    const size_t norm_elems = size_t(kStreams) * kHidden;      // 10,240 FP32 = 40 KiB

    std::vector<uint16_t> h_down(down_elems);
    std::vector<uint16_t> h_up(up_elems);
    std::vector<uint16_t> h_inject(inject_elems);
    std::vector<float> h_norm(norm_elems);
    for (size_t i = 0; i < down_elems; ++i) {
        h_down[i] = host_bf16(float(int((i * 17 + i / 31) % 83) - 41) / 512.0f);
    }
    for (size_t i = 0; i < up_elems; ++i) {
        h_up[i] = host_bf16(float(int((i * 23 + i / 29) % 79) - 39) / 512.0f);
    }
    for (size_t i = 0; i < inject_elems; ++i) {
        h_inject[i] = host_bf16(float(int((i * 13 + 7) % 61) - 30) / 512.0f);
    }
    for (size_t i = 0; i < norm_elems; ++i) {
        h_norm[i] = 0.85f + 0.003f * float(int(i % 41) - 20);
    }

    // Allocate 95 distinct weight sets to match real qwen4exp cold-weight traffic.
    DevMem d_down(size_t(kLayers) * down_elems * sizeof(uint16_t));
    std::unique_ptr<DevMem> d_down_packed;
    std::vector<uint16_t> h_down_packed;
    if (packed_down) {
        d_down_packed = std::make_unique<DevMem>(d_down.bytes);
        h_down_packed.resize(down_elems);
    }
    DevMem d_up(size_t(kLayers) * up_elems * sizeof(uint16_t));
    DevMem d_inject_w(size_t(kLayers) * inject_elems * sizeof(uint16_t));
    DevMem d_norm_w(size_t(kLayers) * norm_elems * sizeof(float));
    for (int l = 0; l < kLayers; ++l) {
        if (packed_down) {
            // Different contents expose accidental reuse of one layer's weights.
            h_down[size_t(l) * kWidth] = host_bf16(float(l + 1) / 512.0f);
            pack_down_weights(h_down_packed.data(), h_down.data());
            HIP_CHECK(hipMemcpy(static_cast<uint16_t *>(d_down_packed->ptr) + size_t(l) * down_elems,
                                h_down_packed.data(), down_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
        }
        HIP_CHECK(hipMemcpy(static_cast<uint16_t *>(d_down.ptr) + size_t(l) * down_elems,
                            h_down.data(), down_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(static_cast<uint16_t *>(d_up.ptr) + size_t(l) * up_elems,
                            h_up.data(), up_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(static_cast<uint16_t *>(d_inject_w.ptr) + size_t(l) * inject_elems,
                            h_inject.data(), inject_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(static_cast<float *>(d_norm_w.ptr) + size_t(l) * norm_elems,
                            h_norm.data(), norm_elems * sizeof(float), hipMemcpyHostToDevice));
    }

    // Shared activation scratch matching qwen4exp prefill allocations.
    const size_t res_elems = size_t(rows) * kWidth;
    const size_t sub_elems = size_t(rows) * kHidden;
    const size_t rank_elems = size_t(rows) * kRank;
    const size_t inj_out_elems = size_t(rows) * kStreams;
    const size_t split_scratch_bytes = size_t(rows) * kWidth * sizeof(uint16_t); // ~10 MiB at 512 rows, matches pf.yF16

    DevMem d_residual(res_elems * sizeof(float));
    DevMem d_residual_init(res_elems * sizeof(float));
    DevMem d_sub_out(sub_elems * sizeof(float));
    DevMem d_sub_in(sub_elems * sizeof(float));
    DevMem d_hc_norm(res_elems * sizeof(float));
    DevMem d_hc_gate(res_elems * sizeof(float));
    DevMem d_x_bf16(res_elems * sizeof(uint16_t));
    DevMem d_y_scratch(split_scratch_bytes);
    DevMem d_hc_low(rank_elems * sizeof(float));
    DevMem d_hc_inject(inj_out_elems * sizeof(float));
    DevMem d_hc_inject2(inj_out_elems * sizeof(float));
    DevMem d_scale(size_t(rows) * kStreams * sizeof(float));

    std::vector<float> h_res(res_elems);
    std::vector<float> h_sub(sub_elems);
    std::vector<float> h_inj(inj_out_elems);
    std::vector<uint16_t> h_xbf16(res_elems);
    for (size_t i = 0; i < res_elems; ++i) {
        h_res[i] = float(int((i * 31 + i / 11) % 151) - 75) / 128.0f;
        h_xbf16[i] = host_bf16(h_res[i]);
    }
    for (size_t i = 0; i < sub_elems; ++i) {
        h_sub[i] = float(int((i * 19 + 3) % 97) - 48) / 256.0f;
    }
    for (size_t i = 0; i < inj_out_elems; ++i) {
        h_inj[i] = float(int((i * 7 + 5) % 43) - 21) / 32.0f;
    }
    HIP_CHECK(hipMemcpy(d_residual_init.ptr, h_res.data(), res_elems * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_residual.ptr, h_res.data(), res_elems * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sub_out.ptr, h_sub.data(), sub_elems * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_hc_inject.ptr, h_inj.data(), inj_out_elems * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x_bf16.ptr, h_xbf16.data(), res_elems * sizeof(uint16_t), hipMemcpyHostToDevice));

    hipEvent_t ev_start = nullptr, ev_stop = nullptr;
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_stop));

    const auto launch_down = [&](int layer, bool packed, uint64_t tile_m = 64, uint64_t splits = 0) {
        bool launched;
#if defined(YUUKA_BENCH_HC_DOWN_PACKED)
        if (packed) {
            const auto * w = static_cast<const uint16_t *>(d_down_packed->ptr) + size_t(layer) * down_elems;
            launched = yuuka::launch_hc_down_bf16_packed(
                static_cast<float *>(d_hc_low.ptr), d_y_scratch.ptr, split_scratch_bytes,
                d_x_bf16.ptr, w, rows, stream);
        } else
#else
        (void)packed;
#endif
        {
            const auto * w = static_cast<const uint16_t *>(d_down.ptr) + size_t(layer) * down_elems;
            launched = yuuka::launch_gemm_bf16_wmma_direct_tilem(
                static_cast<float *>(d_hc_low.ptr), d_y_scratch.ptr, split_scratch_bytes,
                d_x_bf16.ptr, w, kWidth, kRank, rows, tile_m, splits, stream);
        }
        if (!launched) {
            std::fprintf(stderr, "HC down launch rejected layer %d, packed=%d\n", layer, int(packed));
            std::exit(2);
        }
        HIP_CHECK(hipGetLastError());
    };
    if (packed_down) {
        std::vector<float> reference(rank_elems), candidate(rank_elems);
        for (int l = 0; l < kLayers; ++l) {
            launch_down(l, false);
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(reference.data(), d_hc_low.ptr, d_hc_low.bytes, hipMemcpyDeviceToHost));
            launch_down(l, true);
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipMemcpy(candidate.data(), d_hc_low.ptr, d_hc_low.bytes, hipMemcpyDeviceToHost));
            if (std::memcmp(reference.data(), candidate.data(), d_hc_low.bytes) != 0) {
                std::fprintf(stderr, "packed HC down mismatches FP32 reference at layer %d\n", l);
                return 1;
            }
        }
        std::printf("packed_down_reference=exact layers=%d packed_bytes=%zu\n", kLayers, d_down_packed->bytes);
    }

    auto run_down_only = [&](bool rotate_weights, bool packed, const char * label) {
        std::vector<float> samples;
        samples.reserve(reps);
        for (int it = -warmups; it < reps; ++it) {
            HIP_CHECK(hipEventRecord(ev_start, stream));
            for (int l = 0; l < kLayers; ++l) {
                launch_down(rotate_weights ? l : 0, packed);
            }
            HIP_CHECK(hipEventRecord(ev_stop, stream));
            HIP_CHECK(hipEventSynchronize(ev_stop));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
            if (it >= 0) samples.push_back(ms);
        }
        const float med = median_ms(samples);
        std::printf("regime=%s total_95_ms=%.4f per_op_ms=%.4f\n",
                    label, med, med / float(kLayers));
    };

    if (packed_down) {
        for (bool packed : {packed_first, !packed_first}) {
            run_down_only(true, packed, packed ? "2b_rotate_95_packed_weights" : "2_rotate_95_weights");
        }
    } else {
        run_down_only(false, false, "1_same_weight");
        run_down_only(true, false, "2_rotate_95_weights");
    }

    // Verify bit-exact parity between standard and non-temporal HCWriteNorm.
    auto check_nt_parity = [&]() {
        HIP_CHECK(hipMemcpy(d_residual.ptr, d_residual_init.ptr, res_elems * sizeof(float), hipMemcpyDeviceToDevice));
        const unsigned groups = static_cast<unsigned>(rows * kStreams);
        hc_write_norm_iso<false><<<groups, kNormThreads, 0, stream>>>(
            static_cast<float4 *>(d_hc_norm.ptr), static_cast<uint2 *>(d_x_bf16.ptr),
            static_cast<float4 *>(d_residual.ptr), static_cast<const float4 *>(d_sub_out.ptr),
            static_cast<const float *>(d_hc_inject.ptr), static_cast<const float4 *>(d_norm_w.ptr),
            kHidden / 4, kStreams, kEps);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> res_std(res_elems), norm_std(res_elems);
        std::vector<uint16_t> bf_std(res_elems);
        HIP_CHECK(hipMemcpy(res_std.data(), d_residual.ptr, res_elems * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(norm_std.data(), d_hc_norm.ptr, res_elems * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(bf_std.data(), d_x_bf16.ptr, res_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));

        HIP_CHECK(hipMemcpy(d_residual.ptr, d_residual_init.ptr, res_elems * sizeof(float), hipMemcpyDeviceToDevice));
        hc_write_norm_iso<true><<<groups, kNormThreads, 0, stream>>>(
            static_cast<float4 *>(d_hc_norm.ptr), static_cast<uint2 *>(d_x_bf16.ptr),
            static_cast<float4 *>(d_residual.ptr), static_cast<const float4 *>(d_sub_out.ptr),
            static_cast<const float *>(d_hc_inject.ptr), static_cast<const float4 *>(d_norm_w.ptr),
            kHidden / 4, kStreams, kEps);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> res_nt(res_elems), norm_nt(res_elems);
        std::vector<uint16_t> bf_nt(res_elems);
        HIP_CHECK(hipMemcpy(res_nt.data(), d_residual.ptr, res_elems * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(norm_nt.data(), d_hc_norm.ptr, res_elems * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(bf_nt.data(), d_x_bf16.ptr, res_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));

        if (std::memcmp(res_std.data(), res_nt.data(), res_elems * sizeof(float)) != 0 ||
            std::memcmp(norm_std.data(), norm_nt.data(), res_elems * sizeof(float)) != 0 ||
            std::memcmp(bf_std.data(), bf_nt.data(), res_elems * sizeof(uint16_t)) != 0) {
            std::fprintf(stderr, "non-temporal HCWriteNorm mismatch against standard kernel\n");
            std::exit(3);
        }
        std::printf("nt_parity=exact\n");
    };
    check_nt_parity();

    // Events for per-op breakdown in Regime 3 (6 ops * 95 layers + 1 boundary).
    constexpr int kOpsPerLayer = 6;
    const char * op_names[kOpsPerLayer] = {
        "hc_write_norm", "hc_down", "hc_inject", "hc_scale_silu", "cast_bf16", "hc_up_read_mix"
    };
    std::vector<hipEvent_t> evs(kLayers * kOpsPerLayer + 1, nullptr);
    for (auto & ev : evs) HIP_CHECK(hipEventCreate(&ev));

    auto run_chain = [&](bool use_nt, bool use_prod_write_norm, const char * label) {
        const unsigned groups = static_cast<unsigned>(rows * kStreams);
        auto submit_chain = [&](bool record_ops) {
            int ev_idx = 0;
            if (record_ops) HIP_CHECK(hipEventRecord(evs[ev_idx++], stream));
            for (int l = 0; l < kLayers; ++l) {
                const float * norm_w = static_cast<const float *>(d_norm_w.ptr) + size_t(l) * norm_elems;
                const uint16_t * down_w = static_cast<const uint16_t *>(d_down.ptr) + size_t(l) * down_elems;
                const uint16_t * inj_w = static_cast<const uint16_t *>(d_inject_w.ptr) + size_t(l) * inject_elems;
                const uint16_t * up_w = static_cast<const uint16_t *>(d_up.ptr) + size_t(l) * up_elems;

                if (use_prod_write_norm) {
                    HIP_CHECK(yuuka::launch_hc_write_norm(
                        static_cast<float *>(d_residual.ptr), static_cast<const float *>(d_sub_out.ptr),
                        static_cast<const float *>(d_hc_inject.ptr), norm_w,
                        static_cast<float *>(d_hc_norm.ptr), static_cast<uint16_t *>(d_x_bf16.ptr),
                        kHidden, kStreams, rows, kEps, stream));
                } else if (use_nt) {
                    hc_write_norm_iso<true><<<groups, kNormThreads, 0, stream>>>(
                        static_cast<float4 *>(d_hc_norm.ptr), static_cast<uint2 *>(d_x_bf16.ptr),
                        static_cast<float4 *>(d_residual.ptr), static_cast<const float4 *>(d_sub_out.ptr),
                        static_cast<const float *>(d_hc_inject.ptr),
                        reinterpret_cast<const float4 *>(norm_w), kHidden / 4, kStreams, kEps);
                    HIP_CHECK(hipGetLastError());
                } else {
                    hc_write_norm_iso<false><<<groups, kNormThreads, 0, stream>>>(
                        static_cast<float4 *>(d_hc_norm.ptr), static_cast<uint2 *>(d_x_bf16.ptr),
                        static_cast<float4 *>(d_residual.ptr), static_cast<const float4 *>(d_sub_out.ptr),
                        static_cast<const float *>(d_hc_inject.ptr),
                        reinterpret_cast<const float4 *>(norm_w), kHidden / 4, kStreams, kEps);
                    HIP_CHECK(hipGetLastError());
                }
                if (record_ops) HIP_CHECK(hipEventRecord(evs[ev_idx++], stream));

                if (!yuuka::launch_gemm_bf16_wmma_direct(
                        static_cast<float *>(d_hc_low.ptr), d_y_scratch.ptr, split_scratch_bytes,
                        d_x_bf16.ptr, down_w, kWidth, kRank, rows, stream)) {
                    std::fprintf(stderr, "launch_gemm_bf16_wmma_direct failed in chain\n");
                    std::exit(2);
                }
                HIP_CHECK(hipGetLastError());
                if (record_ops) HIP_CHECK(hipEventRecord(evs[ev_idx++], stream));

                yuuka::launch_gemm_bf16(
                    static_cast<float *>(d_hc_inject.ptr), static_cast<const float *>(d_hc_norm.ptr),
                    inj_w, kWidth, kStreams, rows, stream);
                HIP_CHECK(hipGetLastError());
                if (record_ops) HIP_CHECK(hipEventRecord(evs[ev_idx++], stream));

                yuuka::launch_hc_scale_silu(
                    static_cast<float *>(d_hc_low.ptr), rows * kRank, 1.0f / float(kStreams), stream);
                HIP_CHECK(hipGetLastError());
                if (record_ops) HIP_CHECK(hipEventRecord(evs[ev_idx++], stream));

                const uint64_t cast_n4 = (rows * kRank) / 4;
                const unsigned cast_blocks = static_cast<unsigned>(std::min<uint64_t>((cast_n4 - 1) / 256 + 1, 65535));
                cast_f32_to_bf16_vec4_iso<<<cast_blocks, 256, 0, stream>>>(
                    static_cast<uint2 *>(d_x_bf16.ptr), static_cast<const float4 *>(d_hc_low.ptr), cast_n4);
                HIP_CHECK(hipGetLastError());
                if (record_ops) HIP_CHECK(hipEventRecord(evs[ev_idx++], stream));

                HIP_CHECK(yuuka::launch_hc_up_read_mix(
                    static_cast<float *>(d_sub_in.ptr), static_cast<const uint16_t *>(d_x_bf16.ptr),
                    up_w, static_cast<const float *>(d_hc_norm.ptr), static_cast<float *>(d_hc_gate.ptr),
                    kRank, kHidden, kStreams, rows, stream));
                if (record_ops) HIP_CHECK(hipEventRecord(evs[ev_idx++], stream));
            }
        };

        std::vector<float> wall_samples;
        wall_samples.reserve(reps);
        for (int it = -warmups; it < reps; ++it) {
            HIP_CHECK(hipMemcpyAsync(d_residual.ptr, d_residual_init.ptr,
                                     res_elems * sizeof(float), hipMemcpyDeviceToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_hc_inject.ptr, h_inj.data(),
                                     inj_out_elems * sizeof(float), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipEventRecord(ev_start, stream));
            submit_chain(false);
            HIP_CHECK(hipEventRecord(ev_stop, stream));
            HIP_CHECK(hipEventSynchronize(ev_stop));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
            if (it >= 0) wall_samples.push_back(ms);
        }
        const float wall_med = median_ms(wall_samples);

        // One instrumented pass for per-op event attribution.
        HIP_CHECK(hipMemcpyAsync(d_residual.ptr, d_residual_init.ptr,
                                 res_elems * sizeof(float), hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_hc_inject.ptr, h_inj.data(),
                                 inj_out_elems * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        submit_chain(true);
        HIP_CHECK(hipEventSynchronize(evs.back()));
        double totals[kOpsPerLayer]{};
        double sum_all = 0.0;
        for (int l = 0; l < kLayers; ++l) {
            for (int k = 0; k < kOpsPerLayer; ++k) {
                float ms = 0.0f;
                const int idx = l * kOpsPerLayer + k;
                HIP_CHECK(hipEventElapsedTime(&ms, evs[idx], evs[idx + 1]));
                totals[k] += ms;
                sum_all += ms;
            }
        }
        std::printf("regime=%s wall_95_ms=%.4f event_sum_ms=%.4f", label, wall_med, sum_all);
        for (int k = 0; k < kOpsPerLayer; ++k) {
            std::printf(" %s=%.4f", op_names[k], totals[k]);
        }
        std::printf("\n");
    };


    // Fused production chain: the norm kernel also emits the injection gate
    // for the next layer, so the standalone inject GEMM disappears. Two
    // injection buffers ping-pong exactly as the planner alternates them.
    constexpr int kOpsFused = 5;
    const char * fused_names[kOpsFused] = {"norm", "down", "scale_silu", "cast", "mix"};
    std::vector<hipEvent_t> fevs(kLayers * kOpsFused + 1, nullptr);
    for (auto & ev : fevs) HIP_CHECK(hipEventCreate(&ev));
    std::vector<std::vector<float>> fused_out(8);
    auto run_fused_chain = [&](int mode, const char * label) {
        const uint64_t down_tile_m = mode == 4 ? 128 : 64;
        const uint64_t down_splits = mode == 5 ? 4 : mode == 6 ? 1 : 0;
        auto submit = [&](bool record_ops) {
            int ev_idx = 0;
            if (record_ops) HIP_CHECK(hipEventRecord(fevs[ev_idx++], stream));
            float * inject = static_cast<float *>(d_hc_inject.ptr);
            float * inject_out = static_cast<float *>(d_hc_inject2.ptr);
            for (int l = 0; l < kLayers; ++l) {
                const float * norm_w = static_cast<const float *>(d_norm_w.ptr) + size_t(l) * norm_elems;
                const uint16_t * inj_w = static_cast<const uint16_t *>(d_inject_w.ptr) + size_t(l) * inject_elems;
                const uint16_t * up_w = static_cast<const uint16_t *>(d_up.ptr) + size_t(l) * up_elems;
                if (mode >= 3) {
                    HIP_CHECK(yuuka::launch_hc_write_norm(
                        static_cast<float *>(d_residual.ptr), static_cast<const float *>(d_sub_out.ptr),
                        inject, norm_w, nullptr, static_cast<uint16_t *>(d_x_bf16.ptr),
                        kHidden, kStreams, rows, kEps, stream, inj_w, inject_out,
                        static_cast<float *>(d_scale.ptr)));
                } else if (mode == 2) {
                    norm_row_scales<true><<<static_cast<unsigned>(rows), kStreams * kNormThreads, 0, stream>>>(
                        static_cast<float *>(d_scale.ptr), static_cast<uint2 *>(d_x_bf16.ptr),
                        static_cast<const float4 *>(d_residual.ptr),
                        reinterpret_cast<const float4 *>(norm_w), kHidden / 4, kStreams, kEps,
                        static_cast<float4 *>(d_residual.ptr),
                        static_cast<const float4 *>(d_sub_out.ptr), inject,
                        reinterpret_cast<const uint2 *>(inj_w), inject_out);
                    HIP_CHECK(hipGetLastError());
                } else {
                    HIP_CHECK(yuuka::launch_hc_write_norm(
                        static_cast<float *>(d_residual.ptr), static_cast<const float *>(d_sub_out.ptr),
                        inject, norm_w, static_cast<float *>(d_hc_norm.ptr),
                        static_cast<uint16_t *>(d_x_bf16.ptr), kHidden, kStreams, rows, kEps,
                        stream, inj_w, inject_out));
                }
                if (record_ops) HIP_CHECK(hipEventRecord(fevs[ev_idx++], stream));

                launch_down(l, mode == 7, down_tile_m, down_splits);
                if (record_ops) HIP_CHECK(hipEventRecord(fevs[ev_idx++], stream));

                yuuka::launch_hc_scale_silu(
                    static_cast<float *>(d_hc_low.ptr), rows * kRank, 1.0f / float(kStreams), stream);
                HIP_CHECK(hipGetLastError());
                if (record_ops) HIP_CHECK(hipEventRecord(fevs[ev_idx++], stream));

                const uint64_t cast_n4 = (rows * kRank) / 4;
                const unsigned cast_blocks =
                    static_cast<unsigned>(std::min<uint64_t>((cast_n4 - 1) / 256 + 1, 65535));
                cast_f32_to_bf16_vec4_iso<<<cast_blocks, 256, 0, stream>>>(
                    static_cast<uint2 *>(d_x_bf16.ptr), static_cast<const float4 *>(d_hc_low.ptr), cast_n4);
                HIP_CHECK(hipGetLastError());
                if (record_ops) HIP_CHECK(hipEventRecord(fevs[ev_idx++], stream));

                if (mode == 0) {
                    HIP_CHECK(yuuka::launch_hc_up_read_mix(
                        static_cast<float *>(d_sub_in.ptr), static_cast<const uint16_t *>(d_x_bf16.ptr),
                        up_w, static_cast<const float *>(d_hc_norm.ptr),
                        static_cast<float *>(d_hc_gate.ptr), kRank, kHidden, kStreams, rows, stream));
                } else if (mode >= 3) {
                    HIP_CHECK(yuuka::launch_hc_up_read_mix(
                        static_cast<float *>(d_sub_in.ptr), static_cast<const uint16_t *>(d_x_bf16.ptr),
                        up_w, nullptr, static_cast<float *>(d_hc_gate.ptr), kRank, kHidden,
                        kStreams, rows, stream, false, static_cast<const float *>(d_residual.ptr),
                        static_cast<const float *>(d_scale.ptr),
                        static_cast<const float *>(norm_w)));
                } else {
                    if (!yuuka::launch_gemm_bf16_wmma_direct(
                            static_cast<float *>(d_hc_gate.ptr), d_y_scratch.ptr, split_scratch_bytes,
                            d_x_bf16.ptr, up_w, kRank, kWidth, rows, stream)) {
                        std::fprintf(stderr, "mix GEMM failed in fused chain\n");
                        std::exit(2);
                    }
                    HIP_CHECK(hipGetLastError());
                    if (mode == 1) {
                        read_mix_fp32<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
                            static_cast<float *>(d_sub_in.ptr), static_cast<const float *>(d_hc_norm.ptr),
                            static_cast<const float *>(d_hc_gate.ptr), kHidden, kStreams);
                    } else {
                        read_mix_recon<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
                            static_cast<float *>(d_sub_in.ptr), static_cast<const float *>(d_residual.ptr),
                            static_cast<const float *>(d_scale.ptr),
                            static_cast<const float *>(norm_w),
                            static_cast<const float *>(d_hc_gate.ptr), kHidden, kStreams);
                    }
                    HIP_CHECK(hipGetLastError());
                }
                if (record_ops) HIP_CHECK(hipEventRecord(fevs[ev_idx++], stream));
                std::swap(inject, inject_out);
            }
        };

        std::vector<float> wall_samples;
        wall_samples.reserve(reps);
        for (int it = -warmups; it < reps; ++it) {
            HIP_CHECK(hipMemcpyAsync(d_residual.ptr, d_residual_init.ptr,
                                     res_elems * sizeof(float), hipMemcpyDeviceToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_hc_inject.ptr, h_inj.data(),
                                     inj_out_elems * sizeof(float), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipEventRecord(ev_start, stream));
            submit(false);
            HIP_CHECK(hipEventRecord(ev_stop, stream));
            HIP_CHECK(hipEventSynchronize(ev_stop));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
            if (it >= 0) wall_samples.push_back(ms);
        }
        const float wall_med = median_ms(wall_samples);

        HIP_CHECK(hipMemcpyAsync(d_residual.ptr, d_residual_init.ptr,
                                 res_elems * sizeof(float), hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_hc_inject.ptr, h_inj.data(),
                                 inj_out_elems * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        submit(true);
        HIP_CHECK(hipEventSynchronize(fevs.back()));
        double totals[kOpsFused]{};
        double sum_all = 0.0;
        for (int l = 0; l < kLayers; ++l) {
            for (int k = 0; k < kOpsFused; ++k) {
                float ms = 0.0f;
                const int idx = l * kOpsFused + k;
                HIP_CHECK(hipEventElapsedTime(&ms, fevs[idx], fevs[idx + 1]));
                totals[k] += ms;
                sum_all += ms;
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        fused_out[mode].resize(sub_elems);
        HIP_CHECK(hipMemcpy(fused_out[mode].data(), d_sub_in.ptr, sub_elems * sizeof(float),
                            hipMemcpyDeviceToHost));
        std::printf("regime=%s wall_95_ms=%.4f event_sum_ms=%.4f", label, wall_med, sum_all);
        for (int k = 0; k < kOpsFused; ++k) {
            std::printf(" %s=%.4f", fused_names[k], totals[k]);
        }
        std::printf("\n");
    };

    bool packed_chain_exact = true;
    if (packed_down) {
        for (bool packed : {packed_first, !packed_first}) {
            run_fused_chain(packed ? 7 : 3, packed ? "4h_fused_recon_packed_down" : "4d_fused_recon_prod");
        }
        packed_chain_exact = std::memcmp(fused_out[3].data(), fused_out[7].data(),
                                         sub_elems * sizeof(float)) == 0;
        std::printf("packed_chain_reference=%s\n", packed_chain_exact ? "exact" : "MISMATCH");
    } else {
        run_fused_chain(0, "4a_fused_prod");
        run_fused_chain(1, "4b_fused_split");
        run_fused_chain(2, "4c_fused_recon");
        run_fused_chain(3, "4d_fused_recon_prod");
        run_fused_chain(4, "4e_fused_recon_tile128");
        run_fused_chain(5, "4f_fused_recon_split4");
        run_fused_chain(6, "4g_fused_recon_split1");
        for (int mode = 1; mode <= 6; ++mode) {
            const int differ =
                std::memcmp(fused_out[0].data(), fused_out[mode].data(), sub_elems * sizeof(float)) != 0;
            std::printf("fused_mode%d_vs_prod=%s\n", mode, differ ? "MISMATCH" : "exact");
        }
        run_chain(false, true, "3a_chain_std_prod");
        run_chain(false, false, "3a_chain_std_iso");
        run_chain(true, false, "3b_chain_nt_residual");
    }

    for (auto & ev : evs) HIP_CHECK(hipEventDestroy(ev));
    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    HIP_CHECK(hipStreamDestroy(stream));
    return packed_chain_exact ? 0 : 1;
}
