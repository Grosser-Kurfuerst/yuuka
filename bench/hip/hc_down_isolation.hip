// 3-way isolation harness for qwen4exp hc_down (10240 -> 320, 512 rows, 95 ops):
//   1. Single weight buffer repeated 95 times (standalone control);
//   2. Rotating across 95 distinct 6.55 MiB weight buffers (622 MiB cold weights);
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

uint16_t host_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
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
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0 && i + 1 < argc) {
            rows = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmups = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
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
    std::printf("device=%s arch=%s rows=%llu layers=%d warmup=%d reps=%d\n",
                prop.name, prop.gcnArchName, static_cast<unsigned long long>(rows),
                kLayers, warmups, reps);

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    const size_t down_elems = size_t(kRank) * kWidth;          // 3,276,800 BF16 = 6.55 MiB
    const size_t up_elems = size_t(kWidth) * kRank;            // 3,276,800 BF16 = 6.55 MiB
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
    DevMem d_up(size_t(kLayers) * up_elems * sizeof(uint16_t));
    DevMem d_inject_w(size_t(kLayers) * inject_elems * sizeof(uint16_t));
    DevMem d_norm_w(size_t(kLayers) * norm_elems * sizeof(float));
    for (int l = 0; l < kLayers; ++l) {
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

    auto run_down_only = [&](bool rotate_weights, const char * label) {
        std::vector<float> samples;
        samples.reserve(reps);
        for (int it = -warmups; it < reps; ++it) {
            HIP_CHECK(hipEventRecord(ev_start, stream));
            for (int l = 0; l < kLayers; ++l) {
                const uint16_t * w = static_cast<const uint16_t *>(d_down.ptr) +
                                     (rotate_weights ? size_t(l) * down_elems : 0);
                if (!yuuka::launch_gemm_bf16_wmma_direct(
                        static_cast<float *>(d_hc_low.ptr), d_y_scratch.ptr, split_scratch_bytes,
                        d_x_bf16.ptr, w, kWidth, kRank, rows, stream)) {
                    std::fprintf(stderr, "launch_gemm_bf16_wmma_direct returned false\n");
                    std::exit(2);
                }
                HIP_CHECK(hipGetLastError());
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

    run_down_only(false, "1_same_weight");
    run_down_only(true, "2_rotate_95_weights");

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

    run_chain(false, true, "3a_chain_std_prod");
    run_chain(false, false, "3a_chain_std_iso");
    run_chain(true, false, "3b_chain_nt_residual");

    for (auto & ev : evs) HIP_CHECK(hipEventDestroy(ev));
    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
