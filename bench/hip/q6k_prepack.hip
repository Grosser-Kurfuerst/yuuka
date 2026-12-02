// Benchmark-only Q6_K prepack prototype (P7.2B step 1).
//
// Packs one 128-channel x 128-K tile of a real GGUF Q6_K weight into the
// proposed prefill layout: four 32-value pairs in pair-major order, channels
// ascending, one 32-byte signed-digit vector per (pair, channel) and two FP32
// scale planes per pair. Every value is then compared bitwise with the
// existing q6k_value decoder on the same real bytes; the consumer computes
// scale * digit, which evaluates the same two FP32 multiplies as
// q6k_value's d * sc * (q - 32).
//
// The packed layout costs 40 bytes per 32 weights against the packed GGUF's
// 210 bytes per 256, which is the size trade recorded in the plan.
//
// Usage: yuuka_q6k_prepack --bin <tensor.bin> --n-out N --n-in M
//        [--channel-base 0] [--synthetic]

#include "common.cuh"
#include "quant.cuh"
#include "yuuka_hip.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                           \
    do {                                                                          \
        const hipError_t err__ = (call);                                          \
        if (err__ != hipSuccess) {                                                \
            std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,     \
                         hipGetErrorString(err__));                               \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

constexpr int kChannels = 128;
constexpr int kTileK = 128;
constexpr int kPairs = kTileK / 32;
constexpr int kBlockBytes = 210;
constexpr uint64_t kDigitBytes = uint64_t(kPairs) * kChannels * 32;
constexpr uint64_t kScalePlaneBytes = uint64_t(kPairs) * kChannels * 4;
constexpr uint64_t kPackedBytes = kDigitBytes + 2 * kScalePlaneBytes;

static_assert(kDigitBytes % 16 == 0 && kScalePlaneBytes % 16 == 0,
              "packed slices must be 16-byte aligned");
static_assert(kPackedBytes == 20480, "expected 40 bytes per 32 weights at 128x128");

std::vector<uint8_t> read_file(const std::string & path, uint64_t bytes) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    const std::streamsize size = ifs.tellg();
    if (size < 0 || uint64_t(size) != bytes) {
        std::fprintf(stderr, "size mismatch: %lld != %llu for %s\n",
                     static_cast<long long>(size),
                     static_cast<unsigned long long>(bytes), path.c_str());
        std::exit(1);
    }
    ifs.seekg(0);
    std::vector<uint8_t> data(bytes);
    if (!ifs.read(reinterpret_cast<char *>(data.data()), size)) {
        std::fprintf(stderr, "failed reading %s\n", path.c_str());
        std::exit(1);
    }
    return data;
}

// pack_q6k_tile reproduces the digit order of stage_direct_q6_weights but
// writes the packed pair-major layout instead of the LDS fragment layout.
__global__ void pack_q6k_tile(const uint8_t * w, uint64_t row_bytes, int n0,
                              int64_t k0, uint8_t * packed) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= kPairs * kChannels) {
        return;
    }
    const int pair = task / kChannels;
    const int channel = task % kChannels;
    const uint8_t * row = w + int64_t(n0 + channel) * row_bytes;
    const uint8_t * block = row + (k0 / 256) * kBlockBytes;
    const int segment = static_cast<int>(k0 % 256) / 32 + pair;
    const int half = segment / 4;
    const int region = segment % 4;
    const uint8_t * ql = block + half * 64 + (region & 1) * 32;
    const uint8_t * qh = block + 128 + half * 32;
    int8_t digits[32];
    #pragma unroll
    for (int word = 0; word < 8; ++word) {
        const uint32_t low = (load_u32_pair(ql + 4 * word) >> ((region / 2) * 4)) & 0x0f0f0f0fu;
        const uint32_t high = (load_u32_pair(qh + 4 * word) >> (region * 2)) & 0x03030303u;
        const uint32_t unsigned_digits = (low | (high << 4)) | 0x80808080u;
        const uint32_t biased = unsigned_digits - 0x20202020u;
        const uint32_t signed_digits = biased ^ 0x80808080u;
        #pragma unroll
        for (int byte = 0; byte < 4; ++byte) {
            digits[4 * word + byte] = static_cast<int8_t>((signed_digits >> (8 * byte)) & 0xFFu);
        }
    }
    uint8_t * digit_dst = packed + uint64_t(pair) * kChannels * 32 + uint64_t(channel) * 32;
    std::memcpy(digit_dst, digits, 32);
    const float scale = load_f16_device(block + 208);
    const auto * scales = reinterpret_cast<const int8_t *>(block + 192 + 2 * segment);
    const uint64_t plane = kDigitBytes + uint64_t(pair) * kChannels * 4 + uint64_t(channel) * 4;
    const float lo = scale * static_cast<float>(scales[0]);
    const float hi = scale * static_cast<float>(scales[1]);
    std::memcpy(packed + plane, &lo, sizeof(lo));
    std::memcpy(packed + plane + kScalePlaneBytes, &hi, sizeof(hi));
}

// check_q6k_tile compares every packed value with the existing q6k_value
// decoder on the same bytes.
__global__ void check_q6k_tile(const uint8_t * w, uint64_t row_bytes, int n0,
                               int64_t k0, const uint8_t * packed,
                               uint32_t * mismatches, uint32_t * max_bits) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= kChannels * kTileK) {
        return;
    }
    const int channel = task / kTileK;
    const int j = task % kTileK;
    const uint8_t * row = w + int64_t(n0 + channel) * row_bytes;
    const uint8_t * block = row + (k0 / 256) * kBlockBytes;
    const float ref = q6k_value(block, static_cast<int>(k0 % 256) + j);
    const int pair = j / 32;
    const int within = j % 32;
    const uint64_t digit_off = uint64_t(pair) * kChannels * 32 +
                               uint64_t(channel) * 32 + uint64_t(within);
    const int8_t digit = static_cast<int8_t>(packed[digit_off]);
    const uint64_t plane = kDigitBytes + uint64_t(pair) * kChannels * 4 +
                           uint64_t(channel) * 4;
    const uint64_t scale_off = plane + (within < 16 ? 0 : kScalePlaneBytes);
    float scale = *reinterpret_cast<const float *>(packed + scale_off);
    const float got = scale * static_cast<float>(digit);
    if (__float_as_uint(got) != __float_as_uint(ref)) {
        atomicAdd(mismatches, 1u);
        atomicMax(max_bits, __float_as_uint(fabsf(got - ref)));
    }
}

int run_case(uint8_t * d_w, uint64_t row_bytes, int n0, int64_t k0,
             const char * label) {
    uint8_t * d_packed = nullptr;
    uint32_t * d_bad = nullptr;
    uint32_t * d_max = nullptr;
    HIP_CHECK(hipMalloc(&d_packed, kPackedBytes));
    HIP_CHECK(hipMalloc(&d_bad, sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&d_max, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_packed, 0, kPackedBytes));
    HIP_CHECK(hipMemset(d_bad, 0, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_max, 0, sizeof(uint32_t)));
    const int tasks = kPairs * kChannels;
    pack_q6k_tile<<<(tasks + 127) / 128, 128>>>(d_w, row_bytes, n0, k0, d_packed);
    HIP_CHECK(hipGetLastError());
    const int ctasks = kChannels * kTileK;
    check_q6k_tile<<<(ctasks + 127) / 128, 128>>>(d_w, row_bytes, n0, k0,
                                                 d_packed, d_bad, d_max);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    uint32_t bad = 0;
    uint32_t max_bits = 0;
    HIP_CHECK(hipMemcpy(&bad, d_bad, sizeof(bad), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&max_bits, d_max, sizeof(max_bits), hipMemcpyDeviceToHost));
    float max_abs = 0.0f;
    std::memcpy(&max_abs, &max_bits, sizeof(max_abs));
    std::printf("%s k0=%lld: %s (%u mismatches, max_abs=%.6g)\n", label,
                static_cast<long long>(k0), bad == 0 ? "OK" : "MISMATCH", bad,
                double(max_abs));
    HIP_CHECK(hipFree(d_max));
    HIP_CHECK(hipFree(d_bad));
    HIP_CHECK(hipFree(d_packed));
    return bad == 0 ? 0 : 1;
}

// emit_packed writes every tile of the tensor in the consumer's order:
// channel block ascending, then K block ascending.
int emit_packed(const uint8_t * d_w, uint64_t row_bytes, int n_out, int n_in,
                const char * path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    uint8_t * d_packed = nullptr;
    HIP_CHECK(hipMalloc(&d_packed, kPackedBytes));
    std::vector<uint8_t> tile(kPackedBytes);
    const int tasks = kPairs * kChannels;
    for (int n0 = 0; n0 < n_out; n0 += kChannels) {
        for (int64_t k0 = 0; k0 < n_in; k0 += kTileK) {
            HIP_CHECK(hipMemset(d_packed, 0, kPackedBytes));
            pack_q6k_tile<<<(tasks + 127) / 128, 128>>>(d_w, row_bytes, n0, k0, d_packed);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipMemcpy(tile.data(), d_packed, kPackedBytes,
                                hipMemcpyDeviceToHost));
            ofs.write(reinterpret_cast<const char *>(tile.data()),
                      static_cast<std::streamsize>(kPackedBytes));
        }
    }
    HIP_CHECK(hipFree(d_packed));
    std::printf("emitted %s: %d x %d tiles, %llu bytes\n", path, n_out / kChannels,
                n_in / kTileK,
                static_cast<unsigned long long>(uint64_t(n_out / kChannels) *
                                                uint64_t(n_in / kTileK) * kPackedBytes));
    return ofs ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    std::string bin;
    std::string emit;
    int n_out = 0;
    int n_in = 0;
    int channel_base = 0;
    bool synthetic = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bin") == 0 && i + 1 < argc) {
            bin = argv[++i];
        } else if (std::strcmp(argv[i], "--n-out") == 0 && i + 1 < argc) {
            n_out = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--n-in") == 0 && i + 1 < argc) {
            n_in = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--channel-base") == 0 && i + 1 < argc) {
            channel_base = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--synthetic") == 0) {
            synthetic = true;
        } else if (std::strcmp(argv[i], "--emit") == 0 && i + 1 < argc) {
            emit = argv[++i];
        } else {
            std::fprintf(stderr,
                         "usage: %s --bin <file> --n-out N --n-in M [--channel-base C] "
                         "[--synthetic] [--emit <file>]\n",
                         argv[0]);
        }
    }
    if (n_out <= 0 || n_in <= 0 || n_in % 128 != 0 || n_out % kChannels != 0 ||
        channel_base < 0 || channel_base + kChannels > n_out) {
        std::fprintf(stderr, "invalid shape: n_out=%d n_in=%d channel_base=%d\n",
                     n_out, n_in, channel_base);
        return 2;
    }
    const uint64_t row_bytes = uint64_t(n_in / 256) * kBlockBytes;
    const uint64_t tensor_bytes = uint64_t(n_out) * row_bytes;
    std::vector<uint8_t> host;
    if (synthetic) {
        host.assign(tensor_bytes, 0);
        for (int c = 0; c < n_out; ++c) {
            for (int64_t base = 0; base < n_in; base += 256) {
                uint8_t * block = host.data() + uint64_t(c) * row_bytes + (base / 256) * kBlockBytes;
                for (int b = 0; b < 128; ++b) {
                    block[b] = uint8_t((b + c) & 1 ? 0x00 : 0xFF);
                }
                for (int b = 0; b < 64; ++b) {
                    block[128 + b] = uint8_t((b * 7 + c) & 1 ? 0xFF : 0x00);
                }
                for (int s = 0; s < 16; ++s) {
                    block[192 + s] = uint8_t(s & 1 ? 0x7F : 0x80);
                }
                const uint16_t d = 0x3c00u;  // 1.0 in fp16
                std::memcpy(block + 208, &d, sizeof(d));
            }
        }
    } else {
        host = read_file(bin, tensor_bytes);
    }
    uint8_t * d_w = nullptr;
    HIP_CHECK(hipMalloc(&d_w, tensor_bytes));
    HIP_CHECK(hipMemcpy(d_w, host.data(), tensor_bytes, hipMemcpyHostToDevice));
    int rc = 0;
    if (synthetic) {
        rc |= run_case(d_w, row_bytes, channel_base, 0, "synthetic");
    } else {
        for (int64_t k0 = 0; k0 < n_in; k0 += 128) {
            rc |= run_case(d_w, row_bytes, channel_base, k0, bin.c_str());
        }
    }
    if (!emit.empty()) {
        rc |= emit_packed(d_w, row_bytes, n_out, n_in, emit.c_str());
    }
    HIP_CHECK(hipFree(d_w));
    std::printf("layout: %llu digit bytes + 2 x %llu scale bytes = %llu per %dx%d tile\n",
                static_cast<unsigned long long>(kDigitBytes),
                static_cast<unsigned long long>(kScalePlaneBytes),
                static_cast<unsigned long long>(kPackedBytes), kChannels, kTileK);
    return rc;
}
