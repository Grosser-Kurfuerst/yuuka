#include "yuuka_hip.h"
#include "yuuka_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace yuuka {

// Linked only into this test target.
hipError_t qsa_sparse_f16_lds_for_test(size_t & direct, size_t & staged);

hipError_t launch_qsa_sparse_f16_staged_for_test(
    const float * q, const void * keys, const void * values, float * out,
    const int32_t * table, const int32_t * selected, int heads, int kv_heads,
    int budget, float scale, QSAWindow window, hipStream_t stream);

} // namespace yuuka

namespace {

#define HIP_CHECK(call) do {                                                     \
    const hipError_t status = (call);                                             \
    if (status != hipSuccess) {                                                   \
        std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status));       \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

constexpr int kHeads = 24;
constexpr int kKVHeads = 2;
constexpr int kDim = 256;
constexpr int kRows = 64;
constexpr int kPosition = 7680;
constexpr int kCapacity = kPosition + kRows;
constexpr int kPage = 16;
constexpr int kRatio = 4;
constexpr float kScale = 0.0625f;

template <typename T>
struct DeviceBuffer {
    T * data = nullptr;

    explicit DeviceBuffer(size_t count) { HIP_CHECK(hipMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { HIP_CHECK(hipFree(data)); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer & operator=(const DeviceBuffer &) = delete;

    void upload(const std::vector<T> & host) {
        HIP_CHECK(hipMemcpy(data, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
    }
};

bool check_exact(const DeviceBuffer<float> & q, const DeviceBuffer<uint16_t> & k,
                 const DeviceBuffer<uint16_t> & v, const DeviceBuffer<int32_t> & table,
                 int budget, std::mt19937 & rng, hipStream_t stream) {
    constexpr size_t kRowSize = kHeads * kDim;
    constexpr size_t kOutputCount = kRows * kRowSize;
    constexpr size_t kOutputBytes = kOutputCount * sizeof(float);
    const yuuka::QSAWindow window{kRows, kRatio, kPage, kCapacity, YUUKA_DTYPE_F16,
                                 kPosition - 3, 3, nullptr};
    std::vector<int32_t> selection(size_t(kRows) * budget);
    for (int row = 0; row < kRows; ++row) {
        const int complete = (kPosition + row + 1) / kRatio;
        for (int j = 0; j < budget; ++j) {
            const int lo = j * complete / budget;
            const int hi = (j + 1) * complete / budget;
            selection[size_t(row) * budget + j] = lo + int(rng() % (hi - lo));
        }
    }
    DeviceBuffer<int32_t> selected(selection.size());
    selected.upload(selection);
    DeviceBuffer<float> out(kOutputCount);
    const auto capture = [&](bool staged) {
        HIP_CHECK(hipMemsetAsync(out.data, 0xff, kOutputBytes, stream));
        if (staged) {
            HIP_CHECK(yuuka::launch_qsa_sparse_f16_staged_for_test(
                q.data, k.data, v.data, out.data, table.data, selected.data,
                kHeads, kKVHeads, budget, kScale, window, stream));
        } else {
            HIP_CHECK(yuuka::launch_qsa_attention(
                q.data, k.data, v.data, out.data, table.data, selected.data, nullptr,
                kHeads, kKVHeads, kDim, budget, kScale, window, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> host(kOutputCount);
        HIP_CHECK(hipMemcpy(host.data(), out.data, kOutputBytes, hipMemcpyDeviceToHost));
        return host;
    };
    const auto staged = capture(true);
    const auto direct = capture(false);
    for (size_t i = 0; i < kOutputCount; ++i) {
        if (!std::isfinite(staged[i]) || std::memcmp(&staged[i], &direct[i], sizeof(float)) != 0) {
            std::fprintf(stderr, "F16 QSA budget=%d row=%zu head=%zu col=%zu staged=%a direct=%a\n",
                         budget, i / kRowSize, i % kRowSize / kDim, i % kDim,
                         double(staged[i]), double(direct[i]));
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
        std::fprintf(stderr, "SKIP: no HIP device for sparse F16 QSA\n");
        return 77;
    }
    int device = 0;
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&device));
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0 ||
        (prop.gcnArchName[7] != '\0' && prop.gcnArchName[7] != ':')) {
        std::fprintf(stderr, "SKIP: sparse F16 exact comparison requires gfx1151\n");
        return 77;
    }

    size_t direct_lds = 0, staged_lds = 0;
    HIP_CHECK(yuuka::qsa_sparse_f16_lds_for_test(direct_lds, staged_lds));
    constexpr size_t kQueryLDS = 16 * kDim * sizeof(uint16_t);
    if (direct_lds + kQueryLDS != staged_lds) {
        std::fprintf(stderr, "F16 QSA static LDS: direct=%zu staged=%zu expected reduction=%zu\n",
                     direct_lds, staged_lds, kQueryLDS);
        return 1;
    }

    std::mt19937 rng(2831);
    std::vector<int32_t> pages(kCapacity / kPage);
    std::iota(pages.begin(), pages.end(), 0);
    std::shuffle(pages.begin(), pages.end(), rng);
    std::vector<float> queries(kRows * kHeads * 2 * kDim);
    for (float & x : queries) x = (int(rng() % 32769) - 16384) / 65536.0f;
    std::vector<uint16_t> keys(size_t(kCapacity) * kKVHeads * kDim), values(keys.size());
    const auto half_bits = [&]() {
        const uint32_t bits = rng();
        return uint16_t(0x2800u + (bits & 0x7ffu) + ((bits >> 16) & 0x8000u));
    };
    for (uint16_t & x : keys) x = half_bits();
    for (uint16_t & x : values) x = half_bits();

    DeviceBuffer<int32_t> table(pages.size());
    DeviceBuffer<float> q(queries.size());
    DeviceBuffer<uint16_t> k(keys.size()), v(values.size());
    table.upload(pages);
    q.upload(queries);
    k.upload(keys);
    v.upload(values);
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    // Exercise visible tails 0..3 both after a full score tile and within
    // the final selected tile.
    const bool exact = check_exact(q, k, v, table, 512, rng, stream) &&
                       check_exact(q, k, v, table, 511, rng, stream);
    HIP_CHECK(hipStreamDestroy(stream));
    return exact ? 0 : 1;
}
