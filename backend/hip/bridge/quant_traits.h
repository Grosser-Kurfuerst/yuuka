// Shared quantization descriptor mirrored by tensor/traits.go.
//
// backend/hip/bridge/quant_traits.def is the single list both the native table
// and tests/opbindings' Go consistency check read. A new dtype or route
// alignment is added to that list and to tensor/traits.go together.
#ifndef YUUKA_QUANT_TRAITS_H
#define YUUKA_QUANT_TRAITS_H

#include <stdint.h>

namespace yuuka {

enum class QuantDecode : uint8_t {
    Unsupported = 0,
    Dense,
    Q4,
    Q5,
    Q8,
    KQuant,
    Q2,
    IQ4,
    IQCodebook,
};

struct QuantTrait {
    uint32_t dtype;
    bool cpu_supported;
    bool hip_dense;
    bool hip_moe;
    bool int8_matvec;
    bool int8_digits;
    bool moe_int8_digits;
    bool moe_dp4a;
    bool f16_dense;
    bool f16_expert;
    int64_t block_elements;
    int64_t block_bytes;
    QuantDecode decode;
    const char * codebook;
    int64_t dense_k_align;
    int64_t stream_k_align;
    int64_t mmq_k_align;
    int64_t mmq_n_align;
    int64_t f16_k_align;
    int64_t f16_n_align;
    int64_t f16_min_rows;
    int64_t f16_max_rows;
    int64_t lm_head_min_outputs;
    int64_t moe_k_align;
    int64_t moe_mmq_k_align;
    int64_t moe_mmq_n_align;
    int64_t moe_f16_k_align;
    int64_t moe_f16_n_align;
    int64_t moe_f16_min_rows;
    int64_t moe_dp4a_k_align;
    int64_t moe_dp4a_n_align;
};

// quant_trait returns the descriptor of a packed weight dtype, or nullptr.
const QuantTrait * quant_trait(uint32_t dtype);

} // namespace yuuka

#endif // YUUKA_QUANT_TRAITS_H
