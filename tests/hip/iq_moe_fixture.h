#pragma once

// Packed expert-matrix fixture for the IQ codebook F16 WMMA route tests.
// The reference blocks come from iq_fixture.h; the constructed codebooks cover
// the remaining shapes the route instantiates.

#include "host_ref.h"
#include "iq_fixture.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace yuuka_ref {

inline std::vector<uint8_t> iq_block(uint32_t dtype, int salt) {
    const uint64_t bytes = block_bytes(dtype);
    std::vector<uint8_t> block(size_t(bytes), 0);
    const char * name = nullptr;
    switch (dtype) {
        case YUUKA_DTYPE_IQ2_XXS: name = "IQ2_XXS"; break;
        case YUUKA_DTYPE_IQ2_XS: name = "IQ2_XS"; break;
        case YUUKA_DTYPE_IQ2_S: name = "IQ2_S"; break;
        case YUUKA_DTYPE_IQ3_S: name = "IQ3_S"; break;
        case YUUKA_DTYPE_IQ1_M: name = "IQ1_M"; break;
        default: break;
    }
    if (name != nullptr) {
        block = from_hex(iq_reference_block(name));
        block[0] = uint8_t((block[0] + 7 * salt) & 0xff);
        if (dtype == YUUKA_DTYPE_IQ2_S) {
            for (int i = 0; i < 8; ++i) block[74 + i] = uint8_t(0x0F);
        }
        if (dtype == YUUKA_DTYPE_IQ2_XS) {
            block[4] = uint8_t((block[4] + 11 * salt) & 0xff);
        }
        return block;
    }
    auto put_half = [](uint8_t * dst, float value) {
        const uint16_t half = float_to_half(value);
        dst[0] = uint8_t(half & 0xff);
        dst[1] = uint8_t(half >> 8);
    };
    if (dtype == YUUKA_DTYPE_IQ3_XXS) {
        put_half(block.data(), 0.0005f + 0.00002f * (salt % 7));
        for (int i = 2; i < 66; ++i) {
            block[i] = uint8_t((salt * 13 + i * 5) & 0xff);
        }
        for (int group = 0; group < 8; ++group) {
            uint8_t * aux = block.data() + 66 + group * 4;
            aux[0] = uint8_t((salt * 7 + group * 31 + 1) & 0xff);
            aux[1] = uint8_t((salt * 11 + group * 17 + 3) & 0xff);
            aux[2] = uint8_t((salt * 5 + group * 13 + 7) & 0xff);
            aux[3] = uint8_t(((group + salt) & 0x0f) << 4);
        }
    } else if (dtype == YUUKA_DTYPE_IQ4_XS) {
        put_half(block.data(), 0.0005f + 0.00002f * (salt % 5));
        block[2] = block[3] = 0xAA;
        for (int i = 4; i < 8; ++i) block[i] = 0x11;
        for (int i = 8; i < 136; ++i) {
            block[i] = uint8_t((salt * 19 + i * 7) & 0xff);
        }
    } else if (dtype == YUUKA_DTYPE_IQ4_NL || dtype == YUUKA_DTYPE_Q2_0) {
        put_half(block.data(), 0.0005f + 0.00002f * (salt % 5));
        for (int i = 2; i < 18; ++i) {
            block[i] = uint8_t((salt * 23 + i * 11) & 0xff);
        }
    }
    return block;
}

inline void fill_packed_iq(std::vector<uint8_t> & data, uint32_t dtype,
                           int n_in, int n_out, int seed) {
    const int64_t values = block_values(dtype);
    const uint64_t bytes = block_bytes(dtype);
    const int blocks = int(int64_t(n_in) / values);
    data.resize(size_t(n_out) * size_t(blocks) * size_t(bytes));
    for (int row = 0; row < n_out; ++row) {
        for (int b = 0; b < blocks; ++b) {
            const auto block = iq_block(dtype, seed + row * 3 + b);
            std::memcpy(data.data() + (size_t(row) * blocks + b) * size_t(bytes),
                        block.data(), block.size());
        }
    }
}

inline bool is_iq_dtype(uint32_t dtype) {
    return dtype == YUUKA_DTYPE_IQ2_XXS || dtype == YUUKA_DTYPE_IQ2_XS ||
           dtype == YUUKA_DTYPE_IQ2_S || dtype == YUUKA_DTYPE_IQ3_S ||
           dtype == YUUKA_DTYPE_IQ3_XXS || dtype == YUUKA_DTYPE_IQ4_NL ||
           dtype == YUUKA_DTYPE_IQ4_XS || dtype == YUUKA_DTYPE_IQ1_M ||
           dtype == YUUKA_DTYPE_Q2_0;
}

} // namespace yuuka_ref
