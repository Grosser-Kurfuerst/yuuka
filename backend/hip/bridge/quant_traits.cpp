// Quantization descriptors shared by the native bridge validators. The rows are
// listed in quant_traits.def so tests/opbindings can compare them with the Go
// tensor descriptor.
#include "quant_traits.h"

#include "yuuka_types.h"

// The native descriptor also lists layout-only GGML dtypes that the device
// headers intentionally omit. Their numeric values are the GGML enum values.
#ifndef YUUKA_DTYPE_Q4_1
#define YUUKA_DTYPE_Q4_1 3u
#endif
#ifndef YUUKA_DTYPE_Q5_1
#define YUUKA_DTYPE_Q5_1 7u
#endif
#ifndef YUUKA_DTYPE_Q8_1
#define YUUKA_DTYPE_Q8_1 9u
#endif
#ifndef YUUKA_DTYPE_Q2_K
#define YUUKA_DTYPE_Q2_K 10u
#endif
#ifndef YUUKA_DTYPE_Q3_K
#define YUUKA_DTYPE_Q3_K 11u
#endif
#ifndef YUUKA_DTYPE_Q8_K
#define YUUKA_DTYPE_Q8_K 15u
#endif
#ifndef YUUKA_DTYPE_IQ1_S
#define YUUKA_DTYPE_IQ1_S 19u
#endif

#define UNSUP Unsupported
#define DENSE Dense
#define KQUANT KQuant
#define IQCODE IQCodebook

namespace yuuka {
namespace {

const QuantTrait kQuantTraits[] = {
#define YUUKA_QUANT_TRAIT(NAME, CPU, HIPD, HIPM, I8M, I8D, MI8, DP4A, F16D, F16E, \
                          BELEM, BBYTES, DECODE, CODEBOOK, DK, SK, MMQK, MMQN,      \
                          F16K, F16N, F16MIN, F16MAX, LMOUT, MOEK, MOEMMQK,         \
                          MOEMMQN, MOEF16K, MOEF16N, MOEF16MIN, DP4AK, DP4AN)       \
    {YUUKA_DTYPE_##NAME, CPU != 0, HIPD != 0, HIPM != 0, I8M != 0, I8D != 0,       \
     MI8 != 0, DP4A != 0, F16D != 0, F16E != 0, BELEM, BBYTES,                     \
     QuantDecode::DECODE, CODEBOOK, DK, SK, MMQK, MMQN, F16K, F16N, F16MIN,         \
     F16MAX, LMOUT, MOEK, MOEMMQK, MOEMMQN, MOEF16K, MOEF16N, MOEF16MIN,            \
     DP4AK, DP4AN},
#include "quant_traits.def"
#undef YUUKA_QUANT_TRAIT
#undef UNSUP
#undef DENSE
#undef KQUANT
#undef IQCODE
};

} // namespace

const QuantTrait * quant_trait(uint32_t dtype) {
    for (const QuantTrait & trait : kQuantTraits) {
        if (trait.dtype == dtype) {
            return &trait;
        }
    }
    return nullptr;
}

} // namespace yuuka
