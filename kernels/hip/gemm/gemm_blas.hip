#include "yuuka_kernels.h"

#include <rocblas/rocblas.h>

#include <mutex>

namespace {

// Process-lifetime handle for the existing F16 route.
rocblas_handle cached_handle() {
    static rocblas_handle handle = nullptr;
    static std::once_flag once;
    std::call_once(once, []() {
        if (rocblas_create_handle(&handle) != rocblas_status_success) {
            handle = nullptr;
        }
    });
    return handle;
}

} // namespace

namespace yuuka {

int launch_gemm_blas_f16(float * out, void * out16, const void * x16,
                         const void * w, uint64_t n_in, uint64_t n_out,
                         uint64_t batch, hipStream_t stream) {
    rocblas_handle handle = cached_handle();
    if (handle == nullptr) {
        return -1;
    }
    rocblas_status stream_status = rocblas_set_stream(handle, stream);
    if (stream_status != rocblas_status_success) {
        return static_cast<int>(stream_status);
    }
    // The alpha and beta scalars match the compute type.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // out is row-major [batch, n_out], which is column-major [n_out, batch]
    // with leading dimension n_out. W is [n_out, n_in] row-major, so it is the
    // transposed operand of a column-major [n_in, n_out] matrix.
    //
    // FP32 compute with an FP16 destination keeps the FP32 accumulator, so
    // rocBLAS rounds each output once instead of rounding the running sum after
    // every K step. That FP16 form of the result lands in the caller-owned
    // out16 scratch, and one cast kernel converts it to the FP32 result. FP16
    // compute measured 1.6x faster and is rejected: it moved the prefill logits
    // by 0.305 against the 0.05 gate (docs/benchmarks.md).
    rocblas_status status = rocblas_gemm_ex(
        handle, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(n_out), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(n_in), &alpha,
        w, rocblas_datatype_f16_r, static_cast<rocblas_int>(n_in),
        x16, rocblas_datatype_f16_r, static_cast<rocblas_int>(n_in), &beta,
        out16, rocblas_datatype_f16_r, static_cast<rocblas_int>(n_out),
        out16, rocblas_datatype_f16_r, static_cast<rocblas_int>(n_out),
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (status != rocblas_status_success) {
        return static_cast<int>(status);
    }
    launch_cast_f16_to_f32(out, out16, n_out * batch, stream);
    return 0;
}

int create_gemm_blas_handle(hipStream_t stream, void ** out) {
    rocblas_handle handle = nullptr;
    rocblas_status status = rocblas_create_handle(&handle);
    if (status == rocblas_status_success) {
        status = rocblas_set_stream(handle, stream);
        if (status != rocblas_status_success) {
            const rocblas_status cleanup = rocblas_destroy_handle(handle);
            if (cleanup != rocblas_status_success) return static_cast<int>(cleanup);
        } else {
            *out = handle;
        }
    }
    return static_cast<int>(status);
}

int destroy_gemm_blas_handle(void * handle) {
    return static_cast<int>(rocblas_destroy_handle(static_cast<rocblas_handle>(handle)));
}

int launch_gemm_blas_bf16(void * opaque, float * out, void * scratch, const void * x,
                          const void * w, uint64_t n_in, uint64_t n_out, uint64_t batch,
                          hipStream_t stream) {
    const auto handle = static_cast<rocblas_handle>(opaque);

    const float alpha = 1.0f, beta = 0.0f;
    const auto m = static_cast<rocblas_int>(n_out);
    const auto n = static_cast<rocblas_int>(batch);
    const auto k = static_cast<rocblas_int>(n_in);
    const auto submit = [&](void * dst, rocblas_datatype type) {
        return rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none,
            m, n, k, &alpha, w, rocblas_datatype_bf16_r, k, x, rocblas_datatype_bf16_r, k,
            &beta, dst, type, m, dst, type, m, rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, 0, 0);
    };
    rocblas_status status = submit(out, rocblas_datatype_f32_r);
    if (status == rocblas_status_not_implemented) {
        status = submit(scratch, rocblas_datatype_bf16_r);
        if (status == rocblas_status_success) {
            launch_cast_bf16_to_f32(out, scratch, n_out * batch, stream);
        }
    }
    return static_cast<int>(status);
}

} // namespace yuuka
