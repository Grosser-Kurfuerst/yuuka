// Wide-WMMA prefill GEMM, the fused SwiGLU epilogue, and the short
// K-quant cell that rounds both operands to F16 before accumulation.

#include "prefill_fixture.h"

namespace {



bool test_gemm_swiglu(yuuka_device * device, yuuka_stream * stream,
                      yuuka_event * event, yuuka_dtype dtype, const char * name,
                      int64_t n_in, int64_t n_out, int64_t rows,
                      std::mt19937 & rng, bool fp16_oracle = false) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = dist(rng);
    std::vector<uint8_t> gate = pack_weights(dtype, rng, n_in, n_out);
    std::vector<uint8_t> up = pack_weights(dtype, rng, n_in, n_out);
    std::vector<float> got(size_t(n_out * (rows + 64)));
    Buffer gb, ub, xb, ob;
    bool ok = alloc(device, gb, gate.size()) && alloc(device, ub, up.size()) &&
              alloc(device, xb, x.size() * 4) &&
              alloc(device, ob, got.size() * sizeof(float)) &&
              upload(gb, gate.data(), gate.size()) &&
              upload(ub, up.data(), up.size()) && upload_vec(xb, x);
    yuuka_plan * plan = nullptr;
    if (ok) ok = check_status(yuuka_plan_create(device, &plan), "fused plan create");
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM_SWIGLU;
        op.buf[0] = gb.buf;
        op.buf[1] = ub.buf;
        op.buf[2] = xb.buf;
        op.buf[3] = ob.buf;
        op.n[0] = uint64_t(n_in);
        op.n[1] = uint64_t(n_out);
        op.n[2] = uint64_t(rows);
        op.u[0] = dtype;
        ok = check_status(yuuka_plan_add(plan, &op), "add fused swiglu");
    }
    ok = ok && check_gemm_partial_output(ob, size_t(n_out * rows), got, [&]() {
        return check_status(yuuka_plan_execute(plan, stream, 0, 0, 1, event), "execute fused") &&
               check_status(yuuka_event_wait(event), "fused wait");
    });
    const DotFn dot = dot_for(dtype);
    if (ok && dot != nullptr) {
        const uint64_t rb = row_bytes(dtype, n_in);
        const auto product = [&](const uint8_t * wrow, const float * xrow) {
            return fp16_oracle ? dot_rounded_kquant(dtype, wrow, xrow, n_in)
                               : dot(wrow, xrow, n_in);
        };
        const double tolerance = fp16_oracle ? 1e-3 : 2e-2;
        double max_abs = 0.0;
        for (int64_t row = 0; row < rows && ok; ++row) {
            for (int64_t col = 0; col < n_out; ++col) {
                const float g = product(gate.data() + col * rb, x.data() + row * n_in);
                const float u = product(up.data() + col * rb, x.data() + row * n_in);
                const float expected = (g / (1.0f + std::exp(-g))) * u;
                const float value = got[size_t(row * n_out + col)];
                const double diff = std::fabs(double(value) - double(expected));
                max_abs = std::max(max_abs, diff);
                if (!std::isfinite(diff) || diff > tolerance * (1.0 + std::fabs(double(expected)))) {
                    std::fprintf(stderr, "%s [%lld,%lld]: got %.6f expected %.6f\n",
                                 name, static_cast<long long>(row),
                                 static_cast<long long>(col), value, expected);
                    ok = false;
                    break;
                }
            }
        }
        std::printf("%s: %s (max abs %.3g)\n", name, ok ? "ok" : "FAILED", max_abs);
    }
    if (plan != nullptr) yuuka_plan_destroy(plan);
    release(ob);
    release(xb);
    release(ub);
    release(gb);
    return ok;
}



// test_gemm_swiglu_f16 compares the F16-output fused SwiGLU op against the
// FP32-output form followed by CAST_F16: both routes must write the same
// round-to-nearest half bytes for every dtype and tile form.
bool test_gemm_swiglu_f16(yuuka_device * device, yuuka_stream * stream,
                          yuuka_event * event, yuuka_dtype dtype, const char * name,
                          int64_t n_in, int64_t n_out, int64_t rows,
                          std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(size_t(n_in * rows));
    for (float & v : x) v = dist(rng);
    std::vector<uint8_t> gate = pack_weights(dtype, rng, n_in, n_out);
    std::vector<uint8_t> up = pack_weights(dtype, rng, n_in, n_out);
    const size_t out_elems = size_t(rows * n_out);
    Buffer gb, ub, xb, f32, h16a, h16b;
    bool ok = alloc(device, gb, gate.size()) && alloc(device, ub, up.size()) &&
              alloc(device, xb, x.size() * 4) &&
              alloc(device, f32, out_elems * 4) &&
              alloc(device, h16a, out_elems * 2) &&
              alloc(device, h16b, out_elems * 2) &&
              upload(gb, gate.data(), gate.size()) &&
              upload(ub, up.data(), up.size()) && upload_vec(xb, x);
    yuuka_plan * split = nullptr;
    yuuka_plan * fused = nullptr;
    if (ok) ok = check_status(yuuka_plan_create(device, &split), "create f16 split plan") &&
                 check_status(yuuka_plan_create(device, &fused), "create f16 fused plan");
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM_SWIGLU;
        op.buf[0] = gb.buf; op.buf[1] = ub.buf; op.buf[2] = xb.buf; op.buf[3] = f32.buf;
        op.n[0] = uint64_t(n_in); op.n[1] = uint64_t(n_out); op.n[2] = uint64_t(rows);
        op.u[0] = dtype;
        ok = check_status(yuuka_plan_add(split, &op), "add f32 swiglu");
        if (ok) {
            yuuka_op cast{};
            cast.code = YUUKA_OP_CAST_F16;
            cast.buf[0] = f32.buf; cast.buf[1] = h16a.buf;
            cast.n[0] = uint64_t(out_elems);
            ok = check_status(yuuka_plan_add(split, &cast), "add cast f16");
        }
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_GEMM_SWIGLU;
        op.flags = YUUKA_OP_FLAG_SWIGLU_OUT_F16;
        op.buf[0] = gb.buf; op.buf[1] = ub.buf; op.buf[2] = xb.buf; op.buf[3] = h16b.buf;
        op.n[0] = uint64_t(n_in); op.n[1] = uint64_t(n_out); op.n[2] = uint64_t(rows);
        op.u[0] = dtype;
        ok = check_status(yuuka_plan_add(fused, &op), "add f16 swiglu");
    }
    ok = ok && execute(split, stream, event, 0) && execute(fused, stream, event, 0);
    std::vector<uint16_t> got_a(out_elems), got_b(out_elems);
    ok = ok && download_vec(h16a, got_a) && download_vec(h16b, got_b);
    if (ok && std::memcmp(got_a.data(), got_b.data(), out_elems * 2) != 0) {
        for (size_t i = 0; i < out_elems; ++i) {
            if (got_a[i] != got_b[i]) {
                std::fprintf(stderr, "%s F16 SwiGLU differs at %zu: %04x vs %04x\n",
                             name, i, unsigned(got_a[i]), unsigned(got_b[i]));
                break;
            }
        }
        ok = false;
    }
    std::printf("%s fused SwiGLU F16 output: %s\n", name, ok ? "ok" : "FAILED");
    if (split != nullptr) yuuka_plan_destroy(split);
    if (fused != nullptr) yuuka_plan_destroy(fused);
    release(h16b); release(h16a); release(f32); release(xb); release(ub); release(gb);
    return ok;
}

// test_silu_mul_f16 checks that SILU_MUL with the F16 output flag matches the
// FP32 result followed by CAST_F16 byte for byte.
bool test_silu_mul_f16(yuuka_device * device, yuuka_stream * stream,
                       yuuka_event * event, int64_t n, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    std::vector<float> gate(static_cast<size_t>(n)), up(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        gate[size_t(i)] = dist(rng);
        up[size_t(i)] = dist(rng);
    }
    Buffer gb, ub, f32, h16a, h16b;
    bool ok = alloc(device, gb, size_t(n) * 4) && alloc(device, ub, size_t(n) * 4) &&
              alloc(device, f32, size_t(n) * 4) &&
              alloc(device, h16a, size_t(n) * 2) &&
              alloc(device, h16b, size_t(n) * 2) &&
              upload_vec(gb, gate) && upload_vec(ub, up);
    yuuka_plan * split = nullptr;
    yuuka_plan * fused = nullptr;
    if (ok) ok = check_status(yuuka_plan_create(device, &split), "create silu f16 split") &&
                 check_status(yuuka_plan_create(device, &fused), "create silu f16 fused");
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_SILU_MUL;
        op.buf[0] = gb.buf; op.buf[1] = ub.buf; op.buf[2] = f32.buf;
        op.n[0] = uint64_t(n);
        ok = check_status(yuuka_plan_add(split, &op), "add silu f32");
        if (ok) {
            yuuka_op cast{};
            cast.code = YUUKA_OP_CAST_F16;
            cast.buf[0] = f32.buf; cast.buf[1] = h16a.buf;
            cast.n[0] = uint64_t(n);
            ok = check_status(yuuka_plan_add(split, &cast), "add silu cast");
        }
    }
    if (ok) {
        yuuka_op op{};
        op.code = YUUKA_OP_SILU_MUL;
        op.flags = YUUKA_OP_FLAG_SILU_OUT_F16;
        op.buf[0] = gb.buf; op.buf[1] = ub.buf; op.buf[2] = h16b.buf;
        op.n[0] = uint64_t(n);
        ok = check_status(yuuka_plan_add(fused, &op), "add silu f16");
    }
    ok = ok && execute(split, stream, event, 0) && execute(fused, stream, event, 0);
    std::vector<uint16_t> got_a(static_cast<size_t>(n)), got_b(static_cast<size_t>(n));
    ok = ok && download_vec(h16a, got_a) && download_vec(h16b, got_b);
    if (ok && std::memcmp(got_a.data(), got_b.data(), size_t(n) * 2) != 0) {
        std::fprintf(stderr, "SILU_MUL F16 output differs\n");
        ok = false;
    }
    std::printf("fused SILU_MUL F16 output: %s\n", ok ? "ok" : "FAILED");
    if (split != nullptr) yuuka_plan_destroy(split);
    if (fused != nullptr) yuuka_plan_destroy(fused);
    release(h16b); release(h16a); release(f32); release(ub); release(gb);
    return ok;
}

bool test_hc_short_tail_wmma(yuuka_device * device, yuuka_stream * stream, yuuka_event * event) {
    constexpr int kWidth = 10240, kRank = 320, kPaddedRows = 32;
    std::mt19937 rng(4187);
    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> wdist(-0.06f, 0.06f);
    std::vector<float> input(size_t(kPaddedRows) * kWidth);
    std::vector<uint16_t> weights(size_t(kRank) * kWidth);
    for (float & value : input) value = xdist(rng);
    for (uint16_t & value : weights) value = bf16_bits(wdist(rng));

    Buffer wb, xb, ob;
    std::vector<float> reference(size_t(kPaddedRows) * kRank);
    std::vector<float> actual(reference.size()), shifted(input.size() + 1);
    bool ok = alloc(device, wb, weights.size() * sizeof(uint16_t)) &&
              alloc(device, xb, shifted.size() * sizeof(float)) &&
              alloc(device, ob, reference.size() * sizeof(float)) && upload_vec(wb, weights);
    for (int rows : {17, 23, 31}) {
        if (!ok) break;
        const size_t valid = size_t(rows) * kRank;
        std::vector<float> padded(input.size());
        std::copy_n(input.data(), size_t(rows) * kWidth, padded.data());
        // The 32-row WMMA call selects the established 32x64 tile.
        ok = upload_vec(xb, padded) &&
            check_status(yuuka_gemm_wmma(stream, ob.buf, xb.buf, wb.buf, kWidth, kRank, kPaddedRows,
                                   YUUKA_DTYPE_BF16, event), "32-row HC WMMA reference") &&
            check_status(yuuka_event_wait(event), "wait for HC WMMA reference") &&
            download_vec(ob, reference) &&
            check_gemm_partial_output(ob, valid, actual, [&]() {
                return check_status(yuuka_gemm_wmma(stream, ob.buf, xb.buf, wb.buf, kWidth, kRank, rows,
                                             YUUKA_DTYPE_BF16, event), "short HC WMMA") &&
                       check_status(yuuka_event_wait(event), "wait for short HC WMMA");
            });
        const auto exact = [&]() {
            return std::all_of(reference.begin(), reference.begin() + valid,
                               [](float v) { return std::isfinite(v); }) &&
                std::memcmp(reference.data(), actual.data(), valid * sizeof(float)) == 0;
        };
        ok = ok && exact();
        if (ok) {
            // A four-byte offset is valid for the staged path and ineligible
            // for the native aligned operand loads.
            std::copy(padded.begin(), padded.end(), shifted.begin() + 1);
            yuuka_plan * plan = nullptr;
            yuuka_op op{};
            op.code = YUUKA_OP_GEMM;
            op.buf[0] = wb.buf; op.buf[1] = xb.buf; op.buf[2] = ob.buf;
            op.off[1] = sizeof(float);
            op.n[0] = kWidth; op.n[1] = kRank; op.n[2] = rows;
            op.u[0] = YUUKA_DTYPE_BF16; op.u[1] = YUUKA_GEMM_PATH_WMMA;
            ok = upload_vec(xb, shifted) && check_status(yuuka_plan_create(device, &plan), "create shifted HC plan") &&
                check_status(yuuka_plan_add(plan, &op), "add shifted HC WMMA") &&
                check_gemm_partial_output(ob, valid, actual, [&]() {
                    return execute(plan, stream, event, 0);
                }) && exact();
            if (plan != nullptr) yuuka_plan_destroy(plan);
        }
        if (!ok) std::fprintf(stderr, "short HC WMMA differs from padded reference at %d rows\n", rows);
    }
    release(ob);
    release(xb);
    release(wb);
    return ok;
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    yuuka_stream * stream = nullptr;
    yuuka_event * event = nullptr;
    if (!check_status(yuuka_stream_create(device, &stream), "stream") ||
        !check_status(yuuka_event_create(device, &event), "event")) {
        return 1;
    }
    if (yuuka_abi_version() != YUUKA_HIP_ABI_VERSION) {
        std::fprintf(stderr, "ABI version mismatch\n");
        return 1;
    }
    bool ok = true;
    ok = test_hc_short_tail_wmma(device, stream, event) && ok;
    std::mt19937 rng(4321);
    const struct {
        yuuka_dtype dtype;
        const char * name;
    } cases[] = {
        {YUUKA_DTYPE_F32, "wmma F32"},
        {YUUKA_DTYPE_F16, "wmma F16"},
        {YUUKA_DTYPE_Q4_0, "wmma Q4_0"},
        {YUUKA_DTYPE_Q5_0, "wmma Q5_0"},
        {YUUKA_DTYPE_Q8_0, "wmma Q8_0"},
        {YUUKA_DTYPE_Q4_K, "wmma Q4_K"},
        {YUUKA_DTYPE_Q5_K, "wmma Q5_K"},
        {YUUKA_DTYPE_Q6_K, "wmma Q6_K"},
    };
    const struct {
        int64_t n_in;
        int64_t n_out;
        int64_t rows;
    } shapes[] = {
        {256, 64, 1},
        {256, 96, 7},
        {512, 128, 16},
        {768, 160, 33},
        {256, 64, 64},
        {512, 128, 70},
        {768, 160, 70},
        {768, 64, 70},
        {512, 128, 128},
    };
    for (const auto & c : cases) {
        for (const auto & s : shapes) {
            ok = test_gemm(device, stream, event, c.dtype, c.name, s.n_in, s.n_out,
                           s.rows, rng) && ok;
        }
    }
    const struct {
        yuuka_dtype dtype;
        const char * name;
    } fused_cases[] = {
        {YUUKA_DTYPE_F32, "fused swiglu F32"},
        {YUUKA_DTYPE_F16, "fused swiglu F16"},
        {YUUKA_DTYPE_IQ4_NL, "fused swiglu IQ4_NL"},
        {YUUKA_DTYPE_IQ4_XS, "fused swiglu IQ4_XS"},
        {YUUKA_DTYPE_Q8_0, "fused swiglu Q8_0"},
        {YUUKA_DTYPE_Q4_K, "fused swiglu Q4_K"},
        {YUUKA_DTYPE_Q5_K, "fused swiglu Q5_K"},
        {YUUKA_DTYPE_Q6_K, "fused swiglu Q6_K"},
    };
    for (const auto & c : fused_cases) {
        const bool rounded_oracle = c.dtype != YUUKA_DTYPE_F32 && c.dtype != YUUKA_DTYPE_F16;
        for (int64_t rows : {33, 70}) {
            ok = test_gemm_swiglu(device, stream, event, c.dtype, c.name, 256, 96,
                                  rows, rng, rounded_oracle) && ok;
        }
    }
    for (const auto & c : fused_cases) {
        for (int64_t rows : {33, 70, 128}) {
            ok = test_gemm_swiglu_f16(device, stream, event, c.dtype, c.name,
                                      512, 128, rows, rng) && ok;
        }
    }
    for (int64_t n : {1, 127, 1024, 65537}) {
        ok = test_silu_mul_f16(device, stream, event, n, rng) && ok;
    }
    for (yuuka_dtype dtype : {YUUKA_DTYPE_Q4_K, YUUKA_DTYPE_Q5_K, YUUKA_DTYPE_Q6_K}) {
        for (int64_t rows : {17, 18, 32, 33, 64, 65, 96, 127}) {
            for (int64_t width : {256, 512}) {
                const int64_t channels = width / 2;
                ok = test_gemm(device, stream, event, dtype, "short K-quant WMMA",
                               width, channels, rows, rng, true) && ok;
                ok = test_gemm_swiglu(device, stream, event, dtype, "short K-quant SwiGLU",
                                      width, channels, rows, rng, true) && ok;
            }
        }
    }
    yuuka_event_destroy(event);
    yuuka_stream_destroy(stream);
    yuuka_device_close(device);
    return ok ? 0 : 1;
}
