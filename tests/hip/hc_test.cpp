#include "operator_fixture.h"

#include <cstring>
#include <limits>

namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void run_case(yuuka_test::Fixture & fixture, int rows, bool graph, int hidden = 2560,
              int offset = 1, int inject_offset = -1) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int streams = 4;
    if (inject_offset < 0) inject_offset = offset;
    constexpr float eps = 1e-6f, sentinel = 99.0f;
    std::vector<float> src(offset + rows * hidden, sentinel);
    std::vector<float> weight(offset + streams * hidden, sentinel);
    std::vector<float> gate(offset + rows * streams * hidden, sentinel);
    std::vector<float> inject(inject_offset + rows * streams, sentinel);
    std::vector<float> rep(gate.size(), sentinel), normed(gate.size(), sentinel);
    std::vector<float> mixed(src.size(), sentinel);
    for (size_t i = offset; i < src.size(); ++i) src[i] = float(int(i % 47) - 23) * 0.021f;
    for (size_t i = offset; i < weight.size(); ++i) weight[i] = 0.7f + (i % 53) * 0.013f;
    for (size_t i = offset; i < gate.size(); ++i) gate[i] = float(int(i % 61) - 30) * 0.17f;
    for (size_t i = inject_offset; i < inject.size(); ++i) inject[i] = float(int(i % 17) - 8);

    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int c = 0; c < hidden; ++c) {
            const double value = src[offset + r * hidden + c];
            sq += value * value;
        }
        const float scale = float(1.0 / std::sqrt(sq / hidden + eps));
        for (int c = 0; c < hidden; ++c) {
            mixed[offset + r * hidden + c] = 0.0f;
            for (int s = 0; s < streams; ++s) {
                const int idx = offset + (r * streams + s) * hidden + c;
                rep[idx] = src[offset + r * hidden + c];
                normed[idx] = rep[idx] * scale * weight[offset + s * hidden + c];
                gate[idx] = gate[idx] * 0.25f;
                gate[idx] *= sigmoid(gate[idx]);
                mixed[offset + r * hidden + c] += normed[idx] * sigmoid(gate[idx]) / streams;
            }
        }
    }
    auto residual = rep;
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < streams; ++s) {
            const float blend = 2.0f * sigmoid(inject[inject_offset + r * streams + s] / streams);
            for (int c = 0; c < hidden; ++c) {
                residual[offset + (r * streams + s) * hidden + c] += blend * mixed[offset + r * hidden + c];
            }
        }
    }
    // Upload the pre-SiLU gate and poison all independent outputs.
    auto input_gate = gate;
    for (size_t i = offset; i < gate.size(); ++i) input_gate[i] = float(int(i % 61) - 30) * 0.17f;
    std::vector<float> blank(gate.size(), std::numeric_limits<float>::quiet_NaN());
    std::fill_n(blank.begin(), offset, sentinel);
    auto * src_buf = fixture.upload(src);
    auto * weight_buf = fixture.upload(weight);
    auto * gate_buf = fixture.upload(input_gate);
    auto * inject_buf = fixture.upload(inject);
    auto * rep_buf = fixture.upload(blank);
    auto * norm_buf = graph ? rep_buf : fixture.upload(blank);
    auto * res_buf = fixture.upload(rep);
    blank.resize(mixed.size());
    auto * mix_buf = fixture.upload(blank);
    auto * plan = fixture.plan();
    const auto add = [&](uint32_t code, yuuka_buffer * a, yuuka_buffer * b, yuuka_buffer * c,
                         float parameter = 0.0f) {
        yuuka_op op{};
        op.code = code;
        op.buf[0] = a;
        op.buf[1] = b;
        op.buf[2] = c;
        op.off[0] = op.off[1] = offset * sizeof(float);
        op.off[2] = (code == YUUKA_OP_HC_WRITE_COMBINE ? inject_offset : offset) * sizeof(float);
        op.n[0] = code == YUUKA_OP_HC_SCALE_SILU ? gate.size() - offset : hidden;
        op.n[1] = streams;
        op.n[2] = rows;
        op.f[0] = parameter;
        check(yuuka_plan_add(plan, &op), "add HC operator");
    };
    add(YUUKA_OP_HC_REPLICATE, src_buf, rep_buf, nullptr);
    add(YUUKA_OP_HC_NORM, rep_buf, weight_buf, norm_buf, eps);
    add(YUUKA_OP_HC_SCALE_SILU, gate_buf, nullptr, nullptr, 0.25f);
    add(YUUKA_OP_HC_READ_MIX, norm_buf, gate_buf, mix_buf);
    add(YUUKA_OP_HC_WRITE_COMBINE, res_buf, mix_buf, inject_buf);
    if (graph) {
        fixture.replay(fixture.capture(plan, fixture.alloc(8)));
    } else {
        fixture.execute(plan);
        compare("HC replicate", fixture.download<float>(rep_buf, rep.size()), rep, 0.0f);
    }
    compare("HC norm", fixture.download<float>(norm_buf, normed.size()), normed, 1e-5f);
    compare("HC scale SiLU", fixture.download<float>(gate_buf, gate.size()), gate, 1e-5f);
    compare("HC read mix", fixture.download<float>(mix_buf, mixed.size()), mixed, 1e-5f);
    compare("HC write combine", fixture.download<float>(res_buf, residual.size()), residual, 1e-5f);
    std::printf("HC rows=%d hidden=%d offset=%d graph=%d: pass\n", rows, hidden, offset, int(graph));
}

void check_norm_order(yuuka_test::Fixture & fixture, int hidden) {
    constexpr int streams = 4, rows = 3;
    std::vector<float> input(rows * streams * hidden), weight(streams * hidden);
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i % 51) - 25) * 0.021f;
    for (size_t i = 0; i < weight.size(); ++i) weight[i] = 0.7f + (i % 53) * 0.013f;
    const auto evaluate = [&](int offset) {
        auto src = input, w = weight;
        src.insert(src.begin(), offset, 99.0f);
        w.insert(w.begin(), offset, 99.0f);
        auto * plan = fixture.plan();
        yuuka_op op{};
        op.code = YUUKA_OP_HC_NORM;
        op.buf[0] = fixture.upload(src);
        op.buf[1] = fixture.upload(w);
        op.buf[2] = fixture.alloc(src.size() * sizeof(float));
        op.off[0] = op.off[1] = op.off[2] = offset * sizeof(float);
        op.n[0] = hidden;
        op.n[1] = streams;
        op.n[2] = rows;
        op.f[0] = 1e-6f;
        yuuka_test::check(yuuka_plan_add(plan, &op), "add norm order test");
        fixture.execute(plan);
        return fixture.download<float>(op.buf[2], src.size());
    };
    const auto vector = evaluate(0), scalar = evaluate(1);
    if (std::memcmp(vector.data(), scalar.data() + 1, input.size() * sizeof(float)) != 0) {
        throw std::runtime_error("HC norm changed the scalar reduction order");
    }
}

void check_write_norm(yuuka_test::Fixture & f, int rows, int hidden, int off) {
    using yuuka_test::check;
    constexpr int streams = 4;
    const size_t size = off + size_t(rows) * streams * hidden;
    std::vector<float> residual(size), output(off + size_t(rows) * hidden),
                       inject(rows * streams), weights(off + streams * hidden);
    for (size_t i = 0; i < residual.size(); ++i) residual[i] = float(int(i % 211) - 105) * 0.0021f;
    for (size_t i = 0; i < output.size(); ++i) output[i] = float(int(i % 179) - 89) * 0.0067f;
    for (size_t i = 0; i < inject.size(); ++i) inject[i] = float(int(i % 71) - 35) * 0.03f;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.7f + (i % 53) * 0.013f;
    auto * sub = f.upload(output);
    auto * gates = f.upload(inject);
    auto * norm_weight = f.upload(weights);
    auto * expected_res = f.upload(residual);
    auto * actual_res = f.upload(residual);
    auto * norm = f.upload(std::vector<float>(size, 99.0f));
    auto * actual = f.upload(std::vector<float>(size, 99.0f));
    auto * rounded = f.upload(std::vector<uint16_t>(size, 0x3333u));
    auto * actual_bf16 = f.upload(std::vector<uint16_t>(size, 0x3333u));
    const auto addr = uint64_t(off) * sizeof(float);
    auto make_op = [&](uint32_t code) {
        yuuka_op op{};
        op.code = code;
        op.n[0] = hidden;
        op.n[1] = streams;
        op.n[2] = rows;
        op.f[0] = 1e-6f;
        return op;
    };
    auto * split = f.plan();
    auto write = make_op(YUUKA_OP_HC_WRITE_COMBINE);
    write.buf[0] = expected_res; write.buf[1] = sub; write.buf[2] = gates;
    write.off[0] = write.off[1] = addr;
    check(yuuka_plan_add(split, &write), "add split HC write");
    auto normalize = make_op(YUUKA_OP_HC_NORM);
    normalize.buf[0] = expected_res; normalize.buf[1] = norm_weight; normalize.buf[2] = norm;
    normalize.off[0] = normalize.off[1] = normalize.off[2] = addr;
    check(yuuka_plan_add(split, &normalize), "add split HC norm");
    yuuka_op cast{};
    cast.code = YUUKA_OP_CAST_BF16;
    cast.buf[0] = norm; cast.buf[1] = rounded;
    cast.off[0] = addr; cast.off[1] = off * sizeof(uint16_t);
    cast.n[0] = size - off;
    check(yuuka_plan_add(split, &cast), "add split HC cast");
    f.execute(split);

    auto * dual = f.plan();
    normalize.buf[2] = actual;
    normalize.buf[3] = actual_bf16;
    normalize.off[3] = off * sizeof(uint16_t);
    check(yuuka_plan_add(dual, &normalize), "add dual HC norm");
    f.execute(dual);
    const auto baseline = f.download<float>(norm, size);
    const auto baseline_bf16 = f.download<uint16_t>(rounded, size);
    auto compare = [&](const char * stage) {
        const auto got = f.download<float>(actual, size);
        if (std::memcmp(got.data(), baseline.data(), size * sizeof(float)) != 0 ||
            f.download<uint16_t>(actual_bf16, size) != baseline_bf16) {
            std::fprintf(stderr, "%s rows=%d hidden=%d off=%d\n", stage, rows, hidden, off);
            yuuka_test::compare("HC FP32 normalization", got, baseline, 0.0f);
            throw std::runtime_error("HC combined norm or BF16 rounding differs");
        }
    };
    compare("HC dual norm");

    auto * fused = f.plan();
    auto op = make_op(YUUKA_OP_HC_WRITE_NORM);
    op.buf[0] = actual_res; op.buf[1] = sub; op.buf[2] = gates;
    op.buf[3] = norm_weight; op.buf[4] = actual; op.buf[5] = actual_bf16;
    op.off[0] = op.off[1] = op.off[3] = op.off[4] = addr;
    op.off[5] = off * sizeof(uint16_t);
    check(yuuka_plan_add(fused, &op), "add fused HC write/norm");
    auto invalid = op;
    invalid.buf[5] = actual;
    invalid.off[5] = addr;
    if (yuuka_plan_add(fused, &invalid) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("overlapping HC output accepted");
    }
    const std::vector<float> norm_poison(size, 99.0f);
    const std::vector<uint16_t> bf16_poison(size, 0x3333u);
    check(yuuka_memcpy_h2d(actual, norm_poison.data(), size * sizeof(float)), "reset fused norm");
    check(yuuka_memcpy_h2d(actual_bf16, bf16_poison.data(), size * sizeof(uint16_t)), "reset fused BF16");
    f.execute(fused);
    yuuka_test::compare("HC residual update", f.download<float>(actual_res, size),
                        f.download<float>(expected_res, size), 0.0f);
    compare("HC fused write/norm");
}

void check_up_mix(yuuka_test::Fixture & f, int rows, int hidden, int rank, int offset) {
    using yuuka_test::check;
    constexpr int streams = 4;
    const int cols = streams * hidden;
    const size_t size = size_t(rows) * cols;
    auto generate = [](size_t count, int off) {
        std::vector<uint16_t> out(count + off);
        for (size_t i = off; i < out.size(); ++i) {
            out[i] = uint16_t(0x3d00 + i % 509);
            if (i % 3 == 0) out[i] |= 0x8000;
        }
        return out;
    };
    const auto packed_input = generate(size_t(rows) * rank, 0);
    auto input = packed_input;
    input.insert(input.begin(), offset, 0x7f80u);
    auto * x = f.upload(input);
    auto * w = f.upload(generate(size_t(cols) * rank, 0));
    std::vector<float> normalized(size);
    for (size_t i = 0; i < size; ++i) normalized[i] = float(int(i % 41) - 20) * 0.031f;
    auto * norm = f.upload(normalized);
    auto * split_gates = f.alloc(size * sizeof(float));
    auto * expected = f.alloc(size_t(rows) * hidden * sizeof(float));
    auto * actual = f.alloc(size_t(rows) * hidden * sizeof(float));
    const std::vector<float> poison(size, 99.0f);
    auto * fallback = f.upload(poison);
    auto * split = f.plan();
    yuuka_op gemm{};
    gemm.code = YUUKA_OP_GEMM;
    gemm.buf[0] = w;
    gemm.buf[1] = offset == 0 ? x : f.upload(packed_input);
    gemm.buf[2] = split_gates;
    gemm.buf[3] = f.alloc(size * sizeof(uint16_t));
    gemm.n[0] = rank; gemm.n[1] = cols; gemm.n[2] = rows;
    gemm.u[0] = YUUKA_DTYPE_BF16; gemm.u[1] = YUUKA_GEMM_PATH_BLAS;
    check(yuuka_plan_add(split, &gemm), "add split HC up");
    yuuka_op mix{};
    mix.code = YUUKA_OP_HC_READ_MIX;
    mix.buf[0] = norm; mix.buf[1] = split_gates; mix.buf[2] = expected;
    mix.n[0] = hidden; mix.n[1] = streams; mix.n[2] = rows;
    check(yuuka_plan_add(split, &mix), "add split HC mix");
    f.execute(split);
    auto * fused = f.plan();
    yuuka_op op{};
    op.code = YUUKA_OP_HC_UP_READ_MIX;
    op.buf[0] = w; op.buf[1] = x; op.buf[2] = norm; op.buf[3] = actual; op.buf[4] = fallback;
    op.off[1] = offset * sizeof(uint16_t);
    op.n[0] = rank; op.n[1] = hidden; op.n[2] = streams; op.n[3] = rows;
    check(yuuka_plan_add(fused, &op), "add fused HC up/mix");
    f.execute(fused);
    yuuka_test::compare("HC up/mix", f.download<float>(actual, size_t(rows) * hidden),
                        f.download<float>(expected, size_t(rows) * hidden), 1e-3f);
#ifdef YUUKA_DIRECT_BF16_WMMA
    if ((offset == 0) != (f.download<float>(fallback, size) == poison)) {
        throw std::runtime_error("HC up/mix used the wrong scratch path");
    }
#endif
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    try {
        yuuka_test::Fixture fixture(device);
        fixture.init();
        run_case(fixture, 1, false);
        run_case(fixture, 19, false);
        run_case(fixture, 1, true);
        run_case(fixture, 19, true);
        for (int rows : {1, 19, 64}) {
            for (int offset : {0, 4}) {
                run_case(fixture, rows, false, 2560, offset);
                run_case(fixture, rows, true, 2560, offset, 1);
            }
        }
        run_case(fixture, 128, false, 2560, 0);
        run_case(fixture, 7, false, 2562, 0);
        check_norm_order(fixture, 2560);
        check_norm_order(fixture, 2564);
        for (int rows : {73, 347, 512}) {
            check_write_norm(fixture, rows, 2560, 0);
        }
        check_write_norm(fixture, 73, 2564, 1);
        for (int rows : {32, 73, 347, 512}) {
            check_up_mix(fixture, rows, 2560, 320, 0);
        }
        check_up_mix(fixture, 32, 256, 64, 1);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
