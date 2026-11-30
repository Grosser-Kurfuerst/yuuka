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
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
