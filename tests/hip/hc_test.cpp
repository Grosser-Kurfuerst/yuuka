#include "operator_fixture.h"

#include <limits>

namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void run_case(yuuka_test::Fixture & fixture, int rows, bool graph) {
    using yuuka_test::check;
    using yuuka_test::compare;
    constexpr int hidden = 2560, streams = 4;
    constexpr float eps = 1e-6f, sentinel = 99.0f;
    // Every operand starts at a nonzero, four-byte-aligned offset.
    std::vector<float> src(1 + rows * hidden, sentinel);
    std::vector<float> weight(1 + streams * hidden, sentinel);
    std::vector<float> gate(1 + rows * streams * hidden, sentinel);
    std::vector<float> inject(1 + rows * streams, sentinel);
    std::vector<float> rep(gate.size(), sentinel), normed(gate.size(), sentinel);
    std::vector<float> mixed(src.size(), sentinel);
    for (size_t i = 1; i < src.size(); ++i) src[i] = float(int(i % 47) - 23) * 0.021f;
    for (size_t i = 1; i < weight.size(); ++i) weight[i] = 0.7f + (i % 53) * 0.013f;
    for (size_t i = 1; i < gate.size(); ++i) gate[i] = float(int(i % 61) - 30) * 0.17f;
    for (size_t i = 1; i < inject.size(); ++i) inject[i] = float(int(i % 17) - 8);

    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int c = 0; c < hidden; ++c) {
            const double value = src[1 + r * hidden + c];
            sq += value * value;
        }
        const float scale = float(1.0 / std::sqrt(sq / hidden + eps));
        for (int c = 0; c < hidden; ++c) {
            mixed[1 + r * hidden + c] = 0.0f;
            for (int s = 0; s < streams; ++s) {
                const int idx = 1 + (r * streams + s) * hidden + c;
                rep[idx] = src[1 + r * hidden + c];
                normed[idx] = rep[idx] * scale * weight[1 + s * hidden + c];
                gate[idx] = gate[idx] * 0.25f;
                gate[idx] *= sigmoid(gate[idx]);
                mixed[1 + r * hidden + c] += normed[idx] * sigmoid(gate[idx]) / streams;
            }
        }
    }
    auto residual = rep;
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < streams; ++s) {
            const float blend = 2.0f * sigmoid(inject[1 + r * streams + s] / streams);
            for (int c = 0; c < hidden; ++c) {
                residual[1 + (r * streams + s) * hidden + c] += blend * mixed[1 + r * hidden + c];
            }
        }
    }
    // Upload the pre-SiLU gate and poison all independent outputs.
    auto input_gate = gate;
    for (size_t i = 1; i < gate.size(); ++i) input_gate[i] = float(int(i % 61) - 30) * 0.17f;
    std::vector<float> blank(gate.size(), std::numeric_limits<float>::quiet_NaN());
    blank[0] = sentinel;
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
        op.off[0] = op.off[1] = op.off[2] = sizeof(float);
        op.n[0] = code == YUUKA_OP_HC_SCALE_SILU ? gate.size() - 1 : hidden;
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
    std::printf("HC rows=%d graph=%d: pass\n", rows, int(graph));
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
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
