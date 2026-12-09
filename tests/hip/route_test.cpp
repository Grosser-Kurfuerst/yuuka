// Pins the ABI 34 route contract: every base opcode plus its route produces the
// same device result as the deprecated variant opcode it replaced, and plan-add
// rejects an unknown route and a nonzero reserved word.
//
// The two arms of each case share every initialized buffer and differ only in
// the dispatched opcode and in the output buffer, so an equal result is the
// strongest available evidence that the route switch reaches the same
// validator and launcher the variant opcode used.
#include "operator_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using yuuka_test::Fixture;
using yuuka_test::check;

yuuka_op op_of(uint32_t code, uint32_t route = 0) {
    yuuka_op op{};
    op.code = code;
    op.route = route;
    return op;
}

void set_bufs(yuuka_op & op, std::initializer_list<yuuka_buffer *> bufs) {
    int slot = 0;
    for (yuuka_buffer * buf : bufs) {
        op.buf[slot++] = buf;
    }
}

// filled returns deterministic finite values; the scale keeps a 256-wide dot
// product well inside the FP32 range.
std::vector<float> filled(size_t count, uint32_t seed, float scale) {
    std::vector<float> out(count);
    uint32_t state = seed;
    for (float & value : out) {
        state = state * 1664525u + 1013904223u;
        value = float(int32_t(state >> 8) % 2001 - 1000) * scale;
    }
    return out;
}

void expect_same(const char * name, const std::vector<uint8_t> & legacy,
                 const std::vector<uint8_t> & routed) {
    if (legacy.size() != routed.size() ||
        std::memcmp(legacy.data(), routed.data(), legacy.size()) != 0) {
        throw std::runtime_error(std::string(name) +
                                 ": the variant and base+route results differ");
    }
    std::printf("%s: identical\n", name);
}

yuuka_plan * one_op_plan(Fixture & f, const yuuka_op & op, const char * what) {
    yuuka_plan * plan = f.plan();
    check(yuuka_plan_add(plan, &op), what);
    return plan;
}

// test_gemv_batch pairs GEMV_BATCH with GEMV route BATCH at the prefill row
// block the planner uses.
void test_gemv_batch(Fixture & f) {
    constexpr uint64_t n_in = 256, n_out = 2, batch = 2;
    const uint64_t out_bytes = n_out * batch * sizeof(float);
    yuuka_buffer * w = f.upload(filled(size_t(n_in * n_out), 11, 1e-3f));
    yuuka_buffer * x = f.upload(filled(size_t(n_in * batch), 12, 1e-3f));
    yuuka_buffer * out_variant = f.alloc(out_bytes);
    yuuka_buffer * out_route = f.alloc(out_bytes);

    yuuka_op legacy = op_of(YUUKA_OP_GEMV_BATCH);
    set_bufs(legacy, {w, x, out_variant});
    legacy.n[0] = n_in;
    legacy.n[1] = n_out;
    legacy.n[2] = batch;
    legacy.u[0] = YUUKA_DTYPE_F32;

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_GEMV;
    routed.route = YUUKA_ROUTE_GEMV_BATCH;
    routed.buf[2] = out_route;

    f.execute(one_op_plan(f, legacy, "add GEMV_BATCH"));
    f.execute(one_op_plan(f, routed, "add GEMV route BATCH"));
    expect_same("GEMV route BATCH",
                f.download<uint8_t>(out_variant, out_bytes),
                f.download<uint8_t>(out_route, out_bytes));
}

// test_rmsnorm_batch pairs RMSNORM_BATCH with RMSNORM route BATCH.
void test_rmsnorm_batch(Fixture & f) {
    constexpr uint64_t cols = 64, rows = 2;
    const uint64_t count = cols * rows;
    const uint64_t bytes = count * sizeof(float);
    yuuka_buffer * src = f.upload(filled(size_t(count), 21, 1e-3f));
    yuuka_buffer * weight = f.upload(filled(size_t(cols), 22, 1e-2f));
    yuuka_buffer * out_variant = f.alloc(bytes);
    yuuka_buffer * out_route = f.alloc(bytes);

    yuuka_op legacy = op_of(YUUKA_OP_RMSNORM_BATCH);
    set_bufs(legacy, {src, weight, out_variant});
    legacy.n[0] = cols;
    legacy.n[1] = rows;
    legacy.n[2] = cols;
    legacy.n[3] = cols;
    legacy.f[0] = 1e-6f;

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_RMSNORM;
    routed.route = YUUKA_ROUTE_RMSNORM_BATCH;
    routed.buf[2] = out_route;

    f.execute(one_op_plan(f, legacy, "add RMSNORM_BATCH"));
    f.execute(one_op_plan(f, routed, "add RMSNORM route BATCH"));
    expect_same("RMSNORM route BATCH",
                f.download<uint8_t>(out_variant, bytes),
                f.download<uint8_t>(out_route, bytes));
}

// test_rmsnorm_heads_batch pairs RMSNORM_HEADS_BATCH with RMSNORM_HEADS route
// BATCH over a strided [rows, heads, stride] layout.
void test_rmsnorm_heads_batch(Fixture & f) {
    constexpr uint64_t size = 16, heads = 2, stride = 32, rows = 2;
    const uint64_t count = rows * heads * stride;
    const uint64_t bytes = count * sizeof(float);
    yuuka_buffer * src = f.upload(filled(size_t(count), 31, 1e-3f));
    yuuka_buffer * weight = f.upload(filled(size_t(size), 32, 1e-2f));
    yuuka_buffer * out_variant = f.alloc(bytes);
    yuuka_buffer * out_route = f.alloc(bytes);

    yuuka_op legacy = op_of(YUUKA_OP_RMSNORM_HEADS_BATCH);
    set_bufs(legacy, {src, weight, out_variant});
    legacy.n[0] = size;
    legacy.n[1] = heads;
    legacy.n[2] = stride;
    legacy.n[3] = rows;
    legacy.f[0] = 1e-6f;

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_RMSNORM_HEADS;
    routed.route = YUUKA_ROUTE_RMSNORM_HEADS_BATCH;
    routed.buf[2] = out_route;

    f.execute(one_op_plan(f, legacy, "add RMSNORM_HEADS_BATCH"));
    f.execute(one_op_plan(f, routed, "add RMSNORM_HEADS route BATCH"));
    expect_same("RMSNORM_HEADS route BATCH",
                f.download<uint8_t>(out_variant, bytes),
                f.download<uint8_t>(out_route, bytes));
}

// test_rope_batch pairs ROPE_BATCH with ROPE route BATCH at a nonzero execute
// position so the dynamic position path is exercised.
void test_rope_batch(Fixture & f) {
    constexpr uint64_t heads = 2, stride = 32, head_dim = 16, rot = 16, rows = 2;
    constexpr uint64_t row_stride = heads * stride;
    const uint64_t count = rows * row_stride;
    const uint64_t bytes = count * sizeof(float);
    yuuka_buffer * data_variant = f.upload(filled(size_t(count), 41, 1e-3f));
    yuuka_buffer * data_route = f.upload(filled(size_t(count), 41, 1e-3f));

    yuuka_op legacy = op_of(YUUKA_OP_ROPE_BATCH);
    legacy.buf[0] = data_variant;
    legacy.n[0] = heads;
    legacy.n[1] = stride;
    legacy.n[2] = head_dim;
    legacy.n[3] = rot;
    legacy.n[4] = rows;
    legacy.n[5] = row_stride;
    legacy.f[0] = 10000.0f;

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_ROPE;
    routed.route = YUUKA_ROUTE_ROPE_BATCH;
    routed.buf[0] = data_route;

    f.execute(one_op_plan(f, legacy, "add ROPE_BATCH"), 3);
    f.execute(one_op_plan(f, routed, "add ROPE route BATCH"), 3);
    expect_same("ROPE route BATCH",
                f.download<uint8_t>(data_variant, bytes),
                f.download<uint8_t>(data_route, bytes));
}

// test_embedding_batch pairs EMBEDDING_BATCH with EMBEDDING route BATCH.
void test_embedding_batch(Fixture & f) {
    constexpr uint64_t cols = 8, rows = 2, vocab = 4;
    const uint64_t row_bytes = cols * sizeof(float);
    const uint64_t out_bytes = rows * cols * sizeof(float);
    yuuka_buffer * table = f.upload(filled(size_t(vocab * cols), 51, 1e-2f));
    yuuka_buffer * tokens = f.upload<int32_t>({1, 3});
    yuuka_buffer * out_variant = f.alloc(out_bytes);
    yuuka_buffer * out_route = f.alloc(out_bytes);

    yuuka_op legacy = op_of(YUUKA_OP_EMBEDDING_BATCH);
    set_bufs(legacy, {table, out_variant, tokens});
    legacy.n[0] = cols;
    legacy.n[1] = rows;
    legacy.n[2] = row_bytes;
    legacy.n[3] = vocab;
    legacy.u[0] = YUUKA_DTYPE_F32;

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_EMBEDDING;
    routed.route = YUUKA_ROUTE_EMBEDDING_BATCH;
    routed.buf[1] = out_route;

    f.execute(one_op_plan(f, legacy, "add EMBEDDING_BATCH"));
    f.execute(one_op_plan(f, routed, "add EMBEDDING route BATCH"));
    expect_same("EMBEDDING route BATCH",
                f.download<uint8_t>(out_variant, out_bytes),
                f.download<uint8_t>(out_route, out_bytes));
}

// test_kv_write_batch pairs KV_WRITE_BATCH with KV_WRITE route BATCH on the
// dense cache.
void test_kv_write_batch(Fixture & f) {
    constexpr uint64_t kv_dim = 8, rows = 2, capacity = 4;
    const uint64_t cache_bytes = capacity * kv_dim * sizeof(float);
    yuuka_buffer * k = f.upload(filled(size_t(rows * kv_dim), 61, 1e-3f));
    yuuka_buffer * v = f.upload(filled(size_t(rows * kv_dim), 62, 1e-3f));
    yuuka_buffer * k_cache_variant = f.alloc(cache_bytes);
    yuuka_buffer * v_cache_variant = f.alloc(cache_bytes);
    yuuka_buffer * k_cache_route = f.alloc(cache_bytes);
    yuuka_buffer * v_cache_route = f.alloc(cache_bytes);

    yuuka_op legacy = op_of(YUUKA_OP_KV_WRITE_BATCH);
    set_bufs(legacy, {k, v, k_cache_variant, v_cache_variant});
    legacy.n[0] = kv_dim;
    legacy.n[1] = rows;
    legacy.u[0] = capacity;

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_KV_WRITE;
    routed.route = YUUKA_ROUTE_KV_WRITE_BATCH;
    routed.buf[2] = k_cache_route;
    routed.buf[3] = v_cache_route;

    f.execute(one_op_plan(f, legacy, "add KV_WRITE_BATCH"));
    f.execute(one_op_plan(f, routed, "add KV_WRITE route BATCH"));
    expect_same("KV_WRITE route BATCH, keys",
                f.download<uint8_t>(k_cache_variant, cache_bytes),
                f.download<uint8_t>(k_cache_route, cache_bytes));
    expect_same("KV_WRITE route BATCH, values",
                f.download<uint8_t>(v_cache_variant, cache_bytes),
                f.download<uint8_t>(v_cache_route, cache_bytes));
}

// test_kv_write_paged pairs both paged KV write opcodes with the KV_WRITE
// PAGED and PAGED_BATCH routes.
void test_kv_write_paged(Fixture & f) {
    constexpr uint64_t kv_dim = 8, capacity = 8, block_size = 4, blocks = 2;
    const uint64_t pool_bytes = blocks * block_size * kv_dim * sizeof(float);
    yuuka_buffer * table = f.upload<int32_t>({0, 1});

    {   // One row at position 1.
        yuuka_buffer * k = f.upload(filled(size_t(kv_dim), 71, 1e-3f));
        yuuka_buffer * v = f.upload(filled(size_t(kv_dim), 72, 1e-3f));
        yuuka_buffer * k_pool_variant = f.alloc(pool_bytes);
        yuuka_buffer * v_pool_variant = f.alloc(pool_bytes);
        yuuka_buffer * k_pool_route = f.alloc(pool_bytes);
        yuuka_buffer * v_pool_route = f.alloc(pool_bytes);

        yuuka_op legacy = op_of(YUUKA_OP_KV_WRITE_PAGED);
        set_bufs(legacy, {k, v, k_pool_variant, v_pool_variant, table});
        legacy.n[0] = kv_dim;
        legacy.u[0] = block_size;
        legacy.u[1] = capacity;
        legacy.u[2] = YUUKA_DTYPE_F32;

        yuuka_op routed = legacy;
        routed.code = YUUKA_OP_KV_WRITE;
        routed.route = YUUKA_ROUTE_KV_WRITE_PAGED;
        routed.buf[2] = k_pool_route;
        routed.buf[3] = v_pool_route;

        f.execute(one_op_plan(f, legacy, "add KV_WRITE_PAGED"), 1);
        f.execute(one_op_plan(f, routed, "add KV_WRITE route PAGED"), 1);
        expect_same("KV_WRITE route PAGED, keys",
                    f.download<uint8_t>(k_pool_variant, pool_bytes),
                    f.download<uint8_t>(k_pool_route, pool_bytes));
        expect_same("KV_WRITE route PAGED, values",
                    f.download<uint8_t>(v_pool_variant, pool_bytes),
                    f.download<uint8_t>(v_pool_route, pool_bytes));
    }
    {   // Two rows at position 2.
        yuuka_buffer * k = f.upload(filled(size_t(2 * kv_dim), 73, 1e-3f));
        yuuka_buffer * v = f.upload(filled(size_t(2 * kv_dim), 74, 1e-3f));
        yuuka_buffer * k_pool_variant = f.alloc(pool_bytes);
        yuuka_buffer * v_pool_variant = f.alloc(pool_bytes);
        yuuka_buffer * k_pool_route = f.alloc(pool_bytes);
        yuuka_buffer * v_pool_route = f.alloc(pool_bytes);

        yuuka_op legacy = op_of(YUUKA_OP_KV_WRITE_BATCH_PAGED);
        set_bufs(legacy, {k, v, k_pool_variant, v_pool_variant, table});
        legacy.n[0] = kv_dim;
        legacy.n[1] = 2;
        legacy.u[0] = block_size;
        legacy.u[1] = capacity;
        legacy.u[2] = YUUKA_DTYPE_F32;

        yuuka_op routed = legacy;
        routed.code = YUUKA_OP_KV_WRITE;
        routed.route = YUUKA_ROUTE_KV_WRITE_PAGED_BATCH;
        routed.buf[2] = k_pool_route;
        routed.buf[3] = v_pool_route;

        f.execute(one_op_plan(f, legacy, "add KV_WRITE_BATCH_PAGED"), 2);
        f.execute(one_op_plan(f, routed, "add KV_WRITE route PAGED_BATCH"), 2);
        expect_same("KV_WRITE route PAGED_BATCH, keys",
                    f.download<uint8_t>(k_pool_variant, pool_bytes),
                    f.download<uint8_t>(k_pool_route, pool_bytes));
        expect_same("KV_WRITE route PAGED_BATCH, values",
                    f.download<uint8_t>(v_pool_variant, pool_bytes),
                    f.download<uint8_t>(v_pool_route, pool_bytes));
    }
}

// test_attention_paged pairs ATTENTION_PAGED with ATTENTION route PAGED.
void test_attention_paged(Fixture & f) {
    constexpr uint64_t heads = 1, kv_heads = 1, head_dim = 8, kv_dim = 8;
    constexpr uint64_t capacity = 8, block_size = 4, blocks = 2, score_stride = 8;
    const uint64_t out_bytes = heads * head_dim * sizeof(float);
    const uint64_t score_bytes = heads * score_stride * sizeof(float);
    yuuka_buffer * table = f.upload<int32_t>({0, 1});
    yuuka_buffer * k_pool = f.upload(filled(size_t(blocks * block_size * kv_dim), 81, 1e-2f));
    yuuka_buffer * v_pool = f.upload(filled(size_t(blocks * block_size * kv_dim), 82, 1e-2f));
    yuuka_buffer * q = f.upload(filled(size_t(heads * 2 * head_dim), 83, 1e-2f));
    yuuka_buffer * out_variant = f.alloc(out_bytes);
    yuuka_buffer * out_route = f.alloc(out_bytes);
    yuuka_buffer * scores_variant = f.alloc(score_bytes);
    yuuka_buffer * scores_route = f.alloc(score_bytes);

    yuuka_op legacy = op_of(YUUKA_OP_ATTENTION_PAGED);
    set_bufs(legacy, {q, k_pool, v_pool, out_variant, scores_variant, table});
    legacy.n[0] = kv_heads;
    legacy.n[1] = heads;
    legacy.n[2] = head_dim;
    legacy.n[3] = kv_dim;
    legacy.n[4] = score_stride;
    legacy.u[0] = block_size;
    legacy.u[1] = capacity;
    legacy.u[2] = YUUKA_DTYPE_F32;
    legacy.f[0] = 1.0f / std::sqrt(float(head_dim));

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_ATTENTION;
    routed.route = YUUKA_ROUTE_ATTENTION_PAGED;
    routed.buf[3] = out_route;
    routed.buf[4] = scores_route;

    f.execute(one_op_plan(f, legacy, "add ATTENTION_PAGED"), 3);
    f.execute(one_op_plan(f, routed, "add ATTENTION route PAGED"), 3);
    expect_same("ATTENTION route PAGED, output",
                f.download<uint8_t>(out_variant, out_bytes),
                f.download<uint8_t>(out_route, out_bytes));
    expect_same("ATTENTION route PAGED, scores",
                f.download<uint8_t>(scores_variant, score_bytes),
                f.download<uint8_t>(scores_route, score_bytes));
}

// test_attention_prefill_paged pairs ATTENTION_PREFILL_PAGED with
// ATTENTION_PREFILL route PAGED on a two-row chunk.
void test_attention_prefill_paged(Fixture & f) {
    constexpr uint64_t heads = 4, kv_heads = 1, head_dim = 64, kv_dim = 64;
    constexpr uint64_t rows = 2, capacity = 8, block_size = 4, blocks = 2;
    const uint64_t pool_count = blocks * block_size * kv_dim;
    const uint64_t q_count = rows * heads * 2 * head_dim;
    const uint64_t out_count = rows * heads * head_dim;
    const uint64_t out_bytes = out_count * sizeof(float);
    yuuka_buffer * table = f.upload<int32_t>({0, 1});
    yuuka_buffer * k_pool = f.upload(filled(size_t(pool_count), 91, 1e-2f));
    yuuka_buffer * v_pool = f.upload(filled(size_t(pool_count), 92, 1e-2f));
    yuuka_buffer * q = f.upload(filled(size_t(q_count), 93, 1e-2f));
    yuuka_buffer * out_variant = f.alloc(out_bytes);
    yuuka_buffer * out_route = f.alloc(out_bytes);

    yuuka_op legacy = op_of(YUUKA_OP_ATTENTION_PREFILL_PAGED);
    set_bufs(legacy, {q, k_pool, v_pool, out_variant, table});
    legacy.n[0] = kv_heads;
    legacy.n[1] = heads;
    legacy.n[2] = head_dim;
    legacy.n[3] = kv_dim;
    legacy.n[4] = rows;
    legacy.n[5] = 0;
    legacy.u[0] = block_size;
    legacy.u[1] = capacity;
    legacy.u[2] = YUUKA_DTYPE_F32;
    legacy.f[0] = 1.0f / std::sqrt(float(head_dim));

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_ATTENTION_PREFILL;
    routed.route = YUUKA_ROUTE_ATTENTION_PREFILL_PAGED;
    routed.buf[3] = out_route;

    f.execute(one_op_plan(f, legacy, "add ATTENTION_PREFILL_PAGED"));
    f.execute(one_op_plan(f, routed, "add ATTENTION_PREFILL route PAGED"));
    expect_same("ATTENTION_PREFILL route PAGED",
                f.download<uint8_t>(out_variant, out_bytes),
                f.download<uint8_t>(out_route, out_bytes));
}

// test_moe_route_selected pairs MOE_ROUTE_SELECTED with MOE_ROUTE route
// SELECTED: the ids and normalized weights must be bit-identical.
void test_moe_route_selected(Fixture & f) {
    constexpr uint64_t experts = 64, used = 8;
    const uint64_t ids_bytes = used * sizeof(int32_t);
    const uint64_t weights_bytes = used * sizeof(float);
    yuuka_buffer * logits = f.upload(filled(size_t(experts), 101, 1e-2f));
    yuuka_buffer * ids_variant = f.alloc(ids_bytes);
    yuuka_buffer * weights_variant = f.alloc(weights_bytes);
    yuuka_buffer * ids_route = f.alloc(ids_bytes);
    yuuka_buffer * weights_route = f.alloc(weights_bytes);

    yuuka_op legacy = op_of(YUUKA_OP_MOE_ROUTE_SELECTED);
    set_bufs(legacy, {logits, ids_variant, weights_variant});
    legacy.n[0] = 1;
    legacy.n[1] = experts;
    legacy.n[2] = used;

    yuuka_op routed = legacy;
    routed.code = YUUKA_OP_MOE_ROUTE;
    routed.route = YUUKA_ROUTE_MOE_ROUTE_SELECTED;
    routed.buf[1] = ids_route;
    routed.buf[2] = weights_route;

    f.execute(one_op_plan(f, legacy, "add MOE_ROUTE_SELECTED"));
    f.execute(one_op_plan(f, routed, "add MOE_ROUTE route SELECTED"));
    expect_same("MOE_ROUTE route SELECTED, ids",
                f.download<uint8_t>(ids_variant, ids_bytes),
                f.download<uint8_t>(ids_route, ids_bytes));
    expect_same("MOE_ROUTE route SELECTED, weights",
                f.download<uint8_t>(weights_variant, weights_bytes),
                f.download<uint8_t>(weights_route, weights_bytes));
}

// test_rejections pins the two plan-add guards the route mechanism adds: an
// unknown route fails before any buffer check, and the reserved word must be
// zero.
void test_rejections(Fixture & f) {
    struct route_probe {
        const char * name;
        uint32_t code;
        uint32_t route;
    };
    const route_probe probes[] = {
        {"GEMV", YUUKA_OP_GEMV, 0xFFFFFFFFu},
        {"GEMV cross-family", YUUKA_OP_GEMV, 2u},
        {"RMSNORM", YUUKA_OP_RMSNORM, 0xFFFFFFFFu},
        {"RMSNORM_HEADS", YUUKA_OP_RMSNORM_HEADS, 0xFFFFFFFFu},
        {"ROPE", YUUKA_OP_ROPE, 0xFFFFFFFFu},
        {"EMBEDDING", YUUKA_OP_EMBEDDING, 0xFFFFFFFFu},
        {"KV_WRITE", YUUKA_OP_KV_WRITE, 0xFFFFFFFFu},
        {"ATTENTION", YUUKA_OP_ATTENTION, 0xFFFFFFFFu},
        {"ATTENTION_PREFILL", YUUKA_OP_ATTENTION_PREFILL, 0xFFFFFFFFu},
        {"MOE_ROUTE", YUUKA_OP_MOE_ROUTE, 0xFFFFFFFFu},
    };
    for (const route_probe & probe : probes) {
        yuuka_plan * plan = f.plan();
        yuuka_op op = op_of(probe.code, probe.route);
        if (yuuka_plan_add(plan, &op) != YUUKA_ERR_UNSUPPORTED) {
            throw std::runtime_error(std::string(probe.name) + " accepted an unknown route");
        }
        const char * message = yuuka_last_error();
        if (message == nullptr || std::strstr(message, "route") == nullptr) {
            throw std::runtime_error(std::string(probe.name) +
                                     " rejected the route without naming it");
        }
        std::printf("%s unknown route: rejected\n", probe.name);
    }

    yuuka_buffer * buf = f.alloc(256);
    yuuka_op op = op_of(YUUKA_OP_RMSNORM);
    set_bufs(op, {buf, buf, buf});
    op.n[0] = 8;
    op.f[0] = 1e-6f;
    yuuka_plan * plan = f.plan();
    check(yuuka_plan_add(plan, &op), "RMSNORM with a zero reserved word");
    op.reserved = 1;
    if (yuuka_plan_add(plan, &op) != YUUKA_ERR_INVALID_ARGUMENT) {
        throw std::runtime_error("plan-add accepted a nonzero reserved word");
    }
    std::printf("nonzero reserved word: rejected\n");
}

} // namespace

int main() {
    yuuka_device * device = nullptr;
    if (yuuka_device_open(0, &device) != YUUKA_OK) {
        std::fprintf(stderr, "SKIP: no HIP device: %s\n", yuuka_last_error());
        return 77;
    }
    try {
        Fixture fixture(device);
        fixture.init();
        test_gemv_batch(fixture);
        test_rmsnorm_batch(fixture);
        test_rmsnorm_heads_batch(fixture);
        test_rope_batch(fixture);
        test_embedding_batch(fixture);
        test_kv_write_batch(fixture);
        test_kv_write_paged(fixture);
        test_attention_paged(fixture);
        test_attention_prefill_paged(fixture);
        test_moe_route_selected(fixture);
        test_rejections(fixture);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    std::printf("ABI 34 route equivalence: pass\n");
    return 0;
}
