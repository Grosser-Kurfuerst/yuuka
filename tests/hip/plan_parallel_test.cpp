// Verifies the ABI 49 side-stream plan schedule: ranges execute on the side
// stream between fork/join events, the main stream waits before the join
// operation, serial and parallel execution are bit-identical, profiling keeps
// plan-order timings, and graph capture/replay support both schedules.
#include "yuuka_hip.h"
#include "test_harness.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint64_t kCount = 1;
constexpr uint64_t kBytes = kCount * sizeof(float);

yuuka_op copy_op(yuuka_buffer * dst, yuuka_buffer * src, bool tail = false) {
    yuuka_op op{};
    op.code = YUUKA_OP_COPY;
    op.flags = tail ? YUUKA_OP_FLAG_TAIL : 0u;
    op.buf[0] = dst;
    op.buf[1] = src;
    op.n[0] = kCount;
    return op;
}

yuuka_op add_op(yuuka_buffer * dst, yuuka_buffer * src, bool tail = false) {
    yuuka_op op{};
    op.code = YUUKA_OP_ADD;
    op.flags = tail ? YUUKA_OP_FLAG_TAIL : 0u;
    op.buf[0] = dst;
    op.buf[1] = src;
    op.n[0] = kCount;
    return op;
}

struct buffers {
    yuuka_buffer * a = nullptr;
    yuuka_buffer * b = nullptr;
    yuuka_buffer * c = nullptr;
    yuuka_buffer * d = nullptr;
    yuuka_buffer * main0 = nullptr;
    yuuka_buffer * s1 = nullptr;
    yuuka_buffer * main1 = nullptr;
    yuuka_buffer * t1 = nullptr;
    yuuka_buffer * tail_out = nullptr;
    bool ok = false;
};

bool upload_float(yuuka_buffer * buffer, float value) {
    return yuuka_memcpy_h2d(buffer, &value, sizeof(value)) == YUUKA_OK;
}

buffers create_buffers(context & ctx) {
    buffers b{};
    const auto alloc = [&](yuuka_buffer ** out, float value) {
        *out = upload(ctx, &value, sizeof(value));
        return *out != nullptr;
    };
    b.ok = alloc(&b.a, 1.0f) && alloc(&b.b, 2.0f) && alloc(&b.c, 3.0f) &&
           alloc(&b.d, 4.0f) && alloc(&b.main0, 0.0f) && alloc(&b.s1, 0.0f) &&
           alloc(&b.main1, 0.0f) && alloc(&b.t1, 0.0f) && alloc(&b.tail_out, 0.0f);
    return b;
}

void free_buffers(buffers & b) {
    for (yuuka_buffer ** buffer : {&b.a, &b.b, &b.c, &b.d, &b.main0, &b.s1,
                                   &b.main1, &b.t1, &b.tail_out}) {
        if (*buffer != nullptr) {
            yuuka_buffer_free(*buffer);
            *buffer = nullptr;
        }
    }
}

bool reset_buffers(buffers & b) {
    return upload_float(b.main0, 0.0f) && upload_float(b.s1, 0.0f) &&
           upload_float(b.main1, 0.0f) && upload_float(b.t1, 0.0f) &&
           upload_float(b.tail_out, 0.0f);
}

bool read_float(yuuka_buffer * buffer, float & value) {
    return yuuka_memcpy_d2h(&value, buffer, sizeof(value)) == YUUKA_OK;
}

// build_parallel_plan appends two side ranges and a trailing tail operation:
//   main: main0 = a; main1 = b
//   side1: s1 = c + d
//   join1: main1 += s1
//   main: main1 += a
//   side2: t1 = b + d
//   join2: main1 += t1
//   main: main1 += c
//   tail: tail_out = main1
bool build_plan(yuuka_plan * plan, buffers & b) {
    const auto add = [&](const yuuka_op & op) {
        return yuuka_plan_add(plan, &op) == YUUKA_OK;
    };
    return add(copy_op(b.main0, b.a)) &&             // 0
           add(copy_op(b.s1, b.c)) &&                // 1 side range 1 begin
           add(add_op(b.s1, b.d)) &&                 // 2 side range 1 end
           add(copy_op(b.main1, b.b)) &&             // 3
           add(add_op(b.main1, b.s1)) &&             // 4 join 1
           add(add_op(b.main1, b.a)) &&              // 5
           add(copy_op(b.t1, b.b)) &&                // 6 side range 2 begin
           add(add_op(b.t1, b.d)) &&                 // 7 side range 2 end
           add(add_op(b.main1, b.t1)) &&             // 8 join 2
           add(add_op(b.main1, b.c)) &&              // 9
           add(copy_op(b.tail_out, b.main1, true));  // 10 tail
}

int test_execution_and_graph(context & ctx, buffers & b) {
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    CHECK(build_plan(plan, b));
    CHECK_STATUS(yuuka_plan_add_parallel(plan, 1, 3, 4));
    CHECK_STATUS(yuuka_plan_add_parallel(plan, 6, 8, 8));

    // Serial execution (tail skipped and run) is the reference.
    CHECK(reset_buffers(b));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 0, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    float serial_skip = 0.0f;
    float serial_tail = 0.0f;
    CHECK(read_float(b.main1, serial_skip));
    CHECK(read_float(b.tail_out, serial_tail));
    if (serial_skip != 19.0f || serial_tail != 0.0f) {
        std::fprintf(stderr, "serial skip: main1=%g tail=%g\n", serial_skip, serial_tail);
        return 1;
    }
    CHECK(reset_buffers(b));
    CHECK_STATUS(yuuka_plan_execute(plan, ctx.stream, 0, 0, 1, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    CHECK(read_float(b.main1, serial_tail));
    float tail_value = 0.0f;
    CHECK(read_float(b.tail_out, tail_value));
    if (serial_tail != 19.0f || tail_value != 19.0f) {
        std::fprintf(stderr, "serial tail: main1=%g tail=%g\n", serial_tail, tail_value);
        return 1;
    }

    yuuka_stream * side = nullptr;
    CHECK_STATUS(yuuka_stream_create(ctx.device, &side));
    CHECK_STATUS(yuuka_stream_synchronize(side));

    // Parallel execution must match serial execution bit for bit.
    for (int tail = 0; tail <= 1; ++tail) {
        CHECK(reset_buffers(b));
        CHECK_STATUS(yuuka_plan_execute_parallel(plan, ctx.stream, side, 0, 0, tail, ctx.event));
        CHECK_STATUS(yuuka_event_wait(ctx.event));
        float main1 = 0.0f;
        float tail_out = 0.0f;
        CHECK(read_float(b.main1, main1));
        CHECK(read_float(b.tail_out, tail_out));
        const float want_tail = tail ? 19.0f : 0.0f;
        if (std::memcmp(&main1, &serial_tail, sizeof(float)) != 0 ||
            std::memcmp(&tail_out, &want_tail, sizeof(float)) != 0) {
            std::fprintf(stderr, "parallel tail=%d: main1=%g tail=%g\n", tail, main1, tail_out);
            return 1;
        }
        // A second parallel submission must reproduce the same values.
        if (tail == 0) {
            CHECK_STATUS(yuuka_plan_execute_parallel(plan, ctx.stream, side, 0, 0, tail, ctx.event));
            CHECK_STATUS(yuuka_event_wait(ctx.event));
            float again = 0.0f;
            CHECK(read_float(b.main1, again));
            if (std::memcmp(&again, &main1, sizeof(float)) != 0) {
                std::fprintf(stderr, "parallel repeat mismatch: %g vs %g\n", again, main1);
                return 1;
            }
        }
    }

    // Profiled parallel execution keeps plan order and matches output.
    uint32_t codes[11] = {};
    uint64_t times[11] = {};
    uint64_t count = 0;
    CHECK(reset_buffers(b));
    CHECK_STATUS(yuuka_plan_execute_profiled_parallel(
        plan, ctx.stream, side, 0, 0, 1, codes, times, 11, &count, ctx.event));
    CHECK(count == 11);
    float profiled = 0.0f;
    CHECK(read_float(b.main1, profiled));
    if (std::memcmp(&profiled, &serial_tail, sizeof(float)) != 0) {
        std::fprintf(stderr, "profiled parallel main1=%g want %g\n", profiled, serial_tail);
        return 1;
    }
    const uint32_t want_codes[11] = {
        YUUKA_OP_COPY, YUUKA_OP_COPY, YUUKA_OP_ADD, YUUKA_OP_COPY, YUUKA_OP_ADD,
        YUUKA_OP_ADD, YUUKA_OP_COPY, YUUKA_OP_ADD, YUUKA_OP_ADD, YUUKA_OP_ADD,
        YUUKA_OP_COPY,
    };
    if (std::memcmp(codes, want_codes, sizeof(codes)) != 0) {
        std::fprintf(stderr, "profiled op codes out of plan order\n");
        return 1;
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (times[i] > 1000000000ull) {
            std::fprintf(stderr, "profiled timing %llu is unreasonable: %llu ns\n",
                         static_cast<unsigned long long>(i),
                         static_cast<unsigned long long>(times[i]));
            return 1;
        }
    }

    // Serial graph capture of a plan with ranges runs every op in plan order.
    yuuka_buffer * dyn = upload(ctx, nullptr, 8);
    CHECK(dyn != nullptr);
    yuuka_graph * serial_graph = nullptr;
    CHECK_STATUS(yuuka_graph_create(plan, ctx.stream, dyn, 1, &serial_graph));
    CHECK(reset_buffers(b));
    CHECK_STATUS(yuuka_graph_replay(serial_graph, ctx.stream, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    float serial_replay = 0.0f;
    float serial_tail_out = 0.0f;
    CHECK(read_float(b.main1, serial_replay));
    CHECK(read_float(b.tail_out, serial_tail_out));
    if (std::memcmp(&serial_replay, &serial_tail, sizeof(float)) != 0 ||
        std::memcmp(&serial_tail_out, &tail_value, sizeof(float)) != 0) {
        std::fprintf(stderr, "serial graph replay mismatch: main1=%g tail=%g\n",
                     serial_replay, serial_tail_out);
        return 1;
    }

    // Parallel graph capture must replay the same values.
    yuuka_graph * parallel_graph = nullptr;
    CHECK_STATUS(yuuka_graph_create_parallel(plan, ctx.stream, side, dyn, 1, &parallel_graph));
    CHECK(reset_buffers(b));
    CHECK_STATUS(yuuka_graph_replay(parallel_graph, ctx.stream, ctx.event));
    CHECK_STATUS(yuuka_event_wait(ctx.event));
    float replay = 0.0f;
    float replay_tail = 0.0f;
    CHECK(read_float(b.main1, replay));
    CHECK(read_float(b.tail_out, replay_tail));
    if (std::memcmp(&replay, &serial_tail, sizeof(float)) != 0 ||
        std::memcmp(&replay_tail, &tail_value, sizeof(float)) != 0) {
        std::fprintf(stderr, "parallel graph replay mismatch: main1=%g tail=%g\n",
                     replay, replay_tail);
        return 1;
    }

    yuuka_graph_destroy(parallel_graph);
    yuuka_graph_destroy(serial_graph);
    yuuka_buffer_free(dyn);
    yuuka_stream_destroy(side);
    yuuka_plan_destroy(plan);
    return 0;
}

int test_validation(context & ctx, buffers & b) {
    yuuka_plan * plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &plan));
    CHECK(build_plan(plan, b));
    const auto expect = [&](yuuka_status got, yuuka_status want, const char * what) {
        if (got == want) {
            std::printf("%s: %s\n", what, got == YUUKA_OK ? "accepted" : "rejected");
            return true;
        }
        std::fprintf(stderr, "%s: status %d want %d (%s)\n", what, int(got), int(want),
                     yuuka_last_error());
        return false;
    };
    bool ok = true;
    ok = expect(yuuka_plan_add_parallel(plan, 1, 3, 4), YUUKA_OK,
                "valid parallel range") && ok;
    ok = expect(yuuka_plan_add_parallel(plan, 1, 1, 4), YUUKA_ERR_INVALID_ARGUMENT,
                "empty parallel range") && ok;
    ok = expect(yuuka_plan_add_parallel(plan, 1, 3, 2), YUUKA_ERR_INVALID_ARGUMENT,
                "join before range end") && ok;
    ok = expect(yuuka_plan_add_parallel(plan, 1, 3, 11), YUUKA_ERR_INVALID_ARGUMENT,
                "join past plan end") && ok;
    ok = expect(yuuka_plan_add_parallel(plan, 4, 5, 6), YUUKA_ERR_INVALID_ARGUMENT,
                "range overlapping previous join") && ok;
    ok = expect(yuuka_plan_add_parallel(plan, 6, 8, 8), YUUKA_OK,
                "second ordered range") && ok;
    ok = expect(yuuka_plan_add_parallel(plan, 7, 9, 9), YUUKA_ERR_INVALID_ARGUMENT,
                "range before previous join") && ok;
    ok = expect(yuuka_plan_execute_parallel(plan, ctx.stream, nullptr, 0, 0, 0, nullptr),
                YUUKA_ERR_INVALID_ARGUMENT, "parallel execute null side stream") && ok;
    ok = expect(yuuka_plan_execute_parallel(plan, ctx.stream, ctx.stream, 0, 0, 0, nullptr),
                YUUKA_ERR_INVALID_ARGUMENT, "parallel execute shared stream") && ok;
    ok = expect(yuuka_plan_execute_profiled_parallel(
                    plan, ctx.stream, ctx.stream, 0, 0, 0, nullptr, nullptr, 0, nullptr, nullptr),
                YUUKA_ERR_INVALID_ARGUMENT, "parallel profiled shared stream") && ok;
    yuuka_buffer * dyn = upload(ctx, nullptr, 8);
    if (dyn == nullptr) return 1;
    yuuka_graph * graph = nullptr;
    ok = expect(yuuka_graph_create_parallel(plan, ctx.stream, ctx.stream, dyn, 0, &graph),
                YUUKA_ERR_INVALID_ARGUMENT, "parallel graph shared stream") && ok;
    yuuka_buffer_free(dyn);
    yuuka_plan_destroy(plan);

    // A tail operation cannot be inside a range or be the join operation.
    yuuka_plan * tail_plan = nullptr;
    CHECK_STATUS(yuuka_plan_create(ctx.device, &tail_plan));
    yuuka_op first = copy_op(b.main0, b.a);
    yuuka_op tail = add_op(b.main0, b.b, true);
    const auto append = [&](const yuuka_op & op) {
        return yuuka_plan_add(tail_plan, &op) == YUUKA_OK;
    };
    ok = ok && append(first) && append(tail) && append(first);
    ok = expect(yuuka_plan_add_parallel(tail_plan, 0, 2, 1), YUUKA_ERR_INVALID_ARGUMENT,
                "tail operation inside range") && ok;
    ok = expect(yuuka_plan_add_parallel(tail_plan, 0, 1, 1), YUUKA_ERR_INVALID_ARGUMENT,
                "tail join operation") && ok;
    yuuka_plan_destroy(tail_plan);
    return ok ? 0 : 1;
}

} // namespace

int main() {
    context ctx{};
    if (const int status = setup(ctx); status != 0) {
        return status;
    }
    buffers b = create_buffers(ctx);
    if (!b.ok) {
        std::fprintf(stderr, "buffer setup failed: %s\n", yuuka_last_error());
        free_buffers(b);
        teardown(ctx);
        return 1;
    }
    int status = test_execution_and_graph(ctx, b);
    if (status == 0) {
        status = test_validation(ctx, b);
    }
    free_buffers(b);
    teardown(ctx);
    if (status == 0) {
        std::printf("plan parallel execution and graph capture: pass\n");
    }
    return status;
}
