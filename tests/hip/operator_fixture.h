#pragma once

#include "yuuka_hip.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace yuuka_test {

inline void check(yuuka_status status, const char * operation) {
    if (status != YUUKA_OK) {
        throw std::runtime_error(std::string(operation) + ": " + yuuka_last_error());
    }
}

struct Fixture {
    explicit Fixture(yuuka_device * device) : device(device) {}
    Fixture(const Fixture &) = delete;
    Fixture & operator=(const Fixture &) = delete;

    ~Fixture() {
        for (auto * graph : graphs) yuuka_graph_destroy(graph);
        for (auto * plan : plans) yuuka_plan_destroy(plan);
        for (auto * buffer : buffers) yuuka_buffer_free(buffer);
        yuuka_event_destroy(event);
        yuuka_stream_destroy(stream);
        yuuka_device_close(device);
    }

    void init() {
        check(yuuka_stream_create(device, &stream), "create stream");
        check(yuuka_event_create(device, &event), "create event");
    }

    yuuka_buffer * alloc(uint64_t bytes) {
        buffers.push_back(nullptr);
        check(yuuka_buffer_alloc(device, bytes, &buffers.back()), "allocate buffer");
        return buffers.back();
    }

    template <typename T>
    yuuka_buffer * upload(const std::vector<T> & data) {
        auto * buffer = alloc(data.size() * sizeof(T));
        check(yuuka_memcpy_h2d(buffer, data.data(), data.size() * sizeof(T)), "upload");
        return buffer;
    }

    template <typename T>
    std::vector<T> download(yuuka_buffer * buffer, size_t count) {
        std::vector<T> result(count);
        check(yuuka_memcpy_d2h(result.data(), buffer, count * sizeof(T)), "download");
        return result;
    }

    yuuka_plan * plan() {
        plans.push_back(nullptr);
        check(yuuka_plan_create(device, &plans.back()), "create plan");
        return plans.back();
    }

    void execute(yuuka_plan * plan, uint32_t position = 0) {
        check(yuuka_plan_execute(plan, stream, 0, position, 1, event), "execute plan");
        check(yuuka_event_wait(event), "wait for plan");
    }

    yuuka_graph * capture(yuuka_plan * plan, yuuka_buffer * dynamic) {
        graphs.push_back(nullptr);
        check(yuuka_graph_create(plan, stream, dynamic, 1, &graphs.back()), "capture graph");
        return graphs.back();
    }

    void replay(yuuka_graph * graph) {
        check(yuuka_graph_replay(graph, stream, event), "replay graph");
        check(yuuka_event_wait(event), "wait for graph");
    }

    yuuka_device * device;
    yuuka_stream * stream = nullptr;
    yuuka_event * event = nullptr;
    std::vector<yuuka_buffer *> buffers;
    std::vector<yuuka_plan *> plans;
    std::vector<yuuka_graph *> graphs;
};

inline void compare(const char * name, const std::vector<float> & got,
                    const std::vector<float> & expected, float tolerance) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!(std::fabs(got[i] - expected[i]) <= tolerance)) {
            std::fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n",
                         name, i, got[i], expected[i]);
            throw std::runtime_error("operator result differs from reference");
        }
    }
}

} // namespace yuuka_test
