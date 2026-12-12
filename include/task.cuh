#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

enum TaskState : int {
    TASK_WAITING = 0,
    TASK_READY   = 1,
    TASK_RUNNING = 2,
    TASK_DONE    = 3
};

struct Task {
    int id;

    int remaining_dependencies;

    int state;

    unsigned long long duration;

    int dependent_count;
    int dependents[4];

    unsigned long long start_time;
    unsigned long long end_time;

    int execution_count;
};
