#pragma once


#include <cuda_runtime.h>
#include <stdint.h>

struct TaskRecord {
    uint64_t start_ns;
    uint64_t end_ns;
    uint32_t task_id;
    uint32_t step;
    uint32_t launch_id;
    uint32_t sm_id;
    uint32_t worker_id;
    uint32_t reserved;
};
static_assert(sizeof(TaskRecord) == 40, "TaskRecord layout changed; update checker.py");

struct TaskLog {
    uint32_t count;
    uint32_t capacity;
    uint32_t launch_id;
    uint32_t step;
    TaskRecord* records;
};

#ifdef ENABLE_TASK_LOG

__device__ TaskLog* g_task_log = nullptr;

__device__ __forceinline__ uint32_t read_smid() {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
}

__device__ __forceinline__ uint32_t log_task_begin(uint32_t task_id, uint64_t start_ns,
                                                   uint32_t worker_slot = 0xFFFFFFFFu,
                                                   uint32_t launch_offset = 0) {
    TaskLog* log = g_task_log;
    if (log == nullptr) return 0xFFFFFFFFu;

    uint32_t slot = atomicAdd(&log->count, 1u);
    if (slot >= log->capacity) return 0xFFFFFFFFu;

    TaskRecord* r = &log->records[slot];
    r->start_ns  = start_ns;
    r->end_ns    = 0;
    r->task_id   = task_id;
    r->step      = log->step;
    r->launch_id = log->launch_id + launch_offset;
    r->sm_id     = read_smid();
    r->worker_id = (worker_slot == 0xFFFFFFFFu) ? (uint32_t)blockIdx.x : worker_slot;
    r->reserved  = 0;
    return slot;
}

__device__ __forceinline__ void log_task_end(uint32_t slot, uint64_t end_ns) {
    TaskLog* log = g_task_log;
    if (log == nullptr || slot == 0xFFFFFFFFu) return;
    log->records[slot].end_ns = end_ns;
}

#else

__device__ __forceinline__ uint32_t log_task_begin(uint32_t, uint64_t, uint32_t = 0xFFFFFFFFu,
                                                   uint32_t = 0) { return 0xFFFFFFFFu; }
__device__ __forceinline__ void     log_task_end(uint32_t, uint64_t) {}

#endif
