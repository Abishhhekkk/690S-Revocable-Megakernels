#pragma once

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <stdint.h>


enum SchedulerStatus : int {
    SCHEDULER_IDLE = 0,
    SCHEDULER_RUNNING = 1,
    SCHEDULER_YIELD_REQUESTED = 2,
    SCHEDULER_YIELDED = 3,
    SCHEDULER_COMPLETED = 4,
    SCHEDULER_ERROR = 5
};


#define MAX_RELEASE_SLOTS 128

struct alignas(8) SchedulerControl {

    int yield_requested;
    int status;

    int total_workers;
    int yielded_workers;

    int resume_generation;
    int error_code;

    unsigned long long yield_timestamp;

    int lock;
    int release_pending;
    int released_workers;
    int helper_workers;
    int released_sm[MAX_RELEASE_SLOTS];
};


__host__ __device__ inline void request_scheduler_yield(
    SchedulerControl* control
) {
    cuda::atomic_ref<int, cuda::thread_scope_system> flag(
        control->yield_requested
    );

    flag.store(1, cuda::memory_order_release);
}

__host__ __device__ inline int scheduler_yield_requested(
    SchedulerControl* control
) {
    cuda::atomic_ref<int, cuda::thread_scope_system> flag(
        control->yield_requested
    );

    return flag.load(cuda::memory_order_acquire);
}

__host__ __device__ inline void set_scheduler_status(
    SchedulerControl* control,
    int status
) {
    cuda::atomic_ref<int, cuda::thread_scope_system> state(
        control->status
    );

    state.store(status, cuda::memory_order_release);
}

__host__ __device__ inline int get_scheduler_status(
    SchedulerControl* control
) {
    cuda::atomic_ref<int, cuda::thread_scope_system> state(
        control->status
    );

    return state.load(cuda::memory_order_acquire);
}


__device__ inline void control_lock(SchedulerControl* control) {
    cuda::atomic_ref<int, cuda::thread_scope_system> lock(control->lock);

    int expected = 0;

    while (!lock.compare_exchange_weak(
        expected,
        1,
        cuda::memory_order_acquire,
        cuda::memory_order_relaxed
    )) {
        expected = 0;
    }
}

__device__ inline void control_unlock(SchedulerControl* control) {
    cuda::atomic_ref<int, cuda::thread_scope_system> lock(control->lock);

    lock.store(0, cuda::memory_order_release);
}

__device__ inline int control_get(int& field) {
    return cuda::atomic_ref<int, cuda::thread_scope_system>(field)
        .load(cuda::memory_order_relaxed);
}

__device__ inline void control_set(int& field, int value) {
    cuda::atomic_ref<int, cuda::thread_scope_system>(field)
        .store(value, cuda::memory_order_relaxed);
}

__device__ inline int control_live_workers(SchedulerControl* control) {
    return control_get(control->total_workers)
         + control_get(control->helper_workers)
         - control_get(control->released_workers)
         - control_get(control->yielded_workers);
}

__device__ inline unsigned int control_smid() {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
}

__device__ inline bool try_partial_release(SchedulerControl* control) {
    cuda::atomic_ref<int, cuda::thread_scope_system>
        pending(control->release_pending);

    if (pending.load(cuda::memory_order_relaxed) <= 0) {
        return false;
    }

    bool released = false;

    control_lock(control);

    if (control_get(control->release_pending) > 0 &&
        !scheduler_yield_requested(control) &&
        control_live_workers(control) > 1) {

        int index = control_get(control->released_workers);

        if (index < MAX_RELEASE_SLOTS) {
            control_set(control->released_sm[index], (int)control_smid());
        }

        control_set(control->released_workers, index + 1);
        control_set(control->release_pending,
                    control_get(control->release_pending) - 1);

        released = true;
    }

    control_unlock(control);

    return released;
}

#ifdef B2_INJECTION
__device__ int g_inject_helper_slot0 = 0;
#endif

__device__ inline int try_register_helper(SchedulerControl* control) {
    int slot = -1;

    control_lock(control);

    if (get_scheduler_status(control) == SCHEDULER_RUNNING &&
        !scheduler_yield_requested(control) &&
        control_live_workers(control) > 0) {

        int joined = control_get(control->helper_workers);

        slot = control_get(control->total_workers) + joined;

#ifdef B2_INJECTION
        if (g_inject_helper_slot0) {
            slot = 0;
        }
#endif

        control_set(control->helper_workers, joined + 1);
    }

    control_unlock(control);

    return slot;
}
