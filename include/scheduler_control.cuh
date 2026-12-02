
#pragma once

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <stdint.h>

// =============================================================
// SCHEDULER CONTROL STATES
// =============================================================

enum SchedulerStatus : int {
    SCHEDULER_IDLE = 0,
    SCHEDULER_RUNNING = 1,
    SCHEDULER_YIELD_REQUESTED = 2,
    SCHEDULER_YIELDED = 3,
    SCHEDULER_COMPLETED = 4,
    SCHEDULER_ERROR = 5
};

// =============================================================
// SCHEDULER CONTROL STRUCTURE
// =============================================================

// Maximum number of workers that one partial yield can report (>= SM count).
#define MAX_RELEASE_SLOTS 128

struct alignas(8) SchedulerControl {

    int yield_requested;
    int status;

    int total_workers;
    int yielded_workers;

    int resume_generation;
    int error_code;

    unsigned long long yield_timestamp;

    // ---- B3/B4 partial yield (appended; all-zero means the feature is unused) ----
    //
    // Live workers = total_workers + helper_workers
    //                - released_workers - yielded_workers
    //
    // lock, release_pending, released_workers, helper_workers and the yielded_workers
    // update that decides "last worker out" are only changed while holding `lock`,
    // so a partial release, a helper joining and a full yield can never race.
    int lock;
    int release_pending;      // host: number of workers to release (partial yield)
    int released_workers;     // workers that exited because of a partial yield
    int helper_workers;       // helper blocks that joined (B4)
    int released_sm[MAX_RELEASE_SLOTS];   // %smid of each released worker
};

// =============================================================
// SYSTEM-SCOPE ATOMIC HELPERS
// =============================================================

// Host and GPU can use these helpers to access the same
// control fields with system-scope atomic operations.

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

// =============================================================
// PARTIAL YIELD AND HELPER JOIN (B3/B4)
// =============================================================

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

// Field access inside the critical section. Values are also read by the host
// while the kernel runs, so use relaxed system-scope atomics (the lock's
// acquire/release gives the ordering between workers).
__device__ inline int control_get(int& field) {
    return cuda::atomic_ref<int, cuda::thread_scope_system>(field)
        .load(cuda::memory_order_relaxed);
}

__device__ inline void control_set(int& field, int value) {
    cuda::atomic_ref<int, cuda::thread_scope_system>(field)
        .store(value, cuda::memory_order_relaxed);
}

// Must be called with the lock held.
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

// Partial yield: called by a worker at a task boundary (it holds no task).
// Returns true if this worker was selected for release and must exit now.
//
// Selection rule: the first `release_pending` workers to reach a task boundary
// are released (idle workers therefore go first, then workers that finish
// their current task soonest). Never released:
//   * the last live worker (so releasing k workers can never empty the kernel
//     and can never trigger "last worker out");
//   * any worker once a full yield is requested (the yield path owns exit).
__device__ inline bool try_partial_release(SchedulerControl* control) {
    cuda::atomic_ref<int, cuda::thread_scope_system>
        pending(control->release_pending);

    // Fast path: nothing to release, do not touch the lock.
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

// B4: a helper block asks to join the running kernel. Returns its unique worker
// slot (>= total_workers), or -1 if it must not join:
//   * the kernel is not RUNNING (finished, yielded or failed): a helper must never
//     run after the main kernel has exited;
//   * a full yield has been requested;
//   * no live worker is left.
#ifdef B2_INJECTION
// B2 fault injection (never compiled into the normal build): when set, every helper
// block claims worker slot 0 instead of a unique slot, so helpers collide with each
// other. Set from the host with cudaMemcpyToSymbol.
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
