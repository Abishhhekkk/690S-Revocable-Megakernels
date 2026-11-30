
#pragma once

#include "task.cuh"
#include "task_queue.cuh"
#include "scheduler_control.cuh"
#include "task_record.cuh"

// Overridable with -DWATCHDOG_TIMEOUT_NS=... (the B2 fault-injection build uses 0.3 s so a
// deliberately broken run ends quickly, well under the Windows 2 s GPU timeout).
#ifndef WATCHDOG_TIMEOUT_NS
#define WATCHDOG_TIMEOUT_NS 5000000000ULL
#endif

// =============================================================
// GPU GLOBAL TIMER
// =============================================================

__device__ inline unsigned long long get_global_time() {
    unsigned long long time;

    asm volatile(
        "mov.u64 %0, %%globaltimer;"
        : "=l"(time)
    );

    return time;
}

// =============================================================
// INITIALIZE SCHEDULER
// Called only for a fresh execution, never for resume.
// =============================================================

__global__ void initialize_scheduler(
    Task* tasks,
    int num_tasks,
    TaskQueue* queue,
    int* completed_count
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    queue->head = 0;
    queue->tail = 0;
    queue->lock = 0;
    queue->overflow = 0;

    queue->last_progress_time = get_global_time();
    queue->watchdog_triggered = 0;

    *completed_count = 0;

    for (int i = 0; i < num_tasks; i++) {

        tasks[i].state = TASK_WAITING;
        tasks[i].start_time = 0;
        tasks[i].end_time = 0;
        tasks[i].execution_count = 0;

        if (tasks[i].remaining_dependencies == 0) {

            tasks[i].state = TASK_READY;

            if (!enqueue(queue, i)) {
                queue->overflow = 1;
            }
        }
    }
}

// =============================================================
// REGISTER ONE WORKER AS YIELDED
// =============================================================

__device__ inline void register_worker_yield(
    SchedulerControl* control
) {
    cuda::atomic_ref<int, cuda::thread_scope_system>
        status(control->status);

    // B3/B4: "last worker out" must account for workers released by a partial
    // yield and for helper blocks that joined, so it is decided under the
    // control lock: live = total + helpers - released - yielded.
    // With no partial yield and no helpers this is the original rule
    // (the last of total_workers workers reports YIELDED).
    control_lock(control);

    int yielded = control_get(control->yielded_workers) + 1;
    control_set(control->yielded_workers, yielded);

    int live_after = control_live_workers(control);

    // The final worker reports YIELDED only if the
    // scheduler has not already completed or failed.
    if (live_after == 0) {

        int expected = SCHEDULER_RUNNING;

        status.compare_exchange_strong(
            expected,
            SCHEDULER_YIELDED,
            cuda::memory_order_acq_rel,
            cuda::memory_order_acquire
        );
    }

    control_unlock(control);
}

// =============================================================
// PERSISTENT GPU SCHEDULER WITH YIELD SUPPORT
// =============================================================

// The worker loop below is shared by the main kernel (persistent_scheduler) and
// by B4 helper blocks (helper_scheduler); both wrappers follow this function.
// `slot` is the worker's unique slot: blockIdx.x for the main kernel,
// total_workers + k for the k-th helper block.
__device__ void worker_loop(
    Task* tasks,
    int num_tasks,
    TaskQueue* queue,
    int* completed_count,
    SchedulerControl* control,
    int slot
) {
    const bool is_helper = slot >= control->total_workers;

    cuda::atomic_ref<int, cuda::thread_scope_system>
        yield_flag(control->yield_requested);

    cuda::atomic_ref<int, cuda::thread_scope_system>
        scheduler_status(control->status);

    // =========================================================
    // WORKER LOOP
    // =========================================================

    while (atomicAdd(completed_count, 0) < num_tasks) {

        // -----------------------------------------------------
        // 1. CHECK WATCHDOG
        // -----------------------------------------------------

        if (atomicAdd(&queue->watchdog_triggered, 0)) {
            return;
        }

        unsigned long long now = get_global_time();

        unsigned long long last_progress =
            atomicAdd(&queue->last_progress_time, 0ULL);

        // `last_progress` can be newer than `now` (another worker finished a task
        // between the two reads); without the first test the unsigned subtraction
        // wraps around and the watchdog fires spuriously.
        if (now > last_progress &&
            now - last_progress > WATCHDOG_TIMEOUT_NS) {

            atomicExch(&queue->watchdog_triggered, 1);

            scheduler_status.store(
                SCHEDULER_ERROR,
                cuda::memory_order_release
            );

            return;
        }

        // -----------------------------------------------------
        // 2. CHECK FOR YIELD BEFORE DEQUEUE
        // -----------------------------------------------------

        if (yield_flag.load(cuda::memory_order_acquire)) {

            register_worker_yield(control);
            return;
        }

        // -----------------------------------------------------
        // 2b. PARTIAL YIELD (B3): this worker holds no task, so it
        //     can leave without touching queues or dependency
        //     counters. The remaining workers keep running.
        // -----------------------------------------------------

        if (try_partial_release(control)) {
            return;
        }

        // -----------------------------------------------------
        // 3. DEQUEUE A READY TASK
        // -----------------------------------------------------

        int task_id = dequeue(queue);

        if (task_id < 0) {
            continue;
        }

        if (task_id >= num_tasks) {

            scheduler_status.store(
                SCHEDULER_ERROR,
                cuda::memory_order_release
            );

            return;
        }

        Task* task = &tasks[task_id];

        // -----------------------------------------------------
        // 4. CLAIM TASK
        // -----------------------------------------------------

        if (atomicCAS(
                &task->state,
                TASK_READY,
                TASK_RUNNING
            ) != TASK_READY) {

            continue;
        }

        // A host yield may have arrived after the first check
        // or while this worker was claiming the task.
        //
        // Return the unstarted task to the queue.

        if (yield_flag.load(cuda::memory_order_acquire)) {

            atomicExch(&task->state, TASK_READY);

            if (!enqueue(queue, task_id)) {

                scheduler_status.store(
                    SCHEDULER_ERROR,
                    cuda::memory_order_release
                );

                return;
            }

            register_worker_yield(control);
            return;
        }

        // -----------------------------------------------------
        // 5. EXECUTE CURRENT TASK TO COMPLETION
        // -----------------------------------------------------

        atomicAdd(&task->execution_count, 1);

        unsigned long long t_start = get_global_time();
        task->start_time = t_start;
        uint32_t log_slot = log_task_begin((uint32_t)task_id, t_start,
                                           (uint32_t)slot,
                                           is_helper ? 100u : 0u);  // no-op unless ENABLE_TASK_LOG

        unsigned long long start = clock64();

        while (clock64() - start < task->duration) {
            // Simulated task execution.
        }

        unsigned long long t_end = get_global_time();
        task->end_time = t_end;
        log_task_end(log_slot, t_end);  // before dependents are released

        // -----------------------------------------------------
        // 6. MARK TASK COMPLETE
        // -----------------------------------------------------

        __threadfence();

        atomicExch(&task->state, TASK_DONE);

        atomicExch(
            &queue->last_progress_time,
            get_global_time()
        );

        // -----------------------------------------------------
        // 7. UPDATE DEPENDENCY COUNTERS
        // -----------------------------------------------------

        for (int i = 0; i < task->dependent_count; i++) {

            int dependent_id = task->dependents[i];

            int old_value = atomicSub(
                &tasks[dependent_id].remaining_dependencies,
                1
            );

            if (old_value == 1) {

                atomicExch(
                    &tasks[dependent_id].state,
                    TASK_READY
                );

                if (!enqueue(queue, dependent_id)) {

                    scheduler_status.store(
                        SCHEDULER_ERROR,
                        cuda::memory_order_release
                    );

                    return;
                }
            }
        }

        // -----------------------------------------------------
        // 8. UPDATE GLOBAL COMPLETION COUNT
        // -----------------------------------------------------

        int previous_completed =
            atomicAdd(completed_count, 1);

        if (previous_completed + 1 == num_tasks) {

            scheduler_status.store(
                SCHEDULER_COMPLETED,
                cuda::memory_order_release
            );

            return;
        }

        // -----------------------------------------------------
        // 9. CHECK YIELD ON NEXT ITERATION
        // -----------------------------------------------------

        // The worker will check the yield flag before
        // dequeuing another task.
    }
}

// =============================================================
// KERNEL ENTRY POINTS
// =============================================================

// Main persistent kernel: one block per SM, launched cooperatively.
__global__ void persistent_scheduler(
    Task* tasks,
    int num_tasks,
    TaskQueue* queue,
    int* completed_count,
    SchedulerControl* control
) {
    // Preserve the existing shared-memory residency strategy.
    extern __shared__ unsigned char residency_smem[];

    (void)residency_smem;

    // One active worker thread per block.
    if (threadIdx.x != 0) {
        return;
    }

    worker_loop(tasks, num_tasks, queue, completed_count, control,
                (int)blockIdx.x);
}

// B4: small helper launch that restores capacity after a partial yield. It joins
// the same task queue and dependency counters as the main kernel. Launch it with
// the same dynamic shared memory as the main kernel (so it needs a free SM) on a
// non-blocking stream. A helper that cannot join (kernel not RUNNING, full yield
// requested) exits immediately without touching any task.
__global__ void helper_scheduler(
    Task* tasks,
    int num_tasks,
    TaskQueue* queue,
    int* completed_count,
    SchedulerControl* control
) {
    extern __shared__ unsigned char residency_smem[];

    (void)residency_smem;

    if (threadIdx.x != 0) {
        return;
    }

    int slot = try_register_helper(control);

    if (slot < 0) {
        return;
    }

    worker_loop(tasks, num_tasks, queue, completed_count, control, slot);
}

// =============================================================
// PREPARE SCHEDULER FOR RESUME
// Does NOT reset tasks, queue, or completed_count.
// =============================================================

__global__ void prepare_scheduler_resume(
    SchedulerControl* control,
    int num_workers,
    TaskQueue* queue
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {

        // Restart the watchdog clock: the pause between yield and resume is not
        // a stall, and without this a pause longer than the timeout trips it.
        queue->last_progress_time = get_global_time();
        queue->watchdog_triggered = 0;

        control->yielded_workers = 0;
        control->yield_requested = 0;
        control->total_workers = num_workers;

        // B3/B4 bookkeeping starts fresh for the new launch epoch.
        control->lock = 0;
        control->release_pending = 0;
        control->released_workers = 0;
        control->helper_workers = 0;

        control->resume_generation++;
        control->error_code = 0;

        cuda::atomic_ref<int, cuda::thread_scope_system>
            status(control->status);

        status.store(
            SCHEDULER_RUNNING,
            cuda::memory_order_release
        );
    }
}
