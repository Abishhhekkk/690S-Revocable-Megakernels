// B3/B4 test: partial yield and capacity restore on the toy megakernel.
//
//   toy_partial_yield [--mode M] [--chains C] [--layers L] [--task-cycles N]
//                     [--release K] [--delay-ms D] [--pause-ms P] [--urgent-cycles U] [--prefix P]
//
// The workload is C independent chains of L dependent tasks (a "background
// decode"). While it runs, the host asks for K workers to be released, a stub
// urgent kernel runs on the freed SMs, and the helper kernel then restores
// capacity. Modes:
//
//   partial              release K -> urgent kernel -> helper restore -> finish
//   full_during_partial  release K -> urgent kernel running -> FULL yield -> resume
//   helper_then_full     release K -> urgent -> helper launch + immediate FULL yield -> resume
//   race_full            release K and FULL yield requested back to back -> resume
//   full_yield           no partial yield: one FULL yield, then resume (B2 baseline)
//   repeated_yield       --yields N full yields, each followed by a resume (B2)
//   over_release         ask for MORE releases than there are workers: exactly
//                        num_sms-1 must be released (the last worker is never
//                        released), then urgent kernel + helper restore as in `partial`
//
// B2 fault injection (only in a build with -DB2_INJECTION): --inject NAME corrupts
// scheduler state while the kernel is stopped (or, for helper_slot0, changes how
// helpers pick their slot). The run must then be reported as FAILED by this
// program AND by tools/checker.py. See tools/run_b2_suite.py.
//   lost_task      drop a queued READY task                -> chain stalls, watchdog
//   stale_counter  raise a waiting task's dependency count -> never becomes ready
//   early_task     make a not-yet-ready task READY + queue -> dependency violation
//   dup_exec       re-queue an already DONE task           -> executes twice
//   helper_slot0   all helpers claim worker slot 0         -> overlapping slot
//   dup_enqueue    queue a READY task twice  (TOLERATED: the CAS gate hides it,
//                  so this run must still PASS - a no-false-positive test)
//
// Every mode must end with all tasks executed exactly once. The task log is
// written to <prefix>_log.bin / <prefix>_graph.json for tools/checker.py.
//
// Build with logging on (the default): -DENABLE_TASK_LOG=ON.

#ifndef ENABLE_TASK_LOG
#error "partial_yield_test needs -DENABLE_TASK_LOG=ON (the checker needs the task log)"
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <cuda/atomic>

#include "task.cuh"
#include "task_queue.cuh"
#include "scheduler.cuh"
#include "scheduler_control.cuh"

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            fprintf(stderr,                                   \
                "\nCUDA ERROR at %s:%d\n"                     \
                "Call: %s\n"                                  \
                "Message: %s\n",                              \
                __FILE__, __LINE__, #call,                    \
                cudaGetErrorString(err));                     \
            exit(EXIT_FAILURE);                               \
        }                                                     \
    } while (0)

// =============================================================
// STUB URGENT KERNEL
// =============================================================

struct UrgentRecord {
    unsigned long long start_ns;
    unsigned long long end_ns;
    unsigned int sm_id;
    unsigned int pad;
};

// Stands in for the real urgent kernel (Part D1). It is launched with the same
// dynamic shared memory as the persistent kernel, so a block can only run on an
// SM that has no persistent worker, i.e. on an SM freed by the partial yield.
__global__ void urgent_stub(UrgentRecord* records,
                            unsigned long long cycles) {

    extern __shared__ unsigned char urgent_smem[];

    (void)urgent_smem;

    if (threadIdx.x != 0) {
        return;
    }

    UrgentRecord r;

    r.start_ns = get_global_time();
    r.sm_id = read_smid();
    r.pad = 0;

    unsigned long long start = clock64();

    while (clock64() - start < cycles) {
        // Simulated urgent work.
    }

    r.end_ns = get_global_time();

    records[blockIdx.x] = r;
}

// =============================================================
// HOST HELPERS
// =============================================================

struct Args {
    std::string mode = "partial";
    std::string prefix = "partial";
    int chains = 32;
    int layers = 24;
    unsigned long long task_cycles = 10000000ULL;
    int release = 0;                         // 0 = num_sms - 8
    int delay_ms = 40;
    int pause_ms = 0;   // host pause between a full yield and its resume
    unsigned long long urgent_cycles = 20000000ULL;
    int yields = 3;                          // repeated_yield: number of full yields
    std::string inject = "";                 // B2 fault injection (needs -DB2_INJECTION)
};

static Args parse_args(int argc, char** argv) {
    Args a;

    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", k.c_str());
                exit(EXIT_FAILURE);
            }
            return argv[++i];
        };

        if (k == "--mode") a.mode = next();
        else if (k == "--prefix") a.prefix = next();
        else if (k == "--chains") a.chains = atoi(next());
        else if (k == "--layers") a.layers = atoi(next());
        else if (k == "--task-cycles") a.task_cycles = strtoull(next(), nullptr, 10);
        else if (k == "--release") a.release = atoi(next());
        else if (k == "--delay-ms") a.delay_ms = atoi(next());
        else if (k == "--pause-ms") a.pause_ms = atoi(next());
        else if (k == "--urgent-cycles") a.urgent_cycles = strtoull(next(), nullptr, 10);
        else if (k == "--yields") a.yields = atoi(next());
        else if (k == "--inject") a.inject = next();
        else {
            fprintf(stderr, "unknown argument: %s\n", k.c_str());
            exit(EXIT_FAILURE);
        }
    }

    return a;
}

static void write_control_int(SchedulerControl* device_control,
                              size_t offset,
                              int value,
                              cudaStream_t stream) {

    CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<char*>(device_control) + offset,
        &value,
        sizeof(int),
        cudaMemcpyHostToDevice,
        stream
    ));

    CUDA_CHECK(cudaStreamSynchronize(stream));
}

static SchedulerControl read_control(SchedulerControl* device_control,
                                     cudaStream_t stream) {
    SchedulerControl host{};

    CUDA_CHECK(cudaMemcpyAsync(
        &host,
        device_control,
        sizeof(SchedulerControl),
        cudaMemcpyDeviceToHost,
        stream
    ));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    return host;
}

static double ms_between(std::chrono::steady_clock::time_point a,
                         std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static bool g_ok = true;

static void check(bool condition, const char* what) {
    printf("  [%s] %s\n", condition ? "ok" : "FAIL", what);

    if (!condition) {
        g_ok = false;
    }
}

#ifdef B2_INJECTION
// =============================================================
// B2 FAULT INJECTION (host side, kernel stopped)
// =============================================================
// Corrupts the scheduler state between a yield and the resume, the way a buggy
// yield/resume implementation would. Nothing here exists in the normal build.

static void inject_fault(const std::string& name, int layers,
                         Task* device_tasks, int num_tasks, TaskQueue* device_queue) {

    TaskQueue q{};
    std::vector<Task> t(num_tasks);

    CUDA_CHECK(cudaMemcpy(&q, device_queue, sizeof(TaskQueue), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(t.data(), device_tasks, sizeof(Task) * num_tasks,
                          cudaMemcpyDeviceToHost));

    auto push = [&](int id) {
        q.tasks[q.tail % MAX_TASKS] = id;
        q.tail++;
    };

    int victim = -1;

    if (name == "lost_task") {
        if (q.head < q.tail) {
            victim = q.tasks[q.head % MAX_TASKS];
            q.head++;                       // the entry vanishes, task stays READY
        }
    } else if (name == "dup_enqueue") {
        if (q.head < q.tail) {
            victim = q.tasks[q.head % MAX_TASKS];
            push(victim);                   // same READY task queued twice
        }
    } else if (name == "dup_exec") {
        for (int i = 0; i < num_tasks; i++) {
            if (t[i].state == TASK_DONE) {
                victim = i;
                break;
            }
        }
        if (victim >= 0) {
            t[victim].state = TASK_READY;   // a finished task is queued again
            push(victim);
        }
    } else if (name == "early_task" || name == "stale_counter") {
        // successor of a queued task: not ready yet (still waits for that task)
        for (unsigned long long i = q.head; i < q.tail; i++) {
            int id = q.tasks[i % MAX_TASKS];
            if (id % layers != layers - 1 && t[id + 1].state == TASK_WAITING) {
                victim = id + 1;
                break;
            }
        }
        if (victim >= 0) {
            if (name == "early_task") {
                t[victim].state = TASK_READY;   // runs before its dependency finished
                if (q.head == 0) {
                    fprintf(stderr, "ERROR: queue head is 0, cannot insert at the front\n");
                    exit(EXIT_FAILURE);
                }
                // put it at the FRONT so it starts together with its predecessor
                q.head--;
                q.tasks[q.head % MAX_TASKS] = victim;
            } else {
                t[victim].remaining_dependencies += 1;   // never reaches zero
            }
        }
    }

    if (victim < 0) {
        fprintf(stderr, "ERROR: could not find a task to corrupt for --inject %s "
                        "(yield came too early/late?)\n", name.c_str());
        exit(EXIT_FAILURE);
    }

    printf("\n[B2] injected fault '%s' on task %d while the kernel was stopped\n",
           name.c_str(), victim);

    CUDA_CHECK(cudaMemcpy(device_queue, &q, sizeof(TaskQueue), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_tasks, t.data(), sizeof(Task) * num_tasks,
                          cudaMemcpyHostToDevice));
}
#endif

// =============================================================
// MAIN
// =============================================================

int main(int argc, char** argv) {

    Args args = parse_args(argc, argv);

    const bool mode_partial = args.mode == "partial";
    const bool mode_full_during = args.mode == "full_during_partial";
    const bool mode_helper_full = args.mode == "helper_then_full";
    const bool mode_race = args.mode == "race_full";
    const bool mode_over = args.mode == "over_release";
    const bool mode_full_only = args.mode == "full_yield";
    const bool mode_repeated = args.mode == "repeated_yield";
    const bool mode_plain_yield = mode_full_only || mode_repeated;

    if (!mode_partial && !mode_full_during && !mode_helper_full && !mode_race &&
        !mode_over && !mode_plain_yield) {
        fprintf(stderr, "unknown --mode %s\n", args.mode.c_str());
        return EXIT_FAILURE;
    }

    // ---------------------------------------------------------
    // device and launch configuration
    // ---------------------------------------------------------

    int device = 0;

    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop{};

    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    const int num_sms = prop.multiProcessorCount;

    int cooperative_supported = 0;

    CUDA_CHECK(cudaDeviceGetAttribute(
        &cooperative_supported, cudaDevAttrCooperativeLaunch, device));

    if (!cooperative_supported) {
        fprintf(stderr, "ERROR: Cooperative launch is not supported.\n");
        return EXIT_FAILURE;
    }

    int k = args.release > 0 ? args.release : std::max(1, num_sms - 8);

    if (k < 1 || k > num_sms - 1) {
        fprintf(stderr, "--release must be in [1, %d]\n", num_sms - 1);
        return EXIT_FAILURE;
    }

    if (!args.inject.empty()) {
#ifndef B2_INJECTION
        fprintf(stderr, "--inject needs a build with -DB2_INJECTION "
                        "(target toy_partial_yield_b2)\n");
        return EXIT_FAILURE;
#else
        const std::string& n = args.inject;
        const bool known = n == "lost_task" || n == "stale_counter" ||
                           n == "early_task" || n == "dup_exec" ||
                           n == "helper_slot0" || n == "dup_enqueue";
        if (!known) {
            fprintf(stderr, "unknown --inject %s\n", n.c_str());
            return EXIT_FAILURE;
        }
        if (n == "helper_slot0" && !mode_partial) {
            fprintf(stderr, "--inject helper_slot0 needs --mode partial\n");
            return EXIT_FAILURE;
        }
        if (n != "helper_slot0" && !mode_plain_yield) {
            fprintf(stderr, "--inject %s needs --mode full_yield or repeated_yield\n",
                    n.c_str());
            return EXIT_FAILURE;
        }
#endif
    }

    if (args.yields < 1) {
        fprintf(stderr, "--yields must be >= 1\n");
        return EXIT_FAILURE;
    }

    // over_release asks for more than can be released; only num_sms-1 may leave.
    const int k_request = mode_over ? num_sms + 3 : k;

    if (mode_over) {
        k = num_sms - 1;     // from here on: number of workers expected to be released
    }

    if (args.chains < 1 || args.chains >= MAX_TASKS) {
        fprintf(stderr, "--chains must be in [1, %d] (queue capacity)\n",
                MAX_TASKS - 1);
        return EXIT_FAILURE;
    }

    printf("GPU: %s, %d SMs | mode=%s chains=%d layers=%d release=%d\n",
           prop.name, num_sms, args.mode.c_str(),
           args.chains, args.layers, k);

    // ---------------------------------------------------------
    // task graph: `chains` independent chains of `layers` tasks
    // ---------------------------------------------------------

    const int num_tasks = args.chains * args.layers;

    std::vector<Task> host_tasks(num_tasks);

    memset(host_tasks.data(), 0, sizeof(Task) * num_tasks);

    for (int c = 0; c < args.chains; c++) {
        for (int l = 0; l < args.layers; l++) {

            int id = c * args.layers + l;

            Task& t = host_tasks[id];

            t.id = id;
            t.remaining_dependencies = (l == 0) ? 0 : 1;
            t.duration = args.task_cycles;
            t.dependent_count = (l + 1 < args.layers) ? 1 : 0;

            if (l + 1 < args.layers) {
                t.dependents[0] = id + 1;
            }
        }
    }

    // ---------------------------------------------------------
    // device memory
    // ---------------------------------------------------------

    Task* device_tasks = nullptr;
    TaskQueue* device_queue = nullptr;
    int* device_completed = nullptr;
    SchedulerControl* device_control = nullptr;
    UrgentRecord* device_urgent = nullptr;

    CUDA_CHECK(cudaMalloc(&device_tasks, sizeof(Task) * num_tasks));
    CUDA_CHECK(cudaMalloc(&device_queue, sizeof(TaskQueue)));
    CUDA_CHECK(cudaMalloc(&device_completed, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&device_control, sizeof(SchedulerControl)));
    CUDA_CHECK(cudaMalloc(&device_urgent, sizeof(UrgentRecord) * num_sms));
    CUDA_CHECK(cudaMemset(device_urgent, 0, sizeof(UrgentRecord) * num_sms));

    CUDA_CHECK(cudaMemcpy(device_tasks, host_tasks.data(),
                          sizeof(Task) * num_tasks,
                          cudaMemcpyHostToDevice));

    // task log (B1)
    const uint32_t LOG_CAPACITY = 4096;

    if ((uint32_t)num_tasks * 2 > LOG_CAPACITY) {
        fprintf(stderr, "too many tasks for the %u-record log\n", LOG_CAPACITY);
        return EXIT_FAILURE;
    }

    TaskRecord* device_records = nullptr;
    TaskLog* device_log = nullptr;

    CUDA_CHECK(cudaMalloc(&device_records, LOG_CAPACITY * sizeof(TaskRecord)));
    CUDA_CHECK(cudaMemset(device_records, 0, LOG_CAPACITY * sizeof(TaskRecord)));
    CUDA_CHECK(cudaMalloc(&device_log, sizeof(TaskLog)));

    TaskLog init_log = {};
    init_log.capacity = LOG_CAPACITY;
    init_log.launch_id = 0;
    init_log.step = 0;
    init_log.records = device_records;

    CUDA_CHECK(cudaMemcpy(device_log, &init_log, sizeof(TaskLog),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(g_task_log, &device_log, sizeof(TaskLog*)));

    // streams: the main kernel uses the legacy default stream; everything else
    // is non-blocking so it can run while the main kernel occupies the GPU.
    cudaStream_t control_stream = nullptr;
    cudaStream_t urgent_stream = nullptr;
    cudaStream_t helper_stream = nullptr;

    CUDA_CHECK(cudaStreamCreateWithFlags(&control_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&urgent_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&helper_stream, cudaStreamNonBlocking));

    // ---------------------------------------------------------
    // initialize scheduler and control block
    // ---------------------------------------------------------

    initialize_scheduler<<<1, 1>>>(device_tasks, num_tasks, device_queue,
                                   device_completed);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    SchedulerControl init_control{};

    init_control.status = SCHEDULER_RUNNING;
    init_control.total_workers = num_sms;

    CUDA_CHECK(cudaMemcpy(device_control, &init_control,
                          sizeof(SchedulerControl), cudaMemcpyHostToDevice));

    // ---------------------------------------------------------
    // shared memory: one persistent block per SM. The urgent stub and the helper
    // use the same size, so they can only run on an SM without a persistent block.
    // ---------------------------------------------------------

    size_t dynamic_smem_bytes = prop.sharedMemPerMultiprocessor / 2 + 1;

    size_t max_shared_memory = prop.sharedMemPerBlockOptin;

    if (max_shared_memory == 0) {
        max_shared_memory = prop.sharedMemPerBlock;
    }

    if (dynamic_smem_bytes > max_shared_memory) {
        fprintf(stderr, "ERROR: Requested shared memory exceeds block limit.\n");
        return EXIT_FAILURE;
    }

    CUDA_CHECK(cudaFuncSetAttribute(persistent_scheduler,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(dynamic_smem_bytes)));

    CUDA_CHECK(cudaFuncSetAttribute(helper_scheduler,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(dynamic_smem_bytes)));

    CUDA_CHECK(cudaFuncSetAttribute(urgent_stub,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(dynamic_smem_bytes)));

    int active_blocks_per_sm = 0;

    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm, persistent_scheduler, 1, dynamic_smem_bytes));

    if (active_blocks_per_sm != 1) {
        fprintf(stderr, "ERROR: Expected exactly one active block per SM.\n");
        return EXIT_FAILURE;
    }

    void* kernel_args[] = {
        &device_tasks,
        (void*)&num_tasks,
        &device_queue,
        &device_completed,
        &device_control
    };

    // ---------------------------------------------------------
    // launch the background workload
    // ---------------------------------------------------------

#ifdef B2_INJECTION
    if (args.inject == "helper_slot0") {
        int one = 1;
        CUDA_CHECK(cudaMemcpyToSymbol(g_inject_helper_slot0, &one, sizeof(int)));
    }
#endif

    auto t_launch = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaLaunchCooperativeKernel(
        (void*)persistent_scheduler,
        dim3(num_sms), dim3(1),
        kernel_args, dynamic_smem_bytes, 0));

    CUDA_CHECK(cudaGetLastError());

    std::this_thread::sleep_for(std::chrono::milliseconds(args.delay_ms));

    // ---------------------------------------------------------
    // partial yield request
    // ---------------------------------------------------------

    const size_t off_release = offsetof(SchedulerControl, release_pending);
    const size_t off_yield = offsetof(SchedulerControl, yield_requested);

    bool did_urgent = false;
    unsigned long long urgent_lo = 0, urgent_hi = 0;
    std::set<unsigned int> urgent_sms;
    double release_ms = 0.0, urgent_ms = 0.0;

    auto t_req = std::chrono::steady_clock::now();

    if (!mode_plain_yield) {
        write_control_int(device_control, off_release, k_request, control_stream);
    }

    if (mode_plain_yield) {
        // plain full yield (no partial phase)
        write_control_int(device_control, off_yield, 1, control_stream);
    } else if (mode_race) {
        // Full yield right behind the partial request: partial and full yield race.
        write_control_int(device_control, off_yield, 1, control_stream);
    } else {

        // wait until K workers have left (or the kernel ended first)
        SchedulerControl c{};

        while (true) {
            c = read_control(device_control, control_stream);

            if (c.released_workers >= k) {
                break;
            }

            if (c.status != SCHEDULER_RUNNING) {
                break;
            }

            if (ms_between(t_req, std::chrono::steady_clock::now()) > 5000.0) {
                fprintf(stderr, "ERROR: timed out waiting for the partial yield\n");
                return EXIT_FAILURE;
            }

            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }

        release_ms = ms_between(t_req, std::chrono::steady_clock::now());

        if (mode_over) {
            // Give a (buggy) release of the last worker time to happen, then check
            // and cancel the unsatisfied remainder of the request.
            std::this_thread::sleep_for(std::chrono::milliseconds(3));

            c = read_control(device_control, control_stream);

            check(c.released_workers == num_sms - 1,
                  "over-release: exactly num_sms-1 workers released, the last one stays");
            check(c.status == SCHEDULER_RUNNING,
                  "over-release: kernel still running after the release");

            write_control_int(device_control, off_release, 0, control_stream);
        }

        printf("\nPartial yield: %d/%d workers released after %.3f ms "
               "(host-measured, includes polling)\n",
               c.released_workers, k, release_ms);

        if (c.released_workers < k) {
            fprintf(stderr,
                "ERROR: kernel ended before the partial yield finished; "
                "increase --layers or --task-cycles, or reduce --delay-ms\n");
            return EXIT_FAILURE;
        }

        // -----------------------------------------------------
        // urgent kernel on the freed SMs
        // -----------------------------------------------------

        auto t_u0 = std::chrono::steady_clock::now();

        urgent_stub<<<k, 1, dynamic_smem_bytes, urgent_stream>>>(
            device_urgent, args.urgent_cycles);

        CUDA_CHECK(cudaGetLastError());

        if (mode_full_during) {
            // full yield while the urgent kernel is running on the freed SMs
            write_control_int(device_control, off_yield, 1, control_stream);
        }

        CUDA_CHECK(cudaStreamSynchronize(urgent_stream));

        urgent_ms = ms_between(t_u0, std::chrono::steady_clock::now());
        did_urgent = true;

        std::vector<UrgentRecord> urgent(k);

        // NOTE: must be async on a non-default stream. A plain cudaMemcpy runs in the
        // legacy default stream and would wait for the whole main megakernel to finish.
        CUDA_CHECK(cudaMemcpyAsync(urgent.data(), device_urgent,
                                   sizeof(UrgentRecord) * k,
                                   cudaMemcpyDeviceToHost, urgent_stream));
        CUDA_CHECK(cudaStreamSynchronize(urgent_stream));

        urgent_lo = ~0ULL;
        urgent_hi = 0;

        for (const UrgentRecord& r : urgent) {
            urgent_sms.insert(r.sm_id);
            urgent_lo = std::min(urgent_lo, r.start_ns);
            urgent_hi = std::max(urgent_hi, r.end_ns);
        }

        printf("Urgent kernel: %d blocks ran on %zu distinct SMs, "
               "took %.3f ms\n", k, urgent_sms.size(), urgent_ms);

        // -----------------------------------------------------
        // B4: restore capacity with a small helper launch
        // -----------------------------------------------------

        if (mode_partial || mode_helper_full || mode_over) {

            SchedulerControl now = read_control(device_control, control_stream);

            if (now.status == SCHEDULER_RUNNING) {

                helper_scheduler<<<k, 1, dynamic_smem_bytes, helper_stream>>>(
                    device_tasks, num_tasks, device_queue,
                    device_completed, device_control);

                CUDA_CHECK(cudaGetLastError());

                printf("Helper kernel launched with %d blocks\n", k);

                if (mode_helper_full) {
                    // full yield arrives while the helper is joining
                    write_control_int(device_control, off_yield, 1, control_stream);
                }

            } else {
                printf("Helper not launched: kernel already left RUNNING "
                       "(status %d)\n", now.status);
            }
        }
    }

    // wait for the main kernel (and any helper/urgent work)
    CUDA_CHECK(cudaDeviceSynchronize());

    SchedulerControl after_first = read_control(device_control, control_stream);

    bool resumed = false;
    int yields_done = 0;
    int resumes = 0;

    // ---------------------------------------------------------
    // full yield happened: resume with a relaunch (repeat for repeated_yield)
    // ---------------------------------------------------------

    if (!mode_partial && !mode_over) {

        const int max_yields = mode_repeated ? args.yields : 1;

        SchedulerControl cur = after_first;

        if (cur.status != SCHEDULER_YIELDED) {
            fprintf(stderr,
                "ERROR: no yield happened (status %d); the workload finished "
                "too early. Increase --layers or --task-cycles.\n",
                cur.status);
            return EXIT_FAILURE;
        }

        while (cur.status == SCHEDULER_YIELDED) {

            yields_done++;

            printf("\nYield %d: status=%d yielded=%d released=%d helpers=%d "
                   "(total %d)\n",
                   yields_done, cur.status, cur.yielded_workers,
                   cur.released_workers, cur.helper_workers, cur.total_workers);

            check(cur.yielded_workers + cur.released_workers ==
                      cur.total_workers + cur.helper_workers,
                  "every worker is accounted for (yielded + released == total + helpers)");

#ifdef B2_INJECTION
            if (resumes == 0 && !args.inject.empty() && args.inject != "helper_slot0") {
                inject_fault(args.inject, args.layers, device_tasks, num_tasks,
                             device_queue);
            }
#endif

            if (args.pause_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(args.pause_ms));
            }

            prepare_scheduler_resume<<<1, 1>>>(device_control, num_sms, device_queue);

            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            resumes++;

            uint32_t resume_launch_id = (uint32_t)resumes;

            CUDA_CHECK(cudaMemcpy(&device_log->launch_id, &resume_launch_id,
                                  sizeof(uint32_t), cudaMemcpyHostToDevice));

            CUDA_CHECK(cudaLaunchCooperativeKernel(
                (void*)persistent_scheduler,
                dim3(num_sms), dim3(1),
                kernel_args, dynamic_smem_bytes, 0));

            CUDA_CHECK(cudaGetLastError());

            if (yields_done < max_yields) {
                std::this_thread::sleep_for(std::chrono::milliseconds(args.delay_ms));
                write_control_int(device_control, off_yield, 1, control_stream);
            }

            CUDA_CHECK(cudaDeviceSynchronize());

            cur = read_control(device_control, control_stream);
        }

        if (mode_repeated) {
            check(yields_done == args.yields,
                  "the requested number of yields all happened (workload long enough)");
        }

        resumed = true;
    }

    auto t_end = std::chrono::steady_clock::now();

    printf("\nTotal wall time %.1f ms%s\n", ms_between(t_launch, t_end),
           resumed ? " (including resume)" : "");

    // ---------------------------------------------------------
    // collect results
    // ---------------------------------------------------------

    SchedulerControl final_control = read_control(device_control, control_stream);

    int completed = 0;

    CUDA_CHECK(cudaMemcpy(&completed, device_completed, sizeof(int),
                          cudaMemcpyDeviceToHost));

    TaskQueue host_queue{};

    CUDA_CHECK(cudaMemcpy(&host_queue, device_queue, sizeof(TaskQueue),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(host_tasks.data(), device_tasks,
                          sizeof(Task) * num_tasks,
                          cudaMemcpyDeviceToHost));

    TaskLog final_log;

    CUDA_CHECK(cudaMemcpy(&final_log, device_log, sizeof(TaskLog),
                          cudaMemcpyDeviceToHost));

    uint32_t n_records = std::min(final_log.count, final_log.capacity);

    std::vector<TaskRecord> records(n_records);

    if (n_records > 0) {
        CUDA_CHECK(cudaMemcpy(records.data(), device_records,
                              n_records * sizeof(TaskRecord),
                              cudaMemcpyDeviceToHost));
    }

    // ---------------------------------------------------------
    // validation
    // ---------------------------------------------------------

    printf("\n========== VALIDATION (%s) ==========\n", args.mode.c_str());

    bool exactly_once = true;

    for (int i = 0; i < num_tasks; i++) {
        if (host_tasks[i].state != TASK_DONE ||
            host_tasks[i].execution_count != 1) {
            exactly_once = false;
        }
    }

    check(completed == num_tasks, "completed count == number of tasks");
    check(exactly_once, "every task DONE with execution_count == 1");
    check(final_control.status == SCHEDULER_COMPLETED, "final status COMPLETED");
    check(!host_queue.overflow && !host_queue.watchdog_triggered,
          "no queue overflow, watchdog not triggered");
    check(final_log.count == (uint32_t)num_tasks,
          "log holds exactly one record per task");

    if (mode_partial || mode_over) {

        check(final_control.released_workers == k,
              "released_workers == requested K");

        check(final_control.helper_workers == k,
              "all K helper blocks joined (kernel still RUNNING when they started)");

        // helper blocks log worker slot >= num_sms and launch_id 100
        int helper_tasks = 0;

        for (const TaskRecord& r : records) {
            if ((int)r.worker_id >= num_sms && r.launch_id == 100) {
                helper_tasks++;
            }
        }

        printf("  info: helper blocks executed %d tasks\n", helper_tasks);

        check(helper_tasks > 0, "helper blocks executed tasks (capacity restored)");
    }

    if (did_urgent) {

        // released SMs
        std::set<unsigned int> released_sms;

        for (int i = 0; i < std::min(final_control.released_workers,
                                     (int)MAX_RELEASE_SLOTS); i++) {
            released_sms.insert((unsigned int)final_control.released_sm[i]);
        }

        // after a resume the control block was reset; use the first-launch snapshot
        if (resumed) {
            released_sms.clear();

            for (int i = 0; i < std::min(after_first.released_workers,
                                         (int)MAX_RELEASE_SLOTS); i++) {
                released_sms.insert((unsigned int)after_first.released_sm[i]);
            }
        }

        bool subset = true;

        for (unsigned int sm : urgent_sms) {
            if (!released_sms.count(sm)) {
                subset = false;
            }
        }

        check(subset, "urgent kernel ran only on SMs freed by the partial yield");

        // background tasks that STARTED while the urgent kernel was running
        int started_during = 0;

        for (const TaskRecord& r : records) {
            if (r.launch_id == 0 &&
                r.start_ns >= urgent_lo && r.start_ns <= urgent_hi) {
                started_during++;
            }
        }

        printf("  info: %d background tasks started during the urgent window\n",
               started_during);

        // In modes that fully yield during the urgent window, background work
        // stops by design, so this check applies to the partial mode only.
        if (mode_partial || mode_over) {
            check(started_during > 0,
                  "background decoding kept running during the urgent window");
        }
    }

    // ---------------------------------------------------------
    // write log + graph for tools/checker.py
    // ---------------------------------------------------------

    {
        std::string log_path = args.prefix + "_log.bin";
        std::string graph_path = args.prefix + "_graph.json";

        FILE* fb = fopen(log_path.c_str(), "wb");

        if (fb) {
            fwrite(records.data(), sizeof(TaskRecord), n_records, fb);
            fclose(fb);
        }

        FILE* fg = fopen(graph_path.c_str(), "w");

        if (fg) {
            fprintf(fg, "{\n  \"num_steps\": 1,\n  \"cross_step\": \"none\",\n");
            fprintf(fg, "  \"log_count\": %u,\n  \"log_capacity\": %u,\n",
                    final_log.count, final_log.capacity);
            fprintf(fg, "  \"tasks\": [\n");

            for (int c = 0; c < args.chains; c++) {
                for (int l = 0; l < args.layers; l++) {

                    int id = c * args.layers + l;

                    fprintf(fg, "    {\"id\": %d, \"deps\": [", id);

                    if (l > 0) {
                        fprintf(fg, "%d", id - 1);
                    }

                    fprintf(fg, "]}%s\n", id + 1 < num_tasks ? "," : "");
                }
            }

            fprintf(fg, "  ]\n}\n");
            fclose(fg);
        }

        printf("\nWrote %s (%u records) and %s\n",
               log_path.c_str(), n_records, graph_path.c_str());
        printf("Run: python tools/checker.py %s %s\n",
               log_path.c_str(), graph_path.c_str());
    }

    printf("\n%s: partial yield test (%s)\n",
           g_ok ? "PASS" : "FAIL", args.mode.c_str());

    CUDA_CHECK(cudaFree(device_tasks));
    CUDA_CHECK(cudaFree(device_queue));
    CUDA_CHECK(cudaFree(device_completed));
    CUDA_CHECK(cudaFree(device_control));
    CUDA_CHECK(cudaFree(device_urgent));
    CUDA_CHECK(cudaFree(device_records));
    CUDA_CHECK(cudaFree(device_log));
    CUDA_CHECK(cudaStreamDestroy(control_stream));
    CUDA_CHECK(cudaStreamDestroy(urgent_stream));
    CUDA_CHECK(cudaStreamDestroy(helper_stream));

    return g_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
