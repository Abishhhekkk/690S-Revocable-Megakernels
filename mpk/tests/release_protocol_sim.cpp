// CPU model of MPK's worker/scheduler protocol with B5 "drain release" and rejoin.
//
// Models what matters for correctness, not performance:
//   * one task queue per worker (absolute positions, ring buffer), written only by
//     the scheduler that owns the worker's range [first, last);
//   * workers load batches of up to 16 tasks and run them IN ORDER, blocking on a
//     task's dependency event; they trigger events on completion;
//   * events are processed by every scheduler (each launches its share of the
//     next tasks into ITS workers' queues, round robin);
//   * tasks of stage k+2 are launched early, when event k fires, and wait for
//     event k+1: tasks that sit in a queue blocked on a dependency (this is the
//     situation that makes migrating tasks between queues unsafe);
//   * a termination event makes every scheduler push a terminate task to all of
//     its workers and exit.
// A host thread randomly releases K workers (chosen by release_choose_workers),
// waits for them to leave, holds, then rejoins them with a worker started from the
// checkpoint. The release logic is the REAL header worker_release.cuh.
//
// Checked: every task ran exactly once, after every task of the previous stage
// finished; at most one thread per worker slot at any time; the run terminates
// (a stranded task shows up as a hang -> reported).
//
// Build: g++ -std=c++17 -O2 -pthread -D__device__= -D__forceinline__=inline
//        -I<mirage include dir> release_protocol_sim.cpp
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "mirage/persistent_kernel/worker_release.cuh"

using namespace mirage::runtime;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int BATCH = 16;
constexpr int STATE_ACTIVE = 0, STATE_IDLE = 1, STATE_RELEASED = 4;
constexpr long long TERMINATE = -1;

#ifndef SIM_MUT
#define SIM_MUT 0
#endif
// SIM_MUT 1: scheduler does not skip released workers (keeps assigning to them)
// SIM_MUT 2: worker leaves as soon as release is requested (no drain)

struct Cfg {
  int W = 16, S = 4, L = 40, P = 32;
  int task_us_lo = 40, task_us_hi = 300;
  int rounds = 3;
  unsigned seed = 1;
};

struct Run {
  Cfg c;
  // queues
  std::vector<std::vector<long long>> queue;
  std::vector<std::atomic<unsigned long long>> last_ready;
  // release control (exactly what the GPU code uses)
  std::vector<int> req;
  std::vector<unsigned long long> cursor;
  std::vector<std::atomic<int>> state;
  std::vector<unsigned long long> ckpt;
  std::vector<std::atomic<int>> active;
  // events and tasks
  std::vector<std::atomic<int>> ev_count;
  std::vector<std::atomic<int>> exec;
  std::vector<long long> t_start, t_end;
  std::vector<std::deque<int>> evq;
  std::vector<std::mutex> evq_mu;
  std::atomic<int> sched_done{0};
  std::atomic<bool> failed{false};
  std::atomic<int> releases{0}, rejoins{0}, rejoin_tasks{0};
  std::mutex threads_mu;
  std::vector<std::thread> threads;

  explicit Run(const Cfg &cfg)
      : c(cfg), queue(cfg.W, std::vector<long long>(4096)), last_ready(cfg.W),
        req(cfg.W, 0), cursor(cfg.W, 0), state(cfg.W), ckpt(cfg.W, 0),
        active(cfg.W), ev_count(cfg.L), exec(cfg.L * cfg.P),
        t_start(cfg.L * cfg.P, 0), t_end(cfg.L * cfg.P, 0), evq(cfg.S),
        evq_mu(cfg.S) {
    for (auto &a : last_ready) a = 0;
    for (auto &s : state) s = STATE_ACTIVE;
    for (auto &a : active) a = 0;
    for (auto &e : ev_count) e = 0;
    for (auto &e : exec) e = 0;
  }

  long long now_ns() const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               Clock::now().time_since_epoch()).count();
  }

  void fail(const char *msg) {
    if (!failed.exchange(true)) fprintf(stderr, "  FAIL: %s\n", msg);
  }

  void broadcast(int ev) {
    for (int s = 0; s < c.S; s++) {
      std::lock_guard<std::mutex> g(evq_mu[s]);
      evq[s].push_back(ev);
    }
  }

  // ---------------- worker ----------------
  // Called when a worker is about to leave: everything queued for it must have
  // been consumed (only a trailing terminate task may remain).
  void check_drained(int w, unsigned long long next_pos) {
    unsigned long long last = last_ready[w].load(std::memory_order_acquire);
    for (unsigned long long p = next_pos; p < last; p++)
      if (queue[w][p % 4096] != TERMINATE)
        fail("worker left with unexecuted tasks in its queue");
  }

  void worker(int w, bool rejoin, unsigned sd) {
    std::mt19937 rng(sd);
    if (active[w].exchange(1) != 0) fail("two threads on one worker slot");
    unsigned long long next_pos = rejoin ? ckpt[w] : 0;
    long long ids[BATCH];
    int queue_len = 0, queue_pos = 0;
    while (true) {
      if (queue_pos == queue_len) {
        state[w] = STATE_IDLE;
        unsigned long long last;
        while (true) {
#if SIM_MUT == 2
          if (__atomic_load_n(&req[w], __ATOMIC_ACQUIRE) != 0) {
            check_drained(w, next_pos);
            ckpt[w] = next_pos;
            state[w].store(STATE_RELEASED, std::memory_order_release);
            active[w] = 0;
            return;
          }
#endif
          if (release_worker_should_leave(cursor.data(), w, next_pos)) {
            if (__atomic_load_n(&req[w], __ATOMIC_ACQUIRE) == 0)
              fail("worker was released without a release request");
            check_drained(w, next_pos);
            ckpt[w] = next_pos; // WorkerCheckpoint.consumed_task_pos
            state[w].store(STATE_RELEASED, std::memory_order_release);
            active[w] = 0;
            return;
          }
          last = last_ready[w].load(std::memory_order_acquire);
          if (next_pos < last) break;
          std::this_thread::yield();
        }
        state[w] = STATE_ACTIVE;
        int n = (int)std::min<unsigned long long>(last - next_pos, BATCH);
        for (int i = 0; i < n; i++) ids[i] = queue[w][(next_pos + i) % 4096];
        next_pos += n;
        queue_pos = 0;
        queue_len = n;
      }
      long long id = ids[queue_pos];
      if (id == TERMINATE) {
        active[w] = 0;
        return;
      }
      int stage = (int)(id / c.P);
      if (stage >= 1) { // wait for the dependency event
        while (ev_count[stage - 1].load(std::memory_order_acquire) < c.P)
          std::this_thread::yield();
      }
      t_start[id] = now_ns();
      exec[id]++;
      if (rejoin) rejoin_tasks++;
      std::this_thread::sleep_for(std::chrono::microseconds(
          c.task_us_lo + (int)(rng() % (c.task_us_hi - c.task_us_lo + 1))));
      t_end[id] = now_ns();
      if (ev_count[stage].fetch_add(1) + 1 == c.P) broadcast(stage);
      queue_pos++;
    }
  }

  void start_worker(int w, bool rejoin, unsigned sd) {
    std::lock_guard<std::mutex> g(threads_mu);
    threads.emplace_back([=] { worker(w, rejoin, sd); });
  }

  // ---------------- scheduler ----------------
  void scheduler(int sid) {
    int first, last;
    release_scheduler_range(c.W, c.S, sid, &first, &last);
    int nw = last - first;
    std::vector<unsigned long long> next_free(nw, 0);
    std::vector<char> skipped_c(nw, 0);
    bool *skipped = reinterpret_cast<bool *>(skipped_c.data());
    int live = nw;
    int next_worker = first;

    auto service = [&] {
      release_service_scheduler(req.data(), cursor.data(), first, last,
                                next_free.data(), skipped, &live);
#if SIM_MUT == 1
      std::fill(skipped_c.begin(), skipped_c.end(), 0);
#endif
    };
    auto push = [&](int w, long long task) {
      if (task != TERMINATE &&
          __atomic_load_n(&cursor[w], __ATOMIC_ACQUIRE) != 0)
        fail("task queued to a worker that is being released");
      unsigned long long pos = next_free[w - first]++;
      queue[w][pos % 4096] = task;
      last_ready[w].fetch_add(1, std::memory_order_release);
    };
    auto launch_stage = [&](int st) {
      for (int idx = 0; idx < c.P; idx++) {
        if (idx % c.S != sid) continue;
        service();
        next_worker = release_current_live_worker(next_worker, first, last, skipped);
        push(next_worker, (long long)st * c.P + idx);
        next_worker = release_next_live_worker(next_worker, first, last, skipped);
      }
    };

    launch_stage(0);
    if (c.L > 1) launch_stage(1);
    while (true) {
      service(); // also while idle: a release request must not wait for events
      int ev = -1;
      {
        std::lock_guard<std::mutex> g(evq_mu[sid]);
        if (!evq[sid].empty()) {
          ev = evq[sid].front();
          evq[sid].pop_front();
        }
      }
      if (ev < 0) {
        std::this_thread::yield();
        continue;
      }
      if (ev == c.L - 1) { // last stage done: terminate all workers of the range
        for (int w = first; w < last; w++) push(w, TERMINATE);
        break;
      }
      if (ev + 2 < c.L) launch_stage(ev + 2);
    }
    sched_done++;
  }

  // ---------------- host ----------------
  void host(unsigned sd) {
    std::mt19937 rng(sd);
    for (int r = 0; r < c.rounds && sched_done < c.S && !failed; r++) {
      std::this_thread::sleep_for(std::chrono::microseconds(500 + rng() % 4000));
      if (sched_done >= c.S) break;
      std::vector<int> ids(c.W);
      int n = 0;
      bool greedy = rng() % 3 == 0;
      std::vector<int> want_released_per_range(c.S, 0);
      if (greedy) {
        for (int s = 0; s < c.S; s++) {
          if (rng() % 2) continue;
          int f, l;
          release_scheduler_range(c.W, c.S, s, &f, &l);
          for (int w = f; w < l; w++) ids[n++] = w; // includes the "last live" one
          want_released_per_range[s] = (l - f) - 1;
        }
        if (n == 0) continue;
      } else {
        int maxk = c.W - c.S;
        int k = 1 + (int)(rng() % maxk);
        n = release_choose_workers(c.W, c.S, k, ids.data());
      }
      for (int i = 0; i < n; i++)
        __atomic_store_n(&req[ids[i]], 1, __ATOMIC_SEQ_CST);
      // wait until every requested worker left (or the run ended)
      auto t0 = Clock::now();
      std::vector<int> released;
      while (sched_done < c.S && !failed) {
        released.clear();
        for (int i = 0; i < n; i++)
          if (state[ids[i]].load(std::memory_order_acquire) == STATE_RELEASED)
            released.push_back(ids[i]);
        if (!greedy && (int)released.size() == n) break;
        if (greedy) {
          bool all = true;
          for (int s = 0; s < c.S; s++) {
            int f, l, cnt = 0;
            release_scheduler_range(c.W, c.S, s, &f, &l);
            for (int w = f; w < l; w++)
              if (state[w].load(std::memory_order_acquire) == STATE_RELEASED) cnt++;
            if (cnt < want_released_per_range[s]) all = false;
          }
          if (all) break;
        }
        if (Clock::now() - t0 > std::chrono::seconds(10)) {
          fail("requested workers never left (stranded task or stuck drain)");
          return;
        }
        std::this_thread::yield();
      }
      if (greedy && sched_done < c.S) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2)); // settle
        for (int s = 0; s < c.S; s++) {
          int f, l, cnt = 0;
          release_scheduler_range(c.W, c.S, s, &f, &l);
          for (int w = f; w < l; w++)
            if (state[w].load(std::memory_order_acquire) == STATE_RELEASED) cnt++;
          if (want_released_per_range[s] > 0 && cnt != want_released_per_range[s]) {
            if (sched_done < c.S) fail("a scheduler range was left without exactly one live worker");
          }
        }
        // the refused request stays set on the live worker: clear it
        for (int i = 0; i < n; i++)
          if (state[ids[i]].load() != STATE_RELEASED)
            __atomic_store_n(&req[ids[i]], 0, __ATOMIC_SEQ_CST);
        released.clear();
        for (int i = 0; i < n; i++)
          if (state[ids[i]].load() == STATE_RELEASED) released.push_back(ids[i]);
      }
      if (!greedy && (int)released.size() != n) { // run finished before everyone left
        released.clear();
        for (int i = 0; i < n; i++)
          if (state[ids[i]].load() == STATE_RELEASED) released.push_back(ids[i]);
      }
      releases += (int)released.size();
      std::this_thread::sleep_for(std::chrono::microseconds(200 + rng() % 3000));
      // rejoin: clear req FIRST, then cursor, then start the worker
      for (int w : released) {
        if (sched_done >= c.S) break; // run over: nothing to rejoin into
        __atomic_store_n(&req[w], 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&cursor[w], 0ULL, __ATOMIC_SEQ_CST);
        state[w] = STATE_ACTIVE;
        start_worker(w, true, rng());
        rejoins++;
      }
      // anything requested but never released (run ended): clear it
      for (int i = 0; i < n; i++)
        if (state[ids[i]].load() != STATE_RELEASED) {
          bool was = false;
          for (int w : released) was |= (w == ids[i]);
          if (!was) __atomic_store_n(&req[ids[i]], 0, __ATOMIC_SEQ_CST);
        }
    }
  }

  bool go(unsigned sd) {
    std::vector<std::thread> sched, hostt;
    for (int w = 0; w < c.W; w++) start_worker(w, false, sd * 7919 + w);
    for (int s = 0; s < c.S; s++) sched.emplace_back([=] { scheduler(s); });
    hostt.emplace_back([=] { host(sd + 99); });

    auto t0 = Clock::now();
    while (sched_done < c.S && !failed) {
      if (Clock::now() - t0 > std::chrono::seconds(20)) {
        fail("HANG: schedulers did not finish (deadlock / stranded task)");
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (failed) { // threads may be stuck: report and bail out hard
      int stuck_tasks = 0;
      for (int i = 0; i < c.L * c.P; i++) if (exec[i] == 0) stuck_tasks++;
      fprintf(stderr, "  not executed: %d tasks\n", stuck_tasks);
      fflush(stderr);
      return false;
    }
    for (auto &t : sched) t.join();
    hostt[0].join();
    // all worker threads must end (terminate reaches every live worker)
    while (true) {
      std::vector<std::thread> local;
      {
        std::lock_guard<std::mutex> g(threads_mu);
        local.swap(threads);
      }
      if (local.empty()) break;
      for (auto &t : local) t.join();
    }
    // checks
    int n = c.L * c.P;
    for (int i = 0; i < n; i++)
      if (exec[i] != 1) {
        char b[96];
        snprintf(b, sizeof b, "task %d executed %d times", i, exec[i].load());
        fail(b);
        return false;
      }
    for (int st = 1; st < c.L; st++) {
      long long prev_end = 0;
      for (int k = 0; k < c.P; k++)
        prev_end = std::max(prev_end, t_end[(st - 1) * c.P + k]);
      for (int k = 0; k < c.P; k++)
        if (t_start[st * c.P + k] < prev_end) {
          fail("task started before its dependency stage finished");
          return false;
        }
    }
    return !failed;
  }
};

} // namespace

int main(int argc, char **argv) {
  int runs = argc > 1 ? atoi(argv[1]) : 50;
  unsigned seed = argc > 2 ? (unsigned)atoi(argv[2]) : 1;
  int pass = 0, tot_rel = 0, tot_rej = 0, tot_rejtasks = 0;
  std::mt19937 rng(seed);
  for (int r = 0; r < runs; r++) {
    Cfg c;
    c.S = 2 + (int)(rng() % 4);              // 2..5 schedulers
    c.W = c.S * (2 + (int)(rng() % 4));      // 2..5 workers each
    c.P = c.S * (2 + (int)(rng() % 6));      // tasks per stage
    c.L = 12 + (int)(rng() % 40);
    c.rounds = 1 + (int)(rng() % 4);
    c.task_us_lo = 20 + (int)(rng() % 60);
    c.task_us_hi = c.task_us_lo + 20 + (int)(rng() % 400);
    Run *run = new Run(c);
    bool ok = run->go(seed * 1000 + r);
    if (!ok) {
      fprintf(stderr, "run %d FAILED (W=%d S=%d P=%d L=%d)\n", r, c.W, c.S, c.P, c.L);
      fflush(stderr);
      _Exit(1); // stuck threads may still be running
    }
    pass++;
    tot_rel += run->releases;
    tot_rej += run->rejoins;
    tot_rejtasks += run->rejoin_tasks;
    delete run;
  }
  if (tot_rel < runs) {
    fprintf(stderr, "FAIL: only %d workers were ever released in %d runs\n", tot_rel, runs);
    return 1;
  }
  if (tot_rej > 0 && tot_rejtasks == 0) {
    fprintf(stderr, "FAIL: rejoined workers never received a task again\n");
    return 1;
  }
  printf("release protocol sim: %d/%d runs ok, %d workers released, %d rejoined, %d tasks run by rejoined workers\n",
         pass, runs, tot_rel, tot_rej, tot_rejtasks);
  return 0;
}
