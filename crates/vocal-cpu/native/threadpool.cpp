#include "threadpool.h"
#include <algorithm>
#include <chrono>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#include <unordered_map>
namespace vocal::cpu {
void Threadpool::consume() {
  active = true;
  auto const &fn = *task_ptr;
  try {
    for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < total;)
      fn(i, total);
  } catch (...) {
    std::lock_guard lock(mutex);
    if (!failure)
      failure = std::current_exception();
    next.store(total, std::memory_order_relaxed);
  }
  active = false;
}
Threadpool::Threadpool(int n, uint32_t spin, bool pin)
    : count(n), spin_us(spin), masks(performance_core_masks(pin)) {
  try {
    for (int i = 1; i < n; ++i)
      workers.emplace_back([this, i] {
        ThreadAffinity affinity(masks.empty() ? 0 : masks[i % masks.size()]);
        uint64_t seen = 0;
        for (;;) {
          uint64_t gen = generation.load(std::memory_order_acquire);
          if (gen == seen) {
            if (stopping.load(std::memory_order_acquire))
              return;
            if (spin_us) {
              auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds(spin_us);
              // Lock-free bounded spin bridges adjacent operators without
              // contending on `mutex` or issuing wake syscalls.
              uint32_t polls = 0;
              while ((gen = generation.load(std::memory_order_acquire)) == seen &&
                     !stopping.load(std::memory_order_acquire)) {
                if ((++polls & 63u) == 0 &&
                    std::chrono::steady_clock::now() >= deadline) {
                  break;
                }
#if defined(_M_X64) || defined(__x86_64__)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
              }
            }
            if (gen == seen) {
              if (stopping.load(std::memory_order_acquire))
                return;
              // Publish sleeping count before taking mutex so a concurrent
              // caller sees either `sleeping > 0` or we see its new generation.
              sleeping.fetch_add(1, std::memory_order_seq_cst);
              {
                std::unique_lock lock(mutex);
                work.wait(lock, [&] {
                  return stopping.load(std::memory_order_acquire) ||
                         generation.load(std::memory_order_acquire) != seen;
                });
              }
              sleeping.fetch_sub(1, std::memory_order_relaxed);
              if (stopping.load(std::memory_order_acquire))
                return;
              gen = generation.load(std::memory_order_acquire);
            }
          }
          if (stopping.load(std::memory_order_acquire))
            return;
          seen = gen;
          consume();
          if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard lock(mutex);
            done.notify_one();
          }
        }
      });
  } catch (...) {
    // Join already-created workers if a later std::thread allocation fails.
    shutdown();
    throw;
  }
}
void Threadpool::shutdown() {
  {
    std::lock_guard lock(mutex);
    stopping.store(true, std::memory_order_seq_cst);
  }
  work.notify_all();
  for (auto &t : workers)
    t.join();
}
Threadpool::~Threadpool() { shutdown(); }
void Threadpool::parallel_for(int n, const std::function<void(int, int)> &fn) {
  if (active || count == 1 || n <= 1) {
    for (int i = 0; i < n; ++i)
      fn(i, n);
    return;
  }
  std::unique_lock job(job_mutex);
  failure = nullptr;
  task_ptr = &fn;
  total = n;
  next.store(0, std::memory_order_relaxed);
  pending.store(count - 1, std::memory_order_relaxed);
  generation.fetch_add(1, std::memory_order_seq_cst);
  if (sleeping.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard lock(mutex);
    work.notify_all();
  }
  consume();
  if (pending.load(std::memory_order_acquire) > 0) {
    std::unique_lock lock(mutex);
    done.wait(lock, [&] {
      return pending.load(std::memory_order_acquire) == 0;
    });
  }
  task_ptr = nullptr;
  if (failure)
    std::rethrow_exception(failure);
}
void Threadpool::range(size_t n, size_t grain,
                       const std::function<void(size_t, size_t)> &fn) {
  int jobs = static_cast<int>(std::min<size_t>(count, (n + grain - 1) / grain));
  if (jobs <= 1) {
    fn(0, n);
    return;
  }
  parallel_for(jobs,
               [&](int i, int jobs) { fn(n * i / jobs, n * (i + 1) / jobs); });
}
std::shared_ptr<Threadpool> shared_pool(int n, uint32_t spin, bool pin) {
  static std::mutex mutex;
  static std::unordered_map<uint64_t, std::weak_ptr<Threadpool>> pools;
  std::lock_guard lock(mutex);
  uint64_t key =
      (static_cast<uint64_t>(n) << 32) | (uint64_t(pin) << 16) | spin;
  if (auto p = pools[key].lock())
    return p;
  auto p = std::make_shared<Threadpool>(n, spin, pin);
  pools[key] = p;
  return p;
}
} // namespace vocal::cpu
