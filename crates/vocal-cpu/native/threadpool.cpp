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
    : count(n), spin_us(spin), masks(performance_core_masks(pin)), signals(n) {
  try {
    for (int i = 1; i < n; ++i)
      workers.emplace_back([this, i] {
        ThreadAffinity affinity(masks.empty() ? 0 : masks[i % masks.size()]);
        auto &generation = signals[i].generation;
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
              generation.wait(seen, std::memory_order_acquire);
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
  stopping.store(true, std::memory_order_release);
  for (auto &signal : signals) {
    signal.generation.fetch_add(1, std::memory_order_release);
    signal.generation.notify_one();
  }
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
  const int participants = std::min(n, count);
  pending.store(participants - 1, std::memory_order_relaxed);
  for (int i = 1; i < participants; ++i) {
    signals[i].generation.fetch_add(1, std::memory_order_release);
    signals[i].generation.notify_one();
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
