#pragma once
// A few persistent threads that share a loop of independent jobs with the
// caller.
//
// Starting a thread costs more than most per-frame jobs save, so the threads
// stay alive and sleep between loops. run(n, job) calls job(0) .. job(n - 1),
// each exactly once, on the caller and the pool's threads together, and returns
// when all of them have finished. The order is not defined, so the jobs must
// not depend on one another, and anything they share must be safe to read from
// several threads. One loop runs at a time: call run from one thread only.
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

class WorkerPool {
  using Job = std::function<void(size_t)>;
  std::vector<std::thread> threads;
  std::mutex mutex;
  std::condition_variable wake, finished;
  const Job *job = nullptr;
  size_t count = 0;
  std::atomic<size_t> next{0};
  size_t busy = 0;
  uint64_t loop = 0;
  bool quit = false;
  std::exception_ptr failure;

  // Takes jobs until none are left. Keeps the first exception for run().
  void drain() {
    for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) {
      try {
        (*job)(i);
      } catch (...) {
        std::lock_guard lock(mutex);
        if (!failure)
          failure = std::current_exception();
      }
    }
  }

  void work() {
    uint64_t seen = 0;
    std::unique_lock lock(mutex);
    for (;;) {
      wake.wait(lock, [&] { return quit || loop != seen; });
      if (quit)
        return;
      seen = loop;
      lock.unlock();
      drain();
      lock.lock();
      if (--busy == 0)
        finished.notify_one();
    }
  }

public:
  // The caller takes part in every loop, so `workers` threads give
  // `workers + 1` jobs at a time. No threads means run() is a plain loop.
  explicit WorkerPool(unsigned workers) {
    threads.reserve(workers);
    for (unsigned i = 0; i < workers; ++i)
      threads.emplace_back([this] { work(); });
  }
  ~WorkerPool() {
    {
      std::lock_guard lock(mutex);
      quit = true;
    }
    wake.notify_all();
    for (auto &thread : threads)
      thread.join();
  }
  WorkerPool(const WorkerPool &) = delete;
  WorkerPool &operator=(const WorkerPool &) = delete;

  size_t workers() const { return threads.size(); }

  // Rethrows the first exception a job threw, after every job has run.
  void run(size_t n, const Job &fn) {
    if (n == 0)
      return;
    {
      std::lock_guard lock(mutex);
      job = &fn;
      count = n;
      next.store(0, std::memory_order_relaxed);
      failure = nullptr;
      // A single job is not worth waking anyone for.
      busy = n > 1 ? threads.size() : 0;
      if (busy)
        ++loop;
    }
    if (n > 1)
      wake.notify_all();
    drain();
    std::unique_lock lock(mutex);
    finished.wait(lock, [&] { return busy == 0; });
    job = nullptr;
    count = 0;
    if (failure)
      std::rethrow_exception(std::exchange(failure, nullptr));
  }
};
