// WorkerPool must run every job of a loop exactly once, across its threads and
// the caller, and hand a job's exception back to the caller.
#include "worker_pool.hpp"

#include <chrono>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void runsEachJobOnce(unsigned workers) {
  WorkerPool pool(workers);
  require(pool.workers() == workers, "pool has the wrong thread count");
  // Many short loops catch a worker that wakes late for an earlier loop.
  for (int loop = 0; loop < 2000; ++loop) {
    const size_t n = size_t(loop % 37);
    std::vector<std::atomic<int>> hits(n);
    pool.run(n, [&](size_t i) { hits[i].fetch_add(1); });
    for (size_t i = 0; i < n; ++i)
      require(hits[i].load() == 1, "job " + std::to_string(i) + " of " +
                                       std::to_string(n) + " ran " +
                                       std::to_string(hits[i].load()) +
                                       " times with " + std::to_string(workers) +
                                       " workers");
  }
}

void sharesWorkAcrossThreads() {
  WorkerPool pool(3);
  std::mutex mutex;
  std::set<std::thread::id> threads;
  // Each job waits long enough for the sleeping threads to wake and join in.
  pool.run(64, [&](size_t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::lock_guard lock(mutex);
    threads.insert(std::this_thread::get_id());
  });
  require(threads.size() > 1, "the pool's threads took no jobs");
  require(threads.count(std::this_thread::get_id()) == 1,
          "the caller took no jobs");
}

void matchesSerialResult() {
  // Jobs that write only their own slot give the same result in any order.
  auto fill = [](WorkerPool &pool) {
    std::vector<uint64_t> out(513);
    pool.run(out.size(), [&](size_t i) {
      uint64_t x = i * 0x9E3779B97F4A7C15ull + 1;
      for (int k = 0; k < 200; ++k)
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
      out[i] = x;
    });
    return out;
  };
  WorkerPool serial(0), threaded(3);
  require(fill(serial) == fill(threaded), "threaded loop differs from serial");
}

void rethrowsAndRecovers() {
  WorkerPool pool(3);
  std::atomic<int> ran{0};
  bool threw = false;
  try {
    pool.run(100, [&](size_t i) {
      ran.fetch_add(1);
      if (i == 41)
        throw std::runtime_error("job 41");
    });
  } catch (const std::runtime_error &e) {
    threw = std::string(e.what()) == "job 41";
  }
  require(threw, "the job's exception did not reach the caller");
  require(ran.load() == 100, "a failed job stopped the other jobs");
  std::atomic<int> after{0};
  pool.run(50, [&](size_t) { after.fetch_add(1); });
  require(after.load() == 50, "the pool did not recover after an exception");
}

} // namespace

int main() {
  try {
    for (unsigned workers : {0u, 1u, 3u, 7u})
      runsEachJobOnce(workers);
    sharesWorkAcrossThreads();
    matchesSerialResult();
    rethrowsAndRecovers();
  } catch (const std::exception &e) {
    std::cerr << "worker_pool: " << e.what() << "\n";
    return 1;
  }
  std::cout << "worker_pool ok\n";
  return 0;
}
