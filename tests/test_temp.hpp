#pragma once
// Scratch directories for tests.
//
// Several worktrees run CTest on one host at the same time, and CTest itself
// runs tests in parallel. A test that writes to a fixed name under the system
// temporary directory is therefore shared with every other copy of itself: one
// copy deletes or truncates the files another copy is reading. Every test that
// needs scratch space takes a directory from here instead. The directory name
// carries the process id and a counter and is created with mkdtemp, so no two
// calls, in this process or any other, ever return the same path.
//
// A directory is removed when its ScopedDir goes out of scope, and whatever is
// left is removed when the process exits normally. A test that is killed leaves
// its directory behind, where it can collide with nothing.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace test_temp {

namespace detail {
struct Registry {
  std::mutex mutex;
  std::vector<std::filesystem::path> dirs;
  ~Registry() {
    for (const auto &dir : dirs) {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  }
};
inline Registry &registry() {
  static Registry instance;
  return instance;
}
} // namespace detail

// Creates and returns a new, empty directory that belongs to this call alone.
inline std::filesystem::path makeDir(std::string_view tag) {
  static std::atomic<unsigned> counter{0};
  // Build the registry before the directory, so it is destroyed after any
  // static that holds a path from here.
  auto &registry = detail::registry();
  std::string pattern =
      (std::filesystem::temp_directory_path() /
       (std::string(tag) + "-" + std::to_string(getpid()) + "-" +
        std::to_string(counter.fetch_add(1)) + "-XXXXXX"))
          .string();
  if (!mkdtemp(pattern.data()))
    throw std::runtime_error("mkdtemp failed for " + pattern + ": " +
                             std::strerror(errno));
  std::lock_guard lock(registry.mutex);
  registry.dirs.emplace_back(pattern);
  return registry.dirs.back();
}

// Removes a directory from makeDir now rather than at exit.
inline void removeDir(const std::filesystem::path &dir) {
  auto &registry = detail::registry();
  {
    std::lock_guard lock(registry.mutex);
    auto &dirs = registry.dirs;
    dirs.erase(std::remove(dirs.begin(), dirs.end(), dir), dirs.end());
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

struct ScopedDir {
  std::filesystem::path path;
  explicit ScopedDir(std::string_view tag) : path(makeDir(tag)) {}
  ~ScopedDir() { removeDir(path); }
  ScopedDir(const ScopedDir &) = delete;
  ScopedDir &operator=(const ScopedDir &) = delete;
  std::filesystem::path operator/(const std::filesystem::path &name) const {
    return path / name;
  }
};

} // namespace test_temp
