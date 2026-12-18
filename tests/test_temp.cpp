// Scratch directories from test_temp must never be shared: not between two
// calls, not between threads, and not between two copies of one test binary
// started at the same moment by sibling CTest runs.
#include "test_temp.hpp"

#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <sys/wait.h>
#include <thread>

namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

constexpr char kTag[] = "outcrop-test-temp-selftest";
constexpr int kChildren = 8, kDirsPerChild = 24, kThreads = 6;

// One copy of a test: takes scratch directories with the same tag as every
// other copy, writes a file only it could have written into each, and checks
// that nothing else ever appears there. Prints the directories it used.
int childMain() {
  std::vector<fs::path> dirs;
  const std::string mine = std::to_string(getpid());
  for (int i = 0; i < kDirsPerChild; ++i) {
    fs::path dir = test_temp::makeDir(kTag);
    require(fs::is_directory(dir) && fs::is_empty(dir),
            "scratch directory was not new and empty: " + dir.string());
    std::ofstream(dir / "owner") << mine;
    dirs.push_back(dir);
  }
  for (const auto &dir : dirs) {
    std::ifstream in(dir / "owner");
    std::string owner;
    in >> owner;
    require(owner == mine, "another process wrote into " + dir.string());
    int entries = 0;
    for ([[maybe_unused]] const auto &entry : fs::directory_iterator(dir))
      ++entries;
    require(entries == 1, "another process added files to " + dir.string());
    std::cout << dir.string() << "\n";
  }
  return 0; // The registry removes every directory on the way out.
}

void testUniqueAndScoped() {
  std::set<fs::path> seen;
  fs::path kept;
  {
    test_temp::ScopedDir a(kTag), b(kTag);
    require(a.path != b.path, "two scoped directories share a path");
    require(a.path.parent_path() == fs::temp_directory_path(),
            "scratch directory is not directly under the temp directory");
    require(a.path.filename().string().find(std::to_string(getpid())) !=
                std::string::npos,
            "scratch directory name does not carry the process id");
    std::ofstream(a / "file") << "x";
    fs::create_directories(b / "nested/deeper");
    require(fs::exists(a / "file"), "scoped directory is not writable");
    kept = a.path;
    seen.insert(a.path);
    seen.insert(b.path);
  }
  require(!fs::exists(kept), "scoped directory survived its scope");
  for (int i = 0; i < 64; ++i) {
    test_temp::ScopedDir d(kTag);
    require(seen.insert(d.path).second, "a scratch path was handed out twice");
  }
}

void testThreads() {
  std::vector<std::vector<fs::path>> perThread(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t)
    threads.emplace_back([&, t] {
      for (int i = 0; i < kDirsPerChild; ++i)
        perThread[t].push_back(test_temp::makeDir(kTag));
    });
  for (auto &thread : threads)
    thread.join();
  std::set<fs::path> seen;
  for (const auto &dirs : perThread)
    for (const auto &dir : dirs) {
      require(seen.insert(dir).second, "two threads were given " + dir.string());
      require(fs::is_directory(dir), "missing thread directory " + dir.string());
      test_temp::removeDir(dir);
      require(!fs::exists(dir), "removeDir left " + dir.string());
    }
}

// Starts several copies of this binary at once, as sibling CTest runs do, and
// checks that no directory was used by two of them and that each copy cleaned
// up after itself on exit.
void testConcurrentProcesses(const std::string &self) {
  std::vector<FILE *> pipes;
  for (int i = 0; i < kChildren; ++i) {
    FILE *pipe = popen(("\"" + self + "\" --child").c_str(), "r");
    require(pipe != nullptr, "could not start a child copy");
    pipes.push_back(pipe);
  }
  std::set<fs::path> seen;
  for (FILE *pipe : pipes) {
    std::string output;
    char buffer[4096];
    while (size_t n = fread(buffer, 1, sizeof buffer, pipe))
      output.append(buffer, n);
    int status = pclose(pipe);
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "a child copy saw a collision");
    std::istringstream lines(output);
    int count = 0;
    for (std::string line; std::getline(lines, line); ++count) {
      require(seen.insert(line).second, "two processes were given " + line);
      require(!fs::exists(line), "child left its directory behind: " + line);
    }
    require(count == kDirsPerChild, "child reported the wrong directory count");
  }
  require(int(seen.size()) == kChildren * kDirsPerChild,
          "unexpected number of distinct directories");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--child")
      return childMain();
    testUniqueAndScoped();
    testThreads();
    testConcurrentProcesses(fs::canonical("/proc/self/exe").string());
    std::cout << "[PASS] test_temp: " << kChildren << " concurrent processes x "
              << kDirsPerChild << " directories, " << kThreads
              << " threads, scoped cleanup\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "[FAIL] " << error.what() << "\n";
    return 1;
  }
}
