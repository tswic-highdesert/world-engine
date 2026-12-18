#pragma once
// Portable runtime data roots.
//
// Dev builds bake absolute source/build paths into WORLD_DATA_DIR,
// CROWN_BRICK_DIR and FLIGHT_BODY_PATH. A packaged build (the Windows .zip or
// the Linux playtest tarball) ships its data next to the executable instead:
//
//   <root>/outcrop(.exe)   or   <root>/bin/outcrop
//   <root>/third_party/
//   <root>/assets/
//   <root>/crowns/          (cooked crown bricks)
//   <root>/cluster-pages/   (cooked cluster pages)
//
// This header resolves those folders at run time, relative to the running
// executable, and falls back to the compile-time dev paths when they are
// missing. OUTCROP_DATA_ROOT overrides the search. Every file that uses one of
// the macros includes this header first, so the macros below replace the
// command-line literals with the resolved paths.

#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>

#if defined(_WIN32)
// Declared by hand so this header does not pull <windows.h> (and its near/far,
// min/max and other macros) into every renderer header. Matches the SDK
// declaration exactly, so a later <windows.h> include stays compatible.
struct HINSTANCE__;
extern "C" __declspec(dllimport) unsigned long __stdcall
GetModuleFileNameW(HINSTANCE__ *module, wchar_t *filename, unsigned long size);
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace asset_paths {

inline std::filesystem::path executableDir() {
  std::error_code ec;
#if defined(_WIN32)
  (void)ec;
  std::wstring buf(260, L'\0');
  for (;;) {
    unsigned long n =
        GetModuleFileNameW(nullptr, buf.data(), (unsigned long)buf.size());
    if (n == 0)
      return {};
    if (n < buf.size()) {
      buf.resize(n);
      break;
    }
    buf.resize(buf.size() * 2);
  }
  return std::filesystem::path(buf).parent_path();
#elif defined(__APPLE__)
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string buf(size, '\0');
  if (_NSGetExecutablePath(buf.data(), &size) != 0)
    return {};
  auto exe = std::filesystem::weakly_canonical(buf.c_str(), ec);
  return ec ? std::filesystem::path{} : exe.parent_path();
#else
  auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  return ec ? std::filesystem::path{} : exe.parent_path();
#endif
}

inline bool isDir(const std::filesystem::path &p) {
  std::error_code ec;
  return !p.empty() && std::filesystem::is_directory(p, ec);
}

// A packaged data root holds both third_party/ and assets/.
inline bool isDataRoot(const std::filesystem::path &p) {
  return isDir(p / "third_party") && isDir(p / "assets");
}

// The packaged data root, or an empty path for dev builds.
inline const std::filesystem::path &packagedRoot() {
  static const std::filesystem::path root = [] {
    if (const char *env = std::getenv("OUTCROP_DATA_ROOT"); env && *env) {
      std::filesystem::path p(env);
      if (isDataRoot(p))
        return p;
    }
    auto exe = executableDir();
    if (isDataRoot(exe))
      return exe;
    if (!exe.empty() && exe.filename() == "bin" && isDataRoot(exe.parent_path()))
      return exe.parent_path();
    return std::filesystem::path{};
  }();
  return root;
}

// Packaged <root>/<rel> when the root exists, else the dev path. main()
// switches into the packaged root, so the packaged path comes back relative
// ("./third_party"). That keeps it ASCII for the narrow-char C APIs (libpng,
// json-c) even when the bundle sits under a non-ASCII Windows user folder.
inline std::filesystem::path pick(const char *rel,
                                  const std::filesystem::path &devPath) {
  const auto &root = packagedRoot();
  if (!root.empty()) {
    std::error_code ec;
    auto p = root / rel;
    if (!std::filesystem::exists(p, ec))
      return devPath;
    auto cwd = std::filesystem::current_path(ec);
    if (!ec && std::filesystem::equivalent(cwd, root, ec) && !ec)
      return std::filesystem::path(".") / rel;
    return p;
  }
  return devPath;
}

} // namespace asset_paths

#ifdef WORLD_DATA_DIR
namespace asset_paths {
inline const std::filesystem::path &worldDataDir() {
  static const std::filesystem::path p =
      pick("third_party", std::filesystem::path(WORLD_DATA_DIR));
  return p;
}
} // namespace asset_paths
#undef WORLD_DATA_DIR
#define WORLD_DATA_DIR (::asset_paths::worldDataDir())
#endif

#ifdef CROWN_BRICK_DIR
namespace asset_paths {
inline const std::filesystem::path &crownBrickDir() {
  static const std::filesystem::path p =
      pick("crowns", std::filesystem::path(CROWN_BRICK_DIR));
  return p;
}
} // namespace asset_paths
#undef CROWN_BRICK_DIR
#define CROWN_BRICK_DIR (::asset_paths::crownBrickDir())
#endif

#ifdef FLIGHT_BODY_PATH
namespace asset_paths {
inline const std::filesystem::path &flightBodyPath() {
  static const std::filesystem::path p =
      pick("assets/creatures/cliff-runner/flight-body.bin",
           std::filesystem::path(FLIGHT_BODY_PATH));
  return p;
}
} // namespace asset_paths
#undef FLIGHT_BODY_PATH
#define FLIGHT_BODY_PATH (::asset_paths::flightBodyPath())
#endif
