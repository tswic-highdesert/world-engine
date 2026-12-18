#include "outpost_stamps.hpp"
#include "world_seed_json.hpp"

#include <json-c/json.h>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace planet::outpost {
namespace {

constexpr size_t maxRecords = 16384, maxDocumentBytes = 64 * 1024 * 1024;
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;

void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::invalid_argument(message);
}

// Identifiers and asset names are printable UTF-8. In particular, a NUL in a
// decoded JSON string must never alias an existing identifier.
bool validName(std::string_view s) {
  if (s.empty() || s.size() > 1024)
    return false;
  for (size_t i = 0; i < s.size();) {
    unsigned c = static_cast<unsigned char>(s[i++]);
    if (c < 32 || c == 127)
      return false;
    if (c < 128)
      continue;
    unsigned count = c < 224 ? 1 : c < 240 ? 2 : 3;
    if (c < 194 || c > 244 || count > s.size() - i)
      return false;
    unsigned value = c & (0x7fu >> (count + 1));
    for (unsigned j = 0; j < count; ++j) {
      unsigned next = static_cast<unsigned char>(s[i++]);
      if ((next & 192) != 128)
        return false;
      value = (value << 6) | (next & 63);
    }
    if ((count == 2 && value < 0x800) || (count == 3 && value < 0x10000) ||
        (value >= 0xd800 && value <= 0xdfff) || value > 0x10ffff)
      return false;
  }
  return true;
}

const char *kindName(StampKind kind) {
  switch (kind) {
  case StampKind::FlattenPad:
    return "flatten_pad";
  case StampKind::GradeRamp:
    return "grade_ramp";
  case StampKind::CarveTrench:
    return "carve_trench";
  }
  throw std::invalid_argument("unknown stamp kind");
}
StampKind readKind(const std::string &s) {
  for (auto k :
       {StampKind::FlattenPad, StampKind::GradeRamp, StampKind::CarveTrench})
    if (s == kindName(k))
      return k;
  throw std::invalid_argument("unknown stamp kind: " + s);
}

void checkManifest(const Manifest &m, double worldRadius = radius) {
  if (m.version == 1)
    require(m.seed <= UINT32_MAX && m.worldLock.empty(), "invalid version 1 layout seed");
  else {
    require(m.version == 2, "unsupported outpost manifest version");
    require(seed_io::decode(m.worldLock).masterSeed == m.seed, "inconsistent outpost world lock");
  }
  if (!m.stripMineManifest.empty())
    require(validName(m.stripMineManifest), "invalid hosted stripMineManifest reference");
  require(m.stamps.size() <= maxRecords &&
              m.structures.size() <= maxRecords - m.stamps.size(),
          "too many outpost records");
  std::set<std::string_view> ids;
  auto check = [&](const auto &item) {
    require(validName(item.id), "invalid outpost ID");
    require(ids.insert(item.id).second, "duplicate outpost ID: " + item.id);
    const auto &p = item.pose;
    require(
        std::abs(p.latitudeDeg) <= 90. && std::abs(p.longitudeDeg) <= 180. &&
            std::isfinite(p.headingDeg) && std::isfinite(p.altitudeOffset) &&
            p.scale > 0. && std::isfinite(p.scale),
        "invalid pose: " + item.id);
    const auto &e = item.footprint;
    double a = p.scale * e.halfLength, b = p.scale * e.halfWidth;
    // Both joins must be distinguishable at the precision of a unit direction.
    double resolution = 8. * std::numeric_limits<double>::epsilon() * worldRadius;
    require(a > resolution && b > resolution && std::isfinite(a) &&
                std::isfinite(b) && 1. + e.shoulder > 1. &&
                std::min(a, b) * e.shoulder > resolution &&
                std::max(a, b) * (1. + e.shoulder) < .5 * pi * worldRadius,
            "invalid ellipse or unresolved shoulder: " + item.id);
  };
  for (const auto &s : m.stamps) {
    check(s);
    (void)kindName(s.kind);
    require(std::isfinite(s.grade) &&
                (s.kind == StampKind::GradeRamp || s.grade == 0.),
            "grade applies only to a grade_ramp: " + s.id);
    if (s.kind == StampKind::CarveTrench) {
      double cut = s.depth * s.pose.scale - s.pose.altitudeOffset;
      require(s.depth > 0. && std::isfinite(cut) && cut > 0.,
              "trench must cut below local ground: " + s.id);
    } else {
      require(s.depth == 0., "depth applies only to a carve_trench: " + s.id);
    }
  }
  for (const auto &s : m.structures) {
    check(s);
    require(validName(s.asset), "invalid structure asset: " + s.id);
  }
}

json_object *get(json_object *obj, const char *key) {
  json_object *field = nullptr;
  require(json_object_object_get_ex(obj, key, &field),
          std::string("missing field: ") + key);
  return field;
}
void fields(json_object *obj, int count) {
  require(json_object_is_type(obj, json_type_object) &&
              json_object_object_length(obj) == count,
          "unexpected object fields");
}
double number(json_object *obj, const char *key) {
  auto v = get(obj, key);
  require(json_object_is_type(v, json_type_int) ||
              json_object_is_type(v, json_type_double),
          std::string("expected number: ") + key);
  return json_object_get_double(v);
}
uint32_t unsigned32(json_object *obj, const char *key) {
  auto v = get(obj, key);
  require(json_object_is_type(v, json_type_int) &&
              json_object_get_int64(v) >= 0 &&
              json_object_get_uint64(v) <= UINT32_MAX,
          std::string("expected uint32: ") + key);
  return static_cast<uint32_t>(json_object_get_uint64(v));
}
std::string name(json_object *obj, const char *key) {
  auto v = get(obj, key);
  require(json_object_is_type(v, json_type_string),
          std::string("expected string: ") + key);
  return {json_object_get_string(v),
          static_cast<size_t>(json_object_get_string_len(v))};
}

Pose readPose(json_object *v) {
  fields(v, 5);
  return {number(v, "latitudeDeg"), number(v, "longitudeDeg"),
          number(v, "altitudeOffset"), number(v, "headingDeg"),
          number(v, "scale")};
}
Ellipse readEllipse(json_object *v) {
  fields(v, 3);
  return {number(v, "halfLength"), number(v, "halfWidth"),
          number(v, "shoulder")};
}
template <class F> void readArray(json_object *root, const char *key, F read) {
  auto a = get(root, key);
  require(json_object_is_type(a, json_type_array) &&
              json_object_array_length(a) <= maxRecords,
          std::string("invalid array: ") + key);
  for (size_t i = 0; i < json_object_array_length(a); ++i) {
    try {
      read(json_object_array_get_idx(a, i));
    } catch (const std::invalid_argument &e) {
      throw std::invalid_argument(std::string(key) + "[" + std::to_string(i) +
                                  "]: " + e.what());
    }
  }
}
// json-c resolves duplicate keys by keeping the final value, including keys
// written with different Unicode escapes. A validated JSON document has one
// unquoted colon per object member. Count both representations before accepting
// a document, so an ambiguous edit cannot silently replace its earlier value.
size_t keyCount(json_object *v) {
  size_t count = 0;
  if (json_object_is_type(v, json_type_object)) {
    json_object_object_foreach(v, key, child) {
      (void)key;
      count += 1 + keyCount(child);
    }
  } else if (json_object_is_type(v, json_type_array)) {
    for (size_t i = 0; i < json_object_array_length(v); ++i)
      count += keyCount(json_object_array_get_idx(v, i));
  }
  return count;
}
void checkUniqueKeys(std::string_view bytes, json_object *root) {
  size_t count = 0;
  bool quoted = false;
  for (size_t i = 0; i < bytes.size(); ++i) {
    if (quoted && bytes[i] == '\\') {
      ++i;
      require(bytes.substr(i, 5) != "u0000", "NUL in manifest string");
    } else if (bytes[i] == '"') {
      quoted = !quoted;
    } else if (!quoted && bytes[i] == ':') {
      ++count;
    }
  }
  require(count == keyCount(root), "duplicate outpost manifest field");
}
Manifest decode(const std::string &bytes, std::optional<double> worldRadius) {
  std::unique_ptr<json_tokener, decltype(&json_tokener_free)> parser(
      json_tokener_new(), json_tokener_free);
  json_tokener_set_flags(parser.get(),
                         JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
  Json root(json_tokener_parse_ex(parser.get(), bytes.data(),
                                  static_cast<int>(bytes.size())),
            json_object_put);
  require(json_tokener_get_error(parser.get()) == json_tokener_success &&
              json_tokener_get_parse_end(parser.get()) == bytes.size(),
          "invalid JSON at byte " +
              std::to_string(json_tokener_get_parse_end(parser.get())));
  json_object *mineField = nullptr;
  bool hasMineRef = json_object_is_type(root.get(), json_type_object) &&
                    json_object_object_get_ex(root.get(), "stripMineManifest", &mineField);
  fields(root.get(), hasMineRef ? 5 : 4);
  checkUniqueKeys(bytes, root.get());
  Manifest m;
  m.version = unsigned32(root.get(), "version");
  if (m.version == 1) {
    m.seed = unsigned32(root.get(), "seed");
    if (!worldRadius) worldRadius = WorldParameters{numericWorld(m.seed)}.seaRadius;
  } else {
    require(m.version == 2, "unsupported outpost manifest version");
    auto locked = seed_io::decode(json_object_to_json_string(get(root.get(), "world")));
    m.seed = locked.masterSeed;
    m.worldLock = seed_io::encode(locked);
    worldRadius = WorldParameters{locked}.seaRadius;
  }
  if (hasMineRef) {
    m.stripMineManifest = name(root.get(), "stripMineManifest");
    require(validName(m.stripMineManifest), "invalid hosted stripMineManifest reference");
  }
  readArray(root.get(), "stamps", [&](json_object *v) {
    auto k = readKind(name(v, "kind"));
    fields(v, k == StampKind::FlattenPad ? 4 : 5);
    Stamp s{name(v, "id"), k, readPose(get(v, "pose")),
            readEllipse(get(v, "footprint"))};
    if (k == StampKind::GradeRamp)
      s.grade = number(v, "grade");
    if (k == StampKind::CarveTrench)
      s.depth = number(v, "depth");
    m.stamps.push_back(std::move(s));
  });
  readArray(root.get(), "structures", [&](json_object *v) {
    bool snapNormal = false;
    json_object *snapField = nullptr;
    if (json_object_is_type(v, json_type_object) &&
        json_object_object_get_ex(v, "snapNormal", &snapField)) {
      fields(v, 5);
      require(json_object_is_type(snapField, json_type_boolean),
              "expected boolean: snapNormal");
      snapNormal = json_object_get_boolean(snapField) != 0;
    } else {
      fields(v, 4);
    }
    m.structures.push_back({name(v, "id"), name(v, "asset"),
                            readPose(get(v, "pose")),
                            readEllipse(get(v, "footprint")), snapNormal});
  });
  checkManifest(m, *worldRadius);
  return m;
}

// to_chars gives the shortest locale-independent decimal that decodes back to
// the same double, independent of the json-c library's global format setting.
void addNumber(json_object *o, const char *key, double d) {
  char buffer[64];
  auto result = std::to_chars(buffer, buffer + sizeof(buffer) - 1,
                              d == 0. ? 0. : d, std::chars_format::general);
  *result.ptr = '\0';
  json_object_object_add(o, key, json_object_new_double_s(d, buffer));
}
json_object *record(json_object *list, const std::string &id, const Pose &p,
                    const Ellipse &e) {
  auto o = json_object_new_object();
  json_object_array_add(list, o);
  json_object_object_add(o, "id", json_object_new_string(id.c_str()));
  auto pose = json_object_new_object();
  json_object_object_add(o, "pose", pose);
  addNumber(pose, "latitudeDeg", p.latitudeDeg);
  addNumber(pose, "longitudeDeg", p.longitudeDeg);
  addNumber(pose, "altitudeOffset", p.altitudeOffset);
  addNumber(pose, "headingDeg", p.headingDeg);
  addNumber(pose, "scale", p.scale);
  auto ellipse = json_object_new_object();
  json_object_object_add(o, "footprint", ellipse);
  addNumber(ellipse, "halfLength", e.halfLength);
  addNumber(ellipse, "halfWidth", e.halfWidth);
  addNumber(ellipse, "shoulder", e.shoulder);
  return o;
}
std::string encode(const Manifest &m) {
  Json root(json_object_new_object(), json_object_put);
  json_object_object_add(root.get(), "version",
                         json_object_new_uint64(m.version));
  if (m.version == 1)
    json_object_object_add(root.get(), "seed", json_object_new_uint64(m.seed));
  else
    json_object_object_add(root.get(), "world", json_tokener_parse(m.worldLock.c_str()));
  if (!m.stripMineManifest.empty())
    json_object_object_add(root.get(), "stripMineManifest",
                           json_object_new_string(m.stripMineManifest.c_str()));
  auto stamps = json_object_new_array(), structures = json_object_new_array();
  json_object_object_add(root.get(), "stamps", stamps);
  json_object_object_add(root.get(), "structures", structures);
  for (const auto &s : m.stamps) {
    auto o = record(stamps, s.id, s.pose, s.footprint);
    json_object_object_add(o, "kind", json_object_new_string(kindName(s.kind)));
    if (s.kind == StampKind::GradeRamp)
      addNumber(o, "grade", s.grade);
    if (s.kind == StampKind::CarveTrench)
      addNumber(o, "depth", s.depth);
  }
  for (const auto &s : m.structures) {
    auto o = record(structures, s.id, s.pose, s.footprint);
    json_object_object_add(o, "asset", json_object_new_string(s.asset.c_str()));
    if (s.snapNormal)
      json_object_object_add(o, "snapNormal", json_object_new_boolean(1));
  }
  constexpr int style = JSON_C_TO_STRING_PRETTY | JSON_C_TO_STRING_SPACED |
                        JSON_C_TO_STRING_NOSLASHESCAPE;
  return std::string(json_object_to_json_string_ext(root.get(), style)) + "\n";
}

void systemFailure(const char *operation) {
  throw std::system_error(errno, std::generic_category(), operation);
}
// Thin file-descriptor shims so writeAtomically keeps one code path on POSIX
// and Windows (MinGW/MSVC CRT).
#if defined(_WIN32)
int openUniqueTemp(const std::filesystem::path &dir,
                   std::filesystem::path &tmp) {
  static unsigned counter = 0;
  for (int attempt = 0; attempt < 64; ++attempt) {
    tmp = dir / (".outpost-" + std::to_string(_getpid()) + "-" +
                 std::to_string(counter++));
    int fd = _wopen(tmp.c_str(), _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY,
                    _S_IREAD | _S_IWRITE);
    if (fd >= 0 || errno != EEXIST)
      return fd;
  }
  errno = EEXIST;
  return -1;
}
long long writeFd(int fd, const char *data, size_t size) {
  return _write(fd, data, unsigned(std::min<size_t>(size, 1u << 30)));
}
int syncFd(int fd) { return _commit(fd); }
int closeFd(int fd) { return _close(fd); }
#else
int openUniqueTemp(const std::filesystem::path &dir,
                   std::filesystem::path &tmp) {
  std::string name = (dir / ".outpost-XXXXXX").string();
  int fd = mkstemp(name.data());
  tmp = name;
  return fd;
}
long long writeFd(int fd, const char *data, size_t size) {
  return ::write(fd, data, size);
}
int syncFd(int fd) { return ::fsync(fd); }
int closeFd(int fd) { return ::close(fd); }
#endif

void writeAtomically(const std::filesystem::path &path,
                     const std::string &bytes) {
  std::filesystem::path tmp;
  int fd = openUniqueTemp(path.parent_path(), tmp);
  if (fd < 0)
    systemFailure("create temporary outpost manifest");
  try {
    size_t pos = 0;
    while (pos < bytes.size()) {
      long long n = writeFd(fd, bytes.data() + pos, bytes.size() - pos);
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        systemFailure("write outpost manifest");
      pos += static_cast<size_t>(n);
    }
    if (syncFd(fd) < 0)
      systemFailure("sync outpost manifest");
    int status = closeFd(fd);
    fd = -1;
    if (status < 0)
      systemFailure("close outpost manifest");
    std::filesystem::rename(tmp, path);
  } catch (...) {
    if (fd >= 0)
      closeFd(fd);
    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
    throw;
  }
}

// Public calls have the same transactional error contract for bad files,
// rejected editor input and native-ground sampling failures.
template <class F> bool attempt(std::string &error, F work) {
  try {
    work();
    error.clear();
    return true;
  } catch (const std::exception &e) {
    error = e.what();
    return false;
  }
}

} // namespace

bool matchesWorld(const Manifest &m, const WorldSeed &selected) {
  if (m.seed != selected.masterSeed) return false;
  const auto recorded = m.version == 1 ? seed_io::encode(numericWorld(m.seed)) : m.worldLock;
  return recorded == seed_io::encode(selected);
}

bool validate(const Manifest &m, std::string &error) {
  return attempt(error, [&] { checkManifest(m); });
}
bool load(const std::filesystem::path &path, Manifest &m, std::string &error,
          std::optional<double> worldRadius) {
  return attempt(error, [&] {
    std::ifstream input(path, std::ios::binary);
    require(input.is_open(), "cannot open outpost manifest: " + path.string());
    std::string bytes;
    char chunk[8192];
    do {
      input.read(chunk, sizeof(chunk));
      bytes.append(chunk, static_cast<size_t>(input.gcount()));
      require(bytes.size() <= maxDocumentBytes, "outpost manifest too large");
    } while (input);
    require(input.eof() && !input.bad(),
            "cannot read outpost manifest: " + path.string());
    m = decode(bytes, worldRadius);
  });
}
bool save(const std::filesystem::path &path, const Manifest &m,
          std::string &error) {
  return attempt(error, [&] {
    checkManifest(m);
    auto bytes = encode(m);
    require(bytes.size() <= maxDocumentBytes, "outpost manifest too large");
    writeAtomically(path, bytes);
  });
}
bool prepare(const Manifest &m, const NativeGround &nativeGround,
             PreparedOverlay &overlay, std::string &error) {
  return attempt(error, [&] {
    checkManifest(m);
    PreparedOverlay result;
    result.footprints.reserve(m.stamps.size() + m.structures.size());
    auto add = [&](const auto &item, std::string asset,
                   std::optional<StampKind> kind, double grade, double depth,
                   bool snapNormal) {
      const auto &e = item.footprint;
      const auto &p = item.pose;
      double a = e.halfLength * p.scale, b = e.halfWidth * p.scale;
      double outer = std::max(a, b) * (1. + e.shoulder);
      double chord = 2. * std::sin(.5 * outer / radius);
      result.footprints.push_back({item.id, std::move(asset), kind, p, frame(p),
                                   a, b, e.shoulder, outer, chord * chord, 0.,
                                   grade, depth, snapNormal});
    };
    for (const auto &s : m.stamps)
      add(s, {}, s.kind, s.grade,
          s.kind == StampKind::CarveTrench
              ? s.depth * s.pose.scale - s.pose.altitudeOffset
              : 0.,
          false);
    for (const auto &s : m.structures)
      add(s, s.asset, std::nullopt, 0., 0., s.snapNormal);
    std::sort(result.footprints.begin(), result.footprints.end(),
              [](const auto &a, const auto &b) { return a.id < b.id; });
    for (auto &p : result.footprints) {
      p.anchorHeight = nativeGround(p.frame.up) + p.pose.altitudeOffset;
      require(std::isfinite(std::abs(p.anchorHeight) +
                            std::abs(p.grade) * p.outerRadius),
              "non-finite ground anchor or ramp: " + p.id);
    }
    overlay = std::move(result);
  });
}

} // namespace planet::outpost
