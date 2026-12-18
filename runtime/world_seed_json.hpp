#pragma once
#include "world_seed.hpp"
#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json-c/json.h>
#include <limits>
#include <memory>
#include <vector>

namespace planet::seed_io {
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
// Tidal currents and inlet flows stay finite in binary32 up to this gain.
inline constexpr float maxMoonTideScale = 100;
inline constexpr float minStormIntensity = .1f, maxStormIntensity = 4.f;
struct Scalar {
  const char *name;
  float WorldSeed::*member;
  float low, high;
};
// Supported by the metre-scale terrain charts, atmospheric LUT and time
// integrators.
inline constexpr Scalar scalars[]{
    {"planetRadius", &WorldSeed::planetRadius, 200000, 1500000},
    {"axialTiltDeg", &WorldSeed::axialTiltDeg, -90, 90},
    {"atmosphereDensity", &WorldSeed::atmosphereDensity, .05f, 5},
    {"atmosphereScaleHeight", &WorldSeed::atmosphereScaleHeight, 1000, 30000},
    {"mieHaze", &WorldSeed::mieHaze, 0, 8},
    {"seaLevelOffset", &WorldSeed::seaLevelOffset, -3000, 3000},
    {"climateTempBiasC", &WorldSeed::climateTempBiasC, -60, 60},
    {"climateMoistureScale", &WorldSeed::climateMoistureScale, 0, 4},
    {"moonTideScale", &WorldSeed::moonTideScale, 0, maxMoonTideScale},
    {"windScale", &WorldSeed::windScale, .1f, 4},
    {"islandArcStrength", &WorldSeed::islandArcStrength, 0, 1}};
inline uint64_t uint64(const std::string &text) {
  uint64_t n;
  auto end = text.data() + text.size();
  auto result = std::from_chars(text.data(), end, n);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::invalid_argument("Invalid unsigned 64-bit seed: " + text);
  return n;
}
// FIPS 180-4 SHA-256 over canonical seed JSON bytes for lock integrity.
inline std::string sha256Hex(const std::string &bytes) {
  static constexpr std::array<uint32_t, 64> k{
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  auto rotr = [](uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); };
  std::array<uint32_t, 8> h{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::vector<uint8_t> msg(bytes.begin(), bytes.end());
  const uint64_t bits = uint64_t(msg.size()) * 8u;
  msg.push_back(0x80u);
  while (msg.size() % 64u != 56u)
    msg.push_back(0u);
  for (int i = 7; i >= 0; --i)
    msg.push_back(uint8_t((bits >> (i * 8)) & 0xffu));
  for (size_t off = 0; off < msg.size(); off += 64u) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(msg[off + size_t(i) * 4u]) << 24u) |
             (uint32_t(msg[off + size_t(i) * 4u + 1u]) << 16u) |
             (uint32_t(msg[off + size_t(i) * 4u + 2u]) << 8u) |
             uint32_t(msg[off + size_t(i) * 4u + 3u]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5],
             g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = hh + S1 + ch + k[size_t(i)] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }
  static constexpr char hex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (size_t i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j)
      out[i * 8 + size_t(j)] = hex[(h[i] >> ((7 - j) * 4)) & 0xfu];
  }
  return out;
}
inline Json buildJsonObject(const WorldSeed &s) {
  Json o(json_object_new_object(), json_object_put);
  auto add = [&](const char *key, json_object *v) {
    json_object_object_add(o.get(), key, v);
  };
  // Shortest decimals that round-trip to the original binary32 or binary64.
  auto decimal = [](auto value) {
    char buffer[64];
    auto end = std::to_chars(buffer, buffer + sizeof(buffer) - 1, value).ptr;
    *end = 0;
    return json_object_new_double_s(value, buffer);
  };
  add("schemaVersion", json_object_new_int(1));
  add("seedId", json_object_new_string(s.seedId.c_str()));
  // Decimal strings survive JSON readers that store numbers in binary64.
  add("masterSeed",
      json_object_new_string(std::to_string(s.masterSeed).c_str()));
  add("tectonicSeed",
      json_object_new_string(std::to_string(s.tectonicSeed).c_str()));
  add("surfaceGravity", decimal(s.surfaceGravity));
  add("rotationPeriodSec", decimal(s.rotationPeriodSec));
  for (auto f : scalars)
    add(f.name, decimal(s.*f.member));
  // Omit default stormIntensity so canonical JSON stays byte-exact with S1.
  if (s.stormIntensity != 1.f)
    add("stormIntensity", decimal(s.stormIntensity));
  auto tint = json_object_new_array();
  for (float v : {s.rayleighTint.x, s.rayleighTint.y, s.rayleighTint.z})
    json_object_array_add(tint, decimal(v));
  add("rayleighTint", tint);
  add("moonSystem", json_object_new_string(s.moonSystem.c_str()));
  return o;
}
inline std::string encode(const WorldSeed &s) {
  Json o = buildJsonObject(s);
  return std::string(
             json_object_to_json_string_ext(o.get(), JSON_C_TO_STRING_PRETTY)) +
         "\n";
}
inline std::string contentHash(const WorldSeed &s) {
  return sha256Hex(encode(s));
}
inline std::string encodeLocked(const WorldSeed &s,
                                const std::string &outpostManifest = {},
                                const std::string &stripMineManifest = {}) {
  Json o = buildJsonObject(s);
  json_object_object_add(o.get(), "locked", json_object_new_boolean(1));
  json_object_object_add(o.get(), "contentHash",
                         json_object_new_string(contentHash(s).c_str()));
  if (!outpostManifest.empty())
    json_object_object_add(o.get(), "outpostManifest",
                           json_object_new_string(outpostManifest.c_str()));
  if (!stripMineManifest.empty())
    json_object_object_add(o.get(), "stripMineManifest",
                           json_object_new_string(stripMineManifest.c_str()));
  return std::string(
             json_object_to_json_string_ext(o.get(), JSON_C_TO_STRING_PRETTY)) +
         "\n";
}
struct DecodedManifest {
  WorldSeed seed;
  bool locked = false;
  std::string contentHash;
  std::string outpostManifest;
  std::string stripMineManifest;
};
inline DecodedManifest decodeManifest(const std::string &text) {
  if (text.size() > 65536)
    throw std::invalid_argument("Oversized world manifest");
  std::unique_ptr<json_tokener, decltype(&json_tokener_free)> tok(
      json_tokener_new(), json_tokener_free);
  json_tokener_set_flags(tok.get(),
                         JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
  Json root(
      json_tokener_parse_ex(tok.get(), text.c_str(), int(text.size() + 1)),
      json_object_put);
  if (!root || json_tokener_get_error(tok.get()) != json_tokener_success ||
      !json_object_is_type(root.get(), json_type_object) ||
      text.find('\0') != std::string::npos)
    throw std::invalid_argument("Invalid world manifest");
  auto get = [&](const char *name) {
    json_object *v = nullptr;
    if (!json_object_object_get_ex(root.get(), name, &v))
      throw std::invalid_argument(std::string("Missing world parameter: ") +
                                  name);
    return v;
  };
  auto string = [&](const char *name) -> std::string {
    auto v = get(name);
    if (!json_object_is_type(v, json_type_string) ||
        !json_object_get_string_len(v) ||
        size_t(json_object_get_string_len(v)) !=
            std::char_traits<char>::length(json_object_get_string(v)))
      throw std::invalid_argument(std::string("Invalid world string: ") + name);
    return json_object_get_string(v);
  };
  auto number = [](json_object *v, const char *name, double low, double high) {
    double n = json_object_get_double(v);
    if (!(json_object_is_type(v, json_type_double) ||
          json_object_is_type(v, json_type_int)) ||
        !(low <= n && n <= high))
      throw std::invalid_argument(std::string("Invalid world parameter: ") +
                                  name);
    return n;
  };
  number(get("schemaVersion"), "schemaVersion", 1, 1);
  DecodedManifest out;
  WorldSeed &s = out.seed;
  s.seedId = string("seedId");
  s.masterSeed = uint64(string("masterSeed"));
  s.tectonicSeed = uint64(string("tectonicSeed"));
  s.surfaceGravity = number(get("surfaceGravity"), "surfaceGravity", .5, 40);
  s.rotationPeriodSec =
      number(get("rotationPeriodSec"), "rotationPeriodSec", 3600, 500000);
  // Compare in binary32, the stored precision. The decimal 0.05 lies below
  // the binary32 bound .05f and must still select it.
  for (auto f : scalars) {
    float value = float(number(get(f.name), f.name,
                               std::numeric_limits<float>::lowest(),
                               std::numeric_limits<float>::max()));
    if (!(f.low <= value && value <= f.high))
      throw std::invalid_argument(std::string("Invalid world parameter: ") +
                                  f.name);
    s.*f.member = value;
  }
  if (json_object *stormObj = nullptr;
      json_object_object_get_ex(root.get(), "stormIntensity", &stormObj)) {
    float value = float(number(stormObj, "stormIntensity",
                               std::numeric_limits<float>::lowest(),
                               std::numeric_limits<float>::max()));
    if (!(minStormIntensity <= value && value <= maxStormIntensity))
      throw std::invalid_argument("Invalid world parameter: stormIntensity");
    s.stormIntensity = value;
  }
  auto tint = get("rayleighTint");
  if (!json_object_is_type(tint, json_type_array) ||
      json_object_array_length(tint) != 3)
    throw std::invalid_argument("Invalid rayleighTint");
  auto band = [&](int i) {
    return float(
        number(json_object_array_get_idx(tint, i), "rayleighTint", .01, 8));
  };
  s.rayleighTint = {band(0), band(1), band(2)};
  s.moonSystem = string("moonSystem");
  if (s.moonSystem != "none" && s.moonSystem != "single" &&
      s.moonSystem != "twin" && s.moonSystem != "tyrant")
    throw std::invalid_argument("Invalid moonSystem");
  if (json_object *lockedObj = nullptr;
      json_object_object_get_ex(root.get(), "locked", &lockedObj)) {
    if (!json_object_is_type(lockedObj, json_type_boolean))
      throw std::invalid_argument("Invalid world parameter: locked");
    out.locked = json_object_get_boolean(lockedObj) != 0;
  }
  if (json_object *outpostObj = nullptr;
      json_object_object_get_ex(root.get(), "outpostManifest", &outpostObj)) {
    if (!json_object_is_type(outpostObj, json_type_string) ||
        !json_object_get_string_len(outpostObj))
      throw std::invalid_argument("Invalid world string: outpostManifest");
    out.outpostManifest = json_object_get_string(outpostObj);
  }
  if (json_object *mineObj = nullptr;
      json_object_object_get_ex(root.get(), "stripMineManifest", &mineObj)) {
    if (!json_object_is_type(mineObj, json_type_string) ||
        !json_object_get_string_len(mineObj))
      throw std::invalid_argument("Invalid world string: stripMineManifest");
    out.stripMineManifest = json_object_get_string(mineObj);
  }
  if (json_object *hashObj = nullptr;
      json_object_object_get_ex(root.get(), "contentHash", &hashObj)) {
    if (!json_object_is_type(hashObj, json_type_string) ||
        !json_object_get_string_len(hashObj))
      throw std::invalid_argument("Invalid world string: contentHash");
    out.contentHash = json_object_get_string(hashObj);
    const std::string expected = contentHash(s);
    if (out.contentHash != expected)
      throw std::invalid_argument("World manifest contentHash mismatch");
  }
  return out;
}
inline WorldSeed decode(const std::string &text) {
  return decodeManifest(text).seed;
}
inline DecodedManifest selectManifest(const std::string &selector) {
  if (selector.find_first_not_of("0123456789") == std::string::npos)
    return {numericWorld(uint64(selector)), false, {}, {}, {}};
  if (std::filesystem::is_regular_file(selector)) {
    if (std::filesystem::file_size(selector) > 65536)
      throw std::invalid_argument("Oversized world manifest");
    std::ifstream in(selector);
    return decodeManifest({std::istreambuf_iterator<char>(in), {}});
  }
  return {presetWorld(selector), false, {}, {}, {}};
}
inline WorldSeed select(const std::string &selector) {
  return selectManifest(selector).seed;
}
inline void saveTextAtomic(const std::filesystem::path &path,
                           const std::string &data) {
  if (path.has_parent_path())
    std::filesystem::create_directories(path.parent_path());
  // Reserve a private sibling directory so concurrent exporters never share
  // a partially written file. Rename on the same filesystem publishes it.
  auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path temporary;
  for (unsigned i = 0;; ++i) {
    temporary = path.string() + ".tmp." + std::to_string(tick) + "." +
                std::to_string(i);
    if (std::filesystem::create_directory(temporary))
      break;
  }
  try {
    auto pending = temporary / "seed.json";
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(pending, std::ios::binary);
    out << data;
    out.close();
    std::filesystem::rename(pending, path);
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove_all(temporary, ignored);
    throw;
  }
  std::filesystem::remove(temporary);
}
inline void save(const std::filesystem::path &path, const WorldSeed &s) {
  saveTextAtomic(path, encode(s));
}
inline void saveLocked(const std::filesystem::path &path, const WorldSeed &s,
                       const std::string &outpostManifest = {},
                       const std::string &stripMineManifest = {}) {
  saveTextAtomic(path, encodeLocked(s, outpostManifest, stripMineManifest));
}
inline uint64_t terrainSaveKey(const WorldSeed &s) {
  auto bytes = encode(s);
  if (bytes == encode(WorldSeed::canonical()))
    return 0; // Existing hero save.
  uint64_t hash = UINT64_C(14695981039346656037);
  for (unsigned char c : bytes)
    hash = (hash ^ c) * UINT64_C(1099511628211);
  return hash;
}
} // namespace planet::seed_io
