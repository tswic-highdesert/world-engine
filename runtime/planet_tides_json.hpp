#pragma once
#include "planet_tides_orbit.hpp"
#include <json-c/json.h>
#include <memory>

namespace planet::tides {
namespace json {
using Ptr = std::unique_ptr<json_object, decltype(&json_object_put)>;
inline auto object() { return json_object_new_object(); }
inline auto array() { return json_object_new_array(); }
inline void add(json_object *root, const char *key, json_object *obj) {
  json_object_object_add(root, key, obj);
}
inline void add(json_object *root, const char *key, double val) {
  add(root, key, json_object_new_double(val));
}
inline void add(json_object *root, const char *key, const std::string &val) {
  add(root, key, json_object_new_string(val.c_str()));
}
template <class Range> inline auto numbers(const Range &xs) {
  auto out = array();
  for (auto x : xs)
    json_object_array_add(out, json_object_new_double(x));
  return out;
}
inline auto direction(Axis a) {
  return numbers(std::array<double, 3>{a.x, a.y, a.z});
}
inline void require(bool ok, const char *what) {
  if (!ok)
    throw std::invalid_argument(std::string("MoonSystem JSON: ") + what);
}
inline auto get(json_object *o, const char *k) {
  json_object *child = nullptr;
  require(json_object_object_get_ex(o, k, &child), k);
  return child;
}
inline double numeric(json_object *o) {
  require(json_object_is_type(o, json_type_double) ||
              json_object_is_type(o, json_type_int),
          "expected number");
  return json_object_get_double(o);
}
inline double number(json_object *o, const char *k) {
  return numeric(get(o, k));
}
inline std::string name(json_object *o) {
  auto value = get(o, "name");
  require(json_object_is_type(value, json_type_string), "name");
  return json_object_get_string(value);
}
inline auto list(json_object *o, const char *k, size_t maximum) {
  auto a = get(o, k);
  require(json_object_is_type(a, json_type_array) &&
              json_object_array_length(a) <= maximum,
          k);
  return a;
}
template <class F> inline void each(json_object *a, F f) {
  for (size_t i = 0; i < json_object_array_length(a); ++i)
    f(json_object_array_get_idx(a, i));
}
inline std::vector<double> numbers(json_object *o, const char *key,
                                   size_t maximum) {
  std::vector<double> v;
  each(list(o, key, maximum), [&](auto x) { v.push_back(numeric(x)); });
  return v;
}
inline Axis direction(json_object *o, const char *key) {
  auto v = numbers(o, key, 3);
  require(v.size() == 3, key);
  return {v[0], v[1], v[2]};
}
} // namespace json
// Returned root owns its children; caller releases with json_object_put.
inline json_object *toJson(const MoonSystem &s) {
  if (auto err = validate(s); !err.empty())
    throw std::invalid_argument(err);
  using namespace json;
  auto root = object(), sys = object();
  add(root, "moons", sys);
  add(sys, "schema", json_object_new_int(1));
  add(sys, "lagRad", s.lagRad);
  add(sys, "gain", s.gain);
  add(sys, "maxAbsLevelM", s.maxAbsLevelM);
  add(sys, "removePermanent", json_object_new_boolean(s.removePermanent));
  auto bodies = array(), sites = array(), basins = array();
  add(sys, "bodies", bodies);
  add(sys, "sites", sites);
  add(sys, "basins", basins);
  for (const auto &m : s.moons) {
    auto o = object();
    json_object_array_add(bodies, o);
    add(o, "name", m.name);
    add(o, "massRatio", m.massRatio);
    add(o, "radiusM", m.radiusM);
    add(o, "semiMajorM", m.semiMajorM);
    add(o, "eccentricity", m.eccentricity);
    add(o, "inclination", m.inclination);
    add(o, "ascendingNode", m.ascendingNode);
    add(o, "periapsisArg", m.periapsisArg);
    add(o, "meanAnomaly0", m.meanAnomaly0);
    add(o, "albedo", m.albedo);
    add(o, "roughness", m.roughness);
    add(o, "surfaceSeed", json_object_new_int64(m.surfaceSeed));
  }
  for (const auto &site : s.sites) {
    auto o = object();
    json_object_array_add(sites, o);
    add(o, "direction", direction(site.direction));
    add(o, "radiusM", site.radiusM);
    add(o, "gain", site.gain);
    add(o, "delayS", site.delayS);
    add(o, "asymmetry", site.asymmetry);
    add(o, "deriveFromTrunk", json_object_new_boolean(site.deriveFromTrunk));
    add(o, "surveySquare", json_object_new_boolean(site.surveySquare));
  }
  for (const auto &b : s.basins) {
    auto o = object();
    json_object_array_add(basins, o);
    add(o, "name", b.name);
    add(o, "frameOrigin", direction(b.frameOrigin));
    add(o, "along", direction(b.along));
    add(o, "across", direction(b.across));
    add(o, "fault", numbers(b.fault));
    add(o, "seawardSign", b.seawardSign);
    add(o, "regionRadiusM", b.regionRadiusM);
    add(o, "sillBlendM", b.sillBlendM);
    add(o, "riverInflow", b.riverInflow);
    add(o, "inletLength", b.inletLength);
    add(o, "manning", b.manning);
    add(o, "entryExitLoss", b.entryExitLoss);
    add(o, "area", numbers(b.area));
    add(o, "section", numbers(b.section));
    add(o, "radius", numbers(b.radius));
  }
  return root;
}
inline MoonSystem fromJson(json_object *root) {
  using namespace json;
  auto sys = get(root, "moons");
  require(number(sys, "schema") == 1, "unsupported schema");
  MoonSystem s;
  s.lagRad = number(sys, "lagRad");
  s.gain = number(sys, "gain");
  s.maxAbsLevelM = number(sys, "maxAbsLevelM");
  auto perm = get(sys, "removePermanent");
  require(json_object_is_type(perm, json_type_boolean), "removePermanent");
  s.removePermanent = json_object_get_boolean(perm);
  each(list(sys, "bodies", 4), [&](auto o) {
    double seed = number(o, "surfaceSeed");
    require(seed >= 0 && seed <= UINT32_MAX && seed == std::floor(seed),
            "surfaceSeed");
    s.moons.push_back({name(o), number(o, "massRatio"), number(o, "radiusM"),
                       number(o, "semiMajorM"), number(o, "eccentricity"),
                       number(o, "inclination"), number(o, "ascendingNode"),
                       number(o, "periapsisArg"), number(o, "meanAnomaly0"),
                       number(o, "albedo"), number(o, "roughness"),
                       uint32_t(seed)});
  });
  each(list(sys, "sites", 7), [&](auto o) {
    json_object *derive = nullptr;
    json_object *square = nullptr;
    if (json_object_object_get_ex(o, "surveySquare", &square))
      require(json_object_is_type(square, json_type_boolean), "surveySquare");
    if (json_object_object_get_ex(o, "deriveFromTrunk", &derive))
      require(json_object_is_type(derive, json_type_boolean),
              "deriveFromTrunk");
    s.sites.push_back({direction(o, "direction"), number(o, "radiusM"),
                       number(o, "gain"), number(o, "delayS"),
                       number(o, "asymmetry"),
                       bool(derive && json_object_get_boolean(derive)),
                       bool(square && json_object_get_boolean(square))});
  });
  each(list(sys, "basins", 2), [&](auto o) {
    BasinSpec b;
    b.name = name(o);
    b.frameOrigin = direction(o, "frameOrigin");
    b.along = direction(o, "along");
    b.across = direction(o, "across");
    auto f = numbers(o, "fault", 6);
    require(f.size() == 6, "fault");
    std::copy(f.begin(), f.end(), b.fault.begin());
    b.seawardSign = number(o, "seawardSign");
    b.regionRadiusM = number(o, "regionRadiusM");
    b.sillBlendM = number(o, "sillBlendM");
    b.riverInflow = number(o, "riverInflow");
    b.inletLength = number(o, "inletLength");
    b.manning = number(o, "manning");
    b.entryExitLoss = number(o, "entryExitLoss");
    auto readTable = [&](const char *k, auto &table) {
      auto v = numbers(o, k, 73);
      table.assign(v.begin(), v.end());
    };
    readTable("area", b.area);
    readTable("section", b.section);
    readTable("radius", b.radius);
    s.basins.push_back(std::move(b));
  });
  if (auto err = validate(s); !err.empty())
    throw std::invalid_argument(err);
  return s;
}
struct WorldSeed {
  MoonSystem moons = heroMoons();
};
inline json_object *toJson(const WorldSeed &seed) { return toJson(seed.moons); }
inline WorldSeed worldSeedFromJson(json_object *root) {
  return {fromJson(root)};
}
} // namespace planet::tides
