#pragma once
#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace planet {

// Deterministic solid obstacle primitives in a local Y-up tangent frame, shared
// by Human locomotion, Survey Bike physics, and obstacle collision tests.
struct SolidObstacle {
  enum class Shape : uint8_t { Cylinder, Box };
  Shape shape = Shape::Cylinder;
  V3 center{};        // Bottom-center in local tangent metres (y = base elevation)
  V3 right{1, 0, 0};  // Orthonormal basis for Box OBBs
  V3 up{0, 1, 0};
  V3 forward{0, 0, 1};
  float halfX = .5f;  // Cylinder: radius; Box: half-extent along right
  float halfZ = .5f;  // Box: half-extent along forward
  float minY = 0.f;   // Lower Y offset from center.y (e.g., arch overhead lintel)
  float maxY = 4.f;   // Upper Y offset from center.y
  bool walkableTop = false;
  bool bark = false;
};

struct ObstacleHit {
  bool hit = false;
  V3 push{};
  V3 normal{0, 1, 0};
  float penetration = 0.f;
  bool bark = false;
};

struct SolidObstacleField {
  std::vector<SolidObstacle> items;

  void clear() { items.clear(); }
  bool empty() const { return items.empty(); }

  void shiftOrigin(float dx, float dz) {
    const V3 off{dx, 0.f, dz};
    for (auto &o : items)
      o.center = o.center - off;
  }

  // Test a vertical capsule [footPos.y + stepClear, footPos.y + height] with
  // horizontal radius against all obstacles and return the depenetration push.
  ObstacleHit resolveCapsule(V3 footPos, float radius, float height,
                             float stepClear = .20f) const {
    ObstacleHit result;
    if (items.empty() || !(radius > 0.f))
      return result;
    V3 cur = footPos;
    const float actorLo = cur.y + stepClear;
    const float actorHi = cur.y + std::max(height, stepClear + .1f);

    for (int pass = 0; pass < 2; ++pass) {
      bool anyPass = false;
      for (const auto &o : items) {
        const float obsLo = o.center.y + o.minY;
        const float obsHi = o.center.y + o.maxY;
        if (actorHi <= obsLo || actorLo >= obsHi)
          continue;

        V3 hitNormal{};
        float pen = 0.f;
        if (o.shape == SolidObstacle::Shape::Cylinder) {
          const float dx = cur.x - o.center.x;
          const float dz = cur.z - o.center.z;
          const float reach = o.halfX + radius;
          const float d2 = dx * dx + dz * dz;
          if (d2 >= reach * reach)
            continue;
          if (d2 > 1e-10f) {
            const float d = std::sqrt(d2);
            hitNormal = {dx / d, 0.f, dz / d};
            pen = reach - d;
          } else {
            hitNormal = {1.f, 0.f, 0.f};
            pen = reach;
          }
        } else {
          // Oriented box projected into its horizontal (right, forward) plane.
          const V3 delta = cur - o.center;
          const float lx = dot(delta, o.right);
          const float lz = dot(delta, o.forward);
          const float cx = std::clamp(lx, -o.halfX, o.halfX);
          const float cz = std::clamp(lz, -o.halfZ, o.halfZ);
          const float rx = lx - cx;
          const float rz = lz - cz;
          const float d2 = rx * rx + rz * rz;
          if (d2 >= radius * radius)
            continue;
          float nx = 0.f, nz = 0.f;
          if (d2 > 1e-10f) {
            const float d = std::sqrt(d2);
            nx = rx / d;
            nz = rz / d;
            pen = radius - d;
          } else {
            const float gapX = o.halfX - std::abs(lx);
            const float gapZ = o.halfZ - std::abs(lz);
            if (gapX <= gapZ) {
              nx = lx >= 0.f ? 1.f : -1.f;
              pen = gapX + radius;
            } else {
              nz = lz >= 0.f ? 1.f : -1.f;
              pen = gapZ + radius;
            }
          }
          V3 w = o.right * nx + o.forward * nz;
          w.y = 0.f;
          const float wLen = std::sqrt(w.x * w.x + w.z * w.z);
          hitNormal = wLen > 1e-6f ? V3{w.x / wLen, 0.f, w.z / wLen} : V3{1.f, 0.f, 0.f};
        }

        if (pen > 1e-5f) {
          cur = cur + hitNormal * pen;
          result.push = cur - footPos;
          if (!result.hit || pen > result.penetration) {
            result.normal = hitNormal;
            result.penetration = pen;
            result.bark = o.bark;
          }
          result.hit = true;
          anyPass = true;
        }
      }
      if (!anyPass)
        break;
    }
    if (result.hit) {
      const float pLen = std::sqrt(result.push.x * result.push.x + result.push.z * result.push.z);
      if (pLen > 1e-6f) {
        result.normal = {result.push.x / pLen, 0.f, result.push.z / pLen};
        result.penetration = pLen;
      }
    }
    return result;
  }

  // Return the highest walkable obstacle top surface at (x, z) reachable from
  // reference height `refY` (supports standing on or vaulting onto logs/boulders).
  bool topSurfaceAt(float x, float z, float refY, float &outY, V3 &outNormal,
                    bool &outBark, float maxRise = 1.45f) const {
    bool found = false;
    float bestY = -1e9f;
    V3 bestN{0, 1, 0};
    bool bestBark = false;
    for (const auto &o : items) {
      if (!o.walkableTop)
        continue;
      const float topY = o.center.y + o.maxY;
      if (topY > refY + maxRise || topY < refY - 2.5f)
        continue;
      bool inside = false;
      if (o.shape == SolidObstacle::Shape::Cylinder) {
        const float dx = x - o.center.x, dz = z - o.center.z;
        inside = dx * dx + dz * dz <= o.halfX * o.halfX;
      } else {
        const V3 delta{x - o.center.x, topY - o.center.y, z - o.center.z};
        const float lx = dot(delta, o.right);
        const float lz = dot(delta, o.forward);
        inside = std::abs(lx) <= o.halfX && std::abs(lz) <= o.halfZ;
      }
      if (inside && (!found || topY > bestY)) {
        found = true;
        bestY = topY;
        bestN = unit(o.up.y > .5f ? o.up : V3{0, 1, 0});
        bestBark = o.bark;
      }
    }
    if (found) {
      outY = bestY;
      outNormal = bestN;
      outBark = bestBark;
    }
    return found;
  }
};

} // namespace planet
