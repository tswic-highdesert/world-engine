#pragma once
#include "planet_skeleton.hpp"
#include "point_skeleton.hpp"

namespace planet {
// Project a point-skeleton ABI CreatureFrame (e.g. Cliff Runner) into the
// shared planet::skeleton::Pose joint slots so skin-bound replay and debug
// overlays share identical joint identities and contact tolerances.
inline skeleton::Pose creatureToSharedPose(const creature::SkeletonDef &def,
                                           const creature::CreatureFrame &f,
                                           const creature::ChartKey &chart) {
  skeleton::Pose out{};
  Axis east, up, north;
  chart.frame(f.body.position.x, f.body.position.z, east, up, north);
  auto worldDir = [&](V3 v) { return east * v.x + up * v.y - north * v.z; };
  out.origin = chart.point(f.body.position);
  out.normal = skeleton::direction(worldDir(f.body.surfaceUp), up);
  out.facing = skeleton::direction(worldDir(f.body.facing), north);
  out.velocity = worldDir(f.body.velocity);

  using J = skeleton::JointId;
  auto setSlot = [&](int slot, int src) {
    if (src >= 0 && src < int(f.jointCount) && size_t(src) < def.joints.size())
      out.joints[slot] = {chart.point(f.joint[src]), def.joints[src].radius};
  };
  if (def.joints.size() == 19 && def.limbs.size() == 4) {
    setSlot(int(J::Pelvis), 1);
    setSlot(int(J::Spine), 2);
    setSlot(int(J::Chest), 3);
    setSlot(int(J::Neck), 4);
    setSlot(int(J::Head), 5);
    setSlot(int(J::TailTip), 6);
  }
  int limbs = std::min({int(f.footCount), int(def.limbs.size()), 8});
  for (int i = 0; i < limbs; ++i) {
    const auto &limb = def.limbs[i];
    if (limb.count >= 3) {
      int dst = skeleton::legSlot(i);
      setSlot(dst + 0, limb.joints[0]);
      setSlot(dst + 1, limb.joints[limb.count / 2]);
      setSlot(dst + 2, limb.joints[limb.count - 1]);
    }
    const auto &srcFoot = f.feet[i];
    auto &dstFoot = out.feet[i];
    bool bark = srcFoot.surface == cliff_flight::SurfaceKind::Bark;
    dstFoot.desired = {chart.point(srcFoot.target),
                       skeleton::direction(worldDir(srcFoot.targetNormal), up),
                       bark};
    dstFoot.planted = {chart.point(srcFoot.contact),
                       skeleton::direction(worldDir(srcFoot.contactNormal), up),
                       bark};
    dstFoot.start = dstFoot.planted.point;
    dstFoot.stance = srcFoot.state == creature::FootPhase::Planted;
    dstFoot.initialized = true;
  }
  return out;
}
} // namespace planet
