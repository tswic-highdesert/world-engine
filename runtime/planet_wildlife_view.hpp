#pragma once
#include "asset_paths.hpp"
#include "planet_props.hpp"
#include "planet_wildlife_ecosystem.hpp"
#include <array>
#include <filesystem>
#include <memory>
#include <vector>

namespace planet::wildlife_s3 {

// Binds live WildlifeEcosystem actors to PropRenderer::wildlifeInstances(),
// using cooked PBR fauna assets with GPU-instanced SSBO fish schools.
class WildlifeLayer {
  std::array<std::shared_ptr<pbr_asset::GpuAsset>, size_t(ArchetypeId::Count)>
      assets_{};
  std::shared_ptr<pbr_asset::GpuAsset> flightBirdAsset_;
  GLuint schoolBuffer_ = 0;

  std::shared_ptr<pbr_asset::GpuAsset> assetForPath(const char *relPath,
                                                    PropRenderer &props) {
    const auto path = std::filesystem::path(WORLD_DATA_DIR).parent_path() / relPath;
    try {
      return props.loadAsset(path);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "wildlife s3 asset %s unavailable: %s\n",
                   path.string().c_str(), e.what());
      return nullptr;
    }
  }

  std::shared_ptr<pbr_asset::GpuAsset> assetFor(ArchetypeId id,
                                                PropRenderer &props) {
    const size_t idx = size_t(id);
    if (!assets_[idx])
      assets_[idx] = assetForPath(archetypeSpec(id).assetRelPath, props);
    return assets_[idx];
  }

  std::shared_ptr<pbr_asset::GpuAsset> flightBirdAsset(PropRenderer &props) {
    if (!flightBirdAsset_)
      flightBirdAsset_ = assetForPath(
          "assets/highlands/cooked/thermal-ridge-soarer.pbrbin", props);
    return flightBirdAsset_;
  }

public:
  ~WildlifeLayer() {
    if (schoolBuffer_)
      glDeleteBuffers(1, &schoolBuffer_);
  }

  void clear(PropRenderer &props) { props.wildlifeInstances().clear(); }

  void prepare(const WildlifeEcosystem &eco, const RenderFrame &frame,
               PropRenderer &props) {
    auto &out = props.wildlifeInstances();
    out.clear();
    if (!eco.populated() || eco.actors().empty())
      return;

    std::vector<Matrix> schoolMats;
    Axis schoolCenter{};
    std::shared_ptr<pbr_asset::GpuAsset> schoolAsset;

    for (const auto &a : eco.actors()) {
      const bool airborneForager =
          a.archetype == ArchetypeId::PerchingForager &&
          a.state != CreatureState::Perched;
      auto asset = airborneForager ? flightBirdAsset(props)
                                   : assetFor(a.archetype, props);
      if (!asset)
        continue;

      const auto &spec = archetypeSpec(a.archetype);
      Axis radial = normalized(a.position);
      Axis back = skeleton::direction(a.heading * -1.0,
                                      skeleton::tangent({0, 0, 1}, radial));
      Axis up = a.up;
      if (spec.aquatic || spec.aerial) {
        Axis ref = std::abs(inner(back, radial)) < 0.95
                       ? radial
                       : skeleton::tangent({0, 1, 0}, back);
        Axis right = normalized(wedge(ref, back));
        up = normalized(wedge(back, right));
        if (std::abs(a.bank) > 1e-4f) {
          up = normalized(up * std::cos(double(a.bank)) +
                          right * std::sin(double(a.bank)));
        }
      } else {
        // Blend terrain normal with radial up so quadrupeds stay firmly planted
        // on slopes without tipping unnaturally.
        up = normalized(radial * 0.45 + a.up * 0.55);
        back = skeleton::tangent(back, up);
        // Subtle forward crouch/head-lower pitch for stalking/grazing states.
        if (a.state == CreatureState::AmbushWait ||
            a.state == CreatureState::Stalking) {
          back = normalized(back + up * 0.10);
          up = skeleton::tangent(up, back);
        }
      }
      Axis right = normalized(wedge(up, back));
      up = normalized(wedge(back, right));

      Axis anchor = a.position;
      if (spec.burrower && a.burrowDepth > 0.001f) {
        // Sink burrowing desert creatures naturally into the erg sand lee.
        anchor = anchor - radial * (0.28 * double(a.burrowDepth) * double(a.scale));
      } else if (!spec.aquatic && !spec.aerial) {
        // Subtle 2 cm foot contact seat so hooves/paws never float on convex facets.
        anchor = anchor - radial * 0.02;
      }

      PropInstance inst;
      inst.asset = asset;
      inst.scale = airborneForager ? a.scale * 0.62f : a.scale;
      inst.useCustomTransform = true;
      inst.parkedVehicle = false;
      inst.customAnchorD = anchor;
      inst.customRight = right.render();
      inst.customUp = up.render();
      inst.customForward = back.render();
      inst.dir = radial.render();
      inst.altitude = skeleton::magnitude(anchor) - radius;
      inst.windPhase = float(std::fmod(double(a.id) * 2.39996 + double(a.phase),
                                       6.2831853));
      inst.castsShadow = true;

      switch (a.archetype) {
      case ArchetypeId::CanopyGlider:
        inst.faunaPose = 2;
        break;
      case ArchetypeId::PerchingForager:
        inst.faunaPose = (a.state == CreatureState::Perched) ? 1 : 7;
        break;
      case ArchetypeId::KelpShoalFish:
        inst.faunaPose = 5;
        inst.reefTissue = 0.16f;
        break;
      case ArchetypeId::CanyonReefSwimmer:
        inst.faunaPose = 3;
        inst.reefTissue = 0.48f;
        break;
      default:
        inst.faunaPose = 1;
        break;
      }

      if (a.archetype == ArchetypeId::KelpShoalFish) {
        V3 rel{};
        schoolMats.push_back(inst.instanceRelMatrix(frame, rel));
        schoolCenter = schoolCenter + anchor;
        schoolAsset = asset;
      } else {
        out.push_back(std::move(inst));
      }
    }

    if (!schoolMats.empty() && schoolAsset) {
      if (!schoolBuffer_)
        glCreateBuffers(1, &schoolBuffer_);
      glNamedBufferData(schoolBuffer_,
                        GLsizeiptr(schoolMats.size() * sizeof(Matrix)),
                        schoolMats.data(), GL_STREAM_DRAW);
      auto &shoal = out.emplace_back();
      shoal.asset = schoolAsset;
      shoal.faunaPose = 5;
      shoal.reefTissue = 0.16f;
      shoal.schoolBuffer = schoolBuffer_;
      shoal.schoolCount = GLsizei(schoolMats.size());
      shoal.useCustomTransform = true;
      shoal.customAnchorD = schoolCenter * (1.0 / double(schoolMats.size()));
      shoal.dir = normalized(shoal.customAnchorD).render();
      shoal.altitude = skeleton::magnitude(shoal.customAnchorD) - radius;
      V3 anchorRel = (shoal.customAnchorD - frame.eyeD).render();
      for (const auto &m : schoolMats) {
        V3 offset = V3{m.e[12], m.e[13], m.e[14]} - anchorRel;
        shoal.schoolRadius =
            std::max(shoal.schoolRadius, std::sqrt(dot(offset, offset)));
      }
    }
  }
};

} // namespace planet::wildlife_s3
