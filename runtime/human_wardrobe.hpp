#pragma once

#include "planet_props.hpp"
#include <optional>
#include <string_view>
#include <unordered_map>

namespace human_char {

enum class WardrobeSlot { Body, Eyes, Top, Bottom, Footwear, Hair, FacialHair, Headgear, Count };
constexpr size_t wardrobeSlotCount = size_t(WardrobeSlot::Count);

enum class OutfitId { Street, Survey, Alpine, Count };
enum class PresetId { Explorer, HeavyMiner, LeanScout, Count };

inline constexpr const char *outfitName(OutfitId id) {
  switch (id) {
  case OutfitId::Street: return "street";
  case OutfitId::Survey: return "survey";
  case OutfitId::Alpine: return "alpine";
  case OutfitId::Count: break;
  }
  return "street";
}

inline constexpr const char *outfitLabel(OutfitId id) {
  switch (id) {
  case OutfitId::Street: return "STREET";
  case OutfitId::Survey: return "SURVEY";
  case OutfitId::Alpine: return "ALPINE";
  case OutfitId::Count: break;
  }
  return "STREET";
}

inline std::optional<OutfitId> parseOutfit(std::string_view name) {
  if (name == "street") return OutfitId::Street;
  if (name == "survey") return OutfitId::Survey;
  if (name == "alpine") return OutfitId::Alpine;
  return std::nullopt;
}

inline constexpr const char *presetName(PresetId id) {
  switch (id) {
  case PresetId::Explorer: return "explorer";
  case PresetId::HeavyMiner: return "heavy_miner";
  case PresetId::LeanScout: return "lean_scout";
  case PresetId::Count: break;
  }
  return "explorer";
}

inline constexpr const char *presetLabel(PresetId id) {
  switch (id) {
  case PresetId::Explorer: return "EXPLORER";
  case PresetId::HeavyMiner: return "MINER";
  case PresetId::LeanScout: return "SCOUT";
  case PresetId::Count: break;
  }
  return "EXPLORER";
}

inline std::optional<PresetId> parsePreset(std::string_view name) {
  if (name == "explorer") return PresetId::Explorer;
  if (name == "heavy_miner") return PresetId::HeavyMiner;
  if (name == "lean_scout") return PresetId::LeanScout;
  return std::nullopt;
}

inline std::filesystem::path resolveCharacterAsset(std::string_view filename) {
  const std::filesystem::path committed = std::filesystem::path("assets/characters/cooked") / filename;
  if (std::filesystem::exists(committed)) return committed;
  const std::filesystem::path local = std::filesystem::path("out/cooked") / filename;
  if (std::filesystem::exists(local)) return local;
  return {};
}

inline bool hasModularWardrobeAssets() {
  return !resolveCharacterAsset("hero-body.pbrbin").empty() &&
         !resolveCharacterAsset("outfit-street-top.pbrbin").empty() &&
         !resolveCharacterAsset("outfit-street-bottom.pbrbin").empty() &&
         !resolveCharacterAsset("outfit-street-footwear.pbrbin").empty();
}

struct WardrobeSlotSpec {
  std::filesystem::path assetPath;
  uint32_t hideBodyRegions = 0;
  bool isHeadSlot = false;
};
struct CharacterRecipe {
  std::string name;
  float heightScale = 1.f;
  std::unordered_map<std::string, float> morphWeights;
  std::array<WardrobeSlotSpec, wardrobeSlotCount> slots{};
};

inline CharacterRecipe buildWardrobeRecipe(OutfitId outfit, PresetId preset) {
  using namespace pbr_asset;
  CharacterRecipe r;
  r.name = std::string(outfitName(outfit)) + "_" + presetName(preset);

  switch (preset) {
  case PresetId::Explorer:
    r.heightScale = 1.00f;
    r.morphWeights = {
        {"muscle", 0.25f}, {"weight", 0.00f}, {"jaw_width", 0.10f},
        {"brow_heavy", 0.15f}, {"height_prop", 0.00f},
    };
    break;
  case PresetId::HeavyMiner:
    r.heightScale = 1.03f;
    r.morphWeights = {
        {"muscle", 0.90f}, {"weight", 0.85f}, {"jaw_width", 0.90f},
        {"brow_heavy", 0.80f}, {"height_prop", -0.25f},
    };
    break;
  case PresetId::LeanScout:
    r.heightScale = 0.985f;
    r.morphWeights = {
        {"muscle", -0.35f}, {"weight", -0.70f}, {"jaw_width", -0.60f},
        {"brow_heavy", -0.35f}, {"height_prop", 0.55f},
    };
    break;
  case PresetId::Count:
    break;
  }

  r.slots[size_t(WardrobeSlot::Body)] = {resolveCharacterAsset("hero-body.pbrbin"), RegionNone, false};
  if (auto eyes = resolveCharacterAsset("hero-eyes.pbrbin"); !eyes.empty())
    r.slots[size_t(WardrobeSlot::Eyes)] = {eyes, RegionNone, true};

  const bool alpine = outfit == OutfitId::Alpine;
  const auto hairPath = resolveCharacterAsset(alpine ? "hero-hair-tucked.pbrbin" : "hero-hair.pbrbin");
  if (!hairPath.empty())
    r.slots[size_t(WardrobeSlot::Hair)] = {hairPath, RegionNone, true};

  const char *stem = outfitName(outfit);
  auto resolveGarment = [&](const char *part) {
    auto p = resolveCharacterAsset(std::string("outfit-") + stem + "-" + part + ".pbrbin");
    if (p.empty()) p = resolveCharacterAsset(std::string("outfit-street-") + part + ".pbrbin");
    return p;
  };
  r.slots[size_t(WardrobeSlot::Top)] = {
      resolveGarment("top"), RegionTorso | RegionUpperArms | RegionForearms, false};
  r.slots[size_t(WardrobeSlot::Bottom)] = {
      resolveGarment("bottom"), RegionPelvis | RegionThighs | RegionShins, false};
  r.slots[size_t(WardrobeSlot::Footwear)] = {resolveGarment("footwear"), RegionFeet, false};

  if (alpine) {
    if (auto hg = resolveCharacterAsset("outfit-alpine-headgear.pbrbin"); !hg.empty())
      r.slots[size_t(WardrobeSlot::Headgear)] = {hg, RegionNone, true};
  }
  return r;
}

// PropRenderer outlives its wardrobes. Each slot owns its deformable GPU mesh;
// the palette is shared across the character and never across characters.
class HumanWardrobe {
  planet::PropRenderer &props;
  CharacterRecipe recipe;
  std::array<std::optional<size_t>, wardrobeSlotCount> handles{};
  std::array<std::vector<float>, wardrobeSlotCount> weights;
  std::array<int, wardrobeSlotCount> blinkIndices{};
  std::shared_ptr<std::vector<Matrix>> palette = std::make_shared<std::vector<Matrix>>();
  planet::Axis anchor{0, planet::radius, 0};
  std::array<V3, 3> axes{{{1,0,0}, {0,1,0}, {0,0,1}}};
  bool firstPerson = false;
  uint32_t hideMask = 0;
  size_t skeletonSize = 0;
  float blink = 0;
  float weatherWetness = 0.f;
  float weatherSnow = 0.f;
  // A reproducible sequence of onset intervals, including quiet periods.
  static constexpr std::array<float, 7> intervals{4.2f, 3.1f, 5.4f, 3.8f, 4.9f, 3.4f, 4.5f};
  size_t intervalIndex = 0;

  void syncInstances() {
    for (size_t i = 0; i < handles.size(); ++i) {
      if (!handles[i]) continue;
      auto &p = props.at(*handles[i]);
      auto slot = WardrobeSlot(i);
      bool head = recipe.slots[i].isHeadSlot || slot == WardrobeSlot::Eyes ||
                  slot == WardrobeSlot::Hair || slot == WardrobeSlot::FacialHair || slot == WardrobeSlot::Headgear;
      p.useCustomTransform = true;
      p.customAnchorD = anchor;
      p.dir = planet::normalized(anchor).render();
      p.altitude = std::sqrt(planet::inner(anchor, anchor)) - planet::radius;
      p.customRight = axes[0];
      p.surfaceUp = p.customUp = axes[1];
      p.customForward = axes[2];
      p.scale = recipe.heightScale;
      p.sharedBoneMatrices = palette;
      p.hideBodyRegionMask = slot == WardrobeSlot::Body ? hideMask : 0;
      p.hideHeadInMainPass = firstPerson && slot == WardrobeSlot::Body;
      p.hideInMainPass = firstPerson && slot != WardrobeSlot::Body && head;
      p.charWetness = weatherWetness;
      p.charSnow = weatherSnow;
    }
  }

  void applyWeights() {
    for (size_t i = 0; i < handles.size(); ++i) {
      if (!handles[i] || weights[i].empty()) continue;
      if (blinkIndices[i] >= 0) {
        auto authored = recipe.morphWeights.find("blink");
        weights[i][size_t(blinkIndices[i])] = std::max(blink, authored == recipe.morphWeights.end() ? 0.f : authored->second);
      }
      props.at(*handles[i]).asset->applyMorphWeights(weights[i]);
    }
  }

public:
  explicit HumanWardrobe(planet::PropRenderer &renderer) : props(renderer) {}
  HumanWardrobe(const HumanWardrobe &) = delete;
  HumanWardrobe &operator=(const HumanWardrobe &) = delete;
  ~HumanWardrobe() {
    for (auto h : handles) if (h) props.at(*h) = {};
  }

  const planet::PropInstance *instance(WardrobeSlot slot) const {
    auto h = handles.at(size_t(slot));
    return h ? &props.at(*h) : nullptr;
  }
  const CharacterRecipe &currentRecipe() const { return recipe; }
  uint32_t combinedHideBodyMask() const { return hideMask; }
  bool firstPersonHidden() const { return firstPerson; }
  size_t activeSlotCount() const {
    size_t count = 0;
    for (auto h : handles) if (h) ++count;
    return count;
  }
  void setWeather(float wetness, float snowAccum) {
    weatherWetness = std::clamp(wetness, 0.f, 1.f);
    weatherSnow = std::clamp(snowAccum, 0.f, 1.f);
    for (auto h : handles) {
      if (!h) continue;
      auto &p = props.at(*h);
      p.charWetness = weatherWetness;
      p.charSnow = weatherSnow;
    }
  }
  void setFirstPersonHidden(bool hidden) {
    if (firstPerson == hidden) return;
    firstPerson = hidden;
    syncInstances();
  }

  void applyRecipe(CharacterRecipe next) {
    if (!(next.heightScale > 0) || !std::isfinite(next.heightScale))
      throw std::invalid_argument("Invalid wardrobe height scale");
    for (const auto &entry : next.morphWeights)
      if (!std::isfinite(entry.second)) throw std::invalid_argument("Nonfinite recipe morph");
    // Load and validate all replacements before touching the live outfit.
    std::array<std::shared_ptr<pbr_asset::GpuAsset>, wardrobeSlotCount> assets;
    const pbr_asset::Package *rig = nullptr;
    uint32_t mask = 0;
    for (size_t i = 0; i < assets.size(); ++i) {
      const auto &spec = next.slots[i];
      if (spec.assetPath.empty()) continue;
      if (handles[i] && spec.assetPath == recipe.slots[i].assetPath)
        assets[i] = props.at(*handles[i]).asset;
      else
        assets[i] = props.loadWardrobeAsset(spec.assetPath);
      const auto &pkg = assets[i]->pkg;
      if (pkg.hasSkinning()) {
        if (!rig) rig = &pkg;
        if (rig->bones.size() != pkg.bones.size())
          throw std::invalid_argument("Wardrobe skeleton size differs: " + spec.assetPath.string());
        for (size_t b = 0; b < pkg.bones.size(); ++b) {
          const auto &a = rig->bones[b], &other = pkg.bones[b];
          if (a.name != other.name || a.parentIndex != other.parentIndex)
            throw std::invalid_argument("Wardrobe joint order differs: " + spec.assetPath.string());
          for (size_t j = 0; j < 16; ++j)
            if (std::abs(a.inverseBindMatrix.e[j] - other.inverseBindMatrix.e[j]) > .0002f)
              throw std::invalid_argument("Wardrobe bind pose differs: " + spec.assetPath.string());
        }
      }
      if (i != size_t(WardrobeSlot::Body)) mask |= spec.hideBodyRegions;
    }

    skeletonSize = rig ? rig->bones.size() : 0;
    if (palette->size() != skeletonSize) palette->assign(skeletonSize, pbr_asset::identityMatrix());
    recipe = std::move(next);
    hideMask = mask;
    for (size_t i = 0; i < assets.size(); ++i) {
      if (!assets[i]) {
        if (handles[i]) props.at(*handles[i]) = {};
        handles[i].reset();
        continue;
      }
      if (!handles[i]) handles[i] = props.acquireWardrobeInstance();
      auto &inst = props.at(*handles[i]);
      inst.asset = std::move(assets[i]);
      weights[i].clear();
      blinkIndices[i] = -1;
      for (const auto &target : inst.asset->pkg.morphTargets) {
        if (target.name == "blink") blinkIndices[i] = int(weights[i].size());
        auto it = recipe.morphWeights.find(target.name);
        weights[i].push_back(it == recipe.morphWeights.end() ? 0.f : it->second);
      }
    }
    syncInstances();
    applyWeights();
  }

  void equipSlot(WardrobeSlot slot, WardrobeSlotSpec spec) {
    auto next = recipe;
    next.slots.at(size_t(slot)) = std::move(spec);
    applyRecipe(std::move(next));
  }

  // World-space planet anchor and right/up/forward unit vectors.
  void syncPose(planet::Axis origin, const std::array<V3, 3> &basis,
                const std::vector<Matrix> &boneMatrices, bool inFirstPerson) {
    if (skeletonSize && boneMatrices.size() != skeletonSize)
      throw std::invalid_argument("Wardrobe pose palette size differs from skeleton");
    *palette = boneMatrices;
    anchor = origin;
    axes = basis;
    firstPerson = inFirstPerson;
    syncInstances();
  }

  // blinkTimer is caller-owned elapsed time since the last blink ended. Start
  // at zero (eyes open); each interval ends with a smooth 140 ms blink.
  void updateMorphs(float dt, float &blinkTimer) {
    if (!std::isfinite(dt) || !std::isfinite(blinkTimer))
      throw std::invalid_argument("Invalid blink clock");
    double elapsed = std::max(0.f, blinkTimer) + double(std::max(0.f, dt));
    double cycle = 0;
    for (float interval : intervals) cycle += interval;
    elapsed = std::fmod(elapsed, cycle);
    while (elapsed >= intervals[intervalIndex]) {
      elapsed -= intervals[intervalIndex];
      intervalIndex = (intervalIndex + 1) % intervals.size();
    }
    blinkTimer = float(elapsed);
    float remaining = intervals[intervalIndex] - blinkTimer;
    float phase = std::clamp(1.f - remaining / .14f, 0.f, 1.f);
    float lid = phase < .4f ? phase / .4f : (1.f - phase) / .6f;
    blink = lid * lid * (3.f - 2.f * lid);
    applyWeights();
  }
};

} // namespace human_char
