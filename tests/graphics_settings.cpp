#include "graphics_settings.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <json-c/json.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using namespace planet::graphics;

namespace {

void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("graphics_settings_test failed: " + msg);
}

void verifyValidJson(const std::string &jsonStr, const std::string &ctx) {
  json_tokener *tok = json_tokener_new();
  json_object *obj =
      json_tokener_parse_ex(tok, jsonStr.c_str(), int(jsonStr.size()));
  json_tokener_error err = json_tokener_get_error(tok);
  json_tokener_free(tok);
  check(obj != nullptr && err == json_tokener_success,
        ctx + ": json-c parse error: " + jsonStr);
  json_object_put(obj);
}

void testAllFourPresets() {
  const auto low = GraphicsSettings::fromPreset(QualityPreset::Low);
  check(low.preset == QualityPreset::Low, "low preset tag");
  check(std::abs(low.renderScale - 0.67f) < 1e-4f, "low render scale 0.67");
  check(low.shadows == ShadowQuality::Low, "low shadows");
  check(low.volumetrics == VolumetricQuality::Off, "low volumetrics");
  check(low.reflections == ReflectionsQuality::Off, "low reflections off");
  check(low.aoGi == AoGiQuality::Off, "low aoGi off");
  check(low.foliage == FoliageQuality::Low, "low foliage");
  check(low.postFx == PostFxQuality::Off, "low postFx off");
  check(low.detectPreset() == QualityPreset::Low, "low detectPreset");

  const auto med = GraphicsSettings::fromPreset(QualityPreset::Medium);
  check(med.preset == QualityPreset::Medium, "medium preset tag");
  check(std::abs(med.renderScale - 0.75f) < 1e-4f, "medium render scale 0.75");
  check(med.shadows == ShadowQuality::Medium, "medium shadows");
  check(med.volumetrics == VolumetricQuality::Low, "medium volumetrics");
  check(med.reflections == ReflectionsQuality::Off, "medium reflections off");
  check(med.aoGi == AoGiQuality::Low, "medium aoGi low");
  check(med.foliage == FoliageQuality::Medium, "medium foliage");
  check(med.postFx == PostFxQuality::Bloom, "medium postFx bloom");
  check(med.detectPreset() == QualityPreset::Medium, "medium detectPreset");

  const auto high = GraphicsSettings::fromPreset(QualityPreset::High);
  check(high.preset == QualityPreset::High, "high preset tag");
  check(std::abs(high.renderScale - 1.00f) < 1e-4f, "high render scale 1.00");
  check(high.shadows == ShadowQuality::Medium, "high shadows");
  check(high.volumetrics == VolumetricQuality::Medium, "high volumetrics");
  check(high.reflections == ReflectionsQuality::On, "high reflections on");
  check(high.aoGi == AoGiQuality::Low, "high aoGi low");
  check(high.foliage == FoliageQuality::High, "high foliage");
  check(high.postFx == PostFxQuality::Bloom, "high postFx bloom");
  check(high.detectPreset() == QualityPreset::High, "high detectPreset");

  const auto ultra = GraphicsSettings::fromPreset(QualityPreset::Ultra);
  check(ultra.preset == QualityPreset::Ultra, "ultra preset tag");
  check(std::abs(ultra.renderScale - 1.00f) < 1e-4f, "ultra render scale 1.00");
  check(ultra.shadows == ShadowQuality::High, "ultra shadows");
  check(ultra.volumetrics == VolumetricQuality::High, "ultra volumetrics");
  check(ultra.reflections == ReflectionsQuality::On, "ultra reflections on");
  check(ultra.aoGi == AoGiQuality::High, "ultra aoGi high");
  check(ultra.foliage == FoliageQuality::High, "ultra foliage");
  check(ultra.postFx == PostFxQuality::Full, "ultra postFx full");
  check(ultra.detectPreset() == QualityPreset::Ultra, "ultra detectPreset");

  // CLI arg parsing (case-insensitive).
  check(parsePresetArg("low") == QualityPreset::Low, "parse low");
  check(parsePresetArg("Medium") == QualityPreset::Medium, "parse medium");
  check(parsePresetArg("HIGH") == QualityPreset::High, "parse high");
  check(parsePresetArg("ultra") == QualityPreset::Ultra, "parse ultra");
  check(!parsePresetArg("potato").has_value(), "reject invalid preset arg");
}

void testRevisionAndCustomDetection() {
  GraphicsSettings s = GraphicsSettings::fromPreset(QualityPreset::High);
  check(s.revision == 1, "initial revision == 1");
  check(!s.applyPreset(QualityPreset::High), "no-op preset apply returns false");
  check(s.revision == 1, "no-op apply does not bump revision");

  check(s.setRenderScale(0.85f), "changing render scale returns true");
  check(s.revision == 2, "render scale change bumps revision");
  check(s.preset == QualityPreset::Custom, "editing slider switches preset to Custom");

  // Changing back to 1.00 restores High automatically.
  check(s.setRenderScale(1.00f), "restoring render scale returns true");
  check(s.revision == 3, "restoring render scale bumps revision");
  check(s.preset == QualityPreset::High, "matching High restores preset tag");

  // VSync change bumps revision without clobbering quality preset.
  check(s.setVSync(VSyncMode::Off), "changing vsync returns true");
  check(s.revision == 4, "vsync change bumps revision");
  check(s.preset == QualityPreset::High, "vsync preserves preset tag");

  // Applying another preset preserves VSync and bumps revision.
  check(s.applyPreset(QualityPreset::Low), "apply Low");
  check(s.revision == 5, "apply Low bumps revision");
  check(s.vsync == VSyncMode::Off, "apply preset keeps VSync mode");
}

void testJsonRoundTrip() {
  const fs::path tmpPath =
      fs::temp_directory_path() / "outcrop_graphics_settings_roundtrip_test.json";
  std::error_code ec;
  fs::remove(tmpPath, ec);

  GraphicsSettings custom = GraphicsSettings::fromPreset(QualityPreset::Medium);
  custom.setRenderScale(0.85f);
  custom.setReflections(ReflectionsQuality::On);
  custom.setPostFx(PostFxQuality::Full);
  custom.setVSync(VSyncMode::On);
  check(custom.preset == QualityPreset::Custom, "custom before save");

  const std::string compact = custom.toJson(false);
  const std::string pretty = custom.toJson(true);
  check(compact.find('\n') == std::string::npos, "compact JSON has no newlines");
  verifyValidJson(compact, "compact toJson");
  verifyValidJson(pretty, "pretty toJson");

  std::string err;
  check(custom.saveToFile(tmpPath, &err), "saveToFile: " + err);

  GraphicsSettings loaded = GraphicsSettings::fromPreset(QualityPreset::Ultra);
  const uint64_t revBefore = loaded.revision;
  check(GraphicsSettings::loadFromFile(tmpPath, loaded, &err),
        "loadFromFile: " + err);
  check(loaded.qualityEquals(custom), "loaded quality matches saved");
  check(loaded.preset == QualityPreset::Custom, "loaded preset is Custom");
  check(loaded.vsync == VSyncMode::On, "loaded vsync matches");
  check(loaded.revision > revBefore, "load increments revision");

  // Round-trip all 4 named presets.
  for (QualityPreset p : {QualityPreset::Low, QualityPreset::Medium,
                          QualityPreset::High, QualityPreset::Ultra}) {
    GraphicsSettings orig = GraphicsSettings::fromPreset(p, VSyncMode::Adaptive);
    verifyValidJson(orig.toJson(false), std::string("preset ") + presetName(p));
    check(orig.saveToFile(tmpPath, &err), "save preset");
    GraphicsSettings back{};
    check(GraphicsSettings::loadFromFile(tmpPath, back, &err), "load preset");
    check(back.preset == p, "round-trip preset matches");
    check(back.qualityEquals(orig), "round-trip fields match");
  }

  fs::remove(tmpPath, ec);
}

void testInvalidValueClamping() {
  GraphicsSettings s{};
  std::string err;
  // Out-of-range numeric values & unknown string values must clamp cleanly.
  const std::string nasty = R"({
    "preset": "nonexistent_preset",
    "render_scale": -4.2,
    "shadows": 999,
    "volumetrics": -7,
    "reflections": 42,
    "ao_gi": 123,
    "foliage": -5,
    "post_fx": 99,
    "vsync": 88,
    "unknown_nested": {"a": [1, 2, 3]}
  })";
  check(GraphicsSettings::parseJson(nasty, s, &err),
        "parseJson handles clamping: " + err);
  check(std::abs(s.renderScale - 0.50f) < 1e-4f, "negative render_scale clamps to 0.50");
  check(s.shadows == ShadowQuality::High, "shadows 999 clamps to High");
  check(s.volumetrics == VolumetricQuality::Off, "volumetrics -7 clamps to Off");
  check(s.reflections == ReflectionsQuality::On, "reflections 42 clamps to On");
  check(s.aoGi == AoGiQuality::High, "ao_gi 123 clamps to High");
  check(s.foliage == FoliageQuality::Low, "foliage -5 clamps to Low");
  check(s.postFx == PostFxQuality::Full, "post_fx 99 clamps to Full");
  check(s.vsync == VSyncMode::Off, "vsync 88 clamps to Off");

  // High render scale and NaN/Inf snap safely.
  check(std::abs(snapRenderScale(2.5f) - 1.00f) < 1e-4f, "2.5 snaps to 1.00");
  check(std::abs(snapRenderScale(0.01f) - 0.50f) < 1e-4f, "0.01 snaps to 0.50");
  check(std::abs(snapRenderScale(0.70f) - 0.67f) < 1e-4f, "0.70 snaps to 0.67");
  check(std::abs(snapRenderScale(0.72f) - 0.75f) < 1e-4f, "0.72 snaps to 0.75");
  check(std::abs(snapRenderScale(std::numeric_limits<float>::quiet_NaN()) - 1.00f) < 1e-4f,
        "NaN snaps to 1.00");
  check(std::abs(snapRenderScale(std::numeric_limits<float>::infinity()) - 1.00f) < 1e-4f,
        "Inf snaps to 1.00");

  // Malformed JSON cleanly fails without throwing.
  GraphicsSettings untouched = s;
  check(!GraphicsSettings::parseJson("not json at all", untouched, &err),
        "malformed JSON returns false");
}

void testRenderScaleDimensionBounds() {
  // Native 1.00 returns exact window size.
  auto [w100, h100] = renderDimensions(1920, 1080, 1.00f);
  check(w100 == 1920 && h100 == 1080, "1080p @ 1.00 == 1920x1080");

  auto [w75, h75] = renderDimensions(1920, 1080, 0.75f);
  check(w75 == 1440 && h75 == 810, "1080p @ 0.75 == 1440x810");

  auto [w67, h67] = renderDimensions(1920, 1080, 0.67f);
  check(w67 == 1286 && h67 == 724, "1080p @ 0.67 == 1286x724");

  auto [w50, h50] = renderDimensions(1920, 1080, 0.50f);
  check(w50 == 960 && h50 == 540, "1080p @ 0.50 == 960x540");

  // Small window clamps to minimum 320x180 floor.
  auto [wMin, hMin] = renderDimensions(400, 240, 0.50f);
  check(wMin == 320 && hMin == 180, "400x240 @ 0.50 clamps to 320x180");

  // Degenerate zero/negative window inputs never return <= 0.
  auto [wZero, hZero] = renderDimensions(0, -10, 1.00f);
  check(wZero >= 1 && hZero >= 1, "degenerate window guarded >= 1");

  auto [wZeroScaled, hZeroScaled] = renderDimensions(0, -10, 0.50f);
  check(wZeroScaled == 320 && hZeroScaled == 180, "degenerate scaled hits 320x180");
}

void testMenuStateModel() {
  GraphicsSettings s = GraphicsSettings::fromPreset(QualityPreset::High);
  GraphicsMenuState menu{};
  menu.open = true;
  menu.moveSelection(-1);
  check(menu.selectedRow == int(MenuRow::Close), "wrap up to Close row");
  auto closeAct = menu.adjustSelected(s, 1);
  check(closeAct.closeRequested && !closeAct.changed, "Close row requests close");

  menu.moveSelection(1);
  check(menu.selectedRow == int(MenuRow::Preset), "wrap down to Preset row");
  auto presetAct = menu.adjustSelected(s, -1);
  check(presetAct.changed && s.preset == QualityPreset::Medium,
        "left on High goes to Medium");
  check(presetAct.renderScaleChanged, "High -> Medium flags renderScaleChanged");

  menu.updateFrameTiming(16.0);
  check(menu.hasTiming && std::abs(menu.fpsEma - 62.5) < 0.2, "menu FPS timing EMA");
}

} // namespace

int main() {
  try {
    testAllFourPresets();
    testRevisionAndCustomDetection();
    testJsonRoundTrip();
    testInvalidValueClamping();
    testRenderScaleDimensionBounds();
    testMenuStateModel();
    std::cout << "graphics_settings_test: PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
