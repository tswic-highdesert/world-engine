#include "living_world_audio.hpp"
#include "human_audio.hpp"
#include "orbital_mining_audio.hpp"
#include "scout_audio.hpp"
#include "test_temp.hpp"

#include <cstring>
#include <fstream>
#include <sstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
using living_audio::Cue;
using living_audio::Mixer;
using Bytes = std::vector<unsigned char>;
// Every one-shot rises over its first 0.5 ms; a sample-0 impulse plays at 1/24.
constexpr float onset = 24.f;

void check(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Fixture {
  fs::path original = fs::current_path();
  test_temp::ScopedDir scratch{"outcrop-living-audio-test"};
  const fs::path &root = scratch.path;
  Fixture() {
    fs::create_directories(root / "assets/audio/bank");
    fs::current_path(root);
  }
  // Leave the directory before the scratch member removes it.
  ~Fixture() {
    std::error_code ec;
    fs::current_path(original, ec);
  }
};

void u16(Bytes &b, unsigned value) {
  b.push_back(static_cast<unsigned char>(value));
  b.push_back(static_cast<unsigned char>(value >> 8));
}
void u32(Bytes &b, unsigned value) {
  u16(b, value);
  u16(b, value >> 16);
}
void tag(Bytes &b, const char *text) { b.insert(b.end(), text, text + 4); }
void chunk(Bytes &b, const char *name, const Bytes &payload) {
  tag(b, name);
  u32(b, unsigned(payload.size()));
  b.insert(b.end(), payload.begin(), payload.end());
  if (payload.size() % 2)
    b.push_back(0);
}
Bytes wave(unsigned encoding, unsigned channels, unsigned rate, unsigned bits,
           const Bytes &samples) {
  Bytes body, fmt;
  tag(body, "WAVE");
  chunk(body, "JUNK", {0xaa}); // A padded metadata chunk before fmt.
  u16(fmt, encoding);
  u16(fmt, channels);
  u32(fmt, rate);
  const unsigned align = channels * bits / 8;
  u32(fmt, rate * align);
  u16(fmt, align);
  u16(fmt, bits);
  chunk(body, "fmt ", fmt);
  chunk(body, "data", samples);
  Bytes file;
  chunk(file, "RIFF", body);
  return file;
}
void save(const char *name, const Bytes &bytes) {
  std::ofstream file(fs::path("assets/audio/bank") / name, std::ios::binary);
  file.write(reinterpret_cast<const char *>(bytes.data()),
             std::streamsize(bytes.size()));
  check(bool(file), "could not write fixture");
}

void populate(const fs::path &vorbisTone) {
  Bytes tone, pulse, constant, stereo;
  for (int i = 0; i < 4096; ++i) {
    u16(tone, int(std::sin(i * .29) * 18000));
    u16(pulse, i == 0 ? 16384 : 0);
    u16(constant, 16384);
    // Only the right channel carries the 1 kHz tone.
    u16(stereo, 0);
    u16(stereo, int(std::sin(i * 6.283185307179586 / 24) * 16384));
  }
  save("bark.wav", wave(1, 2, 24000, 16, stereo));
  save("mud.pcm", pulse);
  save("scree.raw", tone);
  save("rain.s16le", {0, 64}); // A single frame exercises loop wrapping.
  // 80 ms of a 500 Hz sine encoded as mono Vorbis at 8 kHz.
  fs::copy_file(vorbisTone, "assets/audio/bank/raptor.ogg");
  save("hound.wav", wave(3, 1, 48000, 32, {0, 0, 128, 127, 0, 0, 128, 62}));
  save("chitin.wav", wave(1, 1, 48000, 24, {0, 0, 192, 0, 0, 192}));
  save("jungle.ogg", {'O', 'g', 'g', 'S'});
  save("vent.wav", wave(1, 8, 48000, 16, {0, 1}));
  save("ridge.raw", {128, 0, 128});
  auto truncated = wave(1, 1, 48000, 16, constant);
  truncated.pop_back();
  save("splash.wav", truncated);
  save("splash.pcm", constant); // A broken preferred format can fall through.
  for (const char *file :
       {"snow.pcm", "metal.pcm", "basalt.pcm", "wingbeat.pcm", "swoosh.pcm",
        "strider.pcm", "leviathan.pcm", "chorus.pcm", "surf.pcm", "kelp.pcm",
        "bubbles.pcm", "charge.pcm", "beam.pcm", "fracture.pcm", "rumble.pcm"})
    save(file, constant);
}

std::vector<float> render(Mixer &m, int frames, float dry = 0) {
  std::vector<float> buffer(std::size_t(frames) * 2, dry);
  m.mix(buffer.data(), frames);
  return buffer;
}
float peak(const std::vector<float> &b, int channel = 0) {
  float result = 0;
  for (std::size_t i = channel; i < b.size(); i += 2) {
    check(std::isfinite(b[i]), "nonfinite output");
    result = std::max(result, std::abs(b[i]));
  }
  return result;
}
int crossings(const std::vector<float> &b, int frames) {
  int n = 0;
  for (int i = 2; i < frames * 2; i += 2)
    n += b[i - 2] <= 0 && b[i] > 0;
  return n;
}

void decoding(Mixer &m) {
  check(m.has(Cue::Bark) && m.has(Cue::Mud) && m.has(Cue::Scree) &&
            m.has(Cue::Splash) && m.has(Cue::Raptor) && m.has(Cue::Rain),
        "missing decoded formats or cue names");
  check(!m.has(Cue::Vent) && !m.has(Cue::Jungle) && !m.has(Cue::Ridge),
        "accepted malformed bank file");
  check(!m.has(Cue::Count) && !m.has(static_cast<Cue>(-1)),
        "invalid cue access");
  Mixer empty("missing-bank");
  check(!empty.play(Cue::Bark, 0, 0, 1), "missing bank played");
  empty.bed(Cue::Bark, 1);
  check(render(empty, 17, .25f) == std::vector<float>(34, .25f),
        "dry bus changed in silence");

  m.bed(Cue::Bark, 1);
  render(m, 4000);
  auto sound = render(m, 4800);
  check(std::abs(peak(sound) - .1768f) < .003f, "WAV stereo downmix level");
  check(std::abs(crossings(sound, 3800) - 79) <= 1, "WAV playback rate");
  m.reset();
  check(m.play(Cue::Raptor, 0, 0, 1), "Vorbis cue missing");
  sound = render(m, 5000);
  check(peak(sound) > .06f && std::abs(crossings(sound, 3000) - 31) <= 2,
        "Vorbis decode or playback rate");
  check(std::all_of(sound.begin() + 9000, sound.end(),
                    [](float s) { return s == 0; }),
        "one-shot did not end");
  m.reset();
  check(m.play(Cue::Chitin, 0, 0, 1), "PCM24 decode");
  check(render(m, 1)[0] < -.15f / onset, "negative PCM24 sign");
  m.bed(Cue::Hound, .9f);
  sound = render(m, 8000);
  check(peak(sound) > .12f && sound.back() > .12f,
        "IEEE float WAV decode or nonfinite sanitization");
}

void spatial(Mixer &m) {
  auto pulse = [&](float distance, float pan) {
    m.reset();
    check(m.play(Cue::Mud, distance, pan, 1), "pulse admission");
    return render(m, 80);
  };
  const auto right = pulse(0, 1), left = pulse(0, -1), center = pulse(0, 0);
  check(right[1] > .4f / onset && right[0] == 0 && right[2 * 31] > .08f / onset,
        "ITD or far ear shadow");
  check(peak(right, 1) > 4 * peak(right), "ILD at full pan");
  for (int i = 0; i < 80; ++i) {
    check(right[2 * i] == left[2 * i + 1] && right[2 * i + 1] == left[2 * i],
          "left/right symmetry");
    check(center[2 * i] == center[2 * i + 1], "center image moved");
    if (i < 31)
      check(right[2 * i] == 0, "early contralateral arrival");
  }
  auto level = [&](float distance, float dry = 0) {
    m.reset();
    check(m.play(Cue::Splash, distance, 0, 1), "distance admission");
    return render(m, 1000, dry).back();
  };
  const float near = level(0), middle = level(3), far = level(30);
  check(std::abs(near - 2 * middle) < .001f &&
            std::abs(near - 11 * far) < .001f,
        "metric inverse-distance falloff");
  check(std::abs(level(0, .2f) - near - .2f) < .0001f, "additive mixing");
  // A take that starts at full level must not step the bus from silence.
  m.reset();
  check(m.play(Cue::Splash, 0, 0, 1), "onset admission");
  const auto rise = render(m, 64);
  check(rise[0] > 0 && rise[0] < .02f && rise[2 * 24] > 20 * rise[0],
        "one-shot onset step");
}

void humanContacts() {
  using Surface = human_char::SurfaceKind;
  struct Contact { Surface surface; Cue cue; const char *file; };
  for (const Contact contact : {Contact{Surface::Mud, Cue::Mud, "mud.pcm"},
                                Contact{Surface::Rock, Cue::Scree, "scree.raw"},
                                Contact{Surface::Snow, Cue::Snow, "snow.pcm"},
                                Contact{Surface::Basalt, Cue::Basalt, "basalt.pcm"},
                                Contact{Surface::ShallowWater, Cue::Splash, "splash.pcm"}}) {
    const fs::path bank = fs::path("contact-fixtures") / contact.file;
    fs::create_directories(bank);
    fs::copy_file(fs::path("explicit-bank") / contact.file, bank / contact.file);
    Mixer actual(bank), reference = actual;
    human_char::HumanAudioState walker;
    human_char::HumanAudioTelemetry t;
    t.surface = contact.surface;
    t.stepSequenceR = 1;
    t.footDistance[1] = 2.7f;
    t.footPan[1] = .62f;
    check(reference.play(contact.cue, 2.7f, .62f, .48f), "missing contact fixture");
    for (int block = 0; block < 2; ++block) {
      std::vector<float> heard(1024);
      walker.synthesize(heard.data(), 512, t, &actual);
      check(heard == render(reference, 512),
            "human foot plant dispatched wrong material, placement, or repeat");
    }
  }
}

void refusedUndockClank() {
  // A refused sampled clank (here, still in cooldown) must leave the synthesized
  // clank in place instead of silencing the undock.
  Mixer busy("explicit-bank");
  check(busy.play(Cue::Metal, 0, 0, 1), "metal fixture");
  Mixer reference = busy;
  orbital_scout::ScoutTelemetry t;
  t.undockSeq = 1;
  orbital_scout::ScoutAudioState sampled, synthesized;
  std::vector<float> heard(2048), expected(2048);
  sampled.synthesize(heard.data(), 1024, t, {}, &busy);
  synthesized.synthesize(expected.data(), 1024, t, {}, nullptr);
  reference.mix(expected.data(), 1024);
  check(heard == expected, "refused sampled undock clank silenced the synthesized one");
}

void miningSequence() {
  using namespace planet;
  PlanetVoxels ground([](Axis) { return 0.; });
  mining::Simulation strike(ground);
  mining::Audio sound;
  auto capture = [&] {
    std::ostringstream stream;
    sound.writeFrame(stream, 0, 10, strike, strike.contact, {1, 0, 0});
    auto bytes = stream.str();
    check(bytes.size() == 4800 * 2 * sizeof(float), "mining capture frame count");
    std::vector<float> result(9600);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
  };
  check(peak(capture()) == 0, "idle mining rig made sound");
  strike.lock = .1f;
  check(peak(capture()) > .1f, "lock did not start sampled charge");
  strike.lock = .9f;
  check(peak(capture()) == 0, "held lock retriggered charge");
  strike.lock = 0;
  strike.beam = 1;
  const auto beam = capture();
  check(beam.back() > .1f && capture().back() > .1f, "beam failed to loop past clip duration");
  strike.beam = 0;
  check(capture().back() == 0, "beam bed failed to fade after release");
  ++strike.fractureSequence;
  check(peak(capture()) > .1f && peak(capture()) == 0, "rock fracture was absent or repeated");
  strike.pulse();
  check(peak(capture()) > .1f && peak(capture()) == 0, "crater rumble was absent or repeated");
}

void scheduling(Mixer &m) {
  m.reset();
  check(m.play(Cue::Scree, 0, 0, 1), "initial contact");
  const auto original = render(m, 400);
  check(!m.play(Cue::Scree, 0, 0, 1), "contact cooldown ignored");
  render(m, 8000);
  check(m.play(Cue::Scree, 0, 0, 1), "cooldown failed to expire");
  const auto varied = render(m, 400);
  check(std::abs(original[60] - varied[60]) > 1e-5f &&
            std::abs(original[700] / peak(original) -
                     varied[700] / peak(varied)) > .02f,
        "event pitch variation");
  m.reset();
  check(m.play(Cue::Splash, 0, 0, 1), "initial constant signal");
  const float level = render(m, 5000)[0];
  check(m.play(Cue::Splash, 0, 0, 1), "repeat constant signal");
  check(std::abs(render(m, 1)[0] - level) > 1e-5f, "event gain variation");
  m.reset();
  check(m.play(Cue::Scree, 0, 0, 1), "reset lost bank");
  auto split = render(m, 11);
  auto rest = render(m, 389);
  split.insert(split.end(), rest.begin(), rest.end());
  check(split == original, "callback partition or reset changed samples");

  m.reset();
  for (Cue cue :
       {Cue::Bark, Cue::Mud, Cue::Scree, Cue::Splash, Cue::Snow, Cue::Metal,
        Cue::Basalt, Cue::Wingbeat, Cue::Swoosh, Cue::Strider, Cue::Leviathan,
        Cue::Chorus, Cue::Surf, Cue::Kelp, Cue::Bubbles, Cue::Charge})
    check(m.play(cue, 3, 0, 1), "could not fill pool");
  check(!m.play(Cue::Fracture, 6, 0, 1), "quiet event displaced closer sound");
  check(m.play(Cue::Fracture, 0, 0, 1), "loud event did not reclaim voice");
  auto full = render(m, 96);
  check(peak(full) > .55f && peak(full) <= .85f, "wet bus headroom");
  auto withDry = render(m, 96, .7f);
  check(peak(withDry) <= 1 && peak(withDry, 1) <= 1, "master overflow");
  render(m, 10000);
  check(m.play(Cue::Beam, 100, 0, 1),
        "finished voice did not release pool slot");
  check(!m.play(Cue::Strider, 0, 0, 1), "wildlife repeat too soon");
  render(m, 72000);
  check(m.play(Cue::Strider, 0, 0, 1), "wildlife call never became eligible");
}

void bedsAndInvalidInput(Mixer &m) {
  m.reset();
  m.bed(Cue::Rain, .8f, .6f);
  auto first = render(m, 1), full = render(m, 4500);
  check(first[1] > 0 && first[1] < .001f && full.back() > .3f,
        "bed fade-in or looping");
  m.bed(Cue::Rain, .8f, .6f);
  check(render(m, 1).back() == full.back(), "updating bed restarted loop");
  m.bed(Cue::Rain, 0);
  auto fading = render(m, 4500);
  check(fading[1] > .3f && fading[801] > 0 && fading[801] < fading[1] &&
            fading.back() == 0 && peak(render(m, 256)) == 0,
        "bed fade-out");
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  check(!m.play(Cue::Mud, nan, 0, 1) && !m.play(Cue::Mud, 0, inf, 1) &&
            !m.play(Cue::Mud, 0, 0, nan) && !m.play(Cue::Mud, 0, 0, -1),
        "invalid event admission");
  m.bed(Cue::Rain, nan, inf);
  m.bed(Cue::Count, inf);
  float dry[] = {nan, -inf, .25f, -.5f};
  m.mix(nullptr, 1);
  m.mix(dry + 2, -1);
  m.mix(dry, 2);
  check(dry[0] == 0 && dry[1] == 0 && dry[2] == .25f && dry[3] == -.5f,
        "invalid dry input");
}
} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2, "missing Vorbis fixture");
    auto vorbisTone = fs::absolute(argv[1]);
    Fixture fixture;
    populate(vorbisTone);
    Mixer m;
    fs::rename("assets/audio/bank", "explicit-bank");
    Mixer shared;
    check(shared.has(Cue::Mud), "subsequent default mixer reloaded the bank");
    Mixer direct("explicit-bank");
    check(direct.has(Cue::Raptor), "explicit bank directory");
    decoding(m);
    spatial(m);
    humanContacts();
    refusedUndockClank();
    miningSequence();
    scheduling(m);
    bedsAndInvalidInput(m);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
