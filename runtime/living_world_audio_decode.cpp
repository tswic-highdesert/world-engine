#include "asset_paths.hpp"
#include "living_world_audio.hpp"

#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#define STB_VORBIS_NO_STDIO
#define STB_VORBIS_NO_PUSHDATA_API
#define STB_VORBIS_NO_INTEGER_CONVERSION
#define STB_VORBIS_MAX_CHANNELS 8
#include "vendor/stb_vorbis.c"

namespace living_audio {
namespace {
using Bytes = std::vector<unsigned char>;
constexpr std::size_t maxFileBytes = 128u * 1024 * 1024;

std::uint16_t u16(const unsigned char *p) {
  return std::uint16_t(p[0] | (std::uint16_t(p[1]) << 8));
}
std::uint32_t u32(const unsigned char *p) {
  return p[0] | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) |
         (std::uint32_t(p[3]) << 24);
}
bool tag(const unsigned char *p, const char *text) {
  return std::memcmp(p, text, 4) == 0;
}

bool supported(unsigned rate, unsigned channels, std::size_t frames) {
  return rate >= 8000 && rate <= 192000 && channels >= 1 && channels <= 8 &&
         frames > 0 && frames <= 120u * rate;
}

float pcm(const unsigned char *p, unsigned bits, bool floating) {
  if (floating) {
    std::uint32_t word = u32(p);
    float x;
    std::memcpy(&x, &word, sizeof(x));
    return std::isfinite(x) ? std::clamp(x, -1.f, 1.f) : 0.f;
  }
  if (bits == 8)
    return (int(*p) - 128) / 128.f;
  // Sign-extend through a wider signed integer, independent of host byte order.
  const std::uint32_t word = bits == 16   ? u16(p)
                             : bits == 24 ? u16(p) | (std::uint32_t(p[2]) << 16)
                                          : u32(p);
  const std::int64_t signBit = std::int64_t(1) << (bits - 1);
  return float(std::int64_t(word ^ signBit) - signBit) / float(signBit);
}

std::vector<float> unpack(const unsigned char *data, std::size_t size,
                          unsigned rate, unsigned channels, unsigned bits,
                          bool floating) {
  const unsigned width = bits / 8, align = channels * width;
  if (!align || size % align || !supported(rate, channels, size / align))
    return {};
  std::vector<float> mono(size / align);
  for (auto &sample : mono) {
    for (unsigned ch = 0; ch < channels; ++ch, data += width)
      sample += pcm(data, bits, floating);
    sample /= float(channels);
  }
  return mono;
}

std::vector<float> wave(const Bytes &bytes, unsigned &rate) {
  if (bytes.size() < 12 || !tag(bytes.data(), "RIFF") ||
      !tag(bytes.data() + 8, "WAVE"))
    return {};
  const std::size_t riffSize = u32(bytes.data() + 4);
  if (riffSize < 4 || riffSize > bytes.size() - 8)
    return {};
  const std::size_t end = 8 + riffSize;
  const unsigned char *data = nullptr;
  std::size_t dataSize = 0;
  unsigned channels = 0, bits = 0, encoding = 0, align = 0;
  for (std::size_t offset = 12; offset < end;) {
    if (end - offset < 8)
      return {};
    const auto *chunk = bytes.data() + offset;
    const std::size_t size = u32(chunk + 4);
    offset += 8;
    if (size > end - offset || (size & 1u) > end - offset - size)
      return {};
    const auto *p = bytes.data() + offset;
    if (tag(chunk, "fmt ")) {
      if (size < 16)
        return {};
      encoding = u16(p);
      channels = u16(p + 2);
      rate = u32(p + 4);
      align = u16(p + 12);
      bits = u16(p + 14);
      if (encoding == 0xfffe) {
        // WAVE_FORMAT_EXTENSIBLE with standard PCM or IEEE float subformat.
        constexpr unsigned char guidTail[] = {0, 0, 0,   0, 16, 0,   128,
                                              0, 0, 170, 0, 56, 155, 113};
        if (size < 40 || u16(p + 16) < 22 ||
            std::memcmp(p + 26, guidTail, 14) != 0)
          return {};
        encoding = u16(p + 24);
      }
    } else if (tag(chunk, "data")) {
      data = p;
      dataSize = size;
    }
    offset += size + (size & 1u);
  }
  if (!data || align != channels * (bits / 8) ||
      !(encoding == 1 || (encoding == 3 && bits == 32)) ||
      !(bits == 8 || bits == 16 || bits == 24 || bits == 32))
    return {};
  return unpack(data, dataSize, rate, channels, bits, encoding == 3);
}

std::vector<float> vorbis(const Bytes &bytes, unsigned &rate) {
  using Decoder = std::unique_ptr<stb_vorbis, decltype(&stb_vorbis_close)>;
  int error = 0;
  Decoder decoder(
      stb_vorbis_open_memory(bytes.data(), int(bytes.size()), &error, nullptr),
      stb_vorbis_close);
  if (!decoder)
    return {};
  const auto info = stb_vorbis_get_info(decoder.get());
  rate = info.sample_rate;
  const unsigned frames = stb_vorbis_stream_length_in_samples(decoder.get());
  if (!supported(rate, info.channels, frames))
    return {};
  std::vector<float> mono(frames);
  std::size_t pos = 0;
  float block[512 * STB_VORBIS_MAX_CHANNELS];
  while (pos < mono.size()) {
    const int count = int(std::min<std::size_t>(512, mono.size() - pos));
    const int got = stb_vorbis_get_samples_float_interleaved(
        decoder.get(), info.channels, block, count * info.channels);
    if (got != count)
      return {};
    for (int n = 0; n < got; ++n) {
      float sum = 0;
      for (int ch = 0; ch < info.channels; ++ch)
        sum += block[n * info.channels + ch];
      mono[pos++] =
          std::isfinite(sum) ? std::clamp(sum / info.channels, -1.f, 1.f) : 0.f;
    }
  }
  return mono;
}

std::filesystem::path defaultBank() {
  const std::filesystem::path path = "assets/audio/bank";
#ifdef WORLD_DATA_DIR
  // The playtest launcher changes into the extracted bundle's root.
  std::error_code ec;
  if (!std::filesystem::is_directory(path, ec))
    return std::filesystem::path(WORLD_DATA_DIR).parent_path() / path;
#endif
  return path;
}
} // namespace

Mixer::Mixer() {
  // Habitat, character, mining and capture mixers share decoded sample storage.
  static const auto assets = loadBank(defaultBank());
  bank_ = assets;
}

Mixer::Mixer(const std::filesystem::path &bankDirectory)
    : bank_(loadBank(bankDirectory)) {}

std::shared_ptr<const Mixer::Bank>
Mixer::loadBank(const std::filesystem::path &bankDirectory) {
  constexpr const char *names[] = {
      "bark",     "mud",       "scree",  "splash",  "snow",   "metal",
      "basalt",   "wingbeat",  "swoosh", "strider", "hound",  "chitin",
      "raptor",   "leviathan", "chorus", "jungle",  "rain",   "surf",
      "kelp",     "bubbles",   "vent",   "ridge",   "charge", "beam",
      "fracture", "rumble"};
  static_assert(std::size(names) == cueCount);
  auto bank = std::make_shared<Bank>();
  for (std::size_t i = 0; i < cueCount; ++i) {
    for (const char *ext : {".wav", ".ogg", ".pcm", ".raw", ".s16le"}) {
      auto clip = load(bankDirectory / (std::string(names[i]) + ext));
      if (!clip.mono.empty()) {
        // Trim dead leading silence (> 3 ms) on contact & flight one-shots
        // (leaving a 1 ms pre-roll) so contact-to-impulse timing stays <= 15 ms
        // without altering the mastered WAV files on disk.
        if (i <= index(Cue::Swoosh) && clip.rate >= 8000) {
          const std::size_t minLead = std::size_t(clip.rate) * 3u / 1000u;
          const std::size_t preRoll = std::size_t(clip.rate) / 1000u;
          std::size_t firstActive = 0;
          while (firstActive < clip.mono.size() &&
                 std::abs(clip.mono[firstActive]) < 0.002f)
            ++firstActive;
          if (firstActive > minLead && firstActive < clip.mono.size()) {
            const std::size_t trim =
                firstActive > preRoll ? firstActive - preRoll : 0;
            clip.mono.erase(clip.mono.begin(),
                            clip.mono.begin() + std::ptrdiff_t(trim));
          }
        }
        (*bank)[i] = std::move(clip);
        break;
      }
    }
  }
  return bank;
}

Mixer::Clip Mixer::load(const std::filesystem::path &file) {
  std::ifstream stream(file, std::ios::binary | std::ios::ate);
  if (!stream)
    return {};
  const auto length = stream.tellg();
  if (length <= 0 || length > std::streamoff(maxFileBytes))
    return {};
  Bytes bytes(static_cast<std::size_t>(length));
  stream.seekg(0);
  if (!stream.read(reinterpret_cast<char *>(bytes.data()),
                   std::streamsize(bytes.size())))
    return {};
  Clip clip;
  if (file.extension() == ".wav")
    clip.mono = wave(bytes, clip.rate);
  else if (file.extension() == ".ogg")
    clip.mono = vorbis(bytes, clip.rate);
  else
    clip.mono = unpack(bytes.data(), bytes.size(), clip.rate, 1, 16, false);
  return clip;
}

} // namespace living_audio
