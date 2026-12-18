#pragma once
#include <GL/glew.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace material_texture {
inline void filter(GLenum target) {
  glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
  glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  if (GLEW_EXT_texture_filter_anisotropic) {
    float maxFilter;
    glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &maxFilter);
    glTexParameterf(target, GL_TEXTURE_MAX_ANISOTROPY_EXT,
                    std::min(8.f, maxFilter));
  }
}

// KTX1, little endian, three BC3 array elements per mip: sRGB + linear
// roughness, tangent-space DXT5nm, then material-specific height or transmission.
// The native viewer converts albedo to linear during shading.
inline GLuint pack(const std::filesystem::path &path,
                   const std::filesystem::path &additional = {},
                   const std::filesystem::path &ground = {}) {
  if (!std::filesystem::exists(path) || !GLEW_EXT_texture_compression_s3tc)
    return 0;
  std::ifstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  std::array<unsigned char, 12> magic{};
  file.read(reinterpret_cast<char *>(magic.data()), magic.size());
  constexpr std::array<unsigned char, 12> signature = {
      0xab, 'K', 'T', 'X', ' ', '1', '1', 0xbb, 13, 10, 26, 10};
  std::array<uint32_t, 13> h{};
  file.read(reinterpret_cast<char *>(h.data()), sizeof(h));
  uint32_t size = h[6], levels = 1;
  for (uint32_t dim = size; dim > 1; dim >>= 1)
    ++levels;
  if (magic != signature || h[0] != 0x04030201 || h[1] != 0 || h[2] != 1 ||
      h[3] != 0 || h[4] != GL_COMPRESSED_RGBA_S3TC_DXT5_EXT ||
      h[5] != GL_RGBA || !size || size > 8192 || (size & (size - 1)) ||
      h[7] != size || h[8] != 0 || h[9] != 3 || h[10] != 1 || h[11] != levels ||
      h[12] != 0)
    throw std::runtime_error("Unsupported PBR texture pack: " + path.string());
  // Equal-size material packs share one texture unit. Extra packs follow
  // the three layers of the first one, in the order supplied by the caller.
  std::vector<std::ifstream> extras;
  for (const auto &candidate : {additional, ground}) {
    if (candidate.empty()) continue;
    auto &extra = extras.emplace_back();
    extra.exceptions(std::ios::badbit | std::ios::failbit);
    extra.open(candidate, std::ios::binary);
    decltype(magic) extraMagic{};
    decltype(h) extraHeader{};
    extra.read(reinterpret_cast<char *>(extraMagic.data()), extraMagic.size());
    extra.read(reinterpret_cast<char *>(extraHeader.data()), sizeof(extraHeader));
    if (extraMagic != magic || extraHeader != h)
      throw std::runtime_error("Incompatible material array: " + candidate.string());
  }
  const auto layers = GLsizei(3 * (1 + extras.size()));
  GLuint tex;
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
  for (uint32_t level = 0; level < levels; ++level) {
    uint32_t bytes;
    file.read(reinterpret_cast<char *>(&bytes), sizeof(bytes));
    uint32_t blocks = (size + 3) / 4;
    if (bytes != 48 * blocks * blocks)
      throw std::runtime_error("Invalid mip size in " + path.string());
    std::vector<char> data(bytes * (layers / 3));
    file.read(data.data(), bytes);
    for (size_t index = 0; index < extras.size(); ++index) {
      auto &extra = extras[index];
      uint32_t extraBytes;
      extra.read(reinterpret_cast<char *>(&extraBytes), sizeof(extraBytes));
      if (extraBytes != bytes)
        throw std::runtime_error("Incompatible tree material mip size");
      extra.read(data.data() + (index + 1) * bytes, bytes);
    }
    glCompressedTexImage3D(GL_TEXTURE_2D_ARRAY, level, h[4], size, size, layers, 0,
                           GLsizei(data.size()), data.data());
    size = std::max(1u, size / 2);
  }
  filter(GL_TEXTURE_2D_ARRAY);
  return tex;
}
} // namespace material_texture
