#pragma once
#include <GL/glew.h>
#include <algorithm>
#include <array>
#include <stdexcept>

// Half-resolution water views. Transmission also samples scene depth.
struct WaterTarget {
  GLuint framebuffer = 0, color = 0, depth = 0;
  int width = 0, height = 0;
  bool hdr = false;
  void resize(int w, int h, bool linearHDR = false) {
    w = std::max(1, w / 2);
    h = std::max(1, h / 2);
    if (width == w && height == h && hdr == linearHDR)
      return;
    hdr = linearHDR;
    width = w;
    height = h;
    if (!framebuffer) {
      glGenFramebuffers(1, &framebuffer);
      glGenTextures(1, &color);
      glGenTextures(1, &depth);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glBindTexture(GL_TEXTURE_2D, color);
    glTexImage2D(GL_TEXTURE_2D, 0, hdr ? GL_RGBA16F : GL_RGB8, w, h, 0,
                 hdr ? GL_RGBA : GL_RGB, hdr ? GL_HALF_FLOAT : GL_UNSIGNED_BYTE,
                 nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           color, 0);
    glBindTexture(GL_TEXTURE_2D, depth);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, w, h, 0,
                 GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           depth, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
      throw std::runtime_error("Water framebuffer incomplete");
  }
  ~WaterTarget() {
    glDeleteTextures(1, &depth);
    glDeleteTextures(1, &color);
    glDeleteFramebuffers(1, &framebuffer);
  }
};

// Color-only HDR levels shared by the downsample and upsample passes.
struct BloomTarget {
  struct Level {
    GLuint color = 0;
    int width = 0, height = 0;
  };
  std::array<Level, 8> levels{};
  GLuint framebuffer = 0;
  int count = 0;

  void bind(int index) const {
    const auto &level = levels[index];
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           level.color, 0);
    glViewport(0, 0, level.width, level.height);
  }
  void resize(int w, int h) {
    if (!framebuffer) glGenFramebuffers(1, &framebuffer);
    count = 0;
    do {
      w = std::max(1, (w + 1) / 2);
      h = std::max(1, (h + 1) / 2);
      auto &level = levels[count++];
      if (level.width == w && level.height == h) continue;
      level.width = w;
      level.height = h;
      if (!level.color) glGenTextures(1, &level.color);
      glBindTexture(GL_TEXTURE_2D, level.color);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_HALF_FLOAT, nullptr);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      bind(count - 1);
      if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Bloom framebuffer incomplete");
    } while (h > 16 && count < int(levels.size()));
  }
  ~BloomTarget() {
    for (auto &level : levels) glDeleteTextures(1, &level.color);
    glDeleteFramebuffers(1, &framebuffer);
  }
};

// Resolve the multisampled scene and depth before running the screen-space lens
// pass.
struct LensTarget {
  GLuint drawFbo = 0, readFbo = 0, colorBuffer = 0, depthBuffer = 0, color = 0,
         depth = 0;
  int width = 0, height = 0;
  bool hdr = false;
  void clear() {
    glDeleteRenderbuffers(1, &colorBuffer);
    glDeleteRenderbuffers(1, &depthBuffer);
    glDeleteTextures(1, &color);
    glDeleteTextures(1, &depth);
    glDeleteFramebuffers(1, &drawFbo);
    glDeleteFramebuffers(1, &readFbo);
  }
  ~LensTarget() { clear(); }
  void resize(int w, int h, bool linearHDR = false) {
    if (width == w && height == h && hdr == linearHDR)
      return;
    clear();
    hdr = linearHDR;
    width = w;
    height = h;
    glGenFramebuffers(1, &drawFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, drawFbo);
    GLint limit;
    glGetIntegerv(GL_MAX_SAMPLES, &limit);
    int samples = std::min(4, limit);
    auto renderBuffer = [&](GLuint &id, GLenum format, GLenum attachment) {
      glGenRenderbuffers(1, &id);
      glBindRenderbuffer(GL_RENDERBUFFER, id);
      glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, format, w, h);
      glFramebufferRenderbuffer(GL_FRAMEBUFFER, attachment, GL_RENDERBUFFER,
                                id);
    };
    renderBuffer(colorBuffer, hdr ? GL_RGBA16F : GL_RGBA8,
                 GL_COLOR_ATTACHMENT0);
    renderBuffer(depthBuffer, GL_DEPTH_COMPONENT24, GL_DEPTH_ATTACHMENT);
    checkComplete();
    glGenFramebuffers(1, &readFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, readFbo);
    auto texture = [&](GLuint &id, GLenum format, GLenum source,
                       GLenum attachment, GLint filter) {
      glGenTextures(1, &id);
      glBindTexture(GL_TEXTURE_2D, id);
      glTexImage2D(GL_TEXTURE_2D, 0, format, w, h, 0, source,
                   format == GL_RGBA16F ? GL_HALF_FLOAT : GL_UNSIGNED_INT,
                   nullptr);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      glFramebufferTexture2D(GL_FRAMEBUFFER, attachment, GL_TEXTURE_2D, id, 0);
    };
    texture(color, hdr ? GL_RGBA16F : GL_RGBA8, GL_RGBA, GL_COLOR_ATTACHMENT0,
            GL_LINEAR);
    texture(depth, GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT,
            GL_DEPTH_ATTACHMENT, GL_NEAREST);
    checkComplete();
  }
  void resolve() {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, drawFbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, readFbo);
    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height,
                      GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
  }

private:
  static void checkComplete() {
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
      throw std::runtime_error("Scene framebuffer incomplete");
  }
};
