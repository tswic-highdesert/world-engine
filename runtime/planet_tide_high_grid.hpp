#pragma once
#include "planet_tides_shaders.hpp"
#include <vector>

namespace planet::tides {
// Fills the lattices that tideHighMarkNear() interpolates. See
// tideHighGridGLSL for the layout and for what the terrain does without them.
class TideHighGrid {
  static constexpr int nodes = tideHighGridLevels * tideHighGridNodes *
                               tideHighGridNodes,
                       blocks = tideHighGridLevels * tideHighGridBlocks *
                                tideHighGridBlocks;
  // Scratch for the fill: every span of every node, then one reference mark
  // a node for readMarks().
  static constexpr GLuint spanBinding = 22;
  GLuint buffer = 0, spans = 0;
  Axis east{}, north{}, up{};
  GLuint fill;
  GLint stageSlot;

  void run(int stage, int count) {
    glProgramUniform1i(fill, stageSlot, stage);
    glDispatchCompute((count + 63) / 64, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  }

public:
  // `program` is tideHighGridComputeSource, linked by the caller.
  explicit TideHighGrid(GLuint program)
      : fill(program), stageSlot(glGetUniformLocation(program, "stage")) {}
  TideHighGrid(const TideHighGrid &) = delete;
  TideHighGrid &operator=(const TideHighGrid &) = delete;
  ~TideHighGrid() {
    if (buffer)
      glDeleteBuffers(1, &buffer);
    if (spans)
      glDeleteBuffers(1, &spans);
  }
  // The tide block and its history must already be bound for this frame.
  void update(Axis eye) {
    if (!buffer) {
      glCreateBuffers(1, &buffer);
      glNamedBufferData(buffer, (16 + nodes + blocks) * sizeof(float), nullptr,
                        GL_DYNAMIC_DRAW);
      glCreateBuffers(1, &spans);
      glNamedBufferData(spans,
                        GLsizeiptr(nodes) * (tideHighGridSpans + 1) *
                            sizeof(float),
                        nullptr, GL_DYNAMIC_COPY);
    }
    double distance = std::sqrt(inner(eye, eye));
    up = eye * (1. / distance);
    east = normalized(
        wedge(std::abs(up.z) < .9 ? Axis{0, 0, 1} : Axis{0, 1, 0}, up));
    north = wedge(up, east);
    float header[16] = {float(east.x),  float(east.y),  float(east.z),  1.f,
                        float(north.x), float(north.y), float(north.z), 0.f,
                        float(up.x),    float(up.y),    float(up.z),
                        float(distance)};
    for (int l = 0; l < tideHighGridLevels; ++l)
      header[12 + l] = radius / tideHighGridSpacing[l];
    glNamedBufferSubData(buffer, 0, sizeof(header), header);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, tideHighGridBinding, buffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, spanBinding, spans);
    glUseProgram(fill);
    run(0, nodes * tideHighGridSpans);
    run(1, nodes);
    run(2, blocks);
  }
  // The marks of the last update(), and beside them the same marks from one
  // unbroken walk of the history for each node. For the tests.
  struct Marks {
    std::vector<float> filled, whole;
  };
  Marks readMarks() {
    glUseProgram(fill);
    run(3, nodes);
    glFinish();
    Marks marks;
    marks.filled.resize(nodes);
    marks.whole.resize(nodes);
    glGetNamedBufferSubData(buffer, 16 * sizeof(float), nodes * sizeof(float),
                            marks.filled.data());
    glGetNamedBufferSubData(spans,
                            GLintptr(nodes) * tideHighGridSpans * sizeof(float),
                            nodes * sizeof(float), marks.whole.data());
    return marks;
  }
  // The direction of a node of the last update().
  Axis node(int id) const {
    int perLevel = tideHighGridNodes * tideHighGridNodes, l = id / perLevel,
        r = id - l * perLevel;
    double scale = tideHighGridSpacing[l] / radius;
    double x = (r % tideHighGridNodes - tideHighGridCells / 2) * scale,
           y = (r / tideHighGridNodes - tideHighGridCells / 2) * scale;
    return normalized(up + east * x + north * y);
  }
};
} // namespace planet::tides
