// An isolated tracer on the floor of a converging valley. Exercise the same
// three compute dispatches and historical checkpoint used by WeatheringField.
#define main outcrop_main
#include "main.cpp"
#undef main

int main() {
  Display display;
  try {
    Options options;
    options.width = options.height = 64;
    options.capture = "hidden";
    display.open(options);
    if (!GLEW_VERSION_4_6)
      return 77;
  } catch (const std::exception &e) {
    std::cout << "skipped: " << e.what() << '\n';
    return 77;
  }
  using namespace planet;
  constexpr int side = weathering::side;
  const auto layer = [](GLenum format) {
    return weatherTexture(GL_TEXTURE_2D_ARRAY, format);
  };
  const auto plane = [](GLenum format) {
    return weatherTexture(GL_TEXTURE_2D, format);
  };
  GLuint columns = layer(GL_R32UI), geom = layer(GL_RGBA8),
         source = plane(GL_RG8), state = layer(GL_RGBA16F),
         closed = layer(GL_RG8), scratch[]{plane(GL_R16UI), plane(GL_R16UI)};
  const GLuint textures[]{columns, geom, source};
  glBindTextures(0, 3, textures);
  const unsigned char sky[]{0, 0, 255, 255};
  glClearTexImage(geom, 0, GL_RGBA, GL_UNSIGNED_BYTE, sky);
  glClearTexImage(state, 0, GL_RGBA, GL_FLOAT, nullptr);
  glClearTexImage(closed, 0, GL_RG, GL_UNSIGNED_BYTE, nullptr);
  for (int i = 0; i < 2; ++i)
    glBindImageTexture(i, scratch[i], 0, GL_FALSE, 0, GL_READ_WRITE, GL_R16UI);
  glBindImageTexture(3, state, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RGBA16F);
  glBindImageTexture(4, closed, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RG8);
  Program solver{weatherRunoffSource.c_str()};
  solver.use();
  solver.set("metric", V3{1, 1, 0});
  solver.set("level", 0);

  // Cross the wrap at the sink; both the donor and the window boundary must
  // retain their physical neighbours regardless of texture addresses.
  constexpr int firstX = -128, firstY = -93;
  glUniform2i(solver.loc("firstCell"), firstX, firstY);
  auto address = [](int x, int y) {
    return weathering::torus(y + firstY) * side + weathering::torus(x + firstX);
  };
  std::vector<uint32_t> bed(side * side);
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x)
      bed[address(x, y)] =
          131072 + 16 * (std::abs(x - 128) + std::abs(y - 128));
  glTextureSubImage3D(columns, 0, 0, 0, 0, side, side, 1, GL_RED_INTEGER,
                      GL_UNSIGNED_INT, bed.data());
  auto run = [&](int donorX, bool first, bool historical) {
    std::vector<unsigned char> supply(2 * side * side);
    supply[2 * (128 * side + donorX) + 1] = 180;
    glTextureSubImage2D(source, 0, 0, 0, side, side, GL_RG, GL_UNSIGNED_BYTE,
                        supply.data());
    solver.set("firstEvent", int(first));
    solver.set("closedEvent", int(historical));
    for (int phase = 0; phase < 3; ++phase) {
      solver.set("phase", phase);
      glDispatchCompute(16, 16, 1);
      glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                      GL_TEXTURE_UPDATE_BARRIER_BIT |
                      GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    std::vector<float> result(side * side * 4);
    glGetTextureImage(state, 0, GL_RGBA, GL_FLOAT,
                      GLsizei(result.size() * sizeof(float)), result.data());
    return result;
  };

  const auto historical = run(112, true, true);
  bool replay = historical == run(112, true, true);
  int sink = address(128, 128) * 4 + 3;
  bool downstream = historical[sink] > .1f &&
                    historical[address(110, 128) * 4 + 3] == 0.f &&
                    historical[address(22, 8) * 4 + 3] == 0.f;
  const auto live = run(112, false, false);
  bool checkpoint =
      live[sink] > historical[sink] && live == run(112, false, false);
  bool bounded = run(103, true, true)[sink] == 0.f;
  // A 1/64 m grade crosses four cells per coarse height unit. Losing the
  // bare-ground fraction would strand this tracer on an artificial terrace.
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x) {
      uint32_t rise = std::abs(x - 128) + std::abs(y - 128);
      bed[address(x, y)] = (131072u + rise / 4) | ((rise % 4) * 16 << 18);
    }
  glTextureSubImage3D(columns, 0, 0, 0, 0, side, side, 1, GL_RED_INTEGER,
                      GL_UNSIGNED_INT, bed.data());
  bool shallow = run(112, true, true)[sink] > .1f;
  GLenum error = glGetError();
  GLuint ids[]{columns, geom, source, state, closed, scratch[0], scratch[1]};
  glDeleteTextures(GLsizei(std::size(ids)), ids);
  std::cout << "sink " << historical[sink] << ", downstream " << downstream
            << ", replay " << replay << ", open checkpoint " << checkpoint
            << ", 24-cell limit " << bounded << ", shallow grade " << shallow
            << ", GL error " << error << '\n';
  return !(downstream && replay && checkpoint && bounded && shallow &&
           error == GL_NO_ERROR);
}
