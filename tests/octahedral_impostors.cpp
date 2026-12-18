#include "octahedral_impostor.hpp"
#include "tree_bundle.hpp"
#include <iostream>

namespace {
using namespace impostor;
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
std::array<float, views> field(Point p) {
  auto sample = lookup(p);
  auto ids = nodes(sample.triangle);
  auto w = sample.weights;
  require(w.x >= 0 && w.y >= 0 && w.z >= 0 &&
              std::abs(w.x + w.y + w.z - 1) < 1.e-6f,
          "invalid blend weights");
  std::array<float, views> result{};
  result[ids[0]] = w.x;
  result[ids[1]] = w.y;
  result[ids[2]] = w.z;
  return result;
}
void gridTest() {
  // Minor views drop out and skip their texture fetches.
  int used = 0, samples = 0;
  for (int j = 0; j <= 256; ++j)
    for (int i = 0; i <= 256; ++i) {
      Point p{i / 128.f - 1, j / 128.f - 1};
      auto q = encode(decode(p));
      require(std::hypot(p.x - q.x, p.y - q.y) < 1.e-6f,
              "hemisphere round trip");
      auto sample = lookup(p);
      auto ids = nodes(sample.triangle);
      V3 b = sample.barycentric;
      auto a = encode(direction(ids[0])), r = encode(direction(ids[1])),
           c = encode(direction(ids[2]));
      require(std::hypot(b.x * a.x + b.y * r.x + b.z * c.x - p.x,
                         b.x * a.y + b.y * r.y + b.z * c.y - p.y) < 1.e-6f,
              "triangle does not enclose direction");
      field(p);
      auto w = sample.weights;
      used += (w.x > 0) + (w.y > 0) + (w.z > 0);
      ++samples;
    }
  require(used < 2. * samples, "minor views are not culled");
  for (int id = 0; id < views; ++id)
    require(field(encode(direction(id)))[id] > .99999f,
            "grid node fails interpolation");
  require(dot(decode(encode({0, 1, 0})), {0, 1, 0}) == 1, "zenith singularity");
  for (int i = 0; i < 360; ++i) {
    V3 d{std::cos(float(i)), -.12f, std::sin(float(i))};
    require(dot(decode(encode(d)), unit({d.x, 0, d.z})) > .99999f,
            "below-horizon clamp");
  }
  for (int t = 0; t < triangles; ++t) {
    auto id = nodes(t);
    for (int i = 0; i < 3; ++i) {
      Point a = encode(direction(id[i])),
            b = encode(direction(id[(i + 1) % 3]));
      float dx = b.x - a.x, dy = b.y - a.y, length = std::hypot(dx, dy);
      constexpr float step = .0001f;
      for (float f : {.13f, .41f, .79f}) {
        Point p{a.x + f * dx, a.y + f * dy};
        if (std::max(std::abs(p.x), std::abs(p.y)) >= .99999f)
          continue;
        auto middle = field(p),
             left = field({p.x - step * dy / length, p.y + step * dx / length}),
             right =
                 field({p.x + step * dy / length, p.y - step * dx / length});
        for (int k = 0; k < views; ++k) {
          require(std::abs(left[k] - right[k]) < 2.e-5f,
                  "discontinuous edge weights");
          require(std::abs(left[k] + right[k] - 2 * middle[k]) / step < .08f,
                  "edge derivative mismatch");
        }
      }
    }
  }
}
void flatSpecimenTest() {
  std::vector<V3> blade{{-.3f, 0, -.5f}, {.3f, 0, -.5f}, {0, 0, .5f}};
  Atlas atlas = bake(blade, {0, 1, 2});
  for (const auto &chart : atlas.chart)
    for (const auto &p : chart.point)
      require(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]),
              "flat blade produced an empty slab");
  try {
    bake(blade, {0, 1, 3});
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid specimen indices accepted");
}
void specimenTest(const std::filesystem::path &path) {
  tree_bundle::Bundle tree;
  tree.load(path, 1, 0);
  require(!tree.sites.empty(), "missing test specimen");
  const auto &site = tree.sites.front();
  const auto &mesh = site.levels[0];
  std::vector<V3> points;
  for (int j = mesh.firstVertex; j < site.levels[1].firstVertex; ++j)
    points.push_back(tree.vertices[j].pos * (1 / site.high.y));
  std::vector<unsigned> idx(tree.indices.begin() + mesh.firstIndex,
                            tree.indices.begin() + mesh.firstIndex +
                                mesh.count);
  Atlas atlas = bake(points, idx);
  double area = 0, rectangle = 0, sourceRectangle = 0;
  static_assert(corners - 2 >= 6 && corners - 2 <= 16);
  // At every possible triangle corner ray, check all three contributing
  // slabs. Convexity extends this coverage to every ray inside the cell.
  for (int t = 0; t < triangles; ++t) {
    auto ids = nodes(t);
    auto cell =
        frame(unit(direction(ids[0]) + direction(ids[1]) + direction(ids[2])));
    for (int s = 0; s < slices; ++s) {
      auto &hull = atlas.chart[t * slices + s];
      Hull h;
      Point lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
      for (int n = 0; n < corners; ++n) {
        auto p = hull.point[n];
        h[n] = project({p[0], p[1], p[2]}, cell);
        lo = {std::min(lo.x, h[n].x), std::min(lo.y, h[n].y)};
        hi = {std::max(hi.x, h[n].x), std::max(hi.y, h[n].y)};
      }
      rectangle += (hi.x - lo.x) * (hi.y - lo.y);
      for (int n = 0; n < corners; ++n) {
        Point a = h[n], b = h[(n + 1) % corners], c = h[(n + 2) % corners];
        require((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x) > 0.f,
                "invalid hull winding");
        area += .5 * (a.x * b.y - a.y * b.x);
      }
      auto p0 = hull.point[0];
      float plane = dot({p0[0], p0[1], p0[2]}, cell.front);
      for (int id : ids) {
        auto &v = atlas.view[id];
        auto f = frame(direction(id));
        sourceRectangle += v.extent[0] * v.extent[1] / 3.;
        // Include all vertices. A triangle cut by the slab plane also
        // contributes both intersection points to each silhouette.
        std::vector<Point> samples;
        float z = slabCentre(v, s);
        // The outer slabs extend to the specimen's own depth bounds.
        float near = s == 0 ? -INFINITY : z - v.extent[2],
              far = s == slices - 1 ? INFINITY : z + v.extent[2];
        for (auto p : points) {
          float d = dot(p, f.front);
          if (d >= near && d <= far)
            samples.push_back(project(p, f));
        }
        for (float split : {near, far}) {
          if (!std::isfinite(split))
            continue;
          for (size_t k = 0; k < idx.size(); k += 3)
            for (int e = 0; e < 3; ++e) {
              V3 a = points[idx[k + e]], b = points[idx[k + (e + 1) % 3]];
              float da = dot(a, f.front) - split, db = dot(b, f.front) - split;
              if ((da > 0) != (db > 0))
                samples.push_back(project(a + (b - a) * (da / (da - db)), f));
            }
        }
        for (int ray : ids) {
          V3 d = direction(ray);
          // Each edge gives a linear half-space in source UV. Evaluate its
          // minimum across the actual production specimen samples.
          auto hit = [&](Point uv) {
            V3 p = lift(uv, f, z);
            return project(
                p + d * ((plane - dot(p, cell.front)) / dot(d, cell.front)),
                cell);
          };
          Point o = hit({0, 0}), u = hit({1, 0}), w = hit({0, 1});
          for (int e = 0; e < corners; ++e) {
            Point a = h[e], b = h[(e + 1) % corners];
            float nx = a.y - b.y, ny = b.x - a.x;
            float bias = nx * (o.x - a.x) + ny * (o.y - a.y);
            float x = nx * (u.x - o.x) + ny * (u.y - o.y),
                  y = nx * (w.x - o.x) + ny * (w.y - o.y);
            float min = INFINITY;
            for (Point p : samples)
              min = std::min(min, bias + x * p.x + y * p.y);
            require(min >= -1.e-6f, "specimen clipped by silhouette");
          }
        }
      }
    }
  }
  // Shadow cards: each view's outline holds the whole specimen on the
  // view's mid plane.
  double outlineArea = 0, outlineRectangle = 0;
  for (int id = 0; id < views; ++id) {
    auto f = frame(direction(id));
    const auto &v = atlas.view[id];
    Hull h;
    for (int n = 0; n < corners; ++n) {
      auto q = atlas.outline[id].point[n];
      V3 p{q[0], q[1], q[2]};
      require(std::abs(dot(p, f.front) - v.front[3]) < 1.e-4f,
              "shadow outline leaves the mid plane");
      h[n] = project(p, f);
    }
    outlineRectangle += v.extent[0] * v.extent[1];
    for (int n = 0; n < corners; ++n) {
      Point a = h[n], b = h[(n + 1) % corners], c = h[(n + 2) % corners];
      require((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x) > 0.f,
              "invalid shadow outline winding");
      outlineArea += .5 * (a.x * b.y - a.y * b.x);
      for (auto p : points) {
        Point q = project(p, f);
        require((b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x) >=
                    -1.e-6f,
                "specimen clipped by shadow outline");
      }
    }
  }
  std::cout << path.filename() << " cutout/rectangle " << area << "/"
            << rectangle << ", source rectangles " << sourceRectangle
            << ", shadow outline/rectangle " << outlineArea << "/"
            << outlineRectangle << "\n";
  require(outlineArea < .90 * outlineRectangle,
          "shadow outlines do not reduce rasterized area");
  require(area < .90 * rectangle, "cutouts do not reduce rasterized area");
}
} // namespace
int main(int argc, char **argv) {
  try {
    gridTest();
    flatSpecimenTest();
    require(argc == 4, "three tree specimens required");
    for (int i = 1; i < argc; ++i)
      specimenTest(argv[i]);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
