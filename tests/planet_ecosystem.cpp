// Exercise the production macro obstacle scatter, including the
// camera-independent anchor reconstruction used by the vertex shader.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace {
using namespace planet;

void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

void soilLaws() {
  field::Ecology model;
  field::vec3 up(1, 0, 0);
  auto low = model.evaluateSoil(up, up, 5, .08f, .78f, .94f, .05f, .25f, -5);
  auto crest =
      model.evaluateSoil(up, up, 2250, .92f, -.8f, .30f, .18f, .94f, -2250);
  check(low.depth > crest.depth && low.moisture > crest.moisture &&
            low.nutrients > crest.nutrients && low.alluvium > crest.alluvium &&
            crest.bedrock > low.bedrock,
        "alluvium and ridge scour");
  auto slope = [&](float grade, float curve) {
    return model.evaluateSoil(up, up, 580, grade, curve, .33f, .22f, .91f,
                              -580);
  };
  auto apron = slope(.5f, .71f);
  check(apron.scree > slope(.12f, .71f).scree &&
            apron.scree > slope(.84f, .71f).scree &&
            apron.scree > slope(.5f, -.71f).scree,
        "talus must collect on the apron");
  field::vec3 north = field::normalize(field::vec3(1, 0, .65f));
  auto aspect = [&](float tilt) {
    return model.evaluateSoil(north, field::normalize(field::vec3(1, 0, tilt)),
                              75, .25f, .2f, .67f, .05f, .1f, -75);
  };
  auto sun = aspect(.2f), shade = aspect(1.1f);
  check(shade.moisture > sun.moisture && shade.depth > sun.depth &&
            shade.insolation < sun.insolation,
        "poleward evaporation");
  auto b = [&](EcoSoil soil, float elevation, float grade, float water,
               float dry, float seed) {
    return model.evaluateBiome(soil, elevation, grade, water, dry, seed, seed);
  };
  auto stand = b(low, 35, .08f, -35, .05f, .88f),
       gap = b(low, 35, .08f, -35, .05f, .15f);
  check(stand.canopyCover > gap.canopyCover && stand.litter > gap.litter &&
            stand.moss > gap.moss,
        "seed dispersal and positive shade feedback");
  auto parched =
      model.evaluateSoil(up, up, 260, .09f, -.1f, .02f, 1, .04f, -260);
  auto dunes = b(parched, 260, .09f, -260, 1, .9f);
  auto bank = b(low, .5f, .04f, -.5f, 0, .6f);
  auto alpine = b(crest, 2250, .92f, -2250, 0, .5f);
  check(dunes.rainforest == 0 && dunes.canopyCover == 0 &&
            dunes.xerophyte > .8f,
        "xerophyte guild");
  check(bank.riparian > .6f && bank.riparian > bank.rainforest,
        "riparian guild");
  check(alpine.montane > .5f && b(apron, 580, .5f, -580, .22f, .5f).talus > .7f,
        "montane and talus guilds");
  check(b(low, -3, .02f, 3, 0, .8f).canopyCover == 0,
        "deep water excludes canopy");
}

double metres(Axis delta) { return std::sqrt(inner(delta, delta)); }

void jungleHabitat(const Geography &land, EcosystemQuery &physics) {
  using namespace jungle;
  Packages packages;
  auto dir = fs::path(WORLD_DATA_DIR).parent_path() / "assets/jungle/cooked";
  std::unique_ptr<json_object, decltype(&json_object_put)> manifest(
      json_object_from_file((dir / "manifest.json").c_str()), json_object_put);
  json_object *entries = nullptr;
  check(manifest &&
            json_object_object_get_ex(manifest.get(), "assets", &entries) &&
            json_object_array_length(entries) == Count,
        "Jungle manifest and runtime disagree");
  for (int i = 0; i < Count; ++i) {
    auto entry = json_object_array_get_idx(entries, i);
    json_object *slug = nullptr;
    check(json_object_object_get_ex(entry, "slug", &slug) &&
              std::string_view(json_object_get_string(slug)) == names[i],
          "Jungle manifest slug mismatch");
    packages[i] = std::make_shared<pbr_asset::GpuAsset>(
        dir / (std::string(names[i]) + ".pbrbin"));
    const auto &pkg = packages[i]->pkg;
    check(pkg.lods.size() == 3 && pkg.lods[2].submeshCount > 0 &&
              pkg.radius > 0,
          "Incomplete cooked jungle package");
    if (i == Lantern || i == Bell || i == Amphibian)
      check(std::any_of(pkg.materials.begin(), pkg.materials.end(),
                        [](const auto &m) {
                          return m.emissiveTex >= 0 && m.emissive[0] > 0;
                        }),
            "Missing amber emission");
  }
  Chart region = Chart::regional();
  Axis floor = region.at(260, 4800), canopy = region.at(1300, 2400);
  check(Layer::inRange(floor, 2.7, land) &&
            !Layer::inRange(floor, 50000, land) &&
            !Layer::inRange(axis(mountainRegion()), 10, land) &&
            !Layer::inRange(axis(desertRegion()), 10, land),
        "Jungle streaming gate");
  std::array<int, Count> seen{};
  int flying = 0, perched = 0, crawling = 0;
  for (bool upper : {false, true}) {
    Grove grove(land, packages, physics,
                Chart::patch(upper ? canopy : floor, upper ? .356 : 1.174),
                upper ? 722 : 415, upper ? 105.f : 68.f);
    if (upper)
      grove.canopy();
    else
      grove.floor();
    for (const auto &s : grove.sites) {
      ++seen[s.species];
      flying += s.support == Support::Air;
      perched += s.species == Glider && s.support == Support::Bark;
      crawling += s.support == Support::Patrol;
      for (double t : {0., 1.9, 45., 100000.}) {
        const auto p = s.at(t);
        check(std::isfinite(inner(p.foot, p.foot)) && p.scale > 0 &&
                  std::abs(dot(p.up, p.up) - 1) < .001f &&
                  std::abs(dot(p.back, p.up)) < .001f &&
                  std::abs(dot(p.right(), p.right()) - 1) < .001f,
              "Invalid jungle pose");
        if (s.support == Support::Ground) {
          double offset =
              metres(p.foot) - radius - land.elevation(normalized(p.foot));
          check(offset <= .025 && offset > -1.1,
                "Floating or buried jungle asset");
        }
        if (s.support == Support::Air || s.support == Support::Patrol) {
          double travel = metres(s.at(t + 1. / 60.).foot - p.foot);
          check(travel > .00001 && travel < .12,
                "Discontinuous or frozen fauna path");
        }
      }
    }
  }
  for (int i = 0; i < Count; ++i)
    if (!seen[i])
      throw std::runtime_error(std::string("Missing jungle placement: ") +
                               names[i]);
  check(seen[Liana] >= 2, "Missing rooted trunk or basalt collar");
  check(flying == 3 && perched && crawling, "Missing arboreal or log fauna");
  // Verify streaming hysteresis band keeps habitat active across altitude jitter.
  check(Layer::inRange(floor, 20., land, false), "Jungle enter range");
  check(!Layer::inRange(floor, 360., land, false), "Jungle enter altitude cap");
  check(Layer::inRange(floor, 360., land, true), "Jungle exit altitude hysteresis");
  check(!Layer::inRange(floor, 450., land, true), "Jungle exit altitude ceiling");
  check(Layer::inRegion(floor, false) && Layer::inRegion(floor, true),
        "Jungle region residency");
}

void rocksOnGpu(const Surface &surface, EcosystemQuery &physics) {
  Cliffs rocks(surface);
  size_t tested = 0, trees = 0;
  double worst = 0;
  auto jungle = jungleRegion(), east = unit(cross({0, 0, 1}, jungle));
  auto forest = unit(jungle + east * (260.f / radius) +
                     cross(jungle, east) * (4800.f / radius));
  for (auto region : {mountainRegion(), desertRegion(), forest}) {
    RenderFrame frame;
    frame.eyeD = normalized(axis(region)) *
                 (double(radius) + surface.ground(region) + 20);
    frame.eye = frame.eyeD.render();
    rocks.prepare(frame, {});
    auto rendered = rocks.census();
    check(!rendered.empty(), "empty regional rock census");
    // Check the reverse direction inside every ring's resident window.
    for (const auto &o : physics.obstaclesNear(axis(region), 85))
      check(std::any_of(rendered.begin(), rendered.end(),
                        [&](const auto &r) {
                          return o.species == r.mesh && o.scale == r.size &&
                                 metres(o.position - r.position) < .001;
                        }),
            "CPU collider absent from the render census");
    size_t stride = std::max<size_t>(1, rendered.size() / 96);
    for (size_t k = 0; k < rendered.size(); k += stride) {
      const auto &r = rendered[k];
      auto near = physics.obstaclesNear(normalized(r.position), .01);
      double error = 1e8;
      for (const auto &o : near)
        if (o.species == r.mesh &&
            (o.kind == EcosystemQuery::Kind::Tree) ==
                (r.mesh == field::emergentTree) &&
            o.scale == r.size && o.radiusM == r.radiusM &&
            o.heightM == r.heightM) {
          auto up = normalized(o.position).render();
          V3 t1 =
              unit(cross(up, std::abs(up.y) < .9f ? V3{0, 1, 0} : V3{1, 0, 0}));
          V3 back = t1 * std::cos(o.yaw) + cross(up, t1) * std::sin(o.yaw);
          check(dot(cross(up, back), r.right) > .99999f,
                "rendered yaw differs from collider yaw");
          error = std::min(error, metres(o.position - r.position));
        }
      if (error > .001)
        std::cerr << "rock " << r.mesh << " size " << r.size << " mismatch "
                  << error << " m\n";
      worst = std::max(worst, error);
      ++tested;
      trees += r.mesh == field::emergentTree;
    }
  }
  std::cout << "Compared " << tested << " rendered obstacles (" << trees
            << " trees), maximum anchor error " << worst << " m\n";
  check(tested >= 100 && trees > 0 && worst <= .001,
        "rock readback exceeds one millimetre");
}

void repeatQuery(const Surface &surface, EcosystemQuery &query) {
  auto d = jungleRegion(), east = unit(cross({0, 0, 1}, d));
  auto region = normalized(axis(
      unit(d + east * (260.f / radius) + cross(d, east) * (4800.f / radius))));
  EcosystemQuery fresh(surface.field());
  auto a = query.obstaclesNear(region, 650),
       b = fresh.obstaclesNear(region, 650);
  check(!a.empty() && a.size() == b.size(), "deterministic occupancy");
  for (size_t i = 0; i < a.size(); ++i) {
    check(a[i].species == b[i].species && a[i].kind == b[i].kind &&
              a[i].scale == b[i].scale && a[i].yaw == b[i].yaw &&
              a[i].radiusM == b[i].radiusM && a[i].heightM == b[i].heightM &&
              metres(a[i].position - b[i].position) == 0,
          "deterministic collider");
  }
  check(query.obstaclesNear({0, 0, 0}, 3).empty() &&
            query.obstaclesNear(region, -1).empty(),
        "invalid query footprint");
}
} // namespace

int main() {
  try {
    soilLaws();
    field::Ecology ecology;
    for (float depth : {26.f, 47.f, 74.f, 120.f}) {
      auto habitat = ecology.evaluateMarine({0, 1, 0}, {0, 1, 0}, depth, .22f,
                                            0, .82f, 0, .45f, 0);
      auto guild = ecology.evaluateReef(habitat, depth, .22f, .4f, .1f);
      check(guild.kelp > 0 && guild.canopyHeight >= 8 &&
                guild.canopyHeight <= 60,
            "Light-chasing kelp height");
      check(std::abs(guild.canopyHeight - std::clamp(depth - 21.f, 8.f, 60.f)) <
                .001,
            "Canopy target depth");
    }
    Display display;
    try {
      Options o;
      o.width = o.height = 64;
      o.capture = "hidden";
      display.open(o);
      if (!GLEW_VERSION_4_6)
        return 77;
    } catch (const std::exception &e) {
      std::cerr << e.what() << "\n";
      return 77;
    }
    massif::load(
        (fs::path(WORLD_DATA_DIR) / "teton_relief/relief.pgm").string());
    watershed::Terrain survey;
    survey.bake();
    Surface surface(survey);
    EcosystemQuery physics(surface.field());
    jungleHabitat(surface.field(), physics);
    repeatQuery(surface, physics);
    rocksOnGpu(surface, physics);

    check(glGetError() == GL_NO_ERROR, "OpenGL error in ecosystem readback");
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
