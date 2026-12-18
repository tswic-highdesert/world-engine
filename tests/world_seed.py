"""Exercise the public selector and re-open each lock in a fresh simulator process."""
from collections import namedtuple
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

outcrop, probe, relief, canonical_path = sys.argv[1:]
Stats = namedtuple("Stats", "ocean wet dry elevation jump wheel_load dive fingerprint")


def simulate(selector):
    result = subprocess.check_output([probe, selector, relief], text=True).split()
    return Stats(*map(float, result[:-1]), int(result[-1]))


with TemporaryDirectory() as folder:
    dest = Path(folder) / "planet.json"
    copy = dest.with_suffix(".copy.json")

    def export(*args, path=dest):
        subprocess.run([outcrop, *args, "--export-world-seed", path], check=True)
        return path.read_bytes()

    assert export() == Path(canonical_path).read_bytes() == export("--world-seed", "canonical")
    layout = Path(folder) / "layout.json"
    layout.write_text(json.dumps({"version": 1, "seed": 42, "stamps": [], "structures": []}))
    numeric = export("--world-seed", "42")
    assert export("--outpost-manifest", layout) == numeric
    assert export("--world-seed", "42", "--outpost-manifest", layout) == numeric
    assert export("--outpost-manifest", layout, "--world-seed", "42") == numeric
    mismatch = subprocess.run([outcrop, "--world-seed", "4294967338", "--outpost-manifest",
                               layout, "--export-world-seed", dest], capture_output=True, text=True)
    assert mismatch.returncode != 0 and "manifest seed differs" in mismatch.stderr
    # A pad can fit on the selected world while exceeding the canonical hemisphere limit.
    big = dict(json.loads(numeric), planetRadius=1400000, seaLevelOffset=0)
    lock = Path(folder) / "large-world.json"
    lock.write_text(json.dumps(big))
    pad = {"id": "wide", "kind": "flatten_pad",
           "pose": {"latitudeDeg": 0, "longitudeDeg": 0, "altitudeOffset": 0, "headingDeg": 0, "scale": 1},
           "footprint": {"halfLength": 900000, "halfWidth": 12, "shoulder": 0.4}}
    layout.write_text(json.dumps({"version": 2, "world": big, "stamps": [pad], "structures": []}))
    assert json.loads(export("--outpost-manifest", layout)) == big
    assert json.loads(export("--outpost-manifest", layout, "--world-seed", lock)) == big
    lock.write_text(json.dumps(dict(big, planetRadius=240000)))
    small = subprocess.run([outcrop, "--world-seed", lock, "--outpost-manifest", layout,
                            "--export-world-seed", dest], capture_output=True, text=True)
    assert small.returncode != 0 and "different world" in small.stderr
    layout.write_text(json.dumps({"version": 2, "world": json.loads(lock.read_text()),
                                  "stamps": [pad], "structures": []}))
    small = subprocess.run([outcrop, "--outpost-manifest", layout, "--export-world-seed", dest],
                           capture_output=True, text=True)
    assert small.returncode != 0 and "invalid ellipse" in small.stderr
    # Numeric and named worlds can share a master seed. Populated layouts cannot re-anchor.
    layout.write_text(json.dumps({"version": 1, "seed": 41501, "stamps": [], "structures": []}))
    assert export("--outpost-manifest", layout, "--world-seed", "arid-super-earth") == export("--world-seed", "arid-super-earth")
    pad["footprint"]["halfLength"] = 40
    layout.write_text(json.dumps({"version": 1, "seed": 41501, "stamps": [pad], "structures": []}))
    different = subprocess.run([outcrop, "--outpost-manifest", layout, "--world-seed", "arid-super-earth",
                                "--export-world-seed", dest], capture_output=True, text=True)
    assert different.returncode != 0 and "different world" in different.stderr
    for selector in ["arid-super-earth", "18446744073709551615"]:
        locked = json.loads(export("--world-seed", selector))
        layout.write_text(json.dumps({"version": 2, "world": locked, "stamps": [pad], "structures": []}))
        assert json.loads(export("--outpost-manifest", layout)) == locked
        assert json.loads(export("--world-seed", selector, "--outpost-manifest", layout)) == locked
    for key in ["0", "4294967296", "18446744073709551615"]:
        data = export("--world-seed", key)
        assert int(json.loads(data)["masterSeed"]) == int(key)
        assert export("--world-seed", dest, path=copy) == data
    for invalid in ["-1", "18446744073709551616"]:
        assert subprocess.run([outcrop, "--world-seed", invalid, "--export-world-seed", dest]).returncode != 0
    export("--world-seed", "18446744073709551615")
    assert simulate("18446744073709551615") == simulate(dest)
    data = export("--world-seed", "mist-jungle-moon", "--moons", "single", "--tide-gain", "2")
    locked = json.loads(data)
    assert locked["moonSystem"] == "single" and locked["moonTideScale"] == 1.2
    assert export("--world-seed", dest, path=copy) == data
    data = json.loads(export())
    data["surfaceGravity"] = -1
    dest.write_text(json.dumps(data))
    assert subprocess.run([outcrop, "--world-seed", dest, "--export-world-seed", copy]).returncode != 0

    stats = []
    for name in ["canonical", "arid-super-earth", "mist-jungle-moon", "storm-archipelago"]:
        data = export("--world-seed", name)
        assert data == export("--world-seed", dest, path=copy)
        values = simulate(dest)
        assert simulate(name) == values, "Preset and locked file disagree"
        stats.append(values)
        print(name, values, flush=True)
    hero, arid, moon, storm = stats
    assert storm.ocean > hero.ocean > arid.ocean, "flooded land fraction"
    assert moon.wet > storm.wet > hero.wet > arid.wet, "humidity"
    assert arid.dry > hero.dry > moon.dry, "aridity"
    assert len({round(s.elevation) for s in stats}) == 4, "mean elevation"
    assert len({s.fingerprint for s in stats}) == 4, "trees, rocks and strata"
    assert moon.jump > hero.jump > arid.jump, "jump apex"
    assert moon.wheel_load < hero.wheel_load < arid.wheel_load, "wheel load"
    assert moon.dive < hero.dive and storm.dive < hero.dive, "sustained dive"

    # Isolate aerodynamic density from gravity and geography.
    data = json.loads(export())
    data["atmosphereDensity"] = 2.0
    dest.write_text(json.dumps(data))
    dense = simulate(dest)
    assert dense.fingerprint == hero.fingerprint and dense.jump == hero.jump
    assert dense.dive < hero.dive * .85

    # Every schema bound, written as the decimal a person would type, must
    # select a world whose terrain, movement and waves stay finite.
    lowest = dict(json.loads(export()), masterSeed="1", tectonicSeed="2",
                  planetRadius=200000, surfaceGravity=0.5, rotationPeriodSec=3600,
                  axialTiltDeg=-90, atmosphereDensity=0.05, atmosphereScaleHeight=1000,
                  mieHaze=0, seaLevelOffset=-3000, climateTempBiasC=-60,
                  climateMoistureScale=0, moonTideScale=0, windScale=0.1,
                  islandArcStrength=0, rayleighTint=[0.01, 0.01, 0.01], moonSystem="none")
    highest = dict(lowest, masterSeed="18446744073709551615",
                   tectonicSeed="18446744073709551615", planetRadius=1500000,
                   surfaceGravity=40, rotationPeriodSec=500000, axialTiltDeg=90,
                   atmosphereDensity=5, atmosphereScaleHeight=30000, mieHaze=8,
                   seaLevelOffset=3000, climateTempBiasC=60, climateMoistureScale=4,
                   moonTideScale=100, windScale=4, islandArcStrength=1,
                   rayleighTint=[8, 8, 8], moonSystem="tyrant")
    for extreme in [lowest, highest]:
        dest.write_text(json.dumps(extreme))
        values = simulate(dest)
        assert all(math.isfinite(v) for v in values[:-1]), values
        print(extreme["planetRadius"], values, flush=True)
    for name, value in [("moonTideScale", 100.5), ("atmosphereDensity", 0.049),
                        ("windScale", 1e39)]:
        dest.write_text(json.dumps(dict(highest, **{name: value})))
        assert subprocess.run([outcrop, "--world-seed", dest, "--export-world-seed", copy]).returncode != 0
    assert subprocess.run([outcrop, "--world-seed", "storm-archipelago", "--tide-gain", "60",
                           "--export-world-seed", copy]).returncode != 0, "effective tide scale"
