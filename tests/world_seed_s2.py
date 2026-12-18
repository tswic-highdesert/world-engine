"""Stage 2 verification for full subsystem propagation, JSON presets, and seed locking."""
from collections import namedtuple
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

outcrop, probe, relief, presets_dir = sys.argv[1:]
presets_root = Path(presets_dir)

Metrics = namedtuple(
    "Metrics",
    "gravity ocean elevation rainforest xeric canopy tree_height "
    "phase_speed swell dive_speed glide_sink wind_speed audio_ambient "
    "high_air_density erosion_scale repose_scale fingerprint",
)


def simulate(selector):
    out = subprocess.check_output([probe, str(selector), relief], text=True).split()
    return Metrics(*map(float, out[:-1]), int(out[-1]))


preset_files = {
    "canonical": presets_root / "canonical-hero.json",
    "arid": presets_root / "arid-super-earth.json",
    "moon": presets_root / "misty-jungle-moon.json",
    "storm": presets_root / "storm-archipelago.json",
}

for name, path in preset_files.items():
    assert path.is_file(), f"Missing preset file: {path}"

with TemporaryDirectory() as folder:
    tmp = Path(folder)

    # 1. Canonical hero JSON must match built-in default bit-for-bit.
    default_lock = tmp / "default-locked.json"
    subprocess.run([outcrop, "--lock-world-seed", str(default_lock)], check=True)
    assert default_lock.read_bytes() == preset_files["canonical"].read_bytes(), (
        "canonical-hero.json must match default --lock-world-seed output byte-for-byte"
    )
    assert simulate("canonical") == simulate(preset_files["canonical"]), (
        "canonical-hero.json simulation must match default canonical world bit-for-bit"
    )

    # 2. Verify --lock-world-seed export -> reload round-trip is bit-exact for all 4 presets.
    results = {}
    for name, path in preset_files.items():
        locked_a = tmp / f"{name}-lock-a.json"
        locked_b = tmp / f"{name}-lock-b.json"
        subprocess.run(
            [outcrop, "--world-seed", str(path), "--lock-world-seed", str(locked_a)],
            check=True,
        )
        subprocess.run(
            [outcrop, "--world-seed", str(locked_a), "--lock-world-seed", str(locked_b)],
            check=True,
        )
        bytes_a = locked_a.read_bytes()
        assert bytes_a == locked_b.read_bytes(), f"Lock round-trip bytes differed for {name}"
        assert bytes_a == path.read_bytes(), f"Checked-in preset {path} differs from locked export"
        doc = json.loads(bytes_a)
        assert doc["locked"] is True and len(doc["contentHash"]) == 64

        metrics_orig = simulate(path)
        metrics_reloaded = simulate(locked_b)
        assert metrics_orig == metrics_reloaded, f"Reloaded simulation differed for {name}"
        assert all(math.isfinite(v) for v in metrics_orig[:-1]), metrics_orig
        results[name] = metrics_orig
        print(name, metrics_orig, flush=True)

    # 3. Tampering with a locked manifest parameter must fail contentHash verification.
    tampered = json.loads(preset_files["arid"].read_text())
    tampered["surfaceGravity"] = 12.0
    tampered_path = tmp / "tampered.json"
    tampered_path.write_text(json.dumps(tampered))
    bad = subprocess.run(
        [outcrop, "--world-seed", str(tampered_path), "--lock-world-seed", str(tmp / "out.json")],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0 and "contentHash mismatch" in bad.stderr, bad.stderr

    # 4. Locking with an optional --outpost-manifest reference preserves it cleanly.
    outpost = tmp / "hero-outpost.json"
    outpost.write_text(
        json.dumps(
            {
                "version": 2,
                "world": json.loads(
                    subprocess.check_output(
                        [outcrop, "--world-seed", str(preset_files["arid"]), "--export-world-seed", str(tmp / "arid-raw.json")],
                        text=True,
                    )
                    or (tmp / "arid-raw.json").read_text()
                ),
                "stamps": [],
                "structures": [],
            }
        )
    )
    locked_with_outpost = tmp / "arid-outpost-lock.json"
    relocked_with_outpost = tmp / "arid-outpost-relock.json"
    subprocess.run(
        [
            outcrop,
            "--world-seed",
            str(preset_files["arid"]),
            "--outpost-manifest",
            str(outpost),
            "--lock-world-seed",
            str(locked_with_outpost),
        ],
        check=True,
    )
    doc_outpost = json.loads(locked_with_outpost.read_text())
    assert doc_outpost["outpostManifest"] == str(outpost)
    subprocess.run(
        [
            outcrop,
            "--world-seed",
            str(locked_with_outpost),
            "--lock-world-seed",
            str(relocked_with_outpost),
        ],
        check=True,
    )
    assert locked_with_outpost.read_bytes() == relocked_with_outpost.read_bytes()

    # 5. Measurably distinct physical & ecological properties across all 4 worlds.
    hero, arid, moon, storm = (
        results["canonical"],
        results["arid"],
        results["moon"],
        results["storm"],
    )

    # Gravity ordering: arid (16.5) > storm (10.6) > canonical (9.81) > moon (3.8)
    assert arid.gravity > storm.gravity > hero.gravity > moon.gravity

    # Ocean fraction: storm-archipelago highest, arid-super-earth lowest
    assert storm.ocean > hero.ocean > arid.ocean, (storm.ocean, hero.ocean, arid.ocean)
    assert len({round(m.elevation) for m in results.values()}) == 4
    assert len({m.fingerprint for m in results.values()}) == 4

    # Erosion & angle-of-repose scales reflect gravity/moisture/storm
    assert moon.repose_scale > hero.repose_scale > arid.repose_scale
    assert storm.erosion_scale > hero.erosion_scale > arid.erosion_scale

    # Genesis biome distribution & canopy density
    assert moon.rainforest > hero.rainforest > arid.rainforest
    assert arid.xeric > hero.xeric > moon.xeric
    assert moon.canopy > hero.canopy > arid.canopy
    assert moon.tree_height > hero.tree_height > arid.tree_height

    # Ocean wave phase speed scales with sqrt(g/k); storm swells highest on storm-archipelago
    assert arid.phase_speed > storm.phase_speed > hero.phase_speed > moon.phase_speed
    assert storm.swell > hero.swell > arid.swell

    # Cliff Runner flight physics (terminal dive & glide sink rate)
    assert arid.dive_speed > hero.dive_speed > moon.dive_speed, (
        arid.dive_speed,
        hero.dive_speed,
        moon.dive_speed,
    )
    assert arid.glide_sink > moon.glide_sink, (arid.glide_sink, moon.glide_sink)

    # Atmosphere scale height (high-altitude air density highest on tall-atmosphere moon)
    assert moon.high_air_density > hero.high_air_density > arid.high_air_density

    # Audio / weather wind & storm intensity baselines
    assert storm.wind_speed > hero.wind_speed
    assert storm.audio_ambient > hero.audio_ambient
    assert len({round(m.audio_ambient, 3) for m in results.values()}) == 4

print("ALL WORLDSEED S2 CHECKS PASSED")
