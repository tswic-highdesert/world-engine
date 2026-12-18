#!/usr/bin/env python3
"""Capture the same northern woodland and orbital cameras through the year."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/outcrop"))
    parser.add_argument("--output", type=Path, default=Path("out/seasons-proof"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shots = [(f"orbit-{s}", "planet", s, "none")
             for s in ("spring", "summer", "autumn", "winter")]
    shots += [(f"surface-{s}", "planet-season-woodland", s, "none")
              for s in ("summer", "autumn", "winter")]
    shots += [(f"overlay-{mode}", "planet", "spring", mode)
              for mode in ("temp", "moisture", "biomass")]
    shots += [("alpine-southern-winter", "planet-mountains", "summer", "none"),
              ("jungle-winter", "planet-jungle", "winter", "none"),
              ("woodland-30cm", "planet-season-floor", "autumn", "none"),
              ("orbit-3000km", "planet-season-far", "winter", "temp")]
    for name, camera, season, overlay in shots:
        print(name, flush=True)
        env = {**os.environ, "OUTCROP_STRICT_SHADER_LOG": "1"}
        env.pop("OUTCROP_BIOSPHERE_VIEW", None)
        if camera == "planet-jungle":
            env["OUTCROP_BIOSPHERE_VIEW"] = "jungle-canopy"
        with TemporaryDirectory(dir=args.output) as capture:
            subprocess.run([str(args.binary), "--shot", camera, "--season", season,
                            "--overlay", overlay, "--width", "1920", "--height", "1080",
                            "--frames", "1", "--capture", capture], check=True,
                           env=env)
            frame = Path(capture) / "frame_00000.png"
            with Image.open(frame) as image:
                if image.size != (1920, 1080):
                    raise RuntimeError(f"Unexpected capture size {image.size}")
                image.verify()
            frame.replace(args.output / f"{name}.png")


if __name__ == "__main__":
    main()
