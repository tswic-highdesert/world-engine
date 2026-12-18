#!/usr/bin/env python3
"""Capture migration, trophic activity and the natural globe from fixed cameras."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageStat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/outcrop"))
    parser.add_argument("--output", type=Path, default=Path("out/fauna-proof"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shots = [(f"orbit-fauna-{s}", "planet", s, "fauna")
             for s in ("spring", "summer", "autumn", "winter")]
    shots += [(f"orbit-trophic-{s}", "planet", s, "trophic")
              for s in ("summer", "winter")]
    shots += [(f"regional-migration-{s}", "planet-migration", s, "fauna")
              for s in ("summer", "winter")]
    shots += [("orbit-natural-summer", "planet", "summer", "none"),
              ("surface-natural-summer", "planet-season-woodland", "summer", "none")]
    for name, camera, season, overlay in shots:
        print(name, flush=True)
        env = {**os.environ, "OUTCROP_STRICT_SHADER_LOG": "1"}
        env.pop("OUTCROP_BIOSPHERE_VIEW", None)
        with TemporaryDirectory(dir=args.output) as capture:
            command = [str(args.binary), "--shot", camera, "--season", season,
                       "--width", "1920", "--height", "1080",
                       "--frames", "1", "--capture", capture]
            subprocess.run([*command, "--overlay", overlay], check=True, env=env)
            frame = Path(capture) / "frame_00000.png"
            with Image.open(frame) as image:
                if image.size != (1920, 1080):
                    raise RuntimeError(f"Unexpected capture size {image.size}")
                image.verify()
            output = args.output / f"{name}.png"
            frame.replace(output)
            if name == "orbit-natural-summer":
                subprocess.run(command, check=True, env=env)
                with Image.open(output) as natural, Image.open(frame) as default:
                    difference = ImageChops.difference(natural.convert("RGB"),
                                                       default.convert("RGB"))
                    # Repeated natural captures on the GPU differ by up to
                    # two quantization levels in a few star and cloud pixels.
                    peak = max(high for _, high in difference.getextrema())
                    mean = max(ImageStat.Stat(difference).mean)
                    print(f"Natural control RGB difference: peak {peak}, mean {mean:.6f}")
                    if peak > 2 or mean > .001:
                        raise RuntimeError("Overlay off differs from default orbit")


if __name__ == "__main__":
    main()
