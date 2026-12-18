#!/usr/bin/env python3
"""Capture the Brackwater sculpt studies and the unedited control cameras."""
import argparse
import os
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


STAGES = ("before", "during", "after")
LABELS = {
    "breach": ("Bank intact", "Channel opened", "Basin filling"),
    "dam": ("Dam intact", "Breach opened", "Flood downstream"),
    "pit": ("Undisturbed bank", "Groundwater seeping in", "Water table reached"),
}


def sheet(root, study):
    # Keep the full width of the shore in each row. All three crops have
    # identical framing, so the advance of the wet front is directly visible.
    page = Image.new("RGB", (1920, 1080))
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=25)
    for i, (stage, label) in enumerate(zip(STAGES, LABELS[study])):
        frame = root / f"planet-voxel-{study}-{stage}" / "frame_00000.png"
        with Image.open(frame) as im:
            panel = im.crop((0, 295, 1920, 653))
        y = i * 360
        page.paste(panel, (0, y))
        draw.text((25, y + 16), label, font=font, fill="white", stroke_width=2, stroke_fill="#202526")
    page.save(root / f"{study}-before-during-after.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/world/outcrop"))
    parser.add_argument("--output", type=Path, default=Path("out/voxel-destruction-proof"))
    args = parser.parse_args()
    shots = ["planet-voxel-tunnel", "planet", "planet-jungle"]
    shots.extend(f"planet-voxel-{study}-{stage}" for study in LABELS
                 for stage in STAGES)
    for shot in shots:
        print(shot, flush=True)
        directory = args.output / shot
        subprocess.run([str(args.binary), "--shot", shot, "--width", "1920", "--height", "1080",
                        "--capture", str(directory)], check=True,
                       env={**os.environ, "OUTCROP_VOXEL_STATS": "1"})
    for study in LABELS:
        sheet(args.output, study)


if __name__ == "__main__":
    main()
