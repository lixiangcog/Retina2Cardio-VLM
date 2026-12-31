"""Unrestricted native Qwen3-VL sampling with a synthetic mask and frozen RetSAM."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
from retina2cardio.controller import train
from retina2cardio.evidence import sha_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "actor", "cfp_runtime"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    root = Path(a.work).resolve()
    root.mkdir(parents=True, exist_ok=False)
    image = Image.new("RGB", (720, 720))
    mask = Image.new("L", image.size)
    draw = ImageDraw.Draw(image)
    draw.ellipse((20, 20, 700, 700), fill=(160, 73, 31))
    for i in range(5):
        line = (150, 350, 300, 200 + i * 75, 560, 180 + i * 95)
        draw.line(line, fill=(90, 31, 15), width=5)
        ImageDraw.Draw(mask).line(line, fill=255, width=5)
    row = dict(split="train", target="retinal_vessels", task="TG")
    for key, im in (("image", image), ("mask", mask)):
        path = root / (key + ".png")
        im.save(path)
        row[key] = str(path)
        row[key + "_sha256"] = sha_file(path)
    manifest = root / "train.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    ck = train(
        dict(
            manifest=str(manifest),
            output=str(root / "run"),
            actor=a.actor,
            cfp_runtime=a.cfp_runtime,
            tool_profile="cfp_crop_recheck",
            groups=1,
            stop_iter=0,
            max_response=224,
            micro_batch=4,
            synthetic_fixture=True,
        )
    )
    print("Saved test-only adapter", ck)


if __name__ == "__main__":
    main()
