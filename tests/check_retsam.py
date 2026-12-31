"""Optional frozen RetSAM import, weight and forward test on a synthetic phantom."""

import argparse
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from retina2cardio.evidence import sha_file
from retina2cardio.segmentation.cfp_specialist import CFPAuthorSpecialist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runtime")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "phantom.png"
        img = Image.new("RGB", (720, 720))
        draw = ImageDraw.Draw(img)
        draw.ellipse((20, 20, 700, 700), fill=(160, 73, 31))
        for i in range(5):
            draw.line((150, 350, 300, 200 + i * 75, 560, 180 + i * 95), fill=(90, 31, 15), width=5)
        img.save(path)
        model = CFPAuthorSpecialist(args.runtime)
        candidate, status = model.candidate(
            dict(image_path=str(path), modality="CFP", source_sha256=sha_file(path))
        )
        if candidate is not None:
            assert candidate["mask"].shape == (720, 720)
        print("RetSAM forward complete (synthetic)", status)


if __name__ == "__main__":
    main()
