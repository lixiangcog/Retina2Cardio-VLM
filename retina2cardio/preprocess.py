"""Optional raw-view corrections. Keep source pixels unchanged for specialists."""

from PIL import Image
import numpy as np


def correct(image, role, settings):
    import cv2

    k, threshold = settings["median"], settings["reflection"]
    if k not in (3, 5) or not 0 < threshold <= 255 or settings["clip"] <= 0:
        raise ValueError("Invalid preprocessing configuration")
    x = cv2.medianBlur(np.asarray(image.convert("RGB")), k)
    if role == "CFP":
        reflection = (x.min(axis=2) >= threshold).astype(np.uint8)
        if reflection.all():
            raise ValueError("No background pixels for inpainting")
        x = cv2.inpaint(x, reflection, 3, cv2.INPAINT_TELEA)
        means = x.mean(axis=(0, 1))
        if not means.all():
            raise ValueError("Missing CFP color channel")
        x = np.clip(x * (means.mean() / means), 0, 255).astype(np.uint8)
        x[:, :, 1] = cv2.createCLAHE(clipLimit=float(settings["clip"]), tileGridSize=(8, 8)).apply(
            x[:, :, 1]
        )
    else:
        x = cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX)
    return Image.fromarray(x)
