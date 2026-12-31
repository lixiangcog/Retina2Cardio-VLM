"""Source-bound OCTA vessel masks and optional OCTA-graph-extraction FAZ analysis."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..evidence import measure, sha_file
from .region_evidence import region_gate


def graph_faz(vessels, segment):
    """Scale the graph tool's border search to the original square scan grid."""
    if (
        vessels.ndim != 2
        or vessels.dtype != bool
        or vessels.shape[0] != vessels.shape[1]
        or len(vessels) < 64
        or not vessels.any()
        or vessels.all()
    ):
        raise ValueError("Expected a nondegenerate square vessel mask")
    for width in (600, 500, 400, 300, 200, 100):
        border = round(width * len(vessels) / 1216)
        if 2 * (border + 1) >= len(vessels):
            continue
        mask = np.asarray(segment(vessels.astype(np.uint8) * 255, border)) > 0
        if mask.shape != vessels.shape:
            raise ValueError("Graph tool changed source geometry")
        if (
            region_gate(mask) is None
            and not mask[[border + 1, -border - 1], :].any()
            and not mask[:, [border + 1, -border - 1]].any()
        ):
            return mask, border
    return None, None


def from_vessel_export(action, review, source, output, profile):
    """Use a verified same-grid export. This route does not run a mask controller."""
    if action["role"] not in ("DCP", "SCP", "RPCP") or review["source_sha256"] != sha_file(source):
        raise ValueError("Export requires a verified OCTA layer and source")
    if review["source_sha256"] != action["source_sha256"] or review["target"] != action["target"]:
        raise ValueError("Review differs from request")
    entry = review["vessel_export"]
    path = Path(entry["path"])
    if (
        not review["eligible"]
        or entry["source_sha256"] != action["source_sha256"]
        or entry["role"] != action["role"]
        or entry["sha256"] != sha_file(path)
        or not entry["model"]
        or entry["kind"] != "prediction"
    ):
        raise ValueError("Expected a verified same-source vessel prediction")
    with Image.open(path) as im, Image.open(source) as src:
        if im.size != src.size or im.mode not in ("1", "L"):
            raise ValueError("Expected a full source-grid grayscale mask")
        pixels = np.asarray(im)
        if not np.isin(pixels, [0, 1, 255]).all():
            raise ValueError("Expected a binary mask")
        mask = pixels > 0
    provenance = dict(
        profile=profile, model=entry["model"], vessel_sha256=entry["sha256"], controller_used=False
    )
    if profile == "octa_graph_faz":
        if action["role"] == "RPCP" or action["target"] != "faz":
            raise ValueError("FAZ analysis requires SCP or DCP")
        import faz_segmentation

        provenance["graph_sha256"] = sha_file(faz_segmentation.__file__)
        mask, border = graph_faz(mask, faz_segmentation.get_faz_mask)
        provenance["border"] = border
    elif profile != "octa_vessel_export" or action["target"] != "retinal_vessels":
        raise ValueError("Invalid export target")
    if mask is None:
        return measure(action, None, "no_valid_graph_region", [], provenance, output)
    field = None
    if review.get("valid_field_path"):
        field_file = review["valid_field_path"]
        if sha_file(field_file) != review["valid_field_sha256"]:
            raise ValueError("Field-of-view mask changed")
        with Image.open(field_file) as im:
            field = np.asarray(im.convert("L")) > 0
    scan = review.get("scan_mm") if review.get("full_scan_verified") is True else None
    return measure(action, mask, "accepted", [mask], provenance, output, scan_mm=scan, valid_field=field)
