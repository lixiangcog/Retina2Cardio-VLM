"""Recompute measurements from previously executed, verified controller masks."""

from pathlib import Path
import numpy as np
from PIL import Image
from .evidence import decode, measure, sha_file, validate_action


def checked(path, digest):
    if sha_file(path) != digest:
        raise ValueError("Artifact hash mismatch")
    return Path(path)


def stored(registry, root, row, action, path):
    validate_action(action, row, [])
    view = next(v for v in row["views"] if v["role"] == action["role"])
    src = (root / view["path"]).resolve()
    if not src.is_relative_to(root.resolve()):
        raise ValueError("Source outside image root")
    h = view["sha256"]
    checked(src, h)
    target = action["target"]
    tool = registry["tools"][view["modality"] + ":" + target]
    qc = tool["source_qc"][h]
    review = decode(checked(qc["receipt"], qc["receipt_sha256"]).read_text())
    if not qc["eligible"] or not any(
        x["source_sha256"] == h and x["target"] == target and x["eligible"] is True
        for x in review["reviews"]
    ):
        raise ValueError("Source or target missing QC")
    prom = decode(Path(tool["promotion_receipt"]).read_text())
    if prom["passed"] is not True or prom["cad_test_used"] is not False or prom["target"] != target:
        raise ValueError("Unverified target adapter")
    checked(prom["public_validation_receipt"], prom["public_validation_sha256"])
    ck = Path(tool["policy_checkpoint"])
    checked(ck / "adapter_model.safetensors", prom["adapter_sha256"])
    rec = tool["returned_masks"][h]
    old = decode(checked(rec["tool_return_path"], rec["tool_return_sha256"]).read_text())
    actual = decode(checked(old["measurement_receipt"], old["tool_receipt_sha256"]).read_text())
    if (
        old["source_sha256"] != h
        or old["role"] != view["role"]
        or old["target"] != target
        or old["tool"]["agent_adapter_sha256"] != prom["adapter_sha256"]
        or any(old.get(k) != v for k, v in actual.items())
        or old["request"]["roi"] != [0, 0, 1, 1]
    ):
        raise ValueError("Source, controller, field or target differs")
    checked(old["actions_receipt_path"], old["actions_receipt_sha256"])

    def pixels(file, digest):
        with Image.open(checked(file, digest)) as image:
            return np.asarray(image.convert("L")) > 0

    mask = pixels(old["mask_path"], old["mask_sha256"]) if old.get("mask_path") else None
    trace = [pixels(t["path"], t["sha256"]) for t in old["mask_steps"]]
    field = pixels(old["roi_path"], old["roi_sha256"]) if old.get("roi_path") else None
    provenance = dict(
        old["tool"],
        cached_segmentation=True,
        actual_low_level_rerun=False,
        source_receipt_sha256=rec["tool_return_sha256"],
        actions_sha256=old["actions_receipt_sha256"],
    )
    e = measure(action, mask, old["status"], trace, provenance, path, valid_field=field)
    if old["metric"] == action["metric"] and e["value"] != old["value"]:
        raise ValueError("New mask calculation differs from original")
    return e
