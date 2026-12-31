"""Private participant manifest, source-bound teacher replay and train-only descriptors."""

import hashlib
import json
from pathlib import Path

from PIL import Image
import numpy as np

from .evidence import validate_action, decode, dump, measure, run_episode, source_key
from .request import build_request

METRICS = (
    "predicted_vessel_area_fraction",
    "vessel_dt_median_px",
    "skeleton_over_diagonal",
)


def records(file):
    with Path(file).open(encoding="utf-8") as stream:
        return [decode(line) for line in stream if line.strip()]


def index(rows):
    result = {}
    for row in rows:
        key = row["participant_id"]
        if not isinstance(key, str) or not key.strip() or key != key.strip() or key in result:
            raise ValueError("Use one unique nonempty participant_id per person")
        result[key] = row
    return result


def cohort(root, rows, *, external=False, seen=None):
    """One eye per participant. No labels or free text in the imaging manifest."""
    splits = {"test": {}} if external else {"train": {}, "test": {}}
    if seen is None:
        seen = set()
    for key, item in index(rows).items():
        if (
            set(item) != {"participant_id", "eye", "split", "paths"}
            or item["eye"] not in ("L", "R")
            or item["split"] not in splits
        ):
            raise ValueError("Require explicit eye, split and role paths only")
        row = build_request(root, item["paths"])
        for view in row["views"]:
            with Image.open(Path(root) / view["path"]) as im:
                pixels = hashlib.sha256(
                    str(im.size).encode() + im.convert("RGB").tobytes()
                ).digest()
            if pixels in seen:
                raise ValueError("Duplicate decoded image across views or participants")
            seen.add(pixels)
        splits[item["split"]][key] = row
    if not all(splits.values()):
        raise ValueError("Missing required cohort partition")
    return splits


def eligible(row, registry):
    return {
        (v["role"], key.split(":")[1])
        for key, entry in registry["tools"].items()
        for v in row["views"]
        if key.startswith(v["modality"] + ":")
        and entry.get("source_qc", {}).get(v["sha256"], {}).get("eligible") is True
    }


def question(view, metric=METRICS[0], target="retinal_vessels"):
    return dict(
        action="acquire",
        role=view["role"],
        source_sha256=view["sha256"],
        observation_id="v1",
        question="Measure " + metric + "?",
        target=target,
        metric=metric,
        roi=[0, 0, 1, 1],
    )


def descriptors(train, backend, output):
    """Derive three vessel features on the same prediction, plus calibrated FAZ if available."""
    rows = []
    for row in train.values():
        tools = eligible(row, backend.registry)
        for view in row["views"]:
            role = view["role"]
            if view["modality"] != "OCTA":
                continue
            folder = output / view["sha256"]
            a = question(view)
            e = backend(row, a, folder / "vessels")
            if e["value"] is None or e["status"] != "accepted":
                raise ValueError("Training OCTA requires an accepted vessel prediction")
            with Image.open(e["mask_path"]) as im, Image.open(e["roi_path"]) as region:
                mask, field = np.asarray(im) > 0, np.asarray(region) > 0
            values = [e["value"]]
            for metric in METRICS[1:]:
                m = measure(
                    dict(a, metric=metric),
                    mask,
                    "accepted",
                    [mask],
                    dict(source_receipt_sha256=e["tool_receipt_sha256"]),
                    folder / metric,
                    valid_field=field,
                )
                values.append(m["value"])
            area = None
            if role in ("SCP", "DCP") and (role, "faz") in tools:
                f = backend(
                    row,
                    question(view, "predicted_faz_area_fraction", "faz"),
                    folder / "faz",
                )
                if f["status"] == "accepted":
                    area = f.get("faz_area_mm2")
            rows.append(dict(view, split="train", values=values + [area]))
    if not rows:
        raise ValueError("No training OCTA images for alignment")
    names = list(METRICS) + ["faz_area_mm2"]
    if all(r["values"][-1] is None for r in rows):
        names.pop()
        for r in rows:
            r["values"].pop()
    dump(output / "features.json", dict(order=names, images=rows))
    return rows


def replay(row, spec, backend, output, budget, synthetic=False):
    """Replay all and only approved teacher turns against current tools."""
    if (
        spec.get("input_source_key") != source_key(row)
        or (spec.get("synthetic_fixture", False) is not synthetic)
        or (not synthetic and spec.get("reviewed") is not True)
    ):
        raise ValueError("Missing source-bound reviewed supervision")
    actions = list(spec["actions"])

    def teacher(stage, request, state):
        if stage == "draft":
            return spec["draft"]
        if stage == "plan":
            if not actions:
                raise ValueError("Missing teacher decision before budget exhaustion")
            action = actions.pop(0)
            validate_action(action, request, state["evidence"], budget)
            return json.dumps({k: v for k, v in action.items() if k != "source_sha256"})
        if actions:
            raise ValueError("Unused teacher actions")
        return json.dumps(spec["report"], ensure_ascii=False)

    teacher.synthetic_fixture = synthetic
    ep = run_episode(
        row,
        teacher,
        backend,
        output,
        max_calls=budget,
        tools=eligible(row, backend.registry),
    )
    if not ep["report_qc"] or ep["report_error"]:
        raise ValueError("Teacher replay failed. Inspect episode.json")
    return dict(split="train", request=row, episode=ep)
