"""Recheck native decisions, controller artifacts, mask fractions and report citations."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .agent import FUNCTIONS, calls, catalogue, check_report, protected_images
from .evidence import decode, request_key, sha_file, source_key, validate_action
from .mask_store import checked


def read(path):
    return decode(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pixels(path, digest):
    with Image.open(checked(path, digest)) as image:
        return np.array(image.convert("L")) > 0


def recount(e):
    """Independently count foreground pixels within the saved analysis region."""
    for step in e["mask_steps"]:
        checked(step["path"], step["sha256"])
    value = None
    if e.get("mask_path"):
        mask = pixels(e["mask_path"], e["mask_sha256"])
        roi = pixels(e["roi_path"], e["roi_sha256"])
        require(mask.shape == roi.shape and roi.any(), "Invalid analysis grid")
        require(roi.sum() == e["roi_pixel_count"], "ROI count changed")
        if e["mask_steps"]:
            last = e["mask_steps"][-1]
            require(np.array_equal(mask, pixels(last["path"], last["sha256"])), "Wrong final mask")
        if e["status"] == "accepted" and e["technical_gate"] is None:
            require(e["execution_ok"] and e["mask_steps"], "No actual accepted mask history")
            n = np.count_nonzero(mask[roi])
            require(n == e["foreground_pixels"] and n > 0, "Incorrect foreground count")
            value = n / np.count_nonzero(roi)
    require(e["value"] == value, "Wrong or unsupported measurement")
    return value


def verify_case(folder, row, root, registry, mode):
    ep = read(folder / "episode.json")
    protected_images(row, root)
    require(
        ep["input_source_key"] == source_key(row) and ep["labels_loaded"] is False, "Wrong request"
    )
    allowed = {
        (f["function"]["name"], role)
        for f in catalogue(row, registry)
        for role in f["function"]["parameters"]["properties"]["view"]["enum"]
    }
    turns = ep["turns"]
    for idx, t in enumerate(turns, 1):
        require(
            t == read(folder / f"turn_{idx}.json") and not t["truncated"] and t["raw"].strip(),
            "Generation changed",
        )
        require(len(t["image_grid_thw"]) == len(row["views"]), "Missing visual inputs")
    stages = [t["stage"] for t in turns]
    require(stages[0] == "draft" and stages[1] == "decision", "Missing draft or decision")
    seen, feedback = [], []
    cursor = 1
    while turns[cursor]["stage"] == "decision":
        actions = calls(turns[cursor]["raw"])
        cursor += 1
        if not actions:
            break
        require(len(actions) == 1 and actions[0] in allowed, "Unregistered action")
        name, role = actions[0]
        target, metric, question = FUNCTIONS[name]
        i = len(seen) + 1
        request = read(folder / f"request_{i}.json")
        action = request["action"]
        validate_action(action, row, seen)
        require(
            request["row"] == row
            and action["action"] == "acquire"
            and (action["role"], action["target"], action["metric"], action["question"])
            == (role, target, metric, question)
            and action["roi"] == [0, 0, 1, 1],
            "Request differs from generated call",
        )
        e = ep["evidence"][i - 1]
        d = folder / f"E{i:02d}"
        receipt = checked(d / "measurement.json", e["tool_receipt_sha256"])
        require(
            receipt.resolve() == Path(e["measurement_receipt"]).resolve()
            and all(e[k] == v for k, v in read(receipt).items()),
            "Measurement receipt changed",
        )
        require(
            e["evidence_id"] == d.name
            and e["request"] == action
            and e["request_key"] == request_key(action)
            and e["source_sha256"] == action["source_sha256"]
            and e["role"] == role
            and e["metric"] == metric
            and e["target"] == target,
            "Evidence binding changed",
        )
        view = next(v for v in row["views"] if v["role"] == role)
        tool = registry["tools"][view["modality"] + ":" + target]
        qc = tool["source_qc"][view["sha256"]]
        review = read(checked(qc["receipt"], qc["receipt_sha256"]))
        require(
            any(
                x["source_sha256"] == view["sha256"]
                and x["target"] == target
                and x["eligible"] is True
                for x in review["reviews"]
            ),
            "Missing source approval",
        )
        prom = read(Path(tool["promotion_receipt"]))
        checked(prom["public_validation_receipt"], prom["public_validation_sha256"])
        checked(
            Path(tool["policy_checkpoint"]) / "adapter_model.safetensors", prom["adapter_sha256"]
        )
        require(
            prom["passed"] is True
            and prom["cad_test_used"] is False
            and prom["target"] == target
            and prom["adapter_sha256"] == e["tool"]["agent_adapter_sha256"],
            "Wrong specialist checkpoint",
        )
        if mode == "live":
            require(
                dict(read(d / "tool_return.json"), evidence_id=d.name) == e
                and not e["tool"].get("cached_segmentation"),
                "No live return",
            )
            path = checked(d / "controller_actions.json", e["actions_receipt_sha256"])
            require(json.loads(path.read_text()), "No controller trace")
        else:
            record = tool["returned_masks"][view["sha256"]]
            old = read(checked(record["tool_return_path"], record["tool_return_sha256"]))
            checked(old["actions_receipt_path"], old["actions_receipt_sha256"])
            require(
                e["tool"]["cached_segmentation"]
                and e["tool"]["source_receipt_sha256"] == record["tool_return_sha256"]
                and all(
                    old.get(k) == e.get(k)
                    for k in ("mask_sha256", "roi_sha256", "source_sha256", "target", "status")
                ),
                "Wrong cached return",
            )
        value = recount(e)
        item = dict(citation=f"[{d.name}]", view=role, measurement=name, status="inconclusive")
        if value is not None:
            item.update(status="accepted", percentage=f"{value * 100:.2f}%")
        feedback.append(item)
        seen.append(e)
    require(ep["evidence"] == seen and ep["feedback"] == feedback, "Incorrect feedback")
    require(stages[cursor:] in (["report"], ["report", "revision"]), "Invalid generation sequence")
    first = check_report(turns[cursor]["raw"], feedback)
    require(
        ep["initial_errors"] == first and bool(first) == (stages[-1] == "revision"),
        "Revision record changed",
    )
    require(
        ep["report"] == turns[-1]["raw"] and ep["errors"] == check_report(ep["report"], feedback),
        "Report changed",
    )
    require(not ep["errors"], "Unresolved evidence errors")
    require(
        ep["autonomous_calls"] == len(seen)
        and ep["accepted"] == sum(e["status"] == "accepted" for e in feedback),
        "Wrong totals",
    )
    return {k: ep[k] for k in ("autonomous_calls", "accepted", "errors")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--requests", nargs="+", type=Path, required=True)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True)
    args = p.parse_args()
    meta = read(args.output / "run.json")
    require(
        meta["mode"] in ("live", "stored")
        and meta["registry_sha256"] == sha_file(args.registry)
        and meta["input_sha256"] == [sha_file(path) for path in args.requests],
        "Run inputs changed",
    )
    results = [
        verify_case(
            args.output / str(i), read(req), args.image_root, read(args.registry), meta["mode"]
        )
        for i, req in enumerate(args.requests, 1)
    ]
    require(read(args.output / "summary.json") == dict(results=results, **meta), "Summary changed")
    print(
        meta["mode"],
        "verified",
        len(results),
        "episodes",
        sum(r["autonomous_calls"] for r in results),
        "calls",
        sum(r["accepted"] for r in results),
        "accepted",
    )


if __name__ == "__main__":
    main()
