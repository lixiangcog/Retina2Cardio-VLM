"""Validate a visual controller on a disjoint public mask set using source-only actions."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from .cohort import records
from .controller import inputs
from .evidence import decode, dump, sha_file
from .segmentation.episode import run_steps
from .segmentation.runtime import NativeActor, PROMPT_CONTRACT, create_tool
from .segmentation.target_rewards import geometry_quality


def validate(checkpoint, manifest, output, min_acceptance, min_quality):
    run = decode((checkpoint.parent / "run.json").read_text())
    update = decode((checkpoint / "update_receipt.json").read_text())
    cfg = run["args"]
    digest = sha_file(checkpoint / "adapter_model.safetensors")
    if (
        cfg.get("synthetic_fixture")
        or update["changed_parameter_tensors"] <= 0
        or update["adapter_sha256"] != digest
        or run["prompt_contract"] != PROMPT_CONTRACT
    ):
        raise ValueError("Expected a trained, unmodified controller")
    rows = records(manifest)
    sources = {r["image_sha256"] for r in rows}
    if (
        not rows
        or any(r["split"] != "public_validation" or r["task"] != "episode" for r in rows)
        or len(sources) != len(rows)
        or sources.intersection(run["train_sources"])
        or not 0 < min_acceptance <= 1
        or not 0 < min_quality <= 1
    ):
        raise ValueError(
            "Require a separate public validation partition and prespecified thresholds"
        )
    output.mkdir(parents=True, exist_ok=False)
    dump(
        output / "protocol.json",
        dict(
            min_acceptance=min_acceptance,
            min_quality=min_quality,
            manifest_sha256=sha_file(manifest),
            adapter_sha256=digest,
        ),
    )
    tool = create_tool(SimpleNamespace(**cfg), output / "cache")
    if run["mask_tool"] != tool.provenance:
        raise ValueError("Frozen specialist mismatch")
    actor = NativeActor(cfg["actor"], adapter=str(checkpoint))
    target = tool.provenance["segmentation_target"]
    scores = []
    for row in rows:
        record, image, gold = inputs(row, tool)
        mask, actions, status = run_steps(actor, tool, record, image)
        quality = geometry_quality(mask, gold, target) if status == "accepted" else None
        scores.append(
            dict(
                image_sha256=record["image_sha256"],
                status=status,
                steps=len(actions),
                quality=quality["quality"] if quality else 0.0,
            )
        )
    accepted = sum(s["status"] == "accepted" for s in scores) / len(scores)
    mean = sum(s["quality"] for s in scores) / len(scores)
    passed = accepted >= min_acceptance and mean >= min_quality
    report = output / "validation.json"
    dump(
        report,
        dict(
            scores=scores,
            acceptance=accepted,
            mean_quality=mean,
            passed=passed,
            target=target,
            adapter_sha256=digest,
            protocol_sha256=sha_file(output / "protocol.json"),
        ),
    )
    dump(
        output / "promotion.json",
        dict(
            passed=passed,
            cad_test_used=False,
            target=target,
            adapter_sha256=digest,
            public_validation_receipt=str(report.resolve()),
            public_validation_sha256=sha_file(report),
        ),
    )
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--min-acceptance", type=float, required=True)
    p.add_argument("--min-quality", type=float, required=True)
    if not validate(**vars(p.parse_args())):
        raise SystemExit("Public validation criteria unmet")


if __name__ == "__main__":
    main()
