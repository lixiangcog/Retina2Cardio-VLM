"""Reopen completed artifacts, check the evidence chain and recompute held-out metrics."""

import argparse
import json
from pathlib import Path
import tempfile

from .cohort import cohort, eligible, index, records
from .report_rewards import Supervision, FindingReview, report_reward
from .evaluate import evaluate_episodes
from .evidence import bind_action, decode, sha_file, source_key, validate_action, validate_report


def verify_episode(row, ep):
    if ep["input_source_key"] != source_key(row) or ep["labels_loaded"] is not False:
        raise ValueError("Prediction/source mismatch")
    turns = ep["turns"]
    if not turns or turns[0]["stage"] != "draft" or turns[-1]["stage"] != "report":
        raise ValueError("Incomplete trajectory")
    seen = []
    for turn in turns:
        if turn["state"]["evidence"] != seen:
            raise ValueError("Missing or future evidence")
        if turn["stage"] != "plan" or turn.get("error"):
            continue
        action = bind_action(decode(turn["raw"]), row)
        validate_action(action, row, seen, turn["state"]["max_calls"])
        if action["action"] == "finish":
            continue
        e = ep["evidence"][len(seen)]
        receipt = Path(e["measurement_receipt"])
        if e["request"] != action or sha_file(receipt) != e["tool_receipt_sha256"]:
            raise ValueError("Source or measurement changed")
        if any(e[k] != v for k, v in decode(receipt.read_text()).items()):
            raise ValueError("Stored evidence differs from actual measurement")
        for key in ("mask", "roi"):
            if e.get(key + "_path") and sha_file(e[key + "_path"]) != e[key + "_sha256"]:
                raise ValueError("Measurement mask or valid field changed")
        for step in e["mask_steps"]:
            if sha_file(step["path"]) != step["sha256"]:
                raise ValueError("Historical mask changed")
        if (
            e.get("actions_receipt_sha256")
            and sha_file(receipt.parent / "controller_actions.json") != e["actions_receipt_sha256"]
        ):
            raise ValueError("Controller trace changed")
        seen.append(e)
    if ep["evidence"] != seen:
        raise ValueError("Extra measurements outside the trajectory")
    if ep["report_qc"]:
        if (
            decode(turns[-1]["raw"]) != ep["report"]
            or validate_report(ep["report"], seen) != ep["report_qc"]
        ):
            raise ValueError("Final report changed")


def verify(run):
    def read(file):
        return decode((run / file).read_text())

    meta = read("run.json")
    cfg = meta["config"]
    splits = cohort(cfg["image_root"], records(cfg["images"]))
    if read("split.json") != {
        s: {k: source_key(r) for k, r in part.items()} for s, part in splits.items()
    }:
        raise ValueError("Participant partition changed")
    align = read("alignment_update.json")
    reference = read("reference.json")
    if (
        not align["patch_embedding_changed"]
        or align["steps"] < cfg["align_epochs"]
        or not align["final_gradient_norm"] > 0
        or reference["tensors"] < 1
        or not reference["unchanged"]
    ):
        raise ValueError("Alignment update or frozen reference not confirmed")
    features = read("descriptors/features.json")
    expected = {
        v["sha256"]
        for row in splits["train"].values()
        for v in row["views"]
        if v["modality"] == "OCTA"
    }
    if (
        len(features["images"]) != len(expected)
        or {r["sha256"] for r in features["images"]} != expected
    ):
        raise ValueError("OCTA training feature set changed")
    for r in features["images"]:
        prefix = Path("descriptors") / r["sha256"]
        values = dict(zip(features["order"], r["values"], strict=True))
        for i, (metric, value) in enumerate(values.items()):
            if metric == "faz_area_mm2":
                if value is None:
                    continue
                actual = read(prefix / "faz" / "measurement.json")
                measured = actual["faz_area_mm2"]
            else:
                actual = read(prefix / ("vessels" if i == 0 else metric) / "measurement.json")
                measured = actual["value"]
                if actual["metric"] != metric:
                    raise ValueError("Descriptor order changed")
            if (
                actual["source_sha256"] != r["sha256"]
                or measured != value
                or sha_file(actual["mask_path"]) != actual["mask_sha256"]
                or sha_file(actual["roi_path"]) != actual["roi_sha256"]
            ):
                raise ValueError("Training feature or mask changed")
    hashes = read("checkpoints.json")
    if (
        any(sha_file(run / name) != h for name, h in hashes.items())
        or hashes["sft/retinal_bridge.pt"] != hashes["final/retinal_bridge.pt"]
        or hashes["sft/adapter_model.safetensors"] == hashes["final/adapter_model.safetensors"]
    ):
        raise ValueError("Invalid checkpoint lineage")
    sft = json.loads((run / "sft_updates.json").read_text())
    if len(sft) != len(splits["train"]) * cfg["sft_epochs"] or not all(
        r["gradient_norm"] > 0 and r["changed_parameter_tensors"] > 0 for r in sft
    ):
        raise ValueError("Missing supervised updates")
    changed = valid = sampled = 0
    specs = index(records(cfg["supervision"]))
    registry = decode(Path(cfg["registry"]).read_text())
    keys = frozenset(source_key(r) for r in splits["train"].values())
    for i, (participant, row) in enumerate(splits["train"].items()):
        spec = specs[participant]
        target = Supervision(
            spec["input_source_key"],
            spec["split"],
            spec["label"],
            spec.get("reference", ""),
            tuple(spec.get("questions", [])),
        )
        tools = eligible(row, registry)
        teacher = read(f"teachers/{i}/episode.json")
        verify_episode(row, teacher)
        if not teacher["report_qc"]:
            raise ValueError("Invalid teacher episode")
        for epoch in range(cfg["grpo_epochs"]):
            folder = Path(f"groups/group_{epoch}_{i}")
            r = read(folder / "update.json")
            if (
                len(r["rewards"]) != 8
                or r["objective"] != cfg["objective"]
                or len(r["reward_details"]) != 8
            ):
                raise ValueError("Bad group receipt")
            reviews = [None] * 8
            weights = {}
            if cfg["objective"] == "s5":
                reviews = [
                    FindingReview(**x) if x else None
                    for x in json.loads((run / folder / "reviews.json").read_text())
                ]
                weights = {k: cfg[k] for k in ("success_weight", "diversity_weight")}
            for j, d in enumerate(r["reward_details"]):
                ep = read(folder / f"rollout_{j}/episode.json")
                verify_episode(row, ep)
                computed = report_reward(
                    ep,
                    row,
                    target,
                    keys,
                    objective=cfg["objective"],
                    tools=tools,
                    review=reviews[j],
                    **weights,
                )
                if (
                    computed != d
                    or d["total"] != r["rewards"][j]
                    or (d["valid"] and not ep["report_qc"])
                ):
                    raise ValueError("Rollout/reward mismatch")
                valid += int(d["valid"])
                sampled += 1
            if r["changed_parameter_tensors"] > 0:
                if not r["gradient_norm"] > 0 or len(set(r["rewards"])) < 2:
                    raise ValueError("Unsubstantiated optimizer update")
                changed += 1
    predictions = {}
    for i, (key, row) in enumerate(splits["test"].items()):
        ep = read(f"predictions/{i}/episode.json")
        verify_episode(row, ep)
        predictions[key] = ep
    with tempfile.TemporaryDirectory() as tmp:
        recalculated = evaluate_episodes(
            splits["test"],
            predictions,
            index(records(cfg["test_labels"])),
            cfg["threshold"],
            Path(tmp),
            synthetic=meta["synthetic_fixture"],
        )
        if recalculated != read("metrics.json") or sha_file(
            Path(tmp) / "predictions.csv"
        ) != sha_file(run / "predictions.csv"):
            raise ValueError("Evaluation differs from saved predictions")
    done = read("complete.json")
    if (
        changed == 0
        or changed != done["grpo_steps"]
        or len(sft) != done["sft_steps"]
        or len(predictions) != done["held_out"]
        or meta["synthetic_fixture"] != done["synthetic_fixture"]
    ):
        raise ValueError("Run summary mismatch")
    return dict(done, valid_rollouts=valid, total_rollouts=sampled, metrics_recomputed=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    print(json.dumps(verify(p.parse_args().run)))


if __name__ == "__main__":
    main()
