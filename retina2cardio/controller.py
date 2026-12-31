"""Train a target-specific visual controller with independent annotated mask data."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from .cohort import records
from .evidence import decode, dump, sha_file
from .segmentation.rewards import SIZE, TARGET_MODES, dynamic_select, score
from .segmentation.runtime import (
    PROMPT_CONTRACT,
    NativeActor,
    bind_image,
    corrupt,
    create_tool,
)
from .training import segmentation_grpo_step

QUERIES = {
    "retinal_vessels": "all visible retinal blood vessels",
    "optic_disc": "the optic disc",
    "faz": "the foveal avascular zone (FAZ)",
}


def inputs(row, tool):
    if (
        set(row) != {"image", "image_sha256", "mask", "mask_sha256", "target", "split", "task"}
        or row["target"] != tool.provenance["segmentation_target"]
        or any(sha_file(row[k]) != row[k + "_sha256"] for k in ("image", "mask"))
    ):
        raise ValueError("Require matched source, independently annotated mask and target")
    with Image.open(row["image"]) as im, Image.open(row["mask"]) as m:
        if (
            im.size != m.size
            or m.mode not in ("1", "L")
            or not np.isin(np.asarray(m), [0, 1, 255]).all()
        ):
            raise ValueError("Require native-grid binary annotation")
        image = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        gold = np.asarray(m.resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
    record = dict(
        image=row["image"],
        image_sha256=row["image_sha256"],
        modality=tool.provenance["modality"],
        segmentation_target=row["target"],
        query=QUERIES[row["target"]],
    )
    return record, image, gold


def collect(row, actor, tool, rng, iteration, stop_iter):
    record, image, gold = inputs(row, tool)
    task = row["task"]
    if task not in ("TG", "MC", "AUX"):
        raise ValueError("Unknown controller task")
    mode = next(k for k, v in TARGET_MODES.items() if v == row["target"])
    current = None
    if task == "AUX":
        current = corrupt(gold, rng)
    else:
        bind_image(tool, record, image)
        if task == "MC":
            current = tool.prepare_mc(gold)
    prompt = actor.inputs(image, task, record["query"], current)
    responses, sampling = dynamic_select(
        lambda n: actor.sample(prompt, n), task, iteration, stop_iter=stop_iter
    )
    # Training callbacks start each candidate from the same initial mask/logits.
    details = [
        score(item["text"], task, gold, mode, current=current, sam=tool)
        if not item["truncated"]
        else {"total": 0.0, "truncated": True}
        for item in responses
    ]
    log = dict(
        source=row["image_sha256"],
        task=task,
        sampling=sampling,
        responses=[
            dict(text=r["text"], ids=r["ids"].tolist(), reward=d)
            for r, d in zip(responses, details)
        ],
    )
    return dict(inputs=prompt, responses=responses, rewards=[d["total"] for d in details]), log


def train(cfg):
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=False)
    rows = records(cfg["manifest"])
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Controller requires training-only annotations")
    size = cfg.get("groups", 16)
    epochs = cfg.get("epochs", 1)
    if size < 1 or epochs < 1:
        raise ValueError("Positive group count and epochs required")
    seed = cfg.get("seed", 0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tool = create_tool(SimpleNamespace(**cfg), output / "cache")
    target = tool.provenance["segmentation_target"]
    lr = 2e-5 if target == "faz" else 1e-6
    dump(
        output / "run.json",
        dict(
            args=cfg,
            prompt_contract=PROMPT_CONTRACT,
            mask_tool=tool.provenance,
            learning_rate=lr,
            train_sources=sorted(set(r["image_sha256"] for r in rows)),
        ),
    )
    actor = NativeActor(
        cfg["actor"],
        max_response=cfg.get("max_response", 1300),
        sampling_micro_batch=cfg.get("micro_batch", 1),
    )
    opt = torch.optim.AdamW(actor.parameters, lr=lr)
    updates = []
    for _ in range(epochs):
        rng.shuffle(rows)
        for start in range(0, len(rows), size):
            groups = []
            for i, row in enumerate(rows[start : start + size]):
                group, log = collect(row, actor, tool, rng, len(updates), cfg.get("stop_iter", 300))
                dump(output / f"group_{len(updates)}_{i}.json", log)
                groups.append(group)
            stats = segmentation_grpo_step(actor, opt, groups)
            updates.append(stats)
            print("Controller group batch", len(updates), stats, flush=True)
    changed = sum(s["changed_parameter_tensors"] for s in updates)
    if not changed:
        raise ValueError("No controller update. Check sampled actions and rewards")
    ck = output / "checkpoint"
    actor.model.save_pretrained(ck)
    dump(
        ck / "update_receipt.json",
        dict(
            changed_parameter_tensors=changed,
            updates=updates,
            adapter_sha256=sha_file(ck / "adapter_model.safetensors"),
        ),
    )
    return ck


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    cfg = decode(Path(p.parse_args().config).read_text())
    train(cfg)


if __name__ == "__main__":
    main()
