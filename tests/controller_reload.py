"""Reload a synthetic TG adapter and check native MC/AUX reward collection."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from retina2cardio.cohort import records
from retina2cardio.controller import collect
from retina2cardio.evidence import decode, dump, sha_file
from retina2cardio.segmentation.runtime import NativeActor, create_tool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run = a.work / "run"
    cfg = decode((run / "run.json").read_text())["args"]
    ck = run / "checkpoint"
    meta = decode((ck / "update_receipt.json").read_text())
    assert cfg["synthetic_fixture"] and meta["adapter_sha256"] == sha_file(
        ck / "adapter_model.safetensors"
    )
    a.output.mkdir(parents=True, exist_ok=False)
    row = records(cfg["manifest"])[0]
    tool = create_tool(SimpleNamespace(**cfg), a.output / "cache")
    actor = NativeActor(cfg["actor"], max_response=224, sampling_micro_batch=4, adapter=str(ck))
    rng = np.random.default_rng(3)
    torch.manual_seed(14)
    for task in ("MC", "AUX"):
        batch, log = collect(dict(row, task=task), actor, tool, rng, 0, 0)
        dump(a.output / (task + ".json"), log)
        valid = sum(r["reward"].get("action_case", "error") != "error" for r in log["responses"])
        print(
            task,
            "parseable actions",
            valid,
            "reward range",
            min(batch["rewards"]),
            max(batch["rewards"]),
            flush=True,
        )
    print("Peak MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
