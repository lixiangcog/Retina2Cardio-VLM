"""Train, reload, infer and score using a private configuration."""

import argparse
import gc
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch

from .cohort import cohort, descriptors, eligible, index, records, replay
from .evidence import decode, dump, run_episode, sha_file, source_key
from .evaluate import evaluate_episodes
from .fit import align, sft
from .report_rewards import Supervision, review_findings
from .tools import SpecialistBackend
from .training import report_grpo_step, sample_report_group
from .vl import VLPolicy


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def group_train(policy, train, specs, backend, dest, cfg, judge=None):
    objective = cfg["objective"]
    weights = {}
    if objective == "s5":
        if not judge:
            raise ValueError("S5 needs a frozen judge")
        weights = {k: cfg[k] for k in ("success_weight", "diversity_weight")}
    keys = frozenset(source_key(r) for r in train.values())
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-6)
    steps = 0
    for epoch in range(cfg["grpo_epochs"]):
        for i, (key, row) in enumerate(train.items()):
            spec = specs[key]
            tools = eligible(row, backend.registry)
            target = Supervision(
                source_key(row),
                "train",
                spec["label"],
                spec.get("reference", ""),
                tuple(spec.get("questions", [])),
            )
            folder = dest / f"group_{epoch}_{i}"
            episodes = sample_report_group(policy, row, backend, folder, tools, cfg["budget"])
            reviews = None
            if objective == "s5":
                from dataclasses import asdict

                reviews = [
                    review_findings(ep["report"]["report"], target.reference, judge)
                    if ep["report_qc"]
                    else None
                    for ep in episodes
                ]
                dump(folder / "reviews.json", [asdict(r) if r else None for r in reviews])
            receipt = report_grpo_step(
                policy,
                opt,
                row,
                episodes,
                target,
                keys,
                objective=objective,
                tools=tools,
                reviews=reviews,
                **weights,
            )
            dump(folder / "update.json", receipt)
            steps += int(receipt["changed_parameter_tensors"] > 0)
            print("GRPO", epoch, i, "updated", steps, "groups so far", flush=True)
    if not steps:
        raise ValueError(
            "No GRPO signal. Inspect rollout errors and reward variance before retrying."
        )
    return steps


def train(cfg, policy_class=VLPolicy, judge=None):
    """Train and save the final adapter without opening held-out labels."""
    seed = cfg.get("seed", 0)
    random.seed(seed)
    torch.manual_seed(seed)
    synthetic = getattr(policy_class, "synthetic_fixture", False)
    if (
        cfg["objective"] not in ("s5", "s6")
        or not 0 <= cfg["threshold"] <= 1
        or not 0 <= cfg["budget"] <= 3
        or any(
            type(cfg[k]) is not int or cfg[k] < 1
            for k in ("align_epochs", "sft_epochs", "grpo_epochs")
        )
    ):
        raise ValueError("Specify objective, fixed threshold, budget and positive epochs")
    root = Path(cfg["image_root"]).resolve()
    out = Path(cfg["output"]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "run.json", dict(config=cfg, synthetic_fixture=synthetic, seed=seed))
    splits = cohort(root, records(cfg["images"]))
    train = splits["train"]
    specs = index(records(cfg["supervision"]))
    if set(specs) != set(train) or any(
        s["split"] != "train" or type(s["label"]) is not int or s["label"] not in (0, 1)
        for s in specs.values()
    ):
        raise ValueError("Exactly one supervised row per training participant required")
    registry_hash = sha_file(cfg["registry"])
    registry = decode(Path(cfg["registry"]).read_text())
    backend = SpecialistBackend(root, registry, out)
    dump(
        out / "split.json",
        {s: {k: source_key(r) for k, r in part.items()} for s, part in splits.items()},
    )
    teachers = [
        replay(row, specs[k], backend, out / "teachers" / str(i), cfg["budget"], synthetic)
        for i, (k, row) in enumerate(train.items())
    ]
    args = SimpleNamespace(
        image_root=root,
        output=out / "aligned.pt",
        base=cfg["base"],
        cfp=cfg["cfp"],
        epochs=cfg["align_epochs"],
        nf4=cfg.get("nf4", False),
        preprocessing=cfg["preprocessing"],
    )
    alignment_data = descriptors(train, backend, out / "descriptors")
    backend.instances.clear()
    clear()
    dump(out / "alignment_update.json", align(args, alignment_data))
    args.octa = args.output
    args.output = out / "sft"
    args.epochs = cfg["sft_epochs"]
    clear()
    updates = sft(args, teachers, policy_class)
    dump(out / "sft_updates.json", updates)
    clear()

    policy = policy_class(
        args.base,
        args.cfp,
        args.octa,
        root,
        adapter=str(out / "sft"),
        nf4=args.nf4,
        train=True,
        sampling=True,
    )
    refs = {k: v for k, v in policy.model.named_parameters() if ".reference." in k}
    if not refs or any(v.requires_grad for v in refs.values()):
        raise ValueError("Missing or trainable SFT reference")
    fixed = {k: v.detach().cpu().clone() for k, v in refs.items()}
    steps = group_train(policy, train, specs, backend, out / "groups", cfg, judge)
    if any(v.requires_grad or not torch.equal(fixed[k], v.detach().cpu()) for k, v in refs.items()):
        raise ValueError("SFT reference changed during GRPO")
    dump(out / "reference.json", dict(unchanged=True, tensors=len(refs)))
    del refs, fixed
    policy.save(out / "final")
    del policy
    clear()
    hashes = {
        str(p.relative_to(out)): sha_file(p)
        for p in (
            args.octa,
            out / "sft" / "adapter_model.safetensors",
            out / "final" / "adapter_model.safetensors",
            out / "sft" / "retinal_bridge.pt",
            out / "final" / "retinal_bridge.pt",
            out / "final" / "adapter_config.json",
            out / "final" / "preprocessing.json",
        )
    }
    if (
        hashes["sft/adapter_model.safetensors"] == hashes["final/adapter_model.safetensors"]
        or hashes["sft/retinal_bridge.pt"] != hashes["final/retinal_bridge.pt"]
    ):
        raise ValueError("Expected a changed adapter and frozen projector")
    dump(out / "checkpoints.json", hashes)
    summary = dict(
        train=len(train),
        sft_steps=len(updates),
        grpo_steps=steps,
        peak_mib=torch.cuda.max_memory_allocated() // 2**20,
    )
    dump(
        out / "trained.json",
        dict(
            summary=summary,
            registry_sha256=registry_hash,
            files={
                name: sha_file(out / name)
                for name in ("run.json", "split.json", "checkpoints.json")
            },
        ),
    )
    return out


def evaluate_run(run, output=None, policy_class=VLPolicy):
    """Reload a completed training run and predict on its original held-out split."""
    run = Path(run).resolve()
    trained = decode((run / "trained.json").read_text())
    for name in ("run.json", "split.json", "checkpoints.json"):
        if sha_file(run / name) != trained["files"][name]:
            raise ValueError(f"Training metadata changed: {name}")
    meta = decode((run / "run.json").read_text())
    cfg = meta["config"]
    synthetic = meta["synthetic_fixture"]
    if synthetic != getattr(policy_class, "synthetic_fixture", False):
        raise ValueError("Incompatible checkpoint and policy")
    hashes = decode((run / "checkpoints.json").read_text())
    for name, digest in hashes.items():
        if (name == "aligned.pt" or name.startswith("final/")) and sha_file(run / name) != digest:
            raise ValueError(f"Trained model changed: {name}")
    if sha_file(cfg["registry"]) != trained["registry_sha256"]:
        raise ValueError("Tool registry changed since training")
    root = Path(cfg["image_root"]).resolve()
    splits = cohort(root, records(cfg["images"]))
    if decode((run / "split.json").read_text()) != {
        s: {k: source_key(r) for k, r in part.items()} for s, part in splits.items()
    }:
        raise ValueError("Study split or source images changed")
    out = run if output is None else Path(output).resolve()
    if out != run:
        out.mkdir(parents=True, exist_ok=False)
    elif any(
        (out / name).exists()
        for name in ("predictions", "predictions.csv", "metrics.json", "complete.json")
    ):
        raise ValueError("Evaluation already started. Provide a fresh --output directory.")
    registry = decode(Path(cfg["registry"]).read_text())
    backend = SpecialistBackend(root, registry, out)
    policy = policy_class(
        cfg["base"],
        cfg["cfp"],
        run / "aligned.pt",
        root,
        adapter=str(run / "final"),
        nf4=cfg.get("nf4", False),
    )
    predictions = {}
    for i, (key, row) in enumerate(splits["test"].items()):
        predictions[key] = run_episode(
            row,
            policy,
            backend,
            out / "predictions" / str(i),
            max_calls=cfg["budget"],
            tools=eligible(row, registry),
        )
    del policy
    clear()
    # Open labels only after all held-out reports have been written.
    scores = evaluate_episodes(
        splits["test"],
        predictions,
        index(records(cfg["test_labels"])),
        cfg["threshold"],
        out,
        synthetic=synthetic,
    )
    result = dict(trained["summary"], synthetic_fixture=synthetic, held_out=scores["n"])
    result["peak_mib"] = max(result["peak_mib"], torch.cuda.max_memory_allocated() // 2**20)
    dump(out / "complete.json", result)
    print(json.dumps(scores), flush=True)
    return result


def run(cfg, policy_class=VLPolicy, judge=None):
    out = train(cfg, policy_class, judge)
    return evaluate_run(out, policy_class=policy_class)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = decode(Path(parser.parse_args().config).read_text())
    judge = None
    if cfg["objective"] == "s5":
        from .judge import FrozenJudge

        judge = FrozenJudge(cfg["judge"])
    run(cfg, judge=judge)


if __name__ == "__main__":
    main()
