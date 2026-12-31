"""Frozen external evaluation. Never retrain or select a new threshold here."""

import argparse
from pathlib import Path

from .cohort import cohort, eligible, index, records
from .evaluate import evaluate_episodes
from .evidence import decode, dump, run_episode, sha_file, source_key
from .tools import SpecialistBackend
from .vl import VLPolicy


def external_rows(run, root, images):
    """Rebuild both manifests to check participant and decoded-pixel disjointness."""
    cfg = decode((run / "run.json").read_text())["config"]
    seen = set()
    internal = cohort(Path(cfg["image_root"]), records(cfg["images"]), seen=seen)
    original = decode((run / "split.json").read_text())
    if original != {s: {k: source_key(r) for k, r in part.items()} for s, part in internal.items()}:
        raise ValueError("Original partition changed")
    rows = cohort(root, records(images), external=True, seen=seen)["test"]
    if any(set(rows) & set(x) for x in internal.values()):
        raise ValueError("Participant used in the internal cohort")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "image_root", "images", "registry", "labels", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    meta = decode((a.run / "run.json").read_text())
    if meta["synthetic_fixture"] or not (a.run / "complete.json").is_file():
        raise ValueError("Expected a completed study run")
    cfg = meta["config"]
    hashes = decode((a.run / "checkpoints.json").read_text())
    if any(sha_file(a.run / k) != h for k, h in hashes.items()):
        raise ValueError("Frozen checkpoint changed")
    rows = external_rows(a.run, a.image_root, a.images)
    registry = decode(a.registry.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    dump(
        a.output / "run.json",
        dict(parent=str(a.run), synthetic_fixture=False, threshold=cfg["threshold"]),
    )
    dump(a.output / "split.json", dict(test={k: source_key(r) for k, r in rows.items()}))
    policy = VLPolicy(
        cfg["base"],
        cfg["cfp"],
        a.run / "aligned.pt",
        a.image_root,
        adapter=str(a.run / "final"),
        nf4=cfg.get("nf4", False),
    )
    backend = SpecialistBackend(a.image_root, registry, a.output)
    episodes = {
        k: run_episode(
            row,
            policy,
            backend,
            a.output / "predictions" / str(i),
            max_calls=cfg["budget"],
            tools=eligible(row, registry),
        )
        for i, (k, row) in enumerate(rows.items())
    }
    evaluate_episodes(rows, episodes, index(records(a.labels)), cfg["threshold"], a.output)


if __name__ == "__main__":
    main()
