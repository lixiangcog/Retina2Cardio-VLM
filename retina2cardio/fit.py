"""Train the per-image OCTA encoder or the supervised report policy on local JSONL."""

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image

from .alignment import AlignmentModel, load_backbone
from .evidence import sha_file
from .training import report_sft_step
from .preprocess import correct
from .vl import PREPROCESS, VLPolicy


def batches(rows, size=32):
    if len(rows) < 2 or size < 2:
        raise ValueError("Contrastive alignment requires at least two images")
    for start in range(0, len(rows), size):
        end = start + size
        if len(rows) - end == 1:
            yield rows[start:]
            break
        yield rows[start:end]


def align(args, rows):
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image in alignment manifest")
    x = torch.tensor(
        [[float("nan") if v is None else v for v in r["values"]] for r in rows],
        dtype=torch.float32,
    )
    if (
        x.ndim != 2
        or torch.isinf(x).any()
        or x.isnan().all(dim=0).any()
        or x.isnan().all(dim=1).any()
    ):
        raise ValueError("Invalid or missing descriptor vector/column")
    x = x - x.nanmean(dim=0)
    x = x / x.square().nanmean(dim=0).sqrt().clamp_min(1e-6)
    encoder = load_backbone(args.cfp, aligned=False)
    model = AlignmentModel(encoder, x.shape[1]).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    probe = encoder.patch_embed.proj.weight
    initial = probe.detach().clone()
    steps = 0
    order = list(range(len(rows)))
    for epoch in range(args.epochs or 50):
        random.shuffle(order)
        for ids in batches(order):
            images = []
            for i in ids:
                row = rows[i]
                path = (args.image_root / row["path"]).resolve()
                if (
                    row["role"] not in ("SCP", "DCP", "RPCP")
                    or not path.is_relative_to(args.image_root.resolve())
                    or sha_file(path) != row["sha256"]
                ):
                    raise ValueError("OCTA source mismatch")
                with Image.open(path) as im:
                    if getattr(args, "preprocessing", None):
                        im = correct(im, row["role"], args.preprocessing)
                    images.append(PREPROCESS(im.convert("RGB")))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(torch.stack(images).cuda(), x[ids].cuda())
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if norm <= 0:
                raise ValueError("Alignment had zero gradient")
            steps += 1
            optimizer.step()
        print(f"Alignment epoch {epoch + 1}, last loss {loss.item():.4f}", flush=True)
    if torch.equal(initial, probe.detach()):
        raise ValueError("OCTA patch embedding did not change")
    model.export(args.output)
    return dict(
        steps=steps,
        patch_embedding_changed=True,
        final_batch_loss=float(loss.detach()),
        final_gradient_norm=float(norm),
    )


def sft(args, rows, policy_class=VLPolicy):
    if not args.base or not args.octa:
        raise ValueError("SFT requires --base and --octa")
    policy = policy_class(args.base, args.cfp, args.octa, args.image_root, train=True, nf4=args.nf4)
    policy.preprocessing = getattr(args, "preprocessing", None)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=2e-5)
    receipts = []
    for epoch in range(args.epochs or 5):
        random.shuffle(rows)
        for row in rows:
            receipts.append(report_sft_step(policy, optimizer, row["request"], row["episode"]))
        print(f"Supervised epoch {epoch + 1}", flush=True)
    policy.save(args.output)
    return receipts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["align", "sft"])
    for name in ("manifest", "image-root", "cfp", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--base")
    p.add_argument("--octa")
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nf4", action="store_true")
    args = p.parse_args()
    if args.output.exists() or (args.epochs is not None and args.epochs < 1):
        p.error("Choose a fresh output and positive epoch count")
    with args.manifest.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or any(r.get("split") != "train" for r in rows):
        p.error("Use a nonempty training-only manifest")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (align if args.stage == "align" else sft)(args, rows)


if __name__ == "__main__":
    main()
