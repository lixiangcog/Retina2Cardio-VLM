"""Optional integration check. Uses synthetic inputs and never saves a diagnostic output."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from retina2cardio.evidence import sha_file
from retina2cardio.segmentation.optimization import clipped_loss
from retina2cardio.vl import VLPolicy


def main():
    p = argparse.ArgumentParser()
    for name in ("base", "cfp", "octa"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--nf4", action="store_true")
    args = p.parse_args()
    torch.manual_seed(41)
    rng = np.random.default_rng(41)
    with tempfile.TemporaryDirectory() as folder:
        row = dict(id="synthetic", clinical={}, prompt="<image>", biomarker_evidence=[], views=[])
        for role in ("CFP", "DCP", "SCP", "RPCP"):
            path = Path(folder) / (role + ".png")
            Image.fromarray(rng.integers(0, 256, (244, 244, 3), dtype=np.uint8)).save(path)
            row["views"].append(
                dict(
                    role=role,
                    modality="CFP" if role == "CFP" else "OCTA",
                    sha256=sha_file(path),
                    path=path.name,
                )
            )
        model = VLPolicy(**vars(args), root=folder, train=True)
        state = {"max_calls": 3, "evidence": []}
        text = json.dumps({"action": "finish", "reason": "synthetic input"})
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
        loss = -model.logp("plan", row, state, text).mean()
        loss.backward()
        probe = next(
            v for k, v in model.model.named_parameters() if "lora_B" in k and v.grad is not None
        )
        before = probe.detach().clone()
        for w in (probe, model.bridge.cfp.weight, model.bridge.octa.weight):
            assert torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
        opt.step()
        assert not torch.equal(before, probe)
        opt.zero_grad(set_to_none=True)
        ck = Path(folder) / "roundtrip"
        model.save(ck)
        with torch.no_grad():
            expected = model.logp("plan", row, state, text).cpu()
        value = float(loss.detach())
        del model, opt, probe, loss, w, before
        gc.collect()
        torch.cuda.empty_cache()
        model = VLPolicy(**vars(args), root=folder, adapter=ck, train=True)
        with torch.no_grad():
            actual = model.logp("plan", row, state, text).cpu()
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
            model.model.set_adapter("reference")
            reference = model.logp("plan", row, state, text).cpu()
            torch.testing.assert_close(reference, actual)
            model.model.set_adapter("default")
        # Exercise the reference adapter and clipped-gradient path with a unit test advantage.
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6)
        current = model.logp("plan", row, state, text)
        loss_grpo, _ = clipped_loss(current, actual.cuda(), reference.cuda(), 1.0)
        loss_grpo.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.model.set_adapter("reference")
            frozen = model.logp("plan", row, state, text).cpu()
            torch.testing.assert_close(reference, frozen)
            model.model.set_adapter("default")
        counts = {}
        for stage in ("draft", "plan", "report"):
            response = model.generate(stage, row, state, 8)
            counts[stage] = len(model.last_response_ids)
            if stage == "draft":
                state["draft"] = response
        assert all(counts.values())
        print(
            json.dumps(
                dict(
                    device=torch.cuda.get_device_name(),
                    synthetic=True,
                    loss=value,
                    lora_updated=True,
                    reload_verified=True,
                    views=4,
                    reference_verified=True,
                    generated_tokens=counts,
                    peak_mib=torch.cuda.max_memory_allocated() // 2**20,
                )
            )
        )


if __name__ == "__main__":
    main()
