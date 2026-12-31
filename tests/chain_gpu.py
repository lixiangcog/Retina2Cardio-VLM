"""Synthetic integration test. The test decoder samples restricted categorical actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from retina2cardio.cohort import question
from retina2cardio.evidence import dump, sha_file, source_key
from retina2cardio.request import build_request
from retina2cardio.vl import VLPolicy
from retina2cardio.workflow import run


def report(value, p):
    claim = dict(
        observation_id="v1",
        disposition="retain",
        evidence_id="E01",
        metric="predicted_vessel_area_fraction",
        value=value,
        unit="fraction",
        interpretation="descriptive_only",
    )
    return dict(report="Synthetic grid [E01]", screening_probability=p, claims=[claim])


class TestDecoder(VLPolicy):
    synthetic_fixture = True

    def distribution(self, stage, row, state):
        self.model.train(torch.is_grad_enabled())
        prefix = self._prefix(stage, row, state)
        n = 10 if stage == "report" else 2
        ids = [self.tokenizer.encode(str(i), add_special_tokens=False) for i in range(n)]
        assert all(len(v) == 1 for v in ids)
        ids = [v[0] for v in ids]
        self.model.get_base_model().model.rope_deltas = None
        out = self.model(
            inputs_embeds=prefix,
            attention_mask=prefix.new_ones(prefix.shape[:2], dtype=torch.long),
            use_cache=False,
            logits_to_keep=1,
        )
        return (out.logits[0, -1, ids].float() / 4).log_softmax(0), ids

    @torch.no_grad()
    def __call__(self, stage, row, state):
        lp, ids = self.distribution(stage, row, state)
        i = int(torch.multinomial(lp.exp(), 1) if self.sampling else lp.argmax())
        self.last_response_ids = [ids[i]]
        self.last_response_truncated = False
        if stage == "draft":
            return ["Inspect the grid.", "Check the stripes."][i]
        if stage == "plan":
            return json.dumps(question(row["views"][1 + i]))
        return json.dumps(report(state["evidence"][0]["value"], (i + 0.5) / 10))

    def logp(self, stage, row, state, response, response_ids=None):
        if response_ids is None:
            # Full teacher-forced text for SFT. Only the rollout grammar is restricted.
            return super().logp(stage, row, state, response)
        lp, ids = self.distribution(stage, row, state)
        return lp[ids.index(response_ids[0])].reshape(1)


def fixture(root):
    root.mkdir(parents=True, exist_ok=False)
    root = root.resolve()
    rng = np.random.default_rng(18)
    images, train, labels = [], [], []
    sources = {}
    for i in range(3):
        split = "train" if i == 0 else "test"
        paths = {}
        for j, role in enumerate(("CFP", "DCP", "SCP", "RPCP")):
            name = f"{i}_{role}.png"
            paths[role] = name
            x = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
            Image.fromarray(x).save(root / name)
        row = build_request(root, paths)
        for j, v in enumerate(row["views"][1:]):
            path = root / f"pred_{i}_{j}.png"
            mask = np.zeros((224, 224), dtype=np.uint8)
            for k in range(j + 1):
                mask[i + k :: (9 + j * 2)] = 255
            Image.fromarray(mask).save(path)
            source = v["sha256"]
            pred = dict(
                kind="prediction",
                role=v["role"],
                path=str(path),
                sha256=sha_file(path),
                model="synthetic stripes",
                source_sha256=source,
            )
            qc = root / f"qc_{i}_{j}.json"
            dump(
                qc,
                dict(
                    reviews=[
                        dict(
                            eligible=True,
                            source_sha256=source,
                            target="retinal_vessels",
                            vessel_export=pred,
                        )
                    ]
                ),
            )
            sources[source] = dict(eligible=True, receipt=str(qc), receipt_sha256=sha_file(qc))
            if not j:
                fraction = float((mask > 0).mean())
        rec = dict(participant_id=f"phantom{i}", split=split)
        images.append(dict(rec, eye="L", paths=paths))
        rec.update(input_source_key=source_key(row), label=i % 2)
        if i:
            labels.append(rec)
        else:
            a = question(row["views"][1])
            train.append(
                dict(
                    rec,
                    synthetic_fixture=True,
                    draft="Inspect the grid.",
                    actions=[a],
                    questions=[a],
                    report=report(fraction, 0.2),
                )
            )
    dump(
        root / "registry.json",
        dict(tools={"OCTA:retinal_vessels": dict(profile="octa_vessel_export", source_qc=sources)}),
    )
    files = {}
    for k, rows in (
        ("images", images),
        ("supervision", train),
        ("test_labels", labels),
    ):
        path = root / (k + ".jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        files[k] = str(path)
    return dict(
        files,
        image_root=str(root),
        registry=str(root / "registry.json"),
        output=str(root / "output"),
        objective="s6",
        budget=1,
        align_epochs=1,
        sft_epochs=1,
        grpo_epochs=1,
        threshold=0.5,
        nf4=True,
        seed=23,
        preprocessing=dict(median=3, reflection=245, clip=2.0),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "cfp", "work"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    cfg = fixture(Path(a.work))
    cfg.update(base=a.base, cfp=a.cfp)
    result = run(cfg, TestDecoder)
    assert result["grpo_steps"] == result["sft_steps"] == 1 and result["held_out"] == 2
    out = Path(cfg["output"])
    update = json.loads((out / "groups/group_0_0/update.json").read_text())
    assert all(r["valid"] for r in update["reward_details"]) and len(set(update["rewards"])) > 1
