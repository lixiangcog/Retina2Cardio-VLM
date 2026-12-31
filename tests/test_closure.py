"""Boundary tests for manifests, optimization, irreversible scoring decisions and reports."""

from pathlib import Path
from types import SimpleNamespace
import copy
import json
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from retina2cardio.cohort import cohort, descriptors, index, records, replay, eligible
from retina2cardio.controller import collect
from retina2cardio.evaluate import evaluate_episodes
from retina2cardio.evidence import (
    bind_action,
    decode,
    policy_prompt,
    run_episode,
    source_key,
    validate_action,
)
from retina2cardio.report_rewards import Supervision
from retina2cardio.review import panel, rouge_l, fleiss
from retina2cardio.segmentation.rewards import parse_action
from retina2cardio.tools import SpecialistBackend
from retina2cardio.training import report_grpo_step, segmentation_grpo_step
from retina2cardio.vl import VLPolicy

from chain_gpu import fixture


class Closure(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "data"
        cfg = fixture(self.root)
        self.images = records(cfg["images"])
        self.part = cohort(self.root, self.images)
        self.row = next(iter(self.part["train"].values()))
        self.spec = records(cfg["supervision"])[0]
        self.labels = index(records(cfg["test_labels"]))
        registry = decode(Path(cfg["registry"]).read_text())
        self.backend = SpecialistBackend(self.root, registry, self.root)

    def test_duplicate_person_or_pixels(self):
        with self.assertRaises(ValueError):
            cohort(self.root, self.images + [self.images[0]])
        train = self.root / self.images[0]["paths"]["CFP"]
        other = self.root / self.images[1]["paths"]["CFP"]
        with Image.open(train) as im:
            im.save(other, compress_level=1)
        self.assertNotEqual(train.read_bytes(), other.read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate decoded"):
            cohort(self.root, self.images)

    def test_no_diagnosis_fields(self):
        for k in ("label", "reference", "prompt"):
            with self.assertRaises(ValueError):
                cohort(self.root, [dict(self.images[0], **{k: 1})] + self.images[1:])

    def test_auto_binding_preserves_wrong_hash(self):
        action = self.spec["actions"][0]
        raw = {k: v for k, v in action.items() if k != "source_sha256"}
        self.assertEqual(bind_action(raw, self.row), action)
        with self.assertRaisesRegex(ValueError, "source"):
            validate_action(bind_action(dict(raw, source_sha256="a" * 64), self.row), self.row, [])
        prompt = policy_prompt("plan", self.row, dict(evidence=[]))
        self.assertNotIn(action["source_sha256"], prompt)
        self.assertIn(("DCP", "retinal_vessels"), eligible(self.row, self.backend.registry))

    def test_train_only_descriptors_replayed_values(self):
        rows = descriptors(self.part["train"], self.backend, self.root / "features")
        self.assertEqual([r["role"] for r in rows], ["DCP", "SCP", "RPCP"])
        self.assertTrue(all(len(r["values"]) == 3 for r in rows))
        self.assertEqual(rows[0]["values"][0], self.spec["report"]["claims"][0]["value"])
        with self.assertRaises(ValueError):
            replay(self.row, self.spec, self.backend, self.root / "forbidden", 1)
        replay(self.row, self.spec, self.backend, self.root / "teacher", 1, True)
        bad = copy.deepcopy(self.spec)
        bad["report"]["claims"][0]["value"] = 0.99
        with self.assertRaisesRegex(ValueError, "replay failed"):
            replay(self.row, bad, self.backend, self.root / "wrong", 1, True)

    def test_empty_signal_cannot_save_a_training_step(self):
        ep = replay(self.row, self.spec, self.backend, self.root / "teacher", 1, True)["episode"]
        fake = SimpleNamespace(model=SimpleNamespace(peft_config={"reference": {}}))
        k = source_key(self.row)
        result = report_grpo_step(
            fake,
            None,
            self.row,
            [ep] * 8,
            Supervision(k, "train", 0, questions=self.spec["questions"]),
            {k},
            objective="s6",
        )
        self.assertEqual(result["changed_parameter_tensors"], 0)
        result = segmentation_grpo_step(
            None, None, [dict(responses=[dict(truncated=True)] * 8, rewards=list(range(8)))]
        )
        self.assertEqual(result["changed_parameter_tensors"], 0)

    def test_fixture_adapter_rejected_by_normal_loader(self):
        (self.root / "SYNTHETIC").touch()
        with self.assertRaisesRegex(ValueError, "Synthetic"):
            VLPolicy(None, None, None, self.root, adapter=self.root)

    def test_complete_join_or_no_score(self):
        def policy(stage, row, state):
            if stage == "draft":
                return "Synthetic"
            return json.dumps(dict(report="Synthetic only.", screening_probability=0.5, claims=[]))

        rows = self.part["test"]
        episodes = {
            k: run_episode(r, policy, None, self.root / k, max_calls=0) for k, r in rows.items()
        }
        for invalid in (
            dict(labels_loaded=True),
            dict(report_qc=None),
            dict(input_source_key="wrong"),
        ):
            corrupt = copy.deepcopy(episodes)
            next(iter(corrupt.values())).update(invalid)
            with self.assertRaises(ValueError):
                evaluate_episodes(rows, corrupt, self.labels, 0.5, self.root)
        with self.assertRaises(ValueError):
            evaluate_episodes(rows, episodes, {}, 0.5, self.root)
        self.assertFalse((self.root / "predictions.csv").exists())
        result = evaluate_episodes(rows, episodes, self.labels, 0.5, self.root, synthetic=True)
        self.assertEqual((result["auc"], result["n"]), (0.5, 2))

    def test_geometry_without_format_bonus(self):
        s = 'Visible region. <answer>{"bbox_2d":[0,0,30,40]}</answer>'
        action, f = parse_action(s, "TG")
        self.assertEqual((action["bbox_2d"], f["tags"], f["parseable"]), ([0, 0, 30, 40], 0.0, 1.0))
        self.assertIsNone(parse_action(s + s, "TG")[0])
        self.assertIsNone(parse_action(s.replace("30", "841"), "TG")[0])

    def test_controller_all_tasks(self):
        from retina2cardio.evidence import sha_file

        class Actor:
            def inputs(self, image, task, query, current):
                return task

            def sample(self, task, n):
                body = (
                    '{"bbox_2d":[0,0,840,840]}'
                    if task == "TG"
                    else '{"pos_point":null,"neg_point":null}'
                )
                return [
                    dict(
                        ids=torch.tensor([1]),
                        text="<think></think><answer>" + body + "</answer>",
                        truncated=False,
                    )
                ] * n

        class Tool:
            provenance = dict(segmentation_target="optic_disc", modality="CFP")

            def set_image(self, image):
                self.image = image

            def prepare_mc(self, gold):
                return gold.copy()

            def __call__(self, action):
                return np.zeros((840, 840), bool)

        path = self.root / "0_CFP.png"
        mask = self.root / "pred_0_0.png"
        row = dict(
            image=str(path),
            image_sha256=sha_file(path),
            mask=str(mask),
            mask_sha256=sha_file(mask),
            target="optic_disc",
            split="train",
        )
        for task in ("TG", "MC", "AUX"):
            group, log = collect(
                dict(row, task=task), Actor(), Tool(), np.random.default_rng(0), 0, 0
            )
            self.assertEqual(len(group["responses"]), 8)
            self.assertEqual(log["task"], task)
            self.assertTrue(all(r >= 2 for r in group["rewards"]))

    def test_report_overlap_and_panel(self):
        self.assertEqual(rouge_l("视网膜", "视网膜"), 1)
        self.assertAlmostEqual(rouge_l("vessel area", "area fraction"), 0.5)
        self.assertEqual(fleiss([[3, 0], [0, 3]]), 1.0)
        self.assertIsNone(fleiss([[3, 0]]))
        votes = {f"CU{i}": ["appropriate"] * 3 for i in range(1, 6)}
        votes.update({f"C{i}": ["pass", "pass", "fail"] for i in range(1, 7)})
        votes["CU1"] = ["appropriate", "minor_revision", "not_assessable"]
        with self.assertRaisesRegex(ValueError, "adjudication"):
            panel([dict(votes=votes)])
        result = panel([dict(votes=votes, adjudicated={"CU1": "not_assessable"})])
        self.assertEqual(result["appropriateness"]["passed"], 4)
        self.assertEqual(result["grounding"]["passed"], 6)

    def test_receipt_and_history_tamper(self):
        from retina2cardio.verify import verify_episode

        ep = replay(self.row, self.spec, self.backend, self.root / "replayed", 1, True)["episode"]
        verify_episode(self.row, ep)
        changed = copy.deepcopy(ep)
        changed["turns"][-1]["raw"] = "{}"
        with self.assertRaisesRegex(ValueError, "report changed"):
            verify_episode(self.row, changed)
        Path(ep["evidence"][0]["mask_steps"][0]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Historical mask"):
            verify_episode(self.row, ep)

    def test_external_requires_fresh_sources_and_people(self):
        from retina2cardio.external import external_rows
        from retina2cardio.evidence import dump

        dump(
            self.root / "run.json",
            dict(config=dict(image_root=str(self.root), images=str(self.root / "images.jsonl"))),
        )
        dump(
            self.root / "split.json",
            {s: {k: source_key(r) for k, r in part.items()} for s, part in self.part.items()},
        )
        manifest = self.root / "external.jsonl"

        def evaluate(person, path):
            manifest.write_text(
                json.dumps(dict(participant_id=person, eye="L", split="test", paths=dict(CFP=path)))
            )
            return external_rows(self.root, self.root, manifest)

        with self.assertRaisesRegex(ValueError, "Duplicate decoded"):
            evaluate("new", "0_CFP.png")
        Image.new("RGB", (320, 320), "red").save(self.root / "new.png")
        with self.assertRaisesRegex(ValueError, "Participant"):
            evaluate("phantom1", "new.png")
        self.assertEqual(list(evaluate("external", "new.png")), ["external"])

    def test_no_promotion_of_phantom_controller(self):
        from retina2cardio.evidence import dump
        from retina2cardio.validate_controller import validate

        ck = self.root / "checkpoint"
        ck.mkdir()
        dump(self.root / "run.json", dict(args=dict(synthetic_fixture=True)))
        dump(ck / "update_receipt.json", {})
        (ck / "adapter_model.safetensors").write_bytes(b"example")
        with self.assertRaisesRegex(ValueError, "trained"):
            validate(ck, None, None, 0.8, 0.8)
