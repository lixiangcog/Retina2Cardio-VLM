"""Offline tests use synthetic images, scripted turns and no patient data."""

import copy
import json
import math
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from retina2cardio.alignment import AlignmentModel, nt_xent
from retina2cardio.evaluate import metrics
from retina2cardio.evidence import (
    measure,
    policy_prompt,
    run_episode,
    source_key,
    validate_action,
    validate_report,
)
from retina2cardio.report_rewards import FindingReview, Supervision, report_reward
from retina2cardio.request import build_request
from retina2cardio.segmentation.optimization import advantages, clipped_loss
from retina2cardio.segmentation.region_evidence import TARGET_MODALITY
from retina2cardio.segmentation.rewards import score
from retina2cardio.segmentation.target_rewards import geometry_quality
from retina2cardio.training import report_grpo_step, report_sft_step


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        paths = {}
        for i, role in enumerate(("CFP", "DCP", "SCP", "RPCP")):
            name = role + ".png"
            Image.new("L", (20, 20), 32 + i).save(self.root / name)
            paths[role] = name
        self.row = build_request(self.root, paths)
        self.action = dict(
            action="acquire",
            role="SCP",
            observation_id="O1",
            question="Area?",
            target="faz",
            metric="predicted_faz_area_fraction",
            roi=[0, 0, 1, 1],
            source_sha256=self.row["views"][2]["sha256"],
        )
        self.mask = np.zeros((20, 20), dtype=bool)
        self.mask[5:15, 5:15] = True
        self.key = source_key(self.row)
        self.target = Supervision(self.key, "train", 1, "reference", (self.action,))

    def backend(self, row, action, path):
        return measure(action, self.mask, "accepted", [self.mask], {}, path, scan_mm=(6, 6))

    def episode(self):
        def policy(stage, row, state):
            if stage == "draft":
                return "Check FAZ."
            self.assertEqual(state["draft"], "Check FAZ.")
            if stage == "plan":
                if state["evidence"]:
                    return json.dumps(dict(action="finish", reason="answered"))
                return json.dumps(self.action)
            e = state["evidence"][0]
            claim = dict(
                observation_id="O1",
                evidence_id="E01",
                metric=e["metric"],
                value=e["value"],
                unit=e["unit"],
                disposition="revise",
                interpretation="descriptive_only",
            )
            return json.dumps(
                dict(
                    screening_probability=0.75,
                    claims=[claim],
                    report="Imaging findings. Evidence [E01]. CAD screening. Limitations.",
                )
            )

        return run_episode(self.row, policy, self.backend, self.root / "episode")

    def test_draft_to_receipt(self):
        ep = self.episode()
        self.assertEqual([t["stage"] for t in ep["turns"]], ["draft", "plan", "plan", "report"])
        self.assertTrue(ep["report_qc"]["structured_claims_verified"])
        e = ep["evidence"][0]
        self.assertEqual((e["value"], e["faz_area_mm2"]), (0.25, 9.0))
        ep["report"]["claims"][0]["value"] = 0.99
        with self.assertRaises(ValueError):
            validate_report(ep["report"], ep["evidence"])

    def test_rewards(self):
        ep = self.episode()
        sha = lambda text: sha256(text.encode()).hexdigest()
        review = FindingReview(
            sha(ep["report"]["report"]), sha("reference"), ("a", "b"), ("a",), (1.0, 0.5), (1.0,)
        )
        args = (ep, self.row, self.target, {self.key})
        details = report_reward(
            *args, objective="s5", review=review, success_weight=0.5, diversity_weight=0.5
        )
        expected = 0.6 * 0.9375 + 0.1 + 0.03 * (0.5 + 0.5 / 4) + 0.3 * (2 / 3 + 6 / 7)
        self.assertAlmostEqual(details["total"], expected)
        self.assertAlmostEqual(
            report_reward(*args, objective="s6")["total"], 0.6 * 0.9375 + 0.3 + 0.1 - 0.03
        )
        with self.assertRaises(ValueError):
            report_reward(*args, objective="s5")
        ep["turns"][0]["truncated"] = True
        self.assertEqual(report_reward(*args, objective="s6")["total"], -1)

    def test_partition_and_source_guards(self):
        ep = self.episode()
        with self.assertRaises(ValueError):
            report_reward(ep, self.row, self.target, set(), objective="s6")
        with self.assertRaises(ValueError):
            report_reward(ep, self.row, Supervision(self.key, "test", 1), {self.key}, objective="s6")
        with self.assertRaises(ValueError):
            validate_action(
                dict(self.action, role="RPCP", source_sha256=self.row["views"][3]["sha256"]),
                self.row,
                [],
            )
        with self.assertRaises(ValueError):
            validate_action(dict(self.action, source_sha256="0" * 64), self.row, [])
        with self.assertRaises(ValueError):
            validate_action(self.action, self.row, ep["evidence"])
        private = dict(self.row, clinical={"outcome": "DO_NOT_INCLUDE"})
        prompt = policy_prompt("report", private, ep["turns"][-1]["state"])
        self.assertNotIn("DO_NOT_INCLUDE", prompt)
        self.assertNotIn(str(self.root), prompt)

    def test_metric_implementations(self):
        action = dict(self.action, target="retinal_vessels", metric="vessel_dt_median_px")
        field = np.ones_like(self.mask)
        field[:4] = False
        stat = measure(
            action, self.mask, "accepted", [self.mask], {}, self.root / "width", valid_field=field
        )
        self.assertEqual(stat["value"], 2.0)
        self.assertEqual(stat["roi_pixel_count"], 320)
        area = measure(
            dict(action, metric="predicted_vessel_area_fraction"),
            self.mask,
            "accepted",
            [self.mask],
            {},
            self.root / "area",
            valid_field=field,
        )
        self.assertEqual(area["value"], 100 / 320)

    def test_no_tools_and_tampered_response(self):
        row = build_request(self.root, {"CFP": "CFP.png"})

        def baseline(stage, *_):
            self.assertNotEqual(stage, "plan")
            if stage == "draft":
                return "No tools."
            return json.dumps({"screening_probability": 0.5, "claims": [], "report": "Test"})

        ep = run_episode(row, baseline, None, self.root / "baseline", tools=set())
        self.assertEqual(ep["evidence"], [])

        def tampered(*args):
            return dict(self.backend(*args), value=0.99)

        with self.assertRaisesRegex(ValueError, "receipt"):
            run_episode(self.row, lambda *_: json.dumps(self.action), tampered, self.root / "bad")

    def test_optimizer_steps(self):
        class TinyPolicy:
            def __init__(self):
                self.model = nn.Linear(1, 1, bias=False)
                self.model.peft_config = {"default": {}, "reference": {}}
                self.model.set_adapter = lambda name: setattr(self, "adapter", name)
                self.adapter = "default"
                self.fixed = self.model.weight.detach().clone()

            def parameters(self):
                return self.model.parameters()

            def logp(self, stage, row, state, response, response_ids=None):
                w = self.model.weight if self.adapter == "default" else self.fixed
                x = json.loads(response)["screening_probability"] if stage == "report" else 0.5
                return torch.nn.functional.logsigmoid(x * w.flatten())

        policy = TinyPolicy()
        opt = torch.optim.AdamW(policy.parameters(), lr=0.001, weight_decay=0)
        ep = self.episode()
        self.assertEqual(report_sft_step(policy, opt, self.row, ep)["changed_parameter_tensors"], 1)
        episodes = [copy.deepcopy(ep) for _ in range(8)]
        for i, item in enumerate(episodes):
            item["report"]["screening_probability"] = i / 8
            item["turns"][-1]["raw"] = json.dumps(item["report"])
            for turn in item["turns"]:
                turn["response_ids"] = [1]
        out = report_grpo_step(policy, opt, self.row, episodes, self.target, {self.key}, objective="s6")
        self.assertEqual(out["changed_parameter_tensors"], 1)
        self.assertEqual(policy.adapter, "default")
        self.assertLess(out["rewards"][0], out["rewards"][-1])


class MathTests(unittest.TestCase):
    def test_groups_and_clipping(self):
        a = advantages(list(range(8)) + [100 * i for i in range(8)], [0] * 8 + [1] * 8)
        torch.testing.assert_close(a[:8], a[8:])
        self.assertTrue(torch.equal(advantages([1] * 8, [0] * 8), torch.zeros(8)))
        with self.assertRaises(ValueError):
            advantages([1] * 7, [0] * 7)
        x = torch.tensor([0.0])
        self.assertAlmostEqual(clipped_loss(x, x - 2, x, 1)[0].item(), -1.28, places=5)
        self.assertAlmostEqual(clipped_loss(x - 2, x, x - 2, -1)[0].item(), 0.8, places=5)

    def test_alignment(self):
        class Toy(nn.Module):
            fc_norm = nn.LayerNorm(4)

            def forward_features(self, x):
                return x

        x = torch.eye(2)
        self.assertAlmostEqual(nt_xent(x, x).item(), math.log(1 + 2 * math.exp(-2)), places=6)
        model = AlignmentModel(Toy(), 2, width=4, embedding=3)
        loss = model(torch.randn(2, 3, 4), torch.tensor([[float("nan"), 0.2], [0.4, 0.5]]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.missing.grad).all())
        with self.assertRaises(ValueError):
            model(torch.randn(3, 3, 4), torch.ones(2, 2))

    def test_geometry_and_rewards(self):
        self.assertEqual(TARGET_MODALITY, {"optic_disc": "CFP", "faz": "OCTA"})
        m = np.zeros((40, 40), dtype=bool)
        m[10:20, 10:20] = True
        for target in ("optic_disc", "retinal_vessels", "faz"):
            self.assertAlmostEqual(geometry_quality(m, m, target)["quality"], 1.0)
            self.assertEqual(geometry_quality(m & False, m, target)["quality"], 0.0)
        tags = "<think></think><answer>%s</answer>"
        tg = score(tags % '{"bbox_2d":[10,10,20,20]}', "TG", m, "disc_geometry_v1", sam=lambda _: m)
        self.assertEqual(tg["total"], 6)
        mc = score(tags % '{"pos_point":null,"neg_point":null}', "MC", m, "disc_geometry_v1", current=m)
        self.assertEqual(mc["total"], 7)
        aux = score(
            tags % '{"pos_point":[12,12],"neg_point":null}',
            "AUX",
            m,
            "disc_geometry_v1",
            current=m & False,
        )
        self.assertEqual(aux["total"], 6)

    def test_held_out_metrics(self):
        result = metrics([1, 1, 0, 0], [0.9, 0.5, 0.5, 0.1], 0.5)
        self.assertEqual(result["auc"], 0.875)
        self.assertEqual(result["fp"], 1)
        self.assertAlmostEqual(result["macro_f1"], (4 / 5 + 2 / 3) / 2)
        self.assertIsNone(metrics([1, 0], [0.2, 0.2], 0.5)["ppv"])
        with self.assertRaises(ValueError):
            metrics([1, 0], [float("nan"), 0.8], 0.5)


if __name__ == "__main__":
    unittest.main()
