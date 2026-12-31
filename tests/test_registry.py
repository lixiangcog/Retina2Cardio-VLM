"""End-to-end synthetic acquisition through the local specialist registry."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from retina2cardio.evidence import run_episode, sha_file
from retina2cardio.report_rewards import review_findings
from retina2cardio.request import build_request
from retina2cardio.segmentation.octa import graph_faz
from retina2cardio.tools import SpecialistBackend


class RegistryTests(unittest.TestCase):
    def test_prediction_export_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = {}
            for i, name in enumerate(("DCP", "SCP", "RPCP")):
                paths[name] = name + ".png"
                Image.new("L", (100, 100), i + 1).save(root / paths[name])
            row = build_request(root, paths)
            source = row["views"][1]["sha256"]
            target = "retinal_vessels"
            metric = "predicted_vessel_area_fraction"
            mask_file = root / "predicted.png"
            mask = np.zeros((100, 100), dtype=np.uint8)
            mask[::10] = 255
            Image.fromarray(mask).save(mask_file)
            export = dict(
                kind="prediction",
                role="SCP",
                path=str(mask_file),
                sha256=sha_file(mask_file),
                model="synthetic fixture",
                source_sha256=source,
            )
            review = dict(source_sha256=source, target=target, eligible=True, vessel_export=export)
            qc = root / "review.json"
            qc.write_text(json.dumps({"reviews": [review]}))
            entry = dict(eligible=True, receipt=str(qc), receipt_sha256=sha_file(qc))
            tool = dict(profile="octa_vessel_export", source_qc={source: entry})
            backend = SpecialistBackend(root, {"tools": {"OCTA:" + target: tool}}, root)

            def script(stage, request, state):
                if stage == "draft":
                    return "Verify area fraction."
                if stage == "plan":
                    return json.dumps(
                        dict(
                            action="acquire",
                            role="SCP",
                            source_sha256=source,
                            observation_id="v1",
                            question="Area fraction?",
                            target=target,
                            metric=metric,
                            roi=[0, 0, 1, 1],
                        )
                    )
                e = state["evidence"][0]
                claim = dict(
                    observation_id="v1",
                    disposition="retain",
                    evidence_id="E01",
                    metric=e["metric"],
                    value=e["value"],
                    unit=e["unit"],
                    interpretation="descriptive_only",
                )
                return json.dumps(
                    dict(report="Synthetic check [E01]", screening_probability=0.5, claims=[claim])
                )

            ep = run_episode(row, script, backend, root / "first", max_calls=1)
            self.assertTrue(ep["report_qc"]["structured_claims_verified"])
            self.assertEqual(ep["report"]["claims"][0]["value"], 0.1)
            mask_file.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "verified"):
                run_episode(row, script, backend, root / "second", max_calls=1)

    def test_judge_protocol(self):
        calls = []

        def judge(prompt):
            calls.append(prompt)
            if "scores array" in prompt:
                return {"scores": [0.5]}
            return {"labels": ["vessels"], "abnormalities": [{"name": "vessels"}]}

        r = review_findings("first", "second", judge)
        self.assertEqual(len(calls), 8)
        self.assertEqual(r.scores("first", "second"), (1.0, 0.5))
        with self.assertRaises(ValueError):
            r.scores("different", "second")

    def test_graph_abstention(self):
        m = np.eye(400, dtype=bool)
        self.assertEqual(graph_faz(m, lambda x, b: np.zeros_like(x)), (None, None))


if __name__ == "__main__":
    unittest.main()
