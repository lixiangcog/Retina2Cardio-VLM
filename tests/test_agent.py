"""Small deterministic negative controls. No weights or patient data required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from retina2cardio.agent import calls, catalogue, check_report, episode, protected_images
from retina2cardio.evidence import bind_action, measure
from retina2cardio.request import build_request
from retina2cardio.verify_agent import recount, verify_case


class TestNative(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        paths = {}
        self.roles = ("CFP", "DCP", "SCP", "RPCP")
        for i, role in enumerate(self.roles):
            paths[role] = role + ".png"
            Image.new("RGB", (8, 8), (i * 50, 10, 20)).save(self.root / paths[role])
        self.row = build_request(self.root, paths)
        self.registry = {
            "tools": {
                key: {"source_qc": {v["sha256"]: {"eligible": True} for v in self.row["views"]}}
                for key in ("CFP:retinal_vessels", "OCTA:retinal_vessels", "OCTA:faz")
            }
        }
        self.feedback = [
            dict(
                citation="[E01]",
                view="DCP",
                measurement="measure_faz_area",
                status="accepted",
                percentage="6.25%",
            ),
            dict(
                citation="[E02]", view="SCP", measurement="measure_faz_area", status="inconclusive"
            ),
        ]
        self.report = "DCP FAZ covers 6.25% [E01]. SCP FAZ is inconclusive [E02]."

    def test_strict_calls(self):
        for raw in [
            "<tool_call>{}</tool_call>",
            "<tool_call>{}",
            '<tool_call>{"name":"measure_faz_area","arguments":{"view":"SCP","view":"DCP"}}</tool_call>',
            '<tool_call>{"name":"measure_faz_area","arguments":{"view":"DCP","path":"a.png"}}</tool_call>',
        ]:
            with self.assertRaises(ValueError):
                calls(raw)

    def test_qc_restricts_menu(self):
        h = self.row["views"][1]["sha256"]
        self.registry["tools"]["OCTA:faz"]["source_qc"][h]["eligible"] = False
        menu = {
            f["function"]["name"]: f["function"]["parameters"]["properties"]["view"]["enum"]
            for f in catalogue(self.row, self.registry)
        }
        self.assertEqual(menu["measure_faz_area"], ["SCP"])
        self.assertEqual(menu["measure_vessel_area"], list(self.roles))

    def test_no_patient_context_or_file_changes(self):
        with self.assertRaises(ValueError):
            protected_images(dict(self.row, clinical=dict(age=10)), self.root)
        (self.root / "CFP.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            protected_images(self.row, self.root)

    def test_citations_are_bound_to_sentence(self):
        self.assertFalse(check_report(self.report, self.feedback))
        for bad in [
            self.report.replace("DCP", "SCP"),
            self.report.replace("E02", "E01"),
            self.report.replace("inconclusive", "verified"),
            self.report + " 10 mm.",
            self.report.replace("6.25%", "6.2%"),
            self.report.replace("FAZ", "vessels"),
            self.report.replace("[E01]", "(E01)"),
            self.report.replace("inconclusive", "inconclusive at 5%"),
        ]:
            self.assertTrue(check_report(bad, self.feedback))
        both = [self.feedback[0], dict(self.feedback[1], status="accepted", percentage="5.99%")]
        self.assertTrue(check_report("DCP FAZ 5.99% [E01]. SCP FAZ 6.25% [E02].", both))

    @staticmethod
    def model(*outputs):
        stream = iter(outputs)

        def generate(history, images, functions, limit):
            return dict(
                raw=next(stream),
                truncated=False,
                tokens=10,
                image_grid_thw=[[1, 2, 2]] * len(images),
            )

        return generate

    def test_stop_has_no_dispatch_or_invented_numbers(self):
        out = self.root / "stop"
        model = self.model("observation", "insufficient quality", "Unable to quantify.")
        ep = episode(self.row, self.root, self.registry, model, None, out)
        self.assertEqual(ep["autonomous_calls"], 0)
        self.assertFalse(ep["errors"])
        verify_case(out, self.row, self.root, self.registry, "live")

    def test_revision_requeries_model_and_recount_fails_closed(self):
        out = self.root / "report"

        def backend(row, action, path):
            mask = np.zeros((8, 8), bool)
            mask[2:4, 2:4] = True
            return measure(action, mask, "accepted", [mask], {}, path)

        def request(role):
            return (
                "<tool_call>"
                + json.dumps({"name": "measure_faz_area", "arguments": {"view": role}})
                + "</tool_call>"
            )

        revised = "DCP FAZ area is 6.25% [E01]."
        model = self.model(
            "observation", request("DCP"), "enough", "DCP FAZ is 99% [E01].", revised
        )
        ep = episode(self.row, self.root, self.registry, model, backend, out)
        self.assertEqual(ep["report"], revised)
        self.assertTrue(ep["initial_errors"])
        self.assertEqual(ep["turns"][-1]["stage"], "revision")
        self.assertFalse(ep["errors"])
        e = ep["evidence"][0]
        self.assertEqual(recount(e), 0.0625)
        with self.assertRaises(ValueError):
            recount(dict(e, value=0.5))
        Path(e["mask_path"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            recount(e)
        with self.assertRaises(ValueError):
            episode(
                self.row,
                self.root,
                self.registry,
                self.model("observation", request("RPCP")),
                backend,
                self.root / "wrong",
            )

    def test_unsupported_return_cannot_get_number(self):
        action = bind_action(
            dict(
                action="acquire",
                role="CFP",
                target="retinal_vessels",
                metric="predicted_vessel_area_fraction",
                observation_id="O1",
                question="test",
                roi=[0, 0, 1, 1],
            ),
            self.row,
        )
        mask = np.ones((4, 4), bool)
        e = measure(action, mask, "accepted", [mask], {}, self.root / "gate")
        self.assertIsNone(recount(e))
        with self.assertRaises(ValueError):
            recount(dict(e, value=1.0))
