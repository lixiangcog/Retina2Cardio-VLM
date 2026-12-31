"""Run unconstrained generation on a held-out phantom from chain_gpu.py."""

import argparse
import json
from pathlib import Path

from retina2cardio.cohort import cohort, eligible, records
from retina2cardio.evidence import decode, run_episode
from retina2cardio.tools import SpecialistBackend
from retina2cardio.vl import VLPolicy


class FreeDecoder(VLPolicy):
    synthetic_fixture = True

    def __call__(self, stage, row, state):
        result = super().__call__(stage, row, state)
        print(
            stage,
            len(self.last_response_ids),
            "tokens, truncated",
            self.last_response_truncated,
            flush=True,
        )
        return result


class QuestionDecoder(FreeDecoder):
    """Fixed, label-independent request. No changes to decoding or validation."""

    def _prompt(self, stage, row, state):
        task = (
            "Synthetic engineering test. A specialist prediction already exists for this grid. "
            "Request a measurement of the full-field SCP retinal vessel area fraction. "
            "No clinical interpretation is needed."
        )
        if stage == "draft":
            return (
                super()._prompt(stage, row, state)
                + "\n"
                + task
                + " State the measurement question in one sentence."
            )
        if stage == "plan":
            return (
                "<image>\n"
                + task
                + "\nAvailable tools: "
                + json.dumps(state["available_tools"])
                + "\nPreliminary note: "
                + state["draft"]
                + "\nThe requested tool measures an existing binary prediction. Use this tool even when the raw grid is unreadable."
                + "\nWrite one tool request as JSON using exactly the fields "
                'action ("acquire"), observation_id (e.g. "O1"), question, role, target, metric and roi. '
                "Use the exact target and metric names from the catalog. All seven keys are mandatory. "
                'Include "roi":[0,0,1,1] explicitly as the full field.'
            )
        return super()._prompt(stage, row, state) + (
            "\nSynthetic grid check. State the SCP area fraction with the exact returned number "
            "and [E01] in the report string, even if the preliminary note was inconclusive. "
            "Use a neutral screening probability for this non-clinical test. No clinical claims. "
            "All three top-level keys are required. Return exactly this JSON structure, replacing "
            "the placeholders with the actual values from the tool response. "
            '{"report":"[E01] SCP area fraction: <decimal>.","screening_probability":0.5,'
            '"claims":[{"observation_id":"<observation_id>","disposition":"revise",'
            '"evidence_id":"<evidence_id>","metric":"<metric>","value":<decimal>,"unit":"<unit>",'
            '"interpretation":"descriptive_only"}]}'
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--checkpoint", choices=["sft", "final"], default="final")
    p.add_argument("--output", type=Path)
    p.add_argument("--question", action="store_true")
    args = p.parse_args()
    root = args.work.resolve()
    out = root / "output"
    cfg = decode((out / "run.json").read_text())["config"]
    registry = decode(Path(cfg["registry"]).read_text())
    backend = SpecialistBackend(root, registry, out)
    row = next(iter(cohort(root, records(cfg["images"]))["test"].values()))
    decoder = QuestionDecoder if args.question else FreeDecoder
    policy = decoder(
        cfg["base"],
        cfg["cfp"],
        out / "aligned.pt",
        root,
        adapter=str(out / args.checkpoint),
        nf4=cfg["nf4"],
    )
    ep = run_episode(
        row,
        policy,
        backend,
        args.output or out / (("question_" if args.question else "free_") + args.checkpoint),
        max_calls=1 if args.question else 3,
        tools=eligible(row, registry),
    )
    print([(t["stage"], len(t["response_ids"]), t.get("error")) for t in ep["turns"]])
    print("Calls", len(ep["evidence"]), "QC", ep["report_qc"])
    if not ep["report_qc"]:
        raise SystemExit(ep["report_error"])
    if args.question:
        if len(ep["evidence"]) != 1:
            raise SystemExit("Expected one measurement")
        e = ep["evidence"][0]
        assert e["role"] == "SCP" and e["metric"] == "predicted_vessel_area_fraction"
        assert e["request"]["roi"] == [0, 0, 1, 1] and e["value"] is not None
        assert ep["report"]["claims"][0]["value"] == e["value"]
        assert str(e["value"]) in ep["report"]["report"]


if __name__ == "__main__":
    main()
