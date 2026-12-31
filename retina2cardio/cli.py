"""Run a single research episode. No reference reports or labels are required."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .evidence import dump, run_episode
from .inputs import validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "image-root", "checkpoint", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--base", help="Local Qwen3-VL-8B-Instruct directory")
    p.add_argument("--cfp", help="RETFound CFP weights")
    p.add_argument("--octa", help="Aligned OCTA export")
    p.add_argument("--nf4", action="store_true", help="Use 4-bit language weights")
    p.add_argument("--report-gpus", default="0")
    p.add_argument("--tool-gpu")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--registry", type=Path, help="Local specialist registry with QC receipts")
    group.add_argument("--no-tools", action="store_true", help="Explicit no-AVR baseline")
    a = p.parse_args()
    row = json.loads(a.request.read_text())
    validate(row)
    if a.output.exists():
        p.error("Choose a new output directory")
    tools = set()
    if a.registry:
        catalog = json.loads(a.registry.read_text())["tools"]
        tools = {
            (v["role"], key.split(":")[1])
            for key, entry in catalog.items()
            for v in row["views"]
            if key.startswith(v["modality"] + ":")
            and entry.get("source_qc", {}).get(v["sha256"], {}).get("eligible") is True
        }
        if not tools:
            p.error("Registry has no eligible specialists for this request")
    devices = a.report_gpus.split(",")
    legacy = not any((a.base, a.cfp, a.octa)) and (a.checkpoint / "cad_run_config.json").is_file()
    if legacy and (len(devices) != 2 or a.nf4):
        p.error("Legacy text checkpoints require --report-gpus 0,1 without --nf4")
    if not legacy and (not a.base or not a.cfp or not a.octa or len(devices) != 1):
        p.error("Specify --base, --cfp, --octa and one report GPU for Qwen3-VL")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.report_gpus
    if legacy:
        from .policy import ReportPolicy

        print("Using legacy text Qwen3 checkpoint", file=sys.stderr)
        policy = ReportPolicy(a.checkpoint, a.image_root)
    else:
        from .vl import VLPolicy

        policy = VLPolicy(a.base, a.cfp, a.octa, a.image_root, adapter=a.checkpoint, nf4=a.nf4)

    def backend(request, action, path):
        file = path.parent / (path.name + "_request.json")
        dump(file, dict(row=request, action=action))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.tool_gpu or a.report_gpus)
        with path.parent.joinpath(path.name + "_tool.log").open("x") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "retina2cardio.tool",
                    "--request",
                    str(file),
                    "--image-root",
                    str(a.image_root),
                    "--registry",
                    str(a.registry),
                    "--output",
                    str(path),
                ],
                env=env,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return json.loads((path / "tool_return.json").read_text())

    result = run_episode(row, policy, backend, a.output, tools=tools)
    print(
        json.dumps(
            dict(
                episode=str(a.output / "episode.json"),
                tools_configured=bool(tools),
                structured_report_valid=result["report_qc"] is not None,
                clinical_quality_verified=False,
            )
        )
    )
    if (
        result["report_qc"] is None
        or result["invalid_actions"]
        or any(t.get("truncated") for t in result["turns"])
    ):
        raise SystemExit("Invalid or truncated episode. Inspect episode.json.")


if __name__ == "__main__":
    main()
