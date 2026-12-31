"""Native Qwen3-VL function calling over actual views and source-bound specialists."""

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image

from .cohort import eligible
from .evidence import bind_action, decode, dump, sha_file, source_key, validate_action
from .inputs import validate

FUNCTIONS = {
    "measure_vessel_area": (
        "retinal_vessels",
        "predicted_vessel_area_fraction",
        "Measure the percentage of the full analysis grid covered by segmented retinal vessels in a selected view.",
    ),
    "measure_faz_area": (
        "faz",
        "predicted_faz_area_fraction",
        "Measure foveal avascular zone area as a percentage of the analysis grid in a macular OCTA layer.",
    ),
}
SYSTEM = (
    "You are reviewing retinal imaging for a research study. Use only the supplied images and actual "
    "tool returns. Do not infer a diagnosis, normal range, physical area or clinical risk from mask "
    "fractions. Never invent a measurement. Do not infer laterality or assume acquisition matching."
)
DECIDE = (
    "Select the retinal measurements most useful for checking your preliminary findings. "
    "Choose the most informative single function and view based on these images. "
    "Give a brief image-based justification and make only one call now. Wait for its "
    "result before considering another call. If no available measurement is relevant, "
    "explain why and stop. Do not write the report yet."
)
TASK = (
    "Write a concise retinal imaging report for cardiovascular screening research, in free "
    "English prose under 150 words. Use the observed images and actual returned evidence. "
    "For each accepted measurement name its view and structure, quote its displayed percentage "
    "exactly with the bracketed evidence ID. Mention each inconclusive result with its ID, "
    "without assigning a value. Use a separate sentence per result. Each such sentence "
    "must include the exact view code, the citation in square brackets and either the "
    "exact percentage or the word inconclusive. Explain limitations. No other numbers, "
    "diagnosis or advice."
)


def catalogue(row, registry):
    allowed = eligible(row, registry)
    tools = []
    for name, (target, _, description) in FUNCTIONS.items():
        roles = [
            v["role"]
            for v in row["views"]
            if (v["role"], target) in allowed and (target != "faz" or v["role"] in ("DCP", "SCP"))
        ]
        if roles:
            tools.append(
                dict(
                    type="function",
                    function=dict(
                        name=name,
                        description=description,
                        parameters=dict(
                            type="object",
                            properties={"view": dict(type="string", enum=roles)},
                            required=["view"],
                            additionalProperties=False,
                        ),
                    ),
                )
            )
    return tools


def calls(text):
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
    if len(blocks) != text.count("<tool_call>") or len(blocks) != text.count("</tool_call>"):
        raise ValueError("Incomplete tool call")
    actions = []
    for block in blocks:
        obj = decode(block.strip())
        if (
            set(obj) != {"name", "arguments"}
            or obj["name"] not in FUNCTIONS
            or not isinstance(obj["arguments"], dict)
            or set(obj["arguments"]) != {"view"}
        ):
            raise ValueError("Invalid function or arguments")
        actions.append((obj["name"], obj["arguments"]["view"]))
    return actions


class Native:
    def __init__(self, base, nf4):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, BitsAndBytesConfig

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
            base, local_files_only=True, min_pixels=128 * 32 * 32, max_pixels=384 * 32 * 32
        )
        kwargs = dict(
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        if nf4:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        if torch.cuda.device_count() > 1:
            kwargs.update(device_map="balanced")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(base, **kwargs).eval()
        self.model.requires_grad_(False)

    def __call__(self, history, images, tools, limit):
        proc = self.processor
        text = proc.apply_chat_template(
            history, tools=tools, tokenize=False, add_generation_prompt=True
        )
        data = proc(text=[text], images=images, return_tensors="pt")
        if len(data.image_grid_thw) != len(images):
            raise ValueError("Incomplete native image pack")
        data = data.to(self.model.device)
        self.model.model.rope_deltas = None
        with self.torch.inference_mode():
            seq = self.model.generate(
                **data,
                max_new_tokens=limit,
                do_sample=False,
                use_cache=True,
                temperature=None,
                top_p=None,
                top_k=None,
            )[0, data.input_ids.size(1) :]
        eos = self.model.generation_config.eos_token_id
        raw = proc.tokenizer.decode(seq, skip_special_tokens=True).strip()
        return dict(
            raw=raw,
            tokens=len(seq),
            truncated=int(seq[-1]) not in ([eos] if isinstance(eos, int) else eos),
            image_grid_thw=data.image_grid_thw.tolist(),
        )


def protected_images(row, root):
    validate(row)
    if row["clinical"] or row["biomarker_evidence"] or row["prompt"] != "<image>":
        raise ValueError("Use only a plain image request with no additional context")
    images = []
    for v in row["views"]:
        p = (root / v["path"]).resolve()
        if not p.is_relative_to(root.resolve()) or sha_file(p) != v["sha256"]:
            raise ValueError("Image binding changed")
        with Image.open(p) as image:
            images.append(image.convert("RGB"))
    return images


def check_report(report, feedback):
    """Check literal numeric support. Leave diagnostic interpretation to human review."""
    errors = []
    if not report.strip() or "<tool_call>" in report:
        errors.append("missing_report")
    parts = re.split(r"(?<=[.!?])\s+|\n", report)
    for e in feedback:
        cited = [part for part in parts if e["citation"] in part]
        if len(cited) != 1:
            errors.append("missing_or_repeated_citation")
            continue
        sentence = cited[0]
        views = set(re.findall(r"\b(?:CFP|DCP|SCP|RPCP)\b", sentence))
        if views != {e["view"]}:
            errors.append("view_mismatch")
        if len(re.findall(r"\[E\d+\]", sentence)) != 1:
            errors.append("separate_citations")
        if e["measurement"] == "measure_faz_area":
            pattern = r"\b(?:faz|foveal avascular zone)\b"
        else:
            pattern = r"vessel|vascular (?:area|density|coverage)"
        if not re.search(pattern, sentence, re.I):
            errors.append("structure_mismatch")
        failed = bool(re.search(r"\binconclusive\b", sentence, re.I))
        if failed != (e["status"] == "inconclusive"):
            errors.append("status_mismatch")
        percents = re.findall(r"(?<![\d.])\d+(?:\.\d+)?%", sentence)
        if percents != ([e["percentage"]] if e.get("percentage") else []):
            errors.append("measurement_mismatch")
    if sorted(re.findall(r"\[E\d+\]", report)) != sorted(e["citation"] for e in feedback):
        errors.append("unexpected_citation")
    remainder = re.sub(r"\[E\d+\]", "", report)
    for e in feedback:
        if e.get("percentage"):
            remainder = remainder.replace(e["percentage"], "", 1)
    if re.search(r"[\d%]", remainder):
        errors.append("unverified_number")
    return errors


def episode(row, root, registry, model, backend, out):
    images = protected_images(row, root)
    tools = catalogue(row, registry)
    if not tools:
        raise ValueError("No eligible specialists")
    allowed = {
        t["function"]["name"]: t["function"]["parameters"]["properties"]["view"]["enum"]
        for t in tools
    }
    out.mkdir(parents=True, exist_ok=False)
    content = []
    for v in row["views"]:
        content.extend([dict(type="text", text=v["role"] + "\n"), dict(type="image")])
    content.append(
        dict(
            type="text",
            text="Briefly assess image quality and visible findings in these supplied CFP and OCTA images. Give a preliminary observation in at most 50 words, no numbers.",
        )
    )
    history = [dict(role="system", content=SYSTEM), dict(role="user", content=content)]
    evidence = []
    feedback = []
    turns = []

    def generate(stage, functions, limit):
        t = model(history, images, functions, limit)
        turns.append(dict(stage=stage, **t))
        dump(out / f"turn_{len(turns)}.json", turns[-1])
        print(stage, t["tokens"], "tokens", flush=True)
        if t["truncated"] or not t["raw"]:
            raise ValueError("Truncated or empty generation")
        return t["raw"]

    draft = generate("draft", None, 250)
    history.extend([dict(role="assistant", content=draft), dict(role="user", content=DECIDE)])
    while len(evidence) < 3:
        used = {(e["role"], e["target"]) for e in evidence}
        remaining = []
        for item in tools:
            item = copy.deepcopy(item)
            name = item["function"]["name"]
            param = item["function"]["parameters"]["properties"]["view"]
            param["enum"] = [v for v in param["enum"] if (v, FUNCTIONS[name][0]) not in used]
            if param["enum"]:
                remaining.append(item)
        if not remaining:
            break
        raw = generate("decision", remaining, 350)
        requested = calls(raw)
        if not requested:
            history.append(dict(role="assistant", content=raw))
            break
        if len(requested) != 1:
            raise ValueError("Expected one tool request per turn")
        history.append(dict(role="assistant", content=raw))
        for name, role in requested:
            if role not in allowed.get(name, []):
                raise ValueError("Ineligible source or function")
            target, metric, desc = FUNCTIONS[name]
            idx = len(evidence) + 1
            action = bind_action(
                dict(
                    action="acquire",
                    observation_id=f"O{idx}",
                    role=role,
                    target=target,
                    metric=metric,
                    roi=[0, 0, 1, 1],
                    question=desc,
                ),
                row,
            )
            validate_action(action, row, evidence)
            path = out / f"E{idx:02d}"
            dump(out / f"request_{idx}.json", dict(action=action, row=row))
            print("invoke", name, role, flush=True)
            e = backend(row, action, path)
            receipt = Path(e["measurement_receipt"])
            if (
                e["request"] != action
                or e["source_sha256"] != action["source_sha256"]
                or e["tool_receipt_sha256"] != sha_file(receipt)
                or any(e.get(k) != v for k, v in decode(receipt.read_text()).items())
            ):
                raise ValueError("Unbound tool response")
            e["evidence_id"] = path.name
            evidence.append(e)
            result = dict(
                citation=f"[{path.name}]", view=role, measurement=name, status="inconclusive"
            )
            if e["status"] == "accepted" and e["technical_gate"] is None and e["value"] is not None:
                result.update(status="accepted", percentage=f"{100 * e['value']:.2f}%")
            feedback.append(result)
            print("return", result["status"], flush=True)
            history.append(dict(role="tool", content=json.dumps(result)))
        if len(evidence) < 3:
            history.append(
                dict(
                    role="user",
                    content=f"Up to {3 - len(evidence)} further distinct calls are available. "
                    "If more evidence would help, make ONE call and wait. Otherwise say you are finished.",
                )
            )
    history.append(dict(role="user", content=TASK))
    raw = generate("report", None, 620)
    errors = check_report(raw, feedback)
    initial_errors = errors
    if errors:
        history.extend(
            [
                dict(role="assistant", content=raw),
                dict(
                    role="user",
                    content="Revise your report using only the same returned evidence. "
                    "The citation checks failed for "
                    + ", ".join(sorted(set(errors)))
                    + ". "
                    + TASK,
                ),
            ]
        )
        raw = generate("revision", None, 620)
        errors = check_report(raw, feedback)
    result = dict(
        initial_errors=initial_errors,
        input_source_key=source_key(row),
        turns=turns,
        evidence=evidence,
        feedback=feedback,
        report=raw,
        errors=errors,
        labels_loaded=False,
        clinical_quality_verified=False,
        autonomous_calls=len(evidence),
        accepted=sum(e["status"] == "accepted" for e in feedback),
    )
    dump(out / "episode.json", result)
    return result


def isolated(root, registry, device):
    def execute(row, action, path):
        request = path.parent / f"request_{int(path.name[1:])}.json"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        with (path.parent / (path.name + ".log")).open("x") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "retina2cardio.tool",
                    "--request",
                    str(request),
                    "--image-root",
                    str(root),
                    "--registry",
                    str(registry),
                    "--output",
                    str(path),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        return decode((path / "tool_return.json").read_text())

    return execute


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "registry", "image-root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--requests", nargs="+", type=Path, required=True)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--tool-gpu", help="CUDA device list for fresh specialist execution")
    selection.add_argument(
        "--stored-masks", action="store_true", help="Recompute from verified historical masks only"
    )
    p.add_argument("--nf4", action="store_true")
    args = p.parse_args()
    registry = decode(args.registry.read_text())
    if args.stored_masks:
        from functools import partial
        from .mask_store import stored

        backend = partial(stored, registry, args.image_root)
    else:
        if any(t.get("returned_masks") for t in registry["tools"].values()):
            raise ValueError("Supply a live registry without stored returns")
        backend = isolated(args.image_root, args.registry, args.tool_gpu)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        mode="stored" if args.stored_masks else "live",
        nf4=args.nf4,
        registry_sha256=sha_file(args.registry),
        model_config_sha256=sha_file(args.base / "config.json"),
        input_sha256=[sha_file(p) for p in args.requests],
        implementation_sha256=sha_file(__file__),
    )
    dump(args.output / "run.json", metadata)
    model = Native(args.base, args.nf4)
    summary = []
    for i, req in enumerate(args.requests, 1):
        result = episode(
            decode(req.read_text()), args.image_root, registry, model, backend, args.output / str(i)
        )
        summary.append({k: result[k] for k in ("autonomous_calls", "accepted", "errors")})
        print(i, summary[-1], flush=True)
    dump(
        args.output / "summary.json",
        dict(results=summary, **metadata),
    )
    if any(x["errors"] for x in summary):
        raise SystemExit("One or more reports failed the evidence checks")


if __name__ == "__main__":
    main()
