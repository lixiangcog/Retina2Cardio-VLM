"""Report-guided visual evidence acquisition, independent of clinical labels.

An executable interaction contract, NOT a claim that a policy has been trained.
The policy proposes questions/actions; dedicated tools return real masks; only
deterministic measurements enter report claims. Diagnostic rewards are calculated separately during training.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from retina2cardio.inputs import source_key, validate

ROLES = ("CFP", "DCP", "SCP", "RPCP", "OCTA_UNKNOWN")

VERSION = "retinal_avr_v2"
TARGETS = {
    "retinal_vessels": {
        "roles": ROLES,
        "metrics": [
            "predicted_vessel_area_fraction",
            "predicted_centerline_fraction",
            "predicted_width_proxy_mean_grid_px",
            "vessel_dt_median_px",
            "skeleton_over_diagonal",
        ],
    },
    "faz": {
        "roles": ("DCP", "SCP"),
        "metrics": ["predicted_faz_area_fraction", "predicted_faz_perimeter_over_sqrt_area"],
    },
    "optic_disc": {"roles": ("CFP",), "metrics": ["predicted_disc_area_fraction"]},
}
LIMITATION = (
    "Algorithmic mask geometry only; historical layer mapping is not independently "
    "device-verified. No physical calibration or normal reference interval is available. "
    "These observations cannot independently diagnose CAD."
)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def decode(text):
    # No extracting a convenient JSON substring or silently repairing actions.
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate JSON keys")
        return dict(items)

    def reject(value):
        raise ValueError("Nonfinite JSON number")

    value = json.loads(text, object_pairs_hook=unique, parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError("One JSON object required")
    return value


def request_key(action):
    return json.dumps({k: action[k] for k in ("role", "target", "metric", "roi")}, sort_keys=True)


def available_targets(row):
    """Intersect anatomical tool permissions with the supplied original views."""
    roles = {v["role"] for v in row["views"]}
    return {
        name: dict(target, roles=[r for r in target["roles"] if r in roles])
        for name, target in TARGETS.items()
        if roles.intersection(target["roles"])
    }


def bind_action(action, row):
    """A role names exactly one supplied source. Never override a supplied digest."""
    if action.get("action") == "acquire" and "source_sha256" not in action:
        views = [v for v in row["views"] if v["role"] == action.get("role")]
        if len(views) != 1:
            raise ValueError("Requested role does not name one source")
        return dict(action, source_sha256=views[0]["sha256"])
    return action


def validate_action(action, row, evidence, max_calls=3):
    if action.get("action") == "finish":
        if (
            set(action) != {"action", "reason"}
            or not isinstance(action["reason"], str)
            or not action["reason"].strip()
        ):
            raise ValueError("Explicit stop reason required")
        return
    required = {
        "action",
        "observation_id",
        "question",
        "role",
        "source_sha256",
        "target",
        "metric",
        "roi",
    }
    if set(action) != required or action["action"] != "acquire":
        raise ValueError("Invalid acquisition schema")
    if len(evidence) >= max_calls:
        raise ValueError("Acquisition budget exhausted")
    if not all(
        isinstance(action[k], str) and action[k].strip() for k in ("observation_id", "question")
    ):
        raise ValueError("A report observation and a question are required")
    target = available_targets(row).get(action["target"])
    if (
        not target
        or action["role"] not in target["roles"]
        or action["metric"] not in target["metrics"]
    ):
        raise ValueError("Wrong target/layer/metric; RPCP is not a macular FAZ input")
    view = next((v for v in row["views"] if v["role"] == action["role"]), None)
    if view is None:
        raise ValueError("Requested layer was not supplied")
    if action["source_sha256"] != view["sha256"]:
        raise ValueError("Hidden/other source image requested")
    roi = action["roi"]
    if (
        not isinstance(roi, list)
        or len(roi) != 4
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in roi)
    ):
        raise ValueError("ROI must be four finite normalized coordinates")
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("Invalid normalized ROI")
    if any(e["request_key"] == request_key(action) for e in evidence):
        raise ValueError("Repeated acquisition does not create new evidence")


def policy_prompt(stage, row, state):
    validate(row)
    order = ", ".join(v["role"] for v in row["views"])
    unknown = any(v["role"] == "OCTA_UNKNOWN" for v in row["views"])
    layer_note = (
        " OCTA_UNKNOWN is one supplied flow-en-face image with unverified layer identity. "
        "Do not infer DCP/SCP/RPCP, request macular FAZ, or imply three OCTA layers are available."
        if unknown
        else ""
    )
    # Never serialize clinical dictionaries, source paths, receipt paths or training labels.
    observations = [
        {
            k: e[k]
            for k in (
                "evidence_id",
                "role",
                "target",
                "metric",
                "value",
                "unit",
                "status",
                "technical_gate",
            )
        }
        for e in state["evidence"]
    ]
    for obs, e in zip(observations, state["evidence"]):
        obs["observation_id"] = e["request"]["observation_id"]
        obs["question"] = e["request"]["question"]
        obs["roi"] = e["request"]["roi"]
    common = (
        "<image>\nOrdered supplied images: "
        + order
        + ". "
        + layer_note
        + "CFP means color fundus photograph. OCTA layers DCP, SCP and RPCP denote deep, "
        "superficial and radial peripapillary capillary plexuses. Comment only on supplied views. "
        + LIMITATION
        + "\nAvailable tools: "
        + json.dumps(state.get("available_tools", available_targets(row)))
        + "\nInitial report: "
        + json.dumps(state.get("draft"), ensure_ascii=False)
        + "\nActual tool returns: "
        + json.dumps(observations, ensure_ascii=False)
    )
    if stage == "draft":
        return common + (
            "\nIn two short sentences, describe image evaluability and one observation to verify. "
            "If the images are uninterpretable, state this explicitly. Do not invent measurements "
            "or presume normality. Maximum 60 words."
        )
    if stage == "plan":
        previous = [request_key(e["request"]) for e in state["evidence"]]
        return common + (
            "\nReturn one JSON decision. Acquire evidence only for an unresolved visual question. "
            "For acquisition provide exactly action (acquire), observation_id (e.g. O1), question "
            "(an explicit question), role, target, metric and roi (a normalized rectangle "
            "[x0,y0,x1,y1], full image [0,0,1,1]). Choose role, target and metric from available tools. "
            "Do not adjust the region to make results abnormal. Remaining calls: "
            + str(state.get("max_calls", 3) - len(previous))
            + ". These requests were already answered and are forbidden: "
            + json.dumps(previous)
            + '. If no distinct question remains, finish with {"action":"finish","reason":"specific reason"}.'
        )
    if stage != "report":
        raise ValueError("Unknown policy stage")
    instructions = (
        "Write the final report now. Return one JSON object with exactly THREE mandatory keys. "
        "Write report FIRST as a nonempty string with four sections (Imaging findings, Evidence, "
        "CAD screening, Limitations). Cite each tool result in the text by its actual ID in square "
        "brackets, for example [E01]. Distinguish observations from measurements. Explain uncertainty "
        "and any revisions. Do not infer normality or a diagnosis. screening_probability is a "
        "research estimate from 0 to 1. claims is a list with exactly one item for every tool return."
    )
    if not observations:
        return (
            common
            + "\n"
            + instructions
            + (
                ' There are no measurements. Use {"report":"...","screening_probability":0.5,"claims":[]}. '
                "Replace the example text and probability with your own. Never invent evidence."
            )
        )
    citations = " ".join("[" + e["evidence_id"] + "]" for e in observations)
    return (
        common
        + "\n"
        + instructions
        + (
            " Keep the report under 100 words. Begin the report string with these literal citations: "
            + citations
            + ". For each claim provide exactly observation_id, disposition, evidence_id, metric, value, "
            'unit and interpretation ("descriptive_only"). Copy IDs, metric, value and unit exactly '
            "from tool returns. For unmeasurable evidence use disposition uncertain and null metric, "
            "value and unit. Allowed dispositions: retain, revise, remove, uncertain. "
            "For each retained measurement include the exact decimal value beside its citation "
            "in the report text. Screening probability and mask fractions are different quantities. "
            "Return one complete JSON object without markdown or instructions."
        )
    )


def measure(action, mask, status, trace, provenance, out, *, valid_field=None, scan_mm=None):
    """Persist actual masks, ROI, revisions and a reproducible pixel statistic."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result = dict(
        execution_ok=bool(trace) and status != "invalid_action",
        request_key=request_key(action),
        request=copy.deepcopy(action),
        source_sha256=action["source_sha256"],
        role=action["role"],
        target=action["target"],
        status=status,
        metric=action["metric"],
        value=None,
        unit="fraction",
        technical_gate=None,
        clinical_measurement=False,
        physical_calibration_verified=False,
        independently_validated_mask=False,
        tool=provenance,
        limitation=LIMITATION,
        measurement_scope="whole_image_grid"
        if action["roi"] == [0, 0, 1, 1]
        else "rectangular_ROI",
        corrected=False,
        mask_sha256=None,
        mask_steps=[],
        initial_mask_sha256=None,
    )
    if mask is None:
        result["technical_gate"] = status
    else:
        if mask.dtype != bool or mask.ndim != 2:
            raise ValueError("Boolean mask required")
        if status == "accepted" and not trace:
            raise ValueError("Accepted agent mask requires actual returned-mask history")
        if trace and not np.array_equal(trace[-1], mask):
            raise ValueError("Final mask differs from recorded last tool return")
        for i, item in enumerate(trace):
            if item.shape != mask.shape or item.dtype != bool:
                raise ValueError("Trace shape differs")
            p = out / f"mask_step_{i:02d}.png"
            Image.fromarray(item.astype(np.uint8) * 255).save(p)
            result["mask_steps"].append(dict(path=str(p.resolve()), sha256=sha_file(p)))
        final = out / "final_mask.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(final)
        result.update(
            mask_path=str(final.resolve()), mask_sha256=sha_file(final), grid_hw=list(mask.shape)
        )
        if trace:
            result["initial_mask_sha256"] = result["mask_steps"][0]["sha256"]
            result["corrected"] = any(not np.array_equal(trace[0], t) for t in trace[1:])
        h, w = mask.shape
        x0, y0, x1, y1 = action["roi"]
        bounds = [
            int(math.floor(x0 * w)),
            int(math.floor(y0 * h)),
            int(math.ceil(x1 * w)),
            int(math.ceil(y1 * h)),
        ]
        roi = np.zeros_like(mask)
        roi[bounds[1] : bounds[3], bounds[0] : bounds[2]] = True
        if valid_field is not None:
            if valid_field.shape != mask.shape or valid_field.dtype != bool:
                raise ValueError("Expected a Boolean valid field on the mask grid")
            roi &= valid_field
            result.update(measurement_scope="valid_field_intersection")
        if not roi.any():
            raise ValueError("Empty analysis region")
        rp = out / "measurement_roi.png"
        Image.fromarray(roi.astype(np.uint8) * 255).save(rp)
        result.update(
            roi_path=str(rp.resolve()),
            roi_sha256=sha_file(rp),
            roi_pixel_bounds=bounds,
            roi_pixel_count=int(roi.sum()),
            calculator_version=VERSION,
        )
        gate = None
        if not mask.any():
            gate = "empty_mask"
        elif action["target"] == "retinal_vessels" and mask.mean() > 0.45:
            gate = "dense_region_not_vessels"
        elif action["target"] != "retinal_vessels":
            from scipy.ndimage import label

            if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                gate = "region_border_contact"
            elif label(mask, np.ones((3, 3)))[1] != 1:
                gate = "disconnected_region"
            elif (mask & ~roi).any():
                gate = "region_clipped_by_measurement_ROI"
        result["technical_gate"] = gate or (None if status == "accepted" else status)
        if result["technical_gate"] is None:
            result.update(
                value=float((mask & roi).sum() / roi.sum()),
                foreground_pixels=int((mask & roi).sum()),
            )
            if action["target"] == "faz" and scan_mm is not None:
                if len(scan_mm) != 2 or not all(
                    type(x) in (int, float) and 0 < x < math.inf for x in scan_mm
                ):
                    raise ValueError("Require verified scan width and height in mm")
                result.update(
                    scan_mm=list(scan_mm),
                    physical_calibration_verified=True,
                    faz_area_mm2=float(mask.sum() * math.prod(scan_mm) / (h * w)),
                )
            if action["metric"] == "vessel_dt_median_px":
                from scipy.ndimage import distance_transform_edt

                values = distance_transform_edt(mask)[mask & roi]
                if values.size:
                    result.update(value=float(np.median(values)), unit="resampled_grid_px")
                else:
                    result.update(value=None, technical_gate="no_vessels_in_ROI")
            elif action["metric"] in (
                "predicted_centerline_fraction",
                "predicted_width_proxy_mean_grid_px",
                "skeleton_over_diagonal",
            ):
                from scipy.ndimage import distance_transform_edt

                from retina2cardio.segmentation.metrics import skeletonize

                center = skeletonize(mask) & roi
                if not center.any():
                    result.update(value=None, technical_gate="no_centerline_in_ROI")
                elif action["metric"] == "predicted_centerline_fraction":
                    result["value"] = float(center.sum() / roi.sum())
                elif action["metric"] == "skeleton_over_diagonal":
                    diagonal = math.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1])
                    result.update(
                        value=float(center.sum() / diagonal), unit="dimensionless_pixel_grid"
                    )
                else:
                    result.update(
                        value=float((2 * distance_transform_edt(mask))[center].mean()),
                        unit="resampled_grid_px",
                    )
            elif action["metric"] == "predicted_faz_perimeter_over_sqrt_area":
                padded = np.pad(mask.astype(np.int8), 1)
                perimeter = (
                    np.abs(np.diff(padded, axis=0)).sum() + np.abs(np.diff(padded, axis=1)).sum()
                )
                result.update(
                    value=float(perimeter / np.sqrt(mask.sum())), unit="dimensionless_pixel_grid"
                )
    dump(out / "measurement.json", result)
    result["tool_receipt_sha256"] = sha_file(out / "measurement.json")
    result["measurement_receipt"] = str((out / "measurement.json").resolve())
    return result


def validate_report(report, evidence):
    if not isinstance(report, dict) or set(report) != {"screening_probability", "claims", "report"}:
        raise ValueError("Invalid report schema")
    p = report["screening_probability"]
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Invalid probability")
    if not isinstance(report["report"], str) or not report["report"].strip():
        raise ValueError("Empty report")
    if not isinstance(report["claims"], list):
        raise ValueError("Claims must be a list")
    by_id = {e["evidence_id"]: e for e in evidence}
    cited = set()
    for c in report["claims"]:
        if set(c) != {
            "observation_id",
            "disposition",
            "evidence_id",
            "metric",
            "value",
            "unit",
            "interpretation",
        }:
            raise ValueError("Invalid claim schema")
        e = by_id.get(c["evidence_id"])
        if e is None or c["observation_id"] != e["request"]["observation_id"]:
            raise ValueError("Claim/source mismatch")
        if c["evidence_id"] in cited:
            raise ValueError("Repeated claim")
        cited.add(c["evidence_id"])
        if c["disposition"] not in ("retain", "revise", "remove", "uncertain"):
            raise ValueError("Invalid revision")
        if c["interpretation"] != "descriptive_only":
            raise ValueError("Unsupported clinical normality inference")
        if c["value"] is None:
            if (
                c["metric"] is not None
                or c["unit"] is not None
                or c["disposition"] not in ("remove", "uncertain")
            ):
                raise ValueError("Uncertainty must not imply a measurement")
        elif (
            e["status"] != "accepted"
            or e["technical_gate"] is not None
            or type(c["value"]) not in (int, float)
            or not math.isfinite(c["value"])
            or c["value"] != e["value"]
            or c["metric"] != e["metric"]
            or c["unit"] != e["unit"]
        ):
            raise ValueError("Unaccepted, invented or misquoted measurement")
        if "[" + c["evidence_id"] + "]" not in report["report"]:
            raise ValueError("Missing visible evidence citation")
    if cited != set(by_id):
        raise ValueError("Tool results must be addressed, including failures")
    # This checks structured facts, not every semantic statement in free text.
    return dict(structured_claims_verified=True, free_text_clinical_review_complete=False)


def run_episode(row, policy, backend, output, max_calls=3, tools=None):
    if not 0 <= max_calls <= 3:
        raise ValueError("Expected an acquisition budget between zero and three")
    validate(row)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    state = dict(evidence=[], max_calls=max_calls)
    turns = []
    stop = "budget"
    invalid = 0

    def record(stage, raw):
        turn = dict(stage=stage, state=copy.deepcopy(state), raw=raw)
        if hasattr(policy, "last_response_ids"):
            turn.update(
                response_ids=list(policy.last_response_ids),
                truncated=policy.last_response_truncated,
            )
        turns.append(turn)

    catalog = available_targets(row)
    if tools is not None:
        for name, item in catalog.items():
            item["roles"] = [role for role in item["roles"] if (role, name) in tools]
        catalog = {k: v for k, v in catalog.items() if v["roles"]}
    state["available_tools"] = catalog
    raw = policy("draft", row, copy.deepcopy(state))
    record("draft", raw)
    if not isinstance(raw, str) or not raw.strip():
        turns[-1]["error"] = "Empty draft"
        invalid += 1
        stop = "invalid_draft"
    state["draft"] = raw
    for _ in range(max_calls if catalog and not invalid else 0):
        raw = policy("plan", row, copy.deepcopy(state))
        record("plan", raw)
        try:
            action = bind_action(decode(raw), row)
            validate_action(action, row, state["evidence"], max_calls)
            if action["action"] == "acquire" and action["role"] not in catalog.get(
                action["target"], {}
            ).get("roles", []):
                raise ValueError("Tool not available for this view")
        except (ValueError, KeyError, TypeError) as exc:
            invalid += 1
            stop = "invalid_action"
            turns[-1]["error"] = str(exc)
            break
        if action["action"] == "finish":
            stop = action["reason"]
            break
        index = len(state["evidence"]) + 1
        response = backend(row, action, output / f"E{index:02d}")
        if response.get("request") != action or any(
            response.get(k) != action[k] for k in ("role", "source_sha256", "target", "metric")
        ):
            raise ValueError("Specialist returned evidence for another request")
        receipt = response["measurement_receipt"]
        if sha_file(receipt) != response["tool_receipt_sha256"]:
            raise ValueError("Measurement receipt changed")
        if any(response.get(k) != v for k, v in json.loads(Path(receipt).read_text()).items()):
            raise ValueError("Specialist response differs from receipt")
        response["evidence_id"] = f"E{index:02d}"
        state["evidence"].append(response)
    raw = policy("report", row, copy.deepcopy(state))
    record("report", raw)
    report = None
    qc = None
    error = None
    try:
        report = decode(raw)
        qc = validate_report(report, state["evidence"])
    except (ValueError, KeyError, TypeError) as exc:
        error = str(exc)
        report = None
    if invalid or any(t.get("truncated") for t in turns):
        qc = None
        error = error or "Invalid action or truncated trajectory"
    result = dict(
        schema=VERSION,
        id=row["id"],
        input_source_key=source_key(row),
        turns=turns,
        evidence=state["evidence"],
        report=report,
        report_qc=qc,
        report_error=error,
        stop_reason=stop,
        draft=state["draft"],
        invalid_actions=invalid,
        synthetic_fixture=getattr(policy, "synthetic_fixture", False),
        clinical_quality_verified=False,
        labels_loaded=False,
        actual_optimizer_update=False,
    )
    dump(output / "episode.json", result)
    return result
